//! What a pixel program works out for nothing, left out before it is translated.
//!
//! Many of the game's programs that draw only depth give a value beside it that the renderer doesn't keep: a stencil value for each pixel (`exp mrtz`, its second channel), out of one to three textures read
//! behind the last test that can throw the pixel away. A few more hand on colours where a pass has no target for them. To a compiler all that is work nobody needs. **AMD's older one doesn't finish that job** (its Windows drivers for the RX 5000 and 6000, 26.10.2 and
//! 26.12.1 alike; seen in its own instructions, 2026-12-30). A texture whose number may differ between lanes is read in a loop: the first lane's sampler is picked, its four words are loaded, the texture is
//! read, the lanes that are done leave. It takes the read out of that loop, and with it the wait for the four words. The loop itself stays, and the words arrive in the register the next round picks its
//! sampler with, so the next load goes to an address nobody meant and the card is lost. Of 45,000 such loops in the game's programs that befell 353, all of them here. Three RX 6000 cards were lost that way,
//! one at every start (docs/native/AGC.md 55).
//!
//! So such a program goes to the translator without it. What counts is a pixel thrown away, its depth, the colours that are taken, what is written to memory. From there back: the registers that takes, the branches that decide whether
//! it is come to. All else is an `s_nop` from then on. (A vector register keeps what lanes that are off have in it: where one is written, what it held still counts before that, unless every lane that comes
//! there is on, `translate::active`. At worst something stays.) A loop of which nothing counts is left at once: where it asked whether to go on stands a jump to what comes behind it. Without that it would
//! never end.

use crate::translate::active::known_active;
use crate::translate::{held_together, Appends};
use crate::uniform::Cfg;
use crate::{bits, Enc, Ext, Inst, OP_EXEC_LO, OP_VGPR0};

/// SGPRs, SCC, then the vector registers.
const SCC: usize = 128;
const FIRST: usize = 129;
const WORDS: usize = (FIRST + 256usize).div_ceil(64);

#[derive(Clone, Copy, PartialEq, Default)]
struct Set([u64; WORDS]);
impl Set {
    fn add(&mut self, r: usize) {
        if r < FIRST + 256 {
            self.0[r / 64] |= 1 << (r % 64);
        }
    }
    fn vectors(&mut self, first: u16, n: u16) {
        (first..first + n).for_each(|r| self.add(FIRST + (r as usize & 255)));
    }
    /// An operand of a vector instruction, if that is a vector register.
    fn source(&mut self, op: u16, n: u16) {
        if op >= OP_VGPR0 {
            self.vectors(op - OP_VGPR0, n);
        }
    }
    fn meets(&self, o: &Set) -> bool {
        self.0.iter().zip(&o.0).any(|(a, b)| a & b != 0)
    }
    fn join(&mut self, o: &Set) {
        self.0.iter_mut().zip(&o.0).for_each(|(a, b)| *a |= b);
    }
    fn without(&mut self, o: &Set) {
        self.0.iter_mut().zip(&o.0).for_each(|(a, b)| *a &= !b);
    }
}

#[derive(Clone, Copy, Default)]
struct Fx {
    takes: Set,
    gives: Set,
    /// Of what it gives, what is there whole behind it.
    whole: Set,
    /// The same where the lane is on.
    over: Set,
    /// It does something besides.
    counts: bool,
}

/// For a program that picks vector registers by a number of its own (`v_movrel*`): the first it may pick, and the one behind the last it names anywhere. Data comes into a register by its name, so
/// there is nothing beyond to pick. None: it picks none, or scalar ones as well, or holds something that isn't followed here.
pub fn picked(code: &[Inst], wave64: bool) -> Option<(u32, u32)> {
    let name = |i: &Inst| i.base_name().unwrap_or("");
    if !code.iter().any(|i| name(i).starts_with("v_movrel")) || code.iter().any(|i| name(i).starts_with("s_movrel") || name(i).contains("swaprel")) {
        return None;
    }
    let (mut low, mut all) = (256, Set::default());
    for i in code {
        if !name(i).starts_with("v_movrel") {
            let fx = effects(i, wave64, 0xFF)?;
            all.join(&fx.takes);
            all.join(&fx.gives);
            continue;
        }
        if !matches!(i.ext, Ext::None) {
            return None;
        }
        // (`_s`: where the value comes from is picked, `_d`: where it goes, `_sd`: both.)
        let (from, to) = (i.src(0), i.vdst() as u32);
        let (s, d) = (name(i).contains("movrels"), name(i).contains("movreld") || name(i).contains("movrelsd"));
        if from >= OP_VGPR0 {
            all.source(from, 1);
            if s {
                low = low.min((from - OP_VGPR0) as u32);
            }
        }
        all.vectors(to as u16, 1);
        if d {
            low = low.min(to);
        }
    }
    let high = (0..256).rev().find(|&r| all.0[(FIRST + r) / 64] >> ((FIRST + r) % 64) & 1 != 0)? as u32 + 1;
    (low < high).then_some((low, high))
}

/// Whether nothing comes of it but what stands in registers.
fn quiet(ins: &Inst, name: &str) -> bool {
    match ins.enc {
        Enc::Sop1 => !name.contains("setpc") && !name.contains("swappc") && !name.contains("rfe"),
        Enc::Sop2 | Enc::Sopc | Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p | Enc::Vintrp => true,
        Enc::Sopk => name.starts_with("s_movk") || name.starts_with("s_cmovk") || name.starts_with("s_cmpk") || name.starts_with("s_addk") || name.starts_with("s_mulk"),
        Enc::Smem => name.starts_with("s_load") || name.starts_with("s_buffer_load"),
        Enc::Mimg => name.starts_with("image_sample") || name.starts_with("image_gather") || matches!(name, "image_load" | "image_load_mip" | "image_get_lod" | "image_get_resinfo"),
        Enc::Mubuf | Enc::Mtbuf => name.contains("_load") && !ins.w0 >> 16 & 1 != 0,
        Enc::Global | Enc::Flat | Enc::Scratch => name.contains("_load"),
        Enc::Sopp | Enc::Ds | Enc::Exp => false,
    }
}

fn effects(ins: &Inst, wave64: bool, taken: u8) -> Option<Fx> {
    let name = ins.base_name()?;
    // (Registers named by a register: anything may be meant.)
    if name.contains("movrel") || name.contains("swaprel") {
        return None;
    }
    let mut fx = Fx { counts: !quiet(ins, name), ..Default::default() };
    let wide = if name.contains("64") { 2 } else { 1 };
    for &r in crate::wavemask::taken(ins, wave64).iter() {
        fx.takes.add(r);
    }
    for r in crate::wavemask::given(ins, wave64) {
        fx.gives.add(r);
        fx.whole.add(r);
    }
    // (A move under a condition: the register is another one behind it, or the same.)
    if name.starts_with("s_cmov") {
        (0..2).for_each(|k| fx.gives.add(ins.sdst() as usize + k));
    }
    // (All four words of a buffer: `wavemask` looks at pairs alone.)
    if name.starts_with("s_buffer_load") {
        (0..4).for_each(|k| fx.takes.add(ins.smem_sbase() as usize + k));
    }
    let vector = !matches!(ins.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk | Enc::Sopp | Enc::Smem);
    if vector {
        fx.takes.add(OP_EXEC_LO as usize);
        fx.takes.add(OP_EXEC_LO as usize + 1);
    }
    // What stays of a register's old value where only a part of it is written.
    let adds = name.starts_with("v_mac") || name.starts_with("v_fmac") || name.starts_with("v_interp_p2") || name.starts_with("v_writelane") || name.contains("mixlo") || name.contains("mixhi") || name.contains("16");
    let one = matches!(name, "v_readfirstlane_b32" | "v_readlane_b32");
    match ins.enc {
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc => {
            let mut part = false;
            match ins.ext {
                Ext::Sdwa(d) => {
                    if bits(d, 23, 1) == 0 {
                        fx.takes.vectors(bits(d, 0, 8) as u16, wide);
                    }
                    if ins.enc != Enc::Vop1 && bits(d, 31, 1) == 0 {
                        fx.takes.vectors(bits(ins.w0, 9, 8) as u16, wide);
                    }
                    // (A part of the register, the rest left as it is. The rest filled up, or all of it written, is a write like any other.)
                    part = bits(d, 8, 3) != 6 && bits(d, 11, 2) == 2;
                }
                Ext::Dpp16(d) | Ext::Dpp8(d, _) => {
                    fx.takes.vectors(bits(d, 0, 8) as u16, wide);
                    if ins.enc != Enc::Vop1 {
                        fx.takes.vectors(bits(ins.w0, 9, 8) as u16, wide);
                    }
                    part = true;
                }
                Ext::None => {
                    fx.takes.source(ins.src(0), wide);
                    if ins.enc != Enc::Vop1 {
                        fx.takes.vectors(bits(ins.w0, 9, 8) as u16, wide);
                    }
                }
            }
            if ins.enc != Enc::Vopc && !one {
                fx.gives.vectors(ins.vdst(), wide);
                if adds || part {
                    fx.takes.vectors(ins.vdst(), wide);
                } else {
                    fx.over.vectors(ins.vdst(), wide);
                }
                if name == "v_swap_b32" {
                    fx.gives.source(ins.src(0), 1);
                    fx.takes.vectors(ins.vdst(), 1);
                }
            }
        }
        Enc::Vop3 | Enc::Vop3p => {
            (0..3).for_each(|k| fx.takes.source(ins.src(k), wide));
            if !one && !name.starts_with("v_cmp") {
                fx.gives.vectors(ins.vdst(), wide);
                if adds {
                    fx.takes.vectors(ins.vdst(), wide);
                } else {
                    fx.over.vectors(ins.vdst(), wide);
                }
            }
        }
        Enc::Vintrp => {
            fx.takes.vectors(bits(ins.w0, 0, 8) as u16, 1);
            fx.gives.vectors(ins.vdst(), 1);
            if adds {
                fx.takes.vectors(ins.vdst(), 1);
            } else {
                fx.over.vectors(ins.vdst(), 1);
            }
        }
        Enc::Mimg => {
            // (More of them than any form has.)
            fx.takes.vectors(bits(ins.w1, 0, 8) as u16, 13);
            ins.nsa.iter().for_each(|&r| fx.takes.vectors(r as u16, 1));
            let n = if name.starts_with("image_gather4") { 4 } else { ins.mimg_dmask().count_ones() as u16 };
            // (Whether each part of it was there, in one more, if that is asked for.)
            fx.gives.vectors(ins.vdst(), n + bits(ins.w0, 16, 2).min(1) as u16);
            if fx.counts || ins.mimg_d16() {
                fx.takes.vectors(ins.vdst(), 5);
            } else {
                fx.over.vectors(ins.vdst(), n);
            }
        }
        Enc::Mubuf | Enc::Mtbuf => {
            fx.takes.vectors(ins.buf_vaddr(), 2);
            let n = [("_xyzw", 4), ("_x4", 4), ("_xyz", 3), ("_x3", 3), ("_xy", 2), ("_x2", 2)].iter().find(|x| name.ends_with(x.0)).map_or(1, |x| x.1);
            fx.gives.vectors(ins.vdst(), n + bits(ins.w1, 23, 1) as u16);
            if fx.counts || name.contains("16") {
                fx.takes.vectors(ins.vdst(), 5);
            }
        }
        Enc::Global | Enc::Flat | Enc::Scratch => {
            fx.takes.vectors(ins.flat_addr(), 2);
            fx.takes.vectors(ins.flat_data(), 4);
            fx.gives.vectors(ins.vdst(), 4);
        }
        Enc::Ds => {
            [ins.ds_addr(), ins.ds_data0(), ins.ds_data1()].iter().for_each(|&r| fx.takes.vectors(r, 4));
            fx.gives.vectors(ins.vdst(), 4);
        }
        Enc::Exp => {
            asked(ins, taken).into_iter().for_each(|r| fx.takes.vectors(r, 1));
        }
        _ => {}
    }
    Some(fx)
}

/// Whether an instruction takes something from vector register `v`, and whether it writes there. None: that can't be said.
pub(crate) fn touches(ins: &Inst, wave64: bool, v: u16) -> Option<(bool, bool)> {
    // (A register put aside in a lane's own place, or taken from there: one, and no address.)
    if let Some(n) = ins.base_name().filter(|n| ins.enc == Enc::Ds && n.ends_with("_addtid_b32")) {
        let write = n.starts_with("ds_write");
        return Some((write && ins.ds_data0() == v, !write && ins.vdst() == v));
    }
    let fx = effects(ins, wave64, 0xFF)?;
    let has = |s: &Set| s.0[(FIRST + v as usize) / 64] >> ((FIRST + v as usize) % 64) & 1 != 0;
    Some((has(&fx.takes), has(&fx.gives)))
}

/// The registers an export hands on, by their place in it (halves two in one).
fn handed(ins: &Inst) -> impl Iterator<Item = usize> + use<> {
    let (en, halves) = (ins.exp_en(), ins.exp_compr());
    (0..4).filter(move |k| if halves { *k < 2 && en >> (2 * k) & 3 != 0 } else { en >> k & 1 != 0 })
}
/// The registers of an export somebody takes.
pub fn asked(ins: &Inst, taken: u8) -> Vec<u16> {
    handed(ins).filter(|&k| kept(ins, k, taken)).map(|k| ins.exp_src(k)).collect()
}
/// Whether anybody takes the one at `k`: of the depth's four channels the renderer keeps the first (`translate::mem::export`), of the colours those with a target.
fn kept(ins: &Inst, k: usize, taken: u8) -> bool {
    match ins.exp_target() {
        8 => k == 0,
        t @ 0..=7 => taken >> t & 1 != 0,
        _ => true,
    }
}

/// `code`, a pixel program, without what nothing comes of. `taken`: the colours its pass has targets for, a bit each. None: all it hands on is kept, or it holds something that isn't followed here.
pub fn spare(code: &[Inst], wave64: bool, taken: u8) -> Option<Vec<Inst>> {
    if !wasteful(code, taken) {
        return None;
    }
    let fx: Vec<Fx> = code.iter().map(|i| effects(i, wave64, taken)).collect::<Option<_>>()?;
    let cfg = Cfg::new(code);
    let n = cfg.starts.len();
    // The branches that decide whether a block is come to.
    let then = cfg.behind();
    let mut decide: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in (0..n).filter(|&b| cfg.succ[b].len() > 1) {
        for &s in &cfg.succ[b] {
            let mut at = Some(s);
            while let Some(c) = at.filter(|&c| c != cfg.exit() && Some(c) != then[b]) {
                if !decide[c].contains(&b) {
                    decide[c].push(b);
                }
                at = then[c];
            }
        }
    }
    let on = known_active(code, wave64, true, &Appends::default(), &|i| held_together(code, i));
    let branch = |i: &Inst| i.branch_target().is_some() && i.name() != Some("s_branch");
    // (Waits, ends and ways without a condition stand, and ask for nothing.)
    let idle = |i: &Inst| i.enc == Enc::Sopp && !branch(i) && i.name().is_none_or(|n| !n.starts_with("s_sendmsg"));
    let mut stays: Vec<bool> = code.iter().zip(&fx).map(|(i, f)| f.counts && !branch(i)).collect();
    let mut entry = vec![Set::default(); n];
    loop {
        let mut more = false;
        for b in (0..n).rev() {
            let mut live = Set::default();
            for &s in cfg.succ[b].iter().filter(|&&s| s != cfg.exit()) {
                live.join(&entry[s]);
            }
            for i in (cfg.starts[b]..cfg.end(b)).rev() {
                if !stays[i] && fx[i].gives.meets(&live) {
                    (stays[i], more) = (true, true);
                }
                if stays[i] && !idle(&code[i]) {
                    live.without(&fx[i].whole);
                    if on.contains(&code[i].pc) {
                        live.without(&fx[i].over);
                    }
                    live.join(&fx[i].takes);
                    for &d in &decide[b] {
                        let last = cfg.end(d) - 1;
                        more |= !std::mem::replace(&mut stays[last], true);
                    }
                }
            }
            if entry[b] != live {
                (entry[b], more) = (live, true);
            }
        }
        if !more {
            break;
        }
    }
    if stays.iter().all(|&s| s) {
        return None;
    }
    // (Every address stays: what goes becomes an instruction of its own length that does nothing.)
    let word = |i: &Inst, op: u16, w0: u32| Inst { enc: Enc::Sopp, op, w0, w1: 0, lit: None, ext: Ext::None, nsa: [0; 12], ..*i };
    let mut l: Vec<Inst> = code.iter().zip(&stays).map(|(i, &s)| if s { *i } else { word(i, 0, 0xBF80_0000) }).collect();
    // Whether one comes back to a block without what is behind it: it is in a loop then that its branch ends.
    let around = |b: usize| {
        let (mut seen, mut at) = (vec![false; n], cfg.succ[b].clone());
        while let Some(x) = at.pop() {
            if x == b {
                return true;
            }
            if x != cfg.exit() && Some(x) != then[b] && !std::mem::replace(&mut seen[x], true) {
                at.extend(&cfg.succ[x]);
            }
        }
        false
    };
    for b in 0..n {
        let last = cfg.end(b) - 1;
        if branch(&code[last]) && !stays[last] && around(b) {
            let to = code[cfg.starts[then[b].filter(|&p| p != cfg.exit())?]].pc;
            l[last] = word(&code[last], 2, 0xBF82_0000 | ((to as i64 - code[last].pc as i64 - 4) / 4) as u16 as u32);
        }
    }
    // (One that doesn't end would cost the card, whatever program it is: better the whole one then.)
    ends(&l).then_some(l)
}

/// Whether every place one comes to in a program leads to its end.
fn ends(code: &[Inst]) -> bool {
    let cfg = Cfg::new(code);
    let (exit, mut there, mut at) = (cfg.exit(), vec![false; cfg.starts.len()], vec![0]);
    while let Some(b) = at.pop() {
        if b != exit && !std::mem::replace(&mut there[b], true) {
            at.extend(&cfg.succ[b]);
        }
    }
    // (Every way from there passes the end, or there is no such way.)
    let mut leads = vec![false; there.len()];
    while let Some(b) = (0..leads.len()).rev().find(|&b| !leads[b] && cfg.succ[b].iter().any(|&s| s == exit || leads[s])) {
        leads[b] = true;
    }
    there.iter().zip(&leads).all(|(t, l)| !t || *l)
}

/// Whether a program hands on what nobody takes, so that `spare` should have found something to leave out.
pub fn wasteful(code: &[Inst], taken: u8) -> bool {
    code.iter().any(|i| i.enc == Enc::Exp && handed(i).any(|k| !kept(i, k, taken)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn left(words: &[u32]) -> Option<Vec<String>> {
        left_for(words, 0xFF)
    }
    fn left_for(words: &[u32], taken: u8) -> Option<Vec<String>> {
        let code = crate::decode_program(words).unwrap();
        spare(&code, true, taken).map(|l| l.iter().filter(|i| i.name() != Some("s_nop")).map(|i| i.name().unwrap_or("?").to_string()).collect())
    }
    // image_sample v[r], v[at:at+1], s[0:7], s[8:11] dmask 1
    const fn sample(r: u32, at: u32) -> [u32; 2] {
        [0xF080_0108, 0x0040_0000 | r << 8 | at]
    }
    const S: [u32; 2] = sample(4, 0);
    const T: [u32; 2] = sample(5, 2);
    // exp mrtz off, v5, off, off done vm; exp mrtz v5, off, off, off done vm
    const STENCIL: [u32; 2] = [0xF800_1882, 0x0000_0500];
    const DEPTH: [u32; 2] = [0xF800_1881, 0x0000_0005];

    #[test]
    fn a_texture_for_a_value_that_isnt_kept_goes_and_the_test_stays() {
        // s_mov_b64 s[14:15], exec; the first texture decides whether the pixel stays (v_cmp_gt_f32 vcc, v4, v6; s_and_b64 s[14:15], s[14:15], vcc); the second is only for the stencil value, behind a branch
        // by another number (v_cmp_gt_f32 vcc, v7, v6; s_cbranch_vccz over it); s_mov_b64 exec, s[14:15]; the export; s_endpgm.
        let head = [&[0xBE8E_047E][..], &S, &[0x7C08_0D04, 0x878E_6A0E, 0x7C08_0D07, 0xBF86_0002], &T, &[0xBEFE_040E]].concat();
        let l = left(&[&head[..], &STENCIL, &[0xBF81_0000]].concat()).expect("something goes");
        assert_eq!(l, ["s_mov_b64", "image_sample", "v_cmp_gt_f32", "s_and_b64", "s_mov_b64", "exp", "s_endpgm"]);
        // The same value as the depth: nothing goes.
        assert_eq!(left(&[&head[..], &DEPTH, &[0xBF81_0000]].concat()), None);
        // As a colour (exp mrt1 v5, off, off, off): it stays where the pass has a target for it, and goes where it hasn't.
        let colour = [&head[..], &[0xF800_0011, 0x0000_0005], &STENCIL, &[0xBF81_0000]].concat();
        assert_eq!(left_for(&colour, 0b10), None);
        assert_eq!(left_for(&colour, 0b01).unwrap(), ["s_mov_b64", "image_sample", "v_cmp_gt_f32", "s_and_b64", "s_mov_b64", "exp", "exp", "s_endpgm"]);
        // Two in one register (exp mrt1 v5, v5 compr).
        let halves = [&head[..], &[0xF800_041F, 0x0000_0505], &STENCIL, &[0xBF81_0000]].concat();
        assert_eq!((left_for(&halves, 0b10), left_for(&halves, 0).unwrap().len()), (None, 8));
    }

    #[test]
    fn what_a_program_can_pick_ends_with_the_last_register_it_names() {
        // v_movrels_b32 v[r], v[at]; v_movreld_b32 v[at], v[r]; v_mov_b32 v[r], v[of]; s_mov_b32 m0, s8; s_movrels_b32 s4, s6.
        let from = |r: u32, at: u32| 0x7E00_8700 | r << 17 | at;
        let to = |at: u32, r: u32| 0x7E00_8500 | at << 17 | r;
        let mov = |r: u32, of: u32| 0x7E00_0300 | r << 17 | of;
        const M0: u32 = 0xBEFC_0308;
        const SCALAR: u32 = 0xBE84_2E06;
        let of = |words: &[u32]| picked(&crate::decode_program(&[words, &[0xBF81_0000]].concat()).unwrap(), true);
        assert_eq!(crate::decode_program(&[from(4, 8), to(6, 5), SCALAR]).unwrap().iter().map(|i| i.base_name().unwrap()).collect::<Vec<_>>(), ["v_movrels_b32", "v_movreld_b32", "s_movrels_b32"]);
        assert_eq!(of(&[mov(20, 2), M0, from(4, 8)]), Some((8, 21)));
        // One it puts there itself, below: from there on.
        assert_eq!(of(&[mov(20, 2), M0, from(4, 8), to(6, 5)]), Some((6, 21)));
        // The register a value is picked into counts too, and so does one it only reads.
        assert_eq!((of(&[M0, from(30, 8)]), of(&[mov(3, 40), M0, from(4, 8)])), (Some((8, 31)), Some((8, 41))));
        // It picks none, or scalar ones as well.
        assert_eq!((of(&[mov(20, 2)]), of(&[M0, from(4, 8), SCALAR])), (None, None));
    }

    #[test]
    fn a_register_used_twice_isnt_taken_for_one() {
        // A texture's value for the colour, then the same register for the test: v_mul_f32 v5, v4, v4 behind the texture that gave v5. All lanes are on there: the texture goes.
        let test = [0x1008_0000 | 5 << 17 | 4 << 9 | 0x104, 0x7C08_0D05, 0xBEFE_046A];
        let l = left(&[&S[..], &T, &test, &STENCIL, &[0xBF81_0000]].concat()).unwrap();
        assert_eq!(l, ["image_sample", "v_mul_f32", "v_cmp_gt_f32", "s_mov_b64", "exp", "s_endpgm"]);
        // With only some of them on (v_cmp_gt_f32 vcc, v7, v6; s_and_saveexec_b64 s[14:15], vcc before it, s_mov_b64 exec, s[14:15] behind it) the others keep the texture's, and the test takes that.
        let some = [&S[..], &T, &[0x7C08_0D07, 0xBE8E_246A, test[0], 0xBEFE_040E], &test[1..], &STENCIL, &[0xBF81_0000]].concat();
        assert_eq!(left(&some), None);
    }

    #[test]
    fn a_loop_nobody_needs_ends() {
        // s_mov_b32 s3, 0; again: s_cmp_lt_u32 s3, 4; s_cbranch_scc0 over it; the texture for the stencil value; s_add_u32 s3, s3, 1; s_branch again; the export; s_endpgm.
        let words = [&[0xBE83_0380, 0xBF0A_8403, 0xBF84_0004][..], &T, &[0x8003_8103, 0xBF82_FFFA], &STENCIL, &[0xBF81_0000]].concat();
        assert_eq!(left(&words).unwrap(), ["s_branch", "s_branch", "exp", "s_endpgm"]);
        let l = spare(&crate::decode_program(&words).unwrap(), true, 0xFF).unwrap();
        assert_eq!(l.iter().find(|i| i.name() == Some("s_branch")).and_then(|i| i.branch_target()), l.iter().find(|i| i.enc == Enc::Exp).map(|i| i.pc));
        assert!(ends(&l) && !ends(&l.iter().map(|i| if i.name() == Some("s_branch") && i.branch_target() > Some(i.pc) { Inst { op: 0, w0: 0xBF80_0000, ..*i } } else { *i }).collect::<Vec<_>>()));
        // One whose texture the test takes stays whole, its counter too.
        let words = [&[0xBE83_0380, 0xBF0A_8403, 0xBF84_0004][..], &T, &[0x8003_8103, 0xBF82_FFFA, 0x7C08_0D05, 0xBEFE_046A], &STENCIL, &[0xBF81_0000]].concat();
        assert_eq!(left(&words), None);
    }

    #[test]
    fn a_move_under_a_condition_counts() {
        // s_mov_b64 s[14:15], exec; s_mov_b64 s[16:17], 0; s_cmp_eq_u32 s0, s1; s_cmov_b64 s[14:15], s[16:17]; s_mov_b64 exec, s[14:15]; the export; s_endpgm.
        assert_eq!(left(&[&[0xBE8E_047E, 0xBE90_0480, 0xBF06_0100, 0xBE8E_0610, 0xBEFE_040E][..], &STENCIL, &[0xBF81_0000]].concat()), None);
        // Whose register nobody reads: with the comparison before it.
        assert_eq!(left(&[&[0xBE90_0480, 0xBF06_0100, 0xBE8E_0610][..], &STENCIL, &[0xBF81_0000]].concat()).unwrap(), ["exp", "s_endpgm"]);
    }

    #[test]
    fn a_program_keeps_its_addresses() {
        let words = [&S[..], &T, &STENCIL, &[0xBF81_0000]].concat();
        let code = crate::decode_program(&words).unwrap();
        let l = spare(&code, true, 0xFF).unwrap();
        assert!(code.iter().zip(&l).all(|(a, b)| (a.pc, a.len) == (b.pc, b.len)));
    }
}
