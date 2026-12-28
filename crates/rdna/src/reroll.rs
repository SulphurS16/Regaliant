//! Loops the game's compiler wrote out, made loops again.
//!
//! The largest programs of the particles' effects are one stretch of some 130 instructions forty times over: the steps of a noise, each with its own number from a
//! table (one `s_load_dword` whose offset is four bytes further on each time), and alike to the last bit otherwise. What a driver needs for a program grows faster than
//! the program, and these stood for a large part of a first start's preparation (AGC.md 44).
//!
//! Here such a stretch is written once, in a loop, in the game's own instructions: all behind (the analysis, the translation, the interpreter) sees an ordinary
//! program that does the same things in the same order.
//!
//! ```text
//!       s_mov_b32 ttmp0, 0                 behind the program's first instruction
//!       ...
//!   L:  the first round, `ttmp0` the offset register of the loads that go from entry to entry
//!       s_add_u32 ttmp0, ttmp0, 4          (as far as those loads go on in a round)
//!       s_cmp_lt_u32 ttmp0, 4 * rounds
//!       s_cbranch_scc1 L
//!       s_mov_b32 ttmp0, 0                 (outside its loops it is 0)
//! ```
//!
//! `ttmp0` is a register no program can use: the console keeps it for its own handler of traps. SCC is the only other thing the loop's end changes: a stretch is taken only
//! where nobody asks for it from there on.

use crate::analysis::Plan;
use crate::{Enc, HashMap, Inst, OP_NULL, OP_SCC};

/// ttmp0.
const COUNTER: u16 = 108;
/// The fewest instructions a round has, and the fewest that have to go for it to be worth a loop.
const ROUND: usize = 12;
const WORTH: usize = 200;

/// A stretch found: its first instruction, how many a round has, how many rounds, and by how much the loads go on in each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rounds {
    pub from: usize,
    pub len: usize,
    pub rounds: usize,
    pub step: u32,
}

/// The program with its longest stretches as loops, and what was found; None where there is none. `plan` is the program's own, and stays the new one's: what is left of it
/// stands at the addresses it had, and every round comes to the same buffers and images.
pub fn reroll(code: &[Inst], plan: &Plan) -> Option<(Vec<Inst>, Vec<Rounds>)> {
    let mut now: Option<Vec<Inst>> = None;
    let mut found = Vec::new();
    if code.iter().any(uses_counter) {
        return None;
    }
    while found.len() < 8 {
        let Some(r) = find(now.as_deref().unwrap_or(code), plan) else { break };
        let first = found.is_empty();
        now = Some(rolled(now.as_deref().unwrap_or(code), r, first)?);
        found.push(r);
    }
    now.map(|c| (c, found))
}

/// A scalar load whose place may differ from round to round.
fn table_load(i: &Inst) -> bool {
    i.enc == Enc::Smem && i.smem_soffset() == OP_NULL && i.name().is_some_and(|n| n.starts_with("s_load_dword") || n.starts_with("s_buffer_load_dword"))
}

/// An instruction's words, the place a load reads left out.
fn words(i: &Inst) -> (Enc, u16, u8, [u32; 2], Option<u32>, crate::Ext, [u8; 12]) {
    (i.enc, i.op, i.len, [i.w0, if table_load(i) { i.w1 & !0x1F_FFFF } else { i.w1 }], i.lit, i.ext, i.nsa)
}

/// Whether a round may hold it: nothing that writes memory, waits for other lanes or looks at them, or depends on where it stands.
fn plain(i: &Inst) -> bool {
    let n = i.name().unwrap_or("");
    match i.enc {
        Enc::Sop1 => !["s_getpc", "s_setpc", "s_swappc", "s_rfe", "s_movrel", "s_cbranch"].iter().any(|x| n.starts_with(x)),
        Enc::Sop2 => !["s_rfe", "s_cbranch"].iter().any(|x| n.starts_with(x)),
        Enc::Sopc => n.starts_with("s_cmp_") || n.starts_with("s_bitcmp"),
        Enc::Sopk => n.starts_with("s_cmpk_") || matches!(n, "s_movk_i32" | "s_cmovk_i32" | "s_addk_i32" | "s_mulk_i32"),
        Enc::Sopp => matches!(n, "s_branch" | "s_cbranch_scc0" | "s_cbranch_scc1" | "s_cbranch_vccz" | "s_cbranch_vccnz" | "s_cbranch_execz" | "s_cbranch_execnz" | "s_waitcnt" | "s_nop" | "s_inst_prefetch" | "s_clause"),
        Enc::Smem => n.starts_with("s_load_dword") || n.starts_with("s_buffer_load_dword"),
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => !crate::cross_lane(i) && !n.contains("lane") && !n.starts_with("v_movrel") && !n.starts_with("v_swaprel"),
        Enc::Mubuf => n.starts_with("buffer_load_"),
        Enc::Mtbuf => n.starts_with("tbuffer_load_"),
        Enc::Global => n.starts_with("global_load_"),
        Enc::Mimg => n.starts_with("image_sample") || n.starts_with("image_load") || n.starts_with("image_gather"),
        _ => false,
    }
}

fn reads_scc(i: &Inst) -> bool {
    let n = i.name().unwrap_or("");
    match i.enc {
        Enc::Sop1 => i.ssrc0() == OP_SCC || n.starts_with("s_cmov") || !plain(i),
        Enc::Sop2 | Enc::Sopc => i.ssrc0() == OP_SCC || i.ssrc1() == OP_SCC || ["s_cselect", "s_addc", "s_subb"].iter().any(|x| n.starts_with(x)) || !plain(i),
        Enc::Sopk => n.starts_with("s_cmovk") || n.starts_with("s_call"),
        Enc::Sopp => n.starts_with("s_cbranch_scc"),
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => (0..3).any(|k| i.src(k) == OP_SCC),
        Enc::Mubuf | Enc::Mtbuf => i.buf_soffset() == OP_SCC,
        _ => false,
    }
}

/// Whether anything from instruction `from` on may ask for SCC as it is there.
fn scc_wanted(code: &[Inst], at: &HashMap<u32, usize>, from: usize) -> bool {
    let mut seen = vec![false; code.len()];
    let mut l = vec![from];
    while let Some(k) = l.pop() {
        let Some(i) = code.get(k) else { continue };
        if std::mem::replace(&mut seen[k], true) || i.is_endpgm() {
            continue;
        }
        if reads_scc(i) {
            return true;
        }
        if crate::uniform::writes_scc(i) {
            continue;
        }
        match i.branch_target() {
            Some(t) => {
                match at.get(&t) {
                    Some(&t) => l.push(t),
                    None => return true,
                }
                if i.name() != Some("s_branch") {
                    l.push(k + 1);
                }
            }
            None => l.push(k + 1),
        }
    }
    false
}

/// How many rounds of `len` instructions, `n` at the most, follow each other from `from` on with loads that all go on by the same step; and that step.
fn steady(code: &[Inst], from: usize, len: usize, n: usize) -> (usize, u32) {
    if n < 2 {
        return (n, 0);
    }
    let place = |round: usize, j: usize| code[from + round * len + j].smem_offset() as i64;
    let loads: Vec<usize> = (0..len).filter(|&j| table_load(&code[from + j])).collect();
    let Some(&first) = loads.iter().find(|&&j| place(1, j) != place(0, j)) else {
        // (The same loads in each: until one of them isn't.)
        return ((1..n).find(|&q| loads.iter().any(|&j| place(q, j) != place(0, j))).unwrap_or(n), 1);
    };
    let step = place(1, first) - place(0, first);
    if step <= 0 || step % 4 != 0 {
        return (0, 0);
    }
    let goes: Vec<(usize, i64)> = loads.iter().map(|&j| (j, place(1, j) - place(0, j))).collect();
    if goes.iter().any(|&(j, d)| d != 0 && (d != step || place(0, j) < 0 || place(0, j) % 4 != 0)) {
        return (0, 0);
    }
    ((1..n).find(|&q| goes.iter().any(|&(j, d)| place(q, j) != place(0, j) + q as i64 * d)).unwrap_or(n), step as u32)
}

/// The stretch whose loop leaves out the most instructions.
fn find(code: &[Inst], plan: &Plan) -> Option<Rounds> {
    let n = code.len();
    if n < WORTH {
        return None;
    }
    let at: HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.pc, k)).collect();
    // Which instructions are alike.
    let mut names: std::collections::HashMap<String, u32> = Default::default();
    let same: Vec<u32> = code
        .iter()
        .map(|i| {
            let l = names.len() as u32;
            *names.entry(format!("{:?}", words(i))).or_insert(l)
        })
        .collect();
    // How far on the same eight come again, most often.
    let mut last: std::collections::HashMap<&[u32], usize> = Default::default();
    let mut far: std::collections::BTreeMap<usize, usize> = Default::default();
    for (k, w) in same.windows(8).enumerate() {
        if let Some(b) = last.insert(w, k) {
            *far.entry(k - b).or_default() += 1;
        }
    }
    let mut far: Vec<(usize, usize)> = far.into_iter().filter(|x| x.0 >= ROUND && x.1 >= x.0).collect();
    far.sort_by_key(|x| (std::cmp::Reverse(x.1), x.0));
    let mut best: Option<Rounds> = None;
    for (len, _) in far.into_iter().take(12) {
        let mut a = 0;
        while a + len < n {
            if same[a] != same[a + len] {
                a += 1;
                continue;
            }
            let b = (a..n - len).find(|&k| same[k] != same[k + len]).unwrap_or(n - len);
            // Instructions a..b + len repeat: every round's beginning is tried until one can be a loop's.
            for from in a.max(1)..b.min(a + len) {
                let (rounds, step) = steady(code, from, len, (b + len - from) / len);
                let gone = rounds.saturating_sub(1) * len;
                if gone < WORTH || best.is_some_and(|x| gone <= (x.rounds - 1) * x.len) {
                    continue;
                }
                let r = Rounds { from, len, rounds, step };
                if can(code, plan, &at, r) {
                    best = Some(r);
                    break;
                }
            }
            a = b + 1;
        }
    }
    best
}

/// Whether the stretch can be a loop.
fn can(code: &[Inst], plan: &Plan, at: &HashMap<u32, usize>, r: Rounds) -> bool {
    let end = r.from + r.rounds * r.len;
    let round = &code[r.from..r.from + r.len];
    if !round.iter().all(plain) || end >= code.len() {
        return false;
    }
    // (Its loop's end takes the place of the second round's first instructions.)
    if code[r.from + r.len..end].iter().map(|i| i.len as usize).sum::<usize>() < 8 {
        return false;
    }
    // (Nor one of the loops made before.)
    if round.iter().any(uses_counter) {
        return false;
    }
    // (Each round through the same descriptors.)
    if (r.from + r.len..end).any(|k| plan.inst_res.get(&code[k].pc) != plan.inst_res.get(&code[r.from + (k - r.from) % r.len].pc)) {
        return false;
    }
    for (k, i) in code.iter().enumerate() {
        let Some(t) = i.branch_target() else { continue };
        let Some(&t) = at.get(&t) else { return false };
        if (r.from..end).contains(&k) {
            // Each round goes its own ways, and on to the next one at its end.
            let begin = r.from + (k - r.from) / r.len * r.len;
            if t <= begin || t > begin + r.len {
                return false;
            }
        } else if t > r.from && t < end || k >= end && t <= r.from {
            // (Not into it, and not around it: a loop in a loop would count its rounds many times over.)
            return false;
        }
    }
    !scc_wanted(code, at, r.from) && !scc_wanted(code, at, end)
}

/// Whether the instruction names the counter.
fn uses_counter(i: &Inst) -> bool {
    match i.enc {
        Enc::Sop1 => i.sdst() == COUNTER || i.ssrc0() == COUNTER,
        Enc::Sop2 => i.sdst() == COUNTER || i.ssrc0() == COUNTER || i.ssrc1() == COUNTER,
        Enc::Sopc => i.ssrc0() == COUNTER || i.ssrc1() == COUNTER,
        Enc::Sopk => i.sdst() == COUNTER,
        Enc::Smem => i.sdst() == COUNTER || i.smem_soffset() == COUNTER,
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => (0..3).any(|k| i.src(k) == COUNTER),
        Enc::Mubuf | Enc::Mtbuf => i.buf_soffset() == COUNTER,
        _ => false,
    }
}

/// The program with the stretch `r` as a loop.
fn rolled(code: &[Inst], r: Rounds, first: bool) -> Option<Vec<Inst>> {
    let end = r.from + r.rounds * r.len;
    let made = |pc: u32, w: &[u32]| {
        crate::decode(w, 0).ok().map(|mut i| {
            i.pc = pc;
            i
        })
    };
    let c = COUNTER as u32;
    let zero = 0xBE80_0000 | c << 16 | 3 << 8 | 128;
    let mut out = Vec::with_capacity(code.len());
    out.push(code[0]);
    if first {
        // (Between two instructions there is room for the address of one more: none is shorter than four bytes.)
        out.push(made(code[0].pc + 1, &[zero])?);
    }
    out.extend_from_slice(&code[1..r.from]);
    for (j, i) in code[r.from..r.from + r.len].iter().enumerate() {
        let mut i = *i;
        if table_load(&i) && code[r.from + r.len + j].smem_offset() != i.smem_offset() {
            i.w1 = i.w1 & !(0x7F << 25) | c << 25;
        }
        out.push(i);
    }
    let (head, tail) = (code[r.from].pc, code[r.from + r.len].pc);
    out.push(made(tail, &[0x8000_0000 | c << 16 | 255 << 8 | c, r.step])?);
    out.push(made(tail + 8, &[0xBF00_0000 | 0x0A << 16 | 255 << 8 | c, r.step * r.rounds as u32])?);
    let back = i16::try_from((head as i64 - (tail as i64 + 16) - 4) / 4).ok()?;
    out.push(made(tail + 16, &[0xBF80_0000 | 5 << 16 | back as u16 as u32])?);
    out.push(made(tail + 20, &[zero])?);
    out.extend_from_slice(&code[end..]);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emu::{Env, Group, Launch};

    /// 256 dwords at 0x1000, the first two the address of 64 numbers at 0x1100.
    struct Memory(Vec<u32>);
    impl Env for Memory {
        fn read(&mut self, addr: u64, out: &mut [u8]) -> bool {
            let bytes: Vec<u8> = self.0.iter().flat_map(|w| w.to_le_bytes()).collect();
            let Some(o) = addr.checked_sub(0x1000).filter(|o| o + out.len() as u64 <= bytes.len() as u64) else { return false };
            out.copy_from_slice(&bytes[o as usize..o as usize + out.len()]);
            true
        }
        fn write(&mut self, addr: u64, data: &[u8]) {
            let o = (addr - 0x1000) as usize / 4;
            data.chunks_exact(4).enumerate().for_each(|(k, w)| self.0[o + k] = u32::from_le_bytes(w.try_into().unwrap()));
        }
        fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> {
            None
        }
        fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {}
    }

    /// `rounds` rounds of 14 instructions: v1 through the round's number of the table, some lanes twice. `scc`: each round begins by asking for SCC.
    fn program(rounds: u32, scc: bool) -> Vec<u32> {
        let mut w = vec![
            0x7E020D00, // v_cvt_f32_u32 v1, v0
            0xBF068080, // s_cmp_eq_u32 0, 0
        ];
        for q in 0..rounds {
            w.extend([if scc { 0x8502807E } else { 0xBE820480 }]); // s_cselect_b32 s2, exec_lo, 0 / s_mov_b64 s[2:3], 0
            w.extend([0xF4001A80, 0xFA000000 | (0x100 + 4 * q)]); // s_load_dword vcc_lo, s[0:1], 0x100 + 4q
            w.extend([0x1002026A, 0x060202F2]); // v_mul_f32 v1, vcc_lo, v1; v_add_f32 v1, 1.0, v1
            w.extend([0x7C020280, 0xBE88246A]); // v_cmp_lt_f32 vcc, 0, v1; s_and_saveexec_b64 s[8:9], vcc
            w.extend([0xBF880003]); // s_cbranch_execz over the next three
            w.extend([0x7E044101, 0x06020501, 0x100202F6]); // v_fract_f32 v2, v1; v_add_f32 v1, v1, v2; v_mul_f32 v1, 4.0, v1
            w.extend([0xBEFE0408, 0x100202F0, 0xBF068002]); // s_mov_b64 exec, s[8:9]; v_mul_f32 v1, 0.5, v1; s_cmp_eq_u32 s2, 0
        }
        w.extend([0x34040082]); // v_lshlrev_b32 v2, 2, v0
        w.extend([0xDC728000 | 0x200, 0x00000102]); // global_store_dword [s[0:1] + v2 + 0x200], v1
        w.push(0xBF810000); // s_endpgm
        w
    }

    fn run(code: &[Inst]) -> Vec<u32> {
        let mut m = Memory(vec![0; 256]);
        for k in 0..64 {
            m.0[64 + k] = (0.37 + 0.11 * k as f32 - if k % 5 == 3 { 4.0 } else { 0.0 }).to_bits();
        }
        let launch = Launch { wave64: true, local_size: [40, 1, 1], rsrc2: 2 << 1, user: vec![0x1000, 0], group: [0; 3], lds_bytes: 0, code_base: 0, probe: None };
        Group::new(code, &mut m, launch).run(1 << 20).unwrap();
        m.0
    }

    #[test]
    fn rounds_as_a_loop() {
        let code = crate::decode_program(&program(30, false)).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let (l, found) = reroll(&code, &plan).unwrap();
        assert_eq!((found[0].len, found[0].step), (13, 4));
        assert!(found.len() == 1 && l.len() + found[0].len * (found[0].rounds - 1) == code.len() + 5);
        assert!(l.windows(2).all(|x| x[0].pc < x[1].pc));
        assert_eq!(run(&code), run(&l));
        assert!(run(&code)[128..168].iter().any(|x| *x != 0));
    }

    /// A round that asks for what the one before left in SCC: the loop begins behind that. A few rounds stay as they are.
    #[test]
    fn begins_where_scc_is_free() {
        let code = crate::decode_program(&program(30, true)).unwrap();
        let (l, found) = reroll(&code, &crate::analysis::analyze(&code, 2, 0)).unwrap();
        assert_eq!(code[found[0].from].name(), Some("s_load_dword"));
        assert_eq!(run(&code), run(&l));
        let code = crate::decode_program(&program(4, false)).unwrap();
        assert!(reroll(&code, &crate::analysis::analyze(&code, 2, 0)).is_none());
    }
}
