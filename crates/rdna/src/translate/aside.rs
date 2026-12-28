//! Registers a compute program puts aside in group memory.
//!
//! A program that is out of vector registers writes some of them into group memory, each lane at a place of its own (`ds_write_addtid_b32`: M0 and the instruction's offset say where the wave's
//! row begins, a lane's number which dword of it is its own), and fetches them again later. No lane ever looks at another's. Taken for memory the lanes share, such a program ran in lockstep, each
//! invocation doing the work of two lanes (`Spec::wave_sg`): twice the code, three times the driver's time to compile it, twice the registers, and each of these reads and writes waited for the other
//! lanes. 263 of the game's compute programs do nothing else with group memory, nearly all of its largest effects among them (2026-12-28). Here such a register stays one, a variable of the lane's own,
//! and the program is run like those with registers enough: on the card up to sixteen times as fast.
//! (After another port of the owner's: docs/PROVENANCE.md.)

use super::{writes_sgpr, Spec, Stage};
use crate::uniform::Cfg;
use crate::{Enc, Inst, OP_LITERAL, OP_M0};

/// What M0 is after `i`, `before` it (None: not known).
fn m0_after(i: &Inst, before: Option<u32>) -> Option<u32> {
    let name = i.name().unwrap_or("");
    if name.starts_with("s_movrel") {
        return None;
    }
    if !writes_sgpr(i, OP_M0) {
        return before;
    }
    let v = match (name, i.ssrc0()) {
        ("s_movk_i32", _) => i.simm16() as i16 as i32 as u32,
        ("s_mov_b32", s @ 128..=192) => s as u32 - 128,
        ("s_mov_b32", OP_LITERAL) => i.lit?,
        _ => return None,
    };
    // (The hardware takes its low 16 bits.)
    (v < 0x1_0000).then_some(v)
}

/// What M0 is at the beginning of each block, on every way there (None: not known, or not the same).
fn m0_at(code: &[Inst], cfg: &Cfg) -> Vec<Option<u32>> {
    // (Outer None: nobody has come there yet.)
    let mut at: Vec<Option<Option<u32>>> = vec![None; cfg.starts.len()];
    at[0] = Some(None);
    let mut work = vec![0];
    while let Some(b) = work.pop() {
        let end = code[cfg.starts[b]..cfg.end(b)].iter().fold(at[b].flatten(), |m, i| m0_after(i, m));
        for &t in cfg.succ[b].iter().filter(|&&t| t != cfg.exit()) {
            let new = match at[t] {
                None => end,
                Some(old) => old.filter(|_| old == end),
            };
            if at[t] != Some(new) {
                at[t] = Some(new);
                work.push(t);
            }
        }
    }
    at.into_iter().map(|x| x.flatten()).collect()
}

/// The rows a program puts registers aside in, by the instructions that write and read them (their pc). None: it has none, or does more with group memory than that.
///
/// All of this has to hold: the group is one wave (several would use the same rows), every instruction with group memory is one of these two, M0 is a constant at each, whichever way leads there, each
/// row begins at a multiple of a whole row's bytes, so that no two share a dword, and lies in the group's memory (what is written past it is lost on the console).
pub fn aside(code: &[Inst], spec: &Spec) -> Option<crate::HashMap<u32, u32>> {
    let lanes = if spec.wave64 { 64 } else { 32 };
    if spec.stage != Stage::Compute || spec.cs_local_size.iter().map(|&x| x.max(1)).product::<u32>() > lanes || !code.iter().any(|i| i.enc == Enc::Ds) {
        return None;
    }
    let (row, held) = (4 * lanes, ((spec.cs_rsrc2 >> 15) & 0x1FF) * 512);
    let cfg = Cfg::new(code);
    let at = m0_at(code, &cfg);
    let mut out = crate::HashMap::default();
    for (b, &m) in at.iter().enumerate() {
        let mut m0 = m;
        for i in &code[cfg.starts[b]..cfg.end(b)] {
            // (A buffer's words sent straight into group memory.)
            if i.enc == Enc::Mubuf && i.w0 >> 16 & 1 != 0 {
                return None;
            }
            if i.enc == Enc::Ds && !i.ds_gds() {
                match i.name().unwrap_or("") {
                    "ds_write_addtid_b32" | "ds_read_addtid_b32" => {
                        let at = m0? + (i.ds_offset0() | i.ds_offset1() << 8);
                        if at % row != 0 || at + row > held {
                            return None;
                        }
                        out.insert(i.pc, at / row);
                    }
                    // (Between lanes, without memory.)
                    "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32" => {}
                    _ => return None,
                }
            }
            m0 = m0_after(i, m0);
        }
    }
    (!out.is_empty()).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ds(name: &str, offset: u32, d0: u32, vdst: u32) -> [u32; 2] {
        let op = crate::tables::DS.iter().find(|x| x.1.split('/').next() == Some(name)).unwrap().0 as u32;
        [0x36 << 26 | op << 18 | offset, vdst << 24 | d0 << 8]
    }
    /// s_movk_i32 m0, k
    fn m0(k: u16) -> u32 {
        0xB000_0000 | 124 << 16 | k as u32
    }
    const END: u32 = 0xBF81_0000;

    fn of(words: &[u32], threads: u32, blocks: u32) -> Option<Vec<(u32, u32)>> {
        let code = crate::decode_program(words).unwrap();
        let mut spec = super::super::tests::cs_spec([threads, 1, 1]);
        spec.cs_rsrc2 = blocks << 15;
        aside(&code, &spec).map(|m| {
            let mut v: Vec<_> = m.into_iter().collect();
            v.sort();
            v
        })
    }

    #[test]
    fn only_rows_of_a_lanes_own() {
        let (w, r) = (ds("ds_write_addtid_b32", 0x100, 3, 0), ds("ds_read_addtid_b32", 0x100, 0, 4));
        let two = [m0(0), w[0], w[1], m0(0x100), r[0], r[1], END];
        // (One granule is 512 bytes: two rows of 64 lanes.)
        assert_eq!(of(&two, 64, 2), Some(vec![(4, 1), (16, 2)]));
        assert_eq!(of(&two, 64, 1), None, "the second row lies past the group's memory");
        assert_eq!(of(&two, 128, 2), None, "two waves share the rows");
        assert_eq!(of(&[w[0], w[1], END], 64, 2), None, "M0 not known");
        assert_eq!(of(&[m0(4), w[0], w[1], END], 64, 2), None, "rows that overlap");
        let other = ds("ds_write_b32", 0, 3, 0);
        assert_eq!(of(&[m0(0), w[0], w[1], other[0], other[1], END], 64, 2), None, "memory the lanes share");
        assert_eq!(of(&[m0(0), END], 64, 2), None, "nothing put aside");
        // M0 from the block before: s_branch to the next instruction; and where one of two ways sets another.
        assert_eq!(of(&[m0(0), 0xBF82_0000, w[0], w[1], END], 64, 2), Some(vec![(8, 1)]));
        let execz = |n: u32| 0xBF88_0000 | n;
        assert_eq!(of(&[m0(0), execz(1), m0(0), w[0], w[1], END], 64, 2), Some(vec![(12, 1)]));
        assert_eq!(of(&[m0(0), execz(1), m0(0x100), w[0], w[1], END], 64, 2), None);
        // Around a loop that leaves another one behind.
        let back = |n: i16| 0xBF89_0000 | n as u16 as u32;
        assert_eq!(of(&[m0(0), w[0], w[1], back(-3), END], 64, 2), Some(vec![(4, 1)]));
        assert_eq!(of(&[m0(0), w[0], w[1], m0(0x100), back(-4), END], 64, 2), None);
    }
}
