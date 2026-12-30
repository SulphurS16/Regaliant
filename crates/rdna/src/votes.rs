//! Votes: what all lanes of a wave say, put together by the lanes themselves.
//!
//! A program that draws pixels of several pictures or lamps at once has each lane set the bit of the one it needs, and goes round once for each bit that any lane has set. For that the console's compiler
//! switches all lanes on, those that have no pixel as well: they say 0 and hand on what the others say, a row of 16 by steps of 1, 2, 4 and 8, the other row of the half by `v_permlanex16_b32`. Then the last
//! lane of each half is read, 31 and 63.
//!
//! On a PC a lane without a pixel takes part in nothing. Carried out step by step a vote is lost as soon as lane 31 has none. And where a group has 64 lanes, as AMD's cards have them for pixels, lane 63 was looked for
//! within 32 until 2026-12-30, so the upper half was never heard. Whoever isn't heard gets no round of its own, and what it needed is read from a wrong place: 66 of 116 colours of the haze's program, as AMD's own
//! instructions for it have it, and none since. (Not what made squares and discs of haze and ripples on an RX 6750 XT: docs/native/AGC.md 57.)
//!
//! So a vote is what the card has an operation for: the OR of all its lanes (`translate::T::voted`). Of the game's 2,984 drawing programs 37 ask lanes outside their own block of 2x2 pixels, all of them in this form, 124
//! times: the five for the effects, those for the water, eleven see-through materials (`agc`'s `votes`).

use crate::spare::touches;
use crate::{Enc, Ext, HashSet, Inst, OP_EXEC_LO, OP_VGPR0};

/// The instructions of a program's votes, by where they stand.
#[derive(Default, Debug, PartialEq)]
pub struct Votes {
    /// The first step: the register holds what each lane says here, 0 in those that say nothing.
    pub first: HashSet<u32>,
    /// The steps behind it, with nothing left to do.
    pub rest: HashSet<u32>,
    /// Where the last lanes' registers are read: any lane has it.
    pub reads: HashSet<u32>,
}

/// `v_or_b32 v, v, v` with the other one's of the lane `by` before it in its row; nothing where there is none.
fn step(i: &Inst, by: u32) -> Option<u16> {
    let Ext::Dpp16(d) = i.ext else { return None };
    let v = i.vdst();
    // (The register, how far, neither the lanes that are off nor zeros in their place, no sign taken off or turned round, all rows and banks.)
    let same = d == v as u32 | (0x110 + by) << 8 | 0xFF << 24;
    (i.base_name() == Some("v_or_b32") && i.enc == Enc::Vop2 && same && i.src(1) == OP_VGPR0 + v).then_some(v)
}

pub fn votes(code: &[Inst], wave64: bool) -> Votes {
    let mut out = Votes::default();
    let mut starts: HashSet<u32> = code.iter().filter_map(|i| i.branch_target()).collect();
    starts.extend(code.windows(2).filter(|w| w[0].branch_target().is_some() || w[0].is_endpgm()).map(|w| w[1].pc));
    for k in 0..code.len() {
        if let Some((rest, reads)) = step(&code[k], 1).and_then(|v| vote(code, &starts, wave64, k, v)) {
            out.first.insert(code[k].pc);
            out.rest.extend(rest);
            out.reads.extend(reads);
        }
    }
    out
}

/// The vote whose first step is `code[k]`, in register `v`: its other steps and its reads. None: something is otherwise than in those the game has.
fn vote(code: &[Inst], starts: &HashSet<u32>, wave64: bool, k: usize, v: u16) -> Option<(Vec<u32>, Vec<u32>)> {
    let exec = |i: &Inst| crate::wavemask::given(i, wave64).contains(&(OP_EXEC_LO as usize)) || i.base_name().is_some_and(|n| n.starts_with("v_cmpx") || n.contains("saveexec") || n.contains("wrexec"));
    // Before it: all lanes on, then what each says, 0 where it says nothing.
    let mut says = false;
    let mut j = k;
    loop {
        if starts.contains(&code[j].pc) {
            return None;
        }
        j = j.checked_sub(1)?;
        let i = &code[j];
        if exec(i) {
            // (What it is given, EXEC itself or the mask of the lanes that came this far, holds all that are on: with the others beside it these are all.)
            if !says || i.base_name() != Some("s_orn2_saveexec_b64") {
                return None;
            }
            break;
        }
        let (takes, gives) = touches(i, wave64, v)?;
        if gives && !says {
            says = i.base_name() == Some("v_cndmask_b32") && matches!(i.ext, Ext::None) && i.src(0) == 128;
            if !says {
                return None;
            }
        } else if takes && !says {
            return None;
        }
    }
    // The other steps, in their order.
    let (mut rest, mut reads, mut other) = (Vec::new(), Vec::new(), None);
    for i in &code[k + 1..] {
        if starts.contains(&i.pc) {
            break;
        }
        let n = rest.len();
        match n {
            0..=2 if step(i, 2 << n) == Some(v) => {
                rest.push(i.pc);
                continue;
            }
            3 if i.base_name() == Some("v_permlanex16_b32") && i.src(0) == OP_VGPR0 + v && i.src(1) == 193 && i.src(2) == 193 && i.vdst() != v => {
                other = Some(i.vdst());
                rest.push(i.pc);
                continue;
            }
            4 if i.base_name() == Some("v_or_b32") && matches!(i.ext, Ext::None) && i.vdst() == v => {
                let (a, b) = (i.src(0), i.src(1));
                let (v, t) = (OP_VGPR0 + v, OP_VGPR0 + other?);
                if (a, b) != (v, t) && (a, b) != (t, v) {
                    return None;
                }
                rest.push(i.pc);
                continue;
            }
            _ => {}
        }
        // (With all steps done: the last lane of either half, by whoever reads it.)
        if n == 5 && i.base_name() == Some("v_readlane_b32") && i.src(0) == OP_VGPR0 + v {
            if !matches!(i.src(1), 159 | 191) {
                return None;
            }
            reads.push(i.pc);
            continue;
        }
        if n < 5 && exec(i) {
            return None;
        }
        let (takes, gives) = touches(i, wave64, v)?;
        if takes || n < 5 && gives {
            return None;
        }
        if gives {
            break;
        }
    }
    (rest.len() == 5 && !reads.is_empty()).then_some((rest, reads))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All lanes on (s_orn2_saveexec_b64 vcc, exec), what each says (v_cndmask_b32 v17, 0, v16, s[4:5]), v_or_b32 v17 with the lane 1, `second`, 4 and 8 before it, the other row (v_permlanex16_b32 v16, v17, -1, -1;
    /// v_or_b32 v17, v17, v16), s_mov_b64 exec, vcc, then v_readlane_b32 s4, v17, 31 and s5, v17, `last`, s_or_b32 s6, s4, s5; s_endpgm.
    fn vote_of(second: u32, last: u32) -> Vec<u32> {
        let step = |by: u32| [0x3822_22FA, 0xFF00_0011 | (0x110 + by) << 8];
        [&[0xBEEA_287E, 0xD501_0011, 0x0012_2080][..], &step(1), &step(second), &step(4), &step(8), &[0xD778_1010, 0x0305_8311, 0x3822_2111, 0xBEFE_046A, 0xD760_0004, 0x0001_3F11, 0xD760_0005, 0x111 | (128 + last) << 9, 0x8806_0504, 0xBF81_0000]].concat()
    }

    #[test]
    fn a_vote_is_found_with_its_steps_and_reads() {
        let code = crate::decode_program(&vote_of(2, 63)).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.base_name().unwrap_or("?")).collect();
        assert_eq!(names, ["s_orn2_saveexec_b64", "v_cndmask_b32", "v_or_b32", "v_or_b32", "v_or_b32", "v_or_b32", "v_permlanex16_b32", "v_or_b32", "s_mov_b64", "v_readlane_b32", "v_readlane_b32", "s_or_b32", "s_endpgm"]);
        let at = |k: usize| code[k].pc;
        let v = votes(&code, true);
        assert_eq!(v, Votes { first: [at(2)].into_iter().collect(), rest: (3..8).map(at).collect(), reads: [at(9), at(10)].into_iter().collect() });
    }

    /// Steps of another width, another lane read, a way that leads into its middle: nothing is taken for what it isn't.
    #[test]
    fn what_only_looks_like_a_vote_stays_as_it_is() {
        for words in [vote_of(3, 63), vote_of(2, 62)] {
            assert_eq!(votes(&crate::decode_program(&words).unwrap(), true), Votes::default());
        }
        // (s_cbranch_scc0 to the third step, before all of it.)
        let words = [&[0xBF84_0007][..], &vote_of(2, 63)].concat();
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[0].branch_target(), Some(code[5].pc));
        assert_eq!(votes(&code, true), Votes::default());
    }
}
