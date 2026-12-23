//! What is known of this game's programs by reading them: the game's own part of this crate (the next game brings another).
//!
//! **How a program's waves are run.** The console runs most compute programs in waves of 64 lanes. A program whose lanes look at each
//! other is translated so that one of our lanes stands for two of its (`rdna::translate::Spec::wave_sg`): exact, at twice the registers.
//! Some only look at each other to share work, and give the same result lane by lane or in waves of 32. Which do was found by reading
//! them, checked against the reference interpreter and by pictures (docs/DIAGNOSTICS.md, `tune per_lane`), and measured for the released
//! renderer: per lane the lighting takes half the registers and a fifth less time. These forms rely on what the driver does with lanes
//! that are off (reads of them, votes), so they are taken only where that was seen right (`gpu::Caps::lanes_seen`).

use rdna::translate::Spec;

/// A form a compute program can be translated in instead of the one its code asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// Each lane by itself, branches decided for 32 at a time (`Spec::per_lane`, `Spec::lane_votes`).
    Lanes,
    /// Its lanes don't go in step (`Spec::lockstep_off`).
    Loose,
    /// Two waves of 32 for one of 64 (`Spec::sg_waves`).
    Halves,
}

/// By [`id`].
const FORMS: [(u64, Form); 8] = [
    // The deferred lighting's tiled passes: masks of lights per cluster, joined across the wave and gone through bit by bit, each
    // lane's own tests inside.
    (0xb65e_e39a_31c6_fa92, Form::Lanes),
    (0xbf04_60d4_7979_f8d3, Form::Lanes),
    (0x61c6_38df_4c69_edb5, Form::Lanes),
    (0xa91a_ab21_188b_3a2a, Form::Lanes),
    // The fog's volume: the same walks, two loops over differing values, group memory by lane.
    (0xcb83_739f_ea04_1817, Form::Lanes),
    // The light probes' update: differences between neighbours, a loop over differing values, the same walk.
    (0x7761_ec89_6045_ec47, Form::Loose),
    // The probes' tree swept and filled again: appends and sums by wave.
    (0xb406_602d_7ad8_fe58, Form::Halves),
    (0x7f89_1d6a_4856_4598, Form::Halves),
];

/// The engine's copy, by the digest of its words (`programs::digest_words`): dword i of its second buffer becomes dword i % n of its
/// first, for i below the first dword of its third, n the second one there (0x912e60 and 0x914e10 bind it). The recorder has the card
/// copy by itself.
pub const COPY: u128 = 0x5d522caa68d3a65a84693680d2bfe6f9;

/// A program's name in the lists here: FNV-1a of its bytes up to its first s_endpgm (the released renderer's names).
pub fn id(code: &[u32]) -> u64 {
    let n = code.iter().position(|&w| w == 0xBF81_0000).map_or(code.len(), |i| i + 1);
    code[..n].iter().flat_map(|w| w.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

/// The form of the compute program `code` into `spec`, where it has one here.
pub fn apply(code: &[u32], insts: &[rdna::Inst], spec: &mut Spec) {
    let n = id(code);
    match FORMS.iter().find(|x| x.0 == n).map(|x| x.1) {
        Some(Form::Lanes) => (spec.per_lane, spec.lane_votes) = (true, true),
        Some(Form::Loose) => spec.lockstep_off = true,
        Some(Form::Halves) => spec.sg_waves = true,
        None => {}
    }
    // (Appends counted for the whole wave are counted for 32 lanes at a time, where all of the program's are of that form.)
    spec.sg_appends = rdna::translate::has_append(insts);
}
