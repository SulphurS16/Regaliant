//! What is known of this game's programs by reading them: the game's own part of this crate (the next game brings another).
//!
//! **How a program's waves are run.** The console runs most compute programs in waves of 64 lanes. A program whose lanes look at each
//! other is translated so that one of our lanes stands for two of its (`rdna::translate::Spec::wave_sg`): exact, at twice the registers.
//! Some only look at each other to share work, and give the same result lane by lane or in waves of 32. Which do was found by reading
//! them, checked against the reference interpreter and by pictures (docs/DIAGNOSTICS.md, `tune per_lane`), and measured for the released
//! renderer: per lane the lighting takes half the registers and a fifth less time. These forms rely on what the driver does with lanes
//! that are off (reads of them, votes), so they are taken only where that was seen right (`gpu::Caps::lanes_seen`).

use rdna::translate::{Mend, Spec};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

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

/// The deferred lighting's tiled passes (`runtimelightingcompute`): masks of lights per cluster, joined across the wave and gone through
/// bit by bit, each lane's own tests inside. The first two of its variants were read and checked, 0xb65e and 0xbf04; all 33 do exactly
/// the same between lanes (counted operation by operation, 2026-12-23) with more kinds of light and surface around it, and some keep
/// scalars in lanes of a register, which every form keeps apart (`rdna::translate`'s lane slots). The big ones compile in 2.7 s so,
/// in 9.1 otherwise, to half the code.
const LIGHTING: [u64; 33] = [
    0x085a_dcff_114a_b306, 0x1467_20a7_c3b3_e2f0, 0x2a1b_301a_b87a_403d, 0x2dd1_191c_5385_6895,
    0x442b_d1c8_d773_1080, 0x46a9_f4f3_49ea_0ba6, 0x4f73_c915_2c4c_9461, 0x51eb_7a01_a7c5_a459,
    0x55fc_8ffc_ac11_a370, 0x5a09_d0bc_d1f9_c2ca, 0x5a25_fd86_36d8_bcb7, 0x5abb_e265_8e60_ecbc,
    0x63b6_f1d1_3787_7290, 0x63d7_f222_4b42_a0e5, 0x663e_e480_1253_6f10, 0x721e_8588_7105_d82a,
    0x74ff_b081_6517_495b, 0x8352_ab36_e6b8_0c00, 0x8844_fc6f_2c27_29ad, 0x8925_dcd0_d51f_cd2d,
    0x8a29_5ad9_17ac_d06d, 0x8ef3_c2ca_a214_20a3, 0x8fa7_843e_fbb8_8e5d, 0xa314_fb12_a1d6_3dbd,
    0xa8d4_58ca_fdf0_f1d6, 0xb65e_e39a_31c6_fa92, 0xbbc2_fdeb_211c_4156, 0xbf04_60d4_7979_f8d3,
    0xc079_054f_73db_58b5, 0xc7ce_dd70_69d0_a80a, 0xc9bd_d47e_60e3_1e8f, 0xf22f_a56d_c59a_3bfe,
    0xf820_955b_ea13_3c34,
];

/// By [`id`].
const FORMS: [(u64, Form); 7] = [
    (0x61c6_38df_4c69_edb5, Form::Lanes),
    (0xa91a_ab21_188b_3a2a, Form::Lanes),
    // The fog's volume, its two large variants alike: the same walks, two loops over differing values, group memory by lane.
    (0xcb83_739f_ea04_1817, Form::Lanes),
    (0xa559_cf6a_e5da_9695, Form::Lanes),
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

/// The engine's many small jobs, by [`id`]: a frame of the courtyard has some 1,270 dispatches of which these are 690, most of them of one to forty groups in rows of up to 128 without a barrier between
/// them. The recorder gathers those of a program up to the next barrier and has the card do them as one (`rdna::translate::Spec::many`): each costs the card half a microsecond and more to begin and end,
/// whatever it does, and its commands as much as a large one's. (The owner's other ports do the same.)
const MANY: [u64; 23] = [
    // How large the particles' indirect dispatches are; their lists cleared, and what sorting them needs.
    0xc670_b7e0_e9eb_4552, 0x0f28_4aca_7109_9213, 0x682a_c920_b605_9195,
    // Particles against the world: which triangles are near, and those one by one.
    0xb9da_726a_15fd_f855, 0xcca8_de48_5a4b_b557,
    // Skins, and what else gives meshes their shape; the directions of surfaces after that.
    0x14c5_fcdc_e630_60fc, 0xb4e6_5aa1_682c_5b9b, 0xbd5f_7d3e_544b_34cb, 0xfbb5_8b62_141c_be22, 0x7378_180a_550a_36aa, 0x98fd_9a7c_5b6e_658f,
    0x1d91_0888_28a4_a2ec, 0xa240_7c24_1e3b_2667, 0x7b23_5da7_7e83_50a6, 0xb559_ac01_196f_e5b0, 0xc2b0_896e_fdb3_94dd,
    // Which of a mesh's instances are drawn; the decals; hairs.
    0x4a38_2e13_87a3_6657, 0xa451_ee41_2d10_a29e, 0xcff6_9411_f7bc_7f7c, 0x2b34_9d15_b02c_e00e, 0xba3c_8ba8_5510_a636, 0x344e_573f_1c14_1b55, 0x7c54_da50_8f52_90a4,
];

/// Whether the program is made to do many dispatches as one.
pub fn many(code: &[u32]) -> bool {
    MANY.contains(&id(code))
}

/// A program's name in the lists here: FNV-1a of its bytes up to its first s_endpgm (the released renderer's names).
pub fn id(code: &[u32]) -> u64 {
    let n = code.iter().position(|&w| w == 0xBF81_0000).map_or(code.len(), |i| i + 1);
    code[..n].iter().flat_map(|w| w.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

/// Programs that take a number for each frame however long that is, by [`id`], and which of their numbers. The console plays at 60 frames a second, and what they move goes as far in a second as there
/// at any rate now. (Found by reading them and by stepping them at several rates, 2026-12-26: docs/native/ENGINE.md, "What goes by the frame".)
///
/// - **Grass and plants pressed down** (`vgdisplacement_update`): how far a plant leans goes a tenth of the way a frame, its weight keeps four fifths, what it swings back by is made up by a tenth. At
///   240 frames a second they snapped flat, and swung back wider.
/// - **Water** (`water-simulation/cs_update_*`, six of them): the wet line above it, its height, its speed and what pushes it are kept in few bits and cut off, so something is lost in every step. At
///   240 the line went down twice as fast, and the water rose around whatever stood still in it. The last program is the tracks in soft ground, which filled up more than twice as fast.
/// - **Birds** (`crow_swarm`, those of the opening scene, `oldone_birds_01`): their wings went on by so much a frame, four times as fast at 240. **The ring of dust** of a body that falls went up to 1.7 times as far.
use crate::mends::MENDS;

/// How many of the console's frames the one under way lasts (f32 bits), told by the game's side.
static FRAME: AtomicU32 = AtomicU32::new(0x3F80_0000);
/// Its number.
static FRAMES: AtomicU32 = AtomicU32::new(0);
pub fn frame(k: f32) {
    FRAME.store(if k.is_finite() { k.clamp(0.01, 8.0) } else { 1.0 }.to_bits(), Relaxed);
    FRAMES.fetch_add(1, Relaxed);
}
/// What the data of a program with such numbers ends with.
pub(crate) fn frame_words() -> [u32; rdna::translate::MEND_WORDS as usize] {
    [FRAME.load(Relaxed), FRAMES.load(Relaxed)]
}

/// Registers a program picks by a number of its own, by [`id`]: the first, and the one behind the last. They lie in the driver's own memory, as many for every lane the card can run, and the driver keeps
/// room for the greediest program there is: 2 KiB a lane, 387 MiB on an RTX 4090, when all 256 lay there, for the two programs of the game that pick any. The other one names 21 registers.
///
/// The texture compressor (`compressed`, BC7) picks among its 16 texels' four values (0 to 63, by a texel's number times four or by its channel), its end points (64 to 79 by up to 3 times four, 80 to 87 by
/// up to 3) and a row of four sums (88 to 91). It names 183.
const PICKS: [(u64, (u32, u32)); 1] = [(0xa8aa_ef81_01f8_eee1, (0, 92))];
pub fn picks(code: &[u32]) -> Option<(u32, u32)> {
    let n = id(code);
    PICKS.iter().find(|x| x.0 == n).map(|x| x.1)
}

/// Compute programs whose translation got better since 0.3.1, by their words and [`id`]: what a player's store has of them is made anew, and nothing else (`programs::made_as`). Both for `picks`.
const AGAIN: [(usize, u64); 2] = [(7438, 0xa8aa_ef81_01f8_eee1), (165, 0x8495_5f56_d700_54eb)];
pub fn again(code: &[u32]) -> bool {
    AGAIN.iter().any(|x| x.0 == code.len()) && AGAIN.iter().any(|x| *x == (code.len(), id(code)))
}

/// Pixel programs whose translation got better since 0.3.1: the 37 with votes of all lanes (`rdna::votes`), by the words of a vote's first step. What a player's store has of their pipelines is made anew, and
/// nothing else (`programs::Programs::made_as`).
pub fn asks(code: &[u32]) -> bool {
    code.windows(2).any(|w| w[0] & 0xFE00_01FF == 0x3800_00FA && w[1] >> 8 & 0x1FF == 0x111)
}

/// Whether a program has such numbers.
pub fn is_mended(code: &[u32]) -> bool {
    !mends(code).is_empty()
}
pub fn mends(code: &[u32]) -> Vec<Mend> {
    let n = id(code);
    MENDS.iter().find(|x| x.0 == n).map_or(Vec::new(), |x| x.1.to_vec())
}

/// The form of the compute program `code` into `spec`, where it has one here.
pub fn apply(code: &[u32], insts: &[rdna::Inst], spec: &mut Spec) {
    let n = id(code);
    match FORMS.iter().find(|x| x.0 == n).map(|x| x.1).or(LIGHTING.contains(&n).then_some(Form::Lanes)) {
        Some(Form::Lanes) => (spec.per_lane, spec.lane_votes) = (true, true),
        Some(Form::Loose) => spec.lockstep_off = true,
        Some(Form::Halves) => spec.sg_waves = true,
        None => {}
    }
    // (Appends counted for the whole wave are counted for 32 lanes at a time, where all of the program's are of that form.)
    spec.sg_appends = rdna::translate::has_append(insts);
}
