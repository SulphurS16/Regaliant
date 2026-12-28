//! The PS5 graphics library's work done natively: the general part of the new renderer that knows
//! Sony's graphics interface (Agc), apart from the game's own parts (docs/rebuild/PLAN.md, section
//! 2, "Its parts"). It holds nothing of a game and nothing of Sony's: what the port's own versions
//! of the library's functions are asked, in the engine's thread and order.
//!
//! - [`tape`]: the commands as the engine records them, kept beside the place each takes in its
//!   command buffer, and copied for the renderer when the buffer is submitted. The renderer takes
//!   them from here instead of reading the command buffers back.
//! - [`space`]: the game's addresses as the card sees them (the full-native renderer, docs/native/
//!   PLAN.md section 3): its GPU memory imported where it lies as it is mapped, and the page table
//!   translated programs read it through.
//! - [`build`]: the submissions carried out on the card, on one queue in label order (WAITS.md), cut into pieces a
//!   crew records side by side (`record`), with [`regs`] (the registers the commands set) and [`programs`] (the game's programs translated in
//!   the full-native binding and made into pipelines).
//! - [`images`]: the game's textures as native images, numbered in their descriptors, and [`samplers`],
//!   its samplers the same way.
//! - [`keep`]: a stretch of frames kept on disk and drawn again without the game.
//! - [`bundles`]: the files a game brings its programs in, read.
//! - [`outline`]: which programs a game uses and how, without the programs: what a new player's first start makes ahead.
//! - [`guess`]: how those will be used that no test run has met.

pub mod bc7;
pub mod build;
pub mod bundles;
pub mod corners;
pub mod depths;
pub mod draws;
pub mod images;
pub mod keep;
pub mod known;
pub mod made;
mod mends;
pub mod guess;
pub mod outline;
pub mod places;
pub mod programs;
pub mod quick;
mod record;
pub use record::HANDS;
pub mod regs;
pub mod samplers;
pub mod space;
pub mod tape;
