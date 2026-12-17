//! The PS5 graphics library's work done natively: the general part of the new renderer that knows
//! Sony's graphics interface (Agc), apart from the game's own parts (docs/rebuild/PLAN.md, section
//! 2, "Its parts"). It holds nothing of a game and nothing of Sony's: what the port's own versions
//! of the library's functions are asked, in the engine's thread and order.
//!
//! - [`tape`]: the commands as the engine records them, kept beside the place each takes in its
//!   command buffer, and copied for the renderer when the buffer is submitted. The renderer takes
//!   them from here instead of reading the command buffers back.

pub mod tape;
