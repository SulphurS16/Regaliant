//! What the port needs of the PC it runs on: its window, its processors and their threads, how long the frames take. (Windows' part. Each
//! other system gets one of its own.)

pub mod cpus;
pub mod hitch;
pub mod pacing;
pub mod png;
pub mod threadcpu;
pub mod tune;
pub mod window;

/// The game's frames shown so far.
pub static FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
