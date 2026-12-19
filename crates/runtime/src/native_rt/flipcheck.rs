//! `DS_HALF_DRAW_FLIPS=1` (a check of the frame builder's, `frame`, in continuous mode): the picture
//! of every flip, the builder's beside the current renderer's. Nine shots a run miss what comes and
//! goes within a frame or two (a flash of the exposure, a pass that read old data); this sees every
//! frame the player would.
//!
//! Each picture is reduced to the means of its 32x32 tiles and a half-size copy. A line a frame goes
//! to `half-frames/flips.csv`, the tiles of both to `half-frames/flips-*.bin` (what comes and goes is
//! looked for there, `local-data/scripts/half/flips.py`), and where the two part by more than
//! particles and jitter do, both half-size pictures to the run folder, the first dozen times.

use parking_lot::Mutex;
use std::collections::VecDeque;
use std::io::Write;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::OnceLock;

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::frame::beside() && !super::solo::on() && std::env::var("DS_HALF_DRAW_FLIPS").ok().as_deref() == Some("1"))
}

/// The tiles' side, in pixels of the picture.
const TILE: usize = 32;
/// A tile counts as off when a channel's mean differs by more than this (of 255).
const OFF: i32 = 12;
/// Pictures written: of frames with more than this share of their tiles off, this far apart, so
/// many times a run.
const SHARE: f64 = 0.02;
const APART: u64 = 20;
const TIMES: u32 = 12;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Who {
    Builder = 0,
    Current = 1,
}

struct Picture {
    frame: u64,
    w: usize,
    h: usize,
    /// The tiles' mean blue, green and red, row by row.
    tiles: Vec<[u8; 3]>,
    /// The picture at half its size, BGRA.
    half: Vec<u8>,
}

/// The pictures waiting for the other renderer's of their frame, a few of either.
static WAITING: Mutex<[VecDeque<Picture>; 2]> = Mutex::new([VecDeque::new(), VecDeque::new()]);

/// What two pictures of a frame differ by: the mean of each (of 255), the mean difference of their
/// tiles, the share of the tiles off, the tile farthest off (its column and row) and by how much.
#[derive(Debug, PartialEq)]
struct Parted {
    mean: [f64; 2],
    diff: f64,
    off: f64,
    worst: (usize, usize, i32),
}

fn reduce(frame: u64, w: usize, h: usize, bgra: &[u8]) -> Picture {
    let (cols, rows) = (w.div_ceil(TILE), h.div_ceil(TILE));
    let mut sums = vec![[0u32; 4]; cols * rows];
    for y in 0..h {
        let line = &bgra[4 * w * y..4 * w * (y + 1)];
        for (x, part) in line.chunks(4 * TILE).enumerate() {
            let s = &mut sums[(y / TILE) * cols + x];
            for p in part.chunks_exact(4) {
                s[0] += p[0] as u32;
                s[1] += p[1] as u32;
                s[2] += p[2] as u32;
            }
            s[3] += part.len() as u32 / 4;
        }
    }
    let tiles = sums.iter().map(|s| [0, 1, 2].map(|k| ((s[k] + s[3] / 2) / s[3].max(1)) as u8)).collect();
    let (hw, hh) = (w / 2, h / 2);
    let mut half = Vec::with_capacity(4 * hw * hh);
    for y in 0..hh {
        let (a, b) = (&bgra[4 * w * 2 * y..], &bgra[4 * w * (2 * y + 1)..]);
        for x in 0..hw {
            for k in 0..3 {
                let i = 8 * x + k;
                half.push(((a[i] as u32 + a[i + 4] as u32 + b[i] as u32 + b[i + 4] as u32 + 2) / 4) as u8);
            }
            half.push(255);
        }
    }
    Picture { frame, w, h, tiles, half }
}

fn part(a: &Picture, b: &Picture) -> Parted {
    let cols = a.w.div_ceil(TILE);
    let n = a.tiles.len().max(1) as f64;
    let (mut mean, mut diff, mut off, mut worst) = ([0f64; 2], 0f64, 0u32, (0, 0, 0));
    for (i, (x, y)) in a.tiles.iter().zip(&b.tiles).enumerate() {
        let mut most = 0;
        for k in 0..3 {
            let d = (x[k] as i32 - y[k] as i32).abs();
            most = most.max(d);
            diff += d as f64;
            mean[0] += x[k] as f64;
            mean[1] += y[k] as f64;
        }
        off += (most > OFF) as u32;
        if most > worst.2 {
            worst = (i % cols, i / cols, most);
        }
    }
    Parted { mean: mean.map(|m| m / n / 3.0), diff: diff / n / 3.0, off: off as f64 / n, worst }
}

/// A frame's picture, linear BGRA8 as shown (`frame` numbered as the builder's frames and the
/// current renderer's flips, both from the game's first).
pub fn picture(who: Who, frame: u64, w: u32, h: u32, bgra: &[u8]) {
    let (w, h) = (w as usize, h as usize);
    if w < TILE || h < TILE || bgra.len() < 4 * w * h {
        return;
    }
    let p = reduce(frame, w, h, bgra);
    keep_tiles(who, &p);
    let (mine, other) = (who as usize, 1 - who as usize);
    let q = {
        let mut g = WAITING.lock();
        match g[other].iter().position(|o| o.frame == frame && (o.w, o.h) == (w, h)) {
            Some(i) => {
                // (The frames before it had no pair.)
                g[other].drain(..i);
                g[other].pop_front()
            }
            None => {
                g[mine].push_back(p);
                if g[mine].len() > 6 {
                    g[mine].pop_front();
                }
                return;
            }
        }
    };
    let Some(q) = q else { return };
    let (b, c) = if who == Who::Builder { (&p, &q) } else { (&q, &p) };
    let d = part(b, c);
    static SEEN: AtomicU32 = AtomicU32::new(0);
    if SEEN.fetch_add(1, Relaxed) == 0 {
        crate::info!("half: frame builder: flips: every flip's picture compared with the current renderer's from frame {frame} on ({w}x{h}; DS_HALF_DRAW_FLIPS=1)");
    }
    let Some(dir) = crate::run_dir().map(|d| d.join("half-frames")) else { return };
    {
        static CSV: Mutex<Option<std::fs::File>> = Mutex::new(None);
        let mut g = CSV.lock();
        if g.is_none() {
            let _ = std::fs::create_dir_all(&dir);
            *g = std::fs::File::create(dir.join("flips.csv")).ok();
            if let Some(f) = g.as_mut() {
                let _ = writeln!(f, "frame,builder mean,current mean,mean difference of tiles,tiles off,worst column,worst row,worst difference");
            }
        }
        if let Some(f) = g.as_mut() {
            let _ = writeln!(f, "{frame},{:.2},{:.2},{:.3},{:.4},{},{},{}", d.mean[0], d.mean[1], d.diff, d.off, d.worst.0, d.worst.1, d.worst.2);
        }
    }
    if d.off <= SHARE {
        return;
    }
    static LAST: Mutex<(u64, u32)> = Mutex::new((0, 0));
    {
        let mut g = LAST.lock();
        if g.1 >= TIMES || (g.1 > 0 && frame < g.0 + APART) {
            return;
        }
        *g = (frame, g.1 + 1);
    }
    crate::info!("half: frame builder: flips: frame {frame}: {:.1}% of the tiles off, the means {:.1} beside {:.1}, the worst tile at {},{} by {}: both pictures kept", d.off * 100.0, d.mean[0], d.mean[1], d.worst.0 * TILE, d.worst.1 * TILE, d.worst.2);
    for (x, name) in [(b, "builder"), (c, "current")] {
        let rgba: Vec<u8> = x.half.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0], 255]).collect();
        let _ = std::fs::write(dir.join(format!("flip-{frame}-{name}.png")), crate::gpu::png::encode((x.w / 2) as u32, (x.h / 2) as u32, &rgba));
    }
}

/// The tiles of every picture: the frame, the columns and rows (u32 each), then three bytes a tile.
fn keep_tiles(who: Who, p: &Picture) {
    static FILES: [Mutex<Option<std::fs::File>>; 2] = [Mutex::new(None), Mutex::new(None)];
    let mut g = FILES[who as usize].lock();
    if g.is_none() {
        let Some(dir) = crate::run_dir().map(|d| d.join("half-frames")) else { return };
        let _ = std::fs::create_dir_all(&dir);
        *g = std::fs::File::create(dir.join(if who == Who::Builder { "flips-builder.bin" } else { "flips-current.bin" })).ok();
    }
    if let Some(f) = g.as_mut() {
        let mut out = Vec::with_capacity(12 + 3 * p.tiles.len());
        for v in [p.frame as u32, p.w.div_ceil(TILE) as u32, p.h.div_ceil(TILE) as u32] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        p.tiles.iter().for_each(|t| out.extend_from_slice(t));
        let _ = f.write_all(&out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture's tiles and half size, a partial tile at its edge counted by its own pixels.
    #[test]
    fn reduced() {
        let (w, h) = (80, 40);
        let mut px = vec![0u8; 4 * w * h];
        for y in 0..h {
            for x in 0..w {
                let i = 4 * (y * w + x);
                px[i..i + 4].copy_from_slice(&[10, if x >= 64 { 200 } else { 20 }, (y >= 32) as u8 * 90, 255]);
            }
        }
        let p = reduce(7, w, h, &px);
        assert_eq!(p.tiles, [[10, 20, 0], [10, 20, 0], [10, 200, 0], [10, 20, 90], [10, 20, 90], [10, 200, 90]]);
        assert_eq!((p.frame, p.half.len()), (7, 4 * 40 * 20));
        assert_eq!(p.half[..4], [10, 20, 0, 255]);
    }

    /// Where two pictures part, and by how much.
    #[test]
    fn parted() {
        let (w, h) = (96, 64);
        let a = reduce(1, w, h, &vec![50u8; 4 * w * h]);
        assert_eq!(part(&a, &a), Parted { mean: [50.0, 50.0], diff: 0.0, off: 0.0, worst: (0, 0, 0) });
        let mut px = vec![50u8; 4 * w * h];
        for y in 32..64 {
            for x in 64..96 {
                px[4 * (y * w + x) + 1] = 80;
            }
        }
        let d = part(&a, &reduce(1, w, h, &px));
        assert_eq!(d.worst, (2, 1, 30));
        assert!((d.off - 1.0 / 6.0).abs() < 1e-9 && (d.diff - 30.0 / 18.0).abs() < 1e-9, "{d:?}");
    }
}
