//! `DS_HALF_DRAW_READCHECK=1` (a diagnosis of the frame builder's, `frame`): what a frame's commands
//! read of the pages its GPU writes in too (constants, descriptor tables, small read-only buffers),
//! as the CPU had it when each command was recorded, beside the card's words at the frame's end. Of
//! the other pages `Builder::stale_check` tells. A word the card has otherwise was the GPU's (a
//! buffer it wrote in this frame, a result of the current renderer's that landed there) or a fault
//! of `pages`.

use super::pages::{self, Pages};
use native::exec::Exec;
use std::collections::HashMap;

/// The largest read kept, in words.
const MOST: u32 = 16 << 10;
/// The lines a run writes about single reads, and the reads of a frame it names.
const LINES: u32 = 400;
const NAMED: usize = 8;

struct Read {
    a: u64,
    at: u32,
    n: u32,
    buffer: bool,
    prog: u64,
    sub: u64,
}

#[derive(Default)]
pub struct Reads {
    by: HashMap<(u64, u32, bool), u32>,
    list: Vec<Read>,
    /// The words, and of each whether the current renderer's GPU had written it last.
    words: Vec<u32>,
    theirs: Vec<bool>,
    lines: u32,
    /// Since the last summary: frames, those with a wrong word, reads, words, milliseconds.
    sums: (u32, u32, u64, u64, f64),
}

impl Reads {
    /// A command of program `prog` reads guest [a, a + 4 * n): kept as the CPU has it now, where the
    /// builder's GPU wrote in one of its pages. A read met before in the frame with other words
    /// counts with these.
    pub fn note(&mut self, pages: &Pages, prog: u64, sub: u64, a: u64, n: u32, buffer: bool) {
        let a = a & !3;
        if n == 0 || n > MOST || !pages.shared(a, 4 * n as u64) || !crate::gpu::cp::guest_readable(a, 4 * n as u64) {
            return;
        }
        // SAFETY: readable memory of the game's (checked first).
        let word = |k: u32| unsafe { std::ptr::read_volatile((a + 4 * k as u64) as *const u32) };
        if let Some(&i) = self.by.get(&(a, n, buffer)) {
            let r = &mut self.list[i as usize];
            let was = &mut self.words[r.at as usize..(r.at + n) as usize];
            if (0..n).any(|k| was[k as usize] != word(k)) {
                for (k, w) in was.iter_mut().enumerate() {
                    *w = word(k as u32);
                }
                pages::theirs(a, &mut self.theirs[r.at as usize..(r.at + n) as usize]);
                (r.prog, r.sub) = (prog, sub);
            }
            return;
        }
        let at = self.words.len() as u32;
        self.words.extend((0..n).map(word));
        self.theirs.resize(self.words.len(), false);
        pages::theirs(a, &mut self.theirs[at as usize..]);
        self.by.insert((a, n, buffer), self.list.len() as u32);
        self.list.push(Read { a, at, n, buffer, prog, sub });
    }

    /// The frame's end, its commands done: every read kept compared with the card.
    pub fn check(&mut self, ex: &mut Exec, pages: &Pages, frame: u64) {
        let t0 = std::time::Instant::now();
        self.by.clear();
        let mut list = std::mem::take(&mut self.list);
        let (words, theirs) = (std::mem::take(&mut self.words), std::mem::take(&mut self.theirs));
        list.sort_unstable_by_key(|r| (r.a, r.n));
        // (Reads near each other read back together.)
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for r in &list {
            let (a, b) = (r.a, r.a + 4 * r.n as u64);
            match runs.last_mut() {
                Some((x, n)) if a <= *x + *n + 16384 && b - *x <= 4 << 20 => *n = (*n).max(b - *x),
                _ => runs.push((a, b - a)),
            }
        }
        let card = match ex.read_mirror_many(&runs) {
            Ok(c) => c,
            Err(e) => {
                crate::warn!("half: frame builder: read check: frame {frame}: the card not read: {e}");
                return;
            }
        };
        // Wrong words: of constants and of buffers; of each those the CPU wrote last, those the
        // current renderer's GPU did, and those in a buffer the builder's GPU wrote in this frame.
        let mut wrong = [[0u64; 3]; 2];
        let mut named = 0;
        let mut k = 0;
        for r in &list {
            while runs[k].0 + runs[k].1 < r.a + 4 * r.n as u64 {
                k += 1;
            }
            let off = (r.a - runs[k].0) as usize;
            let has = |i: u32| {
                let o = off + 4 * i as usize;
                u32::from_le_bytes([card[k][o], card[k][o + 1], card[k][o + 2], card[k][o + 3]])
            };
            let mut first = None;
            for i in 0..r.n {
                let j = (r.at + i) as usize;
                if has(i) != words[j] {
                    let a = r.a + 4 * i as u64;
                    let why = if pages.written_now(a) { 2 } else { theirs[j] as usize };
                    wrong[r.buffer as usize][why] += 1;
                    if why == 0 || (why == 1 && !r.buffer) {
                        first = first.or(Some((i, a)));
                    }
                }
            }
            let Some((i, a)) = first else { continue };
            named += 1;
            if named <= NAMED && self.lines < LINES {
                self.lines += 1;
                let from = i.saturating_sub(2);
                let to = (from + 10).min(r.n);
                let c: Vec<u32> = (from..to).map(has).collect();
                let w = &words[(r.at + from) as usize..(r.at + to) as usize];
                let now: Vec<u32> = if crate::gpu::cp::guest_readable(r.a, 4 * r.n as u64) { (from..to).map(|i| unsafe { std::ptr::read_volatile((r.a + 4 * i as u64) as *const u32) }).collect() } else { Vec::new() };
                crate::info!("half: frame builder: read check: frame {frame}: {} of {:016x} (submission {}) at {:#x} ({} words), wrong from word {i}: from word {from} the card's {c:x?}, as recorded {w:x?}, now {now:x?}; {}", if r.buffer { "a buffer" } else { "constants" }, r.prog, r.sub, r.a, r.n, pages.word(a));
            }
        }
        let bad = wrong[0][0] + wrong[0][1] + wrong[1][0] > 0;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if bad && self.lines < LINES {
            self.lines += 1;
            crate::info!("half: frame builder: read check: frame {frame}: {} reads, {} words; wrong in {named} reads: of the constants {} words the CPU's, {} the current renderer's GPU's, {} in buffers the GPU wrote in this frame; of the buffers {}, {}, {}", list.len(), words.len(), wrong[0][0], wrong[0][1], wrong[0][2], wrong[1][0], wrong[1][1], wrong[1][2]);
        }
        let s = &mut self.sums;
        *s = (s.0 + 1, s.1 + bad as u32, s.2 + list.len() as u64, s.3 + words.len() as u64, s.4 + ms);
        if s.0 == 30 {
            let n = s.0 as f64;
            crate::info!("half: frame builder: read check: the last 30 frames to {frame}: {} with wrong words; {:.0} reads of {:.0} words a frame, {:.0} ms", s.1, s.2 as f64 / n, s.3 as f64 / n, s.4 / n);
            *s = Default::default();
        }
    }
}
