//! A stretch of frames kept on disk, and drawn again without the game (docs/native/TESTING.md): for
//! pictures and speed worked on offline.
//!
//! Kept at a flip, with the card idle: the game's memory the card sees, every image's pixels with its
//! numbers, the samplers, the queues' registers and where their walks are. Then step by step: what
//! changed in memory since the last step and the submissions that came, the builder waiting for the
//! card and for the game to settle between them, so that each step's memory is what its submissions
//! found. The files hold the game's data: they stay in local-data, never published.
//!
//! - `frame.bin`: everything but the bytes ([`Kept`]).
//! - `memory.bin`: the memory, in pieces of at most 1 MiB, compressed: {address, length, compressed
//!   length, bytes}; pieces of zeros and the pixels of textures loaded from files are left out (their
//!   images hold them).
//! - `images.bin`: every image's levels, compressed, in `frame.bin`'s order.
//! - `steps.bin`: the changed memory of every step, in the same pieces.

use crate::images::{Images, Tex};
use crate::space::Space;
use crate::tape::Snapshot;
use gpu::{Access, Gpu, Region};
use parking_lot::Mutex;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const MAGIC: u32 = 0x4B46_4752;
const VERSION: u32 = 1;
const PAGE: usize = 4096;
/// The largest piece of memory written as one.
const PIECE: usize = 1 << 20;
/// Threads that compress and hash.
const CREW: usize = 6;

/// Numbers and bytes into a buffer, little-endian.
#[derive(Default)]
pub struct Out(pub Vec<u8>);

impl Out {
    pub fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn words(&mut self, w: &[u32]) {
        self.u32(w.len() as u32);
        for &x in w {
            self.u32(x);
        }
    }
    pub fn bytes(&mut self, b: &[u8]) {
        self.u64(b.len() as u64);
        self.0.extend_from_slice(b);
    }
}

/// The same read back; None past the end.
pub struct In<'a>(pub &'a [u8]);

impl<'a> In<'a> {
    pub fn u32(&mut self) -> Option<u32> {
        let (a, b) = self.0.split_at_checked(4)?;
        self.0 = b;
        Some(u32::from_le_bytes(a.try_into().ok()?))
    }
    pub fn u64(&mut self) -> Option<u64> {
        let (a, b) = self.0.split_at_checked(8)?;
        self.0 = b;
        Some(u64::from_le_bytes(a.try_into().ok()?))
    }
    pub fn words(&mut self) -> Option<Vec<u32>> {
        let n = self.u32()? as usize;
        let (a, b) = self.0.split_at_checked(4 * n)?;
        self.0 = b;
        Some(a.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    pub fn bytes(&mut self) -> Option<&'a [u8]> {
        let n = self.u64()? as usize;
        let (a, b) = self.0.split_at_checked(n)?;
        self.0 = b;
        Some(a)
    }
}

/// An image as kept: its maker's descriptor, how it was made, its number and its other looks' numbers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KeptImage {
    pub t: [u32; 8],
    /// 0 sampled, 1 colour, 2 depth.
    pub kind: u32,
    pub written: bool,
    pub stencil: u64,
    pub first: u32,
    /// {the descriptor asked for, 1 for the stencil plane, its number}.
    pub looks: Vec<([u32; 8], bool, u32)>,
    /// So many of its largest levels weren't loaded: they aren't in `images.bin`.
    pub drop: u32,
    /// Its image's own size, where that isn't its descriptor's (`How::real`).
    pub real: Option<(u32, u32)>,
}

/// A queue as kept.
#[derive(Default)]
pub struct KeptQueue {
    pub id: u32,
    pub sh: Vec<u32>,
    pub ctx: Vec<u32>,
    pub uconfig: Vec<u32>,
    pub stack: Vec<Vec<u32>>,
    pub bases: [u64; 16],
    pub index_base: u64,
    pub index_size: u32,
    pub instances: u32,
    /// Its walk: the submission under way, the lists it is inside, the next of its top lists.
    pub walk: Option<(Arc<Snapshot>, Vec<(usize, usize)>, usize)>,
    /// Submissions not begun.
    pub pending: Vec<Arc<Snapshot>>,
}

/// A step: the submissions that came, by queue (its memory is in `steps.bin`).
#[derive(Default)]
pub struct KeptStep {
    pub came: Vec<(u32, Arc<Snapshot>)>,
    /// Pieces of memory in `steps.bin`.
    pub pieces: u32,
}

/// Everything kept but the bytes.
#[derive(Default)]
pub struct Kept {
    /// The card it was kept on (the numbers of levels and formats depend on it a little).
    pub card: String,
    pub places: Vec<(u64, u64)>,
    pub images: Vec<KeptImage>,
    pub samplers: Vec<([u32; 4], u32)>,
    pub cleared: Vec<(u32, u32)>,
    pub gds: Vec<u32>,
    pub queues: Vec<KeptQueue>,
    pub steps: Vec<KeptStep>,
    /// Vertex programs asked about, and the user SGPR of their start instance and one (0: none).
    pub starts: Vec<(u64, u32)>,
    /// Those of `places` that lay in the card's own memory (`Space::own_new`).
    pub own: Vec<(u64, u64)>,
}

impl Kept {
    fn write(&self) -> Vec<u8> {
        let mut o = Out::default();
        o.u32(MAGIC);
        o.u32(VERSION);
        o.bytes(self.card.as_bytes());
        o.u32(self.places.len() as u32);
        for &(a, n) in &self.places {
            o.u64(a);
            o.u64(n);
        }
        o.u32(self.images.len() as u32);
        for i in &self.images {
            o.words(&i.t);
            o.u32(i.kind | (i.written as u32) << 8 | (i.real.is_some() as u32) << 9 | i.drop.min(0xFF) << 16);
            o.u64(i.stencil);
            o.u32(i.first);
            if let Some((w, h)) = i.real {
                o.u32(w);
                o.u32(h);
            }
            o.u32(i.looks.len() as u32);
            for (t, s, n) in &i.looks {
                o.words(t);
                o.u32(*s as u32);
                o.u32(*n);
            }
        }
        o.u32(self.samplers.len() as u32);
        for (s, n) in &self.samplers {
            o.words(s);
            o.u32(*n);
        }
        o.u32(self.cleared.len() as u32);
        for &(r, v) in &self.cleared {
            o.u32(r);
            o.u32(v);
        }
        o.words(&self.gds);
        o.u32(self.queues.len() as u32);
        for q in &self.queues {
            o.u32(q.id);
            o.words(&q.sh);
            o.words(&q.ctx);
            o.words(&q.uconfig);
            o.u32(q.stack.len() as u32);
            for s in &q.stack {
                o.words(s);
            }
            for &b in &q.bases {
                o.u64(b);
            }
            o.u64(q.index_base);
            o.u32(q.index_size);
            o.u32(q.instances);
            o.u32(q.walk.is_some() as u32);
            if let Some((s, stack, top)) = &q.walk {
                s.write(&mut o);
                o.u32(*top as u32);
                o.u32(stack.len() as u32);
                for &(l, p) in stack {
                    o.u32(l as u32);
                    o.u32(p as u32);
                }
            }
            o.u32(q.pending.len() as u32);
            for s in &q.pending {
                s.write(&mut o);
            }
        }
        o.u32(self.steps.len() as u32);
        for s in &self.steps {
            o.u32(s.pieces);
            o.u32(s.came.len() as u32);
            for (q, x) in &s.came {
                o.u32(*q);
                x.write(&mut o);
            }
        }
        o.u32(self.starts.len() as u32);
        for &(a, s) in &self.starts {
            o.u64(a);
            o.u32(s);
        }
        o.u32(self.own.len() as u32);
        for &(a, n) in &self.own {
            o.u64(a);
            o.u64(n);
        }
        o.0
    }

    fn read(b: &[u8]) -> Option<Kept> {
        let mut i = In(b);
        if (i.u32()?, i.u32()?) != (MAGIC, VERSION) {
            return None;
        }
        let mut k = Kept { card: String::from_utf8_lossy(i.bytes()?).into_owned(), ..Default::default() };
        let eight = |w: Vec<u32>| -> Option<[u32; 8]> { w.try_into().ok() };
        for _ in 0..i.u32()? {
            k.places.push((i.u64()?, i.u64()?));
        }
        for _ in 0..i.u32()? {
            let t = eight(i.words()?)?;
            let kind = i.u32()?;
            let mut x = KeptImage { t, kind: kind & 0xFF, written: kind >> 8 & 1 != 0, stencil: i.u64()?, first: i.u32()?, looks: Vec::new(), drop: kind >> 16 & 0xFF, real: None };
            if kind >> 9 & 1 != 0 {
                x.real = Some((i.u32()?, i.u32()?));
            }
            for _ in 0..i.u32()? {
                x.looks.push((eight(i.words()?)?, i.u32()? != 0, i.u32()?));
            }
            k.images.push(x);
        }
        for _ in 0..i.u32()? {
            k.samplers.push((i.words()?.try_into().ok()?, i.u32()?));
        }
        for _ in 0..i.u32()? {
            k.cleared.push((i.u32()?, i.u32()?));
        }
        k.gds = i.words()?;
        for _ in 0..i.u32()? {
            let mut q = KeptQueue { id: i.u32()?, sh: i.words()?, ctx: i.words()?, uconfig: i.words()?, ..Default::default() };
            for _ in 0..i.u32()? {
                q.stack.push(i.words()?);
            }
            for b in &mut q.bases {
                *b = i.u64()?;
            }
            (q.index_base, q.index_size, q.instances) = (i.u64()?, i.u32()?, i.u32()?);
            if i.u32()? != 0 {
                let s = Arc::new(Snapshot::read(&mut i)?);
                let top = i.u32()? as usize;
                let mut stack = Vec::new();
                for _ in 0..i.u32()? {
                    stack.push((i.u32()? as usize, i.u32()? as usize));
                }
                q.walk = Some((s, stack, top));
            }
            for _ in 0..i.u32()? {
                q.pending.push(Arc::new(Snapshot::read(&mut i)?));
            }
            k.queues.push(q);
        }
        for _ in 0..i.u32()? {
            let mut s = KeptStep { pieces: i.u32()?, came: Vec::new() };
            for _ in 0..i.u32()? {
                s.came.push((i.u32()?, Arc::new(Snapshot::read(&mut i)?)));
            }
            k.steps.push(s);
        }
        for _ in 0..i.u32()? {
            k.starts.push((i.u64()?, i.u32()?));
        }
        // (Frames kept before 2026-12-22 end here.)
        for _ in 0..i.u32().unwrap_or(0) {
            k.own.push((i.u64()?, i.u64()?));
        }
        Some(k)
    }
}

/// A page's content in 64 bits (for telling a changed one from the last look at it).
fn hash(p: &[u8]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64;
    for c in p.chunks_exact(32) {
        let w = |k: usize| u64::from_le_bytes(c[k..k + 8].try_into().unwrap());
        let a = (w(0) ^ 0xA076_1D64_78BD_642F ^ h) as u128 * (w(8) ^ 0xE703_7ED1_A0B4_28DB) as u128;
        let b = (w(16) ^ 0x8EBC_6AF0_9C88_C6E3) as u128 * (w(24) ^ 0x5899_65CC_7537_4CC3 ^ h.rotate_left(23)) as u128;
        h = (a as u64 ^ (a >> 64) as u64).rotate_left(29) ^ b as u64 ^ (b >> 64) as u64;
    }
    h
}

/// A stretch of the game's memory as the processor reaches it.
#[derive(Clone, Copy, Debug)]
struct Stretch {
    guest: u64,
    host: usize,
    size: usize,
}

impl Stretch {
    fn slice(&self) -> &[u8] {
        // SAFETY: an import's host memory, alive while its place is (the caller holds the places); the game may write it
        // meanwhile: what is kept is then what was read.
        unsafe { std::slice::from_raw_parts(self.host as *const u8, self.size) }
    }
}

/// A piece of memory into a file: {address, length, compressed length, bytes}.
fn piece(f: &Mutex<std::io::BufWriter<std::fs::File>>, guest: u64, b: &[u8]) -> std::io::Result<u64> {
    let z = zstd::bulk::compress(b, 1)?;
    let mut g = f.lock();
    g.write_all(&guest.to_le_bytes())?;
    g.write_all(&(b.len() as u32).to_le_bytes())?;
    g.write_all(&(z.len() as u32).to_le_bytes())?;
    g.write_all(&z)?;
    Ok(z.len() as u64 + 16)
}

/// Writes a stretch of frames as they go by (the builder drives it).
pub struct Writer {
    gpu: &'static Gpu,
    dir: PathBuf,
    kept: Kept,
    /// The memory kept, its places held, and every page's hash at the last step.
    places: Vec<crate::space::Place>,
    pages: Vec<(Stretch, Vec<u64>)>,
    steps: Mutex<std::io::BufWriter<std::fs::File>>,
    said: Vec<String>,
}

impl Writer {
    /// Keeps everything as it is now, the card idle. `texture`: the bytes a texture's memory takes
    /// (0: not known); `outside`: memory the card doesn't see whose code it runs.
    pub fn begin(dir: &Path, gpu: &'static Gpu, space: &Space, images: &Images, mut kept: Kept, texture: &dyn Fn(&crate::images::TDesc) -> u64, outside: &[(u64, usize)]) -> Result<Writer, String> {
        let t0 = std::time::Instant::now();
        let e = |e: std::io::Error| e.to_string();
        std::fs::create_dir_all(dir).map_err(e)?;
        let file = |n: &str| std::fs::File::create(dir.join(n)).map(|f| std::io::BufWriter::with_capacity(4 << 20, f)).map_err(|e| format!("{n}: {e}"));
        kept.card = gpu.caps.name.clone();
        // The images: what makes them again, then their pixels.
        let all = images.all();
        let mut skip: Vec<(u64, u64)> = Vec::new();
        for x in &all {
            kept.images.push(x.keep());
            if !x.written {
                let n = texture(&x.t);
                if n >= PAGE as u64 {
                    skip.push((x.t.base.next_multiple_of(PAGE as u64), (x.t.base + n) & !(PAGE as u64 - 1)));
                }
            }
        }
        skip.sort_unstable();
        let mut f = file("images.bin")?;
        let mut pixels = 0u64;
        // (One buffer for all of them, grown to the largest: a buffer of its own for each went back only after everything,
        // and the memory the card shares ran out at 1.1 GB of pixels, run 20261221-222341.)
        let most = all.iter().map(|x| whole(x)).max().unwrap_or(16);
        let back = gpu.readback_buffer(most)?;
        for x in &all {
            pixels += write_image(gpu, x, &back, &mut f)?;
        }
        drop(back);
        f.flush().map_err(e)?;
        let t1 = t0.elapsed();
        // The memory, without the pixels of textures from files.
        let places = space.places();
        let (mut pages, mut twins) = (Vec::new(), Vec::new());
        for p in &places {
            kept.places.push((p.guest, p.size));
            if p.import.host == 0 {
                kept.own.push((p.guest, p.size));
                // (What the card holds is kept; of the process's side only what it changes from here on.)
                if let Some((here, at)) = space.behind(p.guest) {
                    twins.push(Stretch { guest: p.guest, host: (here.host + at) as usize, size: p.size as usize });
                }
                continue;
            }
            let host = (p.import.host + p.offset) as usize;
            let (mut at, end) = (p.guest, p.guest + p.size);
            for &(a, b) in skip.iter().filter(|s| s.1 > p.guest && s.0 < end) {
                if a > at {
                    pages.push(Stretch { guest: at, host: host + (at - p.guest) as usize, size: (a - at) as usize });
                }
                at = at.max(b.min(end));
            }
            if at < end {
                pages.push(Stretch { guest: at, host: host + (at - p.guest) as usize, size: (end - at) as usize });
            }
        }
        let memory = Mutex::new(file("memory.bin")?);
        let blank = |l: Vec<Stretch>| -> Vec<(Stretch, Vec<u64>)> { l.into_iter().map(|s| (s, vec![0; s.size / PAGE])).collect() };
        let (mut hashed, mut behind) = (blank(pages), blank(twins));
        let (mut raw, mut written) = store(Some(&memory), &mut hashed, true)?;
        store(None, &mut behind, true)?;
        hashed.append(&mut behind);
        // (What the processor wrote there since the last submission goes over first, as it would in front of the next one:
        // without it the first step read constants and labels that were not there yet, and the card stopped, 2026-12-22.)
        if !gpu.wait(space.submit(Vec::new(), &mut |_| {})?) {
            return Err("the card stopped answering".into());
        }
        // (What lies in the card's own memory comes back a piece at a time.)
        let own: Vec<&crate::space::Place> = places.iter().filter(|p| p.import.host == 0).collect();
        if !own.is_empty() {
            const PART: u64 = 32 << 20;
            let back = gpu.readback_buffer(PART)?;
            for p in own {
                for at in (0..p.size).step_by(PART as usize) {
                    let n = PART.min(p.size - at);
                    let mut c = gpu.commands()?;
                    c.buffers(Access::All, Access::CopyFrom);
                    c.barriers();
                    c.copy_buffer(p.import.buffer(), p.offset + at, &back, 0, n);
                    c.buffers(Access::CopyTo, Access::All);
                    c.barriers();
                    if !gpu.wait(gpu.submit(vec![c.finish()], &[], None)?) {
                        return Err("the card stopped answering".into());
                    }
                    // SAFETY: ours, mapped, as large; the card is done with it.
                    let b = unsafe { std::slice::from_raw_parts(back.ptr(), n as usize) };
                    let l: Vec<(u64, &[u8])> = b.chunks(PIECE).enumerate().map(|(k, c)| (p.guest + at + (k * PIECE) as u64, c)).filter(|(_, c)| c.iter().any(|&v| v != 0)).collect();
                    for (a, c) in l {
                        written += piece(&memory, a, c).map_err(e)?;
                        raw = (raw.0 + 1, raw.1 + c.len() as u64);
                    }
                }
            }
        }
        for &(a, n) in outside {
            // SAFETY: the caller's: code of the process's own, readable.
            let b = unsafe { std::slice::from_raw_parts(a as *const u8, n) };
            for (k, c) in b.chunks(PIECE).enumerate() {
                piece(&memory, a + (k * PIECE) as u64, c).map_err(e)?;
            }
        }
        memory.into_inner().flush().map_err(e)?;
        let said = vec![format!(
            "{} images ({} MiB of pixels) in {:.1} s, {} MiB of memory in {} pieces ({} MiB on disk) in {:.1} s",
            all.len(),
            pixels >> 20,
            t1.as_secs_f64(),
            raw.1 >> 20,
            raw.0,
            written >> 20,
            (t0.elapsed() - t1).as_secs_f64()
        )];
        Ok(Writer { gpu, dir: dir.into(), kept, places, pages: hashed, steps: Mutex::new(file("steps.bin")?), said })
    }

    /// A step: the memory changed since the last, and the submissions that came.
    pub fn step(&mut self, came: Vec<(u32, Arc<Snapshot>)>) -> Result<(), String> {
        let ((pieces, bytes), _) = store(Some(&self.steps), &mut self.pages, false)?;
        self.said.push(format!("step {}: {} submissions, {} KiB changed", self.kept.steps.len(), came.len(), bytes >> 10));
        self.kept.steps.push(KeptStep { came, pieces });
        Ok(())
    }

    /// Ends it: what was asked about the vertex programs meanwhile; what was kept, in words.
    pub fn end(mut self, starts: Vec<(u64, u32)>) -> Result<String, String> {
        self.kept.starts = starts;
        self.steps.lock().flush().map_err(|e| e.to_string())?;
        std::fs::write(self.dir.join("frame.bin"), self.kept.write()).map_err(|e| e.to_string())?;
        let _ = (&self.places, self.gpu);
        Ok(format!("{}\n    {}", self.dir.display(), self.said.join("\n    ")))
    }
}

/// The pages whose hash is not the last one's, stored in pieces (of neighbours): ((pieces, their bytes),
/// bytes on disk). `whole`: the first time, everything but pages of zeros. Without a file they are only hashed.
#[allow(clippy::type_complexity)]
fn store(f: Option<&Mutex<std::io::BufWriter<std::fs::File>>>, pages: &mut [(Stretch, Vec<u64>)], whole: bool) -> Result<((u32, u64), u64), String> {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let zero = hash(&[0u8; PAGE]);
    let (n, raw, disk) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let bad = Mutex::new(None::<String>);
    // (Work for the crew: pieces of each stretch with their hashes.)
    let work = Mutex::new(pages.iter_mut().flat_map(|(s, h)| {
        let s = *s;
        h.chunks_mut(PIECE / PAGE).enumerate().map(move |(k, h)| (Stretch { guest: s.guest + (k * PIECE) as u64, host: s.host + k * PIECE, size: h.len() * PAGE }, h))
    }));
    std::thread::scope(|sc| {
        for _ in 0..CREW {
            sc.spawn(|| {
                loop {
                    let Some((s, h)) = work.lock().next() else { return };
                    let b = s.slice();
                    let mut from: Option<usize> = None;
                    for k in 0..=h.len() {
                        let changed = k < h.len() && {
                            let now = hash(&b[k * PAGE..(k + 1) * PAGE]);
                            let c = if whole { now != zero } else { now != h[k] };
                            h[k] = now;
                            c
                        };
                        match (changed, from) {
                            (true, None) => from = Some(k),
                            (false, Some(a)) => {
                                from = None;
                                let Some(f) = f else { continue };
                                match piece(f, s.guest + (a * PAGE) as u64, &b[a * PAGE..k * PAGE]) {
                                    Ok(d) => {
                                        n.fetch_add(1, Relaxed);
                                        raw.fetch_add(((k - a) * PAGE) as u64, Relaxed);
                                        disk.fetch_add(d, Relaxed);
                                    }
                                    Err(e) => *bad.lock() = Some(e.to_string()),
                                }
                            }
                            _ => {}
                        }
                    }
                }
            });
        }
    });
    match bad.into_inner() {
        Some(e) => Err(e),
        None => Ok(((n.into_inner() as u32, raw.into_inner()), disk.into_inner())),
    }
}

/// The bytes of level `mip` of `x`, all its slices (depth, then stencil where it has a plane).
fn level_bytes(x: &Tex, mip: u32) -> (u64, u64) {
    let (w, h) = x.size(mip);
    let d = if x.t.three_d() { (x.t.depth >> mip).max(1) } else { 1 } as u64 * x.layers.max(1) as u64;
    let depth = x.image.desc.usage & gpu::usage::DEPTH != 0;
    let f = x.image.desc.format;
    let (rows, row) = f.rows(w, h);
    let texel = if f.depth().0 == 55 { 2u64 } else { 4 };
    let main = if depth { texel * w as u64 * h as u64 } else { rows as u64 * row as u64 };
    (main * d, if x.stencil.is_some() { w as u64 * h as u64 * d } else { 0 })
}

/// The bytes all levels `x` has take beside each other.
fn whole(x: &Tex) -> u64 {
    (x.drop..x.levels).map(|m| level_bytes(x, m)).map(|s| s.0.next_multiple_of(16) + s.1.next_multiple_of(16)).sum()
}

/// An image's levels read back through `back` (as large as they are) and written, each level's parts as
/// {length, compressed length, bytes}.
fn write_image(gpu: &'static Gpu, x: &Tex, back: &gpu::Buffer, f: &mut impl Write) -> Result<u64, String> {
    let sizes: Vec<(u64, u64)> = (x.drop..x.levels).map(|m| level_bytes(x, m)).collect();
    let total = whole(x);
    let mut c = gpu.commands()?;
    c.image(&x.image, Access::All, Access::CopyFrom);
    c.barriers();
    let mut at = 0u64;
    let mut parts = Vec::new();
    for (m, s) in sizes.iter().enumerate() {
        let level = m as u32 + x.drop;
        let (w, h) = x.size(level);
        let r = Region { mip: m as u32, layer: 0, layers: x.layers.max(1), offset: [0; 3], size: [w, h, if x.t.three_d() { (x.t.depth >> level).max(1) } else { 1 }] };
        for (n, stencil) in [(s.0, false), (s.1, true)] {
            if n > 0 {
                c.copy_from_image(&x.image, &r, back, at, stencil);
                parts.push((at, n));
                at += n.next_multiple_of(16);
            }
        }
    }
    c.image(&x.image, Access::CopyFrom, Access::All);
    let n = gpu.submit(vec![c.finish()], &[], None)?;
    if !gpu.wait(n) {
        return Err("the card stopped answering".into());
    }
    // SAFETY: the readback buffer, mapped, the card done with it.
    let b = unsafe { std::slice::from_raw_parts(back.ptr(), total as usize) };
    let e = |e: std::io::Error| e.to_string();
    // (Large parts in pieces, each compressed by one of the crew.)
    for (at, n) in parts {
        let part = &b[at as usize..(at + n) as usize];
        let pieces: Vec<&[u8]> = part.chunks(8 << 20).collect();
        for group in pieces.chunks(CREW) {
            let done: Vec<std::io::Result<Vec<u8>>> = std::thread::scope(|s| {
                let l: Vec<_> = group.iter().map(|p| s.spawn(move || zstd::bulk::compress(p, 1))).collect();
                l.into_iter().map(|t| t.join().unwrap()).collect()
            });
            for (p, z) in group.iter().zip(done) {
                let z = z.map_err(e)?;
                f.write_all(&(p.len() as u32).to_le_bytes()).map_err(e)?;
                f.write_all(&(z.len() as u32).to_le_bytes()).map_err(e)?;
                f.write_all(&z).map_err(e)?;
            }
        }
    }
    Ok(total)
}

/// The bytes an image of T# `t` takes at least (its texels, without the console's padding), from level
/// `from` on.
pub fn texels(t: &crate::images::TDesc, from: u32) -> u64 {
    let Some(f) = rdna::format::gfx10(t.format) else { return 0 };
    let level = |m: u32| {
        let (w, h) = ((t.width >> m).max(1), (t.height >> m).max(1));
        let (w, h) = if f.block { (w.div_ceil(4), h.div_ceil(4)) } else { (w, h) };
        w as u64 * h as u64 * f.bytes() as u64 * if t.three_d() { (t.depth >> m).max(1) as u64 } else { 1 }
    };
    (from..t.levels()).map(level).sum::<u64>() * t.layers() as u64
}

/// What was kept, read back.
pub struct Reader {
    dir: PathBuf,
    pub kept: Kept,
    steps: std::io::BufReader<std::fs::File>,
}

/// The next {address, length, compressed length, bytes} of a file; None at its end.
fn next_piece(f: &mut impl Read) -> Result<Option<(u64, u32, Vec<u8>)>, String> {
    let mut h = [0u8; 16];
    match f.read_exact(&mut h) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.to_string()),
    }
    let u = |k: usize| u32::from_le_bytes(h[k..k + 4].try_into().unwrap());
    let mut z = vec![0u8; u(12) as usize];
    f.read_exact(&mut z).map_err(|e| e.to_string())?;
    Ok(Some((u64::from_le_bytes(h[..8].try_into().unwrap()), u(8), z)))
}

impl Reader {
    pub fn open(dir: &Path) -> Result<Reader, String> {
        let b = std::fs::read(dir.join("frame.bin")).map_err(|e| format!("frame.bin: {e}"))?;
        let kept = Kept::read(&b).ok_or("frame.bin is not a kept frame of this version")?;
        let steps = std::fs::File::open(dir.join("steps.bin")).map_err(|e| format!("steps.bin: {e}"))?;
        Ok(Reader { dir: dir.into(), kept, steps: std::io::BufReader::with_capacity(4 << 20, steps) })
    }

    /// Where the memory kept lies: every piece's address and length.
    pub fn held(&self) -> Result<Vec<(u64, u64)>, String> {
        let f = std::fs::File::open(self.dir.join("memory.bin")).map_err(|e| format!("memory.bin: {e}"))?;
        let mut f = std::io::BufReader::new(f);
        let mut l = Vec::new();
        let mut h = [0u8; 16];
        while f.read_exact(&mut h).is_ok() {
            let u = |k: usize| u32::from_le_bytes(h[k..k + 4].try_into().unwrap());
            l.push((u64::from_le_bytes(h[..8].try_into().unwrap()), u(8) as u64));
            f.seek_relative(u(12) as i64).map_err(|e| e.to_string())?;
        }
        Ok(l)
    }

    /// The memory as it was, each piece `want` asks for (address, bytes) handed to `put` by several threads.
    pub fn memory(&self, want: &(dyn Fn(u64, u64) -> bool + Sync), put: &(dyn Fn(u64, &[u8]) + Sync)) -> Result<(), String> {
        let f = std::fs::File::open(self.dir.join("memory.bin")).map_err(|e| format!("memory.bin: {e}"))?;
        pieces(&mut std::io::BufReader::with_capacity(4 << 20, f), usize::MAX, want, put)
    }

    /// The memory step `k` changed (the steps in order, each once).
    pub fn step(&mut self, k: usize, put: &(dyn Fn(u64, &[u8]) + Sync)) -> Result<(), String> {
        let n = self.kept.steps.get(k).map_or(0, |s| s.pieces) as usize;
        pieces(&mut self.steps, n, &|_, _| true, put)
    }

    /// Back to the first step's memory.
    pub fn again(&mut self) -> Result<(), String> {
        use std::io::Seek;
        self.steps.rewind().map_err(|e| e.to_string())
    }

    /// The images' pixels, in `kept.images`' order: into those made again (`made`; None: passed over), by
    /// several threads. A level an image was made without (`Tex::drop`) is passed over.
    ///
    /// Says which of them hold one value throughout, by how well their bytes were packed (images nothing was ever
    /// put into, mostly).
    pub fn pixels(&self, gpu: &'static Gpu, made: &[Option<Arc<Tex>>]) -> Result<Vec<Arc<Tex>>, String> {
        use std::io::{Seek, SeekFrom};
        let path = self.dir.join("images.bin");
        let open = || std::fs::File::open(&path).map_err(|e| format!("images.bin: {e}"));
        // Where each image's parts lie: (level, stencil, [offset in the file, bytes, packed]).
        type Parts = Vec<(u32, bool, Vec<(u64, u32, u32)>)>;
        let mut f = std::io::BufReader::with_capacity(1 << 16, open()?);
        let e = |e: std::io::Error| e.to_string();
        let mut chunks: Vec<(u64, u32, u32)> = Vec::new();
        let (mut at, whole) = (0u64, std::fs::metadata(&path).map_err(e)?.len());
        while at + 8 <= whole {
            let mut h = [0u8; 8];
            f.read_exact(&mut h).map_err(e)?;
            let (raw, packed) = (u32::from_le_bytes(h[..4].try_into().unwrap()), u32::from_le_bytes(h[4..].try_into().unwrap()));
            chunks.push((at + 8, raw, packed));
            at += 8 + packed as u64;
            f.seek_relative(packed as i64).map_err(e)?;
        }
        // The next `n` bytes, as `write_image` cuts them.
        let mut next = 0;
        let mut take = |n: u64| -> Option<Vec<(u64, u32, u32)>> {
            let k = n.div_ceil(8 << 20) as usize;
            let l = chunks.get(next..next + k)?;
            l.iter().enumerate().all(|(j, c)| c.1 as u64 == (n - ((j as u64) << 23)).min(8 << 20)).then(|| {
                next += k;
                l.to_vec()
            })
        };
        let mut work: Vec<(Arc<Tex>, Parts)> = Vec::new();
        for (x, k) in made.iter().zip(&self.kept.images) {
            let Some(x) = x else { return Err("an image could not be made again".into()) };
            let mut parts = Parts::new();
            for m in k.drop.min(x.levels)..x.levels {
                let s = level_bytes(x, m);
                for (n, stencil) in [(s.0, false), (s.1, true)].into_iter().filter(|p| p.0 > 0) {
                    let l = match take(n) {
                        Some(l) => l,
                        // (The game's run had it in blocks, a quarter as large: made whole here, it stays empty.)
                        None => {
                            let (w, h) = x.size(m);
                            take(w.div_ceil(4) as u64 * h.div_ceil(4) as u64 * 16 * x.layers.max(1) as u64).ok_or_else(|| {
                                format!("images.bin does not hold what frame.bin says: {n} bytes for level {m} of image {} at {:#x}, {}x{}x{} {:?}, {} levels, {} left out", work.len(), x.t.base, x.t.width, x.t.height, x.t.depth, x.image.desc.format, x.levels, k.drop)
                            })?;
                            continue;
                        }
                    };
                    if m >= x.drop {
                        parts.push((m, stencil, l));
                    }
                }
            }
            work.push((x.clone(), parts));
        }
        let flat = work.iter().filter(|(_, l)| l.iter().flat_map(|p| &p.2).all(|&(_, raw, packed)| packed as u64 <= 64 + raw as u64 / 1024)).map(|w| w.0.clone()).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let bad = Mutex::new(None::<String>);
        let one = |f: &mut std::fs::File, from: &mut Option<gpu::Buffer>, x: &Tex, parts: &Parts| -> Result<(), String> {
            let sum = |l: &[(u64, u32, u32)]| l.iter().map(|p| p.1 as u64).sum::<u64>();
            let total: u64 = parts.iter().map(|p| sum(&p.2).next_multiple_of(16)).sum();
            if total == 0 {
                return Ok(());
            }
            // (The one before filled again: the card is done with it.)
            if from.as_ref().is_none_or(|b| b.size < total) {
                *from = Some(gpu.staging_buffer(total)?);
            }
            let Some(from) = from.as_ref() else { return Err("no staging buffer".into()) };
            // SAFETY: ours, mapped, not in use.
            let b = unsafe { std::slice::from_raw_parts_mut(from.ptr(), total as usize) };
            let mut c = gpu.commands()?;
            c.image(&x.image, Access::Nothing, Access::CopyTo);
            c.barriers();
            let mut at = 0usize;
            for (m, stencil, l) in parts {
                let mut to = at;
                for &(o, raw, packed) in l {
                    let mut z = vec![0u8; packed as usize];
                    f.seek(SeekFrom::Start(o)).map_err(e)?;
                    f.read_exact(&mut z).map_err(e)?;
                    zstd::bulk::decompress_to_buffer(&z, &mut b[to..to + raw as usize]).map_err(e)?;
                    to += raw as usize;
                }
                let (w, h) = x.size(*m);
                let r = Region { mip: m - x.drop, layer: 0, layers: x.layers.max(1), offset: [0; 3], size: [w, h, if x.t.three_d() { (x.t.depth >> m).max(1) } else { 1 }] };
                c.copy_to_image(from, at as u64, 0, 0, &x.image, &r, *stencil);
                at += (sum(l) as usize).next_multiple_of(16);
            }
            c.image(&x.image, Access::CopyTo, Access::All);
            let n = gpu.submit(vec![c.finish()], &[], None)?;
            if gpu.wait(n) { Ok(()) } else { Err("the card stopped answering".into()) }
        };
        std::thread::scope(|s| {
            for _ in 0..CREW {
                s.spawn(|| {
                    let mut from = None;
                    let mut f = match open() {
                        Ok(f) => f,
                        Err(e) => return *bad.lock() = Some(e),
                    };
                    while let Some((x, parts)) = work.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                        if let Err(e) = one(&mut f, &mut from, x, parts) {
                            *bad.lock() = Some(e);
                            return;
                        }
                    }
                });
            }
        });
        gpu.collect();
        bad.into_inner().map_or(Ok(flat), Err)
    }
}

fn pieces(f: &mut (impl Read + Send), most: usize, want: &(dyn Fn(u64, u64) -> bool + Sync), put: &(dyn Fn(u64, &[u8]) + Sync)) -> Result<(), String> {
    let bad = Mutex::new(None::<String>);
    let left = std::sync::atomic::AtomicUsize::new(most);
    let f = Mutex::new(f);
    std::thread::scope(|sc| {
        for _ in 0..CREW {
            sc.spawn(|| {
                loop {
                    let p = {
                        let mut g = f.lock();
                        let n = left.load(std::sync::atomic::Ordering::Relaxed);
                        if n == 0 {
                            return;
                        }
                        left.store(n - 1, std::sync::atomic::Ordering::Relaxed);
                        next_piece(&mut **g)
                    };
                    match p {
                        Ok(Some((a, raw, _))) if !want(a, raw as u64) => {}
                        Ok(Some((a, raw, z))) => match zstd::bulk::decompress(&z, raw as usize) {
                            Ok(b) => put(a, &b),
                            Err(e) => *bad.lock() = Some(e.to_string()),
                        },
                        Ok(None) => return,
                        Err(e) => {
                            *bad.lock() = Some(e);
                            return;
                        }
                    }
                }
            });
        }
    });
    bad.into_inner().map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tape::{put, snapshot, Op, Span};

    #[test]
    fn what_is_kept_comes_back() {
        let base = 0x7100_0000_0000u64;
        put(90, base, 4, Op::Pairs { space: crate::tape::Space::Context, n: 1, addr: 0x1234 }, &[]);
        put(90, base + 16, 5, Op::Dispatch { groups: [4, 2, 1], initiator: 0x41, leaves: 7 }, &[]);
        put(90, base + 36, 3, Op::Effect { op: 0x46, words: Span::default() }, &[0x407, 9]);
        let snap = || {
            Arc::new(snapshot(&[(base, 12)], &mut |a, out| {
                out.copy_from_slice(&[a as u32, 77]);
                true
            }))
        };
        let k = Kept {
            card: "a card".into(),
            places: vec![(0x10_0000_0000, 1 << 20)],
            images: vec![KeptImage { t: [1, 2, 3, 4, 5, 6, 7, 8], kind: 2, written: true, stencil: 0x99, first: 40, looks: vec![([8, 7, 6, 5, 4, 3, 2, 1], true, 50)], drop: 3, real: Some((640, 360)) }],
            samplers: vec![([1, 2, 3, 4], 5)],
            cleared: vec![(0x202, 0xcc0010)],
            gds: vec![1, 2, 3],
            queues: vec![KeptQueue { id: 7, sh: vec![1; 4], ctx: vec![2; 4], uconfig: vec![3; 4], stack: vec![vec![4; 4]], index_base: 5, instances: 6, walk: Some((snap(), vec![(0, 1)], 1)), pending: vec![snap()], ..Default::default() }],
            steps: vec![KeptStep { pieces: 3, came: vec![(0x20, snap())] }],
            starts: vec![(0x55, 3)],
            own: vec![(0x17_0000_0000, 1 << 16)],
        };
        let r = Kept::read(&k.write()).expect("read back");
        assert_eq!((r.card, r.places, r.images, r.samplers, r.cleared, r.gds, r.starts, r.own), (k.card, k.places, k.images, k.samplers, k.cleared, k.gds, k.starts, k.own));
        let q = &r.queues[0];
        assert_eq!((q.id, &q.sh, &q.stack, q.index_base, q.instances), (7, &vec![1; 4], &vec![vec![4; 4]], 5, 6));
        let (s, stack, top) = q.walk.as_ref().unwrap();
        assert_eq!((stack.as_slice(), *top), (&[(0usize, 1usize)][..], 1));
        for s in [s, &q.pending[0], &r.steps[0].came[0].1] {
            let l = &s.lists[s.top[0]];
            let v: Vec<_> = l.iter().map(|(e, w)| (e.at, e.dwords, e.op.span().is_some(), w.to_vec())).collect();
            assert_eq!(v, [(base, 4, false, vec![0x1234, 77]), (base + 16, 5, false, vec![]), (base + 36, 3, true, vec![0x407, 9])]);
            assert!(matches!(l.iter().nth(1).unwrap().0.op, Op::Dispatch { groups: [4, 2, 1], initiator: 0x41, leaves: 7 }));
            assert_eq!(s.by_range(base, 12), Some(0));
        }
    }

    #[test]
    fn a_page_changed_anywhere_is_seen() {
        let mut p = vec![0u8; PAGE];
        let z = hash(&p);
        for k in (0..PAGE).step_by(97) {
            p[k] = 1;
            assert_ne!(hash(&p), z, "byte {k}");
            p[k] = 0;
        }
        assert_eq!(hash(&p), z);
    }
}
