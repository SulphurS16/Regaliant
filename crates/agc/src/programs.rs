//! The game's programs as native ones (docs/native/PLAN.md section 3, "Programs"): translated by
//! `rdna` in the full-native binding (`Spec::numbers`: textures and samplers by the numbers in their
//! descriptors, buffers through the page table, the command's SGPR data by its address in the push
//! constants) and made into the `gpu` layer's pipelines.
//!
//! What a program becomes depends on its words and a few facts, not on where it lies: it is made once
//! for those, by whoever needs it first, another who needs it meanwhile waiting for it. A command finds
//! it by its address and first words.
//!
//! **The store** (`warm`): a file of every program and pipeline ever needed on this device, in the order
//! they were first met. The next start makes them all again on several threads while the game loads, so
//! that the first commands to need one find it (the driver's own cache makes that quick, until the
//! translator or the driver changes). It holds the game's programs: made on the player's device from the
//! player's copy, never published. (The plan's form makes them ahead, from the game's files.)

use crate::places::Lies;
use crate::quick::Map;
use gpu::{Gpu, Module, Pipeline};
use crate::keep::{In, Out};
use parking_lot::{Condvar, Mutex};
use rdna::analysis::{Plan, ResKind};
use rdna::translate::{ImageDim, MrtSpec, NumClass, ResSpec, Spec, Stage, FORMAT_RT};
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::Arc;

/// So many of its first words tell of a program that the engine has it loaded (`loaded`: a guess for what is made first, no more).
pub const KEY_WORDS: usize = 16;
/// The longest program read (dwords).
pub const MOST_DWORDS: usize = 1 << 17;

/// `dump`'s modules name the game's instruction before each one's operations (diagnosis, one thread making programs).
pub static LINES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A program ready for its commands: its pipeline and where its SGPR data's parts go.
pub struct Program {
    pub pipeline: Option<Pipeline>,
    /// Dwords of the SGPR data (`rdna::translate::sgpr_data_dwords`).
    pub sgpr_dwords: u32,
    /// Where the program's address goes in it (`code_base_offset`), and the address block's header
    /// (`addr_info_offset`).
    pub code_at: u32,
    pub header_at: u32,
    /// Why there is no pipeline.
    pub error: Option<String>,
    /// Microseconds to translate and to make the pipeline.
    pub times: (u64, u64),
    /// Its resources as the analysis found them (diagnosis: the descriptors a dispatch reads, said
    /// for a program or an image `dump` names, and in a frame's inventory).
    pub res: Vec<rdna::analysis::Resource>,
    /// It is the engine's copy (`known::COPY`).
    pub copies: bool,
    /// It notes how far its particles go (`rdna::translate::notes`): the last `WORDS` dwords of its data say where.
    pub notes: bool,
    /// Some of its numbers stand for a frame of the console's (`known::MENDS`): its data ends with how many of them the frame lasts.
    pub mended: bool,
    /// One dispatch of it does many of the game's (`rdna::translate::Spec::many`): it is handed a table of them, or one command's data with the lowest bit of its address set.
    pub many: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    address: u64,
    rsrc2: u32,
    threads: [u32; 3],
}

/// A graphics stage's program: its module and where its SGPR data's parts go.
#[derive(Default)]
pub struct Shader {
    /// Made when a pipeline of it is made that isn't in the store (`Programs::module`).
    module: std::sync::OnceLock<Option<Module>>,
    /// The store's record it is made of then.
    of: Vec<u8>,
    pub sgpr_dwords: u32,
    pub code_at: u32,
    pub header_at: u32,
    pub error: Option<String>,
    pub times: (u64, u64),
    /// What the translation says of its interface: parameters exported (vertex), MRTs written and
    /// inputs read (pixel).
    pub param_mask: u32,
    pub mrt_mask: u32,
    pub in_mask: u32,
    /// It writes memory (buffers or storage images).
    pub writes: bool,
    /// A pixel program that never does anything.
    pub nothing: bool,
    /// Where its pipelines' geometry stage puts the corners' values it reads (`Corners::Stage`).
    pub corners: Option<rdna::translate::gs::BaryIo>,
    /// A number of its own for pipeline keys.
    pub id: u64,
    /// Its resources as the analysis found them (diagnosis: the descriptors it reads are said at its
    /// draws for a program `dump` names, and in a frame's inventory, `eval_prov`).
    pub res: Vec<rdna::analysis::Resource>,
    /// A vertex program that finds out how its buffers are read when it runs: where a draw's descriptors say it (`Programs::fixed`).
    pub typed: Typed,
}

/// So many of a program's typed buffers are looked at; others are read as before.
pub const TYPED: usize = 14;

/// How a draw's buffers are read: for each typed buffer of its vertex program, in the order of the program's resources, the bits of its
/// descriptor's fourth word that say so, with `rdna::translate::FIXED`; 0: not known.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, Debug)]
pub struct Formats([u32; TYPED]);

impl Formats {
    /// Whether anything is known.
    pub fn any(&self) -> bool {
        self.0.iter().any(|w| *w != 0)
    }
    fn words(&self) -> &[u32] {
        &self.0[..self.0.iter().rposition(|w| *w != 0).map_or(0, |i| i + 1)]
    }
    pub fn of(l: &[u32]) -> Formats {
        let mut f = Formats::default();
        f.0.iter_mut().zip(l).for_each(|(a, b)| *a = *b);
        f
    }
    fn put(&mut self, k: usize, word: u32) {
        // (A descriptor of nothing, or not written yet, says nothing.)
        if word >> 12 & 0x7F != 0 {
            self.0[k] = word & rdna::translate::FIXED_BITS | rdna::translate::FIXED;
        }
    }
}

/// Where a vertex program's typed buffers' descriptors lie, seen from its user SGPRs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Typed {
    /// Those in the SGPRs themselves: which buffer, which SGPR holds the fourth word.
    here: Vec<(u8, u16)>,
    tables: Vec<Table>,
}

/// Descriptors reached the same way.
#[derive(Clone, Debug, Default, PartialEq)]
struct Table {
    /// The SGPR pair with the first address, and where in each table the next one's address lies.
    user: u16,
    ways: Vec<u32>,
    /// The stretch of the last table that holds the words, and which buffer's lies where in it (dwords).
    from: u32,
    len: u32,
    words: Vec<(u8, u16)>,
}

impl Typed {
    /// The most of a table read at once (dwords).
    const MOST: u32 = 64;

    pub fn of(res: &[rdna::analysis::Resource]) -> Typed {
        use rdna::analysis::{Prov, Ptr};
        fn way(p: &Ptr, l: &mut Vec<u32>) -> Option<u16> {
            match p {
                Ptr::User(i) => Some(*i),
                Ptr::Mem(b, off) => {
                    let u = way(b, l)?;
                    l.push(*off);
                    Some(u)
                }
                Ptr::Pc(_) => None,
            }
        }
        let mut t = Typed::default();
        let mut at: Vec<(u16, Vec<u32>, Vec<(u8, u32)>)> = Vec::new();
        for (k, r) in typed(res).take(TYPED).enumerate() {
            match res[r].dwords.get(3) {
                Some(Prov::User(i)) => t.here.push((k as u8, *i)),
                Some(Prov::Mem(p, off)) if off % 4 == 0 => {
                    let mut l = Vec::new();
                    let Some(u) = way(p, &mut l) else { continue };
                    match at.iter_mut().find(|x| (x.0, &x.1) == (u, &l)) {
                        Some(x) => x.2.push((k as u8, *off)),
                        None => at.push((u, l, vec![(k as u8, *off)])),
                    }
                }
                _ => {}
            }
        }
        for (user, ways, l) in at {
            let from = l.iter().map(|x| x.1).min().unwrap_or(0);
            let l: Vec<_> = l.into_iter().filter(|x| (x.1 - from) / 4 < Self::MOST).collect();
            let len = l.iter().map(|x| (x.1 - from) / 4 + 1).max().unwrap_or(0);
            t.tables.push(Table { user, ways, from, len, words: l.into_iter().map(|(k, at)| (k, ((at - from) / 4) as u16)).collect() });
        }
        t
    }

    pub fn is_empty(&self) -> bool {
        self.here.is_empty() && self.tables.is_empty()
    }

    /// A draw's formats, from its user SGPRs and the game's memory. `known` is asked first by the last table's address alone, and told what was found:
    /// draws of one mesh after another have the same (only where there is one table and nothing else).
    pub fn read(&self, user: &[u32], read: &dyn Fn(u64, &mut [u32]) -> bool, known: &mut dyn FnMut(u64, Option<&Formats>) -> Option<Formats>) -> Formats {
        let mut f = Formats::default();
        for &(k, i) in &self.here {
            f.put(k as usize, user.get(i as usize).copied().unwrap_or(0));
        }
        let alone = self.here.is_empty() && self.tables.len() == 1;
        for t in &self.tables {
            let two = |a: u32, b: u32| a as u64 | (b as u64 & 0xFFFF) << 32;
            let i = t.user as usize;
            let mut a = match (user.get(i), user.get(i + 1)) {
                (Some(&lo), Some(&hi)) => two(lo, hi),
                _ => continue,
            };
            let mut w = [0u32; Self::MOST as usize];
            if !t.ways.iter().all(|&off| {
                let there = a != 0 && read(a + off as u64, &mut w[..2]);
                a = two(w[0], w[1]);
                there
            }) || a == 0
            {
                continue;
            }
            if alone && let Some(f) = known(a, None) {
                return f;
            }
            if !read(a + t.from as u64, &mut w[..t.len as usize]) {
                continue;
            }
            t.words.iter().for_each(|&(k, at)| f.put(k as usize, w[at as usize]));
            if alone {
                known(a, Some(&f));
            }
        }
        f
    }
}

/// Which of a program's resources are typed buffers.
fn typed(res: &[rdna::analysis::Resource]) -> impl Iterator<Item = usize> + '_ {
    res.iter().enumerate().filter(|r| r.1.kind == ResKind::Buffer && r.1.formatted).map(|r| r.0)
}

/// A pointer as a program forms it, evaluated on the processor from its user SGPRs (`user`), the
/// address of the copy that runs (`code`) and the game's memory (`read`); None where a step can't be.
fn eval_ptr(p: &rdna::analysis::Ptr, user: &[u32], code: u64, read: &dyn Fn(u64, &mut [u32]) -> bool) -> Option<u64> {
    use rdna::analysis::Ptr;
    match p {
        Ptr::User(i) => {
            let i = *i as usize;
            Some(*user.get(i)? as u64 | (*user.get(i + 1)? as u64 & 0xFFFF) << 32)
        }
        Ptr::Mem(b, off) => {
            let a = eval_ptr(b, user, code, read)? + *off as u64;
            let mut w = [0u32; 2];
            read(a, &mut w).then(|| w[0] as u64 | (w[1] as u64 & 0xFFFF) << 32)
        }
        Ptr::Pc(o) => Some(code + o),
    }
}

/// A descriptor dword as a program would read it now (its provenance, `rdna::analysis::Prov`,
/// evaluated as `eval_ptr` does); None where it can't be (a table read at a run-time offset).
pub fn eval_prov(p: &rdna::analysis::Prov, user: &[u32], code: u64, read: &dyn Fn(u64, &mut [u32]) -> bool) -> Option<u32> {
    use rdna::analysis::Prov;
    match p {
        Prov::Unknown | Prov::Table(..) => None,
        Prov::User(i) => user.get(*i as usize).copied(),
        Prov::Const(c) => Some(*c),
        Prov::Mem(ptr, off) => {
            let a = eval_ptr(ptr, user, code, read)? + *off as u64;
            let mut w = [0u32];
            read(a, &mut w).then_some(w[0])
        }
        Prov::PtrLo(ptr, bias) => eval_ptr(ptr, user, code, read).map(|a| (a + *bias as u64) as u32),
        Prov::PtrHi(ptr, bias) => eval_ptr(ptr, user, code, read).map(|a| ((a + *bias as u64) >> 32) as u32),
    }
}

/// How a pixel program that reads the values of its triangle's three corners gets them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Corners {
    /// The device gives them (`gpu::Caps::barycentric`).
    Device,
    /// A geometry stage of the translator's hands them on (`rdna::translate::gs::bary_gs`): NVIDIA's cards before the GTX 16 have no other way.
    Stage,
    /// Neither: the first corner's stand for all three.
    First,
}

impl Corners {
    pub fn of(c: &gpu::Caps) -> Corners {
        match (c.barycentric, c.geometry) {
            (true, _) => Corners::Device,
            (false, true) => Corners::Stage,
            (false, false) => Corners::First,
        }
    }
}

/// The locations a rect list's geometry stage outputs (the released renderer's rule): 0-15 beside
/// the vertex stage's own, so that most pixel stages share one; more where a pixel stage reads past
/// them.
pub const RECT_PAD: u32 = 0xFFFF;

pub fn rect_out(param_mask: u32, ps_in: u32) -> u32 {
    if ps_in & !(param_mask | RECT_PAD) == 0 { param_mask | RECT_PAD } else { param_mask | ps_in }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ShaderKey {
    address: u64,
    rsrc2: u32,
    pixel: Option<crate::draws::PixelFacts>,
    start: Option<u32>,
}

/// What a graphics pipeline is made of: its programs' numbers and its fixed state.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GfxKey {
    pub vs: u64,
    pub ps: u64,
    pub topology: u8,
    pub colors: [u8; 8],
    pub blend: [crate::draws::Blend; 8],
    pub depth: u8,
    pub clamp: bool,
    /// A rect list's geometry stage: (the vertex stage's outputs, the stage's outputs).
    pub rect: Option<(u32, u32)>,
}

impl std::hash::Hash for GfxKey {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        h.write_u64(self.vs);
        h.write_u64(self.ps);
        h.write_u64(self.topology as u64 | (self.depth as u64) << 8 | (self.clamp as u64) << 16 | (self.rect.is_some() as u64) << 17);
        h.write_u64(u64::from_le_bytes(self.colors));
        for b in &self.blend {
            h.write_u64(u64::from_le_bytes([b.enable as u8, b.color[0], b.color[1], b.color[2], b.alpha[0], b.alpha[1], b.alpha[2], b.mask]));
        }
        if let Some((a, b)) = self.rect {
            h.write_u64(a as u64 | (b as u64) << 32);
        }
    }
}

/// In a key's topology: the largest index begins a strip or a fan anew.
pub const RESTART: u8 = 0x80;

/// The drawing programs being compiled in pipelines right now, by their numbers.
///
/// NVIDIA's driver (621.40) takes no kept pipeline while a program of it is being compiled in another one (VK_PIPELINE_COMPILE_REQUIRED), and takes it a moment later:
/// tried 2026-12-24 with the game's own store, 2,183 kept ones and 100 new among them on twelve threads: every time the same one, the direct neighbour of a new one with
/// its pixel program; none on one thread. So who is refused looks here whether that was so, waits, and asks again.
#[derive(Default)]
struct Compiling {
    /// How many pipelines with it are being compiled, and how many ever were.
    now: Mutex<Map<u64, (u32, u32)>>,
    less: Condvar,
}

impl Compiling {
    /// While what comes back lives, these are being compiled.
    fn begin(&self, programs: [u64; 2]) -> impl Drop + '_ {
        struct End<'a>(&'a Compiling, [u64; 2]);
        impl Drop for End<'_> {
            fn drop(&mut self) {
                let mut g = self.0.now.lock();
                self.1.iter().filter(|p| **p != 0).for_each(|p| g.entry(*p).or_default().0 -= 1);
                drop(g);
                self.0.less.notify_all();
            }
        }
        let mut g = self.now.lock();
        for p in programs.iter().filter(|p| **p != 0) {
            let e = g.entry(*p).or_default();
            *e = (e.0 + 1, e.1 + 1);
        }
        End(self, programs)
    }
    /// How many were begun with them so far, and how many are under way.
    fn seen(&self, programs: [u64; 2]) -> (u32, u32) {
        let g = self.now.lock();
        programs.iter().filter_map(|p| g.get(p)).fold((0, 0), |(a, b), x| (a + x.1, b + x.0))
    }
    /// Until none is under way (or a second has gone by: others may begin all the time).
    fn wait(&self, programs: [u64; 2]) {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(1);
        let mut g = self.now.lock();
        while programs.iter().any(|p| g.get(p).is_some_and(|x| x.0 > 0)) && !self.less.wait_until(&mut g, end).timed_out() {}
    }
}

/// Things made once each, by whoever asks first; another who asks meanwhile waits.
struct Once<K, V> {
    map: Mutex<Map<K, Option<V>>>,
    made: Condvar,
}

impl<K: std::hash::Hash + Eq + Copy, V: Clone> Once<K, V> {
    fn new() -> Once<K, V> {
        Once { map: Mutex::default(), made: Condvar::new() }
    }
    /// It goes, if `idle` says nobody holds it.
    fn let_go(&self, k: &K, idle: impl Fn(&V) -> bool) {
        let gone = {
            let mut g = self.map.lock();
            if g.get(k).is_some_and(|v| v.as_ref().is_some_and(idle)) { g.remove(k) } else { None }
        };
        drop(gone);
    }
    /// Those that `idle` says nobody holds go: how many went, how many stay.
    fn drop_idle(&self, idle: impl Fn(&V) -> bool) -> (usize, usize) {
        let gone: Vec<V> = {
            let mut g = self.map.lock();
            let l: Vec<K> = g.iter().filter(|x| x.1.as_ref().is_some_and(&idle)).map(|x| *x.0).collect();
            l.iter().filter_map(|k| g.remove(k).flatten()).collect()
        };
        // (What letting go of one takes, nobody waits for.)
        (gone.len(), self.map.lock().len())
    }

    /// The thing for `k`, and whether `make` made it now.
    fn get(&self, k: K, make: impl FnOnce() -> V) -> (V, bool) {
        let mut g = self.map.lock();
        loop {
            match g.get(&k) {
                Some(Some(v)) => return (v.clone(), false),
                Some(None) => self.made.wait(&mut g),
                None => break,
            }
        }
        g.insert(k, None);
        drop(g);
        let v = make();
        self.map.lock().insert(k, Some(v.clone()));
        self.made.notify_all();
        (v, true)
    }
}

/// A record's content in 128 bits: what programs and pipelines are known by.
pub(crate) fn digest(b: &[u8]) -> u128 {
    let half = |seed: u64| -> u64 {
        let mut h = seed ^ (b.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for c in b.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            let m = (u64::from_le_bytes(w) ^ 0xA076_1D64_78BD_642F) as u128 * (h ^ 0xE703_7ED1_A0B4_28DB) as u128;
            h = (m as u64 ^ (m >> 64) as u64).rotate_left(27).wrapping_add(seed);
        }
        h
    };
    half(0x8EBC_6AF0_9C88_C6E3) as u128 | (half(0x5899_65CC_7537_4CC3) as u128) << 64
}

/// `AGC_X=<flags>:<digest's first 16 digits>+...`: the experiments (`rdna::translate::X`) for this program; no list: for every one.
fn experiments(code: &[u32]) -> u32 {
    static X: std::sync::OnceLock<Option<(u32, Vec<u64>)>> = std::sync::OnceLock::new();
    let x = X.get_or_init(|| {
        let v = std::env::var("AGC_X").ok()?;
        let (f, l) = v.split_once(':').unwrap_or((&v, ""));
        Some((f.parse().ok()?, l.split('+').filter_map(|a| u64::from_str_radix(a, 16).ok()).collect()))
    });
    x.as_ref().filter(|x| x.1.is_empty() || x.1.contains(&((digest_words(code) >> 64) as u64))).map_or(0, |x| x.0)
}

fn digest_words(w: &[u32]) -> u128 {
    digest(&w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
}

/// What the store keeps, as bytes: a compute program, a graphics stage's, a pipeline.
pub(crate) const COMPUTE: u32 = 1;
pub(crate) const SHADER: u32 = 2;
pub(crate) const PIPELINE: u32 = 3;
/// The store's first bytes (its form's number last).
pub(crate) const STORE: &[u8; 8] = b"AGCPRG01";

/// What `made` knows a compute program by, whose record's digest is `d`: that, or another where what was made of it before isn't good enough any more (`known::again`).
fn made_of(d: u128, code: &[u32]) -> u128 {
    if crate::known::again(code) { !d } else { d }
}

pub(crate) fn compute_record(code: &[u32], threads: [u32; 3], rsrc2: u32) -> Vec<u8> {
    let mut o = Out::default();
    o.u32(COMPUTE);
    o.u32(rsrc2);
    threads.iter().for_each(|&t| o.u32(t));
    o.words(code);
    o.0
}

/// A drawing program as the store keeps it: a pixel program with its facts, a vertex program with its start instance's SGPR and, made for them
/// (`Programs::fixed`), its buffers' formats.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Drawing {
    pub code: Vec<u32>,
    pub rsrc2: u32,
    pub pixel: Option<crate::draws::PixelFacts>,
    pub start: Option<u32>,
    pub formats: Formats,
}

/// The fourth number of a drawing program's record: what stands between it and the words.
pub(crate) const PIXEL: u32 = 1;
pub(crate) const FORMATS: u32 = 2;

pub(crate) fn shader_record(code: &[u32], rsrc2: u32, pixel: Option<&crate::draws::PixelFacts>, start: Option<u32>, formats: &Formats) -> Vec<u8> {
    let mut o = Out::default();
    o.u32(SHADER);
    o.u32(rsrc2);
    o.u32(start.map_or(0, |s| s + 1));
    o.u32(if pixel.is_some() { PIXEL } else if formats.any() { FORMATS } else { 0 });
    if pixel.is_none() && formats.any() {
        o.u32(formats.words().len() as u32);
        formats.words().iter().for_each(|&w| o.u32(w));
    }
    if let Some(f) = pixel {
        o.u32(f.input_addr);
        o.u32(f.wave64 as u32 | (f.early_tests as u32) << 1 | (f.early_ok as u32) << 2 | (f.placed as u32) << 3);
        f.mrt.iter().for_each(|m| o.u32(m.export_format as u32 | (m.class as u32) << 8));
        o.u32(f.inputs.len() as u32);
        f.inputs.iter().for_each(|i| o.u32(i.param as u32 | (i.flat as u32) << 8 | i.default.map_or(0, |d| d as u32 + 1) << 16));
    }
    o.words(code);
    o.0
}

/// The number a drawing program is known by in pipelines: by its record, so the same at every start.
pub(crate) fn number(record: &[u8]) -> u64 {
    digest(record) as u64 | 1
}

fn read_shader(i: &mut In) -> Option<Drawing> {
    let (rsrc2, start) = (i.u32()?, i.u32()?.checked_sub(1));
    let kind = i.u32()?;
    let mut formats = Formats::default();
    if kind == FORMATS {
        let n = i.u32()?.min(TYPED as u32);
        formats = Formats::of(&(0..n).map(|_| i.u32()).collect::<Option<Vec<_>>>()?);
    }
    let pixel = if kind == PIXEL {
        let (input_addr, bits) = (i.u32()?, i.u32()?);
        let mut mrt = [MrtSpec::default(); 8];
        for m in &mut mrt {
            let v = i.u32()?;
            *m = MrtSpec { export_format: v as u8, class: (v >> 8) as u8 };
        }
        let n = i.u32()?.min(64);
        let inputs: Option<crate::draws::Inputs> = (0..n).map(|_| i.u32().map(|v| rdna::translate::PsInput { param: v as u8, flat: v >> 8 & 1 != 0, default: (v >> 16).checked_sub(1).map(|d| d as u8) })).collect();
        Some(crate::draws::PixelFacts { input_addr, placed: bits & 8 != 0, inputs: inputs?, mrt, wave64: bits & 1 != 0, early_tests: bits & 2 != 0, early_ok: bits & 4 != 0 })
    } else {
        None
    };
    Some(Drawing { code: i.words()?, rsrc2, pixel, start, formats })
}

pub(crate) fn pipeline_record(k: &GfxKey) -> Vec<u8> {
    let mut o = Out::default();
    o.u32(PIPELINE);
    o.u64(k.vs);
    o.u64(k.ps);
    o.u32(k.topology as u32 | (k.depth as u32) << 8 | (k.clamp as u32) << 16 | (k.rect.is_some() as u32) << 17);
    let (a, b) = k.rect.unwrap_or_default();
    o.u32(a);
    o.u32(b);
    for m in 0..8 {
        let b = &k.blend[m];
        o.u32(k.colors[m] as u32 | (b.enable as u32) << 8 | (b.mask as u32) << 16);
        o.u32(u32::from_le_bytes([b.color[0], b.color[1], b.color[2], 0]));
        o.u32(u32::from_le_bytes([b.alpha[0], b.alpha[1], b.alpha[2], 0]));
    }
    o.0
}

/// About what making a record's thing takes in the driver, in milliseconds (measured cold on an RTX 4090's driver, 2026-12-23: a compute
/// program of 300 words a third of a second, one of 4,500 up to 17 s; a pipeline 0.18 s; a drawing program's module only its translation).
fn weight(r: &[u8]) -> u64 {
    match r.first().map(|&k| k as u32) {
        Some(COMPUTE) => ((r.len() as f64 / 4.0).powf(1.25) / 4.0) as u64 + 1,
        Some(PIPELINE) => 180,
        _ => 5,
    }
}

/// What the driver's compiler may hold at most while it makes a record's thing, in MiB; 0: too little to count. (Measured on 2026-12-23, cold, each in a
/// process of its own: AMD's driver 26.10.2 for an RX 6800 XT needs 0.3 to 0.7 GB for compute programs up to 12,000 words, up to 1.5 GB for those up to 14,000,
/// and 0.6 to 4.8 GB and 15 to 50 s for the eight or nine above. NVIDIA's 621.40 less, 2026-12-26: 0.3 to 0.5 GB, 1.3 to 2.1 for the largest. With AMD's numbers these were compiled there one after
/// another, everything else waiting for them, ten minutes of a first start's sixteen.)
fn need(r: &[u8], nvidia: bool) -> u64 {
    match (r.first().map(|&k| k as u32), r.len() / 4) {
        (Some(COMPUTE), 14_001..) => if nvidia { 2100 } else { 5000 },
        (Some(COMPUTE), 12_001..) => if nvidia { 900 } else { 1500 },
        (Some(COMPUTE), 2_001..) => if nvidia { 400 } else { 700 },
        _ => 0,
    }
}

/// How many compiles that need much memory go on beside each other: as many as fit into what the system has left, one always. (All of them at once, as they
/// come on a player's 22 threads, the largest first, took over 20 GB.)
#[derive(Default)]
struct Room {
    /// What those under way may take, in MiB, and how many they are.
    taken: Mutex<(u64, u32)>,
    back: Condvar,
}

impl Room {
    /// For everything else on the PC, in MiB.
    const OTHERS: u64 = 2048;

    /// Whether one that needs so much may begin, with `left` MiB there now. (What those under way hold already is counted twice: better one less.)
    fn take(&self, need: u64, left: u64) -> bool {
        let mut g = self.taken.lock();
        let fits = need == 0 || g.1 == 0 || left >= Self::OTHERS + g.0 + need;
        if fits && need > 0 {
            *g = (g.0 + need, g.1 + 1);
        }
        fits
    }

    fn give_back(&self, need: u64) {
        if need > 0 {
            let mut g = self.taken.lock();
            *g = (g.0 - need, g.1 - 1);
            self.back.notify_all();
        }
    }

    /// Until one is done, or a while: others on the PC may have given memory back.
    fn wait(&self) {
        let mut g = self.taken.lock();
        self.back.wait_for(&mut g, std::time::Duration::from_millis(500));
    }
}

/// What of a bundle is made in case somebody draws or runs with it (`Programs::cases_of`).
pub struct Cases {
    /// About how long it takes, as `Programs::progress` counts.
    pub weight: u64,
    drawing: Vec<Vec<u8>>,
    made: Vec<Vec<u8>>,
}

/// A record nothing can be made of: a compute program in groups of no threads (what was read of one of 1,024 until 2026-12-22).
pub(crate) fn dead(r: &[u8]) -> bool {
    let at = |i: usize| r.get(4 * i..4 * i + 4) != Some(&[0; 4]);
    r.first() == Some(&(COMPUTE as u8)) && !(at(2) && at(3) && at(4))
}

/// The pipelines among `pipelines` whose vertex program is a general one of which `programs` has one made for formats in the same pipeline.
fn covered(programs: &[Vec<u8>], pipelines: &[Vec<u8>]) -> std::collections::HashSet<GfxKey> {
    let mut general = HashMap::new();
    for r in programs {
        let mut i = In(r);
        if i.u32() == Some(SHADER) && let Some(p) = read_shader(&mut i).filter(|p| p.formats.any()) {
            general.insert(number(r), number(&shader_record(&p.code, p.rsrc2, None, p.start, &Formats::default())));
        }
    }
    pipelines.iter().filter_map(|r| read_pipeline(&mut In(r.get(4..)?))).filter_map(|k| Some(GfxKey { vs: *general.get(&k.vs)?, ..k })).collect()
}

pub(crate) fn read_pipeline(i: &mut In) -> Option<GfxKey> {
    let (vs, ps, bits, a, b) = (i.u64()?, i.u64()?, i.u32()?, i.u32()?, i.u32()?);
    let mut k = GfxKey { vs, ps, topology: bits as u8, colors: [0; 8], blend: Default::default(), depth: (bits >> 8) as u8, clamp: bits >> 16 & 1 != 0, rect: (bits >> 17 & 1 != 0).then_some((a, b)) };
    for m in 0..8 {
        let (v, c, d) = (i.u32()?, i.u32()?.to_le_bytes(), i.u32()?.to_le_bytes());
        k.colors[m] = v as u8;
        k.blend[m] = crate::draws::Blend { enable: v >> 8 & 1 != 0, color: [c[0], c[1], c[2]], alpha: [d[0], d[1], d[2]], mask: (v >> 16) as u8 };
    }
    Some(k)
}

/// The compute programs a store (`Programs::warm`'s file) holds: words, threads, COMPUTE_PGM_RSRC2 (for tools: `oneprog`).
pub fn stored(path: &std::path::Path) -> Vec<(Vec<u32>, [u32; 3], u32)> {
    let whole = std::fs::read(path).unwrap_or_default();
    let mut l = Vec::new();
    if whole.starts_with(STORE) {
        let mut i = In(&whole[STORE.len()..]);
        while let Some(b) = i.bytes() {
            let mut r = In(b);
            if r.u32() == Some(COMPUTE) {
                if let (Some(rsrc2), Some(x), Some(y), Some(z), Some(code)) = (r.u32(), r.u32(), r.u32(), r.u32(), r.words()) {
                    l.push((code, [x, y, z], rsrc2));
                }
            }
        }
    }
    l
}

/// The drawing programs a store holds, by the numbers its pipelines name them by, and those pipelines (for tools: `oneprog`).
pub fn stored_drawing(path: &std::path::Path) -> (HashMap<u64, Drawing>, Vec<GfxKey>) {
    let whole = std::fs::read(path).unwrap_or_default();
    let (mut l, mut p) = (HashMap::new(), Vec::new());
    if whole.starts_with(STORE) {
        let mut i = In(&whole[STORE.len()..]);
        while let Some(b) = i.bytes() {
            let mut r = In(b);
            match r.u32() {
                Some(SHADER) => l.extend(read_shader(&mut r).map(|s| (number(b), s))),
                Some(PIPELINE) => p.extend(read_pipeline(&mut r)),
                _ => {}
            }
        }
    }
    (l, p)
}

/// A translated module as a device takes it (`gpu::declare`).
pub fn declared(c: &gpu::Caps, spirv: Vec<u32>) -> Vec<u32> {
    if c.lanes_seen {
        return spirv;
    }
    let m = if c.reconverge { gpu::declare::meets(&spirv) } else { None }.unwrap_or(spirv);
    gpu::declare::nan_rules(&m, c.nan_widths).unwrap_or(m)
}

/// A drawing program in the renderer's form (a pixel program with its facts, a vertex program with its start instance's SGPR; `corners`, `quads`: what the device gives
/// pixel programs of their neighbourhood, `gpu::Caps`): its module, its decoded words, what they reach.
pub fn drawing_module(p: &Drawing, windows: bool, corners: Corners, quads: bool) -> Result<(rdna::translate::Output, Vec<rdna::Inst>, Plan), String> {
    drawing_module_for(p, 0xFF, windows, corners, quads)
}

/// The colours the targets of a pipeline take, a bit each.
pub fn taken(key: &GfxKey) -> u8 {
    (0..8).filter(|&m| key.colors[m] != 0 && key.blend[m].mask != 0).fold(0, |t, m| t | 1 << m)
}

/// The same for a pixel program in a pass that takes these of its colours (`taken`).
pub fn drawing_module_for(p: &Drawing, taken: u8, windows: bool, corners: Corners, quads: bool) -> Result<(rdna::translate::Output, Vec<rdna::Inst>, Plan), String> {
    let Drawing { code, rsrc2, pixel, start, formats } = p;
    let (rsrc2, pixel, start) = (*rsrc2, pixel.as_ref(), *start);
    let mut insts = rdna::decode_program(code).map_err(|e| format!("decoding: {}", e.0))?;
    let user = crate::draws::Stage { address: 0, rsrc2, user: [0; 32] }.user_sgprs();
    let user_base = if pixel.is_some() { 0 } else { 8 };
    // (Of the whole program, whatever is left out below: how its data lie comes from this, and whoever draws fills them in the same way whichever of its modules a pipeline has. With a plan of what was left,
    // 101 of 8,268 pipelines took the program's own address for that of the empty page, and the card was lost with the first count of a texture's levels written there, 2026-12-30.)
    let plan = rdna::analysis::analyze(&insts, user, user_base);
    let mut spec = plain_spec(if pixel.is_some() { Stage::Fragment } else { Stage::Vertex });
    spec.resources = resources_for(&insts, &plan);
    // (Where AMD's older compiler finds by itself what nobody needs, it leaves half of it behind, and the card is lost with that: `rdna::spare`.)
    if let Some(l) = pixel.filter(|_| rdna::translate::native::ONE_STEP.load(Relaxed)).and_then(|f| rdna::spare::spare(&insts, f.wave64, taken)) {
        insts = l;
    }
    spec.pt_linear = windows;
    spec.user_sgprs = user;
    spec.user_base = user_base;
    spec.wave64 = wave64(&insts);
    (spec.barycentric, spec.bary_gs) = (corners == Corners::Device, corners == Corners::Stage);
    spec.quads = quads;
    if formats.any() {
        spec.fixed = vec![0; plan.resources.len()];
        for (r, w) in typed(&plan.resources).zip(formats.0) {
            spec.fixed[r] = w;
        }
    }
    spec.base_instance_sgpr = start.filter(|_| pixel.is_none()).map(|s| user_base + s as u16);
    if let Some(f) = pixel {
        spec.wave64 = f.wave64;
        spec.ps_input_addr = f.input_addr;
        spec.placed = f.placed;
        spec.ps_inputs = f.inputs.to_vec();
        spec.mrt = f.mrt;
        spec.early_tests = f.early_tests;
        spec.early_ok = f.early_ok;
    }
    let (out, _) = rdna::translate::native::translate_native(&insts, &plan, &spec).map_err(|e| format!("translating: {e}"))?;
    Ok((out, insts, plan))
}

/// From so many words on a compute program is a large one, translated with more care for what the driver makes of it (`rdna::reroll`, `Spec::exact_loads`): 602 of the
/// game's 8,932, which took it half the time of them all. The others' modules stayed as they were (2026-12-28).
const LARGE: usize = 3000;

/// A compute program in the renderer's form: its module, its decoded words, what they reach. (`windows`: `Spec::pt_linear`; `wave`: a
/// wave as one subgroup; `forms`: in `known`'s forms.)
pub fn compute_module(code: &[u32], threads: [u32; 3], rsrc2: u32, windows: bool, wave: bool, forms: bool, probe: Option<(u32, u32)>) -> Result<(rdna::translate::Output, Vec<rdna::Inst>, Plan), String> {
    let mut insts = rdna::decode_program(code).map_err(|e| format!("decoding: {}", e.0))?;
    let user = ((rsrc2 >> 1) & 0x1F).min(16) as u16;
    let plan = rdna::analysis::analyze(&insts, user, 0);
    let mends = crate::known::mends(code);
    let large = code.len() >= LARGE;
    // Loops the game's compiler wrote out are loops again. (`mends` names instructions by where they stand.)
    if large && mends.is_empty() && !rdna::translate::x(rdna::translate::REROLL_OFF) && let Some((l, _)) = rdna::reroll::reroll(&insts, &plan) {
        insts = l;
    }
    let mut spec = plain_spec(Stage::Compute);
    spec.exact_loads = large;
    spec.probe = probe;
    spec.pt_linear = windows;
    spec.user_sgprs = user;
    spec.wave64 = wave64(&insts);
    spec.cs_local_size = threads;
    spec.cs_rsrc2 = rsrc2;
    spec.resources = resources_for(&insts, &plan);
    // (The wave as one subgroup where the device runs 32 lanes, as the checks translated them.)
    spec.wave_sg = wave;
    if forms {
        crate::known::apply(code, &insts, &mut spec);
    }
    spec.mends = mends;
    spec.many = crate::known::many(code);
    spec.picks = crate::known::picks(code);
    // (The large ones light, gather and sort: none of what may leave the card is read there, and the driver took 40 to 80 s for the largest with a branch at each of their many looks.)
    spec.tells = spec.heat && code.len() <= 3000;
    // (Experiments, `rdna::translate::X`.)
    use rdna::translate::x;
    if x(16) {
        spec.dom_nest = !spec.dom_nest;
    }
    if x(32) {
        (spec.per_lane, spec.lane_votes) = (true, true);
    }
    if x(64) {
        spec.lockstep_off = true;
    }
    if x(128) {
        spec.lane_guards = false;
    }
    if x(256) {
        spec.wave_sg = false;
    }
    if x(512) {
        spec.sg_waves = true;
    }
    if x(1024) {
        spec.per_lane = true;
    }
    if x(2048) {
        spec.sg_appends = true;
    }
    let (out, _) = rdna::translate::native::translate_native(&insts, &plan, &spec).map_err(|e| format!("translating: {e}"))?;
    Ok((out, insts, plan))
}

/// The digest a program is known by (`known::COPY`).
pub fn digest_of(code: &[u32]) -> u128 {
    digest_words(code)
}

/// What the records of the store and the list hold of drawing programs, by what they are made of: what a file the engine reads is drawn with (`wake`).
#[derive(Default)]
struct Index {
    /// A program's words (their digest): the numbers of what was made of it, for the facts and formats it was drawn with.
    shaders: HashMap<u128, Vec<u64>>,
    /// By the vertex program's number.
    pipelines: HashMap<u64, Vec<GfxKey>>,
}
impl Index {
    fn add(&mut self, r: &[u8]) {
        let mut i = In(r);
        match i.u32() {
            Some(SHADER) => {
                if let Some(p) = read_shader(&mut i) {
                    let (l, n) = (self.shaders.entry(digest_words(&p.code)).or_default(), number(r));
                    if !l.contains(&n) {
                        l.push(n);
                    }
                }
            }
            Some(PIPELINE) => {
                if let Some(k) = read_pipeline(&mut i) {
                    let l = self.pipelines.entry(k.vs).or_default();
                    if !l.contains(&k) {
                        l.push(k);
                    }
                }
            }
            _ => {}
        }
    }
    /// The pipelines of two of these programs.
    fn of(&self, programs: &[u128]) -> Vec<GfxKey> {
        let ids: std::collections::HashSet<u64> = programs.iter().filter_map(|d| self.shaders.get(d)).flatten().copied().collect();
        ids.iter().filter_map(|v| self.pipelines.get(v)).flatten().filter(|k| k.ps == 0 || ids.contains(&k.ps)).copied().collect()
    }
}

/// Files of programs the engine has read, in line: to be woken (each time one is read), and to be made in case (the first time).
#[derive(Default)]
struct Bundles {
    wake: std::collections::VecDeque<Arc<Vec<u8>>>,
    cases: std::collections::VecDeque<Arc<Vec<u8>>>,
    seen: std::collections::HashSet<u128>,
    threads: usize,
}

/// The programs the engine has made shader objects of so far, by their first words (`loaded`): what it can draw and dispatch with.
static LOADED: Mutex<Option<std::collections::HashSet<[u32; KEY_WORDS]>>> = Mutex::new(None);

/// The engine has a program in its memory that begins with these words.
pub fn loaded(first: [u32; KEY_WORDS]) {
    LOADED.lock().get_or_insert_default().insert(first);
}

/// The first words of a store's record's program (none: a pipeline).
fn first_words(r: &[u8]) -> Option<[u32; KEY_WORDS]> {
    let mut i = In(r);
    let code = match i.u32()? {
        COMPUTE => {
            i.0 = i.0.get(16..)?;
            i.words()?
        }
        SHADER => read_shader(&mut i)?.code,
        _ => return None,
    };
    let mut f = [0; KEY_WORDS];
    f.iter_mut().zip(&code).for_each(|(a, b)| *a = *b);
    Some(f)
}

/// A pipeline with its vertex program made for a draw's formats, asked for: the general one's key, the programs, the formats.
struct Asked {
    key: GfxKey,
    vs: Arc<Shader>,
    ps: Option<Arc<Shader>>,
    formats: Formats,
}

pub struct Programs {
    gpu: &'static Gpu,
    /// `probe`.
    probed: Mutex<Option<(u64, u32, u32)>>,
    windows: bool,
    /// By where they lie and the facts beside them, with what lay there (`places`: another program may come to).
    compute: Mutex<Map<Key, (Lies, Arc<Program>)>>,
    shaders: Mutex<Map<ShaderKey, (Lies, Arc<Shader>)>>,
    /// By what they are (`digest` of their records).
    compute_made: Once<u128, Arc<Program>>,
    shaders_made: Once<u128, Arc<Shader>>,
    pipelines: Once<GfxKey, Option<Arc<Pipeline>>>,
    rect_stages: Once<(u32, u32), Result<Arc<Module>, String>>,
    /// Those that hand on the corners' values: by the vertex stage's outputs, and the pixel program.
    corner_stages: Once<(u32, u64), Result<Arc<Module>, String>>,
    /// Graphics stages' programs by their numbers (`Shader::id`), for the store's pipelines.
    by_id: Mutex<HashMap<u64, Arc<Shader>>>,
    /// Vertex programs made for a draw's formats, by the general one's number (`fixed`).
    fixed: Mutex<Map<(u64, Formats), u64>>,
    /// Pipelines of such asked for, in their order, those asked for before, and whoever makes them waits here.
    asked: Mutex<(std::collections::VecDeque<Asked>, crate::quick::Set<(GfxKey, Formats)>, bool)>,
    more_asked: Condvar,
    compiling: Compiling,
    /// Programs put where another had lain that begins with the same words (`places`).
    alike: std::sync::atomic::AtomicU64,
    /// How `fixed` goes: 0 not at all, 1 on a thread of its own, 2 at once (for tools), 3 at once and only where colours are drawn, 4 only where none are (to see
    /// whether both kinds of vertex program put a corner at the same place to the last bit: the colours are drawn where the depth is equal).
    pub fixes: std::sync::atomic::AtomicU32,
    /// Programs made, failed; microseconds translating and making pipelines; the longest making; programs and pipelines out of the store whole.
    pub counts: [AtomicU64; 6],
    /// The store's records made ahead so far, and all of them; the same by what each takes to compile (`weight`).
    warmed: [AtomicUsize; 2],
    weights: [AtomicU64; 2],
    /// Nothing more is begun ahead (`stop`).
    stopped: std::sync::atomic::AtomicBool,
    /// What is finished on the disk stays there until something is drawn or run with it (`rests`; `AGC_RESTS=0`: all of it is made at the start). How many places there were (`place`), how many of
    /// them are left on the disk, how many went again (`sweep`); microseconds taking one from there, all and the longest.
    rests: bool,
    places: std::sync::atomic::AtomicU32,
    pub resting: [AtomicU64; 2],
    pub woken: [AtomicU64; 3],
    /// What each program and pipeline took to make (for tools): its kind (compute, vertex, pixel, pipeline), its number, words, microseconds
    /// translating and in the driver.
    pub took: Mutex<Vec<(&'static str, u64, u32, u64, u64)>>,
    /// What may be wanted soon and nobody has met yet (`in_case`): bundles in line as they lie in their files, those looked at so far, and how many threads make them; the rules (`guess`); what of
    /// it has been looked at. How many things were made so, how many of them were used then, microseconds they took.
    cases: Mutex<Bundles>,
    index: Mutex<Index>,
    /// The numbers of the pixel programs `known::asks` names, of all records there were.
    asking: Mutex<std::collections::HashSet<u64>>,
    /// Pipelines of a general vertex program where one made for the draws' formats is known: hardly ever drawn with (`covered`).
    covered: Mutex<std::collections::HashSet<GfxKey>>,
    /// How many were taken from the disk before anybody asked (`wake`).
    early: AtomicU64,
    more_cases: Condvar,
    rules: std::sync::OnceLock<Vec<crate::guess::Pass>>,
    /// What a thread that makes things ahead does first (`calm`).
    calm: std::sync::OnceLock<fn()>,
    guessed: Mutex<std::collections::HashSet<u128>>,
    /// Those on the list, made or not (`more`).
    listed: Mutex<std::collections::HashSet<u128>>,
    case_room: Room,
    pub guesses: [AtomicU64; 3],
    /// The store, open for what is met first now, and what it holds (`digest`s of its records).
    store: Mutex<Option<std::fs::File>>,
    stored: Mutex<std::collections::HashSet<u128>>,
    /// What is known of each besides (`made`), by the same digests.
    made: crate::made::Made,
    /// How much memory the system has left now, in MiB (`memory`; none: it isn't asked).
    left: std::sync::OnceLock<fn() -> u64>,
    /// The first words of each of the store's programs.
    firsts: Mutex<Vec<[u32; KEY_WORDS]>>,
    /// What the translator could not do, by kind, and in how many programs.
    said: Mutex<HashMap<String, u32>>,
    /// Programs whose words (disassembled) and translation are written into a folder as they are made
    /// (diagnosis: the game's code, so the folder is the run's, never published), and the folder.
    dump: (Vec<u64>, Option<std::path::PathBuf>),
}

impl Programs {
    /// `windows`: programs find the game's addresses through the table of windows (`crate::space::Space::windows`).
    pub fn new(gpu: &'static Gpu, windows: bool, dump: (Vec<u64>, Option<std::path::PathBuf>)) -> Programs {
        rdna::translate::native::ONE_STEP.store(gpu.caps.one_step, Relaxed);
        rdna::translate::native::SIGNED.store(gpu.caps.signed, Relaxed);
        rdna::translate::native::QUAD_SLOPES.store(gpu.caps.quad_slopes, Relaxed);
        Programs {
            gpu,
            probed: Mutex::new(None),
            windows,
            compute: Mutex::default(),
            shaders: Mutex::default(),
            compute_made: Once::new(),
            shaders_made: Once::new(),
            pipelines: Once::new(),
            rect_stages: Once::new(),
            corner_stages: Once::new(),
            by_id: Mutex::new(HashMap::new()),
            fixed: Mutex::default(),
            asked: Mutex::default(),
            more_asked: Condvar::new(),
            compiling: Compiling::default(),
            alike: Default::default(),
            fixes: std::sync::atomic::AtomicU32::new(std::env::var("AGC_FORMATS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1)),
            counts: Default::default(),
            warmed: Default::default(),
            weights: Default::default(),
            stopped: Default::default(),
            rests: std::env::var("AGC_RESTS").map_or(true, |v| v.trim() != "0"),
            places: Default::default(),
            resting: Default::default(),
            woken: Default::default(),
            took: Mutex::default(),
            cases: Mutex::default(),
            index: Mutex::default(),
            asking: Mutex::default(),
            covered: Mutex::default(),
            early: Default::default(),
            more_cases: Condvar::new(),
            rules: Default::default(),
            calm: Default::default(),
            guessed: Mutex::default(),
            listed: Mutex::default(),
            case_room: Room::default(),
            guesses: Default::default(),
            store: Mutex::new(None),
            stored: Mutex::default(),
            made: Default::default(),
            left: Default::default(),
            firsts: Mutex::default(),
            said: Mutex::new(HashMap::new()),
            dump,
        }
    }

    /// Makes everything the store at `path` knows, on `threads` threads in the background, and writes
    /// into it what is met first from here on. (Not where programs are written out: those are made as
    /// they are met.)
    pub fn warm(self: &Arc<Self>, path: &std::path::Path, threads: usize) {
        if self.dumping() {
            return;
        }
        let whole = match files::read(path) {
            Ok(w) => w.unwrap_or_default(),
            Err(e) => {
                // (There, and not to be read now: a system without memory left. Taken for none it was begun anew, and all it held was gone.)
                gpu::say(1, &format!("programs: the store at {} can't be read now ({e}): it stays as it is, and this start does without", path.display()));
                return;
            }
        };
        self.made.open(&path.with_extension("made"), &crate::made::mark(&self.gpu.caps, self.windows));
        let known = whole.starts_with(STORE);
        let (mut records, mut good) = (Vec::new(), STORE.len());
        let mut seen = std::collections::HashSet::new();
        if known {
            // (A record cut short by a crash ends what is known: the file goes on from there.)
            let mut i = In(&whole[STORE.len()..]);
            let mut twice = 0;
            while let Some(b) = i.bytes() {
                if seen.insert(digest(b)) && !dead(b) {
                    records.push(b.to_vec());
                } else {
                    twice += 8 + b.len();
                }
                good += 8 + b.len();
            }
            // (Until 2026-12-23 every start wrote all pipelines again: a store of that time is written anew, each once.)
            if twice > 64 << 10 {
                let mut o = Out::default();
                o.0.extend_from_slice(STORE);
                records.iter().for_each(|b| o.bytes(b));
                let new = path.with_extension("new");
                match std::fs::write(&new, &o.0).and_then(|_| files::again(|| std::fs::rename(&new, path))) {
                    Ok(()) => good = o.0.len(),
                    Err(e) => gpu::say(1, &format!("programs: the store could not be written anew: {e}")),
                }
            }
        }
        *self.stored.lock() = seen;
        *self.firsts.lock() = records.iter().filter_map(|r| first_words(r)).collect();
        let opened = files::again(|| std::fs::OpenOptions::new().create(true).truncate(!known).write(true).open(path)).and_then(|mut f| {
            if !known {
                f.write_all(STORE)?;
            }
            f.set_len(good as u64)?;
            std::io::Seek::seek(&mut f, std::io::SeekFrom::End(0))?;
            Ok(f)
        });
        match opened {
            Ok(f) => *self.store.lock() = Some(f),
            Err(e) => gpu::say(1, &format!("programs: the store at {} can't be written: {e}", path.display())),
        }
        // (`threads` 0: nothing is made ahead, and what is met is kept all the same.)
        if threads > 0 {
            self.ahead(records, threads, "of the store", || {});
        }
    }

    /// Records from elsewhere (`outline`) that the store at hand doesn't have yet: kept in it, and made on `threads` threads in the
    /// background, the ones that take longest first (so that the threads end together), the programs before the pipelines made of them;
    /// `done` once the last is. How many they are.
    pub fn more(self: &Arc<Self>, records: Vec<Vec<u8>>, threads: usize, done: impl FnOnce() + Send + 'static) -> usize {
        let mut new: Vec<_> = {
            let g = self.stored.lock();
            records.into_iter().filter(|r| !g.contains(&digest(r))).collect()
        };
        new.sort_by_key(|r| std::cmp::Reverse(weight(r)));
        let n = new.len();
        self.listed.lock().extend(new.iter().map(|r| digest(r)));
        self.ahead(new, threads, "of the list the port brings", done);
        n
    }

    /// Who says how much memory the system has left, in MiB: so many large programs are compiled beside each other (`Room`).
    pub fn memory(&self, left: fn() -> u64) {
        let _ = self.left.set(left);
    }

    /// How many records the store holds.
    pub fn known(&self) -> usize {
        self.stored.lock().len()
    }

    fn ahead(self: &Arc<Self>, records: Vec<Vec<u8>>, threads: usize, whose: &'static str, done: impl FnOnce() + Send + 'static) {
        let n = records.len();
        {
            let mut g = self.index.lock();
            records.iter().for_each(|r| g.add(r));
        }
        records.iter().for_each(|r| self.heed(r));
        self.warmed[1].fetch_add(n, Relaxed);
        self.weights[1].fetch_add(records.iter().map(|r| weight(r)).sum(), Relaxed);
        if n == 0 {
            done();
            return;
        }
        let done = Arc::new(Mutex::new(Some(done)));
        gpu::say(0, &format!("programs: {n} programs and pipelines {whose} made ahead on {threads} threads"));
        let t = std::time::Instant::now();
        // (The programs first, in the order they were met; then the pipelines made of them.)
        let (programs, mut pipelines): (Vec<_>, Vec<_>) = records.into_iter().partition(|r| r.first() != Some(&(PIPELINE as u8)));
        // (What draws were first drawn with until the program for their formats was there: needed again only by a mesh in a form nobody has met, but at once then. Until 2026-12-27 they were left out.)
        if self.fixes.load(Relaxed) != 0 {
            self.covered.lock().extend(covered(&programs, &pipelines));
        }
        // (Those that are kept first: the driver refuses them beside a compile of one of their programs, `Compiling`.)
        pipelines.sort_by_cached_key(|r| !self.made.get(self.made_as(r)).is_some_and(|e| self.gpu.keeps(&e.name)));
        // (What is finished on the disk waits there: `rests`.)
        let mut programs = programs;
        let rest = |l: &mut Vec<Vec<u8>>| l.retain(|r| {
            let there = self.on_disk(r);
            if there {
                self.warmed[0].fetch_add(1, Relaxed);
                self.weights[0].fetch_add(weight(r), Relaxed);
                self.resting[0].fetch_add(1, Relaxed);
            }
            !there
        });
        rest(&mut programs);
        rest(&mut pipelines);
        // (The drawing programs first: translating them is quick, and a pipeline needs its two. Then the compute programs, the longest ones first, and the pipelines, which wait for none of those.)
        let (shaders, compute): (Vec<_>, Vec<_>) = programs.into_iter().partition(|r| r.first() == Some(&(SHADER as u8)));
        // (Those whose compiling needs much memory by themselves: each begins when there is room for it, the others go on meanwhile.)
        let nvidia = self.gpu.caps.vendor == 0x10DE;
        let (large, mut compute): (Vec<_>, Vec<_>) = compute.into_iter().partition(|r| need(r, nvidia) > 0 && self.made.get(self.made_as(r)).is_none());
        let by_length = |l: &mut Vec<Vec<u8>>| l.sort_by_key(|r| std::cmp::Reverse(weight(r)));
        let mut large = large;
        by_length(&mut large);
        by_length(&mut compute);
        let drawing = shaders.len();
        let rest: Vec<Vec<u8>> = shaders.into_iter().chain(compute).chain(pipelines).collect();
        let large = (Mutex::new(large.into_iter().peekable()), Room::default());
        // (How many drawing programs are still to make.)
        let work = Arc::new((rest, AtomicUsize::new(0), AtomicUsize::new(threads), AtomicUsize::new(drawing), large));
        for _ in 0..threads {
            let (me, work, done) = (self.clone(), work.clone(), done.clone());
            std::thread::Builder::new().name("render-ahead".into()).spawn(move || {
                if let Some(calm) = me.calm.get() {
                    calm();
                }
                let (rest, next, left, drawing, (large, room)) = &*work;
                let make = |r: &[u8]| {
                    if !me.stopped.load(Relaxed) {
                        me.make_record(r);
                        // (Into the store once made: a start that ends early leaves the rest to the next one.)
                        me.met(r);
                        me.rest(r);
                    }
                    me.warmed[0].fetch_add(1, Relaxed);
                    me.weights[0].fetch_add(weight(r), Relaxed);
                };
                loop {
                    let (there, stopped) = (me.left.get().map_or(u64::MAX, |f| f()), me.stopped.load(Relaxed));
                    let (one, more) = {
                        let mut g = large.lock();
                        let one = if stopped { g.next() } else { g.next_if(|r| room.take(need(r, nvidia), there)) };
                        (one, g.peek().is_some())
                    };
                    if let Some(r) = one {
                        make(&r);
                        if !stopped {
                            room.give_back(need(&r, nvidia));
                        }
                    } else if let Some(r) = rest.get(next.fetch_add(1, Relaxed)) {
                        let kind = r.first().map_or(0, |k| *k as u32);
                        while kind == PIPELINE && drawing.load(Acquire) > 0 {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                        make(r);
                        if kind == SHADER {
                            drawing.fetch_sub(1, Release);
                        }
                    } else if more {
                        room.wait();
                    } else {
                        break;
                    }
                }
                if left.fetch_sub(1, Relaxed) == 1 {
                    gpu::say(0, &format!("programs: those {whose} made ahead in {:.1} s: {}", t.elapsed().as_secs_f64(), me.line()));
                    if let Some(f) = done.lock().take().filter(|_| !me.stopped.load(Relaxed)) {
                        f();
                    }
                }
            }).expect("a thread");
        }
    }

    /// How many of the store's records are made ahead so far, and how many there are.
    pub fn warmed(&self) -> (usize, usize) {
        (self.warmed[0].load(Relaxed), self.warmed[1].load(Relaxed))
    }

    /// How much of all that is made ahead is done, 0 to 1, by what each thing takes; 1 where nothing is.
    pub fn progress(&self) -> f64 {
        let (done, of) = (self.weights[0].load(Relaxed), self.weights[1].load(Relaxed));
        if of == 0 { 1.0 } else { done as f64 / of as f64 }
    }

    /// What is made ahead from here on is made by threads that call this first: to give way to the game.
    pub fn calm(&self, by: fn()) {
        let _ = self.calm.set(by);
    }

    /// Nothing more is made ahead: what is under way ends, the rest is left to the next start.
    pub fn stop(&self) {
        self.stopped.store(true, Relaxed);
    }

    /// Whether that was said.
    pub fn stopped(&self) -> bool {
        self.stopped.load(Relaxed)
    }

    /// Whether a compute program or a pipeline is finished on the disk, and is to stay there until it is wanted. (NVIDIA's driver keeps some 350 KB of the PC's memory for each one it has: 3 GB for the
    /// 8,758 of all places, of which one place draws with a tenth, 2026-12-26. After another port of the owner's.)
    fn on_disk(&self, r: &[u8]) -> bool {
        self.rests && r.first() != Some(&(SHADER as u8)) && self.made_before(Some(self.made_as(r))).is_some_and(|e| self.gpu.keeps(&e.name))
    }

    /// Whether a record is a pixel program's `known::asks` names: its pipelines go by another number from here on. (Before any of them is looked for.)
    fn heed(&self, r: &[u8]) {
        let mut i = In(r);
        if i.u32() == Some(SHADER) && read_shader(&mut i).is_some_and(|p| p.pixel.is_some() && crate::known::asks(&p.code)) {
            self.asking.lock().insert(number(r));
        }
    }

    /// What `made` knows a record by: its digest, or another number where what was made of it before isn't good enough any more.
    fn made_as(&self, r: &[u8]) -> u128 {
        let d = digest(r);
        let mut i = In(r);
        match i.u32() {
            Some(COMPUTE) if (0..4).all(|_| i.u32().is_some()) => i.words().map_or(d, |code| made_of(d, &code)),
            Some(PIPELINE) if i.u64().is_some() => i.u64().map_or(d, |ps| self.pipeline_as(d, ps)),
            _ => d,
        }
    }
    fn pipeline_as(&self, d: u128, ps: u64) -> u128 {
        if self.asking.lock().contains(&ps) { !d } else { d }
    }

    /// One just made ahead goes again, now that it is on the disk, unless somebody draws with it already.
    fn rest(&self, r: &[u8]) {
        if !self.on_disk(r) {
            return;
        }
        let mut i = In(r);
        match i.u32() {
            Some(COMPUTE) => self.compute_made.let_go(&digest(r), |p| Arc::strong_count(p) == 1),
            Some(PIPELINE) => {
                if let Some(k) = read_pipeline(&mut i) {
                    self.pipelines.let_go(&k, |p| p.as_ref().is_some_and(|p| Arc::strong_count(p) == 1));
                }
            }
            _ => return,
        }
        self.resting[0].fetch_add(1, Relaxed);
    }

    /// A new place is on its way: whoever keeps programs at hand forgets them (`places`), and what nobody has come back to a while after goes (`sweep`).
    pub fn place(&self) {
        if self.rests {
            self.places.fetch_add(1, Relaxed);
            self.compute.lock().clear();
            self.shaders.lock().clear();
        }
    }

    /// How many places there were.
    pub fn places(&self) -> u32 {
        self.places.load(Relaxed)
    }

    /// Compute programs and pipelines nobody has used since the last place began go; the disk has them.
    pub fn sweep(&self) {
        if !self.rests {
            return;
        }
        let t = std::time::Instant::now();
        let kept = |n: Option<&[u8]>| n.is_some_and(|n| self.gpu.keeps(n));
        let a = self.compute_made.drop_idle(|p| Arc::strong_count(p) == 1 && kept(p.pipeline.as_ref().and_then(|p| p.name())));
        let b = self.pipelines.drop_idle(|p| p.as_ref().is_some_and(|p| Arc::strong_count(p) == 1 && kept(p.name())));
        self.resting[1].fetch_add((a.0 + b.0) as u64, Relaxed);
        gpu::say(0, &format!("programs: {} compute programs and {} pipelines this place doesn't use went back to the disk in {:.1} ms, {} and {} stay, with {} programs that several share", a.0, b.0, t.elapsed().as_secs_f64() * 1e3, a.1, b.1, self.gpu.shared_programs()));
    }

    /// One was taken from the disk in so many microseconds.
    fn woke(&self, us: u64) {
        self.woken[0].fetch_add(1, Relaxed);
        self.woken[1].fetch_add(us, Relaxed);
        self.woken[2].fetch_max(us, Relaxed);
    }

    fn make_record(&self, r: &[u8]) {
        let mut i = In(r);
        match i.u32() {
            Some(COMPUTE) => {
                let (Some(rsrc2), Some(x), Some(y), Some(z), Some(code)) = (i.u32(), i.u32(), i.u32(), i.u32(), i.words()) else { return };
                let d = digest(r);
                self.compute_made.get(d, || self.compute_counted(0, &code, [x, y, z], rsrc2, Some(d)));
            }
            Some(SHADER) => {
                if let Some(p) = read_shader(&mut i) {
                    let sh = self.shader_made(r, 0, &p).0;
                    self.known_for(&p, &sh);
                }
            }
            Some(PIPELINE) => {
                let Some(k) = read_pipeline(&mut i) else { return };
                let (vs, ps) = {
                    let g = self.by_id.lock();
                    (g.get(&k.vs).cloned(), g.get(&k.ps).cloned())
                };
                if let (Some(vs), true) = (vs, k.ps == 0 || ps.is_some()) {
                    let _ = self.pipeline_made(&k, &vs, ps.as_deref());
                }
            }
            _ => {}
        }
    }

    /// The rules for programs nobody has met (`outline::passes`).
    pub fn rules(&self, passes: Vec<crate::guess::Pass>) {
        let _ = self.rules.set(passes);
    }

    /// The engine has read a bundle (a file of its programs, whole): what they may be used as (`guess::records`) is made on `threads` threads of its own, unless it is made already, so that nothing
    /// stands still when somebody draws with it. It lies on the disk then, and comes into the store only once it is really used (`met`).
    ///
    /// What of it has been drawn or run with before, here or in a test run, is taken from the disk first (`wake`).
    ///
    /// Made only for as long as `now` says so: while a place loads. Beside the game it does more harm than good: whoever draws with something that is just being made waits for a thread nobody hurries, and
    /// the driver has all compiling wait for each other. (In another port of the owner's 111 waits of 20 ms and more in its first session with, 6 without, 2026-12-26.)
    /// (`cases` false: everything the game holds was made before.)
    pub fn in_case(self: &Arc<Self>, bundle: &[u8], threads: usize, calm: fn(), now: fn() -> bool, cases: bool) {
        if self.rules.get().is_none() || self.dumping() || !self.rests {
            return;
        }
        let mut g = self.cases.lock();
        let b = Arc::new(bundle.to_vec());
        if cases && g.seen.insert(digest(bundle)) {
            g.cases.push_back(b.clone());
        }
        g.wake.push_back(b);
        while g.threads < threads {
            g.threads += 1;
            let me = self.clone();
            let run = move || {
                calm();
                loop {
                    let (b, wake) = {
                        let mut g = me.cases.lock();
                        loop {
                            if let Some(b) = g.wake.pop_front() {
                                break (b, true);
                            }
                            // (What is left waits for the next place; the launcher makes it too.)
                            if now() && let Some(b) = g.cases.pop_front() {
                                break (b, false);
                            }
                            if g.cases.is_empty() {
                                me.more_cases.wait(&mut g);
                            } else {
                                me.more_cases.wait_for(&mut g, std::time::Duration::from_millis(250));
                            }
                        }
                    };
                    let Ok(l) = crate::bundles::read_bundle(&b) else { continue };
                    if wake {
                        me.wake(&l);
                    } else if let Some(c) = me.cases_of(&l) {
                        me.make_cases(&c, false, &|| !now());
                    }
                }
            };
            if std::thread::Builder::new().name("render-guess".into()).spawn(run).is_err() {
                break;
            }
        }
        drop(g);
        self.more_cases.notify_one();
    }
    /// How many bundles are in line there.
    pub fn cases(&self) -> usize {
        self.cases.lock().cases.len()
    }

    /// What of a bundle has been drawn or run with before is taken from the disk, 1 ms each on a quiet PC: the first picture of a place asked for 200 to 430 of them at once, and stood for a third of a second to more than one
    /// beside other games (2026-12-27). What the place doesn't use goes again (`sweep`).
    fn wake(&self, bundle: &[crate::bundles::Program]) {
        /// Not where the PC has less memory than this left, in MiB: each takes a third of one.
        const LEAST: u64 = 3072;
        if self.left.get().is_some_and(|f| f() < LEAST) {
            return;
        }
        let (compute, drawing) = crate::guess::parts(bundle);
        let compute: Vec<Vec<u8>> = {
            let stored = self.stored.lock();
            compute.into_iter().filter(|r| stored.contains(&digest(r))).collect()
        };
        let drawn: Vec<Vec<u8>> = {
            let (l, covered) = (self.index.lock().of(&drawing), self.covered.lock());
            l.iter().filter(|k| !covered.contains(k)).map(pipeline_record).collect()
        };
        for r in compute.iter().chain(&drawn).filter(|r| self.on_disk(r)) {
            let before = self.woken[0].load(Relaxed);
            self.make_record(r);
            // (Not one that was there already: about, others wake some meanwhile.)
            self.early.fetch_add((self.woken[0].load(Relaxed) != before) as u64, Relaxed);
        }
    }

    /// What is to be made of one bundle: the drawing programs its pipelines are of, and those with its compute programs. None: nothing.
    pub fn cases_of(&self, bundle: &[crate::bundles::Program]) -> Option<Cases> {
        let l = crate::guess::records(bundle, self.rules.get().map_or(&[], |r| &r[..]));
        l.iter().for_each(|r| self.heed(r));
        let new: Vec<bool> = {
            let (stored, g, listed) = (self.stored.lock(), self.guessed.lock(), self.listed.lock());
            l.iter().map(|r| { let d = digest(r); !stored.contains(&d) && !g.contains(&d) && !listed.contains(&d) }).collect()
        };
        // (A pipeline of a program the store has needs it by its number all the same. Pipelines and compute programs that lie finished on the disk from an earlier session need nothing.)
        let (drawing, rest): (Vec<_>, Vec<_>) = l.into_iter().zip(new).partition(|r| r.0.first() == Some(&(SHADER as u8)));
        let made: Vec<Vec<u8>> = rest.into_iter().filter(|r| r.1 && !self.on_disk(&r.0)).map(|r| r.0).collect();
        (!made.is_empty()).then(|| Cases { weight: made.iter().map(|r| weight(r)).sum(), drawing: drawing.into_iter().map(|r| r.0).collect(), made })
    }
    /// So much more is to be made: `progress` counts it. (For who makes them all, with `make_cases` `counted`.)
    pub fn count_cases(&self, weight: u64) {
        self.weights[1].fetch_add(weight, Relaxed);
    }

    /// One bundle's: its programs before the pipelines made of them, which name them; no more of it once `ends` says so.
    pub fn make_cases(&self, c: &Cases, counted: bool, ends: &dyn Fn() -> bool) {
        for r in &c.drawing {
            self.make_record(r);
        }
        let nvidia = self.gpu.caps.vendor == 0x10DE;
        for r in &c.made {
            // (As many large ones beside each other as there is memory for.)
            let n = need(r, nvidia);
            loop {
                if self.stopped.load(Relaxed) || ends() {
                    return;
                }
                if self.case_room.take(n, self.left.get().map_or(u64::MAX, |f| f())) {
                    break;
                }
                self.case_room.wait();
            }
            // (Somebody else may have it by now.)
            let mine = self.guessed.lock().insert(digest(r));
            let t = std::time::Instant::now();
            if mine {
                self.make_record(r);
                self.rest(r);
            }
            self.case_room.give_back(n);
            if counted {
                self.weights[0].fetch_add(weight(r), Relaxed);
            }
            if !mine {
                continue;
            }
            self.guesses[0].fetch_add(1, Relaxed);
            self.guesses[2].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        }
    }

    /// A record met for the first time, into the store.
    fn met(&self, r: &[u8]) {
        let d = digest(r);
        if !self.stored.lock().insert(d) {
            return;
        }
        if r.first() != Some(&(SHADER as u8)) && self.guessed.lock().contains(&d) {
            self.guesses[1].fetch_add(1, Relaxed);
        }
        self.index.lock().add(r);
        self.heed(r);
        if let Some(f) = self.store.lock().as_mut() {
            let mut o = Out::default();
            o.bytes(r);
            let _ = f.write_all(&o.0);
        }
    }

    /// Whether `dump` names address `a` (a program's, or a target's whose draws are said).
    pub fn dumps(&self, a: u64) -> bool {
        self.dump.0.contains(&a)
    }

    /// Whether `dump` names anything.
    pub fn dumping(&self) -> bool {
        !self.dump.0.is_empty()
    }

    /// A program's words and translation written out where `dump` asks for them: each translation of it in files of its
    /// own (`-1`, `-2`, ...: a pixel program is translated again for other pixel facts, named at the text's top).
    fn dump(&self, address: u64, stage: &str, code: &[u32], insts: &[rdna::Inst], spirv: &[u32], facts: Option<&crate::draws::PixelFacts>) {
        let (list, Some(dir)) = (&self.dump.0, &self.dump.1) else { return };
        if !list.contains(&address) {
            return;
        }
        static MADE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = MADE.fetch_add(1, Relaxed) + 1;
        let mut text = facts.map(|f| format!("; {f:?}\n")).unwrap_or_default();
        text += &format!("; digest {:#x}\n", digest_words(code));
        text.extend(insts.iter().map(|i| rdna::disasm(i) + "\n"));
        let _ = std::fs::write(dir.join(format!("program-{address:x}-{stage}-{n}.txt")), text);
        let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        let _ = std::fs::write(dir.join(format!("program-{address:x}-{stage}-{n}.spv")), bytes);
    }

    /// `f` translates the program at `address`: with the game's instructions named in the module where it is one written out and
    /// `LINES` asks for it (the others stay as they are, and the driver finds them compiled).
    fn translated<R>(&self, address: u64, code: &[u32], f: impl FnOnce() -> R) -> R {
        rdna::translate::X.with(|c| c.set(experiments(code)));
        let named = LINES.load(Relaxed) && self.dump.0.contains(&address);
        if named {
            rdna::translate::DEBUG_LINES.store(true, Relaxed);
        }
        let r = f();
        if named {
            rdna::translate::DEBUG_LINES.store(false, Relaxed);
        }
        r
    }

    /// The words of the program at `address`, to its end (its last instruction; all that can be read, at
    /// most `readable`, where it can't be decoded).
    pub(crate) fn code(address: u64, readable: usize, read: &dyn Fn(u64, &mut [u32]) -> bool) -> Vec<u32> {
        // (Read in pieces, so that a program ending before an unreadable page is read whole, and no further than to its end. Until 2026-12-27 all that could be read was, megabytes for some hundred
        // words: the first picture of a place stood for a second and more.)
        let (mut code, mut end) = (Vec::new(), rdna::End::default());
        while code.len() < readable {
            let got = code.len();
            code.resize(got + (readable - got).min(if got == 0 { 1024 } else { 4096 }), 0u32);
            if !read(address + 4 * got as u64, &mut code[got..]) {
                code.truncate(got);
                break;
            }
            if let Some(n) = end.find(&code) {
                code.truncate(n);
                return code;
            }
        }
        if let Some(end) = rdna::decode_program(&code).ok().and_then(|v| v.last().map(|l| (l.pc / 4 + l.len as u32) as usize)) {
            code.truncate(end);
        }
        code
    }

    /// The compute program at `address` stores what register `reg` (`rdna::translate::Spec::probe`) holds after the
    /// instruction at `pc` in place of all it stores, from its next making on (diagnosis).
    pub fn probe(&self, address: u64, pc: u32, reg: u32) {
        *self.probed.lock() = Some((address, pc, reg));
        self.compute.lock().retain(|k, _| k.address != address);
    }

    /// The compute program at `address` with its group's threads and COMPUTE_PGM_RSRC2; `readable`
    /// dwords from there on may be read (`read`: the game's memory, false where it can't), its first
    /// words always, the rest only to make it.
    pub fn compute(&self, address: u64, threads: [u32; 3], rsrc2: u32, readable: usize, read: &dyn Fn(u64, &mut [u32]) -> bool) -> Arc<Program> {
        let Some(lies) = Lies::now(address, readable, read) else {
            return Arc::new(Program { pipeline: None, sgpr_dwords: 0, code_at: 0, header_at: 0, error: Some(format!("its words at {address:#x} could not be read")), times: (0, 0), res: Vec::new(), copies: false, notes: false, mended: false, many: false });
        };
        let key = Key { address, rsrc2, threads };
        let before = self.compute.lock().get(&key).cloned();
        if let Some((_, p)) = before.as_ref().filter(|p| p.0 == lies) {
            return p.clone();
        }
        let code = Self::code(address, readable, read);
        if self.probed.lock().is_some_and(|p| p.0 == address) {
            // (Not shared: it is another program.)
            let p = self.compute_counted(address, &code, threads, rsrc2, None);
            self.compute.lock().insert(key, (lies, p.clone()));
            return p;
        }
        let r = compute_record(&code, threads, rsrc2);
        let d = digest(&r);
        // (Made before by whoever makes things in case they are wanted: met all the same.)
        let p = self.compute_made.get(d, || self.compute_counted(address, &code, threads, rsrc2, Some(d))).0;
        self.met(&r);
        self.alike.fetch_add(before.is_some_and(|b| b.0.first == lies.first && !Arc::ptr_eq(&b.1, &p)) as u64, Relaxed);
        self.compute.lock().insert(key, (lies, p.clone()));
        p
    }

    fn declared(&self, spirv: Vec<u32>) -> Vec<u32> {
        declared(&self.gpu.caps, spirv)
    }

    /// What the translator could not do in a program, said once for each kind of it (the addresses and
    /// numbers aside), its first words naming the program.
    fn warned(&self, address: u64, stage: &str, code: &[u32], warnings: &[String]) {
        for w in warnings {
            // ("0x1f0: unsupported ds_append": the same for every place.)
            let kind = w.split_once(": ").filter(|x| x.0.starts_with("0x")).map_or(w.as_str(), |x| x.1).to_string();
            let mut g = self.said.lock();
            let n = g.entry(kind).or_insert(0);
            *n += 1;
            if *n == 1 {
                gpu::say(1, &format!("programs: a {stage} program of {} words (at {address:#x}, beginning {:08x?}): {w}", code.len(), &code[..code.len().min(4)]));
            }
        }
    }

    /// `of`: the digest of its record.
    fn compute_counted(&self, address: u64, code: &[u32], threads: [u32; 3], rsrc2: u32, of: Option<u128>) -> Arc<Program> {
        let p = Arc::new(self.make_compute(address, code, threads, rsrc2, of));
        self.counted(p.pipeline.is_some(), p.times);
        self.took.lock().push(("compute", (digest_words(code) >> 64) as u64, code.len() as u32, p.times.0, p.times.1));
        self.failed("compute", address, code, p.error.as_deref());
        if p.times.1 > 10_000_000 {
            gpu::say(0, &format!("programs: a compute program of {} words took {:.1} s to compile", code.len(), p.times.1 as f64 / 1e6));
        }
        p
    }

    /// A program that can't be made: its name and why.
    fn failed(&self, stage: &str, address: u64, code: &[u32], why: Option<&str>) {
        if let Some(e) = why {
            gpu::say(1, &format!("programs: the {stage} program {:016x} ({} words, at {address:#x}) can't be made: {e}", (digest_words(code) >> 64) as u64, code.len()));
        }
    }

    fn counted(&self, made: bool, times: (u64, u64)) {
        self.counts[if made { 0 } else { 1 }].fetch_add(1, Relaxed);
        self.counts[2].fetch_add(times.0, Relaxed);
        self.counts[3].fetch_add(times.1, Relaxed);
        self.counts[4].fetch_max(times.1, Relaxed);
    }

    /// What was made of the record with this digest before, by the same translator. (Not where programs are written out as they are made.)
    fn made_before(&self, of: Option<u128>) -> Option<Arc<crate::made::Entry>> {
        of.filter(|_| !self.dumping()).and_then(|d| self.made.get(d))
    }

    fn make_compute(&self, address: u64, code: &[u32], threads: [u32; 3], rsrc2: u32, of: Option<u128>) -> Program {
        let t0 = std::time::Instant::now();
        // (One of an experiment is neither looked for nor kept.)
        let of = of.filter(|_| experiments(code) == 0).map(|d| made_of(d, code));
        let failed = |e: String| Program { pipeline: None, sgpr_dwords: 0, code_at: 0, header_at: 0, error: Some(e), times: (t0.elapsed().as_micros() as u64, 0), res: Vec::new(), copies: false, notes: false, mended: false, many: false };
        if threads.contains(&0) {
            return failed(format!("its groups have no threads ({threads:?})"));
        }
        let probe = self.probed.lock().filter(|p| p.0 == address).map(|p| (p.1, p.2));
        let lanes = self.gpu.caps.lanes;
        let wave = (lanes.0..=lanes.1).contains(&32);
        let at_once = if wave { 32 } else { 0 };
        if let Some(e) = self.made_before(of) {
            if let Some((f, p)) = e.facts.as_ref().and_then(|f| self.gpu.compute_known(&e.name, at_once).map(|p| (f, p))) {
                self.counts[5].fetch_add(1, Relaxed);
                self.woke(t0.elapsed().as_micros() as u64);
                return Program { pipeline: Some(p), sgpr_dwords: f.sgpr_dwords, code_at: f.code_at, header_at: f.header_at, error: None, times: (0, t0.elapsed().as_micros() as u64), res: f.res.clone(), copies: f.copies, notes: f.notes, mended: f.mended, many: f.many };
            }
        }
        let (out, insts, plan) = match self.translated(address, code, || compute_module(code, threads, rsrc2, self.windows, wave, self.gpu.caps.lanes_seen, probe)) {
            Ok(x) => x,
            Err(e) => return failed(e),
        };
        self.dump(address, "cs", code, &insts, &out.spirv, None);
        let notes = out.notes_at.is_some();
        self.warned(address, "compute", code, &out.warnings);
        let t1 = std::time::Instant::now();
        let made = self.gpu.module(&self.declared(out.spirv)).and_then(|m| self.gpu.compute(&m, at_once));
        let times = ((t1 - t0).as_micros() as u64, t1.elapsed().as_micros() as u64);
        let more = if notes { rdna::translate::notes::WORDS } else { 0 } + if out.mended { rdna::translate::MEND_WORDS } else { 0 };
        let mended = out.mended;
        let (sgpr_dwords, code_at, header_at) = (rdna::translate::sgpr_data_dwords(&plan) + more, rdna::translate::code_base_offset(&plan), rdna::translate::addr_info_offset(&plan));
        let res = plan.resources.clone();
        let (copies, many) = (digest_words(code) == crate::known::COPY, crate::known::many(code));
        if let (Some(d), Some(name)) = (of, made.as_ref().ok().and_then(|p| p.name())) {
            let facts = crate::made::Facts { sgpr_dwords, code_at, header_at, copies, notes, mended, many, res: res.clone(), ..Default::default() };
            self.made.put(d, crate::made::Entry { name: name.to_vec(), facts: Some(facts) });
        }
        match made {
            Ok(p) => Program { pipeline: Some(p), sgpr_dwords, code_at, header_at, error: None, times, res, copies, notes, mended, many },
            Err(e) => Program { pipeline: None, sgpr_dwords, code_at, header_at, error: Some(format!("making its pipeline: {e}")), times, res, copies: false, notes: false, mended: false, many: false },
        }
    }

    /// A graphics stage's program at `st` (the vertex stage when `pixel` is None, else the pixel
    /// stage with those facts), read as `compute` reads programs. `start`: the user SGPR a vertex
    /// program takes its draw's start instance in (from Vulkan's base instance here).
    pub fn shader(&self, st: &crate::draws::Stage, pixel: Option<&crate::draws::PixelFacts>, start: Option<u32>, readable: usize, read: &dyn Fn(u64, &mut [u32]) -> bool) -> Arc<Shader> {
        let failed = |e: String| Arc::new(Shader { error: Some(e), ..Default::default() });
        let Some(lies) = Lies::now(st.address, readable, read) else { return failed(format!("its words at {:#x} could not be read", st.address)) };
        let key = ShaderKey { address: st.address, rsrc2: st.rsrc2, pixel: pixel.copied(), start };
        let before = self.shaders.lock().get(&key).cloned();
        if let Some((_, p)) = before.as_ref().filter(|p| p.0 == lies) {
            return p.clone();
        }
        let code = Self::code(st.address, readable, read);
        let r = shader_record(&code, st.rsrc2, pixel, start, &Formats::default());
        let sh = self.shader_made(&r, st.address, &Drawing { code, rsrc2: st.rsrc2, pixel: pixel.copied(), start, formats: Formats::default() }).0;
        self.met(&r);
        self.alike.fetch_add(before.is_some_and(|b| b.0.first == lies.first && !Arc::ptr_eq(&b.1, &sh)) as u64, Relaxed);
        self.shaders.lock().insert(key, (lies, sh.clone()));
        sh
    }

    /// A vertex program made for formats is known by the general one's number from here on.
    fn known_for(&self, p: &Drawing, sh: &Shader) {
        if p.formats.any() && sh.error.is_none() {
            let general = number(&shader_record(&p.code, p.rsrc2, None, p.start, &Formats::default()));
            self.fixed.lock().insert((general, p.formats), sh.id);
        }
    }

    /// The pipeline `key` of the general programs `vs` and `ps`, with the vertex program made for a draw's `formats` in its place. None: it isn't there (yet): to be
    /// asked for (`ask_fixed`) once the general one is at hand.
    pub fn fixed(&self, key: &GfxKey, vs: &Arc<Shader>, ps: Option<&Arc<Shader>>, formats: &Formats) -> Option<Arc<Pipeline>> {
        let how = self.fixes.load(Relaxed);
        let colours = key.colors.iter().any(|c| *c != 0);
        if how == 0 || self.dumping() || how == 3 && !colours || how == 4 && colours {
            return None;
        }
        let there = |me: &Self| {
            let id = *me.fixed.lock().get(&(vs.id, *formats))?;
            me.pipelines.map.lock().get(&GfxKey { vs: id, ..*key }).cloned().flatten()
        };
        if let Some(p) = there(self) {
            return p;
        }
        // (Finished on the disk: taken from there now, a millisecond. The general one needn't be there at all, `covered`.)
        let id = self.fixed.lock().get(&(vs.id, *formats)).copied();
        if self.rests && let Some(id) = id {
            let k = GfxKey { vs: id, ..*key };
            let sh = self.by_id.lock().get(&id).cloned();
            if let Some(sh) = sh.filter(|_| self.on_disk(&pipeline_record(&k))) {
                return self.pipeline(&k, &sh, ps.map(|p| &**p)).ok();
            }
        }
        if how >= 2 {
            self.make_fixed(&Asked { key: *key, vs: vs.clone(), ps: ps.cloned(), formats: *formats });
            return there(self).flatten();
        }
        None
    }

    /// Asks for what `fixed` didn't have: made on a thread of its own while the general one draws, the same picture to the last bit. (Not before the general one is made:
    /// while a program is being compiled, NVIDIA's driver refuses every kept pipeline it is part of, `VK_PIPELINE_COMPILE_REQUIRED`. The general one, kept, was refused so and
    /// compiled again in the middle of a frame: 0.3 to 0.6 s of standstill, found 2026-12-24, some fifty times that evening.)
    pub fn ask_fixed(self: &Arc<Self>, key: &GfxKey, vs: &Arc<Shader>, ps: Option<&Arc<Shader>>, formats: &Formats) {
        if self.fixes.load(Relaxed) != 1 || self.dumping() {
            return;
        }
        let mut g = self.asked.lock();
        if g.1.insert((*key, *formats)) {
            g.0.push_back(Asked { key: *key, vs: vs.clone(), ps: ps.cloned(), formats: *formats });
            if !std::mem::replace(&mut g.2, true) {
                for _ in 0..2 {
                    let me = self.clone();
                    let _ = std::thread::Builder::new().name("render-formats".into()).spawn(move || loop {
                        let ask = {
                            let mut g = me.asked.lock();
                            loop {
                                match g.0.pop_front() {
                                    Some(a) => break a,
                                    None => me.more_asked.wait(&mut g),
                                }
                            }
                        };
                        me.make_fixed(&ask);
                    });
                }
            }
            drop(g);
            self.more_asked.notify_one();
        }
    }

    fn make_fixed(&self, a: &Asked) {
        let mut i = In(&a.vs.of);
        let Some(p) = i.u32().and_then(|_| read_shader(&mut i)) else { return };
        let p = Drawing { formats: a.formats, ..p };
        let r = shader_record(&p.code, p.rsrc2, None, p.start, &p.formats);
        let (sh, new) = self.shader_made(&r, 0, &p);
        if new {
            self.met(&r);
        }
        self.known_for(&p, &sh);
        if sh.error.is_none() {
            let _ = self.pipeline(&GfxKey { vs: sh.id, ..a.key }, &sh, a.ps.as_deref());
        }
    }

    fn shader_made(&self, record: &[u8], address: u64, p: &Drawing) -> (Arc<Shader>, bool) {
        let d = digest(record);
        let (pixel, code) = (p.pixel.as_ref(), &p.code[..]);
        self.shaders_made.get(d, || {
            // (Its number by its content: the same at every start, as the store's pipelines name it.)
            let sh = Arc::new(self.make_shader(d, record, address, p));
            self.counted(sh.error.is_none(), sh.times);
            self.took.lock().push((if pixel.is_some() { "pixel" } else { "vertex" }, sh.id, code.len() as u32, sh.times.0, sh.times.1));
            self.failed(if pixel.is_some() { "pixel" } else { "vertex" }, address, code, sh.error.as_deref());
            self.by_id.lock().insert(sh.id, sh.clone());
            sh
        })
    }

    fn make_shader(&self, d: u128, record: &[u8], address: u64, p: &Drawing) -> Shader {
        self.heed(record);
        let (pixel, code) = (p.pixel.as_ref(), &p.code[..]);
        let t0 = std::time::Instant::now();
        let id = d as u64 | 1;
        // (What a pipeline that isn't in the store needs of it is made then.)
        let with = |f: crate::made::Facts, times| Shader {
            of: record.to_vec(),
            sgpr_dwords: f.sgpr_dwords,
            code_at: f.code_at,
            header_at: f.header_at,
            param_mask: f.param_mask,
            mrt_mask: f.mrt_mask,
            in_mask: f.in_mask,
            writes: f.writes,
            nothing: f.nothing,
            corners: f.corners,
            typed: if pixel.is_none() && !p.formats.any() { Typed::of(&f.res) } else { Typed::default() },
            res: f.res,
            times,
            id,
            ..Default::default()
        };
        if let Some(f) = self.made_before(Some(d)).and_then(|e| e.facts.clone()) {
            self.counts[5].fetch_add(1, Relaxed);
            return with(f, (0, 0));
        }
        let failed = |e: String| Shader { error: Some(e), times: (t0.elapsed().as_micros() as u64, 0), id, ..Default::default() };
        let (out, insts, plan) = match self.translated(address, code, || drawing_module(p, self.windows, Corners::of(&self.gpu.caps), self.gpu.caps.quads)) {
            Ok(x) => x,
            Err(e) => return failed(e),
        };
        self.warned(address, if pixel.is_some() { "pixel" } else { "vertex" }, code, &out.warnings);
        self.dump(address, if pixel.is_some() { "ps" } else { "vs" }, code, &insts, &out.spirv, pixel);
        let t1 = std::time::Instant::now();
        let module = self.gpu.module(&self.declared(out.spirv));
        let times = ((t1 - t0).as_micros() as u64, t1.elapsed().as_micros() as u64);
        let facts = crate::made::Facts {
            sgpr_dwords: rdna::translate::sgpr_data_dwords(&plan),
            code_at: rdna::translate::code_base_offset(&plan),
            header_at: rdna::translate::addr_info_offset(&plan),
            param_mask: out.param_mask,
            mrt_mask: out.mrt_mask,
            in_mask: out.in_mask,
            writes: plan.resources.iter().any(|r| r.written),
            copies: false,
            notes: false,
            mended: false,
            many: false,
            nothing: out.nothing,
            corners: out.bary_gs.clone(),
            res: plan.resources.clone(),
        };
        match module {
            Ok(m) => {
                self.made.put(d, crate::made::Entry { name: Vec::new(), facts: Some(facts.clone()) });
                let sh = with(facts, times);
                let _ = sh.module.set(Some(m));
                sh
            }
            Err(e) => Shader { error: Some(format!("its module: {e}")), times, id, ..Default::default() },
        }
    }

    /// Its module: made now where the shader came out of the store.
    fn module<'a>(&self, sh: &'a Shader) -> Option<&'a Module> {
        let made = || {
            let mut i = In(&sh.of);
            i.u32()?;
            let p = read_shader(&mut i)?;
            let (out, ..) = drawing_module(&p, self.windows, Corners::of(&self.gpu.caps), self.gpu.caps.quads).ok()?;
            self.gpu.module(&self.declared(out.spirv)).ok()
        };
        sh.module.get_or_init(made).as_ref()
    }

    /// `sh`, a pixel program, for a pipeline whose targets don't take all the colours it writes: a module of its own, where AMD's older compiler makes it (`rdna::spare`). None: the one it has.
    fn module_for(&self, sh: &Shader, key: &GfxKey) -> Option<Module> {
        let taken = taken(key);
        if !self.gpu.caps.one_step || sh.mrt_mask & !(taken as u32) == 0 {
            return None;
        }
        let mut i = In(&sh.of);
        i.u32()?;
        let (out, ..) = drawing_module_for(&read_shader(&mut i)?, taken, self.windows, Corners::of(&self.gpu.caps), self.gpu.caps.quads).ok()?;
        self.gpu.module(&self.declared(out.spirv)).ok()
    }

    /// The graphics pipeline of `vs` and `ps` with the fixed state `key` (made the first time; None:
    /// the device refused it, said once).
    pub fn pipeline(&self, key: &GfxKey, vs: &Shader, ps: Option<&Shader>) -> Result<Arc<Pipeline>, String> {
        let p = self.pipeline_made(key, vs, ps);
        self.met(&pipeline_record(key));
        p
    }
    /// The same for whoever only makes it.
    fn pipeline_made(&self, key: &GfxKey, vs: &Shader, ps: Option<&Shader>) -> Result<Arc<Pipeline>, String> {
        let mut why = "refused before".to_string();
        let made = || match self.make_pipeline(key, vs, ps) {
            Ok(p) => Some(Arc::new(p)),
            Err(e) => {
                why = e;
                None
            }
        };
        self.pipelines.get(*key, made).0.ok_or(why)
    }

    fn make_pipeline(&self, key: &GfxKey, vs: &Shader, ps: Option<&Shader>) -> Result<Pipeline, String> {
        let topology = match key.topology & !RESTART {
            0 => gpu::Topology::Points,
            1 => gpu::Topology::Lines,
            2 => gpu::Topology::LineStrip,
            4 => gpu::Topology::TriangleStrip,
            5 => gpu::Topology::TriangleFan,
            _ => gpu::Topology::Triangles,
        };
        let blend = key.blend.map(|b| gpu::Blend { enable: b.enable, color: b.color, alpha: b.alpha, mask: b.mask });
        let d = gpu::PipelineDesc {
            vertex: None,
            geometry: None,
            pixel: None,
            topology,
            restart: key.topology & RESTART != 0,
            blend,
            colors: key.colors.map(gpu::Format),
            depth: gpu::Format(key.depth),
            samples: 1,
            wireframe: false,
            clamp_depth: key.clamp,
            alpha_to_coverage: false,
            undrawn: false,
        };
        let corners = ps.filter(|_| key.rect.is_none() && matches!(topology, gpu::Topology::Triangles | gpu::Topology::TriangleStrip | gpu::Topology::TriangleFan)).and_then(|p| p.corners.as_ref());
        let stages = [true, key.rect.is_some() || corners.is_some(), ps.is_some()];
        let of = self.pipeline_as(digest(&pipeline_record(key)), key.ps);
        let t = std::time::Instant::now();
        let took = |t: std::time::Instant| {
            let us = t.elapsed().as_micros() as u64;
            self.counts[3].fetch_add(us, Relaxed);
            self.counts[4].fetch_max(us, Relaxed);
            self.took.lock().push(("pipeline", key.ps, 0, 0, us));
        };
        let both = [key.vs, key.ps];
        if let Some(e) = self.made_before(Some(of)) {
            // (Asked again as long as another pipeline with one of its programs was being compiled meanwhile.)
            for again in (0..8).rev() {
                let before = self.compiling.seen(both).0;
                let beside = |me: &Self| { let (begun, now) = me.compiling.seen(both); now > 0 || begun != before };
                match self.gpu.graphics_known(&e.name, &d, stages, again == 0) {
                    Ok(p) => {
                        self.counts[5].fetch_add(1, Relaxed);
                        self.woke(t.elapsed().as_micros() as u64);
                        took(t);
                        return Ok(p);
                    }
                    Err(gpu::Unkept::Nothing) => break,
                    // (Refused for good only where nothing was beside it: asked once more, and forgotten then.)
                    Err(gpu::Unkept::Refused) if !beside(self) => {
                        if let Ok(p) = self.gpu.graphics_known(&e.name, &d, stages, true) {
                            self.counts[5].fetch_add(1, Relaxed);
                            took(t);
                            return Ok(p);
                        }
                        break;
                    }
                    Err(gpu::Unkept::Refused) => self.compiling.wait(both),
                }
            }
        }
        let gs = match key.rect {
            Some((params, out)) => Some(
                self.rect_stages
                    .get((params, out), || {
                        let words = rdna::translate::gs::rect_list_gs(params, out);
                        if let (false, Some(dir)) = (self.dump.0.is_empty(), &self.dump.1) {
                            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                            let _ = std::fs::write(dir.join(format!("rect-gs-{params:x}-{out:x}.spv")), bytes);
                        }
                        self.gpu.module(&words).map(Arc::new)
                    })
                    .0?,
            ),
            None => match (corners, ps) {
                (Some(io), Some(p)) => Some(self.corner_stages.get((vs.param_mask, key.ps), || self.gpu.module(&rdna::translate::gs::bary_gs(vs.param_mask, p.in_mask, io)).map(Arc::new)).0?),
                _ => None,
            },
        };
        let own = ps.and_then(|p| self.module_for(p, key));
        let d = gpu::PipelineDesc { vertex: self.module(vs), geometry: gs.as_deref(), pixel: own.as_ref().or_else(|| self.module(ps?)), ..d };
        if d.vertex.is_none() || d.pixel.is_none() != ps.is_none() {
            return Err("a program of its can't be made again".into());
        }
        let t = std::time::Instant::now();
        let r = {
            let _here = self.compiling.begin(both);
            self.gpu.graphics(&d)
        };
        took(t);
        if let Some(name) = r.as_ref().ok().and_then(|p| p.name()) {
            self.made.put(of, crate::made::Entry { name: name.to_vec(), facts: None });
        }
        r
    }

    pub fn line(&self) -> String {
        let c = |i: usize| self.counts[i].load(Relaxed);
        let (has, all) = LOADED.lock().as_ref().map_or((0, 0), |l| (self.firsts.lock().iter().filter(|f| l.contains(*f)).count(), l.len()));
        let (done, of) = (self.warmed[0].load(Relaxed), self.warmed[1].load(Relaxed));
        let w = |i: usize| self.woken[i].load(Relaxed);
        let (asked, waiting) = { let g = self.asked.lock(); (g.1.len(), g.0.len()) };
        format!(
            "{} programs made ({} in case they are wanted, {} of those used since, {:.1} s of their own threads, {} bundles in line), {} failed, {} vertex programs for their buffers' formats ({} pipelines of them asked for in play, {} still to make) ({} with their pipelines out of the store whole; {:.1} s translating, {:.1} s making pipelines, the longest {:.1} s{}); {} came to lie where another had that begins with the same words, {} kept pipelines refused for good",
            c(0),
            self.guesses[0].load(Relaxed),
            self.guesses[1].load(Relaxed),
            self.guesses[2].load(Relaxed) as f64 / 1e6,
            self.cases(),
            c(1),
            self.fixed.lock().len(),
            asked,
            waiting,
            c(5),
            c(2) as f64 / 1e6,
            c(3) as f64 / 1e6,
            c(4) as f64 / 1e6,
            if of > 0 { format!("; {done} of the store's {of} made ahead or finished on the disk, {} taken from there in {:.1} ms on the mean and {:.1} at the most ({} as their file was read), {} gone back; the engine has loaded {all} programs, {has} of the store's {} among them", w(0), w(1) as f64 / 1e3 / w(0).max(1) as f64, w(2) as f64 / 1e3, self.early.load(Relaxed), self.resting[1].load(Relaxed), self.firsts.lock().len()) } else { String::new() },
            self.alike.load(Relaxed),
            self.gpu.refused()
        )
    }
}

/// Whether a program runs 64 lanes a wave: no instruction of it saves or writes EXEC's 32-bit form
/// (as the released renderer and the checks decide it).
fn wave64(insts: &[rdna::Inst]) -> bool {
    !insts.iter().any(|i| i.name().is_some_and(|n| n.ends_with("_saveexec_b32") || n.ends_with("_wrexec_b32")))
}

/// The dimension a program's instructions use on image resource `r`.
fn image_dim(insts: &[rdna::Inst], plan: &Plan, r: usize) -> ImageDim {
    for i in insts {
        if i.enc != rdna::Enc::Mimg {
            continue;
        }
        if plan.inst_res.get(&i.pc).is_some_and(|&(ri, _)| ri == r) {
            return match i.mimg_dim() {
                0 => ImageDim::D1,
                1 => ImageDim::D2,
                2 => ImageDim::D3,
                3 => ImageDim::Cube,
                4 => ImageDim::D1Array,
                5 => ImageDim::D2Array,
                6 => ImageDim::D2Msaa,
                7 => ImageDim::D2MsaaArray,
                _ => ImageDim::D2,
            };
        }
    }
    ImageDim::D2
}

/// The resources' specs (taken over from the released renderer's `native::compile::resources_for`):
/// typed buffers with run-time formats, images by their instructions' dimension (3D and cube reads
/// of images never written: 3D-or-2D and cube-or-2D), float class, colour views.
fn resources_for(insts: &[rdna::Inst], plan: &Plan) -> Vec<ResSpec> {
    plan.resources
        .iter()
        .enumerate()
        .map(|(i, r)| match r.kind {
            ResKind::Buffer => ResSpec::Buffer { format: if r.formatted { FORMAT_RT } else { 0 }, dst_sel: 0 },
            ResKind::Global => ResSpec::Global,
            ResKind::Sampler => ResSpec::Sampler,
            ResKind::Image | ResKind::ImageTable => {
                let dim = image_dim(insts, plan, i);
                let dim = if dim == ImageDim::D3 && r.kind == ResKind::Image && !r.written { ImageDim::D3OrD2 } else { dim };
                let dim = if dim == ImageDim::Cube && r.kind == ResKind::Image && !r.written { ImageDim::CubeOr2D } else { dim };
                ResSpec::Image { dim, class: NumClass::Float, depth: false }
            }
        })
        .collect()
}

/// A stage's spec in the full-native binding before any program's facts (the released renderer's
/// `native_spec_plain`, then `Spec::numbers_form`, with the lean loads and grouped scalar loads the
/// checks translated with).
pub fn plain_spec(stage: Stage) -> Spec {
    Spec {
        stage,
        user_sgprs: 0,
        user_base: 0,
        code_base: 0,
        wave64: true,
        ps_input_addr: 0,
        placed: false,
        ps_inputs: Vec::new(),
        barycentric: true,
        bary_gs: false,
        mrt: [MrtSpec::default(); 8],
        cs_local_size: [1, 1, 1],
        cs_rsrc2: 0,
        resources: Vec::new(),
        binding_base: 0,
        probe: None,
        force_dispatcher: false,
        dispatcher_for_loops: false,
        dom_nest: true,
        reg_vars: true,
        lane_guards: true,
        mip_views: true,
        lod_stats: true,
        early_tests: false,
        early_ok: false,
        per_lane: false,
        lane_votes: false,
        lockstep_off: false,
        quads: false,
        sg_waves: false,
        wave_sg: false,
        sg_appends: false,
        known_active: true,
        exact_loads: false,
        lean_loads: true,
        smem_groups: true,
        base_instance_sgpr: None,
        addresses: true,
        pt_linear: false,
        fixed: Vec::new(),
        mends: Vec::new(),
        many: false,
        picks: None,
        heat: rdna::translate::native::HEAT.load(Relaxed),
        // (Pixel programs can't without giving up their early depth test.)
        tells: rdna::translate::native::HEAT.load(Relaxed) && stage == Stage::Vertex,
        one_step: rdna::translate::native::ONE_STEP.load(Relaxed),
        signed: rdna::translate::native::SIGNED.load(Relaxed),
        quad_slopes: rdna::translate::native::QUAD_SLOPES.load(Relaxed),
        numbers: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whichever of a pixel program's colours a pass takes, its data lie where whoever draws puts them (`drawing_module_for`). s_load_dwordx8 s[8:15], s[0:1], 0x40; s_load_dwordx4 s[16:19], s[0:1], 0x60;
    /// image_sample v4, v[0:1], s[8:15], s[16:19]; exp mrt1 v4; exp mrt0 v0, v1 done vm; s_endpgm: for the first colour alone nobody needs the texture, nor what tells of it.
    #[test]
    fn a_program_has_one_layout_whatever_a_pass_takes() {
        let code = vec![0xF40C_0200, 0xFA00_0040, 0xF408_0400, 0xFA00_0060, 0xF080_0108, 0x0082_0400, 0xF800_0011, 0x0000_0004, 0xF800_1803, 0x0000_0100, 0xBF81_0000];
        let names: Vec<_> = rdna::decode_program(&code).unwrap().iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(names, ["s_load_dwordx8", "s_load_dwordx4", "image_sample", "exp", "exp", "s_endpgm"]);
        let pixel = crate::draws::PixelFacts { input_addr: 2, placed: false, inputs: Default::default(), mrt: Default::default(), wave64: true, early_tests: false, early_ok: false };
        let p = Drawing { code, rsrc2: 2 << 1, pixel: Some(pixel), start: None, formats: Formats::default() };
        let before = rdna::translate::native::ONE_STEP.swap(true, Relaxed);
        let made = [0xFF, 0b01].map(|taken| drawing_module_for(&p, taken, true, Corners::Device, true));
        rdna::translate::native::ONE_STEP.store(before, Relaxed);
        let [whole, less] = made.map(|m| m.unwrap());
        let looks = |l: &[rdna::Inst]| l.iter().filter(|i| i.name() == Some("image_sample")).count();
        assert_eq!((looks(&whole.1), looks(&less.1)), (1, 0));
        let lies = |p: &Plan| (rdna::translate::sgpr_data_dwords(p), rdna::translate::code_base_offset(p), rdna::translate::addr_info_offset(p));
        assert_eq!(lies(&whole.2), lies(&less.2));
        assert!(whole.2.loads.len() + whole.2.resources.len() > 0);
    }

    /// A file's drawing programs name the pipelines that were made of two of them, whatever formats the vertex program was made for.
    #[test]
    fn a_file_read_again_names_its_pipelines() {
        let vs = |code: &[u32], formats: &[u32]| shader_record(code, 7, None, None, &Formats::of(formats));
        let (a, b, a2, other) = (vs(&[1, 2, 3], &[]), vs(&[4, 5], &[]), vs(&[1, 2, 3], &[21]), vs(&[9], &[]));
        assert_ne!(number(&a), number(&a2));
        let key = |v: &[u8], p: Option<&[u8]>| GfxKey { vs: number(v), ps: p.map_or(0, number), ..read_pipeline(&mut In(&pipeline_record(&GfxKey { vs: 1, ps: 1, topology: 4, colors: [0; 8], blend: Default::default(), depth: 0, clamp: false, rect: None })[4..])).unwrap() };
        let pipes = [key(&a, Some(&b)), key(&a2, Some(&b)), key(&a, None), key(&a, Some(&other)), key(&other, None)];
        let mut x = Index::default();
        for r in [&a, &b, &a2, &other, &a].into_iter().cloned().chain(pipes.iter().chain([&pipes[0]]).map(pipeline_record)) {
            x.add(&r);
        }
        let mut l = x.of(&[digest_words(&[1, 2, 3]), digest_words(&[4, 5]), digest_words(&[77])]);
        l.sort_by_key(|k| pipes.iter().position(|p| p == k));
        assert_eq!(l, pipes[..3]);
        assert!(x.of(&[digest_words(&[4, 5])]).is_empty());
    }

    #[test]
    fn large_programs_beside_each_other_as_memory_allows() {
        let r = Room::default();
        // (The first in any case, however little there is; small ones always.)
        assert!(r.take(5000, 100) && r.take(0, 100));
        assert!(!r.take(5000, 12_000) && !r.take(700, 7_000), "5,000 are promised, 2,048 stay for others");
        assert!(r.take(700, 7_748) && r.take(5000, 12_748));
        r.give_back(5000);
        r.give_back(5000);
        assert!(!r.take(5000, 7_747) && r.take(5000, 7_748));
        r.give_back(700);
        r.give_back(5000);
        assert_eq!(*r.taken.lock(), (0, 0));
        let record = |words: usize| compute_record(&vec![0; words], [8, 8, 1], 0);
        assert_eq!([500, 3000, 13_000, 15_000].map(|w| need(&record(w), false)), [0, 700, 1500, 5000]);
        assert_eq!([500, 3000, 13_000, 15_000].map(|w| need(&record(w), true)), [0, 400, 900, 2100]);
    }

    #[test]
    fn the_stores_records_come_back() {
        let facts = crate::draws::PixelFacts {
            input_addr: 0x702,
            placed: true,
            inputs: [rdna::translate::PsInput { param: 3, flat: true, default: Some(2) }, rdna::translate::PsInput { param: 1, flat: false, default: None }].into_iter().collect(),
            mrt: std::array::from_fn(|m| MrtSpec { export_format: m as u8, class: (m % 3) as u8 }),
            wave64: true,
            early_tests: false,
            early_ok: true,
        };
        let general = Formats::default();
        let r = shader_record(&[1, 2, 3], 0x55, Some(&facts), None, &general);
        let mut i = In(&r[4..]);
        let p = Drawing { code: vec![1, 2, 3], rsrc2: 0x55, pixel: Some(facts), start: None, formats: general };
        assert_eq!(read_shader(&mut i), Some(p.clone()));
        let v = shader_record(&[1, 2, 3], 0x55, None, Some(0), &general);
        assert_eq!(read_shader(&mut In(&v[4..])), Some(Drawing { pixel: None, start: Some(0), ..p.clone() }));
        assert_ne!(digest(&r), digest(&v));
        // Made for formats: another program, which the general one's pipelines are covered by.
        let mut f = Formats::default();
        f.put(1, 77 << 12 | 0xFAC);
        f.put(2, 0xFAC);
        let w = shader_record(&[1, 2, 3], 0x55, None, Some(0), &f);
        assert_eq!(read_shader(&mut In(&w[4..])), Some(Drawing { pixel: None, start: Some(0), formats: f, ..p }));
        let key = |vs: &[u8], ps: u64| GfxKey { vs: number(vs), ps, topology: 4, colors: [0; 8], blend: Default::default(), depth: 20, clamp: false, rect: None };
        let pipes = [key(&v, 5), key(&w, 5), key(&v, 7)].map(|k| pipeline_record(&k)).to_vec();
        assert_eq!(covered(&[r, v.clone(), w], &pipes).into_iter().collect::<Vec<_>>(), [key(&v, 5)]);
        let mut k = GfxKey { vs: 7, ps: 9, topology: 4, colors: [10, 0, 24, 0, 0, 0, 0, 0], blend: Default::default(), depth: 20, clamp: true, rect: Some((3, 0xFFFF)) };
        k.blend[2] = crate::draws::Blend { enable: true, color: [2, 6, 1], alpha: [2, 1, 5], mask: 7 };
        assert_eq!(read_pipeline(&mut In(&pipeline_record(&k)[4..])), Some(k));
        k.rect = None;
        assert_eq!(read_pipeline(&mut In(&pipeline_record(&k)[4..])), Some(k));
    }

    /// A draw's formats behind its SGPRs: two of them in a table a table names, one in the SGPRs, one that isn't written yet.
    #[test]
    fn a_draws_formats() {
        use rdna::analysis::{Prov, Ptr, Resource};
        let of = |p: Prov, formatted: bool| Resource { kind: ResKind::Buffer, dwords: vec![Prov::Unknown, Prov::Unknown, Prov::Unknown, p], written: false, read: true, formatted, atomic: false, table: None, extent: None };
        let far = |at: u32| Prov::Mem(Ptr::Mem(Box::new(Ptr::User(2)), 0x20), at);
        let res = [of(far(0x1C), true), of(far(0), false), of(far(0x4C), true), of(Prov::User(6), true), of(Prov::Unknown, true), of(far(0x5C), true)];
        let t = Typed::of(&res);
        assert_eq!((t.here.clone(), t.tables.len(), t.tables[0].from, t.tables[0].len), (vec![(2, 6)], 1, 0x1C, 17));
        let read = |a: u64, out: &mut [u32]| {
            for (k, w) in out.iter_mut().enumerate() {
                *w = match a + 4 * k as u64 {
                    0x1_0000_0020 => 0x500,
                    0x1_0000_0024 => 0xABCD_0002,
                    0x2_0000_051C => 0xFFF8_0000 | 13 << 12 | 0x3AC,
                    0x2_0000_054C => 77 << 12 | 0xFAC,
                    _ => 0,
                };
            }
            true
        };
        let user = [9, 9, 0, 0xFFFF_0001, 9, 9, 56 << 12 | 0xFAC];
        let f = t.read(&user, &read, &mut |_, _| None);
        let k = rdna::translate::FIXED;
        assert_eq!(f.0[..5], [k | 13 << 12 | 0x3AC, k | 77 << 12 | 0xFAC, k | 56 << 12 | 0xFAC, 0, 0]);
        assert_eq!(f.words().len(), 3);
        // (By the table's address alone the second time.)
        let t = Typed::of(&res[..3]);
        let mut memo = None;
        let mut known = |a: u64, f: Option<&Formats>| match f {
            Some(f) => { memo = Some((a, *f)); None }
            None => memo.filter(|m| m.0 == a).map(|m| m.1),
        };
        let first = t.read(&user, &read, &mut known);
        let nothing_there = |a: u64, out: &mut [u32]| a == 0x1_0000_0020 && read(a, out);
        assert_eq!(t.read(&user, &nothing_there, &mut known), first);
        assert!(first.any() && !t.read(&user, &|_, _| false, &mut |_, _| None).any());
    }

    /// The variants of samplers (`rdna::translate::native::SAMPLER_VARIANTS`) a module reads: what is added to a sampler's number times four.
    fn sampler_variants(spirv: &[u32]) -> Vec<u32> {
        let (mut at, mut numbers, mut rows, mut out) = (5, HashMap::new(), Vec::new(), Vec::new());
        while at < spirv.len() {
            let (n, op) = ((spirv[at] >> 16) as usize, spirv[at] & 0xFFFF);
            let w = &spirv[at..at + n];
            match op {
                // (OpConstant, OpIMul, OpIAdd.)
                43 if n == 4 => drop(numbers.insert(w[2], w[3])),
                132 if numbers.get(&w[4]) == Some(&rdna::translate::native::SAMPLER_VARIANTS) => rows.push(w[2]),
                128 if rows.contains(&w[3]) => out.push(numbers[&w[4]]),
                _ => {}
            }
            at += n;
        }
        out
    }

    /// A level a program chose itself is never moved by the upscalers' finer levels, whether its sampler reads otherwise too or not
    /// (sprites took the light of others, 2026-12-24).
    #[test]
    fn a_level_a_program_chose() {
        // s_load_dwordx8 s[8:15], s[0:1], 0x0; s_load_dwordx8 s[16:23], s[0:1], 0x20; s_load_dwordx4 s[4:7], s[0:1], 0x40; v_mov_b32 v0 to v2, 0
        let begin = [0xF40C_0200, 0xFA00_0000, 0xF40C_0400, 0xFA00_0020, 0xF408_0100, 0xFA00_0040, 0x7E00_0280, 0x7E02_0280, 0x7E04_0280];
        // image_sample_l v3, v[0:2], s[8:15], s[4:7] dmask 1 dim 2d; image_sample v3, v[0:1], the same; image_store v3, v[0:1], s[16:23]; s_endpgm
        let (chosen, plain, end) = ([0xF090_0108, 0x0022_0300], [0xF080_0108, 0x0022_0300], [0xF020_0108, 0x0004_0300, 0xBF81_0000]);
        let of = |l: &[&[u32]]| {
            let (out, ..) = compute_module(&[&begin[..], &l.concat(), &end].concat(), [8, 8, 1], 2 << 1, false, false, false, None).unwrap();
            let mut v = sampler_variants(&out.spirv);
            v.sort_unstable();
            v.dedup();
            v
        };
        assert_eq!((of(&[&chosen]), of(&[&plain]), of(&[&chosen, &end[..2], &plain])), (vec![2], vec![0], vec![0, 2]));
    }

    /// Two who need one thing at once: made once, both have it.
    #[test]
    fn a_thing_is_made_once() {
        let once = Once::new();
        let n = AtomicU64::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    let (v, _) = once.get(5, || {
                        std::thread::sleep(std::time::Duration::from_millis(20));
                        n.fetch_add(1, Relaxed) + 100
                    });
                    assert_eq!(v, 100);
                });
            }
        });
        assert_eq!(n.load(Relaxed), 1);
    }
}
