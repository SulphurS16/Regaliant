//! Compiled pipelines kept by the port itself (VK_KHR_pipeline_binary), so that a start doesn't depend on the driver's own cache.
//!
//! NVIDIA's driver keeps what it compiles in a cache of its own, about a gigabyte for every Vulkan program on the PC together; once other
//! programs have filled it, more is compiled again at the next start (2026-12-20: the game stood still for 20 s when the world first showed,
//! mended by the order in which the helpers work). Correction of 2026-12-21: the pipeline cache handed to the driver does hold the parts
//! (`gnm/examples/partcache.rs`: 600 parts 45 ms each cold, 0.11 ms each with our cache file, 1.97 ms with only NVIDIA's own disk cache);
//! the "parts" milliseconds in the 2 s lines are summed over 16 threads that wait for each other in the driver.
//! Here each pipeline made is asked for its binaries, which go into a file of ours (`pipelines.kept` in the renderer's cache); the next time the
//! same pipeline is wanted it is made from them, without compiling.
//!
//! The file: "PIPESET2", which driver and card (its size, 32 bytes at most: `identity`), then records, each beginning with its kind (u32):
//! 1, a binary: its key (its size, 32 bytes at most), its length (u64) and its data; 2, a pipeline: its key, how many binaries, the key of each.
//! Another driver starts the file anew. A binary several pipelines name is held once, given to the driver once, and let go of with the last of them (`Held`).
//!
//! **NVIDIA's dictionary** (`plain`). NVIDIA's driver packs programs of more than ~64 KiB with a dictionary (zstd's, 2 MiB), which it hands out as a
//! binary beside each, always under the same key ("_NVDICT_" in it). But its content isn't always the same: three different ones within an hour,
//! another for another program's name (2026-12-22). A driver that has made itself another one meanwhile takes no notice of ours, can't unpack what
//! was packed with it, and refuses the pipelines (VK_PIPELINE_COMPILE_REQUIRED): all 1,036 were compiled again, a minute on twelve threads. So a
//! program is unpacked with the dictionary it came with and packed again without one, as the driver itself does with smaller programs, and
//! the dictionary isn't kept. Tried under a program's name the driver had never seen: every pipeline made from the store, 1.8 ms each.
//!
//! The driver's own cache is turned off for the device where it can be (`INTERNAL_CACHE`): nothing here needs it, and what the port compiles doesn't
//! push other programs' work out of it.
//!
//! (The extension's own mark of the driver, its global key, isn't asked for: NVIDIA's 621.40 comes back from that call with the lower half of rdi
//! zeroed, a register it has to leave as it was (2026-12-22, looked at register by register): a crash wherever the compiler keeps something there.)

use ash::vk;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::c_void;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::{Arc, Weak};

pub(crate) const NAME: &std::ffi::CStr = c"VK_KHR_pipeline_binary";
pub(crate) const FEATURES: i32 = 1000483000;
const PROPERTIES: i32 = 1000483004;
/// VkDevicePipelineBinaryInternalCacheControlKHR.
pub(crate) const INTERNAL_CACHE: i32 = 1000483008;
const CREATE_INFO: i32 = 1000483001;
const INFO: i32 = 1000483002;
const KEY: i32 = 1000483003;
const RELEASE: i32 = 1000483005;
const DATA_INFO: i32 = 1000483006;
const PIPELINE_CREATE_INFO: i32 = 1000483007;
const HANDLES: i32 = 1000483009;
/// VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR.
pub(crate) const CAPTURE: u64 = 0x8000_0000;
const MAGIC: &[u8; 8] = b"PIPESET2";
/// The kinds of records.
const BINARY: u32 = 1;
const PIPELINE: u32 = 2;

type Handle = u64;

/// A binary several pipelines name, as the driver has it: one for all of them, for as long as one is there. (Kept for good until 2026-12-26: they piled up from place to place, though the pipelines went.)
pub(crate) struct Held {
    handle: Handle,
    device: vk::Device,
    destroy: DestroyBinary,
}

// SAFETY: only a number, and the driver's function, which any thread may call.
unsafe impl Send for Held {}
unsafe impl Sync for Held {}

impl Drop for Held {
    fn drop(&mut self) {
        // SAFETY: ours, and nobody makes a pipeline of it any more.
        unsafe { (self.destroy)(self.device, self.handle, std::ptr::null()) }
    }
}

/// A pipeline, the name it is kept by, the binaries it shares with others.
pub(crate) type Kept = (vk::Pipeline, Option<Vec<u8>>, Vec<Arc<Held>>);

/// Why there is no pipeline out of its kept form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unkept {
    /// None is kept by that name.
    Nothing,
    /// The driver didn't take it. (NVIDIA's takes none while a program of it is being compiled in another pipeline: asked again later it does. Found 2026-12-24.)
    Refused,
}

/// VkPhysicalDevicePipelineBinaryPropertiesKHR: what the driver's own cache does.
#[repr(C)]
pub(crate) struct Properties {
    ty: i32,
    pub next: *mut c_void,
    internal_cache: u32,
    /// The driver's own cache can be turned off for a device.
    pub control: u32,
    prefers_internal: u32,
    precompiled_internal: u32,
    compressed: u32,
}
impl Properties {
    pub(crate) fn new() -> Properties {
        Properties { ty: PROPERTIES, next: std::ptr::null_mut(), internal_cache: 0, control: 0, prefers_internal: 0, precompiled_internal: 0, compressed: 0 }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Key {
    ty: i32,
    next: *const c_void,
    size: u32,
    key: [u8; 32],
}
impl Key {
    fn new() -> Key {
        Key { ty: KEY, next: std::ptr::null(), size: 0, key: [0; 32] }
    }
    fn bytes(&self) -> &[u8] {
        &self.key[..(self.size as usize).min(32)]
    }
}
#[repr(C)]
struct Data {
    size: usize,
    data: *const c_void,
}
#[repr(C)]
struct KeysAndData {
    count: u32,
    keys: *const Key,
    data: *const Data,
}
#[repr(C)]
struct PipelineCreateInfo {
    ty: i32,
    next: *const c_void,
}
#[repr(C)]
struct CreateInfo {
    ty: i32,
    next: *const c_void,
    keys_and_data: *const KeysAndData,
    pipeline: vk::Pipeline,
    create_info: *const PipelineCreateInfo,
}
#[repr(C)]
pub(crate) struct BinaryInfo {
    ty: i32,
    pub next: *const c_void,
    count: u32,
    binaries: *const Handle,
}
#[repr(C)]
struct Release {
    ty: i32,
    next: *const c_void,
    pipeline: vk::Pipeline,
}
#[repr(C)]
struct DataInfo {
    ty: i32,
    next: *const c_void,
    binary: Handle,
}
#[repr(C)]
struct Handles {
    ty: i32,
    next: *const c_void,
    count: u32,
    binaries: *mut Handle,
}

type CreateBinaries = unsafe extern "system" fn(vk::Device, *const CreateInfo, *const c_void, *mut Handles) -> vk::Result;
type DestroyBinary = unsafe extern "system" fn(vk::Device, Handle, *const c_void);
type GetKey = unsafe extern "system" fn(vk::Device, *const PipelineCreateInfo, *mut Key) -> vk::Result;
type GetData = unsafe extern "system" fn(vk::Device, *const DataInfo, *mut Key, *mut usize, *mut c_void) -> vk::Result;
type ReleaseData = unsafe extern "system" fn(vk::Device, *const Release, *const c_void) -> vk::Result;

#[derive(Default)]
struct File {
    file: Option<Arc<std::fs::File>>,
    /// A binary's key -> where its data lies, how long it is.
    binaries: HashMap<Vec<u8>, (u64, u64)>,
    /// How many pipelines name each binary.
    uses: HashMap<Vec<u8>, u32>,
    /// A pipeline's key -> its binaries' keys.
    pipelines: HashMap<Vec<u8>, Vec<Vec<u8>>>,
    end: u64,
}

pub(crate) struct Binaries {
    device: vk::Device,
    create: CreateBinaries,
    destroy: DestroyBinary,
    key: GetKey,
    data: GetData,
    release: ReleaseData,
    file: Mutex<File>,
    /// Binaries several pipelines name, made once, by their keys (`Held`).
    shared: Mutex<HashMap<Vec<u8>, Weak<Held>>>,
    /// The driver's dictionaries met, by their numbers (`plain`).
    dictionaries: Mutex<HashMap<u32, Arc<Vec<u8>>>>,
    /// Pipelines whose kept binaries the driver refused, said the first times.
    refused: std::sync::atomic::AtomicU32,
    /// Made from binaries, compiled and kept, compiled and not kept.
    pub(crate) counts: [std::sync::atomic::AtomicU64; 3],
}

// SAFETY: the device's functions may be called from any thread; the file is behind its lock.
unsafe impl Send for Binaries {}
unsafe impl Sync for Binaries {}

/// So many pipelines that are compiled from now on are still to be said in the log, one by one (`Binaries::made`).
pub static SAID_IN_PLAY: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

impl Binaries {
    /// `identity`: which driver and card made what the file holds.
    ///
    /// # Safety
    /// `dev` has the extension and its feature on.
    pub(crate) unsafe fn new(instance: &ash::Instance, dev: &ash::Device, path: Option<std::path::PathBuf>, identity: &[u8]) -> Option<Binaries> {
        let f = |n: &std::ffi::CStr| unsafe { (instance.fp_v1_0().get_device_proc_addr)(dev.handle(), n.as_ptr()) };
        // SAFETY: the functions of the extension, by their names, in the shapes the specification gives them.
        let b = unsafe {
            Binaries {
                device: dev.handle(),
                create: std::mem::transmute::<_, CreateBinaries>(f(c"vkCreatePipelineBinariesKHR")?),
                destroy: std::mem::transmute::<_, DestroyBinary>(f(c"vkDestroyPipelineBinaryKHR")?),
                key: std::mem::transmute::<_, GetKey>(f(c"vkGetPipelineKeyKHR")?),
                data: std::mem::transmute::<_, GetData>(f(c"vkGetPipelineBinaryDataKHR")?),
                release: std::mem::transmute::<_, ReleaseData>(f(c"vkReleaseCapturedPipelineDataKHR")?),
                file: Default::default(),
                shared: Default::default(),
                dictionaries: Default::default(),
                refused: Default::default(),
                counts: Default::default(),
            }
        };
        if let Some(p) = path {
            *b.file.lock() = open(&p, identity);
        }
        Some(b)
    }

    /// How many binaries that pipelines share are there now.
    pub(crate) fn shared(&self) -> usize {
        self.shared.lock().values().filter(|h| h.strong_count() > 0).count()
    }

    /// How many pipelines the file holds, and its size in bytes.
    pub(crate) fn held(&self) -> (usize, u64) {
        let f = self.file.lock();
        (f.pipelines.len(), f.end)
    }

    /// Makes a pipeline from its create info (`info`: a pointer to the Vk*PipelineCreateInfo whose `next` this may change; `next`: where that
    /// field is). `make(flags2, cache)` creates it: with the extra flags of pipeline creation (CAPTURE, or 0) and whether the pipeline cache may
    /// be used. From binaries if the file has them; else compiled and its binaries kept. With the key they are kept by (None: they aren't).
    ///
    /// # Safety
    /// `info` and `next` belong to a create info that stays alive through the call; `make` creates from it.
    pub(crate) unsafe fn made(&self, info: *const c_void, next: *mut *const c_void, make: &mut dyn FnMut(u64) -> Result<vk::Pipeline, vk::Result>) -> Result<Kept, vk::Result> {
        use std::sync::atomic::Ordering::Relaxed;
        let pci = PipelineCreateInfo { ty: PIPELINE_CREATE_INFO, next: info };
        let mut key = Key::new();
        // SAFETY: the caller's create info.
        if unsafe { (self.key)(self.device, &pci, &mut key) } != vk::Result::SUCCESS {
            self.counts[2].fetch_add(1, Relaxed);
            return make(0).map(|p| (p, None, Vec::new()));
        }
        // SAFETY: the caller's create info.
        if let Ok((p, held)) = unsafe { self.known(key.bytes(), next, make, true) } {
            return Ok((p, Some(key.bytes().to_vec()), held));
        }
        let t = std::time::Instant::now();
        let p = make(CAPTURE)?;
        said(key.bytes(), t);
        // SAFETY: a pipeline made with its data captured.
        let kept = unsafe { self.capture(p) }.is_some_and(|l| self.write(key.bytes(), &l));
        self.counts[if kept { 1 } else { 2 }].fetch_add(1, Relaxed);
        Ok((p, kept.then(|| key.bytes().to_vec()), Vec::new()))
    }

    /// The pipeline whose binaries are kept by `key`, made from them: its create info names the same state, and its stages need no programs (the
    /// interface has them ignored beside binaries). `last`: refused ones are forgotten, for what is compiled in their place.
    ///
    /// # Safety
    /// As `made`.
    pub(crate) unsafe fn known(&self, key: &[u8], next: *mut *const c_void, make: &mut dyn FnMut(u64) -> Result<vk::Pipeline, vk::Result>, last: bool) -> Result<(vk::Pipeline, Vec<Arc<Held>>), Unkept> {
        // SAFETY: the caller's create info.
        let p = unsafe { self.from(key, next, make, last) }?;
        self.counts[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(p)
    }

    /// Whether there are binaries for `key`.
    pub(crate) fn keeps(&self, key: &[u8]) -> bool {
        self.file.lock().pipelines.contains_key(key)
    }

    /// Refused ones, those given up for good.
    pub(crate) fn given_up(&self) -> u32 {
        self.refused.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// A pipeline made from the binaries kept for `key`.
    unsafe fn from(&self, key: &[u8], next: *mut *const c_void, make: &mut dyn FnMut(u64) -> Result<vk::Pipeline, vk::Result>, last: bool) -> Result<(vk::Pipeline, Vec<Arc<Held>>), Unkept> {
        let names = self.file.lock().pipelines.get(key).ok_or(Unkept::Nothing)?.clone();
        // (Its own ones go once the pipeline is made; those it shares stay as long as one that shares them.)
        let (mut handles, mut own, mut others) = (Vec::with_capacity(names.len()), Vec::new(), Vec::<Arc<Held>>::new());
        let mut whole = true;
        let mut why = String::new();
        // (Where each came from, for `say`.)
        let mut held: Vec<&str> = Vec::new();
        for name in &names {
            if let Some(h) = self.shared.lock().get(name).and_then(Weak::upgrade) {
                handles.push(h.handle);
                others.push(h);
                held.push("held before");
                continue;
            }
            // SAFETY: as `make`.
            let made = match self.read(name) {
                // SAFETY: as `make`.
                Some((d, uses)) => unsafe { self.make(name, &d) }.map(|h| (h, uses)).map_err(|e| format!("{e} for a binary of {} bytes", d.len())),
                None => Err("a binary can't be read".into()),
            };
            match made {
                Ok((h, uses)) if uses > 1 => {
                    let mine = Arc::new(Held { handle: h, device: self.device, destroy: self.destroy });
                    // (Another thread may have made it meanwhile: the first stays, and ours goes.)
                    let kept = {
                        let mut g = self.shared.lock();
                        let there = g.get(name).and_then(Weak::upgrade);
                        if there.is_none() {
                            g.insert(name.clone(), Arc::downgrade(&mine));
                        }
                        there
                    };
                    held.push(if kept.is_some() { "made twice at once" } else { "made to be held" });
                    let kept = kept.unwrap_or(mine);
                    handles.push(kept.handle);
                    others.push(kept);
                }
                Ok((h, _)) => {
                    own.push(h);
                    handles.push(h);
                    held.push("its own");
                }
                Err(e) => {
                    (whole, why) = (false, e);
                    break;
                }
            }
        }
        let p = whole.then(|| {
            let bi = BinaryInfo { ty: INFO, next: unsafe { *next }, count: handles.len() as u32, binaries: handles.as_ptr() };
            // SAFETY: the caller's create info, its chain lengthened for the call.
            let old = unsafe { std::mem::replace(&mut *next, &bi as *const BinaryInfo as *const c_void) };
            let p = make(0);
            unsafe { *next = old };
            p.map_err(|e| why = format!("{e} for the pipeline of {} binaries", handles.len())).ok()
        });
        for b in own {
            // SAFETY: ours, used.
            unsafe { (self.destroy)(self.device, b, std::ptr::null()) };
        }
        let p = p.flatten();
        if p.is_none() && last {
            let n = self.refused.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 6 || say() {
                crate::gpu_log!(1, "a kept pipeline is compiled again: {why}");
            }
            if say() {
                let hex = |k: &[u8]| k.iter().map(|b| format!("{b:02x}")).collect::<String>();
                let f = self.file.lock();
                let l: Vec<String> = names.iter().zip(&held).map(|(n, h)| format!("{} ({h}, named by {})", hex(n), f.uses.get(n).copied().unwrap_or(0))).collect();
                crate::gpu_log!(1, "  refused {}: {}", hex(key), l.join(", "));
            }
            // (Forgotten: what is compiled now is kept in their place.)
            self.file.lock().forget(key);
        }
        p.map(|p| (p, others)).ok_or(Unkept::Refused)
    }

    /// One binary from its key and data, as the driver handed them out before.
    unsafe fn make(&self, name: &[u8], d: &[u8]) -> Result<Handle, vk::Result> {
        let mut k = Key::new();
        k.size = name.len().min(32) as u32;
        k.key[..k.size as usize].copy_from_slice(&name[..k.size as usize]);
        let data = Data { size: d.len(), data: d.as_ptr() as *const c_void };
        let kd = KeysAndData { count: 1, keys: &k, data: &data };
        let info = CreateInfo { ty: CREATE_INFO, next: std::ptr::null(), keys_and_data: &kd, pipeline: vk::Pipeline::null(), create_info: std::ptr::null() };
        let mut one: Handle = 0;
        let mut h = Handles { ty: HANDLES, next: std::ptr::null(), count: 1, binaries: &mut one };
        // SAFETY: the structures above, alive through the call.
        match unsafe { (self.create)(self.device, &info, std::ptr::null(), &mut h) } {
            vk::Result::SUCCESS => Ok(one),
            e => Err(e),
        }
    }

    /// The binaries of a pipeline made with its data captured, by their keys (the data only of those not held yet), without the driver's dictionary;
    /// the captured data let go.
    unsafe fn capture(&self, p: vk::Pipeline) -> Option<Vec<(Vec<u8>, Vec<u8>)>> {
        let info = CreateInfo { ty: CREATE_INFO, next: std::ptr::null(), keys_and_data: std::ptr::null(), pipeline: p, create_info: std::ptr::null() };
        let mut h = Handles { ty: HANDLES, next: std::ptr::null(), count: 0, binaries: std::ptr::null_mut() };
        let mut out = None;
        // SAFETY: the pipeline was made with CAPTURE.
        unsafe {
            if (self.create)(self.device, &info, std::ptr::null(), &mut h) == vk::Result::SUCCESS && h.count > 0 {
                let mut handles = vec![0 as Handle; h.count as usize];
                h.binaries = handles.as_mut_ptr();
                if (self.create)(self.device, &info, std::ptr::null(), &mut h) == vk::Result::SUCCESS {
                    out = self.taken(&handles[..h.count as usize]);
                    for &b in &handles[..h.count as usize] {
                        (self.destroy)(self.device, b, std::ptr::null());
                    }
                }
            }
            let rel = Release { ty: RELEASE, next: std::ptr::null(), pipeline: p };
            let _ = (self.release)(self.device, &rel, std::ptr::null());
        }
        out
    }

    /// `capture`'s binaries out of the driver's hands.
    unsafe fn taken(&self, handles: &[Handle]) -> Option<Vec<(Vec<u8>, Vec<u8>)>> {
        // (Key and size first: the dictionary's 2 MiB are asked for only when a program needs one not met yet.)
        let ask = |b: Handle, d: Option<usize>| -> Option<(Vec<u8>, usize, Vec<u8>)> {
            let di = DataInfo { ty: DATA_INFO, next: std::ptr::null(), binary: b };
            let (mut k, mut n) = (Key::new(), d.unwrap_or(0));
            let mut v = vec![0u8; n];
            // SAFETY: the driver's binary, and room for as much as it said.
            let r = unsafe { (self.data)(self.device, &di, &mut k, &mut n, if d.is_some() { v.as_mut_ptr() as *mut c_void } else { std::ptr::null_mut() }) };
            v.truncate(n);
            (r == vk::Result::SUCCESS && k.size > 0).then(|| (k.bytes().to_vec(), n, v))
        };
        let all = handles.iter().map(|&b| ask(b, None).map(|(k, n, _)| (b, k, n))).collect::<Option<Vec<_>>>()?;
        let mut l: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for (b, k, n) in all.iter().filter(|x| !is_dictionary(&x.1)) {
            if self.file.lock().binaries.contains_key(k) {
                l.push((k.clone(), Vec::new()));
                continue;
            }
            let d = ask(*b, Some(*n))?.2;
            let d = match packed_with(&d) {
                None => d,
                Some(id) => {
                    if !self.dictionaries.lock().contains_key(&id) {
                        for (b, _, n) in all.iter().filter(|x| is_dictionary(&x.1)) {
                            let x = ask(*b, Some(*n))?.2;
                            if let Some(id) = dictionary_number(&x) {
                                self.dictionaries.lock().insert(id, Arc::new(x));
                            }
                        }
                    }
                    let dictionary = self.dictionaries.lock().get(&id).cloned()?;
                    plain(&d, &dictionary)?
                }
            };
            l.push((k.clone(), d));
        }
        (!l.is_empty()).then_some(l)
    }

    fn read(&self, name: &[u8]) -> Option<(Vec<u8>, u32)> {
        read(&self.file, name)
    }

    fn write(&self, key: &[u8], l: &[(Vec<u8>, Vec<u8>)]) -> bool {
        self.file.lock().write(key, l)
    }
}

/// A binary's data, and how many pipelines name it. (Read with nobody waiting: several threads take programs from the disk at once, in the middle of a frame.)
fn read(file: &Mutex<File>, name: &[u8]) -> Option<(Vec<u8>, u32)> {
    let (file, at, n, uses) = {
        let f = file.lock();
        let &(at, n) = f.binaries.get(name)?;
        (f.file.clone()?, at, n, f.uses.get(name).copied().unwrap_or(0))
    };
    let mut d = vec![0u8; n as usize];
    read_at(&file, &mut d, at).ok()?;
    Some((d, uses))
}

/// Said the first times: with everything prepared nothing is to be compiled while somebody plays.
fn said(name: &[u8], t: std::time::Instant) {
    use std::sync::atomic::Ordering::Relaxed;
    if SAID_IN_PLAY.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_ok() {
        let name: String = name.iter().take(8).map(|b| format!("{b:02x}")).collect();
        crate::gpu_log!(0, "pipeline {name} was compiled in {:.0} ms, nothing had prepared it", t.elapsed().as_secs_f64() * 1e3);
    }
}

/// Where the device hands no binaries out (no `NAME`: older drivers, older cards): what the driver keeps of each pipeline in a cache of its own (`VkPipelineCache`), a small one for each, in the same file under another head. To
/// make it again it has to be given its programs, and finds the rest: 1 to 5 ms.
///
/// **A small one for each**: from a few large ones NVIDIA's driver found one program in a hundred again (32 of them, 1.4 GB, 2026-12-28), from small ones every one (`crates/agc/examples/caches.rs`).
pub(crate) struct Apart {
    dev: ash::Device,
    file: Mutex<File>,
    /// Pieces that lie in many of them, by their names in the file (`cut`).
    pieces: Mutex<HashMap<[u8; 8], Arc<Vec<u8>>>>,
    /// Found, compiled and kept, compiled and not kept.
    pub(crate) counts: [std::sync::atomic::AtomicU64; 3],
}

impl Apart {
    pub(crate) fn new(dev: &ash::Device, path: &std::path::Path, identity: &[u8]) -> Apart {
        Apart { dev: dev.clone(), file: Mutex::new(open(path, &[b"caches of ", identity].concat())), pieces: Default::default(), counts: Default::default() }
    }

    /// How many pipelines the file holds, and its size in bytes.
    pub(crate) fn held(&self) -> (usize, u64) {
        let f = self.file.lock();
        (f.pipelines.len(), f.end)
    }

    pub(crate) fn keeps(&self, name: &[u8]) -> bool {
        self.file.lock().pipelines.contains_key(name)
    }

    /// The pipeline that `key` stands for, which `make` asks the driver for with a cache: the one that knows it, or an empty one, which is kept then. With the name it has in the file (None: it isn't kept).
    pub(crate) fn made(&self, key: u64, make: &mut dyn FnMut(vk::PipelineCache) -> Result<vk::Pipeline, vk::Result>) -> Result<(vk::Pipeline, Option<Vec<u8>>), vk::Result> {
        use std::sync::atomic::Ordering::Relaxed;
        let name = key.to_le_bytes();
        let had = read(&self.file, &name).and_then(|x| self.whole(&x.0)).unwrap_or_default();
        // SAFETY: a cache of ours, whose data the driver looks at before it takes it.
        let empty = || unsafe { self.dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) };
        // SAFETY: the same.
        let cache = if had.is_empty() { empty() } else { unsafe { self.dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&had), None) }.or_else(|_| empty()) }?;
        let t = std::time::Instant::now();
        let p = make(cache);
        // (Found, there is nothing new in it.)
        let mut n = 0usize;
        // SAFETY: the cache above; only how much it is.
        let known = !had.is_empty() && unsafe { (self.dev.fp_v1_0().get_pipeline_cache_data)(self.dev.handle(), cache, &mut n, std::ptr::null_mut()) } == vk::Result::SUCCESS && n == had.len();
        let mut kept = known;
        if p.is_ok() && !known {
            said(&name, t);
            // SAFETY: the cache above.
            let d = unsafe { self.dev.get_pipeline_cache_data(cache) }.unwrap_or_default();
            kept = !d.is_empty() && self.keep(&name, &d);
        }
        // SAFETY: ours, and nobody else knows it.
        unsafe { self.dev.destroy_pipeline_cache(cache, None) };
        self.counts[if known { 0 } else if kept { 1 } else { 2 }].fetch_add(1, Relaxed);
        p.map(|p| (p, kept.then(|| name.to_vec())))
    }

    /// `d` in the file by that name, in place of what was there.
    ///
    /// **NVIDIA's dictionary is in every one** whose program is packed with it (`plain`): 2 MiB, one time out of two before the program, and 3.4 GB of them after two minutes of a preparation. So the 2 MiB from a dictionary's
    /// head on are kept by themselves, once, and the rest says which they were and where: which piece (8 bytes, zeros: none), where in it (u64), what is left.
    fn keep(&self, name: &[u8], d: &[u8]) -> bool {
        let (piece, at, rest) = match cut(d) {
            None => ([0; 8], 0, d.to_vec()),
            Some(at) => {
                let p = &d[at..at + PIECE];
                let own = {
                    use std::hash::Hasher;
                    let mut h = crate::guard::Fnv::default();
                    h.write(p);
                    h.finish().max(1).to_le_bytes()
                };
                let there = self.piece(&own).is_some_and(|x| x[..] == *p) || {
                    let named = [b"piece ", &own[..]].concat();
                    let kept = self.file.lock().write(&named, &[(named.clone(), p.to_vec())]);
                    if kept {
                        self.pieces.lock().insert(own, Arc::new(p.to_vec()));
                    }
                    kept
                };
                if there { (own, at as u64, [&d[..at], &d[at + PIECE..]].concat()) } else { ([0; 8], 0, d.to_vec()) }
            }
        };
        let mut f = self.file.lock();
        // (One that didn't do: another in its place.)
        f.forget(name);
        f.write(name, &[(name.to_vec(), [&piece[..], &at.to_le_bytes(), &rest].concat())])
    }

    /// What `keep` was given.
    fn whole(&self, x: &[u8]) -> Option<Vec<u8>> {
        let (piece, x) = x.split_first_chunk::<8>()?;
        let (at, rest) = x.split_first_chunk::<8>()?;
        if *piece == [0; 8] {
            return Some(rest.to_vec());
        }
        let (before, behind) = rest.split_at_checked(u64::from_le_bytes(*at) as usize)?;
        Some([before, &self.piece(piece)?, behind].concat())
    }

    fn piece(&self, own: &[u8; 8]) -> Option<Arc<Vec<u8>>> {
        if let Some(p) = self.pieces.lock().get(own) {
            return Some(p.clone());
        }
        let p = Arc::new(read(&self.file, &[b"piece ", &own[..]].concat())?.0);
        self.pieces.lock().insert(*own, p.clone());
        Some(p)
    }
}

/// How large a piece is that many of the driver's caches have in common (`Apart::keep`).
const PIECE: usize = 2 << 20;

/// Where it begins: with a dictionary of zstd's, and all of it there.
fn cut(d: &[u8]) -> Option<usize> {
    let most = d.len().checked_sub(PIECE)?;
    (0..=most).find(|&i| d[i] == 0x37 && dictionary_number(&d[i..]).is_some())
}

impl File {
    /// A pipeline's binaries kept: the new ones, then which they are. Whether all of it is in the file.
    fn write(&mut self, key: &[u8], l: &[(Vec<u8>, Vec<u8>)]) -> bool {
        let f = self;
        let Some(file) = f.file.clone() else { return false };
        let named = |k: &[u8], to: &mut Vec<u8>| {
            to.extend_from_slice(&(k.len() as u32).to_le_bytes());
            to.extend_from_slice(k);
        };
        let mut r = Vec::new();
        let mut new = Vec::new();
        for (k, d) in l {
            if f.binaries.contains_key(k) || new.iter().any(|(x, ..): &(Vec<u8>, u64, u64)| x == k) {
                continue;
            }
            // (Held when it was asked for, forgotten since.)
            if d.is_empty() {
                return false;
            }
            r.extend_from_slice(&BINARY.to_le_bytes());
            named(k, &mut r);
            r.extend_from_slice(&(d.len() as u64).to_le_bytes());
            new.push((k.clone(), f.end + r.len() as u64, d.len() as u64));
            r.extend_from_slice(d);
        }
        r.extend_from_slice(&PIPELINE.to_le_bytes());
        named(key, &mut r);
        r.extend_from_slice(&(l.len() as u32).to_le_bytes());
        for (k, _) in l {
            named(k, &mut r);
        }
        if write_at(&file, &r, f.end).is_err() {
            f.file = None;
            return false;
        }
        f.end += r.len() as u64;
        for (k, at, n) in new {
            f.binaries.insert(k, (at, n));
        }
        f.name(key.to_vec(), l.iter().map(|x| x.0.clone()).collect());
        true
    }

    /// Pipeline `key` is made of these binaries (and no longer of those named before).
    fn name(&mut self, key: Vec<u8>, l: Vec<Vec<u8>>) {
        for k in &l {
            *self.uses.entry(k.clone()).or_insert(0) += 1;
        }
        let before = self.pipelines.insert(key, l).unwrap_or_default();
        self.fewer(&before);
    }

    fn fewer(&mut self, l: &[Vec<u8>]) {
        for k in l {
            if let Some(n) = self.uses.get_mut(k) {
                *n -= 1;
                if *n == 0 {
                    self.uses.remove(k);
                }
            }
        }
    }

    /// Pipeline `key` and its binaries are looked for no more.
    fn forget(&mut self, key: &[u8]) {
        let l = self.pipelines.remove(key).unwrap_or_default();
        self.fewer(&l);
        for k in l {
            self.binaries.remove(&k);
        }
    }
}

/// All of `b` from that place of the file, whoever else reads or writes it meanwhile.
fn read_at(f: &std::fs::File, mut b: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !b.is_empty() {
        #[cfg(windows)]
        let r = std::os::windows::fs::FileExt::seek_read(f, b, at);
        #[cfg(unix)]
        let r = std::os::unix::fs::FileExt::read_at(f, b, at);
        match r {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                b = &mut b[n..];
                at += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// The same for writing.
fn write_at(f: &std::fs::File, mut b: &[u8], mut at: u64) -> std::io::Result<()> {
    while !b.is_empty() {
        #[cfg(windows)]
        let r = std::os::windows::fs::FileExt::seek_write(f, b, at);
        #[cfg(unix)]
        let r = std::os::unix::fs::FileExt::write_at(f, b, at);
        match r {
            Ok(0) => return Err(std::io::ErrorKind::WriteZero.into()),
            Ok(n) => {
                b = &b[n..];
                at += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `GPU_BINARY_SAY=1`: every refusal is said, with where its programs came from.
fn say() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GPU_BINARY_SAY").is_ok_and(|v| v == "1"))
}

/// The key NVIDIA's driver gives its dictionary, whatever that holds.
fn is_dictionary(key: &[u8]) -> bool {
    key.windows(8).any(|w| w == b"_NVDICT_")
}

/// A zstd dictionary's number.
fn dictionary_number(d: &[u8]) -> Option<u32> {
    (d.get(..4)? == [0x37, 0xA4, 0x30, 0xEC]).then(|| u32::from_le_bytes(d[4..8].try_into().unwrap()))
}

/// The number of the dictionary a program is packed with: {its size unpacked (u32), a zstd frame whose header names one}. None: with none, or it
/// isn't of that form.
fn packed_with(d: &[u8]) -> Option<u32> {
    let f = d.get(4..)?;
    if f.get(..4)? != [0x28, 0xB5, 0x2F, 0xFD] {
        return None;
    }
    // (The header's first byte: bits 0-1 how long the number is, bit 5 whether a window's byte is left out before it.)
    let h = *f.get(4)?;
    let n = [0usize, 1, 2, 4][(h & 3) as usize];
    let at = 5 + (h & 0x20 == 0) as usize;
    let id = f.get(at..at + n)?.iter().rev().fold(0u32, |v, &b| v << 8 | b as u32);
    (id != 0).then_some(id)
}

/// The same program packed without a dictionary.
fn plain(d: &[u8], dictionary: &[u8]) -> Option<Vec<u8>> {
    let n = u32::from_le_bytes(d.get(..4)?.try_into().ok()?);
    let x = zstd::bulk::Decompressor::with_dictionary(dictionary).ok()?.decompress(&d[4..], n as usize).ok().filter(|x| x.len() == n as usize)?;
    let mut o = n.to_le_bytes().to_vec();
    o.extend(zstd::bulk::compress(&x, 6).ok()?);
    Some(o)
}

/// A file as it is read, and whether the system refused a part of it: that isn't its end.
struct Sure<'a, R> {
    r: &'a mut R,
    refused: Option<std::io::Error>,
}

impl<R> Sure<'_, R> {
    fn told<T>(&mut self, x: std::io::Result<T>) -> std::io::Result<T> {
        x.map_err(|e| {
            if !matches!(e.kind(), std::io::ErrorKind::Interrupted | std::io::ErrorKind::UnexpectedEof) {
                self.refused = Some(e.raw_os_error().map_or_else(|| e.kind().into(), std::io::Error::from_raw_os_error));
            }
            e
        })
    }
}

impl<R: Read> Read for Sure<'_, R> {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        let x = self.r.read(b);
        self.told(x)
    }
}

impl<R: Seek> Seek for Sure<'_, R> {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        let x = self.r.seek(to);
        self.told(x)
    }
}

/// The records of a file from `at` on, as far as they are whole and name only what stands before them. `Err`: a part of it can't be read now.
fn records(r: &mut (impl Read + Seek), len: u64, f: &mut File) -> std::io::Result<()> {
    let mut r = Sure { r, refused: None };
    all(&mut r, len, f);
    r.refused.map_or(Ok(()), Err)
}

fn all(r: &mut (impl Read + Seek), len: u64, f: &mut File) {
    fn word(r: &mut impl Read, at: &mut u64) -> Option<u32> {
        let mut w = [0u8; 4];
        r.read_exact(&mut w).ok()?;
        *at += 4;
        Some(u32::from_le_bytes(w))
    }
    fn key(r: &mut impl Read, at: &mut u64) -> Option<Vec<u8>> {
        let n = word(r, at).filter(|n| (1..=32).contains(n))?;
        let mut k = vec![0u8; n as usize];
        r.read_exact(&mut k).ok()?;
        *at += n as u64;
        Some(k)
    }
    loop {
        let mut at = f.end;
        let whole = (|| {
            let kind = word(r, &mut at)?;
            let k = key(r, &mut at)?;
            match kind {
                BINARY => {
                    let mut w = [0u8; 8];
                    r.read_exact(&mut w).ok()?;
                    at += 8;
                    let n = u64::from_le_bytes(w);
                    if n > len - at.min(len) {
                        return None;
                    }
                    r.seek(SeekFrom::Current(n as i64)).ok()?;
                    f.binaries.insert(k, (at, n));
                    at += n;
                }
                PIPELINE => {
                    let n = word(r, &mut at).filter(|&n| n <= 64)?;
                    let l = (0..n).map(|_| key(r, &mut at)).collect::<Option<Vec<_>>>()?;
                    if l.iter().all(|b| f.binaries.contains_key(b)) {
                        f.name(k, l);
                    }
                }
                _ => return None,
            }
            Some(())
        })();
        if whole.is_none() {
            return;
        }
        f.end = at;
    }
}

/// Opens the file of binaries, reading where its records lie; a new one for another driver. One that is there and can't be read now stays as it is,
/// and this start keeps nothing (`files`).
fn open(p: &std::path::Path, identity: &[u8]) -> File {
    let mut head = MAGIC.to_vec();
    head.extend_from_slice(&(identity.len() as u32).to_le_bytes());
    head.extend_from_slice(identity);
    let mut first = vec![0u8; head.len()];
    let read = files::again(|| {
        let mut file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(p)?;
        let len = file.metadata()?.len();
        let mut f = File { end: head.len() as u64, ..Default::default() };
        let known = match file.read_exact(&mut first) {
            Ok(()) => first == head,
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => false,
            Err(e) => return Err(e),
        };
        if known {
            records(&mut std::io::BufReader::with_capacity(1 << 16, &mut file), len, &mut f)?;
        }
        Ok((file, f, known))
    });
    let (mut file, mut f, known) = match read {
        Ok(x) => x,
        Err(e) => {
            crate::say(1, &format!("the compiled programs kept at {} can't be read now ({e}): the file stays as it is, and this start does without", p.display()));
            return File::default();
        }
    };
    if !known && (file.set_len(0).is_err() || file.seek(SeekFrom::Start(0)).is_err() || file.write_all(&head).is_err()) {
        return File::default();
    }
    // (What a run that stopped half way left behind a last record is written over.)
    f.file = Some(Arc::new(file));
    // Mostly binaries the driver refused, written again since: what counts written into a file of its own that takes its place.
    let live: u64 = f.binaries.iter().filter(|b| f.uses.contains_key(b.0)).map(|b| b.1 .1).sum();
    if f.end > 2 * live + (64 << 20) {
        if let Some(l) = swept(&mut f) {
            let next = p.with_extension("new");
            let whole = [head, l].concat();
            f.file = None;
            if std::fs::write(&next, whole).and_then(|_| std::fs::rename(&next, p)).is_ok() {
                return open(p, identity);
            }
            return File::default();
        }
    }
    f
}

/// The records that count, one after another.
fn swept(f: &mut File) -> Option<Vec<u8>> {
    let mut o = Vec::new();
    let file = f.file.clone()?;
    let named = |o: &mut Vec<u8>, kind: u32, k: &[u8]| {
        o.extend_from_slice(&kind.to_le_bytes());
        o.extend_from_slice(&(k.len() as u32).to_le_bytes());
        o.extend_from_slice(k);
    };
    for (k, &(at, n)) in f.binaries.iter().filter(|b| f.uses.contains_key(b.0)) {
        named(&mut o, BINARY, k);
        o.extend_from_slice(&n.to_le_bytes());
        let i = o.len();
        o.resize(i + n as usize, 0);
        read_at(&file, &mut o[i..], at).ok()?;
    }
    for (k, l) in &f.pipelines {
        named(&mut o, PIPELINE, k);
        o.extend_from_slice(&(l.len() as u32).to_le_bytes());
        for b in l {
            o.extend_from_slice(&(b.len() as u32).to_le_bytes());
            o.extend_from_slice(b);
        }
    }
    Some(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file the system refuses to read in the middle isn't one that ends there: written on from there, what stood behind would be gone.
    #[test]
    fn a_refused_read_is_no_end() {
        struct Refuses(std::io::Cursor<Vec<u8>>, u64);
        impl Read for Refuses {
            fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
                if self.0.position() >= self.1 { Err(std::io::Error::from_raw_os_error(1450)) } else { self.0.read(b) }
            }
        }
        impl Seek for Refuses {
            fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
                self.0.seek(to)
            }
        }
        let mut one = Vec::new();
        for k in [b"a", b"b"] {
            one.extend(BINARY.to_le_bytes());
            one.extend(1u32.to_le_bytes());
            one.extend(k);
            one.extend(3u64.to_le_bytes());
            one.extend(b"xyz");
        }
        let n = one.len() as u64;
        let mut f = File::default();
        assert!(records(&mut Refuses(std::io::Cursor::new(one.clone()), n / 2), n, &mut f).is_err());
        let mut f = File::default();
        assert!(records(&mut Refuses(std::io::Cursor::new(one.clone()), u64::MAX), n, &mut f).is_ok());
        assert_eq!((f.binaries.len(), f.end), (2, n));
        let mut f = File::default();
        assert!(records(&mut std::io::Cursor::new(&one[..one.len() - 1]), n - 1, &mut f).is_ok());
        assert_eq!((f.binaries.len(), f.end), (1, n / 2));
    }

    /// Two pipelines that share a binary, read back; a record cut short left out and written over; another driver.
    #[test]
    fn a_binary_is_kept_once() {
        let p = std::env::temp_dir().join(format!("pipelines-{}.kept", std::process::id()));
        let _ = std::fs::remove_file(&p);
        let put = |f: File, key: &[u8], l: &[(&[u8], &[u8])]| {
            unsafe extern "system" fn no() {}
            // SAFETY: never called: only the file is used.
            let b = unsafe {
                Binaries {
                    device: vk::Device::null(),
                    create: std::mem::transmute::<unsafe extern "system" fn(), CreateBinaries>(no),
                    destroy: std::mem::transmute::<unsafe extern "system" fn(), DestroyBinary>(no),
                    key: std::mem::transmute::<unsafe extern "system" fn(), GetKey>(no),
                    data: std::mem::transmute::<unsafe extern "system" fn(), GetData>(no),
                    release: std::mem::transmute::<unsafe extern "system" fn(), ReleaseData>(no),
                    file: Mutex::new(f),
                    shared: Default::default(),
                    dictionaries: Default::default(),
                    refused: Default::default(),
                    counts: Default::default(),
                }
            };
            assert!(b.write(key, &l.iter().map(|(k, d)| (k.to_vec(), d.to_vec())).collect::<Vec<_>>()));
            let all = l.iter().all(|(k, _)| b.read(k).is_some());
            assert!(all);
            (b.read(b"dictionary"), b.file.into_inner())
        };
        let big = vec![7u8; 5000];
        let (_, f) = put(open(&p, b"driver 1"), b"one", &[(b"dictionary", &big), (b"a", b"first")]);
        let (d, f) = put(f, b"two", &[(b"dictionary", b""), (b"b", b"second")]);
        assert_eq!(d, Some((big.clone(), 2)));
        let size = f.end;
        assert!(size < 5300, "{size}");
        drop(f);
        // Cut short: the last record is gone, what stood before stays, and the next goes in its place.
        std::fs::OpenOptions::new().write(true).open(&p).unwrap().set_len(size - 3).unwrap();
        let f = open(&p, b"driver 1");
        assert_eq!((f.pipelines.len(), f.binaries.len()), (1, 3));
        let (d, f) = put(f, b"two", &[(b"dictionary", b""), (b"b", b"")]);
        assert_eq!((d, f.end), (Some((big, 2)), size));
        drop(f);
        let mut f = open(&p, b"driver 1");
        assert_eq!((f.pipelines.len(), f.pipelines[&b"two"[..]].len(), f.end), (2, 2, size));
        // Binaries the driver refused: kept again, and the newer ones found from then on.
        f.forget(b"one");
        let (d, f) = put(f, b"one", &[(b"dictionary", b"other"), (b"a", b"again")]);
        assert_eq!(d, Some((b"other".to_vec(), 2)));
        drop(f);
        let f = open(&p, b"driver 1");
        assert_eq!((f.pipelines.len(), f.binaries[&b"dictionary"[..]].1), (2, 5));
        drop(f);
        let f = open(&p, b"driver 2");
        assert_eq!((f.pipelines.len(), f.binaries.len()), (0, 0));
        // Mostly dead: swept at the next start.
        let large = vec![1u8; 50 << 20];
        let (_, mut f) = put(f, b"one", &[(b"big", &large), (b"b", b"second")]);
        f.forget(b"one");
        let (_, mut f) = put(f, b"one", &[(b"big", &large), (b"b", b"other")]);
        f.forget(b"one");
        let (_, f) = put(f, b"one", &[(b"big", b"small"), (b"b", b"third")]);
        assert!(f.end > 100 << 20);
        drop(f);
        let f = open(&p, b"driver 2");
        assert_eq!((f.pipelines.len(), f.binaries.len()), (1, 2));
        assert!(f.end < 200, "{}", f.end);
        let (_, f) = put(f, b"two", &[(b"b", b"")]);
        drop(f);
        assert_eq!(open(&p, b"driver 2").uses[&b"b"[..]], 2);
        let _ = std::fs::remove_file(&p);
    }

    /// A program packed with a dictionary, as NVIDIA's driver hands it out, is the same one after `plain`, without it.
    #[test]
    fn a_program_is_kept_without_the_dictionary() {
        let sample = |k: usize| -> Vec<u8> { (0..4000usize).flat_map(|i| format!("program {} word {} of {k};", i % 97, i * k % 1013).into_bytes()).collect() };
        let l: Vec<Vec<u8>> = (1..40).map(sample).collect();
        let dictionary = zstd::dict::from_samples(&l, 64 << 10).unwrap();
        let id = dictionary_number(&dictionary).unwrap();
        let x = sample(77);
        let mut d = (x.len() as u32).to_le_bytes().to_vec();
        d.extend(zstd::bulk::Compressor::with_dictionary(3, &dictionary).unwrap().compress(&x).unwrap());
        assert_eq!(packed_with(&d), Some(id));
        let o = plain(&d, &dictionary).unwrap();
        assert_eq!((packed_with(&o), &o[..4]), (None, &d[..4]));
        assert_eq!(zstd::bulk::decompress(&o[4..], x.len()).unwrap(), x);
        assert!(plain(&d, &dictionary[..100]).is_none());
        // What isn't of that form is left as it is.
        assert_eq!((packed_with(b"\0\0\0\0anything"), packed_with(b""), dictionary_number(b"")), (None, None, None));
        assert!(is_dictionary(b"\x23\x4d_NVDICT_\xff") && !is_dictionary(b"\x23\x4d"));
    }

    /// What many caches have in common lies in the file once, and each comes back as it was, from another start too.
    #[test]
    fn a_dictionary_is_kept_once() {
        let p = std::env::temp_dir().join(format!("caches-{}.kept", std::process::id()));
        let _ = std::fs::remove_file(&p);
        // SAFETY: a table of functions nobody calls.
        let dev = || unsafe { ash::Device::load_with(|_| std::ptr::null(), vk::Device::null()) };
        let dictionary: Vec<u8> = [0x37, 0xA4, 0x30, 0xEC].into_iter().chain((0..PIECE as u32).map(|i| (i * 7 >> 3) as u8)).take(PIECE).collect();
        let l: Vec<Vec<u8>> = vec![[&b"head"[..], &dictionary, b"program one"].concat(), [&b"head, then program two"[..], &dictionary].concat(), b"a small one".to_vec(), dictionary[..PIECE - 1].to_vec(), [&dictionary[..], &[1; 9]].concat()];
        let a = Apart::new(&dev(), &p, b"card");
        l.iter().enumerate().for_each(|(k, d)| assert!(a.keep(&[k as u8], d)));
        assert!(a.keep(&[2], b"another in its place"));
        drop(a);
        assert!(std::fs::metadata(&p).unwrap().len() < 2 * PIECE as u64 + 1000, "the one with a part of it, and the piece");
        let a = Apart::new(&dev(), &p, b"card");
        for (k, d) in l.iter().enumerate().filter(|x| x.0 != 2) {
            assert!(a.keeps(&[k as u8]) && a.whole(&read(&a.file, &[k as u8]).unwrap().0).as_ref() == Some(d));
        }
        assert_eq!(a.whole(&read(&a.file, &[2]).unwrap().0).unwrap(), b"another in its place");
        assert!(a.whole(b"short").is_none() && !Apart::new(&dev(), &p, b"another card").keeps(&[0]));
        let _ = std::fs::remove_file(&p);
    }
}
