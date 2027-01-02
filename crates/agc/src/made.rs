//! What a start needs of the store's programs and pipelines besides their compiled forms, so that none has to be translated again: the name
//! the device keeps each by (`gpu::Pipeline::name`), and what its translation said of it.
//!
//! Until 2026-12-23 every start translated all of them, 3,942 programs in 25 to 60 s of the processor's time, only to be told the names of what
//! was in the store already; and it held the modules of the 1,837 drawing programs for good (170 MB).
//!
//! The file, beside the store and named as it is but for its end (`programs.made`): "AGCMADE1", the translator's mark (`mark`), then records: the
//! digest of the store's record, the name (none for a drawing program, which has no pipeline of its own), what is known of the program (none for a
//! pipeline). The last one for a digest counts. With another mark the file is begun anew.

use crate::keep::{In, Out};
use parking_lot::Mutex;
use rdna::translate::gs::BaryIo;
use rdna::analysis::{Prov, Ptr, ResKind, Resource};
use std::collections::HashMap;
use std::io::{Seek, SeekFrom, Write};
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"AGCMADE1";

/// What a program's translation says of it besides its module (`programs::Program`, `programs::Shader`).
#[derive(Clone, Default, Debug, PartialEq)]
pub struct Facts {
    pub sgpr_dwords: u32,
    pub code_at: u32,
    pub header_at: u32,
    pub param_mask: u32,
    pub mrt_mask: u32,
    pub in_mask: u32,
    pub writes: bool,
    pub copies: bool,
    pub notes: bool,
    pub mended: bool,
    pub many: bool,
    pub nothing: bool,
    /// Where a geometry stage has to put the corners' values for a pixel program that reads them (`programs::Corners::Stage`).
    pub corners: Option<BaryIo>,
    pub res: Vec<Resource>,
}

#[derive(Clone, Default, Debug, PartialEq)]
pub struct Entry {
    pub name: Vec<u8>,
    pub facts: Option<Facts>,
}

/// Which translator, and for what device: another one's programs differ.
pub fn mark(c: &gpu::Caps, windows: bool) -> [u8; 16] {
    let s = format!("{} {:?} {:?}", env!("AGC_SOURCES"), (c.lanes, c.usual_lanes, c.lanes_seen, c.reconverge, c.nan_widths), (c.barycentric, c.quads, c.geometry, c.flush_denormals, c.group_memory, windows));
    let s = if rdna::translate::native::HEAT.load(std::sync::atomic::Ordering::Relaxed) { s + " heat" } else { s };
    let s = if c.one_step { s + " one step, spare 2" } else { s };
    let s = if c.signed { s + " signed" } else { s };
    // (2,064 of 2,540 pixel programs are others then: every one that branches where its texture's level needs all four.)
    let s = if c.quad_slopes { s + " quads by slopes" } else { s };
    crate::programs::digest(s.as_bytes()).to_le_bytes()
}

#[derive(Default)]
pub struct Made {
    known: Mutex<HashMap<u128, Arc<Entry>>>,
    file: Mutex<Option<std::fs::File>>,
}

impl Made {
    /// What the file at `path` knows, if it is this translator's; what is made from here on goes into it.
    pub fn open(&self, path: &std::path::Path, mark: &[u8; 16]) {
        let whole = match files::read(path) {
            Ok(w) => w.unwrap_or_default(),
            // (There, and not to be read now: left as it is, not begun anew.)
            Err(e) => return gpu::say(1, &format!("programs: what was made can't be read now at {}: {e}", path.display())),
        };
        let head = [&MAGIC[..], mark].concat();
        let (mut known, mut good) = (HashMap::new(), 0);
        if let Some(b) = whole.strip_prefix(&head[..]) {
            good = head.len();
            let mut i = In(b);
            // (A record cut short by a crash ends what is known: the file goes on from there.)
            while let Some((d, e)) = read(&mut i) {
                known.insert(d, Arc::new(e));
                good = whole.len() - i.0.len();
            }
        }
        let opened = files::again(|| std::fs::OpenOptions::new().create(true).truncate(good == 0).write(true).open(path)).and_then(|mut f| {
            if good == 0 {
                f.write_all(&head)?;
            } else {
                f.set_len(good as u64)?;
                f.seek(SeekFrom::End(0))?;
            }
            Ok(f)
        });
        match opened {
            Ok(f) => *self.file.lock() = Some(f),
            Err(e) => gpu::say(1, &format!("programs: what was made can't be kept at {}: {e}", path.display())),
        }
        *self.known.lock() = known;
    }

    /// Of the store's record with this digest.
    pub fn get(&self, digest: u128) -> Option<Arc<Entry>> {
        self.known.lock().get(&digest).cloned()
    }

    pub fn put(&self, digest: u128, e: Entry) {
        let mut g = self.file.lock();
        let Some(f) = g.as_mut() else { return };
        if self.known.lock().get(&digest).is_some_and(|k| **k == e) {
            return;
        }
        let _ = f.write_all(&write(digest, &e));
        self.known.lock().insert(digest, Arc::new(e));
    }

    /// How many it knows.
    pub fn len(&self) -> usize {
        self.known.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A record with its length before it.
fn write(digest: u128, e: &Entry) -> Vec<u8> {
    let mut o = Out::default();
    o.u64(digest as u64);
    o.u64((digest >> 64) as u64);
    o.bytes(&e.name);
    o.u32(e.facts.is_some() as u32);
    if let Some(f) = &e.facts {
        [f.sgpr_dwords, f.code_at, f.header_at, f.param_mask, f.mrt_mask, f.in_mask, f.writes as u32 | (f.copies as u32) << 1 | (f.notes as u32) << 2 | (f.mended as u32) << 3 | (f.nothing as u32) << 4 | (f.many as u32) << 5, f.res.len() as u32].iter().for_each(|&v| o.u32(v));
        o.u32(f.corners.as_ref().map_or(0, |c| 1 + c.per_vertex.len() as u32));
        if let Some(c) = &f.corners {
            c.bary.iter().for_each(|&x| o.u32(x));
            c.per_vertex.iter().for_each(|(l, more)| [*l, more[0], more[1]].iter().for_each(|&x| o.u32(x)));
        }
        for r in &f.res {
            let kind = [ResKind::Buffer, ResKind::Image, ResKind::Sampler, ResKind::Global, ResKind::ImageTable].iter().position(|k| *k == r.kind).unwrap_or(0);
            o.u32(kind as u32 | (r.written as u32) << 8 | (r.read as u32) << 9 | (r.formatted as u32) << 10 | (r.atomic as u32) << 11 | (r.table.is_some() as u32) << 12 | (r.extent.is_some() as u32) << 13);
            o.u32(r.table.unwrap_or(0));
            o.u32(r.extent.unwrap_or(0));
            o.u32(r.dwords.len() as u32);
            r.dwords.iter().for_each(|p| put_prov(&mut o, p));
        }
    }
    let mut all = Out::default();
    all.bytes(&o.0);
    all.0
}

fn read(i: &mut In) -> Option<(u128, Entry)> {
    let mut i = In(i.bytes()?);
    let digest = i.u64()? as u128 | (i.u64()? as u128) << 64;
    let name = i.bytes()?.to_vec();
    if i.u32()? == 0 {
        return Some((digest, Entry { name, facts: None }));
    }
    let [sgpr_dwords, code_at, header_at, param_mask, mrt_mask, in_mask, bits, n] = [i.u32()?, i.u32()?, i.u32()?, i.u32()?, i.u32()?, i.u32()?, i.u32()?, i.u32()?];
    let mut f = Facts { sgpr_dwords, code_at, header_at, param_mask, mrt_mask, in_mask, writes: bits & 1 != 0, copies: bits & 2 != 0, notes: bits & 4 != 0, mended: bits & 8 != 0, nothing: bits & 16 != 0, many: bits & 32 != 0, corners: None, res: Vec::new() };
    if let Some(k) = i.u32()?.checked_sub(1) {
        let bary = [i.u32()?, i.u32()?];
        let per_vertex = (0..k).map(|_| Some((i.u32()?, [i.u32()?, i.u32()?]))).collect::<Option<Vec<_>>>()?;
        f.corners = Some(BaryIo { per_vertex, bary });
    }
    for _ in 0..n {
        let (b, table, extent, k) = (i.u32()?, i.u32()?, i.u32()?, i.u32()?);
        let kind = *[ResKind::Buffer, ResKind::Image, ResKind::Sampler, ResKind::Global, ResKind::ImageTable].get(b as usize & 0xff)?;
        let is = |n: u32| b >> n & 1 != 0;
        let dwords = (0..k).map(|_| prov(&mut i)).collect::<Option<Vec<_>>>()?;
        f.res.push(Resource { kind, dwords, written: is(8), read: is(9), formatted: is(10), atomic: is(11), table: is(12).then_some(table), extent: is(13).then_some(extent) });
    }
    Some((digest, Entry { name, facts: Some(f) }))
}

fn put_ptr(o: &mut Out, p: &Ptr) {
    match p {
        Ptr::User(i) => (o.u32(0), o.u32(*i as u32)).1,
        Ptr::Mem(b, off) => (o.u32(1), o.u32(*off), put_ptr(o, b)).2,
        Ptr::Pc(at) => (o.u32(2), o.u64(*at)).1,
    }
}

fn put_prov(o: &mut Out, p: &Prov) {
    let mut with = |k: u32, p: &Ptr, v: u32| (o.u32(k), o.u32(v), put_ptr(o, p)).2;
    match p {
        Prov::Mem(p, v) => with(3, p, *v),
        Prov::PtrLo(p, v) => with(4, p, *v),
        Prov::PtrHi(p, v) => with(5, p, *v),
        Prov::Unknown => o.u32(0),
        Prov::User(i) => (o.u32(1), o.u32(*i as u32)).1,
        Prov::Const(c) => (o.u32(2), o.u32(*c)).1,
        Prov::Table(at, k) => (o.u32(6), o.u32(*at), o.u32(*k as u32)).2,
    }
}

/// (No chain of the game's is as long as `left`: a damaged file ends here, not the stack.)
fn ptr(i: &mut In, left: u32) -> Option<Ptr> {
    match i.u32()? {
        0 => Some(Ptr::User(i.u32()? as u16)),
        1 if left > 0 => {
            let off = i.u32()?;
            Some(Ptr::Mem(Box::new(ptr(i, left - 1)?), off))
        }
        2 => Some(Ptr::Pc(i.u64()?)),
        _ => None,
    }
}

fn prov(i: &mut In) -> Option<Prov> {
    let k = i.u32()?;
    if k == 0 {
        return Some(Prov::Unknown);
    }
    let v = i.u32()?;
    Some(match k {
        1 => Prov::User(v as u16),
        2 => Prov::Const(v),
        3 => Prov::Mem(ptr(i, 64)?, v),
        4 => Prov::PtrLo(ptr(i, 64)?, v),
        5 => Prov::PtrHi(ptr(i, 64)?, v),
        6 => Prov::Table(v, i.u32()? as u8),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_was_made_comes_back_from_the_file() {
        let path = std::env::temp_dir().join(format!("agc-made-{}.made", std::process::id()));
        let chain = Ptr::Mem(Box::new(Ptr::Mem(Box::new(Ptr::User(4)), 0x30)), 0x110);
        let all = [Prov::Unknown, Prov::User(7), Prov::Const(9), Prov::Mem(chain.clone(), 12), Prov::PtrLo(chain, 1), Prov::PtrHi(Ptr::Pc(0x1234_5678_9abc), 2), Prov::Table(0x44, 3)];
        let r = Resource { kind: ResKind::ImageTable, dwords: all.to_vec(), written: true, read: false, formatted: true, atomic: false, table: Some(0), extent: None };
        let program = Entry { name: vec![7; 20], facts: Some(Facts { sgpr_dwords: 40, code_at: 1, header_at: 2, param_mask: 3, mrt_mask: 4, in_mask: 5, writes: true, copies: false, notes: true, mended: true, many: true, nothing: true, corners: Some(BaryIo { per_vertex: vec![(1, [4, 5]), (2, [6, 8])], bary: [9, 10] }), res: vec![r.clone(), Resource { extent: Some(64), table: None, ..r }] }) };
        let pipeline = Entry { name: vec![1, 2, 3], facts: None };
        let (a, b) = (1u128 << 100 | 5, 6u128);
        let m = Made::default();
        m.open(&path, &[1; 16]);
        assert!(m.is_empty());
        m.put(a, pipeline.clone());
        m.put(a, program.clone());
        m.put(b, pipeline.clone());
        let size = std::fs::metadata(&path).unwrap().len();
        m.put(b, pipeline.clone());
        assert_eq!(std::fs::metadata(&path).unwrap().len(), size, "nothing new, nothing written");
        drop(m);
        // Cut short in the last record: the others are there, and what is put next is too.
        let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(size - 3).unwrap();
        drop(f);
        let m = Made::default();
        m.open(&path, &[1; 16]);
        assert_eq!((m.len(), m.get(a).as_deref(), m.get(b)), (1, Some(&program), None));
        m.put(b, pipeline.clone());
        drop(m);
        let m = Made::default();
        m.open(&path, &[1; 16]);
        assert_eq!((m.len(), m.get(b).as_deref()), (2, Some(&pipeline)));
        drop(m);
        // There and not to be read (here: a folder in its place): nothing is known, nothing begun anew, and it is whole once it can be read.
        let away = path.with_extension("away");
        std::fs::rename(&path, &away).unwrap();
        std::fs::create_dir(&path).unwrap();
        let m = Made::default();
        m.open(&path, &[1; 16]);
        m.put(a, pipeline.clone());
        assert!(m.is_empty() && path.is_dir());
        drop(m);
        std::fs::remove_dir(&path).unwrap();
        std::fs::rename(&away, &path).unwrap();
        let m = Made::default();
        m.open(&path, &[1; 16]);
        assert_eq!(m.len(), 2);
        drop(m);
        // Another translator's.
        let m = Made::default();
        m.open(&path, &[2; 16]);
        assert_eq!((m.len(), m.get(a)), (0, None));
        drop(m);
        let _ = std::fs::remove_file(&path);
    }
}
