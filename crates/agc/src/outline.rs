//! Which of a game's programs are used, how, and in what order they are first needed, without the programs: what a port can carry so
//! that a new player's device makes them before they are needed (docs/native/PLAN.md, "Programs").
//!
//! It comes from the stores of test runs (`programs::Programs::warm`'s files): each record as it is, but a program's words left out
//! and only their number and digests kept; a pipeline's record names its programs by their numbers, which are digests themselves. The
//! player's own copy of the game gives the words again (`filled`): the records are then the same bytes as the runs' were.

use crate::keep::{In, Out};
use crate::programs::{dead, digest_of, COMPUTE, FORMATS, PIPELINE, SHADER, STORE};
use std::collections::HashMap;

/// An outline's first bytes (its form's number last); after them, compressed, the rules for programs that aren't in it (`guess::written`) and its records.
const OUTLINE: &[u8; 8] = b"AGCLST02";
/// Words a program is first looked up by.
const FIRST: usize = 16;

fn digest(w: &[u32]) -> u64 {
    (digest_of(w) >> 64) as u64
}

/// Where a program's record keeps its words: the bytes before their number. (`programs`' records: the words come last. A vertex program made for a
/// draw's formats has those before them, a pixel program its facts.)
fn split(record: &[u8]) -> Option<(&[u8], Vec<u32>)> {
    // (A compute program's head is five numbers long; a drawing program's ends where the number after it says what is left.)
    let at = |i: usize| record.get(4 * i..4 * i + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let head = match at(0)? {
        COMPUTE => 5,
        SHADER if at(3)? == 0 => 4,
        SHADER if at(3)? == FORMATS => 5 + at(4)? as usize,
        SHADER => 15 + at(14)? as usize,
        _ => return None,
    };
    let n = at(head)? as usize;
    (record.len() == 4 * (head + 1 + n)).then(|| (&record[..4 * head], (head + 1..head + 1 + n).map(|i| at(i).unwrap()).collect()))
}

/// The programs a store holds, by the digest of their words (for tools).
pub fn programs(file: &[u8]) -> Vec<u64> {
    let mut l = Vec::new();
    let mut i = In(file.strip_prefix(&STORE[..]).unwrap_or(&[]));
    while let Some(r) = i.bytes() {
        l.extend(split(r).map(|(_, w)| digest(&w)));
    }
    l
}

/// What a store's record is known by (for tools).
pub fn known_by(record: &[u8]) -> u128 {
    crate::programs::digest(record)
}

/// A pipeline's record (for tools).
pub fn pipeline(k: &crate::programs::GfxKey) -> Vec<u8> {
    crate::programs::pipeline_record(k)
}

/// A store's records (for tools).
pub fn records(file: &[u8]) -> Vec<Vec<u8>> {
    let mut i = In(file.strip_prefix(&STORE[..]).unwrap_or(&[]));
    std::iter::from_fn(|| i.bytes().map(|b| b.to_vec())).collect()
}

/// The outline of what the stores `files` hold, in their order, each record once, and of the rules `passes`.
pub fn of(files: &[Vec<u8>], passes: &[crate::guess::Pass]) -> Vec<u8> {
    let mut o = Out::default();
    o.bytes(&crate::guess::written(passes));
    let mut seen = std::collections::HashSet::new();
    for f in files.iter().filter(|f| f.starts_with(STORE)) {
        let mut i = In(&f[STORE.len()..]);
        while let Some(r) = i.bytes() {
            if dead(r) || !seen.insert(r.to_vec()) {
                continue;
            }
            match split(r) {
                Some((head, w)) => {
                    o.u32(1);
                    o.bytes(head);
                    o.u32(w.len() as u32);
                    o.u64(digest(&w[..w.len().min(FIRST)]));
                    o.u64(digest(&w));
                }
                None if r.first() == Some(&(PIPELINE as u8)) => {
                    o.u32(0);
                    o.bytes(r);
                }
                None => {}
            }
        }
    }
    let mut out = OUTLINE.to_vec();
    out.extend(zstd::bulk::compress(&o.0, 19).unwrap_or_default());
    out
}

fn body(bytes: &[u8]) -> Option<Vec<u8>> {
    zstd::bulk::decompress(bytes.strip_prefix(&OUTLINE[..])?, 64 << 20).ok()
}
/// The rules an outline brings.
pub fn passes(bytes: &[u8]) -> Vec<crate::guess::Pass> {
    body(bytes).and_then(|b| In(&b).bytes().map(crate::guess::read)).unwrap_or_default()
}

/// Records for a device that can't clamp depth as it draws (`gpu::Caps::dynamic_clamp`): it never does, so a pipeline with it is asked for without (`record`). Each once.
pub fn without_clamp(records: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    let mut seen = std::collections::HashSet::new();
    let plain = |r: Vec<u8>| {
        let mut i = In(&r);
        let k = (i.u32() == Some(PIPELINE)).then(|| crate::programs::read_pipeline(&mut i)).flatten().filter(|k| k.clamp);
        k.map_or(r, |k| crate::programs::pipeline_record(&crate::programs::GfxKey { clamp: false, ..k }))
    };
    records.into_iter().map(plain).filter(|r| seen.insert(crate::programs::digest(r))).collect()
}

/// What an outline asks for, being filled with the player's programs.
pub struct Outline {
    /// Each record: its bytes (before the words' number, or whole), and the program it wants.
    records: Vec<(Vec<u8>, Option<usize>)>,
    /// The programs wanted: how many words, their digest, and the words once found.
    programs: Vec<(u32, u64, Option<Vec<u32>>)>,
    /// The same by their first words' digest; and those shorter than that.
    by_first: HashMap<u64, Vec<usize>>,
    short: Vec<usize>,
}

impl Outline {
    pub fn read(bytes: &[u8]) -> Option<Outline> {
        let body = body(bytes)?;
        let mut o = Outline { records: Vec::new(), programs: Vec::new(), by_first: HashMap::new(), short: Vec::new() };
        let mut known: HashMap<(u32, u64), usize> = HashMap::new();
        let mut i = In(&body);
        i.bytes()?;
        while let Some(kind) = i.u32() {
            let head = i.bytes()?.to_vec();
            if kind == 0 {
                o.records.push((head, None));
                continue;
            }
            let (n, first, whole) = (i.u32()?, i.u64()?, i.u64()?);
            let at = *known.entry((n, whole)).or_insert_with(|| {
                let at = o.programs.len();
                o.programs.push((n, whole, None));
                if (n as usize) < FIRST { o.short.push(at) } else { o.by_first.entry(first).or_default().push(at) }
                at
            });
            o.records.push((head, Some(at)));
        }
        Some(o)
    }

    /// A program of the player's game (from its first word on; more may follow its end): taken where one is wanted that begins so.
    pub fn offer(&mut self, w: &[u32]) {
        let mut take = |at: usize| {
            let p = &mut self.programs[at];
            if p.2.is_none() && w.len() >= p.0 as usize && digest(&w[..p.0 as usize]) == p.1 {
                p.2 = Some(w[..p.0 as usize].to_vec());
            }
        };
        self.short.iter().for_each(|&at| take(at));
        if w.len() >= FIRST {
            if let Some(l) = self.by_first.get(&digest(&w[..FIRST])) {
                l.iter().for_each(|&at| take(at));
            }
        }
    }

    /// Programs wanted, and how many of them the game has not given.
    pub fn missing(&self) -> (usize, usize) {
        (self.programs.len(), self.programs.iter().filter(|p| p.2.is_none()).count())
    }

    /// The records, in the order they were first met, as a store holds them (those of programs not found left out).
    pub fn filled(self) -> Vec<Vec<u8>> {
        let Outline { records, programs, .. } = self;
        records
            .into_iter()
            .filter_map(|(head, want)| match want {
                None => Some(head),
                Some(at) => {
                    let w = programs[at].2.as_ref()?;
                    let mut o = Out(head);
                    o.words(w);
                    Some(o.0)
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::programs::{compute_record, shader_record, Formats};

    /// Only pipelines that clamp depth change, and what is the same then comes once.
    #[test]
    fn a_device_without_clamping_asks_for_others() {
        let k = |vs: u64, clamp: bool| crate::programs::pipeline_record(&crate::programs::GfxKey { vs, ps: 2, topology: 4, colors: [0; 8], blend: Default::default(), depth: 20, clamp, rect: None });
        let shader = shader_record(&[1, 2, 3], 0, None, None, &Formats::default());
        let l = without_clamp(vec![shader.clone(), k(1, true), k(1, false), k(5, true), k(7, false)]);
        assert_eq!(l, vec![shader, k(1, false), k(5, false), k(7, false)]);
    }

    /// Two buffers' formats.
    fn made_for() -> Formats {
        let res = [6u16, 7].map(|i| rdna::analysis::Resource { kind: rdna::analysis::ResKind::Buffer, dwords: vec![rdna::analysis::Prov::Unknown, rdna::analysis::Prov::Unknown, rdna::analysis::Prov::Unknown, rdna::analysis::Prov::User(i)], written: false, read: true, formatted: true, atomic: false, table: None, extent: None });
        let f = crate::programs::Typed::of(&res).read(&[0, 0, 0, 0, 0, 0, 13 << 12 | 0x3AC, 77 << 12 | 0xFAC], &|_, _| false, &mut |_, _| None);
        assert!(f.any());
        f
    }

    #[test]
    fn records_come_back_with_the_games_words() {
        let long: Vec<u32> = (0..40).map(|i| i * 77).collect();
        let facts = crate::draws::PixelFacts {
            input_addr: 2,
            placed: true,
            inputs: [rdna::translate::PsInput { param: 3, flat: true, default: None }].into_iter().collect(),
            mrt: Default::default(),
            wave64: false,
            early_tests: true,
            early_ok: false,
        };
        let records = [compute_record(&long, [8, 8, 1], 5), shader_record(&long[..20], 9, Some(&facts), None, &Formats::default()), shader_record(&[7, 8, 9], 1, None, Some(2), &made_for()), {
            let mut o = Out::default();
            o.u32(PIPELINE);
            o.u64(11);
            o.0
        }];
        let mut store = Out(STORE.to_vec());
        records.iter().chain(&records[..1]).for_each(|r| store.bytes(r));
        let outline = of(&[store.0], &[]);
        // (None of the words is in it.)
        let body = zstd::bulk::decompress(&outline[8..], 1 << 20).unwrap();
        assert!(!body.windows(8).any(|b| b == [77, 0, 0, 0, 154, 0, 0, 0]));
        let mut o = Outline::read(&outline).unwrap();
        assert_eq!(o.missing(), (3, 3));
        o.offer(&[1, 2, 3, 4]);
        // (The game's copy goes on after a program's end; two programs begin alike.)
        let mut more = long.clone();
        more.extend([5, 6, 7]);
        o.offer(&more);
        o.offer(&[7, 8, 9, 10]);
        assert_eq!(o.missing(), (3, 0));
        assert_eq!(o.filled(), records);
        let mut o = Outline::read(&outline).unwrap();
        o.offer(&more);
        assert_eq!(o.filled(), [records[0].clone(), records[1].clone(), records[3].clone()]);
    }
}
