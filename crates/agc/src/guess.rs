//! In which form a program of the game's will be used that no test run has met: what stutters at its first use are made of, taken care of before (docs/native/AGC.md, "Programs nobody has met yet").
//!
//! The list the port brings (`outline`) holds what test runs drew and dispatched with, a third of the game's 17,068 programs (2026-12-26). The rest lies in the player's files all the same, and a
//! bundle's objects say nearly all there is to know of how each is used: a compute program's groups and registers, a vertex program's, a pixel program's inputs and exports. Held against 13,296
//! records of test runs that is right for all but four. What the objects don't say is which vertex program goes with which pixel program, and the targets they are drawn into. Those go by the
//! engine's passes: a material's bundle has two programs for each, always at the same places in a bundle of so many (`Pass`), and the test runs tell which places those are and what the pass draws into.
//! That is a table of numbers made with the list and kept in it (`learn`, `written`).

use crate::bundles::{Kind, Object, Program};
use crate::keep::{In, Out};
use crate::programs::{self, compute_record, digest_of, number, pipeline_record, shader_record, Drawing, Formats, GfxKey};
use std::collections::{BTreeMap, HashMap, HashSet};

/// How a pass of the engine draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Pass {
    /// A bundle that looks so (`look`; a small number: any of so many programs, for looks nobody has met), and which two of its programs.
    pub of: u32,
    pub vs: u8,
    pub ps: u8,
    /// In how many of a hundred bundles of that look that were drawn with these two were drawn together so.
    pub share: u8,
    /// The targets and the fixed state, its programs' numbers left out.
    pub key: GfxKey,
    /// The kind of numbers each target holds (`MrtSpec::class`), two bits each.
    pub classes: u16,
    /// Depth or stencil is written: a program that may leave pixels out doesn't test them early then.
    pub writes: bool,
}

/// What less than so many of a hundred bundles are drawn in is left to chance. It was a tenth: 98 of a hundred pipelines the test runs met came out of the rules, and a tour of the whole game on that
/// (2026-12-27) still stood still for eight that didn't, 50 to 200 ms each: how materials are drawn while they fade, which few of them had been seen to do. With all passes seven of those are there.
pub const LEAST: u8 = 1;
/// A pass is taken for a bundle that looks otherwise too, if so many of a hundred bundles of as many programs are drawn in it: the eighth. (With every such pass there are half as many more for nothing.)
pub const OTHERS: u8 = 10;

/// Registers of a pixel program's object.
const INPUT_ADDR: u32 = 0x1B4;
const IN_CONTROL: u32 = 0x1B6;
const COL_FORMAT: u32 = 0x1C5;
const SHADER_CONTROL: u32 = 0x203;
/// DB_SHADER_CONTROL: it leaves pixels out; it hands on depth, stencil or coverage.
const KILLS: u32 = 1 << 6;
const HANDS_ON: u32 = 7 | 3 << 7;

/// A program of a bundle: its object, and its words from where it begins to its end.
fn program(p: &Program) -> Option<(Object<'_>, &[u32])> {
    let o = Object::parse(&p.object)?;
    let w = p.code.get(o.program_offset().unwrap_or(0) as usize / 4..)?;
    let end = rdna::decode_program(w).ok()?.last().map(|l| (l.pc / 4 + l.len as u32) as usize)?;
    Some((o, &w[..end.min(w.len())]))
}

/// What a bundle looks like: how many programs, of which kind each is, whether it leaves pixels out and what it hands on. (Stone that lets nothing through is drawn in other passes than leaves are.)
pub fn look(programs: &[Program]) -> u32 {
    let l = programs.iter().flat_map(|p| match Object::parse(&p.object) {
        Some(o) => [p.stage | p.flag << 8, o.cx(SHADER_CONTROL).unwrap_or(0) & (KILLS | HANDS_ON | 1 << 11 | 1 << 12), o.cx(COL_FORMAT).unwrap_or(0)],
        None => [0; 3],
    });
    l.fold(0x811C_9DC5 ^ programs.len() as u32, |h, w| (h ^ w).wrapping_mul(0x0100_0193).rotate_left(5)) | 1 << 31
}

/// What a vertex program hands a pixel program (the library's `CreateInterpolantMapping`).
fn inputs(vs: &Object, ps: &Object) -> crate::draws::Inputs {
    let out = vs.output_semantic_words();
    let n = (ps.cx(IN_CONTROL).unwrap_or(0) & 0x3F) as usize;
    let words = ps.input_semantic_words();
    (0..n)
        .map(|i| match words.get(i) {
            Some(w) => {
                let flat = w >> 22 & 1 != 0 || w >> 24 & 1 != 0;
                match out.iter().find(|g| *g & 0xFF == w & 0xFF) {
                    Some(g) => rdna::translate::PsInput { param: (g >> 8 & 0x1F) as u8, flat, default: None },
                    None => rdna::translate::PsInput { param: 0, flat, default: Some((w >> 28 & 3) as u8) },
                }
            }
            None => rdna::translate::PsInput { param: i as u8 & 0x1F, flat: false, default: (i & 0x20 != 0).then_some(0) },
        })
        .collect()
}

fn early_ok(ps: &Object, writes: bool) -> bool {
    let c = ps.cx(SHADER_CONTROL).unwrap_or(0);
    c & HANDS_ON == 0 && (c & KILLS == 0 || !writes)
}

fn facts(vs: &Object, ps: &Object, p: &Pass) -> crate::draws::PixelFacts {
    let (col, control) = (ps.cx(COL_FORMAT).unwrap_or(0), ps.cx(IN_CONTROL).unwrap_or(0));
    crate::draws::PixelFacts {
        input_addr: ps.cx(INPUT_ADDR).unwrap_or(0),
        place: [0; 2],
        inputs: inputs(vs, ps),
        mrt: std::array::from_fn(|m| rdna::translate::MrtSpec { export_format: (col >> (4 * m) & 15) as u8, class: (p.classes >> (2 * m) & 3) as u8 }),
        wave64: control >> 15 & 1 == 0,
        early_tests: ps.cx(SHADER_CONTROL).unwrap_or(0) & 1 << 12 != 0,
        early_ok: early_ok(ps, p.writes),
    }
}

/// Everything a bundle's programs may be used as, as a store's records (`programs::Programs::warm`): its compute programs, the drawing programs of the passes bundles like it are drawn in, and their
/// pipelines.
pub fn records(programs: &[Program], passes: &[Pass]) -> Vec<Vec<u8>> {
    records_from(programs, passes, OTHERS)
}

/// The same with another share than `OTHERS` (for tools; above 100: none).
pub fn records_from(programs: &[Program], passes: &[Pass], others: u8) -> Vec<Vec<u8>> {
    let l: Vec<_> = programs.iter().map(program).collect();
    let mut o: Vec<Vec<u8>> = Vec::new();
    let mut seen = HashSet::new();
    let mut put = |r: Vec<u8>| if seen.insert(programs::digest(&r)) { o.push(r) };
    for (c, w) in l.iter().flatten().filter(|x| x.0.kind() == Kind::Compute) {
        put(compute_record(w, c.threads(), c.rsrc2().unwrap_or(0)));
    }
    let mut pipes = Vec::new();
    let look = look(programs);
    let mut l2: Vec<&Pass> = passes.iter().filter(|p| p.of == look).collect();
    if l2.is_empty() {
        l2 = passes.iter().filter(|p| p.of == programs.len() as u32).collect();
    } else {
        let known: HashSet<(u8, u8, GfxKey, u16)> = l2.iter().map(|p| (p.vs, p.ps, p.key, p.classes)).collect();
        l2.extend(passes.iter().filter(|p| p.of == programs.len() as u32 && p.share >= others && !known.contains(&(p.vs, p.ps, p.key, p.classes))));
    }
    for p in l2 {
        let (Some(Some((v, vw))), Some(Some((q, qw)))) = (l.get(p.vs as usize), l.get(p.ps as usize)) else { continue };
        if v.kind() != Kind::Ngg || q.kind() != Kind::Pixel {
            continue;
        }
        // (A program that hands on fewer or more targets than the pass has here belongs to another of its forms.)
        let col = q.cx(COL_FORMAT).unwrap_or(0);
        if p.key.colors.iter().enumerate().any(|(m, c)| *c != 0 && col >> (4 * m) & 15 == 0) {
            continue;
        }
        let vr = shader_record(vw, v.rsrc2().unwrap_or(0), None, v.start_instance(), &Formats::default());
        let qr = shader_record(qw, q.rsrc2().unwrap_or(0), Some(&facts(v, q, p)), None, &Formats::default());
        pipes.push(pipeline_record(&GfxKey { vs: number(&vr), ps: number(&qr), ..p.key }));
        put(vr);
        put(qr);
    }
    pipes.into_iter().for_each(put);
    o
}

/// What a store knows a record by.
pub fn name(record: &[u8]) -> u128 {
    programs::digest(record)
}

/// A bundle's compute programs alone, as `records` has them, and what its drawing programs are known by, their words' digests.
pub fn parts(programs: &[Program]) -> (Vec<Vec<u8>>, Vec<u128>) {
    let l: Vec<_> = programs.iter().filter_map(program).collect();
    let compute = |c: &Object| c.kind() == Kind::Compute;
    (
        l.iter().filter(|x| compute(&x.0)).map(|(c, w)| compute_record(w, c.threads(), c.rsrc2().unwrap_or(0))).collect(),
        l.iter().filter(|x| !compute(&x.0)).map(|x| digest_of(x.1)).collect(),
    )
}

/// The passes out of what test runs drew (`stored_drawing`) and the game's bundles.
pub fn learn(bundles: &[&[Program]], drawing: &HashMap<u64, Drawing>, pipes: &[GfxKey]) -> Vec<Pass> {
    learn_from(bundles, drawing, pipes, LEAST)
}

/// The same with another share than `LEAST` (for tools).
pub fn learn_from(bundles: &[&[Program]], drawing: &HashMap<u64, Drawing>, pipes: &[GfxKey], least: u8) -> Vec<Pass> {
    let mut at: HashMap<u128, Vec<(usize, usize)>> = HashMap::new();
    for (i, b) in bundles.iter().enumerate() {
        for (k, p) in b.iter().enumerate() {
            if let Some((_, w)) = program(p) {
                at.entry(digest_of(w)).or_default().push((i, k));
            }
        }
    }
    // (By the layout, the pair and the state: the bundles, and of the programs that may leave pixels out how many were tested early all the same.)
    type Seen = (HashSet<usize>, [u32; 2]);
    let mut seen: BTreeMap<(u32, usize, usize), HashMap<(GfxKey, u16), Seen>> = BTreeMap::new();
    let mut drawn: HashMap<u32, HashSet<usize>> = HashMap::new();
    for k in pipes {
        let (Some(v), Some(q)) = (drawing.get(&k.vs), drawing.get(&k.ps)) else { continue };
        // (One made for a draw's formats stands for the general one, `Programs::fixed`.)
        let (Some(a), Some(b), Some(f)) = (at.get(&digest_of(&v.code)), at.get(&digest_of(&q.code)), q.pixel.as_ref()) else { continue };
        if k.rect.is_some() || f.place != [0; 2] {
            continue;
        }
        let classes = f.mrt.iter().enumerate().fold(0u16, |c, (m, x)| c | (x.class as u16 & 3) << (2 * m));
        for x in a {
            for y in b.iter().filter(|y| y.0 == x.0) {
                let kills = Object::parse(&bundles[y.0][y.1].object).is_some_and(|o| { let c = o.cx(SHADER_CONTROL).unwrap_or(0); c & HANDS_ON == 0 && c & KILLS != 0 });
                for n in [look(bundles[x.0]), bundles[x.0].len() as u32] {
                    drawn.entry(n).or_default().insert(x.0);
                    let e = seen.entry((n, x.1, y.1)).or_default().entry((GfxKey { vs: 0, ps: 0, ..*k }, classes)).or_default();
                    e.0.insert(x.0);
                    if kills {
                        e.1[f.early_ok as usize] += 1;
                    }
                }
            }
        }
    }
    let mut l = Vec::new();
    for ((n, vs, ps), states) in seen {
        let mut states: Vec<_> = states.into_iter().collect();
        states.sort_by_key(|s| (std::cmp::Reverse(s.1.0.len()), s.0.1, s.0.0.colors, s.0.0.depth, s.0.0.topology));
        for ((key, classes), (b, early)) in states {
            let share = (b.len() * 100).div_ceil(drawn[&n].len()).min(100) as u8;
            // (What is hardly ever drawn isn't worth its place in the table.)
            if share < least {
                continue;
            }
            l.push(Pass { of: n, vs: vs as u8, ps: ps as u8, share, key, classes, writes: early[0] >= early[1] });
        }
    }
    l
}

/// The table as the list keeps it, and out of it again.
pub fn written(passes: &[Pass]) -> Vec<u8> {
    let mut o = Out::default();
    for p in passes {
        o.u32(p.of);
        o.u32(u32::from_le_bytes([p.vs, p.ps, p.share, p.writes as u8]));
        o.u32(p.classes as u32);
        o.bytes(&pipeline_record(&p.key));
    }
    o.0
}
pub fn read(b: &[u8]) -> Vec<Pass> {
    let (mut i, mut l) = (In(b), Vec::new());
    while let (Some(of), Some(a), Some(c), Some(k)) = (i.u32(), i.u32(), i.u32(), i.bytes()) {
        let [vs, ps, share, writes] = a.to_le_bytes();
        let Some(key) = k.get(4..).and_then(|k| programs::read_pipeline(&mut In(k))) else { break };
        l.push(Pass { of, vs, ps, share, key, classes: c as u16, writes: writes != 0 });
    }
    l
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_comes_back() {
        let key = GfxKey { vs: 0, ps: 0, topology: 3, colors: [42, 42, 42, 42, 34, 0, 0, 0], blend: Default::default(), depth: 20, clamp: true, rect: None };
        let l = [Pass { of: 16, vs: 6, ps: 7, share: 77, key, classes: 0b1010_1010, writes: false }, Pass { of: 22, vs: 0, ps: 1, share: 100, key: GfxKey { colors: [0; 8], ..key }, classes: 0, writes: true }];
        assert_eq!(read(&written(&l)), l);
        assert!(read(&[]).is_empty());
    }
}
