//! The notes that the game's programs which let particles be born or move them take for the pictures between two frames (docs/native/AGC.md, section 26; the idea is another port of the owner's
//! port's, `crates/shaders/src/emit/moves.rs`: docs/PROVENANCE.md).
//!
//! Each lane of such a program has one particle: it reads it as the frame before left it (one that is just born has nothing there), puts a record of it into the list all draws read, where it can be
//! seen, and then the particle itself into the list the next frame reads. A record holds neither a speed nor the place before. So beside each record the program notes how far its particle
//! went since its last one: in the world, whatever its emitter did meanwhile. For that it keeps beside each particle where its last record stood.
//!
//! Two pieces of memory of the port's, named by the words behind the program's other data (`WORDS`):
//! - 16 bytes for every 32 of the memory the particles lie in, told by their own address (two particles never share them: the smallest has 36 bytes): the place of the particle's last record, and 1 more
//!   than its speed then. 0: it had none, or nobody knows.
//! - 32 bytes for each record: how far it went (three numbers; `NOBODY` where that isn't known: it was just born, or put somewhere else), and the frame's mark: what an earlier frame left there says
//!   nothing of the record that stands there now, which another program may have made (the pieces a ribbon is smoothed with). Then how its nearness to the camera dims it (`Fade`).
//!
//! All of the game's programs that write records do it at one place each, before they write the particle (`cargo run -p native --example particles`; how many: `-p agc --example notes`).
//!
//! Particles drawn as solid meshes (stones, splinters) have no records but entries of their own, which hold where each is and where it was a frame before: nothing to note (`meshes`).

use super::mem::{aligned, u64_of};
use super::{R, T, e, ok};
use crate::analysis::{Plan, Prov, Ptr};
use crate::{Enc, Inst, OP_VGPR0};
use rspirv::spirv::{GlslStd450Op as GLOp, StorageClass, Word};

/// Where a program's data name its system's table (a list of pointers; its place in it: the second where particles bounce off what is in the scene, 842 programs), and in that table: the
/// particles as the frame before left them, as they are now, the records.
pub const TABLES: [u32; 2] = [0x10, 0x20];
const BEFORE: u32 = 0x60;
const NOW: u32 = 0x130;
const RECORDS: u32 = 0xf0;
/// Those drawn as solid meshes have their entries here: so many bytes each, where one is (three rows), where it was a frame before (three more), its colour.
pub const MESHES: u32 = 0x120;
pub const MESH: u32 = 112;

/// Dwords behind the other data of a program that takes notes: the two pieces' addresses on the card, how many records may be noted (0: no notes), the mask of the first piece's numbers, the
/// frame's mark, how long the game's step was (seconds).
pub const WORDS: u32 = 8;
/// Bytes of a particle's memory that share one entry of the first piece, as a power of two; an entry's bytes.
pub const GRAIN: u32 = 5;
pub const ENTRY: u32 = 16;
/// Bytes beside each record.
pub const NOTE: u32 = 2 * ENTRY;

/// How fast a particle may be to count as moving (metres a second): three times as fast as it was and so much more, but never faster than the last. Faster, and it was put somewhere else. The
/// first: what counts as its speed where nobody knows it.
const FIRST: f32 = 12.0;
const MORE: f32 = 5.0;
const MOST: f32 = 80.0;
/// Said instead of how far it went where nobody knows that: no number. (Whoever reads the notes asks its neighbours. Until 2026-12-24 it said 0, as what stands does.)
pub const NOBODY: u32 = 0x7FC0_0000;

/// Where the view's constants name the list of all systems (80 bytes each), and where in an entry stand the two numbers a system's particles are dimmed by.
const SYSTEMS: u32 = 0x1fd0;
const DIMS: i32 = 0x40;
/// The multiply-add that works out how much of a particle is seen from how far ahead of the camera it is (1,663 programs, all in this one way): the first of those two numbers a metre and the
/// second. Above 1 it counts as 1; the record's strength is multiplied by it, and where nothing is left there is no record. For a picture between two frames that is worked out again for its own
/// camera (crates/between/shaders/ways.comp): until 2026-12-24 a wisp of mist kept what it had when the camera was still metres away, and lay over the whole view when it had come close.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fade {
    pub at: u32,
    /// The colour was multiplied by it too, not only how much it covers (58 programs: what is added to the picture).
    pub colour: bool,
}

/// The instructions that matter, by their place in the program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found {
    /// The first that reads something of the particle before. None: a program of births.
    pub from: Option<u32>,
    /// Writes the record's place.
    pub record: u32,
    /// Writes the particle's.
    pub particle: u32,
    /// Dims it by how near it is.
    pub fade: Option<Fade>,
}

/// The instructions that take plain words of an element by its number from a list that a system's table names: which, where the table is named, where in it the list, what it does.
fn lists<'a>(code: &'a [Inst], plan: &'a Plan) -> impl Iterator<Item = (&'a Inst, u32, u32, &'static str)> {
    code.iter().filter(|i| i.enc == Enc::Mubuf && i.buf_idxen() && !i.buf_offen() && i.buf_soffset() == 128).filter_map(|i| {
        let Some(Prov::Mem(Ptr::Mem(p, table), at)) = plan.inst_res.get(&i.pc).map(|r| &plan.resources[r.0].dwords[0]) else { return None };
        Some((i, *table, *at, i.name().filter(|_| **p == Ptr::User(0) && TABLES.contains(table))?))
    })
}

/// Whether the program makes the entries of particles drawn as meshes: where its data name the table.
pub fn meshes(code: &[Inst], plan: &Plan) -> Option<u32> {
    let mut l: Vec<(u32, u32)> = lists(code, plan).filter(|x| x.2 == MESHES && x.3 == "buffer_store_dwordx4").map(|x| (x.1, x.0.buf_offset() as u32)).collect();
    l.sort_unstable();
    (l.len() == 7 && l.iter().enumerate().all(|(k, x)| *x == (l[0].0, 16 * k as u32))).then(|| l[0].0)
}

/// Where the program dims its particle by how near it is to the camera, and what of the record that goes into.
fn fade(code: &[Inst], plan: &Plan, table: u32) -> Option<Fade> {
    let from = |i: &Inst| match plan.inst_res.get(&i.pc).map(|r| &plan.resources[r.0].dwords[0]) {
        Some(Prov::Mem(Ptr::Mem(p, t), at)) if **p == Ptr::User(0) => Some((*t, *at)),
        _ => None,
    };
    let load = code.iter().position(|i| i.enc == Enc::Smem && i.name() == Some("s_buffer_load_dwordx2") && i.smem_offset() == DIMS && from(i).is_some_and(|x| x.1 == SYSTEMS))?;
    let a = code[load].sdst();
    let plain = |i: &Inst| i.vop3_abs() == 0 && i.vop3_neg() == 0 && i.vop3_omod() == 0 && !i.vop3_clamp();
    let at = load + code[load..].iter().position(|i| i.enc == Enc::Vop3 && i.name() == Some("v_mad_f32") && i.src(0) == a && i.src(1) >= OP_VGPR0 && i.src(2) == a + 1 && plain(i))?;
    // What comes of it, by the registers it goes through.
    let mut of = [false; 260];
    of[code[at].vdst() as usize] = true;
    let (mut strength, mut colour) = (false, false);
    for i in &code[at + 1..] {
        let (name, d) = (i.name().unwrap_or(""), i.vdst() as usize);
        match i.enc {
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 if !name.starts_with("v_cmp") && !name.contains("lane_b32") => of[d] = i.vgprs().any(|r| of[r]) || name.contains("mac_") && of[d],
            Enc::Mubuf if name.starts_with("buffer_store") => {
                if name == "buffer_store_dwordx4" && i.buf_offset() == 16 && from(i) == Some((table, RECORDS)) {
                    colour |= of[d];
                    strength |= of[d + 3];
                }
            }
            Enc::Mubuf | Enc::Mtbuf | Enc::Global => {
                let n = [("x4", 4), ("x3", 3), ("x2", 2)].iter().find(|x| name.ends_with(x.0)).map_or(1, |x| x.1);
                of[d..d + n].fill(false);
            }
            _ => {}
        }
    }
    strength.then_some(Fade { at: code[at].pc, colour })
}

/// None: it isn't such a program.
pub fn find(code: &[Inst], plan: &Plan) -> Option<Found> {
    let (mut from, mut record, mut particle) = (None, None, None);
    let first = lists(code, plan).next()?.1;
    for (i, _, at, name) in lists(code, plan).filter(|x| x.1 == first) {
        match at {
            BEFORE if name.starts_with("buffer_load_dword") => {
                from.get_or_insert(i.pc);
            }
            RECORDS if i.buf_offset() == 0 && matches!(name, "buffer_store_dwordx3" | "buffer_store_dwordx4") && record.replace(i.pc).is_some() => return None,
            NOW if i.buf_offset() == 0 && name.starts_with("buffer_store_dword") && particle.replace(i.pc).is_some() => return None,
            _ => {}
        }
    }
    let (record, particle) = (record?, particle?);
    (record < particle).then(|| Found { from, record, particle, fade: fade(code, plan, first).filter(|f| f.at < record) })
}

/// What a lane keeps.
#[derive(Clone, Copy)]
struct Lane {
    /// One more than the number of the entry its particle had before.
    from: Word,
    /// Its record's place, and what its new entry says besides (0: it made no record).
    place: [Word; 4],
    /// How it is dimmed: so much more a metre further from the camera; what it comes to where it is.
    fade: [Word; 2],
}

pub(crate) struct Notes {
    found: Found,
    /// Where the words are in the program's data.
    pub at: u32,
    /// (By halves of a wave, where one invocation runs two lanes.)
    lanes: [Lane; 2],
}

/// The variables, at the beginning of the program.
pub(crate) fn declare(tr: &mut T, found: Found, at: u32) {
    let (ty, zero) = (tr.t.fn_u32, tr.u(0));
    let whole = tr.u(1.0f32.to_bits());
    let mut var = |x| tr.b.variable(ty, None, StorageClass::Function, Some(x));
    let mut lane = || Lane { from: var(zero), place: std::array::from_fn(|_| var(zero)), fade: [var(zero), var(whole)] };
    let lanes = [lane(), lane()];
    tr.notes = Some(Notes { found, at, lanes });
}

/// The number of the entry of the element that `ins` reads or writes.
fn entry(tr: &mut T, ins: &Inst, at: u32) -> R<Word> {
    let (u, sr) = (tr.t.u32, ins.buf_srsrc() as u32);
    let (lo, hi, index) = (tr.sreg(sr)?, tr.sreg(sr + 1)?, tr.vreg(ins.buf_vaddr() as u32)?);
    let (sixteen, m) = (tr.u(16), tr.u(0x3FFF));
    let each = e(tr.b.shift_right_logical(u, None, hi, sixteen))?;
    let each = e(tr.b.bitwise_and(u, None, each, m))?;
    let o = e(tr.b.i_mul(u, None, index, each))?;
    // (In 32 bits: the memory of all of them is far smaller.)
    let a = e(tr.b.i_add(u, None, lo, o))?;
    let grain = tr.u(GRAIN);
    let k = e(tr.b.shift_right_logical(u, None, a, grain))?;
    let mask = tr.sgpr_data(at + 5)?;
    e(tr.b.bitwise_and(u, None, k, mask))
}

/// A pointer to entry `k` (16 bytes each, of this type) of the piece whose address is at dword `at`.
fn pointer(tr: &mut T, at: u32, k: Word, ty: Word) -> R<Word> {
    let u64t = tr.t.u64;
    let (lo, hi) = (tr.sgpr_data(at)?, tr.sgpr_data(at + 1)?);
    let base = u64_of(tr, lo, hi)?;
    let (k, four) = (e(tr.b.u_convert(u64t, None, k))?, tr.u(4));
    let o = e(tr.b.shift_left_logical(u64t, None, k, four))?;
    let a = e(tr.b.i_add(u64t, None, base, o))?;
    let pt = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, ty);
    e(tr.b.convert_u_to_ptr(pt, None, a))
}

/// `ins`, of the vector unit, is about to be carried out: if it is the one that dims the particle, its numbers and what comes of them.
pub(crate) fn dims(tr: &mut T, ins: &Inst) -> R<()> {
    let Some(n) = tr.notes.as_ref().filter(|n| n.found.fade.is_some_and(|f| f.at == ins.pc)) else { return Ok(()) };
    let (lane, u, f32t) = (n.lanes[tr.half as usize], tr.t.u32, tr.t.f32);
    let act = tr.active()?;
    let l = [tr.operand(ins, ins.src(0))?, tr.operand(ins, ins.src(1))?, tr.operand(ins, ins.src(2))?];
    let [a, x, b] = [e(tr.b.bitcast(f32t, None, l[0]))?, e(tr.b.bitcast(f32t, None, l[1]))?, e(tr.b.bitcast(f32t, None, l[2]))?];
    let v = e(tr.b.f_mul(f32t, None, a, x))?;
    let v = e(tr.b.f_add(f32t, None, v, b))?;
    let v = e(tr.b.bitcast(u, None, v))?;
    for (var, new) in lane.fade.into_iter().zip([l[0], v]) {
        let old = e(tr.b.load(u, None, var, None, []))?;
        let x = e(tr.b.select(u, None, act, new, old))?;
        ok(tr.b.store(var, x, None, []))?;
    }
    Ok(())
}

/// `ins` is about to be carried out (its registers are as it finds them): where it is one of those that matter, what there is to note.
pub(crate) fn take(tr: &mut T, ins: &Inst) -> R<()> {
    let Some(n) = &tr.notes else { return Ok(()) };
    let (f, at, lane) = (n.found, n.at, n.lanes[tr.half as usize]);
    let (u, f32t, b) = (tr.t.u32, tr.t.f32, tr.t.bool_);
    let (ma, ops) = aligned(ENTRY);
    if f.from == Some(ins.pc) {
        let act = tr.active()?;
        let k = entry(tr, ins, at)?;
        let one = tr.u(1);
        let k = e(tr.b.i_add(u, None, k, one))?;
        let old = e(tr.b.load(u, None, lane.from, None, []))?;
        let k = e(tr.b.select(u, None, act, k, old))?;
        return ok(tr.b.store(lane.from, k, None, []));
    }
    if ins.pc == f.record {
        let act = tr.active()?;
        let (r, most) = (tr.vreg(ins.buf_vaddr() as u32)?, tr.sgpr_data(at + 4)?);
        let there = e(tr.b.u_less_than(b, None, r, most))?;
        let go = e(tr.b.logical_and(b, None, act, there))?;
        let vd = ins.vdst() as u32;
        let place = [tr.vreg(vd)?, tr.vreg(vd + 1)?, tr.vreg(vd + 2)?];
        return tr.guarded(go, &mut |tr| {
            let (zero, one, v4) = (tr.u(0), tr.u(1), tr.t.v4f);
            let from = e(tr.b.load(u, None, lane.from, None, []))?;
            let had = e(tr.b.i_not_equal(b, None, from, zero))?;
            let k = e(tr.b.i_sub(u, None, from, one))?;
            let k = e(tr.b.select(u, None, had, k, zero))?;
            let p = pointer(tr, at, k, v4)?;
            let was = e(tr.b.load(v4, None, p, ma, ops.clone()))?;
            let now: Vec<Word> = place.iter().map(|&x| e(tr.b.bitcast(f32t, None, x))).collect::<R<_>>()?;
            let mut d = Vec::new();
            for (c, &x) in now.iter().enumerate() {
                let w = e(tr.b.composite_extract(f32t, None, was, [c as u32]))?;
                d.push(e(tr.b.f_sub(f32t, None, x, w))?);
            }
            let v3 = tr.t.v3f;
            let v = e(tr.b.composite_construct(v3, None, d.clone()))?;
            let glsl = tr.glsl;
            let long = e(tr.b.ext_inst(f32t, None, glsl, GLOp::Length as u32, [rspirv::dr::Operand::IdRef(v)]))?;
            // What the last one said: one more than its speed; it is known from one on.
            let last = e(tr.b.composite_extract(f32t, None, was, [3]))?;
            let (f1, f3) = (tr.f(1.0), tr.f(3.0));
            let known = e(tr.b.f_ord_greater_than_equal(b, None, last, f1))?;
            let known = e(tr.b.logical_and(b, None, known, had))?;
            let was = e(tr.b.f_sub(f32t, None, last, f1))?;
            let most = e(tr.b.f_mul(f32t, None, was, f3))?;
            let more = tr.f(MORE);
            let most = e(tr.b.f_add(f32t, None, most, more))?;
            let fastest = tr.f(MOST);
            let most = tr.glsl2(f32t, GLOp::FMin, most, fastest)?;
            // (The game stands still: so do they.)
            let took = tr.sgpr_data(at + 7)?;
            let took = e(tr.b.bitcast(f32t, None, took))?;
            let least = tr.f(1e-4);
            let time = e(tr.b.f_ord_greater_than(b, None, took, least))?;
            let took = tr.glsl2(f32t, GLOp::FMax, took, least)?;
            let speed = e(tr.b.f_div(f32t, None, long, took))?;
            // (Neither a step that is no number nor one too far.)
            let goes = e(tr.b.f_ord_less_than_equal(b, None, speed, most))?;
            let goes = e(tr.b.logical_and(b, None, goes, known))?;
            let goes = e(tr.b.logical_and(b, None, goes, time))?;
            let nobody = tr.u(NOBODY);
            let other = e(tr.b.select(u, None, time, nobody, zero))?;
            let mut way = Vec::new();
            for x in d {
                let x = e(tr.b.bitcast(u, None, x))?;
                way.push(e(tr.b.select(u, None, goes, x, other))?);
            }
            way.push(tr.sgpr_data(at + 6)?);
            let v4u = tr.t.v4u;
            let way = e(tr.b.composite_construct(v4u, None, way))?;
            // (Two entries for each record.)
            let k = e(tr.b.shift_left_logical(u, None, r, one))?;
            let p = pointer(tr, at + 2, k, v4u)?;
            ok(tr.b.store(p, way, ma, ops.clone()))?;
            let [a, v] = [e(tr.b.load(u, None, lane.fade[0], None, []))?, e(tr.b.load(u, None, lane.fade[1], None, []))?];
            let colour = tr.u(f.fade.is_some_and(|x| x.colour) as u32);
            let dims = e(tr.b.composite_construct(v4u, None, [a, v, colour, zero]))?;
            let k = e(tr.b.bitwise_or(u, None, k, one))?;
            let p = pointer(tr, at + 2, k, v4u)?;
            ok(tr.b.store(p, dims, ma, ops.clone()))?;
            // For the next frame.
            let first = tr.f(FIRST);
            let speed = e(tr.b.select(f32t, None, goes, speed, first))?;
            let says = e(tr.b.f_add(f32t, None, speed, f1))?;
            let says = e(tr.b.bitcast(u, None, says))?;
            for (&var, x) in lane.place.iter().zip(place.into_iter().chain([says])) {
                ok(tr.b.store(var, x, None, []))?;
            }
            Ok(())
        });
    }
    if ins.pc == f.particle {
        let act = tr.active()?;
        let (most, zero) = (tr.sgpr_data(at + 4)?, tr.u(0));
        let on = e(tr.b.i_not_equal(b, None, most, zero))?;
        let go = e(tr.b.logical_and(b, None, act, on))?;
        let k = entry(tr, ins, at)?;
        return tr.guarded(go, &mut |tr| {
            let mut v = Vec::new();
            for var in lane.place {
                let x = e(tr.b.load(u, None, var, None, []))?;
                v.push(e(tr.b.bitcast(f32t, None, x))?);
            }
            let v4 = tr.t.v4f;
            let v = e(tr.b.composite_construct(v4, None, v))?;
            let p = pointer(tr, at, k, v4)?;
            ok(tr.b.store(p, v, ma, ops.clone()))
        });
    }
    Ok(())
}
