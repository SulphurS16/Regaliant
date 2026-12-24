//! Where a vertex program takes its corners from, if they go to the picture as they lie in a list of the game's: what an interface is drawn with. (For pictures between two frames: what hangs on
//! the world in it, a health bar over an enemy, goes along.)

use rdna::analysis::{Plan, Prov};
use rdna::{Enc, Inst};

/// The export of a corner's place.
const PLACE: u32 = 12;

#[derive(Clone, Debug, PartialEq)]
pub struct Corners {
    /// The list's descriptor, by the program's data (`programs::eval_prov`).
    pub list: [Prov; 4],
    /// They are points of the target, counted from its upper left corner: the program makes them a part of it. Else they go from -1 to 1 across it, upwards.
    pub points: bool,
}

/// None: the program works them out otherwise.
pub fn of(code: &[Inst], plan: &Plan) -> Option<Corners> {
    let export = code.iter().position(|i| i.enc == Enc::Exp && i.exp_target() == PLACE)?;
    // Back from the export, through what only scales and shifts it, to the load: which one, which of its numbers, whether there was anything on the way.
    let from = |k: usize| {
        let (mut v, mut at, mut on_the_way) = (code[export].exp_src(k) as usize, export, false);
        for _ in 0..6 {
            at = code[..at].iter().rposition(|i| {
                let d = i.vdst() as usize;
                match i.enc {
                    Enc::Vop1 | Enc::Vop2 | Enc::Vop3 => d == v && !i.name().is_some_and(|n| n.starts_with("v_cmp")),
                    Enc::Mubuf | Enc::Mtbuf => (d..d + numbers(i)).contains(&v),
                    _ => false,
                }
            })?;
            let i = &code[at];
            if matches!(i.enc, Enc::Mubuf | Enc::Mtbuf) {
                return Some((i, v - i.vdst() as usize, on_the_way));
            }
            let mut l = i.vgprs();
            (v, on_the_way) = (l.next()?, true);
            if l.next().is_some() {
                return None;
            }
        }
        None
    };
    let (x, y) = (from(0)?, from(1)?);
    let plain = x.0.pc == y.0.pc && (x.1, y.1) == (0, 1) && x.2 == y.2 && x.0.buf_idxen() && !x.0.buf_offen() && x.0.buf_offset() == 0;
    let list = plan.resources.get(plan.inst_res.get(&x.0.pc).filter(|_| plain)?.0)?.dwords.get(..4)?.to_vec().try_into().ok()?;
    Some(Corners { list, points: x.2 })
}

/// How many registers a load fills.
fn numbers(i: &Inst) -> usize {
    let n = i.name().unwrap_or("");
    let of = |l: &[(&str, usize)]| l.iter().find(|x| n.ends_with(x.0)).map(|x| x.1);
    of(&[("_xyzw", 4), ("_xyz", 3), ("_xy", 2), ("_x", 1), ("x4", 4), ("x3", 3), ("x2", 2)]).unwrap_or(1)
}

/// A list's descriptor that `of` named: where it lies, bytes from one corner to the next, how many. None: not of plain numbers.
pub fn list(w: &[u32; 4]) -> Option<(u64, u32, u32)> {
    // (Two, three, four numbers of 32 bits each.)
    const PLAIN: [u32; 3] = [64, 74, 77];
    let (at, stride) = (w[0] as u64 | ((w[1] & 0xFFFF) as u64) << 32, w[1] >> 16 & 0x3FFF);
    (at != 0 && stride >= 8 && stride % 4 == 0 && PLAIN.contains(&(w[3] >> 12 & 0x7F))).then_some((at, stride, w[2]))
}
