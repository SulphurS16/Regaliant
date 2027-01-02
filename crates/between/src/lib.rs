//! A frame of this game seen from another place: what its programs know of the camera, and how that is made anew (docs/native/PLAN.md
//! section 3, "In-between frames"; docs/native/AGC.md section 25).
//!
//! Every list of commands begins with a copy of the same 796 dwords, the view's block. Its first part is worked out from the camera, now
//! and in the frame before; the rest is the light, the fog, the shadows' maps, times. Read in kept frames, 2026-12-23. Matrices have
//! their rows one after another, and points are columns.
//!
//! | Bytes | What |
//! | --- | --- |
//! | +0x000 | the projection (depth from 1 near to 0 far, the point's distance along the view in w) |
//! | +0x040, +0x080 | back from it |
//! | +0x0c0, +0x100 | from the world to the picture, and back |
//! | +0x140 | from the world to the picture of the frame before |
//! | +0x180 | from this view to the picture of the frame before |
//! | +0x1c0 | how far the picture is shifted for the anti-aliasing (parts of its half width and height); one, one |
//! | +0x1e0, +0x210 | from the world to the view (three rows), and back |
//! | +0x240 | the frame before's: from its view to the world |
//! | +0x270 | from this view to the frame before's |
//! | +0x2a0 | the picture's width and height, one over each |
//! | +0x2b0 | near, far, far less near |
//! | +0x2d0, +0x6a0 | where the camera stands |
//! | +0x300 | the time now, before, between them |
//! | +0x710 | from the world into the sun's four shadow maps (four rows each) |
//! | +0x810 | from the view into them |
//! | +0x960 | the sun's direction |
//! | +0x980 to the end | descriptors: images of the frame, and at +0xc30 the list of its lights |
//!
//! Three more tables hold something in the view's terms: the lights (`light`), the volumes of fog (`fog`, named by the step `FOG`) and the
//! reflections' places (`probe`, by the step `PROBES`).

pub mod marks;

/// The view's block, in dwords.
pub const DWORDS: usize = 796;
/// The times in it: now, and in the frame before (what sways by the time is worked out for both).
pub const TIME: usize = 0x300 / 4;
pub const TIME_BEFORE: usize = 0x304 / 4;
/// How far the picture is shifted for the anti-aliasing.
pub const SHIFT: usize = 0x1c0 / 4;

/// Three rows of four: a turn and a way.
pub type Rows = [[f32; 4]; 3];
type Whole = [[f64; 4]; 4];

const VIEW_BACK: usize = 0x210 / 4;
const NEAR: usize = 0x2b0 / 4;

/// The camera as a block has it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// From the view to the world: to the right, up, ahead (columns), and where it stands.
    pub back: Rows,
    /// The same for the frame before.
    pub before: Rows,
    pub projection: [[f32; 4]; 4],
    pub size: (f32, f32),
    pub near: f32,
    pub far: f32,
}

fn rows(b: &[f32], at: usize) -> Rows {
    std::array::from_fn(|r| std::array::from_fn(|c| b[at + 4 * r + c]))
}

fn whole(m: &Rows) -> Whole {
    std::array::from_fn(|r| std::array::from_fn(|c| if r < 3 { m[r][c] as f64 } else { (c == 3) as u32 as f64 }))
}

fn times(a: &Whole, b: &Whole) -> Whole {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum()))
}

/// Back from a turn and a way.
fn turned_back(m: &Whole) -> Whole {
    let way: [f64; 3] = std::array::from_fn(|r| -(0..3).map(|k| m[k][r] * m[k][3]).sum::<f64>());
    std::array::from_fn(|r| std::array::from_fn(|c| if r == 3 { (c == 3) as u32 as f64 } else if c == 3 { way[r] } else { m[c][r] }))
}

/// Whether these dwords are the block of a view into a picture (not a shadow map's, not something else): its camera.
pub fn camera(b: &[f32]) -> Option<Camera> {
    let b = b.get(..DWORDS)?;
    let (w, h) = (b[0x2a0 / 4], b[0x2a4 / 4]);
    let near_one = |x: f32| (x - 1.0).abs() < 1e-3;
    let (near, far) = (b[NEAR], b[NEAR + 1]);
    if !(w >= 16.0 && h >= 16.0 && near_one(b[0x2a8 / 4] * w) && near_one(b[0x2ac / 4] * h) && near > 0.0 && far > near && ((far - near) - b[NEAR + 2]).abs() <= far * 1e-3) {
        return None;
    }
    let projection: [[f32; 4]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| b[4 * r + c]));
    let (back, before) = (rows(b, VIEW_BACK), rows(b, 0x240 / 4));
    let unit = |m: &Rows| (0..3).all(|c| near_one((0..3).map(|r| m[r][c] * m[r][c]).sum()));
    // (The way back is worked out by the engine from the way there: a little off the place it began with.)
    let stands = (0..3).all(|k| (b[0x2d0 / 4 + k] - back[k][3]).abs() <= 1e-2 + 1e-4 * back[k][3].abs());
    (projection[3] == [0.0, 0.0, 1.0, 0.0] && projection[0][0] > 0.0 && unit(&back) && unit(&before) && stands).then_some(Camera { back, before, projection, size: (w, h), near, far })
}

/// The block `b` for a camera that looks from `back`, and before from `before`; its picture, shift, light and times stay.
pub fn turn(b: &mut [f32], back: &Rows, before: &Rows) {
    let p: Whole = std::array::from_fn(|r| std::array::from_fn(|c| b[4 * r + c] as f64));
    let p_back: Whole = std::array::from_fn(|r| std::array::from_fn(|c| b[0x40 / 4 + 4 * r + c] as f64));
    let (now, was) = (whole(back), whole(before));
    let (view, view_was) = (turned_back(&now), turned_back(&was));
    // (The shadow maps stay as they were drawn, where they lie in the world.)
    let suns: [Whole; 4] = std::array::from_fn(|k| std::array::from_fn(|r| std::array::from_fn(|c| b[(0x710 + 0x40 * k) / 4 + 4 * r + c] as f64)));
    let mut put = |at: usize, m: &Whole, rows: usize| {
        for r in 0..rows {
            for c in 0..4 {
                b[at / 4 + 4 * r + c] = m[r][c] as f32;
            }
        }
    };
    let across = times(&view_was, &now);
    for (k, m) in suns.iter().enumerate() {
        put(0x810 + 0x40 * k, &times(m, &now), 4);
    }
    put(0xc0, &times(&p, &view), 4);
    put(0x100, &times(&now, &p_back), 4);
    put(0x140, &times(&p, &view_was), 4);
    put(0x180, &times(&p, &across), 4);
    put(0x1e0, &view, 3);
    put(0x210, &now, 3);
    put(0x240, &was, 3);
    put(0x270, &across, 3);
    for at in [0x2d0, 0x6a0] {
        for k in 0..3 {
            b[at / 4 + k] = back[k][3];
        }
    }
}

/// The block `b` with a projection that sees `wider` as far to the sides and up and down (what an angle of view becomes on its way to another's):
/// before its camera is turned (`turn`), which works the rest out from it.
pub fn zoom(b: &mut [f32], wider: f32) {
    for r in 0..2 {
        b[5 * r] /= wider;
        b[0x40 / 4 + 5 * r] *= wider;
    }
}

/// The ways to the picture before in a block that was zoomed and turned, for the angle that picture was drawn at (`zoom` undone in them).
pub fn zoom_before(b: &mut [f32], wider: f32) {
    for at in [0x140 / 4, 0x180 / 4] {
        zoom_rows(&mut b[at..at + 16], 1.0 / wider);
    }
}

/// Rows from the world through the view (`from_the_world`) for a projection that sees `wider` as far: the picture's own first two, or as a
/// texture is read (where the middle is a half). The view's own three stay.
pub fn zoom_rows(rows: &mut [f32], wider: f32) {
    if rows.len() < 16 {
        return;
    }
    let ahead: [f32; 4] = std::array::from_fn(|c| rows[12 + c]);
    let long = ahead[..3].iter().map(|x| x * x).sum::<f32>().max(1e-12);
    for r in 0..2 {
        // (What of the row goes with the way ahead isn't scaled: the shift for the anti-aliasing, the texture's half.)
        let k = (0..3).map(|c| rows[4 * r + c] * ahead[c]).sum::<f32>() / long;
        for c in 0..4 {
            rows[4 * r + c] = (rows[4 * r + c] - k * ahead[c]) / wider + k * ahead[c];
        }
    }
}

/// Rows from the world through the view that have the shift for the anti-aliasing in them, `was`, shifted `by` as much more: the picture's own first two, or as a texture is read, where the shift counts half and up is
/// down. Rows without it stay.
pub fn shift_rows(rows: &mut [f32], was: [f32; 2], by: [f32; 2]) {
    if rows.len() < 16 {
        return;
    }
    let ahead: [f32; 4] = std::array::from_fn(|c| rows[12 + c]);
    let long = ahead[..3].iter().map(|x| x * x).sum::<f32>().max(1e-12);
    for r in 0..2 {
        let k = (0..3).map(|c| rows[4 * r + c] * ahead[c]).sum::<f32>() / long;
        let read = [0.5, -0.5][r];
        // (A shift next to nothing can't be told from none, and matters as little.)
        let more = if was[r].abs() < 4e-5 { 0.0 } else if (k - was[r]).abs() < 2e-5 { by[r] } else if (k - 0.5 - read * was[r]).abs() < 2e-5 { read * by[r] } else { 0.0 };
        for c in 0..4 {
            rows[4 * r + c] += more * ahead[c];
        }
    }
}

/// `back` moved by `way` (to the right, up, ahead) in its own directions, then turned to the right and up by so many degrees.
pub fn moved(back: &Rows, way: [f32; 3], right: f32, up: f32) -> Rows {
    let ((sy, cy), (sp, cp)) = (right.to_radians().sin_cos(), up.to_radians().sin_cos());
    // (Turned about the world's upright, looked up about its own side.)
    let axis = |c: usize| [back[0][c], back[1][c], back[2][c]];
    let (r, u, a) = (axis(0), axis(1), axis(2));
    let place: [f32; 3] = std::array::from_fn(|k| back[k][3] + r[k] * way[0] + u[k] * way[1] + a[k] * way[2]);
    let round = |v: [f32; 3]| {
        // (To the right: from ahead towards the right side, whichever way the world's hands go.)
        let hand = if r[0] * a[2] - r[2] * a[0] >= 0.0 { 1.0 } else { -1.0 };
        [v[0] * cy + hand * v[2] * sy, v[1], v[2] * cy - hand * v[0] * sy]
    };
    let (r, u, a) = (round(r), round(u), round(a));
    let u2: [f32; 3] = std::array::from_fn(|k| u[k] * cp - a[k] * sp);
    let a2: [f32; 3] = std::array::from_fn(|k| a[k] * cp + u[k] * sp);
    std::array::from_fn(|k| [r[k], u2[k], a2[k], place[k]])
}

/// Between two cameras: `f` 0 the first, 1 the second.
pub fn between(a: &Rows, b: &Rows, f: f32) -> Rows {
    let mix = |r: usize, c: usize| a[r][c] as f64 + (b[r][c] as f64 - a[r][c] as f64) * f as f64;
    let axis = |c: usize| -> [f64; 3] { std::array::from_fn(|r| mix(r, c)) };
    let dot = |x: &[f64; 3], y: &[f64; 3]| (0..3).map(|k| x[k] * y[k]).sum::<f64>();
    let one = |x: [f64; 3]| {
        let n = dot(&x, &x).sqrt().max(1e-9);
        x.map(|v| v / n)
    };
    // (The way it looks as it comes out, its side made upright to that, and its up to both.)
    let ahead = one(axis(2));
    let (side, up) = (axis(0), axis(1));
    let off = dot(&side, &ahead);
    let side = one(std::array::from_fn(|k| side[k] - off * ahead[k]));
    let (x, y) = (dot(&up, &ahead), dot(&up, &side));
    let up = one(std::array::from_fn(|k| up[k] - x * ahead[k] - y * side[k]));
    std::array::from_fn(|r| [side[r] as f32, up[r] as f32, ahead[r] as f32, mix(r, 3) as f32])
}

/// How a thing went from `a` to `b`: its way, and the turn about an axis (none: it grew, so there is none). None: it stood still, or it went further than `far` metres and was put
/// somewhere else.
#[allow(clippy::type_complexity)]
fn went(a: &Rows, b: &Rows, far: f64) -> Option<([f64; 3], Option<([f64; 3], f64)>)> {
    if a == b || !a.iter().chain(b).flatten().all(|x| x.is_finite() && x.abs() < 1e6) {
        return None;
    }
    let way: [f64; 3] = std::array::from_fn(|r| b[r][3] as f64 - a[r][3] as f64);
    if way.iter().map(|x| x * x).sum::<f64>() > far * far {
        return None;
    }
    let m = |a: &Rows| -> [[f64; 3]; 3] { std::array::from_fn(|r| std::array::from_fn(|c| a[r][c] as f64)) };
    let (n, b) = (m(b), m(a));
    // The turn from one to the other: `n` times back from `b` (by its cofactors).
    let co: [[f64; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| b[(r + 1) % 3][(c + 1) % 3] * b[(r + 2) % 3][(c + 2) % 3] - b[(r + 1) % 3][(c + 2) % 3] * b[(r + 2) % 3][(c + 1) % 3]));
    let size: f64 = (0..3).map(|c| b[0][c] * co[0][c]).sum();
    if size.abs() < 1e-12 {
        return None;
    }
    let turn: [[f64; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| n[r][k] * co[c][k]).sum::<f64>() / size));
    let even = (0..3).all(|r| (0..3).all(|c| ((0..3).map(|k| turn[r][k] * turn[c][k]).sum::<f64>() - (r == c) as u32 as f64).abs() < 0.02));
    if !even {
        return Some((way, None));
    }
    let axis = [turn[2][1] - turn[1][2], turn[0][2] - turn[2][0], turn[1][0] - turn[0][1]];
    let l = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
    // (From its sine and its cosine, twice each: by the cosine alone a thing that only moves turned by up to 0.07 degrees about any axis, the last digits of its numbers.)
    let angle = l.atan2(turn[0][0] + turn[1][1] + turn[2][2] - 1.0);
    Some((way, Some(if l < 1e-9 { ([1.0, 0.0, 0.0], 0.0) } else { (axis.map(|x| x / l), angle) })))
}

/// `at` moved by a part `f` of a way, and turned by that part of a turn about its axis.
fn gone_on(at: &Rows, way: &[f64; 3], axis: &[f64; 3], angle: f64, f: f32) -> Rows {
    let (a, (s, c)) = (axis, (angle * f as f64).sin_cos());
    let cross = [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]];
    let part: [[f64; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|k| (r == k) as u32 as f64 * c + (1.0 - c) * a[r] * a[k] + s * cross[r][k]));
    std::array::from_fn(|r| std::array::from_fn(|c| if c == 3 { (at[r][3] as f64 + f as f64 * way[r]) as f32 } else { (0..3).map(|k| part[r][k] * at[k][c] as f64).sum::<f64>() as f32 }))
}

/// A thing that moved from `before` to `now`, a part `f` of that further: turned about the same axis, moved the same way. None: it stood
/// still, or was put somewhere else.
pub fn onward(now: &Rows, before: &Rows, f: f32) -> Option<Rows> {
    Some(match went(before, now, 1.5)? {
        (way, Some((axis, angle))) if angle <= 0.8 => gone_on(now, &way, &axis, angle, f),
        // (It grew, or turns too fast to say about what: its way alone.)
        (way, _) => gone_on(now, &way, &[1.0, 0.0, 0.0], 0.0, f),
    })
}

/// A thing a part `f` of its way from where it is (`now`) to where the next frame has it (`next`); `last`: its step before (metres along each axis). None: it stands still, or is put
/// somewhere else.
pub fn midway(now: &Rows, next: &Rows, last: [f32; 3], f: f32) -> Option<Rows> {
    if elsewhere(std::array::from_fn(|r| next[r][3] - now[r][3]), last) {
        return None;
    }
    Some(match went(now, next, f64::INFINITY)? {
        (way, Some((axis, angle))) => gone_on(now, &way, &axis, angle, f),
        // (It grows: so far grown.)
        _ => std::array::from_fn(|r| std::array::from_fn(|c| now[r][c] + f * (next[r][c] - now[r][c]))),
    })
}

/// Further than this from one frame to the next (metres), a thing was put somewhere else, unless it went as fast in the step before. (Until 2026-12-24 it was this alone: the dragon that
/// flies through 1-1's cutscene goes further in one step, and hung in the air in every picture between while its wings went on.)
pub const FAR: f32 = 2.5;

/// Whether what goes so far in a step (metres along each axis) after one of `last` was put somewhere else: what flies goes on about as it went, by its way and not by its length alone (put to
/// one place and to another in the frame after, it went as far as before; until 2026-12-24 that passed for flying).
pub fn elsewhere(step: [f32; 3], last: [f32; 3]) -> bool {
    // (What is no number is put somewhere else too.)
    !(long(step) <= FAR || long(less(step, last)) <= long(last).max(FAR))
}

fn long(v: [f32; 3]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}
fn less(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}

/// Whether what goes so far in a step goes along with a camera that flies or falls itself, and `camera` metres in that step: then its step before is as good as the camera's (`elsewhere`). (The
/// fall into the Nexus, 8 metres a frame: until 2026-12-24 the mist around the player stayed where it was in every picture between, and lay as a veil over the view.)
pub fn along(step: [f32; 3], camera: [f32; 3]) -> bool {
    long(camera) > FAR && long(less(step, camera)) <= 0.5 * long(camera)
}

/// Whether a thing that went from `before` to `now` was put there: it went much further than from `earlier` to `before`, or turned much further. (A thing that
/// only starts to move is where the frame has it for one picture more.)
pub fn jumped(now: &Rows, before: &Rows, earlier: &Rows) -> bool {
    let way = |a: &Rows, b: &Rows| (0..3).map(|r| (a[r][3] as f64 - b[r][3] as f64).powi(2)).sum::<f64>().sqrt();
    // (How far the ends of its axes went, as a part of their length.)
    let turn = |a: &Rows, b: &Rows| {
        (0..3).map(|c| {
            let long = (0..3).map(|r| (b[r][c] as f64).powi(2)).sum::<f64>().sqrt().max(1e-6);
            (0..3).map(|r| (a[r][c] as f64 - b[r][c] as f64).powi(2)).sum::<f64>().sqrt() / long
        }).fold(0.0, f64::max)
    };
    way(now, before) > 0.1 + 3.0 * way(before, earlier) || turn(now, before) > 0.15 + 3.0 * turn(before, earlier)
}

/// The program that puts a figure's corners between two frames, or moves them on (`shaders/onward.comp`; glslang, `--target-env vulkan1.3 -Os -g0`): its constants are three
/// addresses (now, the next frame's or those before, aside: twice as many), how many numbers, how far on the way to the others, what to do, from how far on they were put there, where
/// to measure how far they reach (0: nowhere), the mesh's step (`LEAP`; 0: none), how far on the way it stands if it was put somewhere else.
pub const ONWARD: &[u8] = include_bytes!("../shaders/onward.comp.spv");
/// The program that finds whether a figure's mesh was put somewhere else between two frames, one group a mesh (`shaders/leap.comp`, made as `ONWARD`): its constants are three addresses (now,
/// the next frame's, the mesh's step: `LEAP_STEP` bytes, its last way and whether it leapt), how many corners, 1 where its last step isn't known, `FAR`, which way the others lie, the camera's
/// step. It judges as `elsewhere` and `along`.
pub const LEAP: &[u8] = include_bytes!("../shaders/leap.comp.spv");
pub const LEAP_STEP: u64 = 16;

/// The program that takes along the particles which belong to the camera (`shaders/cards.comp`, made as `ONWARD`): its constants are two addresses (the
/// records, what it found), a camera (`Rows`), two numbers, how many records, what to do.
pub const CARDS: &[u8] = include_bytes!("../shaders/cards.comp.spv");
/// Bytes of what it finds: how many, and 63 of them.
pub const CARDS_FOUND: u64 = 4 + 63 * 76;

/// The program that takes the fog over from the frame's own volume, as a picture's camera sees it (`shaders/fog.comp`, made as `ONWARD`): its constants are `fog_seen`, the volume's columns, rows
/// and slices (ten bits each), the numbers of the frame's volume and of the one to write.
pub const FOG_SEEN: &[u8] = include_bytes!("../shaders/fog.comp.spv");

/// Whether this one of `REPEATS` lights the volume of fog: what `FOG_SEEN` does without. (From where that is marched through it comes again.)
pub fn lights_fog(which: usize) -> bool {
    REPEATS[which].starts_with("fog") && REPEATS[which] != "fograymarch"
}

/// For a picture from `to`, what a frame from `from` has of its fog's volume: the way from the one view into the other, how far aside a column lies a metre ahead (its number and a half times the first
/// two, plus the others: `ray`, as the step that lights the volume has it at +0x40) for the picture, which sees `wider` as far, and for the frame; how far ahead the slices begin (`depth`, +0x70).
pub fn fog_seen(ray: [f32; 4], depth: [f32; 3], from: &Rows, to: &Rows, wider: f32) -> [f32; 23] {
    let way = times(&turned_back(&whole(from)), &whole(to));
    std::array::from_fn(|k| match k {
        0..12 => way[k / 4][k % 4] as f32,
        12..16 => ray[k - 12] * wider,
        16..20 => ray[k - 16],
        _ => depth[k - 20],
    })
}
/// The program that moves the other particles on (`shaders/ways.comp`, made as `ONWARD`): its constants are three addresses (the records, the ways the game's own programs noted beside them
/// (`rdna::translate::notes`), what it keeps meanwhile), how many records, the frame's mark, how far on, what to do, how far ahead of the frame's camera and of the picture's a place is (`ahead`).
pub const WAYS: &[u8] = include_bytes!("../shaders/ways.comp.spv");
/// Bytes of what it keeps for so many records: `WAYS_FOUND` of what it counted (how many went, the longest step in millimetres, how many pieces of ribbons, how many stand, how many are dimmed
/// otherwise than in the frame); then how the frame has each.
pub const fn ways_kept(records: u32) -> u64 {
    WAYS_FOUND + 32 * records as u64
}
pub const WAYS_FOUND: u64 = 32;
/// How far ahead of a camera a place is, as four numbers: times the place, and one more.
pub fn ahead(eye: &Rows) -> [f32; 4] {
    let a = [0, 1, 2].map(|k| eye[k][2]);
    [a[0], a[1], a[2], -(0..3).map(|k| a[k] as f64 * eye[k][3] as f64).sum::<f64>() as f32]
}
/// The program that carries stones and splinters on, particles drawn as solid meshes (`shaders/thrown.comp`, made as `ONWARD`): its constants are two addresses (their entries, `THROWN_KEPT`
/// bytes for each aside), how many, how far on, what to do, how far one goes at most from one frame to the next.
pub const THROWN: &[u8] = include_bytes!("../shaders/thrown.comp.spv");

/// All of these, for whoever has them compiled before they are needed.
pub const PROGRAMS: [&[u8]; 6] = [ONWARD, LEAP, CARDS, FOG_SEEN, WAYS, THROWN];
pub const THROWN_KEPT: u64 = 96;
/// Where the table of a particles' pass names their records (a buffer's descriptor), and the bytes of one.
pub const PARTICLE_RECORDS: (u64, u32) = (0xf8, 120);

/// Whether a copy of so many dwords in front of a step that comes again comes again too: the step's own counters are, as they were. The view's block and the things' records never, a picture
/// has its own there. (Until 2026-12-23 the view's block in front of the frame's first depth levels was too.)
pub fn copied_again(dwords: usize) -> bool {
    dwords <= 32
}

/// The record of a moving thing, as each frame brings it to the card: 40 dwords, where it is and where it was a frame before (three rows each).
pub const THING: usize = 40;

/// The engine's step that skins a mesh, by its name's beginning.
pub const SKINS: &str = "deformers/";

/// What that step writes with so many `groups` of 64 corners, by its part's own `table` (the third its user data names: all six of its programs take where they write from there): where the
/// corners are now (+0x50), where they were a frame before, how many. A mesh has one stretch of memory: corners (12 bytes each), their directions (4 each, one or two streams of them: +0x70, and
/// +0x60, where other tables name something else), corners again, each from a multiple of 16 bytes on; the frames take turns at the corners. (Until 2026-12-24 looked for in all of its tables, by
/// what fits. The first of them is what the mesh is made from, and a resting shape now and then lies in memory just so. It was taken for the corners, and the true ones stood still in every picture
/// between: two parts of the player's head, an arm of every soldier's. Of the 2,180 steps in seven kept frames all are understood so, and 72 had been taken for something else.)
pub fn skinned(table: &[u32], groups: u32) -> Option<(u64, u64, u32)> {
    let named = |o: usize| buffer(table.get(o / 4..)?);
    let (at, _, n) = named(0x50).filter(|b| b.1 == 12 && b.2 > 0 && b.2.div_ceil(64) == groups)?;
    let up = |n: u64| n.next_multiple_of(16);
    let (corners, ways) = (up(12 * n as u64), up(4 * n as u64));
    let near = |a: u64| [0x60, 0x70].iter().any(|&o| named(o) == Some((a, 4, n)));
    // (Behind it its directions and then the other's; or before it.)
    let mut a = at + corners;
    while near(a) {
        a += ways;
    }
    if a != at + corners {
        return Some((at, a, n));
    }
    a = at;
    while a > ways && near(a - ways) {
        a -= ways;
    }
    (a != at && a > corners).then(|| (at, a - corners, n))
}

/// The engine's step that works out the directions of a cloth's corners, by its name's beginning. The processor works out where the corners are and has them brought to the card right
/// before that step.
pub const CLOTH: &str = "meshutil_generatebasis/";

/// Of that step's table: where it writes the directions (4 bytes each), and how many corners the cloth has.
pub fn cloth(table: &[u32]) -> Option<(u64, u32)> {
    let (at, each, n) = buffer(table.get(0x50 / 4..)?)?;
    (each == 4 && n > 2 && n < 1 << 20 && table[0] == n).then_some((at, n))
}

/// Where a cloth's corners are and were in the frame before, as `skinned` says it of a mesh: they lie in front of its directions and behind them, and the frames take turns.
/// `brought(a)`: how many numbers this frame brought to `a`. (Kept frame `cart`: five of them, capes and skirts.) One that comes into sight is brought twice, as a mesh is skinned twice
/// then (`twice`): both ways. (Until 2026-12-24 such a one was taken for no cloth at all.)
pub fn cloth_corners(directions: u64, n: u32, brought: impl Fn(u64) -> Option<u32>) -> Vec<(u64, u64, u32)> {
    let up = |n: u64| n.next_multiple_of(16);
    let Some(front) = directions.checked_sub(up(12 * n as u64)) else { return Vec::new() };
    let behind = directions + up(4 * n as u64);
    let here = |a: u64| brought(a) == Some(3 * n);
    [(front, behind), (behind, front)].into_iter().filter(|x| here(x.0)).map(|x| (x.0, x.1, n)).collect()
}

/// The engine's step that places a figure's fur on its skin, by its name's beginning. It comes again (`REPEATS`): it reads the skin's corners as they are then.
pub const FUR: &str = "furplacement/";

/// Of that step's table: where the hairs' tips are and were in the frame before (12 bytes each), how many. They have a movement of their own, worked out once a frame.
pub fn fur(table: &[u32]) -> Option<(u64, u64, u32)> {
    let (now, before) = (buffer(table.get(0x120 / 4..)?)?, buffer(table.get(0x150 / 4..)?)?);
    (now.1 == 12 && before.1 == 12 && now.2 == before.2 && now.0 != before.0 && now.2 < 1 << 20).then_some((now.0, before.0, now.2))
}

/// Of a frame's skinned meshes (`skinned`) those that go on by themselves, each once. A mesh that comes into sight, after a cut above all, is skinned twice in one
/// frame: where it is, and where it was, each naming the other as the one before. Both are right for the picture after that frame as they are. (Until 2026-12-23 each was put over the
/// other, both at once on the card: after a cut in the Tower Knight's intro he stood where he had been, before the camera.)
pub fn once(l: &[(u64, u64, u32)]) -> Vec<(u64, u64, u32)> {
    let now: std::collections::HashSet<u64> = l.iter().map(|s| s.0).collect();
    let mut seen = std::collections::HashSet::new();
    l.iter().filter(|s| !now.contains(&s.1) && seen.insert(s.0)).copied().collect()
}

/// And those that are skinned twice in it, each mesh once.
pub fn twice(l: &[(u64, u64, u32)]) -> Vec<(u64, u64, u32)> {
    let now: std::collections::HashSet<u64> = l.iter().map(|s| s.0).collect();
    let mut seen = std::collections::HashSet::new();
    l.iter().filter(|s| now.contains(&s.1) && seen.insert((s.0.min(s.1), s.2))).copied().collect()
}

/// How the next frame writes a mesh's corners (`Sets::turn`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    /// Into its other set: those this frame draws stay, and are what the next one names as before.
    Other,
    /// Into the same again: over those this frame draws. Its other set may never have been written.
    Same,
    /// Into memory that was something else's when this frame was drawn, or nobody's (or this mesh's, long ago).
    New,
}

/// Where the skinned meshes and cloths lie that were drawn so far, each with its two sets of corners in one stretch of memory (`skinned`), and which of the two was written last. The
/// frames take turns at them, but not always: a part that is written anew each time (its own frame before isn't asked for) stays in one of them, and what lies in the other is what
/// was in that memory before. (Until 2026-12-24 taken for granted: the rubbish was put over what such a part is drawn from, and a strap at the player's neck stood across the whole
/// picture.) A stretch belongs to the last mesh written there.
#[derive(Default)]
pub struct Sets {
    l: std::collections::BTreeMap<u64, Set>,
    frame: u32,
    /// What else the frames bring to places of its own: where, how many numbers.
    brought: std::collections::HashMap<u64, u32>,
}

#[derive(Clone, Copy)]
struct Set {
    end: u64,
    corners: u32,
    /// (0: both, in one frame: it came into sight.)
    last: u64,
    /// The frame that wrote it.
    frame: u32,
}

/// So many frames after it was skinned a mesh may still be drawn: far figures aren't in every one. (Nothing says when the engine gives a mesh's memory back.)
const DRAWN: u32 = 30;

impl Sets {
    /// All of a mesh's memory: from where, to where.
    fn stretch(s: &(u64, u64, u32)) -> (u64, u64) {
        (s.0.min(s.1), s.0.max(s.1) + 12 * s.2 as u64)
    }

    /// What a frame skinned: where each mesh's corners are now, where the ones before, how many.
    pub fn put(&mut self, l: &[(u64, u64, u32)]) {
        self.frame += 1;
        if self.l.len() > 1 << 16 {
            self.l.clear();
        }
        let now: std::collections::HashSet<u64> = l.iter().map(|s| s.0).collect();
        for s in l {
            let (at, end) = Self::stretch(s);
            let last = if now.contains(&s.1) { 0 } else { s.0 };
            if self.l.get(&at).is_none_or(|x| (x.end, x.corners) != (end, s.2)) {
                while let Some((&k, _)) = self.l.range(..end).next_back().filter(|x| x.1.end > at) {
                    self.l.remove(&k);
                }
                self.brought.retain(|a, _| !(at..end).contains(a));
            }
            self.l.insert(at, Set { end, corners: s.2, last, frame: self.frame });
        }
    }

    /// What a frame brought to the card besides: where, how many numbers.
    pub fn bring(&mut self, l: impl Iterator<Item = (u64, u32)>) {
        if self.brought.len() > 1 << 16 {
            self.brought.clear();
        }
        self.brought.extend(l);
    }

    /// Whether as much was brought to `at` before: the same thing's, then.
    pub fn known(&self, at: u64, n: u32) -> bool {
        self.brought.get(&at) == Some(&n)
    }

    /// How a mesh is written that a later frame skins.
    pub fn turn(&self, s: &(u64, u64, u32)) -> Turn {
        let (at, end) = Self::stretch(s);
        match self.l.get(&at).filter(|x| (x.end, x.corners) == (end, s.2) && self.frame - x.frame < DRAWN) {
            None => Turn::New,
            Some(x) if x.last == s.0 => Turn::Same,
            Some(_) => Turn::Other,
        }
    }

    /// From which of a mesh's sets the last frame may be drawn: the one written last, both where it came into sight in that frame. None: it wasn't skinned of late.
    fn drawn(&self, s: &(u64, u64, u32)) -> Vec<u64> {
        let (at, end) = Self::stretch(s);
        match self.l.get(&at).filter(|x| (x.end, x.corners) == (end, s.2) && self.frame - x.frame < DRAWN) {
            None => Vec::new(),
            Some(x) if x.last != 0 => vec![x.last],
            Some(_) => vec![s.0.min(s.1), s.0.max(s.1)],
        }
    }

    /// Where a later frame's meshes `l` are written over what the last one's pictures may still be drawn from. The corners of the same meshes: where, how many. And memory that changes hands,
    /// a mesh's whole stretch: from where, how many bytes. (A figure is drawn a frame before it is skinned for the first time, from whatever lies there, which shows as nothing; and a thing
    /// that is gone in the later frame is still drawn in the last one. Until 2026-12-24 a new mesh was taken for one that can't matter to it: its proper corners lay there in the pictures between.)
    pub fn over(&self, l: &[(u64, u64, u32)]) -> (Vec<(u64, u32)>, Vec<(u64, u64)>) {
        let same = once(l).into_iter().filter(|y| self.turn(y) == Turn::Same).map(|y| (y.0, y.2));
        let both = twice(l).into_iter().flat_map(|y| self.drawn(&y).into_iter().map(move |a| (a, y.2)));
        let mut seen = std::collections::HashSet::new();
        let new = l.iter().filter(|y| self.turn(y) == Turn::New).map(Self::stretch).filter(|x| seen.insert(*x)).map(|(at, end)| (at, end - at));
        (same.chain(both).collect(), new.collect())
    }
}

/// So far, and so many degrees, a camera goes from one frame to the next as a rule.
pub const STEP: (f32, f32) = (1.5, 20.0);

/// Whether a camera's step (`apart`) is a cut to another place: further than `STEP`, and much further than the step before it (None: that was one). (Until 2026-12-24 by `STEP` alone: a flight
/// or a quick turn in a slow scene had no pictures between.)
pub fn cut(step: (f32, f32), before: Option<(f32, f32)>) -> bool {
    let b = before.unwrap_or_default();
    step.0 > STEP.0.max(2.5 * b.0) || step.1 > STEP.1.max(2.5 * b.1)
}

/// Whether the player's own hand turned the camera so: then it is no `cut` either. (`hand`: degrees by the mouse's counts about that time. The camera goes round the player, who stands up to eight metres
/// away. Until 2026-12-27 a quick stroke of the mouse at 30 to 60 frames a second was one, and had no pictures between when they are wanted most.)
pub fn swung(step: (f32, f32), hand: f32) -> bool {
    hand > 0.0 && step.1 <= 50.0 && step.1 <= 1.3 * hand + 5.0 && step.0 <= STEP.0 + 16.0 * (step.1.to_radians() / 2.0).sin()
}

/// A camera's step: how far along each axis, how many degrees it turned.
pub fn way(from: &Rows, to: &Rows) -> ([f32; 3], f32) {
    (std::array::from_fn(|r| to[r][3] - from[r][3]), apart(from, to).1)
}

/// Where a camera is taken to look from in the next frame, while nobody knows: as far on again as it came. Behind a cut it stays. (Until 2026-12-27 the cut itself was taken for its way: wherever a slow PC's next
/// frame came late behind one, the pictures between showed the world from as far on again as the cut had gone, 210 metres off in 8-3 as the menu closed.)
pub fn guessed(before: Option<&Rows>, now: &Rows, cut: bool) -> Rows {
    match before {
        Some(l) if !cut => std::array::from_fn(|r| std::array::from_fn(|c| 2.0 * now[r][c] - l[r][c])),
        _ => *now,
    }
}

/// Whether a camera's step goes on as the last one went: then it is no `cut`, however far. (A shot may begin in flight. Until 2026-12-24 each of its steps was one, behind a cut, and it had no
/// pictures between.)
pub fn goes_on(step: ([f32; 3], f32), last: ([f32; 3], f32)) -> bool {
    long(less(step.0, last.0)) <= 0.5 * long(last.0) + 0.5 && step.1 <= 2.5 * last.1 + 5.0
}

/// How far one camera stands from another, and how many degrees apart they look.
pub fn apart(a: &Rows, b: &Rows) -> (f32, f32) {
    let far = (0..3).map(|k| (a[k][3] - b[k][3]).powi(2)).sum::<f32>().sqrt();
    // (By the turn from one to the other as a whole: rolled over counts too. From how far the ends of their axes lie apart, not from the angle's cosine: near one that takes the last
    // digit of a number for a turn. Axes 7 parts in 10 million short made a camera 0.07 degrees turned against itself. So until 2026-12-24 its block was taken for another camera's now
    // and then, by the way its numbers were rounded, and stayed as the frame had it: whole pictures between were drawn from where the frame's own was, and everything stood double.)
    let off: f64 = (0..3).flat_map(|r| (0..3).map(move |c| (r, c))).map(|(r, c)| (a[r][c] as f64 - b[r][c] as f64).powi(2)).sum();
    (far, (2.0 * (off / 8.0).sqrt().min(1.0).asin()).to_degrees() as f32)
}

/// Where in a view's block the list of the frame's lights is named.
pub const LIGHTS_AT: usize = 0xc30;

/// A buffer's descriptor (four dwords): its address, the bytes of one record, how many.
pub fn buffer(w: &[u32]) -> Option<(u64, u32, u32)> {
    let w = w.get(..4)?;
    let (at, each) = (w[0] as u64 | ((w[1] & 0xFFFF) as u64) << 32, w[1] >> 16 & 0x3FFF);
    (at != 0 && each != 0 && w[3] >> 30 == 0).then_some((at, each, w[2]))
}

/// The steps whose own tables name the volumes of fog and the reflections' places, and at which byte.
pub const FOG: (&str, usize) = ("fogmediacull/", 0xf0);
pub const PROBES: (&str, usize) = ("iblfullscreen/csspecularibl", 0x40);
/// Their records, in dwords.
pub const FOG_RECORD: usize = 40;
pub const PROBE: usize = 56;

fn same(a: &Whole, b: &Whole, rows: usize) -> bool {
    (0..rows).all(|r| {
        // (Against the largest of the row: its way may be hundreds of metres.)
        let most = b[r].iter().fold(0f64, |m, x| m.max(x.abs()));
        most > 0.0 && most < 1e7 && (0..4).all(|c| (a[r][c] - b[r][c]).abs() <= 2e-3 * most + 1e-6)
    })
}

/// Whether these dwords are a volume of fog under the camera `back`: from its own space to the view (+0, three rows), from the world into its
/// own (+48).
pub fn fog(b: &[f32], back: &Rows) -> bool {
    let Some(b) = b.get(..FOG_RECORD).filter(|b| b[..24].iter().all(|x| x.is_finite() && x.abs() < 1e7)) else { return false };
    let there = times(&whole(&rows(b, 0)), &times(&whole(&rows(b, 12)), &whole(back)));
    let one: Whole = std::array::from_fn(|r| std::array::from_fn(|c| (r == c) as u32 as f64));
    // (Back and forth is where it began, to a few parts in a thousand of how far the volume is.)
    let far = (0..3).fold(1f64, |m, r| m.max(b[4 * r + 3].abs() as f64));
    b[..12].iter().any(|x| *x != 0.0) && (0..3).all(|r| (0..4).all(|c| (there[r][c] - one[r][c]).abs() <= if c == 3 { 5e-3 * far } else { 5e-3 }))
}

/// That record for a camera that looks from `to` and not from `from` any more.
pub fn refog(b: &mut [f32], from: &Rows, to: &Rows) {
    let new = times(&times(&turned_back(&whole(to)), &whole(from)), &whole(&rows(b, 0)));
    (0..12).for_each(|k| b[k] = new[k / 4][k % 4] as f32);
}

/// Whether these dwords are one of the reflections' places under the camera `back`: from the view into its own space (+80, three rows), from
/// the world into it (+128).
pub fn probe(b: &[f32], back: &Rows) -> bool {
    let Some(b) = b.get(..PROBE).filter(|b| b[20..44].iter().all(|x| x.is_finite() && x.abs() < 1e7)) else { return false };
    same(&whole(&rows(b, 20)), &times(&whole(&rows(b, 32)), &whole(back)), 3)
}

/// That record for a camera that looks from `to`.
pub fn reprobe(b: &mut [f32], to: &Rows) {
    let new = times(&whole(&rows(b, 32)), &whole(to));
    (0..12).for_each(|k| b[20 + k] = new[k / 4][k % 4] as f32);
}

/// The programs that draw particles: a pass of theirs has a table of its own, the first thing their first user data point to; it begins with
/// the way from the world to the picture, four rows (`from_the_world`).
pub const PARTICLES: &str = "particle-translucent/";
/// Whether these rows of four lead from the world to the view, or through it to a picture, for a camera that stands where `back` says: each is a
/// plane through that place (but for a picture's third, its depth).
pub fn from_the_world(rows: &[f32], back: &Rows) -> bool {
    let place: [f64; 3] = std::array::from_fn(|r| back[r][3] as f64);
    let far = 1.0 + place.iter().map(|x| x * x).sum::<f64>().sqrt();
    rows.len() >= 12
        && rows.chunks_exact(4).enumerate().filter(|(k, _)| rows.len() < 16 || k % 4 != 2).all(|(_, p)| {
            let long = p[..3].iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
            let off = (0..3).map(|k| p[k] as f64 * place[k]).sum::<f64>() + p[3] as f64;
            long > 0.05 && long < 1e4 && off.abs() < 1e-5 * long * far
        })
}

/// Such rows for a camera that looks from `to` and not from `from` any more.
pub fn from_the_world_anew(rows: &mut [f32], from: &Rows, to: &Rows) {
    let way = times(&whole(from), &turned_back(&whole(to)));
    for p in rows.chunks_exact_mut(4) {
        let old: [f64; 4] = std::array::from_fn(|c| p[c] as f64);
        for c in 0..4 {
            p[c] = (0..4).map(|k| old[k] * way[k][c]).sum::<f64>() as f32;
        }
    }
}

/// A light's record, in dwords (docs/native/AGC.md section 17).
pub const LIGHT: usize = 96;

/// Which parts of a light's record are there and in the terms of a view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parts {
    /// Its volume, its place and its direction.
    pub place: bool,
    /// The way into a spot's or a box's own space. (What shadows and patterns are read by. Some lists of lights hold it and leave the
    /// place out: whatever was in that memory before stands there.)
    pub own: bool,
}

/// Whether these dwords are a light's record under the camera `back`: a box (2), a point (3) or a spot (4) that stands in the view where
/// it stands in the world, or a spot or box whose own space begins there.
pub fn light(b: &[f32], back: &Rows) -> Option<Parts> {
    let b = b.get(..LIGHT)?;
    let w = &b[32..35];
    if !w.iter().all(|x| x.abs() < 1e6) || *w == [0.0; 3] {
        return None;
    }
    let turned = |v: [f32; 3]| -> [f32; 3] { std::array::from_fn(|c| (0..3).map(|k| back[k][c] * v[k]).sum()) };
    let p = turned(std::array::from_fn(|k| w[k] - back[k][3]));
    let near = |a: &[f32], b: [f32; 3], off: f32| (0..3).all(|c| (a[c] - b[c]).abs() < off + 1e-4 * b[c].abs());
    let kind = b[0].to_bits();
    let place = matches!(kind, 2..=4) && near(&b[24..27], p, 0.02);
    // A spot's: the last row says how far along its axis a point of the view is.
    let axis = turned([-b[28], -b[29], -b[30]]);
    let one = |v: f32| (v - 1.0).abs() < 1e-3;
    let far = -(0..3).map(|k| axis[k] * p[k]).sum::<f32>();
    let spot = one(axis.iter().map(|x| x * x).sum()) && near(&b[52..55], axis, 2e-3) && (b[55] - far).abs() < 0.02 + 1e-3 * far.abs();
    // A box's: it stands in its middle.
    let middle: [f32; 3] = std::array::from_fn(|r| (0..3).map(|c| b[40 + 4 * r + c] * p[c]).sum::<f32>() + b[43 + 4 * r]);
    let box_ = b[52..55] == [0.0; 3] && b[55] == 1.0 && near(&middle, [0.5; 3], 2e-3) && b[40..43] != [0.0; 3];
    let own = spot || box_ || place && kind != 3;
    (place || own).then_some(Parts { place, own })
}

/// What a light's record says in terms of the view, for a camera that looks from `to` and not from `from` any more. (Read and checked
/// against every light of a kept frame, 2026-12-23. In the world's terms, so left alone: its place at +128, a spot's direction, turned
/// round, at +112, a point's own space at +160.)
///
/// | Bytes | What |
/// | --- | --- |
/// | +32 | from the light's volume to the view (three rows) |
/// | +80 | a spot's direction, a box's side |
/// | +96 | its place |
/// | +160 | a spot's and a box's: from the view into the light's picture or box (four rows) |
pub fn relight(b: &mut [f32], parts: Parts, from: &Rows, to: &Rows) {
    // From the view that was to the one that is, and back.
    let over = times(&turned_back(&whole(to)), &whole(from));
    let back = turned_back(&over);
    let turned = |v: &[f32], w: f64| -> [f32; 3] { std::array::from_fn(|r| ((0..3).map(|k| over[r][k] * v[k] as f64).sum::<f64>() + over[r][3] * w) as f32) };
    if parts.place {
        let volume = times(&over, &whole(&rows(b, 8)));
        for r in 0..3 {
            for c in 0..4 {
                b[8 + 4 * r + c] = volume[r][c] as f32;
            }
        }
        let place = turned(&b[24..27], 1.0);
        b[24..27].copy_from_slice(&place);
        if b[0].to_bits() != 3 {
            let way = turned(&b[20..23], 0.0);
            b[20..23].copy_from_slice(&way);
        }
    }
    if !parts.own {
        return;
    }
    let own: Whole = std::array::from_fn(|r| std::array::from_fn(|c| b[40 + 4 * r + c] as f64));
    let own = times(&own, &back);
    for r in 0..4 {
        for c in 0..4 {
            b[40 + 4 * r + c] = own[r][c] as f32;
        }
    }
}

/// The compute programs whose work comes again for a picture in between: their folder among the game's shaders and, behind the `/`, how
/// their function's name begins (none: all of that folder). What depends on where the camera stands, and nothing that goes on with the
/// game's time: not what is simulated, nor the shadow maps, the probes, the exposure. Read off the kept frames' steps, 2026-12-23.
pub const REPEATS: &[&str] = &[
    "ambientshadowocclusioncull",
    "ambientshadows",
    "bloom",
    "cluster",
    "depthawareupsample",
    "depthmips",
    "depthoffield",
    "depthsharedprep",
    "fogmedia",
    "fogmediacull",
    "fograymarch",
    "fogscatter",
    "fogscatterclear",
    "furplacement",
    "giindirectprep/gicleartexture",
    "girender_ambient",
    "hbao",
    "iblfullscreen",
    "motionblur",
    "motionblursetup",
    "motionblurtilemax",
    "pertiledepthrange",
    "runtimelightingcompute",
    "runtimelightingcomputeprep",
    "saoblur",
    "ssractivetiles",
    "ssrcreaterays",
    "ssrhelpers",
    "ssrraymarch",
    "sunshadowresolve/cs_resolvesunshadows",
    "temporalaa",
    "utility/cs_downsampletexture",
    "utility/cs_generatemips",
];

/// Of the steps that come again those that work out what is soft (`soft`: occlusion, the light from everywhere, figures' and the sun's soft shadows, reflections) or the light itself (`light`): for the
/// measurements of what it costs to do them anew for each picture (docs/native/SPEED.md).
pub fn lit_by(step: &str, what: &str) -> bool {
    match what {
        "soft" => ["ambientshadow", "hbao", "saoblur", "girender_ambient", "giindirectprep", "sunshadowresolve", "ssr"].iter().any(|n| step.starts_with(n)),
        "light" => ["runtimelighting", "iblfullscreen", "cluster", "pertiledepthrange"].iter().any(|n| step.starts_with(n)),
        _ => false,
    }
}

/// Whether the work of the program with this name (`<folder>/<function>...`) comes again: which of them it is.
pub fn repeats(name: &str) -> Option<usize> {
    let (folder, function) = name.split_once('/').unwrap_or((name, ""));
    REPEATS.iter().position(|r| match r.split_once('/') {
        Some((f, begins)) => f == folder && function.starts_with(begins),
        None => *r == folder,
    })
}

/// Those of them that make an image smaller, whatever image: only the picture's come again. The water's levels don't, nor those of the depth that things out
/// of sight are told by: what they are made from isn't drawn again.
pub fn makes_smaller(name: &str) -> bool {
    ["depthmips/", "utility/cs_downsampletexture", "utility/cs_generatemips"].iter().any(|n| name.starts_with(n))
}

/// Whether a target of this size is one of the picture's: the picture's own, its half, its quarter and so on, down to the few points of a
/// tile's (the shadow maps are squares, the culling's depth is twice as wide as high).
pub fn of_the_picture(target: (u32, u32), picture: (u32, u32)) -> bool {
    let (w, h) = (target.0 as f32, target.1 as f32);
    // (As many points as the size rounded up or down may be off.)
    let wide = picture.0 as f32 / picture.1.max(1) as f32;
    w >= 32.0 && h >= 16.0 && (w - h * wide).abs() <= 2.0 + wide && target.0 <= 4 * picture.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mesh that is skinned twice in the next frame, and which of its sets this one draws.
    #[test]
    fn nobody_goes_on_behind_a_cut() {
        let at = |x: f32| -> Rows { [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]] };
        assert_eq!(guessed(Some(&at(1.0)), &at(1.5), false), at(2.0));
        assert_eq!((guessed(Some(&at(1.0)), &at(210.0), true), guessed(None, &at(3.0), true)), (at(210.0), at(3.0)));
    }

    #[test]
    fn a_stroke_of_the_mouse_is_no_cut() {
        // 30 degrees from one frame to the next, four metres from the player: 2 m.
        let step = (2.1, 30.0);
        assert!(cut(step, Some((0.1, 1.0))) && swung(step, 28.0));
        // Somewhere else, or without the mouse, or further than it says: a cut.
        assert!(!swung((9.0, 30.0), 28.0) && !swung(step, 0.0) && !swung(step, 10.0) && !swung((2.1, 120.0), 118.0));
    }

    #[test]
    fn a_mesh_that_comes_into_sight() {
        let (a, b, n) = (0x1000u64, 0x9000u64, 100u32);
        assert_eq!((once(&[(a, b, n), (b, a, n)]), twice(&[(a, b, n), (b, a, n), (0x20000, 0x30000, 5)])), (vec![], vec![(a, b, n)]));
        let mut s = Sets::default();
        assert!(s.drawn(&(a, b, n)).is_empty());
        s.put(&[(b, a, n)]);
        assert_eq!((s.drawn(&(a, b, n)), s.drawn(&(b, a, n)), s.drawn(&(b, a, n + 1))), (vec![b], vec![b], vec![]));
        s.put(&[(a, b, n), (b, a, n)]);
        assert_eq!(s.drawn(&(b, a, n)), vec![a, b]);
        (0..DRAWN).for_each(|_| s.put(&[]));
        assert!(s.drawn(&(b, a, n)).is_empty());
    }

    /// What falls with the camera isn't put somewhere else, however far; what goes another way, or far while the camera hardly moves, is. A shot that begins in flight goes on.
    #[test]
    fn a_fall_with_the_camera() {
        let down = [0.1, -7.8, 0.0];
        assert!(along([0.0, -7.9, 0.2], down) && along([0.0, -5.0, 0.0], down) && !along([0.0, 7.8, 0.0], down) && !along([0.0; 3], down));
        assert!(!along([0.0, -2.0, 0.0], [0.0, -1.0, 0.0]) && !along([f32::NAN, 0.0, 0.0], down));
        assert!(goes_on((down, 1.0), ([0.0, -7.2, 0.1], 0.5)) && !goes_on((down, 1.0), ([31.0, 4.0, -12.0], 40.0)) && !goes_on((down, 60.0), (down, 1.0)));
        // (A cut behind a cut, and the first quiet step behind one: `cut` alone judges that.)
        assert!(!goes_on(([-20.0, 1.0, 9.0], 80.0), ([25.0, 0.0, 3.0], 90.0)) && !goes_on(([0.01, 0.0, 0.0], 0.1), ([25.0, 0.0, 3.0], 90.0)));
    }

    /// A camera that flies or turns fast isn't cut; one that is suddenly somewhere else is.
    #[test]
    fn a_fast_camera_is_no_cut() {
        assert!(!cut((1.0, 15.0), None) && cut((1.6, 0.0), None) && cut((0.0, 21.0), None));
        assert!(!cut((2.0, 26.0), Some((1.4, 19.0))) && !cut((3.0, 60.0), Some((2.0, 26.0))));
        assert!(cut((40.0, 5.0), Some((2.0, 3.0))) && cut((0.5, 90.0), Some((0.5, 10.0))));
    }

    /// What flies fast goes on, what is put somewhere else doesn't: by how far it went in the step before.
    #[test]
    fn a_thing_that_flies_fast() {
        let at = |x: f32| -> Rows { [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 20.0], [0.0, 0.0, 1.0, -300.0]] };
        let along = |x: f32| [x, 0.0, 0.0];
        assert!(midway(&at(0.0), &at(4.2), along(0.0), 0.5).is_none());
        assert!((midway(&at(0.0), &at(4.2), along(4.0), 0.5).unwrap()[0][3] - 2.1).abs() < 1e-5);
        assert!(midway(&at(0.0), &at(90.0), along(4.0), 0.5).is_none());
        assert!((midway(&at(0.0), &at(2.0), along(0.0), 0.25).unwrap()[0][3] - 0.5).abs() < 1e-6);
        // (An actor put on one mark and on another in the frame after; a dragon that turns by forty degrees.)
        assert!(midway(&at(0.0), &at(-20.0), along(20.0), 0.5).is_none() && elsewhere([0.0, 0.0, 20.0], along(20.0)));
        assert!(!elsewhere([3.2, 0.0, 2.7], along(4.2)) && elsewhere([f32::NAN, 0.0, 0.0], along(4.2)));
        // (There now, he stands or walks.)
        assert!(!elsewhere(along(-0.02), along(20.0)));
    }

    /// A thing that only moves doesn't turn between two frames, however its numbers are rounded: its far end lies where the way says.
    #[test]
    fn a_thing_that_moves_does_not_turn() {
        for k in 0..200 {
            let up: Rows = [[1.0, 0.0, 0.0, -15.0], [0.0, 1.0, 0.0, 48.0], [0.0, 0.0, 1.0, 455.0]];
            let mut a = moved(&up, [0.0; 3], k as f32 * 1.7, (k % 40) as f32 - 20.0);
            let mut b = a;
            for r in 0..3 {
                a[r][..3].iter_mut().for_each(|x| *x *= 1.0 - 3e-7);
                b[r][..3].iter_mut().for_each(|x| *x *= 1.0 + 2e-7);
                b[r][3] += 0.02;
            }
            let m = midway(&a, &b, [0.0; 3], 0.5).unwrap();
            // (Forty metres along each of its axes.)
            let end = |t: &Rows, c: usize, r: usize| t[r][c] as f64 * 40.0 + t[r][3] as f64;
            assert!((0..3).all(|c| (0..3).all(|r| (end(&m, c, r) - end(&a, c, r) - 0.01).abs() < 2e-4)), "{k}");
        }
    }

    /// Which of its two sets a mesh was written into last: the frames take turns, or don't; it came into sight; another one lies in its memory.
    #[test]
    fn a_mesh_that_does_not_take_turns() {
        let mut l = Sets::default();
        let (a, b, n) = (0x1000, 0x3000, 100);
        assert_eq!(l.turn(&(a, b, n)), Turn::New);
        l.put(&[(a, b, n), (0x9000, 0x8000, 50)]);
        assert_eq!((l.turn(&(b, a, n)), l.turn(&(a, b, n)), l.turn(&(a, b, 99))), (Turn::Other, Turn::Same, Turn::New));
        assert_eq!((l.turn(&(0x8000, 0x9000, 50)), l.turn(&(0x9000, 0x8000, 50))), (Turn::Other, Turn::Same));
        // (The next frame, and one that skins it twice: where it is, and where it was.)
        l.put(&[(b, a, n)]);
        assert_eq!((l.turn(&(a, b, n)), l.turn(&(b, a, n))), (Turn::Other, Turn::Same));
        l.put(&[(a, b, n), (b, a, n)]);
        assert_eq!((l.turn(&(a, b, n)), l.turn(&(b, a, n))), (Turn::Other, Turn::Other));
        // (What is written there takes it over.)
        l.put(&[(a, 0x5000, 200)]);
        assert_eq!((l.turn(&(b, a, n)), l.turn(&(0x5000, a, 200))), (Turn::New, Turn::Other));
        l.put(&[(0x800, 0xc00, 200), (0x8000, 0x8400, 30)]);
        assert_eq!((l.turn(&(0x5000, a, 200)), l.turn(&(0x8000, 0x9000, 50))), (Turn::New, Turn::New));
        // (Long not skinned: as good as another's.)
        (1..DRAWN).for_each(|_| l.put(&[]));
        assert_eq!(l.turn(&(0x8000, 0x8400, 30)), Turn::Same);
        l.put(&[]);
        assert_eq!(l.turn(&(0x8000, 0x8400, 30)), Turn::New);
    }

    /// What the next frame writes over that this one's pictures are drawn from: a mesh's own corners, or a whole stretch that wasn't its own.
    #[test]
    fn memory_that_changes_hands() {
        let mut l = Sets::default();
        let (a, b, n) = (0x1000, 0x3000, 100);
        let whole = |from: u64, to: u64, n: u64| (from, to + 12 * n - from);
        // Not there before: all of it, once, even if it is skinned twice.
        assert_eq!(l.over(&[(a, b, n)]), (vec![], vec![whole(a, b, 100)]));
        assert_eq!(l.over(&[(a, b, n), (b, a, n)]), (vec![], vec![whole(a, b, 100)]));
        l.put(&[(a, b, n)]);
        // It takes its turn: nothing of this frame's. Into the same again, or into both: the corners this frame has.
        assert_eq!(l.over(&[(b, a, n)]), (vec![], vec![]));
        assert_eq!(l.over(&[(a, b, n)]), (vec![(a, n)], vec![]));
        assert_eq!(l.over(&[(a, b, n), (b, a, n)]), (vec![(a, n)], vec![]));
        // Another mesh in its memory, larger, or one that ends in it.
        assert_eq!(l.over(&[(a, 0x5000, 200)]), (vec![], vec![whole(a, 0x5000, 200)]));
        assert_eq!(l.over(&[(0xc00, 0x800, 200)]), (vec![], vec![whole(0x800, 0xc00, 200)]));
        // It stood for long.
        (0..DRAWN).for_each(|_| l.put(&[]));
        assert_eq!(l.over(&[(b, a, n)]), (vec![], vec![whole(a, b, 100)]));
        // What is brought there: known by where and how much, until a mesh lies there.
        l.bring([(0x1100, 40), (0x7000, 40)].into_iter());
        assert!(l.known(0x1100, 40) && !l.known(0x1100, 24) && !l.known(0x1140, 40));
        l.put(&[(b, a, n + 1)]);
        assert!(!l.known(0x1100, 40) && l.known(0x7000, 40));
    }

    /// A camera whose axes are a few parts in 10 million short of one, as the engine's come out of its own rounding, isn't turned against itself; a real turn is told as large as it is.
    #[test]
    fn a_camera_is_not_apart_from_itself() {
        for k in 0..400 {
            let (y, p) = (k as f32 * 0.9, (k % 50) as f32 - 25.0);
            let up: Rows = [[1.0, 0.0, 0.0, -15.2739], [0.0, 1.0, 0.0, 60.0798], [0.0, 0.0, 1.0, 470.6302]];
            let mut a = moved(&up, [0.0; 3], y, p);
            a.iter_mut().for_each(|r| r[..3].iter_mut().for_each(|x| *x *= 1.0 - 4e-7));
            assert_eq!(apart(&a, &a), (0.0, 0.0));
            for turn in [0.01f32, 0.3, 5.0, 120.0] {
                let (far, by) = apart(&a, &moved(&a, [0.0, 0.0, 0.25], turn, 0.0));
                // (Looking up or down it turns about the upright all the same.)
                assert!((far - 0.25).abs() < 1e-3 && (by - turn).abs() < 0.002 + 1e-3 * turn, "{y} {p} {turn}: {far} {by}");
            }
        }
    }

    #[test]
    fn counters_come_again_and_no_views() {
        assert!(copied_again(1) && copied_again(4) && !copied_again(THING) && !copied_again(DWORDS));
    }

    #[test]
    fn a_cloths_corners_lie_on_both_sides_of_its_directions() {
        // (As in a kept frame: 43 corners, their directions behind the first of the two.)
        let (front, directions, behind) = (0x17_3658_f700, 0x17_3658_f910, 0x17_3658_f9c0);
        let mut t = vec![0u32; 32];
        t[0] = 43;
        t[0x50 / 4..0x60 / 4].copy_from_slice(&[directions as u32, 0x4_0017, 43, 0x32fac]);
        assert_eq!(cloth(&t), Some((directions, 43)));
        assert_eq!(cloth_corners(directions, 43, |a| (a == behind).then_some(129)), vec![(behind, front, 43)]);
        assert_eq!(cloth_corners(directions, 43, |a| (a == front).then_some(129)), vec![(front, behind, 43)]);
        assert_eq!(cloth_corners(directions, 43, |_| None), vec![]);
        assert_eq!(cloth_corners(directions, 43, |_| Some(129)), vec![(front, behind, 43), (behind, front, 43)]);
        t[0] = 44;
        assert_eq!(cloth(&t), None);
    }

    #[test]
    fn meshes_skinned_twice_stay() {
        // One that goes on, one skinned where it is and where it was, one done twice the same way.
        let l = [(0x1000, 0x9000, 64), (0x2000, 0x3000, 300), (0x3000, 0x2000, 300), (0x4000, 0x8000, 9), (0x4000, 0x8000, 9)];
        assert_eq!(once(&l), [(0x1000, 0x9000, 64), (0x4000, 0x8000, 9)]);
    }

    /// A thing between two frames: both ends as they are, half way half the turn about its own middle, whatever it did before; what grows is so far grown.
    #[test]
    fn a_thing_between_two_frames() {
        let at = |x: f32, turn: f32, size: f32| -> Rows { let (s, c) = turn.sin_cos(); [[size * c, -size * s, 0.0, x], [size * s, size * c, 0.0, 1.0], [0.0, 0.0, size, 5.0]] };
        let near = |a: &Rows, b: &Rows| a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| (x - y).abs() < 1e-5);
        let (a, b) = (at(0.0, 0.2, 2.0), at(2.0, 1.8, 2.0));
        assert!(near(&midway(&a, &b, [0.0; 3], 0.0).unwrap(), &a) && near(&midway(&a, &b, [0.0; 3], 1.0).unwrap(), &b));
        assert!(near(&midway(&a, &b, [0.0; 3], 0.5).unwrap(), &at(1.0, 1.0, 2.0)));
        assert!(near(&midway(&at(0.0, 0.0, 1.0), &at(0.0, 0.0, 3.0), [0.0; 3], 0.5).unwrap(), &at(0.0, 0.0, 2.0)));
        assert!(midway(&a, &a, [0.0; 3], 0.5).is_none() && midway(&a, &at(2.6, 0.2, 2.0), [0.0; 3], 0.5).is_none());
        // (On as it went: the same step once more.)
        assert!(near(&onward(&at(0.5, 0.4, 2.0), &at(0.0, 0.2, 2.0), 1.0).unwrap(), &at(1.0, 0.6, 2.0)));
    }

    /// What goes on evenly, or a little faster, goes on; what is put somewhere else doesn't, however near.
    #[test]
    fn things_put_somewhere_else() {
        let at = |x: f32, turn: f32| -> Rows { let (s, c) = turn.sin_cos(); [[2.0 * c, -2.0 * s, 0.0, x], [2.0 * s, 2.0 * c, 0.0, 1.0], [0.0, 0.0, 2.0, 5.0]] };
        assert!(!jumped(&at(0.6, 0.0), &at(0.3, 0.0), &at(0.0, 0.0)));
        assert!(!jumped(&at(0.05, 0.05), &at(0.0, 0.0), &at(0.0, 0.0)));
        assert!(!jumped(&at(0.0, 0.5), &at(0.0, 0.3), &at(0.0, 0.1)));
        assert!(jumped(&at(0.6, 0.0), &at(0.0, 0.0), &at(0.0, 0.0)));
        assert!(jumped(&at(0.0, 0.5), &at(0.0, 0.0), &at(0.0, 0.0)));
        assert!(jumped(&at(0.9, 0.1), &at(0.1, 0.1), &at(0.0, 0.1)));
    }

    fn camera_at(place: [f32; 3], right: f32, up: f32) -> Rows {
        let m = moved(&[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], [0.0; 3], right, up);
        std::array::from_fn(|r| [m[r][0], m[r][1], m[r][2], place[r]])
    }

    #[test]
    fn a_pass_with_its_own_way_to_the_picture() {
        let (a, b) = (camera_at([-206.4, 0.7, -98.6], 30.0, 5.0), camera_at([-206.3, 0.7, -98.4], 32.0, 4.0));
        // A projection with the shift for the anti-aliasing in it, for the first camera; the same as a texture is read; the view alone.
        let p: Whole = [[1.4, 0.0, 0.0003, 0.0], [0.0, 2.5, -0.0002, 0.0], [0.0, 0.0, 0.0, 0.1], [0.0, 0.0, 1.0, 0.0]];
        let q: Whole = [[0.7, 0.0, 0.5, 0.0], [0.0, -1.25, 0.5, 0.0], [0.0, 0.0, 0.0, 0.1], [0.0, 0.0, 1.0, 0.0]];
        let one: Whole = std::array::from_fn(|r| std::array::from_fn(|c| (r == c) as u32 as f64));
        for (x, n) in [(p, 16), (q, 16), (one, 12)] {
            let of = |c: &Rows| -> Vec<f32> { times(&x, &turned_back(&whole(c))).iter().flatten().take(n).map(|x| *x as f32).collect() };
            let mut m = of(&a);
            assert!(from_the_world(&m, &a) && !from_the_world(&m, &b));
            from_the_world_anew(&mut m, &a, &b);
            assert!(from_the_world(&m, &b));
            assert!(m.iter().zip(of(&b)).all(|(x, y)| (x - y).abs() < 2e-4 * y.abs().max(1.0)), "{m:?}");
        }
        assert!(!from_the_world(&[0.0; 16], &a) && !from_the_world(&[1.0; 16], &a));
    }

    #[test]
    fn another_shift_for_the_anti_aliasing() {
        let (a, b) = (camera_at([-206.4, 0.7, -98.6], 30.0, 5.0), camera_at([-206.3, 0.7, -98.4], 32.0, 4.0));
        let (was, by) = ([0.0003, -0.0002], [-0.0005, 0.0004]);
        // The picture's own, as a texture is read, and one that never had it.
        let own = |s: [f64; 2]| -> Whole { [[1.4, 0.0, s[0], 0.0], [0.0, 2.5, s[1], 0.0], [0.0, 0.0, 0.0, 0.1], [0.0, 0.0, 1.0, 0.0]] };
        let read = |s: [f64; 2]| -> Whole { [[0.7, 0.0, 0.5 + 0.5 * s[0], 0.0], [0.0, -1.25, 0.5 - 0.5 * s[1], 0.0], [0.0, 0.0, 0.0, 0.1], [0.0, 0.0, 1.0, 0.0]] };
        let f = |s: [f32; 2]| [s[0] as f64, s[1] as f64];
        let now = [was[0] + by[0], was[1] + by[1]];
        let of = |x: &Whole, c: &Rows| -> Vec<f32> { times(x, &turned_back(&whole(c))).iter().flatten().map(|x| *x as f32).collect() };
        for (x, y) in [(own(f(was)), own(f(now))), (read(f(was)), read(f(now))), (own([0.0; 2]), own([0.0; 2])), (read([0.0; 2]), read([0.0; 2]))] {
            let mut m = of(&x, &a);
            from_the_world_anew(&mut m, &a, &b);
            shift_rows(&mut m, was, by);
            assert!(m.iter().zip(of(&y, &b)).all(|(x, y)| (x - y).abs() < 3e-5 * y.abs().max(1.0)), "{m:?} {:?}", of(&y, &b));
        }
    }

    #[test]
    fn a_view_on_its_way_to_another_angle() {
        // Twice as far to the sides: a point at the picture's edge comes to half way.
        let mut b = block(&HERE, &HERE);
        let at = std::array::from_fn(|k| HERE[k][3] + HERE[k][0] * 7.0 + HERE[k][1] * 1.0 + HERE[k][2] * 10.0);
        let was = picture(&b[0xc0 / 4..], at);
        let mut rows: Vec<f32> = b[0xc0 / 4..0xc0 / 4 + 16].to_vec();
        // (As a texture is read: from 0 to 1.)
        let mut read: Vec<f32> = (0..16).map(|k| if k < 8 { 0.5 * rows[k] * if k < 4 { 1.0 } else { -1.0 } + 0.5 * rows[12 + k % 4] } else { rows[k] }).collect();
        let c = camera(&b).unwrap();
        zoom(&mut b, 2.0);
        turn(&mut b, &c.back, &c.before);
        zoom_rows(&mut rows, 2.0);
        zoom_rows(&mut read, 2.0);
        let (now, own, uv) = (picture(&b[0xc0 / 4..], at), picture(&rows, at), picture(&read, at));
        for k in 0..2 {
            assert!((now[k] - 0.5 * was[k]).abs() < 1e-3 && (own[k] - now[k]).abs() < 1e-3, "{was:?} {now:?} {own:?}");
            let read = if k == 0 { 0.5 + 0.5 * now[k] } else { 0.5 - 0.5 * now[k] };
            assert!((uv[k] - read).abs() < 1e-3, "{uv:?} {now:?}");
        }
        // And back from the picture into the world.
        let q = picture(&b[0x100 / 4..], now);
        assert!((0..3).all(|k| (q[k] - at[k]).abs() < 0.03), "{q:?} for {at:?}");
    }

    #[test]
    fn a_thing_goes_on_as_it_went() {
        let (b, n) = (camera_at([3.0, 1.0, 2.0], 10.0, 0.0), camera_at([3.1, 1.0, 2.2], 16.0, 0.0));
        let (half, whole) = (onward(&n, &b, 0.5).unwrap(), onward(&n, &b, 1.0).unwrap());
        let near = |a: &Rows, b: &Rows| a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| (x - y).abs() < 1e-4);
        assert!(near(&half, &camera_at([3.15, 1.0, 2.3], 19.0, 0.0)), "{half:?}");
        assert!(near(&whole, &camera_at([3.2, 1.0, 2.4], 22.0, 0.0)), "{whole:?}");
        // One twice as large in one direction keeps that.
        let wide = |m: &Rows| -> Rows { std::array::from_fn(|r| [2.0 * m[r][0], m[r][1], m[r][2], m[r][3]]) };
        assert!(near(&onward(&wide(&n), &wide(&b), 0.5).unwrap(), &wide(&half)));
        assert!(onward(&n, &n, 0.5).is_none() && onward(&n, &camera_at([30.0, 1.0, 2.0], 16.0, 0.0), 0.5).is_none());
    }

    #[test]
    fn a_skinned_mesh_names_both_its_corners() {
        // A part's own table: what it is made from first, then where it writes. (Four dwords each: address, size of one, how many.)
        let v = |a: u64, each: u32, n: u32| [a as u32, (a >> 32) as u32 | each << 16, n, 0x5204];
        let table = |now: u64, n: u32, first: u64, second: u64| {
            let none = [0u32; 4];
            [[n, 0, 0, 0], v(0x17_2300_0000, 4, n), v(0x17_2310_0000, 4, n), none, none, v(now, 12, n), if first == 0 { none } else { v(first, 4, n) }, v(second, 4, n)].concat()
        };
        // 818 corners: 9,816 bytes, up to 9,824; their directions 3,272, up to 3,280.
        let (a, d, b) = (0x17_1e2d_2ea0u64, 0x17_1e2d_5500u64, 0x17_1e2d_61d0u64);
        for (now, before) in [(a, b), (b, a)] {
            assert_eq!(skinned(&table(now, 818, 0, d), 13), Some((now, before, 818)));
            assert_eq!(skinned(&table(now, 818, 0, d), 12), None);
            // (Something else named where a second stream would be.)
            assert_eq!(skinned(&table(now, 818, 0x17_5804_da00, d), 13), Some((now, before, 818)));
        }
        assert_eq!(skinned(&table(a, 818, 0, d + 16), 13), None);
        // The player's head (the courtyard, 2026-12-23): two streams of directions between the corners.
        let (one, two) = (table(0x173dc30000, 5164, 0x173dc3f210, 0x173dc442c0), table(0x173dc49370, 5164, 0x173dc3f210, 0x173dc442c0));
        assert_eq!(skinned(&one, 81), Some((0x173dc30000, 0x173dc49370, 5164)));
        assert_eq!(skinned(&two, 81), Some((0x173dc49370, 0x173dc30000, 5164)));
    }

    #[test]
    fn half_way_between_two_cameras() {
        let (a, b) = (camera_at([10.0, 2.0, -5.0], 20.0, 5.0), camera_at([10.4, 2.0, -4.6], 26.0, 5.0));
        assert_eq!(between(&a, &a, 0.3).map(|r| r.map(|x| (x * 1e5).round())), a.map(|r| r.map(|x| (x * 1e5).round())));
        let m = between(&a, &b, 0.5);
        for c in 0..3 {
            let l: f32 = (0..3).map(|r| m[r][c] * m[r][c]).sum();
            let across: f32 = (0..3).map(|r| m[r][c] * m[r][(c + 1) % 3]).sum();
            assert!((l - 1.0).abs() < 1e-5 && across.abs() < 1e-5);
        }
        let ((d1, t1), (d2, t2)) = (apart(&a, &m), apart(&m, &b));
        assert!((d1 - d2).abs() < 1e-4 && (t1 - t2).abs() < 0.02 && (t1 - 3.0).abs() < 0.03, "{d1} {t1} {d2} {t2}");
    }

    #[test]
    fn fog_is_found_where_the_frame_lit_it() {
        let a: Rows = [[0.8, 0.0, 0.6, 210.0], [0.0, 1.0, 0.0, 14.0], [-0.6, 0.0, 0.8, -95.0]];
        let (s, c) = 0.05f32.sin_cos();
        let b: Rows = [[c, 0.0, s, 210.4], [0.0, 1.0, 0.0, 14.1], [-s, 0.0, c, -95.3]];
        let (ray, depth) = ([0.01, -0.01, -1.07, 0.6], [1.06, 0.8, -0.3]);
        // (The same camera: each place is itself.)
        let same = fog_seen(ray, depth, &a, &a, 1.0);
        for k in 0..12 {
            assert!((same[k] - [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0][k]).abs() < 1e-5, "{same:?}");
        }
        // A place in the world, as the picture has it and as the program finds it in the frame's view.
        let v = fog_seen(ray, depth, &a, &b, 1.1);
        assert!((v[12] - 0.011).abs() < 1e-6 && v[16] == 0.01 && v[20..] == depth);
        let here = [0.4f64, -0.2, 7.0];
        let world: [f64; 3] = std::array::from_fn(|r| (0..3).map(|k| b[r][k] as f64 * here[k]).sum::<f64>() + b[r][3] as f64);
        let there: [f64; 3] = std::array::from_fn(|r| (0..3).map(|k| v[4 * r + k] as f64 * here[k]).sum::<f64>() + v[4 * r + 3] as f64);
        let back: [f64; 3] = std::array::from_fn(|r| (0..3).map(|k| a[r][k] as f64 * there[k]).sum::<f64>() + a[r][3] as f64);
        assert!((0..3).all(|k| (world[k] - back[k]).abs() < 1e-3), "{world:?} {back:?}");
        let lit: Vec<&str> = REPEATS.iter().enumerate().filter(|(i, _)| lights_fog(*i)).map(|(_, r)| *r).collect();
        assert_eq!(lit, ["fogmedia", "fogmediacull", "fogscatter", "fogscatterclear"]);
    }

    #[test]
    fn fog_and_reflections_follow_the_camera() {
        let (a, b) = (camera_at([-206.0, 0.7, -98.0], 116.0, -5.0), camera_at([-205.6, 0.8, -97.7], 119.0, -4.0));
        // A volume 290 m away, 170 m wide, 2 m high; from the world into its own space.
        let own: Whole = [[0.0058, 0.0, 0.0013, 0.87], [0.0, 0.49, 0.0, 1.3], [-0.0013, 0.0, 0.0059, -1.43], [0.0, 0.0, 0.0, 1.0]];
        // (Back from it: the turned part by its cofactors.)
        let det = 0.0058 * 0.0059 + 0.0013 * 0.0013;
        let mut out: Whole = [[0.0059 / det, 0.0, -0.0013 / det, 0.0], [0.0, 1.0 / 0.49, 0.0, 0.0], [0.0013 / det, 0.0, 0.0058 / det, 0.0], [0.0, 0.0, 0.0, 1.0]];
        for r in 0..3 {
            out[r][3] = -(0..3).map(|k| out[r][k] * own[k][3]).sum::<f64>();
        }
        let record = |view: &Rows| {
            let mut b = vec![0f32; FOG_RECORD];
            let there = times(&turned_back(&whole(view)), &out);
            for k in 0..12 {
                (b[k], b[12 + k]) = (there[k / 4][k % 4] as f32, own[k / 4][k % 4] as f32);
            }
            b
        };
        let (mut one, two) = (record(&a), record(&b));
        assert!(fog(&one, &a) && fog(&two, &b) && !fog(&one, &b) && !fog(&[0.0; FOG_RECORD], &a));
        refog(&mut one, &a, &b);
        assert!(one.iter().zip(&two).all(|(x, y)| (x - y).abs() < 2e-3), "{one:?} {two:?}");
        // A box of reflections: from the world and from the view into its own space.
        let mut p = vec![0f32; PROBE];
        for k in 0..12 {
            p[32 + k] = [0.395f32, 0.0, 0.189, 100.29, 0.0, 0.437, 0.0, -0.667, -0.189, 0.0, 0.395, -0.14][k];
        }
        assert!(!probe(&p, &a));
        reprobe(&mut p, &a);
        assert!(probe(&p, &a) && !probe(&p, &b));
        reprobe(&mut p, &b);
        assert!(probe(&p, &b));
    }

    #[test]
    fn what_comes_again_by_name_and_size() {
        for n in ["fogscatter/cs_scatter_1a2b", "utility/cs_generatemips_00", "ssrraymarch/ssrraymarch", "sunshadowresolve/cs_resolvesunshadows_7"] {
            assert!(repeats(n).is_some(), "{n}");
        }
        for n in ["fogscatterother/cs", "utility/cs_other", "sunshadowresolve/cs_sunshadowquery", "particle-sort/bitonicsort", "exposure/cs_exposurecontrol", "bloom2"] {
            assert!(repeats(n).is_none(), "{n}");
        }
        for t in [(2560, 1440), (3840, 2160), (1280, 720), (640, 360), (320, 180), (214, 120), (160, 90), (80, 45)] {
            assert!(of_the_picture(t, (2560, 1440)), "{t:?}");
        }
        for t in [(1024, 1024), (1024, 512), (512, 512), (1920, 540), (256, 256), (4, 4)] {
            assert!(!of_the_picture(t, (2560, 1440)), "{t:?}");
        }
    }

    /// A block of a camera of our own: near 0.1, far 3000, 16:9.
    fn block(back: &Rows, before: &Rows) -> Vec<f32> {
        let mut b = vec![0f32; DWORDS];
        let (near, far) = (0.1f64, 3000f64);
        let (sx, sy) = (1.428f64, 1.428 * 16.0 / 9.0);
        let (z, k) = (-near / (far - near), near * far / (far - near));
        let p = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, z, k], [0.0, 0.0, 1.0, 0.0]];
        let q = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0 / k, -z / k]];
        for r in 0..4 {
            for c in 0..4 {
                b[4 * r + c] = p[r][c] as f32;
                b[16 + 4 * r + c] = q[r][c] as f32;
            }
        }
        (b[0x2a0 / 4], b[0x2a4 / 4], b[0x2a8 / 4], b[0x2ac / 4]) = (2560.0, 1440.0, 1.0 / 2560.0, 1.0 / 1440.0);
        (b[NEAR], b[NEAR + 1], b[NEAR + 2]) = (0.1, 3000.0, 2999.9);
        turn(&mut b, back, before);
        b
    }

    const HERE: Rows = [[-0.448_695, -0.077_268, 0.890_338, -206.37], [0.0, 0.996_255, 0.086_460, 0.73], [0.893_685, -0.038_794, 0.447_015, -98.62]];

    fn picture(m: &[f32], p: [f32; 3]) -> [f32; 3] {
        let v: [f32; 4] = std::array::from_fn(|r| (0..4).map(|c| m[4 * r + c] * if c < 3 { p[c] } else { 1.0 }).sum());
        [v[0] / v[3], v[1] / v[3], v[2] / v[3]]
    }

    #[test]
    fn a_block_says_what_its_camera_sees() {
        let was = moved(&HERE, [0.05, 0.0, -0.1], -1.5, 0.5);
        let b = block(&HERE, &was);
        let c = camera(&b).expect("a view's block");
        assert_eq!((c.back, c.before, c.size), (HERE, was, (2560.0, 1440.0)));
        // A point ten metres ahead lies in the picture's middle; one to the right is on its right.
        let at = |r: f32, u: f32, a: f32| std::array::from_fn(|k| HERE[k][3] + HERE[k][0] * r + HERE[k][1] * u + HERE[k][2] * a);
        let m = picture(&b[0xc0 / 4..], at(0.0, 0.0, 10.0));
        assert!(m[0].abs() < 1e-3 && m[1].abs() < 1e-3 && (m[2] - 0.01).abs() < 1e-3, "{m:?}");
        assert!(picture(&b[0xc0 / 4..], at(2.0, 0.0, 10.0))[0] > 0.2 && picture(&b[0xc0 / 4..], at(0.0, 2.0, 10.0))[1] > 0.4);
        // From the picture back into the world.
        let p = at(1.0, -0.5, 7.0);
        let m = picture(&b[0xc0 / 4..], p);
        let q = picture(&b[0x100 / 4..], m);
        assert!((0..3).all(|k| (q[k] - p[k]).abs() < 0.02), "{q:?} for {p:?}");
        // Where it was the frame before, straight and by way of this view.
        let straight = picture(&b[0x140 / 4..], p);
        let own: [f32; 3] = std::array::from_fn(|r| (0..4).map(|c| b[0x1e0 / 4 + 4 * r + c] * if c < 3 { p[c] } else { 1.0 }).sum());
        let across = picture(&b[0x180 / 4..], own);
        assert!((0..2).all(|k| (straight[k] - across[k]).abs() < 1e-3), "{straight:?} and {across:?}");
    }

    #[test]
    fn the_suns_shadows_stay_where_they_are() {
        let mut b = block(&HERE, &HERE);
        // The second map: metres of the world, halved, a corner of it at zero.
        for r in 0..3 {
            (b[0x750 / 4 + 5 * r], b[0x750 / 4 + 4 * r + 3]) = (0.5, 100.0 + r as f32);
        }
        b[0x78c / 4] = 1.0;
        let there = moved(&HERE, [0.4, 0.1, -0.2], 5.0, -2.0);
        turn(&mut b, &there, &HERE);
        let p = [-200.0f32, 3.0, -90.0];
        let through = |m: &[f32], p: [f32; 3]| -> [f32; 3] { std::array::from_fn(|r| (0..3).map(|c| m[4 * r + c] * p[c]).sum::<f32>() + m[4 * r + 3]) };
        let seen = through(&b[0x1e0 / 4..], p);
        let (a, c) = (through(&b[0x750 / 4..], p), through(&b[0x850 / 4..], seen));
        assert!((0..3).all(|k| (a[k] - c[k]).abs() < 1e-3) && b[0x88c / 4] == 1.0, "{a:?} and {c:?}");
    }

    /// A spot four metres ahead that shines to the right: for another camera it stands and shines where it did in the world.
    #[test]
    fn a_light_goes_with_the_view() {
        let (view, there) = (turned_back(&whole(&HERE)), moved(&HERE, [0.4, 0.1, -0.2], 5.0, -2.0));
        let world: [f32; 3] = std::array::from_fn(|k| HERE[k][3] + 4.0 * HERE[k][2]);
        let shines: [f32; 3] = std::array::from_fn(|k| HERE[k][0]);
        let seen = |v: &Whole, p: [f32; 3], w: f64| -> [f32; 3] { std::array::from_fn(|r| ((0..3).map(|k| v[r][k] * p[k] as f64).sum::<f64>() + v[r][3] * w) as f32) };
        let mut b = vec![0f32; LIGHT];
        b[0] = f32::from_bits(4);
        b[24..27].copy_from_slice(&seen(&view, world, 1.0));
        b[20..23].copy_from_slice(&seen(&view, shines, 0.0));
        b[32..35].copy_from_slice(&world);
        // Its volume begins where it stands; its own space has it in the middle, whatever the view.
        for r in 0..3 {
            (b[8 + 5 * r], b[11 + 4 * r], b[40 + 5 * r], b[43 + 4 * r]) = (1.0, b[24 + r], 1.0, -b[24 + r]);
        }
        b[55] = 1.0;
        let parts = Parts { place: true, own: true };
        assert_eq!((light(&b, &HERE), light(&b, &there)), (Some(parts), None));
        relight(&mut b, parts, &HERE, &there);
        assert_eq!(light(&b, &there), Some(parts));
        let view = turned_back(&whole(&there));
        let near = |a: &[f32], b: [f32; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-3);
        assert!(near(&b[20..23], seen(&view, shines, 0.0)) && near(&[b[11], b[15], b[19]], [b[24], b[25], b[26]]));
        let own: [f32; 3] = std::array::from_fn(|r| (0..3).map(|c| b[40 + 4 * r + c] * b[24 + c]).sum::<f32>() + b[43 + 4 * r]);
        assert!(near(&own, [0.0; 3]), "{own:?}");
    }

    #[test]
    fn a_camera_moves_and_turns() {
        let to = moved(&HERE, [0.0, 0.0, 0.0], 10.0, 0.0);
        let b = block(&to, &HERE);
        // What was in the middle is on the left after a turn to the right.
        let ahead = std::array::from_fn(|k| HERE[k][3] + HERE[k][2] * 10.0);
        let m = picture(&b[0xc0 / 4..], ahead);
        assert!(m[0] < -0.2 && m[1].abs() < 0.02, "{m:?}");
        let up = block(&moved(&HERE, [0.0; 3], 0.0, 10.0), &HERE);
        assert!(picture(&up[0xc0 / 4..], ahead)[1] < -0.3);
        let on = moved(&HERE, [0.0, 0.0, 2.0], 0.0, 0.0);
        assert!((0..3).all(|k| (on[k][3] - (HERE[k][3] + 2.0 * HERE[k][2])).abs() < 1e-4));
        assert!(camera(&vec![0.0; DWORDS]).is_none());
    }
}
