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

/// The view's block, in dwords.
pub const DWORDS: usize = 796;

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

/// Whether the work of the program with this name (`<folder>/<function>...`) comes again.
pub fn repeats(name: &str) -> bool {
    let (folder, function) = name.split_once('/').unwrap_or((name, ""));
    REPEATS.iter().any(|r| match r.split_once('/') {
        Some((f, begins)) => f == folder && function.starts_with(begins),
        None => *r == folder,
    })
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

    #[test]
    fn what_comes_again_by_name_and_size() {
        for n in ["fogscatter/cs_scatter_1a2b", "utility/cs_generatemips_00", "ssrraymarch/ssrraymarch", "sunshadowresolve/cs_resolvesunshadows_7"] {
            assert!(repeats(n), "{n}");
        }
        for n in ["fogscatterother/cs", "utility/cs_other", "sunshadowresolve/cs_sunshadowquery", "particle-sort/bitonicsort", "exposure/cs_exposurecontrol", "bloom2"] {
            assert!(!repeats(n), "{n}");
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
