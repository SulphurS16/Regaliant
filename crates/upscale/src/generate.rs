//! Generated pictures (the owner, 2026-12-24: frame generation as an option for players): between two finished pictures, by NVIDIA's DLSS Frame Generation or AMD's FSR,
//! out of the pictures themselves, how far everything in them is away and where it was in the picture before.
//!
//! Both are asked for the picture alone. Whoever uses this shows it, and the finished one after it, at their moments: neither maker's library gets the window, a queue or
//! a thread of its own, so nothing here depends on the window's system, and a generator can be made, exchanged and let go while the game runs.
//!
//! NVIDIA's goes through the driver's NGX (`dlss.rs`), as its public headers describe it (`nvsdk_ngx_helpers_dlssg_vk.h` of the DLSS SDK 310.9.16, interface facts only): RTX 40
//! and later, up to three pictures on RTX 50. AMD's through the FidelityFX API (`fsr.rs`; its MIT-licensed headers): one picture, on any card.

use crate::Img;
use ash::vk;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Maker {
    Dlss,
    Fsr,
}

impl Maker {
    pub fn name(self) -> &'static str {
        match self {
            Maker::Dlss => "NVIDIA DLSS Frame Generation",
            Maker::Fsr => "AMD FSR Frame Generation",
        }
    }
}

/// What a generator is made for: the finished pictures' size, format and terms, the largest size the scene is drawn at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Key {
    pub size: (u32, u32),
    pub format: vk::Format,
    pub hdr: bool,
    pub render: (u32, u32),
}

/// The camera a picture was drawn with: its projection without the anti-aliasing's shift (rows, a row vector times it, the depth 1 near and 0 far), where it stands, its axes.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub proj: M4,
    pub pos: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub fwd: [f32; 3],
    pub near: f32,
    pub far: f32,
    /// Radians, from the lower to the upper edge.
    pub fov_y: f32,
}

/// A finished picture; its images in the general layout.
pub struct Given<'a> {
    /// As it is shown, the interface on it.
    pub picture: &'a Img,
    /// The same without the interface, and how much of each point the interface covers (one channel, 0 to 1): both as large as the picture.
    pub bare: Option<&'a Img>,
    pub covered: Option<&'a Img>,
    /// The scene's depth (R32F, 1 near and 0 far), and where each point was in the picture given before, in points of the scene's from where it is now (times `scale`).
    pub depth: &'a Img,
    pub motion: &'a Img,
    pub scale: (f32, f32),
    /// The scene's size in them.
    pub render: (u32, u32),
    pub jitter: (f32, f32),
    pub camera: Camera,
    /// The camera of the picture given before; None: there is none, or it says nothing about this one.
    pub before: Option<Camera>,
    /// Milliseconds since it.
    pub dt_ms: f32,
    /// The picture's number: one more each time.
    pub number: u64,
}

pub trait Generator: Send {
    /// So many pictures it makes between two at most.
    fn most(&self) -> u32;
    /// Records what makes the pictures `to`, evenly between the picture given before and this one. (`Given::before` None: nothing useful comes of it, but the next ones can go on.)
    fn generate(&mut self, cb: vk::CommandBuffer, g: &Given, to: &[Img]) -> Result<(), String>;
}

/// Whether `m` can run here, as far as can be told before it is made.
pub fn available(m: Maker) -> Result<(), String> {
    match m {
        Maker::Dlss => crate::dlss::generates(),
        Maker::Fsr => crate::fsr::generates(),
    }
}

/// It may take a while: for a thread of its own.
pub fn make(m: Maker, k: Key) -> Result<Box<dyn Generator>, String> {
    match m {
        Maker::Dlss => Ok(Box::new(crate::dlss::Between::new(k)?)),
        Maker::Fsr => Ok(Box::new(crate::fsr::Between::new(k)?)),
    }
}

// ---------------------------------------------------------------------------
// The matrices (from this port's released renderer, `native::upscale::dlss`)

pub type M4 = [[f32; 4]; 4];
pub(crate) const IDENTITY: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
type D4 = [[f64; 4]; 4];

fn mul(a: &D4, b: &D4) -> D4 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..4).map(|k| a[i][k] * b[k][j]).sum()))
}

/// None: it has none.
fn inverse(m: &D4) -> Option<D4> {
    let mut a = [[0.0f64; 8]; 4];
    for i in 0..4 {
        a[i][..4].copy_from_slice(&m[i]);
        a[i][4 + i] = 1.0;
    }
    for c in 0..4 {
        let p = (c..4).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))?;
        if a[p][c].abs() < 1e-14 {
            return None;
        }
        a.swap(c, p);
        let d = a[c][c];
        a[c].iter_mut().for_each(|x| *x /= d);
        for r in 0..4 {
            let f = a[r][c];
            if r != c && f != 0.0 {
                let row = a[c];
                a[r].iter_mut().zip(row).for_each(|(x, y)| *x -= f * y);
            }
        }
    }
    Some(std::array::from_fn(|i| std::array::from_fn(|j| a[i][4 + j])))
}

/// What both makers want to know of two cameras.
pub(crate) struct Ways {
    pub to_clip: M4,
    pub from_clip: M4,
    /// From a point of this picture (what the camera puts in clip space) to the same place in the one before, and back.
    pub to_before: M4,
    pub from_before: M4,
}

impl Ways {
    pub fn of(now: &Camera, before: Option<&Camera>) -> Ways {
        let wide = |m: &M4| -> D4 { m.map(|r| r.map(f64::from)) };
        let few = |m: &D4| -> M4 { m.map(|r| r.map(|x| x as f32)) };
        // (From a place that is near to both: the world's far corners would cost the last digits.)
        let view = |c: &Camera| -> D4 {
            let p: [f64; 3] = std::array::from_fn(|k| c.pos[k] as f64 - now.pos[k] as f64);
            let axes = [c.right, c.up, c.fwd].map(|a| a.map(f64::from));
            let mut m = [[0.0; 4]; 4];
            for (k, row) in m.iter_mut().take(3).enumerate() {
                *row = [axes[0][k], axes[1][k], axes[2][k], 0.0];
            }
            m[3] = [-dot(&axes[0], &p), -dot(&axes[1], &p), -dot(&axes[2], &p), 1.0];
            m
        };
        let whole = |c: &Camera| mul(&view(c), &wide(&c.proj));
        let (a, b) = (whole(now), before.map(whole));
        let to = inverse(&a).zip(b).map(|(i, b)| mul(&i, &b));
        Ways {
            to_clip: now.proj,
            from_clip: inverse(&wide(&now.proj)).map_or(IDENTITY, |m| few(&m)),
            to_before: to.as_ref().map_or(IDENTITY, few),
            from_before: to.as_ref().and_then(inverse).map_or(IDENTITY, |m| few(&m)),
        }
    }
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (0..3).map(|k| a[k] * b[k]).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At a height of 5, `turn` radians to the right, `on` metres along the first axis.
    fn camera(turn: f32, on: f32) -> Camera {
        let (s, c) = turn.sin_cos();
        let (near, far) = (0.1f32, 3000.0f32);
        let (a, b) = (-near / (far - near), near * far / (far - near));
        Camera { proj: [[1.4, 0.0, 0.0, 0.0], [0.0, 2.5, 0.0, 0.0], [0.0, 0.0, a, 1.0], [0.0, 0.0, b, 0.0]], pos: [9000.0 + on, 5.0, -4000.0], right: [c, 0.0, -s], up: [0.0, 1.0, 0.0], fwd: [s, 0.0, c], near, far, fov_y: 0.76 }
    }

    fn times(v: [f64; 4], m: &M4) -> [f64; 4] {
        std::array::from_fn(|j| (0..4).map(|k| v[k] * m[k][j] as f64).sum())
    }

    /// A place in the world as the camera puts it into the picture.
    fn seen(c: &Camera, p: [f64; 3]) -> [f64; 4] {
        let d: [f64; 3] = std::array::from_fn(|k| p[k] - c.pos[k] as f64);
        let axes = [c.right, c.up, c.fwd].map(|a| a.map(f64::from));
        times([dot(&axes[0], &d), dot(&axes[1], &d), dot(&axes[2], &d), 1.0], &c.proj)
    }

    #[test]
    fn a_place_is_found_in_the_picture_before() {
        let (now, before) = (camera(0.30, 0.0), camera(0.25, -0.2));
        let w = Ways::of(&now, Some(&before));
        let place = [9010.0, 6.0, -3980.0];
        let (a, b) = (seen(&now, place), seen(&before, place));
        let flat = |v: [f64; 4]| [v[0] / v[3], v[1] / v[3], v[2] / v[3]];
        let near = |x: [f64; 3], y: [f64; 3]| (0..3).all(|k| (x[k] - y[k]).abs() < 1e-3);
        assert!(near(flat(times(a, &w.to_before)), flat(b)), "{:?} {:?}", flat(times(a, &w.to_before)), flat(b));
        assert!(near(flat(times(b, &w.from_before)), flat(a)));
        // The depth: 1 at the near plane, 0 at the far one. And back from the picture.
        let v = times(times([1.0, 2.0, 30.0, 1.0], &w.to_clip), &w.from_clip);
        assert!((v[2] / v[3] - 30.0).abs() < 1e-2 && (v[0] / v[3] - 1.0).abs() < 1e-3);
        // A camera that stands, and none before.
        let same = Ways::of(&now, Some(&now)).to_before;
        assert!((0..4).all(|i| (0..4).all(|j| (same[i][j] - IDENTITY[i][j]).abs() < 1e-4)));
        assert_eq!(Ways::of(&now, None).to_before, IDENTITY);
    }
}
