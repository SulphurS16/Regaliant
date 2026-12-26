//! Pictures of four bytes a texel packed to a quarter of that (BC7), for cards with little memory (`Images::packs`): the interface's own sheets come uncompressed, five of 4096x4096, 320 MiB.
//!
//! Every block of 4x4 texels in the format's sixth mode: a line through the block's colours and opacities, its two ends in 8 bits (seven, and one all four channels of an end share), each texel at one of 16
//! places on it. What has one colour, or two and what lies between them, comes out all but the same, and that is what sprites with soft edges are made of. The interface's sheets differ by 0.2 to 0.4 of 255 on
//! the mean after it (docs/native/AGC.md section 41).

/// How far along the line each place is, of 64.
const PLACES: [i32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

/// `px`, rows of `width` texels of red, green, blue and opacity, as rows of blocks. (On several threads: a sheet has a million of them.)
pub fn packed(px: &[u8], width: usize, height: usize) -> Vec<u8> {
    let (across, down) = (width.div_ceil(4), height.div_ceil(4));
    assert!(px.len() >= width * height * 4 && width > 0);
    let mut out = vec![0u8; across * down * 16];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
    let rows = down.div_ceil(threads).max(32);
    std::thread::scope(|s| {
        for (k, part) in out.chunks_mut(rows * across * 16).enumerate() {
            let mut go = move || {
                for (j, line) in part.chunks_mut(across * 16).enumerate() {
                    let y = (k * rows + j) * 4;
                    for (x, b) in line.chunks_mut(16).enumerate() {
                        // (Past the edge the last texels again.)
                        let texel = |i: usize| {
                            let at = ((y + i / 4).min(height - 1) * width + (x * 4 + i % 4).min(width - 1)) * 4;
                            [px[at], px[at + 1], px[at + 2], px[at + 3]]
                        };
                        b.copy_from_slice(&block(&std::array::from_fn(texel)));
                    }
                }
            };
            if down <= 32 { go() } else { drop(s.spawn(go)) }
        }
    });
    out
}

/// An end of the line: seven bits a channel and the one they share.
type End = ([i32; 4], i32);

fn value(e: &End, c: usize) -> i32 {
    e.0[c] * 2 + e.1
}

/// The end nearest to `e` with that shared bit.
fn end(e: [f32; 4], bit: i32) -> End {
    (e.map(|v| ((v - bit as f32) * 0.5 + 0.5).floor().clamp(0.0, 127.0) as i32), bit)
}

/// The nearest end. Opacity that is whole or none stays so.
fn nearest(e: [f32; 4]) -> End {
    let off = |x: &End| (0..4).map(|c| (value(x, c) as f32 - e[c]).powi(2)).sum::<f32>();
    let (a, b) = (end(e, 0), end(e, 1));
    match e[3] {
        v if v >= 254.5 => b,
        v if v <= 0.5 => a,
        _ if off(&a) <= off(&b) => a,
        _ => b,
    }
}

/// Each texel's place on the line, and how far off all of them are, squared.
fn places(t: &[[f32; 4]; 16], a: &End, b: &End) -> ([u8; 16], f32) {
    let from: [f32; 4] = std::array::from_fn(|c| value(a, c) as f32);
    let way: [f32; 4] = std::array::from_fn(|c| (value(b, c) - value(a, c)) as f32);
    let long: f32 = way.iter().map(|v| v * v).sum();
    let (mut l, mut off) = ([0u8; 16], 0.0);
    for (p, at) in t.iter().zip(&mut l) {
        let along: f32 = (0..4).map(|c| (p[c] - from[c]) * way[c]).sum();
        let k = if long > 0.0 { (along / long * 15.0 + 0.5).clamp(0.0, 15.0) as usize } else { 0 };
        *at = k as u8;
        let f = PLACES[k] as f32 / 64.0;
        off += (0..4).map(|c| (from[c] + way[c] * f - p[c]).powi(2)).sum::<f32>();
    }
    (l, off)
}

fn block(texels: &[[u8; 4]; 16]) -> [u8; 16] {
    if texels.iter().all(|t| *t == texels[0]) {
        // (One colour: between two ends with the opacity's own last bit every value there is comes out as it is, but for 0 and 255 with the other one.)
        let c = texels[0];
        let bit = (c[3] & 1) as i32;
        let near = |over: i32| (c.map(|v| (if (v & 1) as i32 == bit { v as i32 } else { (v as i32 + over).clamp(bit, 254 + bit) } - bit) / 2), bit);
        return written(&near(-1), &near(1), &[7; 16]);
    }
    let t: [[f32; 4]; 16] = texels.map(|p| p.map(|v| v as f32));
    let mean: [f32; 4] = std::array::from_fn(|c| t.iter().map(|p| p[c]).sum::<f32>() / 16.0);
    // The way most of them lie along: the largest spread's, turned towards it a few times.
    let mut spread = [[0f32; 4]; 4];
    for p in &t {
        let d: [f32; 4] = std::array::from_fn(|c| p[c] - mean[c]);
        for (row, x) in spread.iter_mut().zip(d) {
            (0..4).for_each(|k| row[k] += x * d[k]);
        }
    }
    let widest = (0..4).max_by(|a, b| spread[*a][*a].total_cmp(&spread[*b][*b])).unwrap_or(0);
    let mut way = spread[widest];
    for _ in 0..4 {
        let n: [f32; 4] = std::array::from_fn(|r| (0..4).map(|c| spread[r][c] * way[c]).sum());
        let m = n.iter().fold(0f32, |m, v| m.max(v.abs()));
        if m <= 0.0 {
            break;
        }
        way = n.map(|v| v / m);
    }
    let long: f32 = way.iter().map(|v| v * v).sum::<f32>().max(1e-9);
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for p in &t {
        let k = (0..4).map(|c| (p[c] - mean[c]) * way[c]).sum::<f32>() / long;
        (lo, hi) = (lo.min(k), hi.max(k));
    }
    let on = |k: f32| -> [f32; 4] { std::array::from_fn(|c| (mean[c] + way[c] * k).clamp(0.0, 255.0)) };
    let mut ends = (nearest(on(lo)), nearest(on(hi)));
    let (mut at, mut off) = places(&t, &ends.0, &ends.1);
    // The ends that suit these places best, twice.
    for _ in 0..2 {
        let (mut aa, mut ab, mut bb, mut x, mut y) = (0f32, 0f32, 0f32, [0f32; 4], [0f32; 4]);
        for (p, k) in t.iter().zip(at) {
            let f = PLACES[k as usize] as f32 / 64.0;
            (aa, ab, bb) = (aa + (1.0 - f) * (1.0 - f), ab + f * (1.0 - f), bb + f * f);
            (0..4).for_each(|c| (x[c], y[c]) = (x[c] + (1.0 - f) * p[c], y[c] + f * p[c]));
        }
        let det = aa * bb - ab * ab;
        if det.abs() < 1e-4 || off == 0.0 {
            break;
        }
        let of = |f: &dyn Fn(usize) -> f32| -> [f32; 4] { std::array::from_fn(|c| (f(c) / det).clamp(0.0, 255.0)) };
        let new = (nearest(of(&|c| x[c] * bb - y[c] * ab)), nearest(of(&|c| y[c] * aa - x[c] * ab)));
        let (l, o) = places(&t, &new.0, &new.1);
        if o >= off {
            break;
        }
        (ends, at, off) = (new, l, o);
    }
    written(&ends.0, &ends.1, &at)
}

/// The block's 16 bytes. (The first texel's place has three bits: its highest is 0, and the ends change sides where it isn't.)
fn written(a: &End, b: &End, at: &[u8; 16]) -> [u8; 16] {
    let turned = at[0] >= 8;
    let (a, b) = if turned { (b, a) } else { (a, b) };
    let (mut bits, mut n) = (1u128 << 6, 7);
    let mut put = |v: i32, k: u32| {
        bits |= (v as u128) << n;
        n += k;
    };
    for c in 0..4 {
        put(a.0[c], 7);
        put(b.0[c], 7);
    }
    put(a.1, 1);
    put(b.1, 1);
    for (i, k) in at.iter().enumerate() {
        put(if turned { 15 - *k as i32 } else { *k as i32 }, if i == 0 { 3 } else { 4 });
    }
    bits.to_le_bytes()
}

/// `packed`'s blocks as texels again: for tests, and to see how far off they are.
pub fn unpacked(blocks: &[u8], width: usize, height: usize) -> Vec<u8> {
    let across = width.div_ceil(4);
    let mut out = vec![0u8; width * height * 4];
    for (i, b) in blocks.chunks_exact(16).enumerate() {
        let bits = u128::from_le_bytes(b.try_into().unwrap());
        let get = |at: u32, k: u32| (bits >> at) as i32 & ((1 << k) - 1);
        assert_eq!(get(0, 7), 1 << 6, "not a block of the sixth mode");
        let ends = [0, 1].map(|e| -> [i32; 4] { std::array::from_fn(|c| get(7 + 14 * c as u32 + 7 * e, 7) * 2 + get(63 + e, 1)) });
        for k in 0..16usize {
            let f = PLACES[if k == 0 { get(65, 3) } else { get(64 + 4 * k as u32, 4) } as usize];
            let (x, y) = (i % across * 4 + k % 4, i / across * 4 + k / 4);
            if x < width && y < height {
                (0..4).for_each(|c| out[(y * width + x) * 4 + c] = (((64 - f) * ends[0][c] + f * ends[1][c] + 32) >> 6) as u8);
            }
        }
    }
    out
}

/// How far `b` is from `a`: on the mean of all channels, and the most.
pub fn off(a: &[u8], b: &[u8]) -> (f64, u8) {
    let l = || a.iter().zip(b).map(|(x, y)| x.abs_diff(*y));
    (l().map(|d| d as f64).sum::<f64>() / a.len().max(1) as f64, l().max().unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn there_and_back(px: &[u8], w: usize, h: usize) -> (f64, u8) {
        let p = packed(px, w, h);
        assert_eq!(p.len(), w.div_ceil(4) * h.div_ceil(4) * 16);
        off(px, &unpacked(&p, w, h))
    }

    /// Every colour by itself, whole and see-through: as it was, or one off at the ends of the range.
    #[test]
    fn one_colour_stays_as_it_is() {
        for a in [0u8, 1, 127, 128, 254, 255] {
            for v in 0..=255u8 {
                let px: Vec<u8> = [v, 255 - v, v / 2, a].repeat(16);
                let b = unpacked(&packed(&px, 4, 4), 4, 4);
                assert!(b.chunks(4).all(|p| p[3] == a), "opacity {a} with {v}");
                let (_, most) = off(&px, &b);
                assert!(most == 0 || most == 1 && [v, 255 - v, v / 2].iter().any(|c| matches!(c, 0 | 255)), "{v} {a}: {most}");
            }
        }
    }

    /// A round white sprite with a soft edge and a coloured one on a dark ground, at a size that is no whole number of blocks.
    #[test]
    fn sprites_come_out_the_same_to_the_eye() {
        let (w, h) = (130usize, 71usize);
        let round = |inside: [f32; 4], outside: [f32; 4]| -> Vec<u8> {
            (0..w * h)
                .flat_map(|i| {
                    let d = ((i % w) as f32 - 60.0).hypot((i / w) as f32 - 34.0);
                    let k = ((30.0 - d) / 2.0).clamp(0.0, 1.0);
                    std::array::from_fn::<u8, 4, _>(|c| (outside[c] + (inside[c] - outside[c]) * k).round() as u8)
                })
                .collect()
        };
        for (px, name) in [(round([255.0; 4], [255.0, 255.0, 255.0, 0.0]), "white"), (round([200.0, 30.0, 20.0, 255.0], [12.0, 14.0, 20.0, 255.0]), "red")] {
            let (mean, most) = there_and_back(&px, w, h);
            assert!(mean < 0.6 && most <= 9, "{name}: {mean} {most}");
        }
    }

    /// Any texels at all, three colours in a block among them: never worse than a line can be.
    #[test]
    fn noise_stays_near() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x >> 32
        };
        let px: Vec<u8> = (0..64 * 64 * 4).map(|_| 96 + (next() % 24) as u8).collect();
        let (mean, most) = there_and_back(&px, 64, 64);
        assert!(mean < 6.0 && most < 24, "{mean} {most}");
    }
}
