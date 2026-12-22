//! The flipped picture of the full-native renderer: the display buffer's image (the texture the
//! engine made at the buffer's memory, `textures`), read back for the shots the control channel and
//! the scripts ask for (`hle::libs::videoout::maybe_screenshot`). (Shown in the window comes next.)

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Shots written, refused.
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Reads level 0 of the image at the display buffer `addr` after the work submitted before, and
/// writes it as a PNG to `path` (cropped to `crop`, halved) on a thread of its own. With
/// `DS_RENDER_SHOOT=<hex>+<hex>` (diagnosis) the images at those addresses too, beside it.
pub fn shot(addr: u64, path: PathBuf, crop: Option<(u32, u32, u32, u32)>, half: bool, flip: u64) {
    if let Ok(v) = std::env::var("DS_RENDER_SHOOT") {
        for a in v.split(['+', ' ']).filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()) {
            let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            one(a, path.with_file_name(format!("{name}-{a:x}.png")), None, false, flip);
        }
    }
    one(addr, path, crop, half, flip);
}

fn one(addr: u64, path: PathBuf, crop: Option<(u32, u32, u32, u32)>, half: bool, flip: u64) {
    match read(addr) {
        Ok((raw, format, w, h)) => {
            let write = move || {
                let r = crate::gpu::images::to_rgba8(format, &raw).ok_or_else(|| format!("no RGBA8 conversion for {format:?}")).and_then(|rgba| {
                    let (rgba, w, h) = match crop {
                        Some(c) => crate::hle::libs::videoout::crop_rgba(&rgba, w, h, c),
                        None => (rgba, w, h),
                    };
                    let (rgba, w, h) = if half { crate::hle::libs::videoout::half_rgba(&rgba, w, h) } else { (rgba, w, h) };
                    std::fs::write(&path, crate::gpu::png::encode(w, h, &rgba)).map_err(|e| e.to_string())
                });
                match r {
                    Ok(()) => {
                        COUNTS[0].fetch_add(1, Relaxed);
                        crate::info!("screenshot of flip {flip} (buffer {addr:#x}, the new renderer's image): {}", path.display());
                    }
                    Err(e) => {
                        COUNTS[1].fetch_add(1, Relaxed);
                        crate::warn!("screenshot of flip {flip} (buffer {addr:#x}) unavailable: {e}");
                    }
                }
            };
            if let Err(e) = std::thread::Builder::new().name("shot-write".into()).spawn(write) {
                crate::warn!("screenshot of flip {flip}: no writer thread ({e})");
            }
        }
        Err(e) => {
            COUNTS[1].fetch_add(1, Relaxed);
            crate::warn!("screenshot of flip {flip} (buffer {addr:#x}) unavailable: {e}");
        }
    }
}

/// Level 0, slice 0 of the image at `addr`, read back: its bytes, format, size.
fn read(addr: u64) -> Result<(Vec<u8>, ash::vk::Format, u32, u32), String> {
    use gpulayer::{Access, Region};
    let gpu = super::gpu().ok_or("no device")?;
    // (Every image the engine made at the buffer, said at the first shot: targets share memory.)
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        if let Some(im) = super::images() {
            let l: Vec<String> = im.all_at(addr).iter().map(|t| format!("number {} {}x{} format {} {:?}{}", t.first, t.t.width, t.t.height, t.t.format, t.kind, if t.target { " target" } else { "" })).collect();
            crate::info!("render: shots: the images at the display buffer {addr:#x}, the newest first: {}", l.join("; "));
        }
    });
    let tex = super::images().and_then(|im| im.at(addr)).ok_or("the engine made no texture at the buffer")?;
    let (w, h) = (tex.t.width, tex.t.height);
    let format = tex.image.raw().1;
    let bpp = crate::gpu::images::texel_bytes(format).max(1) as u64;
    let bytes = w as u64 * h as u64 * bpp;
    let back = gpu.readback_buffer(bytes)?;
    let mut c = gpu.commands()?;
    c.image(&tex.image, Access::Work, Access::CopyFrom);
    c.barriers();
    c.copy_from_image(&tex.image, &Region { mip: 0, layer: 0, layers: 1, offset: [0, 0, 0], size: [w, h, 1] }, &back, 0, false);
    c.image(&tex.image, Access::CopyFrom, Access::Work);
    let n = gpu.submit(vec![c.finish()], &[], None)?;
    if !gpu.wait(n) {
        return Err("the card stopped answering".into());
    }
    let mut raw = vec![0u8; bytes as usize];
    // SAFETY: the readback buffer, mapped, the card done with it.
    unsafe { std::ptr::copy_nonoverlapping(back.ptr(), raw.as_mut_ptr(), raw.len()) };
    Ok((raw, format, w, h))
}

pub fn status() -> String {
    format!("    render: shots: {} written, {} unavailable\n", COUNTS[0].load(Relaxed), COUNTS[1].load(Relaxed))
}
