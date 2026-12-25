//! The port's picture for the launcher's window where the system doesn't take it from the program file by itself (Windows does), and pictures as PNG files, for tests.

/// Red, green, blue, alpha a pixel, 64 wide and high, from the programs' own icon file. (Its pictures of that size are kept from the bottom up, blue first.)
#[cfg(any(test, not(windows)))]
pub fn picture() -> Option<(Vec<u8>, u32)> {
    const ICO: &[u8] = include_bytes!("../../../assets/regaliant.ico");
    const N: usize = 64;
    let word = |at: usize| Some(u32::from_le_bytes(ICO.get(at..at + 4)?.try_into().ok()?) as usize);
    let entry = (0..ICO[4] as usize).map(|i| 6 + 16 * i).find(|e| ICO.get(*e) == Some(&(N as u8)))?;
    let at = word(entry + 12)?;
    let px = ICO.get(at + word(at)?..)?.get(..N * N * 4)?;
    Some((px.chunks(N * 4).rev().flat_map(|row| row.chunks(4).flat_map(|p| [p[2], p[1], p[0], p[3]])).collect(), N as u32))
}

/// A picture `w` wide as a PNG file.
pub fn png(w: usize, px: &[u8]) -> Vec<u8> {
    let mut rows = Vec::with_capacity(px.len() + px.len() / w / 4);
    for r in px.chunks(w * 4) {
        rows.push(0);
        rows.extend_from_slice(r);
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut part = |kind: &[u8; 4], d: &[u8]| {
        out.extend((d.len() as u32).to_be_bytes());
        let from = out.len();
        out.extend_from_slice(kind);
        out.extend_from_slice(d);
        let sum = crate::zip::crc32(&out[from..]);
        out.extend(sum.to_be_bytes());
    };
    let head = [&(w as u32).to_be_bytes()[..], &((px.len() / w / 4) as u32).to_be_bytes(), &[8, 6, 0, 0, 0]].concat();
    part(b"IHDR", &head);
    part(b"IDAT", &miniz_oxide::deflate::compress_to_vec_zlib(&rows, 6));
    part(b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_icon_has_the_windows_size() {
        let (px, n) = super::picture().unwrap();
        assert_eq!((px.len(), n), (64 * 64 * 4, 64));
        // (Something in the middle, nothing or little in the corner.)
        assert!(px[(32 * 64 + 32) * 4 + 3] > 200);
        assert!(super::png(64, &px).len() > 500);
    }
}
