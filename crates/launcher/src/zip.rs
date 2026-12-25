//! Reading a zip (stored and deflated entries, no zip64, no encryption: what the package script makes).

pub struct Entry {
    pub name: String,
    flags: u16,
    method: u16,
    crc: u32,
    csize: u64,
    size: u64,
    offset: u64,
}

fn u16at(b: &[u8], o: usize) -> Option<u16> {
    b.get(o..o + 2).map(|s| u16::from_le_bytes([s[0], s[1]]))
}

fn u32at(b: &[u8], o: usize) -> Option<u32> {
    b.get(o..o + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// The central directory's entries.
pub fn entries(z: &[u8]) -> Result<Vec<Entry>, String> {
    const DAMAGED: &str = "the download is not a whole zip file";
    if z.len() < 22 {
        return Err(DAMAGED.into());
    }
    let lo = z.len().saturating_sub(22 + 0xffff);
    let eocd = (lo..=z.len() - 22).rev().find(|&i| u32at(z, i) == Some(0x0605_4b50)).ok_or(DAMAGED)?;
    let count = u16at(z, eocd + 10).ok_or(DAMAGED)? as usize;
    let off = u32at(z, eocd + 16).ok_or(DAMAGED)?;
    if count == 0xffff || off == u32::MAX {
        return Err("the download is a zip this launcher cannot read".into());
    }
    let mut v = Vec::with_capacity(count);
    let mut p = off as usize;
    for _ in 0..count {
        if u32at(z, p) != Some(0x0201_4b50) {
            return Err(DAMAGED.into());
        }
        let f = |o: usize| u16at(z, p + o).ok_or(DAMAGED);
        let g = |o: usize| u32at(z, p + o).ok_or(DAMAGED);
        let (nlen, elen, clen) = (f(28)? as usize, f(30)? as usize, f(32)? as usize);
        let name = z.get(p + 46..p + 46 + nlen).ok_or(DAMAGED)?;
        if !name.is_ascii() {
            return Err("the download holds a file name this launcher cannot read".into());
        }
        v.push(Entry { name: String::from_utf8_lossy(name).into_owned(), flags: f(8)?, method: f(10)?, crc: g(16)?, csize: g(20)? as u64, size: g(24)? as u64, offset: g(42)? as u64 });
        p += 46 + nlen + elen + clen;
    }
    Ok(v)
}

/// An entry's contents, their length and CRC-32 checked.
pub fn read(z: &[u8], e: &Entry) -> Result<Vec<u8>, String> {
    let damaged = || format!("{} in the download is damaged", e.name);
    if e.flags & 1 != 0 {
        return Err(format!("{} in the download is encrypted", e.name));
    }
    let o = e.offset as usize;
    if u32at(z, o) != Some(0x0403_4b50) {
        return Err(damaged());
    }
    let start = o + 30 + u16at(z, o + 26).ok_or_else(damaged)? as usize + u16at(z, o + 28).ok_or_else(damaged)? as usize;
    let data = z.get(start..start + e.csize as usize).ok_or_else(damaged)?;
    let out = match e.method {
        0 => data.to_vec(),
        8 => miniz_oxide::inflate::decompress_to_vec_with_limit(data, e.size as usize).map_err(|_| damaged())?,
        m => return Err(format!("{} in the download is packed in a way this launcher cannot read ({m})", e.name)),
    };
    if out.len() as u64 != e.size || crc32(&out) != e.crc {
        return Err(damaged());
    }
    Ok(out)
}

pub fn crc32(b: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, v) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            *v = c;
        }
        t
    });
    !b.iter().fold(!0u32, |c, &x| t[((c ^ x as u32) & 0xff) as usize] ^ (c >> 8))
}
