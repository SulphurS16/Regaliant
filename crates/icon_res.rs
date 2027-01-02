// The program icon (assets/regaliant.ico) as a Windows resource, written without a resource
// compiler: the launcher's and the runtime's build scripts include this file. The MSVC linker
// takes the .res file among its inputs (beside an embedded manifest).

const RT_ICON: u16 = 3;
const RT_GROUP_ICON: u16 = 14;
const RT_VERSION: u16 = 16;
/// US English, as a resource compiler marks resources by default.
const LANG_EN_US: u16 = 0x0409;

/// A block of a version resource: its length, its value's, whether that is text, its name, the value, the blocks inside, each part on four bytes.
fn block(name: &str, value: &[u8], text: bool, inside: &[Vec<u8>]) -> Vec<u8> {
    let pad = |b: &mut Vec<u8>| while b.len() % 4 != 0 { b.push(0) };
    let mut b = vec![0u8; 2];
    b.extend_from_slice(&((if text { value.len() / 2 } else { value.len() }) as u16).to_le_bytes());
    b.extend_from_slice(&(text as u16).to_le_bytes());
    name.encode_utf16().chain([0]).for_each(|c| b.extend_from_slice(&c.to_le_bytes()));
    pad(&mut b);
    b.extend_from_slice(value);
    for i in inside {
        pad(&mut b);
        b.extend_from_slice(i);
    }
    let n = b.len() as u16;
    b[..2].copy_from_slice(&n.to_le_bytes());
    b
}

/// What a program says of itself: its name, whose it is and its version, as Windows shows them in its properties. (Without any of it a program is one more reason for a virus scanner to suspect it: Microsoft Defender took 0.3.3's for a
/// trojan on a player's PC, GitHub issue 99. It doesn't on others, and not here.)
fn version_info(what: &str, file: &str, version: &str) -> Vec<u8> {
    let mut n = version.split('.').map(|p| p.parse::<u16>().unwrap_or(0));
    let [a, b, c] = [0; 3].map(|_: u16| n.next().unwrap_or(0));
    let (high, low) = ((a as u32) << 16 | b as u32, (c as u32) << 16);
    // (VS_FIXEDFILEINFO: its mark, its own version, the file's and the product's, no flags, for Windows NT, a program.)
    let fixed: Vec<u8> = [0xFEEF_04BDu32, 0x1_0000, high, low, high, low, 0x3F, 0, 0x4_0004, 1, 0, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    let text = |k: &str, v: &str| block(k, &v.encode_utf16().chain([0]).flat_map(|c| c.to_le_bytes()).collect::<Vec<_>>(), true, &[]);
    let strings = [
        text("CompanyName", "SulphurS16"),
        text("FileDescription", what),
        text("FileVersion", version),
        text("InternalName", file),
        text("LegalCopyright", "SulphurS16"),
        text("OriginalFilename", &format!("{file}.exe")),
        text("ProductName", "Regaliant"),
        text("ProductVersion", version),
    ];
    // (US English, UTF-16.)
    let table = block("StringFileInfo", &[], true, &[block("040904b0", &[], true, &strings)]);
    let language = block("VarFileInfo", &[], true, &[block("Translation", &[0x09, 0x04, 0xB0, 0x04], false, &[])]);
    block("VS_VERSION_INFO", &fixed, false, &[table, language])
}

/// Writes `<OUT_DIR>/regaliant.res` from the icon file `ico` (its images as icons 1..n, the
/// group as icon 1: the programs' icon and their windows' class icon) and what the program says of itself
/// (`version_info`: what it is, its file's name, its version), and links it into the package's programs.
fn link_icon(ico: &std::path::Path, what: &str, file: &str, version: &str) {
    println!("cargo:rerun-if-changed={}", ico.display());
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc") {
        return;
    }
    let data = std::fs::read(ico).unwrap_or_else(|e| panic!("{}: {e}", ico.display()));
    let u16_at = |o: usize| u16::from_le_bytes([data[o], data[o + 1]]);
    let u32_at = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
    assert!(data.len() >= 6 && u16_at(0) == 0 && u16_at(2) == 1, "{}: not an icon file", ico.display());
    let count = u16_at(4) as usize;
    assert!(count > 0 && data.len() >= 6 + 16 * count, "{}: no images", ico.display());
    // The empty resource a .res file begins with, each image as an icon, then the group: the
    // file's directory with resource numbers in place of file offsets.
    let mut res = Vec::new();
    resource(&mut res, 0, 0, 0, 0, &[]);
    let mut group = Vec::with_capacity(6 + 14 * count);
    group.extend_from_slice(&[0, 0, 1, 0]);
    group.extend_from_slice(&(count as u16).to_le_bytes());
    for i in 0..count {
        let e = 6 + 16 * i;
        let (size, off) = (u32_at(e + 8) as usize, u32_at(e + 12) as usize);
        assert!(off.checked_add(size).is_some_and(|end| end <= data.len()), "{}: image {i} out of bounds", ico.display());
        let id = i as u16 + 1;
        resource(&mut res, RT_ICON, id, 0x1010, LANG_EN_US, &data[off..off + size]);
        // Width, height, colours, reserved, planes, bit count and size as in the file.
        group.extend_from_slice(&data[e..e + 12]);
        group.extend_from_slice(&id.to_le_bytes());
    }
    resource(&mut res, RT_GROUP_ICON, 1, 0x1030, LANG_EN_US, &group);
    resource(&mut res, RT_VERSION, 1, 0x30, LANG_EN_US, &version_info(what, file, version));
    let out = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("regaliant.res");
    std::fs::write(&out, &res).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    println!("cargo:rustc-link-arg-bins={}", out.display());
}

/// Appends one resource to a .res file: its header (type and name as numbers) and its data,
/// padded to four bytes.
fn resource(res: &mut Vec<u8>, ty: u16, name: u16, flags: u16, lang: u16, data: &[u8]) {
    res.extend_from_slice(&(data.len() as u32).to_le_bytes());
    res.extend_from_slice(&32u32.to_le_bytes());
    res.extend_from_slice(&[0xff, 0xff]);
    res.extend_from_slice(&ty.to_le_bytes());
    res.extend_from_slice(&[0xff, 0xff]);
    res.extend_from_slice(&name.to_le_bytes());
    res.extend_from_slice(&0u32.to_le_bytes()); // data version
    res.extend_from_slice(&flags.to_le_bytes());
    res.extend_from_slice(&lang.to_le_bytes());
    res.extend_from_slice(&0u32.to_le_bytes()); // version
    res.extend_from_slice(&0u32.to_le_bytes()); // characteristics
    res.extend_from_slice(data);
    while res.len() % 4 != 0 {
        res.push(0);
    }
}
