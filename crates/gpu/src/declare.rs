//! What a translated program declares where a driver has to be told (from the native binding's renderer, crates/native, 2026-12-10).
//!
//! Vulkan promises a program less than the console does: that lanes which went apart are together again at each merge of its structure,
//! and that a value may be a NaN or an infinity, only holds for modules that say so. NVIDIA's drivers keep both on the RTX 20 to 40
//! series unasked (`Caps::lanes_seen`); on RTX 50 cards the game's first tunnel was black until every module said so (players' reports,
//! 2026-11-23 to 25). Modules here are plain SPIR-V words; None: it reads otherwise than expected, or says so already.

/// `spirv` with every entry point declaring that its lanes meet again as its structure says (SPV_KHR_maximal_reconvergence).
pub fn meets(spirv: &[u32]) -> Option<Vec<u32>> {
    with_declarations(spirv, None, Some("SPV_KHR_maximal_reconvergence"), &[(6023, None)])
}

/// `spirv` with every entry point declaring `SignedZeroInfNanPreserve` for each float width it
/// uses of `widths` (bit 0: 16, bit 1: 32, bit 2: 64; the capability, and SPV_KHR_float_controls
/// before SPIR-V 1.4); None when the module does not read as expected, uses none of those widths
/// or declares them already.
pub fn nan_rules(spirv: &[u32], widths: u32) -> Option<Vec<u32>> {
    const OP_TYPE_FLOAT: u32 = 22;
    let mut used = 0;
    let mut i = 5;
    while i < spirv.len() {
        let (wc, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xffff);
        if wc == 0 || i + wc > spirv.len() {
            return None;
        }
        if op == OP_TYPE_FLOAT && wc >= 3 {
            used |= match spirv[i + 2] {
                16 => 1,
                32 => 2,
                64 => 4,
                _ => 0,
            };
        }
        i += wc;
    }
    let modes: Vec<(u32, Option<u32>)> = [(1, 16), (2, 32), (4, 64)].iter().filter(|(b, _)| used & widths & b != 0).map(|&(_, w)| (4461, Some(w))).collect();
    if modes.is_empty() || spirv.len() < 5 {
        return None;
    }
    let ext = (spirv[1] < 0x0001_0400).then_some("SPV_KHR_float_controls");
    with_declarations(spirv, Some(4466), ext, &modes)
}

/// `spirv` with capability `cap`, extension `ext` and, on every entry point, each execution mode
/// of `modes` (with its one literal operand, if any), those it does not declare already; None when
/// the module does not read as expected or declares every one of them.
fn with_declarations(spirv: &[u32], cap: Option<u32>, ext: Option<&str>, modes: &[(u32, Option<u32>)]) -> Option<Vec<u32>> {
    const OP_EXTENSION: u32 = 10;
    const OP_MEMORY_MODEL: u32 = 14;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_CAPABILITY: u32 = 17;
    const OP_EXECUTION_MODE_ID: u32 = 331;
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return None;
    }
    // A capability goes after the capabilities, an extension after the extensions, the modes
    // after the entry points and the modes declared already (the debug and type sections follow).
    let (mut cap_at, mut ext_at, mut mode_at) = (None, None, None);
    let (mut has_cap, mut has_ext) = (cap.is_none(), ext.is_none());
    let mut entries = Vec::new();
    let mut declared: Vec<(u32, u32, Option<u32>)> = Vec::new();
    let mut i = 5;
    while i < spirv.len() {
        let (wc, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xffff);
        if wc == 0 || i + wc > spirv.len() {
            return None;
        }
        match op {
            OP_CAPABILITY => {
                has_cap |= wc >= 2 && Some(spirv[i + 1]) == cap;
                cap_at = Some(i + wc);
                ext_at = Some(i + wc);
            }
            OP_EXTENSION => {
                let name: Vec<u8> = spirv[i + 1..i + wc].iter().flat_map(|w| w.to_le_bytes()).take_while(|&b| b != 0).collect();
                has_ext |= ext.is_some_and(|e| name == e.as_bytes());
                ext_at = Some(i + wc);
            }
            OP_MEMORY_MODEL => mode_at = Some(i + wc),
            OP_ENTRY_POINT => {
                if wc < 3 {
                    return None;
                }
                entries.push(spirv[i + 2]);
                mode_at = Some(i + wc);
            }
            OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID => {
                if wc >= 3 {
                    declared.push((spirv[i + 1], spirv[i + 2], (wc >= 4).then(|| spirv[i + 3])));
                }
                mode_at = Some(i + wc);
            }
            _ if mode_at.is_some() => break,
            _ => {}
        }
        i += wc;
    }
    let (cap_at, ext_at, mode_at) = (cap_at?, ext_at?, mode_at?);
    if entries.is_empty() || cap_at > ext_at || ext_at > mode_at {
        return None;
    }
    let mut new_modes = Vec::new();
    for &f in &entries {
        for &(m, operand) in modes {
            if !declared.iter().any(|&(e, dm, dop)| e == f && dm == m && (operand.is_none() || dop == operand)) {
                new_modes.push(match operand {
                    Some(o) => vec![(4 << 16) | OP_EXECUTION_MODE, f, m, o],
                    None => vec![(3 << 16) | OP_EXECUTION_MODE, f, m],
                });
            }
        }
    }
    if has_cap && has_ext && new_modes.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(spirv.len() + 16 + 4 * new_modes.len());
    out.extend_from_slice(&spirv[..cap_at]);
    if !has_cap {
        out.extend_from_slice(&[(2 << 16) | OP_CAPABILITY, cap.unwrap_or(0)]);
    }
    out.extend_from_slice(&spirv[cap_at..ext_at]);
    if let Some(e) = ext.filter(|_| !has_ext) {
        let mut name = e.as_bytes().to_vec();
        name.push(0);
        while name.len() % 4 != 0 {
            name.push(0);
        }
        out.push(((1 + name.len() as u32 / 4) << 16) | OP_EXTENSION);
        out.extend(name.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    }
    out.extend_from_slice(&spirv[ext_at..mode_at]);
    for m in new_modes {
        out.extend_from_slice(&m);
    }
    out.extend_from_slice(&spirv[mode_at..]);
    Some(out)
}

#[cfg(test)]
mod tests {
    /// Capability Shader, memory model, one entry point, one mode, a 32-bit float.
    const MODULE: [u32; 21] = [0x0723_0203, 0x0001_0300, 0, 9, 0, 2 << 16 | 17, 1, 3 << 16 | 14, 0, 1, 5 << 16 | 15, 5, 7, 0x6E69_616D, 0, 3 << 16 | 16, 7, 8, 3 << 16 | 22, 8, 32];

    #[test]
    fn both_are_declared_once() {
        let m = super::meets(&MODULE).expect("declared");
        assert!(m.windows(3).any(|w| w == [3 << 16 | 16, 7, 6023]), "{m:x?}");
        assert_eq!(super::meets(&m), None, "said already");
        let n = super::nan_rules(&m, 0b111).expect("declared");
        assert!(n.windows(4).any(|w| w == [4 << 16 | 16, 7, 4461, 32]) && !n.windows(4).any(|w| w[..3] == [4 << 16 | 16, 7, 4461] && w[3] != 32), "for the widths it uses: {n:x?}");
        assert!(n.windows(2).any(|w| w == [2 << 16 | 17, 4466]));
        assert_eq!(super::nan_rules(&MODULE, 0b101), None, "none of those widths");
    }
}
