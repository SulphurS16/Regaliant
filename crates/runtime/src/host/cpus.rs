//! Which processors run what. The game keeps some fifteen threads busy, the port and the graphics driver as many beside them. Where a PC
//! has several groups of cores with a cache each (a Ryzen's chiplets), the port's own busy threads keep to one and the game's to the
//! others: each group's threads share most of what they work on.

/// `tune own_cpus` and `game_cpus`: chosen here.
pub const AUTO: u64 = u64::MAX - 1;

/// The process's affinity mask (processor group 0).
pub(crate) fn process_mask() -> u64 {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
    let (mut process, mut system) = (0usize, 0usize);
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) } == 0 {
        return 0;
    }
    process as u64
}

/// The logical CPUs `own_cpus` AUTO stands for: the first last-level-cache
/// groups (in CPU order) holding at least min(12, half the process's CPUs),
/// when there are two or more such groups; 0 (all) otherwise. Logged once.
pub fn auto_cpus() -> u64 {
    static MASK: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| {
        let process = process_mask();
        let groups = l3_groups();
        let m = choose(&groups, process);
        let list: Vec<String> = groups.iter().map(|g| format!("{g:#x}")).collect();
        if m == 0 {
            crate::info!("the port's busy threads on all logical CPUs (last-level caches over CPUs {})", if list.is_empty() { "unknown".to_string() } else { list.join(", ") });
        } else {
            crate::info!("the port's busy threads on logical CPUs {m:#x} (last-level caches over CPUs {}; `tune own_cpus 0` for all)", list.join(", "));
        }
        m
    })
}

/// The logical CPUs `game_cpus` AUTO stands for: the process's CPUs
/// outside the port's own (`own_cpus`, AUTO resolved), when those
/// have a mask of their own and at least 8 logical CPUs are left; 0 (all)
/// otherwise. Logged once.
pub fn auto_game_cpus() -> u64 {
    static MASK: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| {
        let front = match super::tune::own_cpus() {
            AUTO => auto_cpus(),
            m => m,
        };
        let m = guest_from(front, process_mask());
        if m == 0 {
            crate::info!("the game's threads on all logical CPUs (the port's own on {front:#x}; `tune game_cpus` sets a mask)");
        } else {
            crate::info!("the game's threads on logical CPUs {m:#x}, beside the port's own on {front:#x} (`tune game_cpus 0` for all)");
        }
        m
    })
}

/// The title's CPUs beside the front end's `front` within `process`
/// (`auto_game_cpus`).
fn guest_from(front: u64, process: u64) -> u64 {
    let rest = process & !front;
    if front == 0 || rest.count_ones() < 8 {
        0
    } else {
        rest
    }
}

/// The CPU masks of the level-3 caches in processor group 0, sorted by
/// their lowest CPU (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX records:
/// Relationship at 0, Size at 4, CACHE_RELATIONSHIP from 8: Level at 8,
/// GroupMask.Mask at 40, GroupMask.Group at 48).
fn l3_groups() -> Vec<u64> {
    use windows_sys::Win32::System::SystemInformation::{GetLogicalProcessorInformationEx, RelationCache};
    let mut len = 0u32;
    unsafe { GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut len) };
    if len == 0 {
        return Vec::new();
    }
    let mut buf = vec![0u64; (len as usize).div_ceil(8)];
    if unsafe { GetLogicalProcessorInformationEx(RelationCache, buf.as_mut_ptr() as *mut _, &mut len) } == 0 {
        return Vec::new();
    }
    let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, len as usize) };
    let u32_at = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 8 <= bytes.len() {
        let (rel, size) = (u32_at(off), u32_at(off + 4) as usize);
        if size < 8 || off + size > bytes.len() {
            break;
        }
        if rel == RelationCache as u32 && size >= 50 && bytes[off + 8] == 3 {
            let mask = u64::from_le_bytes(bytes[off + 40..off + 48].try_into().unwrap());
            let group = u16::from_le_bytes([bytes[off + 48], bytes[off + 49]]);
            if group == 0 && mask != 0 {
                out.push(mask);
            }
        }
        off += size;
    }
    out.sort_by_key(|m| m.trailing_zeros());
    out.dedup();
    out
}

/// The front end's CPUs from the last-level-cache groups (see `auto_cpus`).
fn choose(groups: &[u64], process: u64) -> u64 {
    let groups: Vec<u64> = groups.iter().map(|g| g & process).filter(|&g| g != 0).collect();
    if groups.len() < 2 {
        return 0;
    }
    let want = 12.min(process.count_ones() / 2).max(1);
    let mut mask = 0u64;
    for g in &groups {
        mask |= g;
        if mask.count_ones() >= want {
            break;
        }
    }
    if mask == process {
        0
    } else {
        mask
    }
}

#[cfg(test)]
mod tests {
    use super::{choose, guest_from};

    #[test]
    fn guest_cpus_beside_the_front_end() {
        // 5900X: the front end on the first CCD, the title on the second.
        assert_eq!(guest_from(0xFFF, 0xFFFFFF), 0xFFF000);
        // The front end on all CPUs: the title too.
        assert_eq!(guest_from(0, 0xFFFFFF), 0);
        // Fewer than 8 CPUs left: all.
        assert_eq!(guest_from(0xFFF, 0xFFFF), 0);
        // 7950X: two CCDs of 16.
        assert_eq!(guest_from(0xFFFF, 0xFFFF_FFFF), 0xFFFF_0000);
    }

    #[test]
    fn front_end_cpus_from_cache_groups() {
        // 5900X: two CCDs of 12 logical CPUs.
        assert_eq!(choose(&[0xFFF, 0xFFF000], 0xFFFFFF), 0xFFF);
        // One last-level cache: all CPUs.
        assert_eq!(choose(&[0xFFFF], 0xFFFF), 0);
        assert_eq!(choose(&[], 0xFFFF), 0);
        // 3900X-like: four L3 groups of 6 logical CPUs: two of them.
        assert_eq!(choose(&[0x3F, 0xFC0, 0x3F000, 0xFC0000], 0xFFFFFF), 0xFFF);
        // 7950X: two CCDs of 16: one.
        assert_eq!(choose(&[0xFFFF, 0xFFFF_0000], 0xFFFF_FFFF), 0xFFFF);
        // Two small groups that together are every CPU: all.
        assert_eq!(choose(&[0xF, 0xF0], 0xFF), 0xF);
        assert_eq!(choose(&[0x3, 0xC], 0xF), 0x3);
        // A process mask limits the groups.
        assert_eq!(choose(&[0xFFF, 0xFFF000], 0xFFF), 0);
    }
}
