//! A mark of the sources a program's translation depends on (`made::mark`): what one translator made is not taken for another's.

use std::path::{Path, PathBuf};

fn files(dir: &Path, l: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            files(&p, l);
        } else if p.extension().is_some_and(|x| x == "rs" || x == "spv") {
            l.push(p);
        }
    }
}

/// Sources whose programs are the very same as those of older ones, so what a player has of those stays good: checked by translating every program of the game's with both (`agc`'s `modsum`). What differs for
/// some cards only is in their mark (`made::mark`).
const SAME: &[(&str, &str)] = &[
    // (0.3.1's are 0.3.0's: 15,642 modules, 2026-12-29.)
    ("14ec8210b87296006b0a9849c61f600b", "9adaf3903361d6fb3cffc82241dda65a"),
    // (Behind 0.3.1: 2 compute programs and 38 for pixels are new, and those are looked for by another number (`known::again`, `asks`); the other 15,561 of 15,641 modules are the same in both forms, for cards
    // with much and with little memory, and all the renderer is told of them. What AMD's older compiler gets is new too, and that is in the mark. 2026-12-30.)
    ("31e4cfb0d2add57871bd833afe9fef84", "9adaf3903361d6fb3cffc82241dda65a"),
    // (Behind 0.3.3: Intel's addresses and what pixels ask of their neighbours on AMD's and Intel's cards, both in the mark. All 15,642 modules for NVIDIA's are the same in both forms. 2027-01-02.)
    ("1e7f9b300e60218fbe577398349cac25", "9adaf3903361d6fb3cffc82241dda65a"),
];

/// A lock file without the versions of the packages made here: those that name no source.
fn others(whole: &[u8]) -> Vec<u8> {
    let text = String::from_utf8_lossy(whole).replace('\r', "");
    let blocks = text.split("[[package]]").map(|b| if b.contains("\nsource = ") { b.to_string() } else { b.lines().filter(|l| !l.starts_with("version = \"")).collect::<Vec<_>>().join("\n") });
    blocks.collect::<Vec<_>>().join("[[package]]").into_bytes()
}

fn main() {
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let mut l: Vec<PathBuf> = ["../../Cargo.lock", "../gpu/src/declare.rs", "src/programs.rs", "src/known.rs", "src/draws.rs", "src/made.rs"].iter().map(|f| here.join(f)).collect();
    files(&here.join("../rdna/src"), &mut l);
    // (The reference interpreter makes no program: only tools and tests use it.)
    l.retain(|f| f.file_name().is_none_or(|n| n != "emu.rs"));
    l.sort();
    println!("cargo:rerun-if-changed={}", here.join("../rdna/src").display());
    let mut h = [0xcbf2_9ce4_8422_2325u64, 0x8422_2325_cbf2_9ce4];
    for f in &l {
        println!("cargo:rerun-if-changed={}", f.display());
        let whole = std::fs::read(f).unwrap_or_default();
        // (What is only said about it makes no other program: lines that are a comment or empty don't count, nor do line ends, which Git writes as each system has them. Nor does the port's own version, which
        // Cargo.lock names for each of its parts: until 0.3.1 every new version would have had everybody prepare all shaders again. Its parts are those without a source. Told by the number alone, as until
        // 0.3.3, 0.3.4 left a library's line out as well that has the same one.)
        let lock = f.file_name().is_some_and(|n| n == "Cargo.lock");
        let whole = if lock { others(&whole) } else { whole };
        let counts = |l: &&[u8]| !f.extension().is_some_and(|x| x == "rs") || !(l.trim_ascii().is_empty() || l.trim_ascii().starts_with(b"//"));
        for b in whole.split_inclusive(|&b| b == b'\n').filter(counts).flatten().copied().filter(|&b| b != b'\r').chain([0]) {
            h[0] = (h[0] ^ b as u64).wrapping_mul(0x100_0000_01b3);
            h[1] = (h[1].rotate_left(5) ^ b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    let now = format!("{:016x}{:016x}", h[0], h[1]);
    let same = SAME.iter().find(|x| x.0 == now).map_or(now.as_str(), |x| x.1);
    println!("cargo:warning=the translator's sources: {now}{}", if same == now { String::new() } else { format!(", its programs those of {same}") });
    println!("cargo:rustc-env=AGC_SOURCES={same}");
}
