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

fn main() {
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let mut l: Vec<PathBuf> = ["../../Cargo.lock", "../gpu/src/declare.rs", "src/programs.rs", "src/known.rs", "src/draws.rs", "src/made.rs"].iter().map(|f| here.join(f)).collect();
    files(&here.join("../rdna/src"), &mut l);
    l.sort();
    println!("cargo:rerun-if-changed={}", here.join("../rdna/src").display());
    let mut h = [0xcbf2_9ce4_8422_2325u64, 0x8422_2325_cbf2_9ce4];
    for f in &l {
        println!("cargo:rerun-if-changed={}", f.display());
        let whole = std::fs::read(f).unwrap_or_default();
        // (What is only said about it makes no other program: lines that are a comment or empty don't count, nor do line ends, which Git writes as each system has them.)
        let counts = |l: &&[u8]| f.extension().is_none_or(|x| x != "rs") || !(l.trim_ascii().is_empty() || l.trim_ascii().starts_with(b"//"));
        for b in whole.split_inclusive(|&b| b == b'\n').filter(counts).flatten().copied().filter(|&b| b != b'\r').chain([0]) {
            h[0] = (h[0] ^ b as u64).wrapping_mul(0x100_0000_01b3);
            h[1] = (h[1].rotate_left(5) ^ b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    println!("cargo:rustc-env=AGC_SOURCES={:016x}{:016x}", h[0], h[1]);
}
