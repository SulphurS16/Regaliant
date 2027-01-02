// Embeds the launcher's manifest (per-monitor DPI awareness, long paths) and the program icon through the MSVC linker; no resource compiler needed. And picks what a launcher built for a test of
// the updates has in place of the real things: `REGALIANT_TEST_UPDATE_KEY=<file.pem>` the key it takes updates with, `REGALIANT_TEST_VERSION=<x.y.z>` the version it says it is. The package
// script refuses to run with either.
use std::path::Path;

include!("../icon_res.rs");

fn main() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest = dir.join("app.manifest");
    println!("cargo:rerun-if-changed={}", manifest.display());
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/MANIFEST:EMBED");
        println!("cargo:rustc-link-arg-bins=/MANIFESTINPUT:{}", manifest.display());
    }
    link_icon(&dir.join("../../assets/regaliant.ico"), "Regaliant Launcher", "regaliant-launcher", env!("CARGO_PKG_VERSION"));

    let real = dir.join("update-public-key.pem");
    println!("cargo:rerun-if-changed={}", real.display());
    for v in ["REGALIANT_TEST_UPDATE_KEY", "REGALIANT_TEST_VERSION"] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    let key = std::env::var_os("REGALIANT_TEST_UPDATE_KEY").map_or(real, |p| {
        println!("cargo:warning=this launcher takes updates signed with a test's key only");
        p.into()
    });
    println!("cargo:rerun-if-changed={}", key.display());
    let pem = std::fs::read(&key).unwrap_or_else(|e| panic!("{}: {e}", key.display()));
    std::fs::write(Path::new(&std::env::var("OUT_DIR").unwrap()).join("update-key.pem"), pem).unwrap();
    println!("cargo:rustc-env=LAUNCHER_VERSION={}", std::env::var("REGALIANT_TEST_VERSION").unwrap_or_else(|_| env!("CARGO_PKG_VERSION").to_string()));
}
