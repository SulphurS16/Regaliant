# Building from source

[Back to the main page](../README.md)

1. Install Rust with rustup (the x86_64-pc-windows-msvc toolchain) and the Visual Studio Build Tools with the C++ workload.
2. Run `scripts\upscalers.ps1` once. It downloads the upscalers' libraries (FSR, XeSS and NVIDIA DLSS) with their licenses into `local-data\upscalers` and checks their signatures. NVIDIA's own files are never packaged.
3. Run `tools/sdl/build.sh <SDL3-3.4.22.tar.gz>` once in Git Bash, with the archive of [SDL's source release](https://github.com/libsdl-org/SDL/releases/tag/release-3.4.22). It builds the library the launcher's window needs into `local-data\sdl3\out`. CMake and Ninja are needed for it.
4. Run `scripts\package.ps1`. It builds both programs with the release settings and writes `dist\Regaliant-<version>.zip`. `-NoUpscalers` leaves the upscalers out.

`scripts\cargo.ps1 build --release` builds the programs without packaging them. The game itself is never part of the build. The programs read it from the folder you choose in the launcher.
