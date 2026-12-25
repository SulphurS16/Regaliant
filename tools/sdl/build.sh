#!/usr/bin/env bash
# Builds SDL 3's library from SDL's official source release into local-data/sdl3/out and puts it beside the programs built. The launcher loads it when it starts
# (crates/sdl); the package has it beside regaliant.exe (scripts/package.ps1). (After another port of the owner's: docs/PROVENANCE.md.)
#   tools/sdl/build.sh [<SDL3-3.4.22.tar.gz>]     (github.com/libsdl-org/SDL/releases, release-3.4.22, its SHA-256 is checked; the shared tools' copy by itself)
# Needs CMake (4.4.3 here) and Ninja (1.13.2): the shared tools' (tools/toolpath.sh), or CMAKE= and NINJA=. On Windows Visual Studio's C compiler (VCVARS=<its
# vcvars64.bat>, else the Build Tools' usual place), elsewhere the system's. JOBS=<n>: so many compilers at once (6).
set -e
cd "$(dirname "$0")/../.."
. tools/toolpath.sh
src=${1:-$(port_tool sdl3-3.4.22-source SDL3-3.4.22.tar.gz)}; want=60311d7eb782ba4db8dcf29c01c25e04071973a464a31dd96016dcdbe3ec9427
[ "$(sha256sum "$src" | cut -d' ' -f1)" = "$want" ] || { echo "$src is not SDL 3.4.22's release (SHA-256)" >&2; exit 1; }
out=local-data/sdl3; rm -rf "$out/src" "$out/build"; mkdir -p "$out/src" "$out/out"
tar -xzf "$src" -C "$out/src"
# (The shared tools' first: another program's CMake on PATH may know nothing of this system's compiler.)
CMAKE=${CMAKE:-$(port_tool cmake-4.4.3-windows-x86_64 bin/cmake.exe 2> /dev/null || command -v cmake)}; NINJA=${NINJA:-$(port_tool ninja-1.13.2 ninja.exe 2> /dev/null || command -v ninja)}; JOBS=${JOBS:-6}
flags="-S $out/src/SDL3-3.4.22 -B $out/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSDL_SHARED=ON -DSDL_STATIC=OFF -DSDL_TEST_LIBRARY=OFF -DSDL_TESTS=OFF -DSDL_EXAMPLES=OFF"
case "$(uname -s)" in
MINGW* | MSYS* | CYGWIN*)
    # (No runtime library of Visual Studio's for players to install, and nothing of this PC's folders in it: what the compiler finds in CL it does as well.)
    flags="$flags -DCMAKE_C_COMPILER=cl -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded"; here=$(cygpath -w "$PWD/$out/src/SDL3-3.4.22")
    vc=${VCVARS:-C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat}
    printf '@call "%s" >nul\r\n@set CL=/d1trimfile:"%s\\\\"\r\n@"%s" %s -DCMAKE_MAKE_PROGRAM="%s" || exit /b 1\r\n@"%s" -C %s -j %s || exit /b 1\r\n' "$(cygpath -w "$vc")" "$here" "$(cygpath -w "$CMAKE")" "$flags" "$(cygpath -m "$NINJA")" "$(cygpath -w "$NINJA")" "$out/build" "$JOBS" > "$out/build.cmd"
    cmd //c "$(cygpath -w "$out/build.cmd")"
    lib=SDL3.dll ;;
Darwin) "$CMAKE" $flags -DCMAKE_MAKE_PROGRAM="$NINJA" && "$NINJA" -C "$out/build" -j "$JOBS"; lib=libSDL3.0.dylib ;;
*) "$CMAKE" $flags -DCMAKE_MAKE_PROGRAM="$NINJA" && "$NINJA" -C "$out/build" -j "$JOBS"; lib=libSDL3.so.0 ;;
esac
cp -L "$out/build/$lib" "$out/out/$lib"
rm -rf "$out/build" "$out/build.cmd"
for d in target/release target/debug target/launch/release; do [ -d "$d" ] && cp "$out/out/$lib" "$d/"; done
echo "$out/out/$lib"
