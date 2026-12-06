#!/usr/bin/env bash
# Runs inside the tools/deck/Containerfile image with the checkout at /src.
# Usage: inside-build.sh <build-tag or ""> <out dir>
# Configures and builds like the linux-x86_64-pgo job of release-binaries.yml (clang, lld, GCC 14's
# libstdc++, eglantine.profdata), fsr4-vk included, then packages lichii-linux-x86_64.AppImage, the
# asset name the in-app updater looks for.
#
# The build also targets Zen 2 (LICHII_BUILD_PRESET=zen2: -march=znver2 -mtune=znver2), the CPU of
# the Steam Deck. The binary needs that instruction set and does not run on older x86-64 CPUs, such
# as Zen 1 or Intel before Ice Lake: this AppImage is for the Deck only.
set -euo pipefail
tag=$1
out=$2
cd /src
# Its own tree: the compiler differs from the earlier GCC build's, whose CMake cache must not be reused.
# build.sh puts the checkout's own tree here: the path is in every compile command, so a tree under
# any other name would miss ccache for every file.
build=/build/deck-pgo

profile=eglantine.profdata
test -s "$profile"
# A profile names a file-local function by its file's path: the job drops the directories down to
# the source root, so a profile trained with the same option in another checkout matches.
strip_n=$(( $(printf '%s' "$PWD" | tr -cd / | wc -c) + 1 ))
gcc_dir="/usr/lib/gcc/$(gcc -dumpmachine)/$PGO_GCC_MAJOR"
pgo="-fprofile-use=$PWD/$profile -mllvm -static-func-strip-dirname-prefix=$strip_n \
  -mllvm -pgo-warn-missing-function -mllvm -no-pgo-warn-mismatch-comdat-weak=false \
  -Wbackend-plugin -Wno-error=backend-plugin \
  -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date \
  --gcc-install-dir=$gcc_dir"
# The profile's hashes cover the libstdc++ headers, so clang must pick the pinned GCC's.
selected=$("clang++-$PGO_LLVM_VERSION" -v --gcc-install-dir="$gcc_dir" \
  -x c++ -E /dev/null -o /dev/null 2>&1 | grep -E 'clang version|Selected GCC' || true)
printf '%s\n' "$selected"
if ! printf '%s\n' "$selected" | grep -qxF "Selected GCC installation: $gcc_dir"; then
  echo "error: clang did not select $gcc_dir" >&2
  exit 1
fi

# OpenSSL is forced bundled: on a reconfigure CPMUtil finds the copy the first run built as a
# "system" package and httplib then fails to find its libraries.
cmake -S . -B "$build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  "-DCMAKE_C_COMPILER=clang-$PGO_LLVM_VERSION" "-DCMAKE_CXX_COMPILER=clang++-$PGO_LLVM_VERSION" \
  "-DCMAKE_EXE_LINKER_FLAGS=-B/usr/lib/llvm-$PGO_LLVM_VERSION/bin -fuse-ld=lld" \
  "-DCMAKE_C_FLAGS=$pgo" "-DCMAKE_CXX_FLAGS=$pgo" \
  -DLICHII_BUILD_PRESET=zen2 \
  -DBUILD_TESTING=OFF -DLICHII_TESTS=OFF \
  -DLICHII_CMD=ON -DLICHII_ROOM=OFF -DLICHII_ROOM_STANDALONE=OFF \
  -DLICHII_USE_BUNDLED_QT=OFF -DENABLE_QT_TRANSLATION=ON \
  "-DCMAKE_PREFIX_PATH=$QT_ROOT_DIR" \
  -DLICHII_USE_BUNDLED_SDL3=ON \
  -DVulkanHeaders_FORCE_BUNDLED=ON -DVulkanUtilityLibraries_FORCE_BUNDLED=ON \
  -DENABLE_UPDATE_CHECKER=ON \
  "-DLICHII_BUILD_TAG=$tag" -DLICHII_BUILD_PLATFORM=linux-x86_64 \
  -DUSE_DISCORD_PRESENCE=OFF -DUSE_CCACHE=ON \
  -DOpenSSL_FORCE_BUNDLED=ON

ccache --zero-stats > /dev/null
build_log=$build-build.log
# KEEP_SYMBOLS=1 packs the programs with their symbol tables, for perf on the Deck. Older runs
# stripped the linked programs in place: link them again if their symbols are gone.
if [ -n "${KEEP_SYMBOLS:-}" ] && [ -f "$build/bin/lichii" ] &&
   ! readelf -S "$build/bin/lichii" | grep -q '\.symtab'; then
  rm -f "$build/bin/lichii" "$build/bin/eden-cli"
fi
cmake --build "$build" --target lichii lichii-cmd --parallel "${JOBS:-$(nproc)}" 2>&1 | tee "$build_log"
ccache --show-stats | grep -E 'Hits|Misses' || true
# How much of the profile matched: functions that lost it to a code change (with counts), and
# functions and translation units it has no entry for. The workflow's summary counts the same.
awk '
  /function control flow change detected \(hash mismatch\).* up to [1-9][0-9]* count discarded/ {
    if (match($0, /\(hash mismatch\) [^ ]+/)) lost[substr($0, RSTART + 16, RLENGTH - 16)] = 1
  }
  /no profile data available for function/ { missing++ }
  END {
    for (f in lost) n++
    printf "PGO profile: %d functions lost their profile data with counts (hash mismatch)\n", n
    printf "PGO profile: %d missing-profile warnings (one per function and translation unit)\n", missing
  }
' "$build_log"

# fsr4-vk, cached by the hash of the script that pins its inputs, as CI caches it.
fsr4=amd_fidelityfx_upscaler_vk.so
fsr4_out=/build/fsr4-vk-$(sha256sum tools/fsr4-vk/build.sh | cut -c1-16)
if [ ! -f "$fsr4_out/$fsr4" ]; then
  bash tools/fsr4-vk/build.sh /build/fsr4-vk-work "$fsr4_out.part"
  rm -rf "$fsr4_out"
  mv "$fsr4_out.part" "$fsr4_out"
fi

work=$(mktemp -d)
# Strip copies, so the build tree keeps the linked programs as they are.
bin=$work/bin
mkdir -p "$bin"
cp "$build/bin/lichii" "$build/bin/eden-cli" "$build/bin/nx2_switches.txt" "$bin/"
if [ -n "${KEEP_SYMBOLS:-}" ]; then
  export NO_STRIP=1 # linuxdeploy strips what it packs unless told not to
else
  strip "$bin/lichii" "$bin/eden-cli"
fi
cp dist/lichii.png "$work/io.github.zortos293.lichii.png"
mkdir -p "$work/AppDir/usr/bin"
cp "$bin/nx2_switches.txt" "$work/AppDir/usr/bin/"
mkdir -p "$work/AppDir/usr/share/licenses"
cp -r "$fsr4_out/licenses/fsr4-vk" "$work/AppDir/usr/share/licenses/"

export QMAKE="$QT_ROOT_DIR/bin/qmake"
export EXTRA_QT_MODULES=waylandcompositor
export EXTRA_PLATFORM_PLUGINS='libqwayland-egl.so;libqwayland-generic.so'
export LDAI_VERSION="${tag:-local}-$(git rev-parse --short=7 HEAD)"
export LDAI_OUTPUT=lichii-linux-x86_64.AppImage OUTPUT=lichii-linux-x86_64.AppImage ARCH=x86_64
(cd "$work" && linuxdeploy-x86_64.AppImage --appdir AppDir \
  --executable "$bin/lichii" --executable "$bin/eden-cli" \
  --library "$fsr4_out/$fsr4" \
  --exclude-library 'libvulkan.so*' \
  --desktop-file /src/dist/io.github.zortos293.lichii.desktop \
  --icon-file io.github.zortos293.lichii.png \
  --plugin qt --output appimage)

if find "$work/AppDir" -name 'libvulkan.so*' | grep -q .; then
  echo "error: the AppImage bundles the Vulkan loader" >&2
  exit 1
fi
# The emulator loads fsr4-vk from <exe dir>/../lib (FfxRuntime::PortLibrary).
test -s "$work/AppDir/usr/lib/$fsr4"
nm -D --defined-only "$work/AppDir/usr/lib/$fsr4" | grep -qw ffxCreateContext
test -f "$work/AppDir/usr/share/licenses/fsr4-vk/LICENSE"
test -f "$work/AppDir/usr/share/licenses/fsr4-vk/AMD-FidelityFX-SDK-license.md"

mkdir -p "$out"
mv "$work/lichii-linux-x86_64.AppImage" "$out/"
ls -la "$out/lichii-linux-x86_64.AppImage"
