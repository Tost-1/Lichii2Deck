#!/usr/bin/env bash
# Runs inside the tools/deck/Containerfile image with the checkout at /src.
# Usage: inside-build.sh <build-tag or ""> <out dir>
# Configures and builds like the linux-x86_64 job of release-binaries.yml (without fsr4-vk), then
# packages lichii-linux-x86_64.AppImage, the asset name the in-app updater looks for.
set -euo pipefail
tag=$1
out=$2
cd /src
build=/build/deck

cmake -S . -B "$build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DLICHII_TESTS=OFF \
  -DLICHII_CMD=ON -DLICHII_ROOM=OFF -DLICHII_ROOM_STANDALONE=OFF \
  -DLICHII_USE_BUNDLED_QT=OFF -DENABLE_QT_TRANSLATION=ON \
  "-DCMAKE_PREFIX_PATH=$QT_ROOT_DIR" \
  -DLICHII_USE_BUNDLED_SDL3=ON \
  -DVulkanHeaders_FORCE_BUNDLED=ON -DVulkanUtilityLibraries_FORCE_BUNDLED=ON \
  -DENABLE_UPDATE_CHECKER=ON \
  "-DLICHII_BUILD_TAG=$tag" -DLICHII_BUILD_PLATFORM=linux-x86_64 \
  -DUSE_DISCORD_PRESENCE=OFF -DUSE_CCACHE=ON

ccache --zero-stats > /dev/null
cmake --build "$build" --target lichii lichii-cmd --parallel "${JOBS:-$(nproc)}"
ccache --show-stats | grep -E 'Hits|Misses' || true

bin=$build/bin
strip "$bin/lichii" "$bin/eden-cli"
work=$(mktemp -d)
cp dist/lichii.png "$work/io.github.zortos293.lichii.png"
mkdir -p "$work/AppDir/usr/bin"
cp "$bin/nx2_switches.txt" "$work/AppDir/usr/bin/"

export QMAKE="$QT_ROOT_DIR/bin/qmake"
export EXTRA_QT_MODULES=waylandcompositor
export EXTRA_PLATFORM_PLUGINS='libqwayland-egl.so;libqwayland-generic.so'
export LDAI_VERSION="${tag:-local}-$(git rev-parse --short=7 HEAD)"
export LDAI_OUTPUT=lichii-linux-x86_64.AppImage OUTPUT=lichii-linux-x86_64.AppImage ARCH=x86_64
(cd "$work" && linuxdeploy-x86_64.AppImage --appdir AppDir \
  --executable "$bin/lichii" --executable "$bin/eden-cli" \
  --exclude-library 'libvulkan.so*' \
  --desktop-file /src/dist/io.github.zortos293.lichii.desktop \
  --icon-file io.github.zortos293.lichii.png \
  --plugin qt --output appimage)

if find "$work/AppDir" -name 'libvulkan.so*' | grep -q .; then
  echo "error: the AppImage bundles the Vulkan loader" >&2
  exit 1
fi
mkdir -p "$out"
mv "$work/lichii-linux-x86_64.AppImage" "$out/"
ls -la "$out/lichii-linux-x86_64.AppImage"
