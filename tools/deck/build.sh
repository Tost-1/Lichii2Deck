#!/usr/bin/env bash
# Build the Steam Deck AppImage on this machine, in the tools/deck/Containerfile image.
# Usage: tools/deck/build.sh [build-tag]   (no tag: a local build the updater never offers)
#        KEEP_SYMBOLS=1 tools/deck/build.sh    keep symbol tables, for perf on the Deck
# Output: out/deck/lichii-linux-x86_64.AppImage. Build trees, ccache and CPM downloads persist
# under ${LICHII_DECK_CACHE:-~/.cache/lichii2deck}, so rebuilds are incremental.
set -euo pipefail
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
tag=${1:-}
cache=${LICHII_DECK_CACHE:-$HOME/.cache/lichii2deck}
image=lichii2deck-build

engine=$(command -v podman || command -v docker || true)
if [ -z "$engine" ]; then
  echo "error: needs podman (sudo apt install -y podman)" >&2
  exit 1
fi

mkdir -p "$cache/build" "$cache/ccache" "$cache/cpm" "$root/out/deck"
# One build at a time: ccache and the CPM downloads are shared by every checkout.
exec 8> "$cache/build.lock"
flock 8
"$engine" build -q -t "$image" -f "$root/tools/deck/Containerfile" "$root/tools/deck" > /dev/null

# A worktree's .git points into the main repository's git dir: mount that at its own path.
gitdir=$(cd "$root" && cd "$(git rev-parse --git-common-dir)" && pwd)

# Ninja compares file times, and those only mean something within one checkout: another checkout's
# files can be older than the objects built since, so a changed header keeps stale objects, and a
# class laid out two ways in one binary crashes at start. So each checkout has its own build tree
# (the main checkout keeps deck-pgo); the ccache they share makes the first build of a new tree cheap.
if [ "$gitdir" = "$root/.git" ]; then
  tree=deck-pgo
elif [ "$root" -ef "$cache/worktree" ]; then
  tree=deck-pgo-release
else
  tree=deck-pgo-$(basename "$root" | tr -c 'A-Za-z0-9._\n-' _)-$(printf %s "$root" | sha1sum | cut -c1-6)
fi
# A tree without a marker was built by several checkouts (the one shared tree this script used to
# make): touch the sources once, so none of them is older than an object another checkout built.
if [ -f "$cache/build/$tree/build.ninja" ] && [ ! -f "$cache/build/$tree/.checkout" ]; then
  git -C "$root" ls-files src externals | while IFS= read -r file; do
    if [ -f "$root/$file" ]; then touch "$root/$file"; fi
  done
fi
mkdir -p "$cache/build/$tree"
printf '%s\n' "$root" > "$cache/build/$tree/.checkout"
# Drop the trees of checkouts that are gone.
for dir in "$cache"/build/deck-pgo-*/; do
  path=$(cat "$dir.checkout" 2> /dev/null || true)
  if [ -n "$path" ] && [ ! -d "$path" ]; then rm -rf "$dir" "${dir%/}-build.log"; fi
done

# The CMake files keep the CPM downloads in <checkout>/.cache/cpm: put one shared copy there, so a
# new checkout downloads nothing and the dependencies' files keep one set of file times. The first
# time, the main checkout's own copy seeds it.
mkdir -p "$root/.cache/cpm"
if [ -z "$(ls -A "$cache/cpm")" ] && [ -d "$gitdir/../.cache/cpm" ]; then
  cp -a "$gitdir/../.cache/cpm/." "$cache/cpm/"
fi

# No nice or ionice: the CPU is shared by cgroup weight with the other services, so they keep their share.
"$engine" run --rm --userns=keep-id \
  -v "$root:/src" -v "$cache/cpm:/src/.cache/cpm" -v "$gitdir:$gitdir" \
  -v "$cache/build:/build" -v "$cache/build/$tree:/build/deck-pgo" \
  -v "$cache/ccache:/ccache" \
  -e CCACHE_DIR=/ccache -e CCACHE_MAXSIZE=20G \
  -e JOBS="${JOBS:-$(nproc)}" \
  -e KEEP_SYMBOLS="${KEEP_SYMBOLS:-}" \
  "$image" bash /src/tools/deck/inside-build.sh "$tag" /src/out/deck
