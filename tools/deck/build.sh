#!/usr/bin/env bash
# Build the Steam Deck AppImage on this machine, in the tools/deck/Containerfile image.
# Usage: tools/deck/build.sh [build-tag]   (no tag: a local build the updater never offers)
#        KEEP_SYMBOLS=1 tools/deck/build.sh    keep symbol tables, for perf on the Deck
# Output: out/deck/lichii-linux-x86_64.AppImage. Build tree, ccache and CPM downloads persist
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
# One build at a time: the build tree and ccache are shared by every checkout.
exec 8> "$cache/build.lock"
flock 8
"$engine" build -q -t "$image" -f "$root/tools/deck/Containerfile" "$root/tools/deck" > /dev/null

# A worktree's .git points into the main repository's git dir: mount that at its own path.
gitdir=$(cd "$root" && cd "$(git rev-parse --git-common-dir)" && pwd)
# Lowest CPU and IO priority: the build machine also runs services that must stay responsive.
nice -n 19 ionice -c 3 "$engine" run --rm --userns=keep-id \
  -v "$root:/src" -v "$gitdir:$gitdir" -v "$cache/build:/build" \
  -v "$cache/ccache:/ccache" -v "$cache/cpm:/cpm" \
  -e CCACHE_DIR=/ccache -e CCACHE_MAXSIZE=20G -e CPM_SOURCE_CACHE=/cpm \
  -e JOBS="${JOBS:-$(nproc)}" \
  -e KEEP_SYMBOLS="${KEEP_SYMBOLS:-}" \
  "$image" bash /src/tools/deck/inside-build.sh "$tag" /src/out/deck
