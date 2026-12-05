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

# Ninja compares file times, and a checkout's files can be older than the objects another checkout
# built since, so a changed header keeps stale objects: a class laid out two ways in one binary
# crashes at start. The tree remembers the commit, the changed files and the time of its ninja log
# as this script last left them; touch what differs from that, all of src when it is unknown.
built="$cache/build/built-from"
stamp() { stat -c %Y "$cache/build/deck-pgo/.ninja_log" 2> /dev/null || echo 0; }
last=$(sed -n 1p "$built" 2> /dev/null || true)
if [ -n "$last" ] && [ "$(sed -n 2p "$built")" = "$(stamp)" ] &&
   git -C "$root" cat-file -e "$last^{commit}" 2> /dev/null; then
  { git -C "$root" diff --name-only "$last"; tail -n +3 "$built"; } | sort -u
else
  git -C "$root" ls-files src
fi | while IFS= read -r file; do
  if [ -f "$root/$file" ]; then touch "$root/$file"; fi
done
: > "$built" # A build that fails leaves the tree unknown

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
{ git -C "$root" rev-parse HEAD; stamp; git -C "$root" diff --name-only HEAD; } > "$built"
