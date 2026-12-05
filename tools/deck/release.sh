#!/usr/bin/env bash
# Build origin/nx2 and publish it as a GitHub release the Deck's in-app updater installs.
# Usage: tools/deck/release.sh [--if-new]
#   --if-new  do nothing when origin/nx2 already has a release (for the timer)
# The tag is build-<commit count of origin/nx2>: it grows with every push, and stays far above
# upstream Lichii's own build-N tags. Builds from a separate worktree, so the working tree you
# edit in is never touched.
set -euo pipefail
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
repo=${LICHII_DECK_REPO:-Tost-1/Lichii2Deck}
cache=${LICHII_DECK_CACHE:-$HOME/.cache/lichii2deck}
wt=$cache/worktree

mkdir -p "$cache"
exec 9> "$cache/release.lock"
if ! flock -n 9; then
  echo "another release is building"
  exit 0
fi

git -C "$root" fetch -q origin nx2
sha=$(git -C "$root" rev-parse origin/nx2)
tag=build-$(git -C "$root" rev-list --count "$sha")

if gh release view "$tag" -R "$repo" > /dev/null 2>&1; then
  [ "${1:-}" = --if-new ] && exit 0
  echo "$tag already released for $(git -C "$root" rev-parse --short "$sha")"
  exit 0
fi

if [ -d "$wt" ]; then
  git -C "$wt" checkout -q --detach "$sha"
else
  git -C "$root" worktree add -q --detach "$wt" "$sha"
fi
git -C "$wt" submodule update -q --init --recursive 2>/dev/null || true
# The worktree is detached, so the version line would read HEAD-<tag>; name the branch as CI does.
printf 'nx2\n' > "$wt/GIT-REFSPEC"
printf '%s\n' "$sha" > "$wt/GIT-COMMIT"

echo "building $tag ($sha)"
bash "$wt/tools/deck/build.sh" "$tag"

asset=$wt/out/deck/lichii-linux-x86_64.AppImage
# Notes list the commits since the previous release (the last 20 when there is none).
range=(-20 "$sha")
prev=$(gh release list -R "$repo" --limit 1 --json tagName --jq '.[0].tagName // empty')
if [ -n "$prev" ]; then
  prev_sha=$(gh api "repos/$repo/commits/$prev" --jq .sha 2> /dev/null || true)
  if [ -n "$prev_sha" ] && git -C "$root" cat-file -e "$prev_sha^{commit}" 2> /dev/null; then
    range=("$prev_sha..$sha")
  fi
fi
notes=$(git -C "$root" log --format='- %s' "${range[@]}")
gh release create "$tag" "$asset" -R "$repo" --target "$sha" \
  --title "Lichii2Deck $tag ($(git -C "$root" rev-parse --short "$sha"))" \
  --notes "Built on viking from nx2 $sha.

Recent commits:
$notes"
echo "released $tag"
