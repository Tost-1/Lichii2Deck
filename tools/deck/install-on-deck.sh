#!/usr/bin/env bash
# One-time install on the Steam Deck (Desktop Mode, Konsole):
#   curl -fsSL https://raw.githubusercontent.com/Tost-1/Lichii2Deck/nx2/tools/deck/install-on-deck.sh | bash
# Downloads the newest release to ~/Applications/Lichii2Deck.AppImage, adds a menu entry and a
# Steam shortcut for Game Mode. Run it again to reinstall the newest build by hand. Later builds
# arrive through Lichii's own updater, which replaces this file and keeps the previous one for
# Help > Restore Previous Version.
set -euo pipefail
repo=${LICHII_DECK_REPO:-Tost-1/Lichii2Deck}
dest=$HOME/Applications/Lichii2Deck.AppImage

url=$(curl -fsSL "https://api.github.com/repos/$repo/releases/latest" |
  grep -o '"browser_download_url": *"[^"]*lichii-linux-x86_64\.AppImage"' | head -1 | cut -d'"' -f4)
if [ -z "$url" ]; then
  echo "error: no lichii-linux-x86_64.AppImage in the latest release of $repo" >&2
  exit 1
fi

mkdir -p "$HOME/Applications" "$HOME/.local/share/applications"
echo "downloading $url"
curl -fL --progress-bar -o "$dest.part" "$url"
chmod +x "$dest.part"
mv -f "$dest.part" "$dest"

cat > "$HOME/.local/share/applications/lichii2deck.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Lichii2Deck
Exec=$dest
Icon=io.github.zortos293.lichii
Categories=Game;Emulator;
EOF

if command -v steamos-add-to-steam > /dev/null && [ ! -e "$HOME/.local/share/lichii2deck.added" ]; then
  steamos-add-to-steam "$dest" && touch "$HOME/.local/share/lichii2deck.added"
fi
echo "installed $dest"
