#!/usr/bin/env bash
# Install the systemd user timer that publishes a Deck release for every new origin/nx2 commit.
# Usage: tools/deck/setup-viking.sh [--remove]
# Logs: journalctl --user -u lichii2deck-release
set -euo pipefail
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
units=$HOME/.config/systemd/user

if [ "${1:-}" = --remove ]; then
  systemctl --user disable --now lichii2deck-release.timer 2>/dev/null || true
  for unit in lichii2deck-release.service lichii2deck-release.timer; do
    [ -f "$units/$unit" ] && mv "$units/$unit" "$units/$unit.removed"
  done
  systemctl --user daemon-reload
  echo "timer removed"
  exit 0
fi

mkdir -p "$units"
cat > "$units/lichii2deck-release.service" <<EOF
[Unit]
Description=Build and publish a Lichii2Deck release for a new origin/nx2 commit

[Service]
Type=oneshot
ExecStart=/usr/bin/bash $root/tools/deck/release.sh --if-new
Nice=19
IOSchedulingClass=idle
CPUWeight=idle
EOF
cat > "$units/lichii2deck-release.timer" <<EOF
[Unit]
Description=Check origin/nx2 for a new Lichii2Deck release every 10 minutes

[Timer]
OnBootSec=5min
OnUnitInactiveSec=10min

[Install]
WantedBy=timers.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now lichii2deck-release.timer
systemctl --user list-timers lichii2deck-release.timer --no-pager
