# AGENTS

See `docs/Coding.md` for technical coding guidance.

Keep comments to a reasonable level. Do not overexplain or add/remove comments from unrelated parts of the codebase.

## Game bug reports

Users report game bugs with Lichii logs (`eden_log.txt`, `eden_log.txt.old`). Each `Booting game: <program id>` line starts a session; the build is on the first line (`Lichii Version: ... | nx2-<sha>`). Known program ids:

| Program id | Game |
|---|---|
| 040074A01BF12000 | Donkey Kong Bananza |
| 040077201BE50000 | Kirby Air Riders |
| 04007C6028AA8000 | Yoshi and the Mysterious Book (demo) |
| 0400D4201C6EA000 | Mario Tennis Fever |
| 0400E88025B1A000 | Star Fox |
| 04007EF01F8AE000 | Fire Emblem: Fortune's Weave |
| 0400C3F00006E000 | Mario Kart World |
| 04008E001F098000 | Nintendo Switch Sports Resort |
| 0400A3A01EE4C000 | Pokémon Pokopia |
| 0400A4802437E000 | Drag x Drive Global Jam |
| 040041E0212AE000 | Fast Fusion |
| 04008A90274EC000 | Minecraft Switch 2 Edition |
| 04005B902517C000 | Kirby Air Riders Global Test Ride |
| 040057C02159A000 | Nintendo Switch 2 Welcome Tour |
| 040004F027560000 | Orbitals Global Friends Pass |
| 0400380020056000 | Raiders |
| 0400D1D02399A000 | The Duskbloods network test |
| 0400486024DEC000 | The Legend of Zelda: Ocarina of Time |
| 0400245021D2C000 | Yoshi and the Mysterious Book |
| 0400DDB020648000 | Cyberpunk 2077: Ultimate Edition |
| 0100606026F12000 | Final Fantasy Resonance |
| 0100B8A026F14000 | Final Fantasy Resonance (1.0.1) |
| 0100EA80032EA000 | New Super Mario Bros. U Deluxe (Switch 1) |
| 010019A01E2F2000 | Metroid Prime 4: Beyond - Nintendo Switch 2 Edition |
| 0100152000022000 | Mario Kart 8 Deluxe (Switch 1) |
| 040032B023CA4000 | Orbitals |
| 0400921025B32000 | Sonic Frontiers (Switch 2 Edition) |
| 04003F40232DE000 | Hyrule Warriors: Age of Imprisonment |
| 010015100B514000 | Super Mario Bros. Wonder (Switch 1) |
| 040015100B514001 | Super Mario Bros. Wonder - Nintendo Switch 2 Edition + Meetup in Bellabel Park |
| 01004D300C5AE000 | Kirby and the Forgotten Land (Switch 1) |
| 04004D300C5AE001 | Kirby and the Forgotten Land - Nintendo Switch 2 Edition |
| 01007EF00011E000 | The Legend of Zelda: Breath of the Wild (Switch 1) |
| 01008DD013200000 | Ori and the Will of the Wisps (Switch 1) |
| 0100F2C0115B6000 | The Legend of Zelda: Tears of the Kingdom (Switch 1) |
| 0400F2C0115B6001 | The Legend of Zelda: Tears of the Kingdom - Nintendo Switch 2 Edition |
| 01006D0017F7A000 | Mario & Luigi: Brothership (Switch 1) |
| 010051F0207B2000 | Tomodachi Life: Living the Dream (Switch 1) |
| 01006BB00C6F0000 | The Legend of Zelda: Link's Awakening (Switch 1) |
| 01002DA013484000 | The Legend of Zelda: Skyward Sword HD (Switch 1) |
| 01003EC027CC8000 | Deep Rock Galactic: Survivor (Switch 1) |
| 01006F8002326000 | Animal Crossing: New Horizons (Switch 1) |
| 01001F5010DFA000 | Pokémon Legends: Arceus (Switch 1) |
| 01006A800016E000 | Super Smash Bros. Ultimate (Switch 1) |
| 01003BC0000A0000 | Splatoon 2 (US) |
| 0100F8F0000A2000 | Splatoon 2 (EU) |
| 01003C700009C000 | Splatoon 2 (JP) |
| 0100C2500FC20000 | Splatoon 3 (all regions) |
| 01005D2011EA8000 | Kingdom Hearts: Melody of Memory (Switch 1) |
| 0100F43008C44000 | Pokémon Legends Z-A |
| 0400FF500E34A001 | Xenoblade Chronicles: Definitive Edition - Nintendo Switch 2 Edition |
| 0400E95004038001 | Xenoblade Chronicles 2 - Nintendo Switch 2 Edition |
| 0400453019AA8001 | Xenoblade Chronicles X: Definitive Edition - Nintendo Switch 2 Edition |
| 04003DC020784000 | Shine Post: Be Your Idol! |

Add ids here when a report identifies a new game.

## Upstream

Lichii2Deck is a fork of [Lichii](https://github.com/zortos293/Lichii) (`nx2` branch), itself a fork of [Eglantine](https://github.com/Djihads80/Eglantine). Most fixes land in Lichii first, so check there before writing one. Do not guess, and do not rewrite a fix upstream already has.

1. Once per clone: `git remote add lichii https://github.com/zortos293/Lichii.git && git fetch lichii`. Add Eglantine as `eglantine` the same way when a symptom predates Lichii.
2. Check `lichii/nx2`, open and closed PRs, unmerged branches and issues for the game and symptom (`gh pr list -R zortos293/Lichii --state all`, `gh issue list -R zortos293/Lichii --state all`, `gh pr diff <n>`). Read the diffs, not only the titles.
3. If `nx2` is behind `lichii/nx2`, merge it first. Port an existing upstream fix before writing a new one, and cite its PR or commit.
4. Write a new fix only when nothing upstream addresses the root cause the log shows.

Upstream edits its own `AGENTS.md` often. When a merge conflicts here, keep this file and take only new program ids from theirs. New debugging switches go in `docs/nx2/debug-tools.md`.

## Debugging

`docs/nx2/debug-tools.md` lists the live debug server, RenderDoc use and every `EDEN_NX2_*` diagnostic switch by symptom. Read it before guessing at a graphics, timing or crash bug. Bug bundles, GPU traces, shader dumps, caches and RenderDoc captures hold game data: keep them private.

## Builds

- `tools/deck/build.sh` builds `out/deck/lichii-linux-x86_64.AppImage` in an Ubuntu 24.04 podman container (`tools/deck/Containerfile`, the base upstream CI uses), so the AppImage runs on SteamOS's older glibc. Never ship a binary built on a newer host toolchain. Use it for compile checks too; the build tree and ccache persist in `~/.cache/lichii2deck`.
- `tools/deck/release.sh` builds the pushed `origin/nx2` commit in a separate worktree and publishes it as release `build-<commit count>`; `tools/deck/setup-viking.sh` installs a systemd user timer that runs it for every new commit. A Steam Deck installed with `tools/deck/install-on-deck.sh` is offered the update at Lichii's next start (Help > Restore Previous Version goes back).

## Toggles and merging

- Experiment switches (env flags that pick between candidate fixes) never merge to nx2. A proven fix ships as unconditional behaviour, and a disproven one is dropped.
- Diagnostic tools (frame dump, `EDEN_NX2_REJECT_HASH`, traces, the debug server) stay in nx2, off unless their variable is set.
