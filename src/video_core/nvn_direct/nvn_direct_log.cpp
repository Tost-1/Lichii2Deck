// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The front end's and the replay's log lines (dm.h LOG, VLOG, VRED, die) in Lichii's log, class
// Render.NvnDirect, with their text as upstream writes it ("[dm] ...").

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "common/logging.h"
#include "common/settings.h"
#include "video_core/oot_network.h"

extern "C" void dm_log(const char* file, int line, const char* func, const char* fmt, ...) {
    // Upstream's prefixes: "[dm] [RED] ..." marks what does not work as the game expects,
    // "[dm] FATAL ..." precedes an abort.
    const char* tag = fmt + (std::strncmp(fmt, "[dm] ", 5) == 0 ? 5 : 0);
    const auto level = std::strncmp(tag, "FATAL", 5) == 0   ? Common::Log::Level::Critical
                       : std::strncmp(tag, "[RED]", 5) == 0 ? Common::Log::Level::Error
                                                            : Common::Log::Level::Info;
    if (!Common::Log::IsLevelEnabled(Common::Log::Class::Render_NvnDirect, level))
        return;
    char buffer[1024];
    va_list args;
    va_start(args, fmt);
    va_list again;
    va_copy(again, args);
    const int length = std::vsnprintf(buffer, sizeof(buffer), fmt, args);
    va_end(args);
    std::string text;
    const char* message = buffer;
    if (length >= static_cast<int>(sizeof(buffer))) {
        text.resize(static_cast<std::size_t>(length));
        std::vsnprintf(text.data(), text.size() + 1, fmt, again);
        message = text.c_str();
    }
    va_end(again);
    Common::Log::FmtLogMessage(Common::Log::Class::Render_NvnDirect, level, file,
                               static_cast<unsigned>(line), func, "{}", message);
}

// Ocarina of Time's "No sharpening" anti-aliasing setting for the Direct NVN replay (vka_draw.c oot_bypass):
// 1 chosen, 0 Game chosen in the game's own settings (or another game), -1 no choice (the global default, Game),
// which the replay decides by the GPU
extern "C" int fritchii_oot_no_sharpening(void) {
    if (Settings::GetCurrentProgramID() != VideoCommon::OotNetwork::ProgramId) return 0;
    const auto& setting = Settings::values.oot_anti_aliasing;
    if (setting.GetValue() == Settings::OotAntiAliasing::NoSharpening) return 1;
    return setting.UsingGlobal() && setting.GetValue() == setting.GetDefault() ? -1 : 0;
}

// Ocarina of Time's movies: the bilinear copy in place of the game's movie network, as the normal
// renderer always draws them (kepler_compute.cpp) and upstream's Automatic picks for the replay,
// whose tensor operations are emulated (the Deck: about 100 ms of GPU a title screen frame).
// EDEN_NX2_NVN_OOT_MOVIE_COPY=0 runs the game's network; EDEN_NX2_OOT_MOVIE_NETWORK=0/1 overrides both
extern "C" int fritchii_oot_movie_bilinear(void) {
    if (Settings::GetCurrentProgramID() != VideoCommon::OotNetwork::ProgramId) return 0;
    const char* const env = std::getenv("EDEN_NX2_OOT_MOVIE_NETWORK");
    if (env != nullptr && (env[0] == '0' || env[0] == '1')) return env[0] == '0';
    const char* const copy = std::getenv("EDEN_NX2_NVN_OOT_MOVIE_COPY");
    return copy == nullptr || copy[0] != '0';
}

// Ocarina of Time is running (the replay's defaults for it, such as vka_imgmem.c's image memory made ahead)
extern "C" int fritchii_oot_title(void) {
    return Settings::GetCurrentProgramID() == VideoCommon::OotNetwork::ProgramId;
}

// Ocarina of Time's fog: its readers' light colours as the game submitted them (vka_draw.c fog_bind);
// EDEN_NX2_OOT_FOG_SNAPSHOT=0 turns it off
extern "C" int fritchii_oot_fog_snapshot(void) {
    if (Settings::GetCurrentProgramID() != VideoCommon::OotNetwork::ProgramId) return 0;
    const char* const env = std::getenv("EDEN_NX2_OOT_FOG_SNAPSHOT");
    return env == nullptr || env[0] != '0';
}

// The replay's stall attribution hook (upstream PR #2369, Fritchii's hitch line); Lichii has no
// hitch logger, so it is a no-op
extern "C" void fritchii_hitch_add(int, unsigned long long) {}
