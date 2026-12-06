// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <utility>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/memory_manager.h"

namespace VideoCommon::Nx2Xlate {

/// EDEN_NX2_XLATE_VERIFY=1: every memo hit is compared with the uncached answer; the counts go
/// to the log every 10 s. Read by VideoCore::CreateGPU, after the frontend loaded its switches.
[[nodiscard]] inline bool VerifySwitchSet() {
    const char* value = std::getenv("EDEN_NX2_XLATE_VERIFY");
    return value != nullptr && value[0] == '1';
}

inline bool g_verify = VerifySwitchSet();

inline void ReadSwitch() {
    g_verify = VerifySwitchSet();
}

[[nodiscard]] inline bool Verify() {
    return g_verify;
}

struct Counters {
    std::atomic<u64> hits{};
    std::atomic<u64> misses{};
    std::atomic<u64> mismatches{};
    std::atomic<s64> next_report{};
};

inline Counters g_counters;

/// Logs the counts every 10 s while verifying.
inline void Report() {
    const s64 now = std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    s64 due = g_counters.next_report.load(std::memory_order_relaxed);
    if (now < due || !g_counters.next_report.compare_exchange_strong(due, now + 10)) {
        return;
    }
    if (due == 0) {
        return; // The first call only starts the interval
    }
    LOG_INFO(HW_GPU, "Translation memo verify: {} hits, {} misses, {} mismatches (must be 0)",
             g_counters.hits.load(std::memory_order_relaxed),
             g_counters.misses.load(std::memory_order_relaxed),
             g_counters.mismatches.load(std::memory_order_relaxed));
}

/// What the owed check of one constant buffer slot asked and found, until a map changes
/// (MapSerial) or an owed word does (the owed set's version). The device ranges of the buffer
/// are the translation the check walks; the answer is kept beside them. A flat table indexed by
/// slot: a hit is a few compares, a miss costs what the check did before.
class CbufOwedMemo {
public:
    static constexpr size_t Slots = 128;
    static constexpr u32 MaxRanges = 3;

    /// Whether [gpu_addr, +size) of `memory`, which is the constant buffer of `slot`, holds a
    /// word `owes(device_addr, size)` says is owed. `version` changes with the owed set.
    template <typename Owes>
    [[nodiscard]] bool Owed(size_t slot, const Tegra::MemoryManager& memory, GPUVAddr gpu_addr,
                            u64 size, u64 version, Owes&& owes) {
        Entry& entry = entries[slot % Slots];
        const u64 serial = memory.MapSerial();
        const size_t id = memory.GetID() + 1;
        if (entry.id == id && entry.serial == serial && entry.gpu_addr == gpu_addr &&
            entry.size == size && entry.count <= MaxRanges) {
            if (entry.version != version) {
                entry.owes = Walk(entry, owes);
                entry.version = version;
            }
            if (g_verify) {
                Check(entry, memory, owes);
            }
            return entry.owes;
        }
        if (g_verify) {
            g_counters.misses.fetch_add(1, std::memory_order_relaxed);
            Report();
        }
        const auto ranges = memory.GetSubmappedDeviceRange(gpu_addr, size);
        entry.id = id;
        entry.serial = serial;
        entry.gpu_addr = gpu_addr;
        entry.size = size;
        entry.version = version;
        entry.count = static_cast<u32>(ranges.size());
        if (ranges.size() > MaxRanges) {
            // Too many to keep: this slot answers the long way each time.
            for (const auto& [device_addr, bytes] : ranges) {
                if (owes(device_addr, bytes)) {
                    return true;
                }
            }
            return false;
        }
        for (u32 i = 0; i < entry.count; ++i) {
            entry.ranges[i] = ranges[i];
        }
        entry.owes = Walk(entry, owes);
        return entry.owes;
    }

private:
    struct Entry {
        size_t id{};
        u64 serial{};
        GPUVAddr gpu_addr{};
        u64 size{};
        u64 version{};
        u32 count{};
        bool owes{};
        std::array<std::pair<DAddr, size_t>, MaxRanges> ranges{};
    };

    template <typename Owes>
    static bool Walk(const Entry& entry, Owes& owes) {
        for (u32 i = 0; i < entry.count; ++i) {
            if (owes(entry.ranges[i].first, entry.ranges[i].second)) {
                return true;
            }
        }
        return false;
    }

    /// A hit, compared with the page walk and the owed set as they are now.
    template <typename Owes>
    static void Check(const Entry& entry, const Tegra::MemoryManager& memory, Owes& owes) {
        g_counters.hits.fetch_add(1, std::memory_order_relaxed);
        const auto fresh = memory.GetSubmappedDeviceRangeUncached(entry.gpu_addr, entry.size);
        bool same = fresh.size() == entry.count;
        bool fresh_owes = false;
        for (size_t i = 0; i < fresh.size(); ++i) {
            if (same && i < entry.count && fresh[i] != entry.ranges[i]) {
                same = false;
            }
            fresh_owes = fresh_owes || owes(fresh[i].first, fresh[i].second);
        }
        if (!same || fresh_owes != entry.owes) {
            if (g_counters.mismatches.fetch_add(1, std::memory_order_relaxed) < 16) {
                LOG_ERROR(HW_GPU,
                          "Translation memo verify: {:#x}+{:#x} kept {} ranges (owes {}), now "
                          "{} (owes {})",
                          entry.gpu_addr, entry.size, entry.count, entry.owes, fresh.size(),
                          fresh_owes);
            }
        }
        Report();
    }

    std::array<Entry, Slots> entries{};
};

} // namespace VideoCommon::Nx2Xlate
