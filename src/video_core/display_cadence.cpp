// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <cstdlib>
#include <mutex>

#include "common/logging.h"
#include "video_core/display_cadence.h"

namespace VideoCore::DisplayCadence {

namespace {

struct State {
    std::mutex mutex; ///< the estimator (the present wait thread; Note only)
    Estimator estimator;
    std::optional<Clock::time_point> window_start;
    std::atomic<bool> wanted{};
    std::atomic<std::int64_t> period_ns{};
    std::atomic<std::int64_t> correction_ns{};
    double logged_period{}; ///< the period last logged
};

State& GetState() {
    static State state;
    return state;
}

} // Anonymous namespace

void SetWanted(bool wanted) {
    GetState().wanted.store(wanted, std::memory_order_relaxed);
}

bool Wanted() {
    return GetState().wanted.load(std::memory_order_relaxed);
}

std::optional<Window> Note(Clock::time_point queued, Clock::time_point shown) {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    const char* const hz = std::getenv("EDEN_NX2_NVN_DISPLAY_HZ");
    state.estimator.ForceRate(hz != nullptr ? std::atof(hz) : 0.0);
    // (125: above 120 Hz, a rate must be seen whole; 0: any rate, as before)
    const char* const max_hz = std::getenv("EDEN_NX2_NVN_DISPLAY_MAX_HZ");
    state.estimator.LimitRate(max_hz != nullptr && *max_hz != '\0' ? std::atof(max_hz) : 125.0);
    const double correction = state.estimator.Note(queued, shown);
    const double period = state.estimator.PeriodNs();
    if (period > 0 && std::abs(period - state.logged_period) > 0.02 * period) {
        LOG_INFO(Render_Vulkan, "NVN direct: the display's refresh is {:.2f} Hz ({}, was {:.2f} Hz)",
                 1e9 / period,
                 hz != nullptr && *hz != '\0' ? "EDEN_NX2_NVN_DISPLAY_HZ" : "learned from present waits",
                 state.logged_period > 0 ? 1e9 / state.logged_period : 0.0);
        state.logged_period = period;
    }
    state.period_ns.store(static_cast<std::int64_t>(period), std::memory_order_relaxed);
    if (correction != 0.0) {
        // (pending until the pacer takes it, at most a period either way)
        const auto limit = static_cast<std::int64_t>(period);
        std::int64_t pending = state.correction_ns.load(std::memory_order_relaxed);
        std::int64_t next;
        do {
            next = std::clamp<std::int64_t>(pending + static_cast<std::int64_t>(correction), -limit,
                                            limit);
        } while (!state.correction_ns.compare_exchange_weak(pending, next,
                                                            std::memory_order_relaxed));
    }
    if (!state.window_start) {
        state.window_start = shown;
    }
    if (shown - *state.window_start < std::chrono::seconds{10}) {
        return std::nullopt;
    }
    state.window_start = shown;
    return state.estimator.Take();
}

std::chrono::nanoseconds Period() {
    return std::chrono::nanoseconds{GetState().period_ns.load(std::memory_order_relaxed)};
}

std::chrono::nanoseconds TakeCorrection() {
    return std::chrono::nanoseconds{GetState().correction_ns.exchange(0, std::memory_order_relaxed)};
}

} // namespace VideoCore::DisplayCadence
