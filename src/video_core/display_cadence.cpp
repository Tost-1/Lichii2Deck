// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string>
#include <utility>

#include <fmt/format.h>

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
    std::atomic<std::int64_t> edge_ns{}; ///< WindowEdge, 0 while not known
    std::atomic<int> grid{};
    double logged_period{}; ///< the period last logged
    std::mutex counts_mutex;
    GridCounts counts;
};

State& GetState() {
    static State state;
    return state;
}

/// Adds a correction to the pending ones (until the pacer takes them, at most a period either way).
void Pend(State& state, double correction, double period) {
    if (correction == 0.0) {
        return;
    }
    const auto limit = static_cast<std::int64_t>(period);
    std::int64_t pending = state.correction_ns.load(std::memory_order_relaxed);
    std::int64_t next;
    do {
        next = std::clamp<std::int64_t>(pending + static_cast<std::int64_t>(correction), -limit,
                                        limit);
    } while (!state.correction_ns.compare_exchange_weak(pending, next, std::memory_order_relaxed));
}

} // Anonymous namespace

void SetWanted(bool wanted) {
    GetState().wanted.store(wanted, std::memory_order_relaxed);
}

bool Wanted() {
    return GetState().wanted.load(std::memory_order_relaxed);
}

std::optional<Window> Note(Clock::time_point queued, Clock::time_point shown, bool correct) {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    const char* const hz = std::getenv("EDEN_NX2_NVN_DISPLAY_HZ");
    state.estimator.ForceRate(hz != nullptr ? std::atof(hz) : 0.0);
    // (125: above 120 Hz, a rate must be seen whole; 0: any rate, as before)
    const char* const max_hz = std::getenv("EDEN_NX2_NVN_DISPLAY_MAX_HZ");
    state.estimator.LimitRate(max_hz != nullptr && *max_hz != '\0' ? std::atof(max_hz) : 125.0);
    const double correction = state.estimator.Note(queued, shown, correct);
    const double period = state.estimator.PeriodNs();
    if (period > 0 && std::abs(period - state.logged_period) > 0.02 * period) {
        LOG_INFO(Render_Vulkan, "NVN direct: the display's refresh is {:.2f} Hz ({}, was {:.2f} Hz)",
                 1e9 / period,
                 hz != nullptr && *hz != '\0' ? "EDEN_NX2_NVN_DISPLAY_HZ" : "learned from present waits",
                 state.logged_period > 0 ? 1e9 / state.logged_period : 0.0);
        state.logged_period = period;
    }
    state.period_ns.store(static_cast<std::int64_t>(period), std::memory_order_relaxed);
    const auto edge = state.estimator.WindowEdge();
    state.edge_ns.store(
        edge ? std::chrono::duration_cast<std::chrono::nanoseconds>(edge->time_since_epoch()).count()
             : 0,
        std::memory_order_relaxed);
    Pend(state, correction, period);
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

std::optional<Clock::time_point> WindowEdge() {
    const std::int64_t edge = GetState().edge_ns.load(std::memory_order_relaxed);
    if (edge == 0) {
        return std::nullopt;
    }
    return Clock::time_point{
        std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds{edge})};
}

std::chrono::nanoseconds TakeCorrection() {
    return std::chrono::nanoseconds{GetState().correction_ns.exchange(0, std::memory_order_relaxed)};
}

void AddCorrection(std::chrono::nanoseconds correction) {
    State& state = GetState();
    Pend(state, static_cast<double>(correction.count()),
         static_cast<double>(state.period_ns.load(std::memory_order_relaxed)));
}

void SetGrid(int periods) {
    GetState().grid.store(periods, std::memory_order_relaxed);
}

int Grid() {
    return GetState().grid.load(std::memory_order_relaxed);
}

void CountGrid(const GridSlots::Step& step, std::chrono::nanoseconds held) {
    State& state = GetState();
    std::scoped_lock lock{state.counts_mutex};
    GridCounts& counts = state.counts;
    if (step.restarted) {
        ++counts.restarts;
    } else if (step.moved > 0) {
        ++counts.moved;
        counts.vblanks += static_cast<std::uint64_t>(step.moved);
    } else {
        ++counts.met;
    }
    if (held.count() > 0) {
        ++counts.held;
        counts.held_time += held;
    }
}

GridCounts TakeGridCounts() {
    State& state = GetState();
    std::scoped_lock lock{state.counts_mutex};
    return std::exchange(state.counts, GridCounts{});
}

namespace {

/// A frame on its way to the display, for EDEN_NX2_NVN_PACE_TRACE.
struct TraceEntry {
    std::uint64_t id{};
    Clock::time_point started, presented, present, taken, requested, gpu_done, arrived, queued;
    std::optional<GridSlots::Step> step;
};

struct Trace {
    std::atomic<int> left{};
    std::mutex mutex;
    std::array<TraceEntry, 16> entries{};
    std::optional<Clock::time_point> last_shown;
};

Trace& GetTrace() {
    static Trace trace;
    return trace;
}

/// The entry of frame `id`, a new one if it has none (an older frame's is overwritten).
TraceEntry& EntryOf(Trace& trace, std::uint64_t id) {
    TraceEntry& entry = trace.entries[id % trace.entries.size()];
    if (entry.id != id) {
        entry = TraceEntry{.id = id};
    }
    return entry;
}

} // Anonymous namespace

void ArmTrace(int frames) {
    Trace& trace = GetTrace();
    const int n = std::clamp(frames, 0, 3600);
    {
        std::scoped_lock lock{trace.mutex};
        trace.entries = {};
        trace.last_shown.reset();
    }
    trace.left.store(n, std::memory_order_relaxed);
    if (n > 0) {
        LOG_INFO(Render_Vulkan,
                 "NVN direct: pace trace of the next {} frames (EDEN_NX2_NVN_PACE_TRACE); times in "
                 "ms from the opening of the frame's slot on the display's grid, or from its queue "
                 "to the swapchain when not on the grid",
                 n);
    }
}

bool Tracing() {
    return GetTrace().left.load(std::memory_order_relaxed) > 0;
}

void TraceGame(std::uint64_t id, Clock::time_point started, Clock::time_point presented,
               Clock::time_point present, Clock::time_point taken, Clock::time_point requested) {
    if (!Tracing()) {
        return;
    }
    Trace& trace = GetTrace();
    std::scoped_lock lock{trace.mutex};
    TraceEntry& entry = EntryOf(trace, id);
    entry.started = started;
    entry.presented = presented;
    entry.present = present;
    entry.taken = taken;
    entry.requested = requested;
}

void TraceGpuDone(std::uint64_t id, Clock::time_point done) {
    if (!Tracing()) {
        return;
    }
    Trace& trace = GetTrace();
    std::scoped_lock lock{trace.mutex};
    EntryOf(trace, id).gpu_done = done;
}

void TracePresenter(std::uint64_t id, Clock::time_point arrived,
                    const std::optional<GridSlots::Step>& step) {
    if (!Tracing()) {
        return;
    }
    Trace& trace = GetTrace();
    std::scoped_lock lock{trace.mutex};
    TraceEntry& entry = EntryOf(trace, id);
    entry.arrived = arrived;
    entry.step = step;
}

void TraceQueued(std::uint64_t id, Clock::time_point queued) {
    if (!Tracing()) {
        return;
    }
    Trace& trace = GetTrace();
    std::scoped_lock lock{trace.mutex};
    EntryOf(trace, id).queued = queued;
}

void TraceShown(std::uint64_t id, std::optional<Clock::time_point> shown) {
    if (!Tracing()) {
        return;
    }
    Trace& trace = GetTrace();
    std::scoped_lock lock{trace.mutex};
    const TraceEntry& entry = EntryOf(trace, id);
    if (entry.queued == Clock::time_point{}) {
        return;
    }
    if (trace.left.fetch_sub(1, std::memory_order_relaxed) <= 0) {
        trace.left.store(0, std::memory_order_relaxed);
        return;
    }
    const Clock::time_point origin = entry.step ? entry.step->open : entry.queued;
    // (an event not seen for this frame: "-")
    const auto at = [origin](Clock::time_point t) {
        return t == Clock::time_point{}
                   ? std::string{"-"}
                   : fmt::format("{:+.1f}",
                                 std::chrono::duration<double, std::milli>(t - origin).count());
    };
    const double period = static_cast<double>(GetState().period_ns.load(std::memory_order_relaxed));
    std::string interval = "-";
    if (shown && trace.last_shown && period > 0) {
        interval = fmt::format(
            "{:.2f}",
            std::chrono::duration<double, std::nano>(*shown - *trace.last_shown).count() / period);
    }
    if (shown) {
        trace.last_shown = shown;
    }
    const std::string grid = !entry.step             ? std::string{"not on the grid"}
                             : entry.step->restarted ? std::string{"slots started again"}
                             : entry.step->moved > 0
                                 ? fmt::format("slots moved on {} vblanks", entry.step->moved)
                                 : std::string{"slot met"};
    LOG_INFO(Render_Vulkan,
             "NVN direct: pace trace frame {}: game frame start {}, its present {}, the next "
             "present {}, frame taken {}, composite requested {}, GPU done {}, at the presenter "
             "{}, queued {}, shown {}; {} vblanks after the frame shown before; {}",
             id, at(entry.started), at(entry.presented), at(entry.present), at(entry.taken),
             at(entry.requested), at(entry.gpu_done), at(entry.arrived), at(entry.queued),
             shown ? at(*shown) : std::string{"not waited for"}, interval, grid);
}

} // namespace VideoCore::DisplayCadence
