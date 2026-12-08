// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cmath>
#include <iterator>

#include <catch2/catch_test_macros.hpp>

#include "core/hle/service/nx2_present_pacer.h"
#include "video_core/display_cadence.h"

namespace {
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using VideoCore::DisplayCadence::Estimator;

constexpr double PeriodMs = 1000.0 / 90.0;
constexpr double LatchMs = 2.0; ///< a frame queued less than this before a vblank misses it

Clock::time_point At(double ms) {
    return Clock::time_point{} + std::chrono::nanoseconds{std::llround(ms * 1e6)};
}

/// A FIFO display at 90 Hz with a period of compositor latency: the vblank a frame queued at
/// `queued` ms reaches, after the one before it.
struct Display {
    double last{};
    double period = PeriodMs;
    double Show(double queued) {
        double vblank = std::ceil((queued + LatchMs) / period) * period;
        if (vblank <= last + 1e-6) {
            vblank = last + period;
        }
        last = vblank;
        return vblank + period;
    }
};
} // namespace

TEST_CASE("Direct NVN frame starts keep a cadence without the display", "[video_core][display_cadence]") {
    Service::Nx2StartPacer pacer;
    const auto start = Clock::time_point{1s};
    auto step = pacer.Advance(start, 33ms, 0ns, 0ns);
    REQUIRE(step.reset);
    REQUIRE(step.deadline == start);
    // An early present is held to the next deadline, a late one is not.
    step = pacer.Advance(start + 30ms, 33ms, 0ns, 0ns);
    REQUIRE(step.deadline == start + 33ms);
    step = pacer.Advance(start + 70ms, 33ms, 0ns, 0ns);
    REQUIRE(step.deadline == start + 66ms);
    REQUIRE_FALSE(step.reset);
    // More than an interval behind: the cadence starts again from the present.
    step = pacer.Advance(start + 140ms, 33ms, 0ns, 0ns);
    REQUIRE(step.reset);
    REQUIRE(step.deadline == start + 140ms);
}

TEST_CASE("Direct NVN frame starts keep the display's phase", "[video_core][display_cadence]") {
    Service::Nx2StartPacer pacer;
    const auto start = Clock::time_point{1s};
    const auto period = 11'111'111ns;
    const auto cadence = 33'333'333ns;
    (void)pacer.Advance(start, cadence, period, 0ns);
    // A correction moves the next deadline by that much.
    auto step = pacer.Advance(start + 20ms, cadence, period, 1ms);
    REQUIRE(step.deadline == start + cadence + 1ms);
    // Up to half a period late, the deadlines stay.
    step = pacer.Advance(start + 2 * cadence + 1ms + 5ms, cadence, period, 0ns);
    REQUIRE(step.deadline == start + 2 * cadence + 1ms);
    REQUIRE_FALSE(step.slipped);
    // Later: moved on by whole periods, within half a period of the present.
    const auto late = start + 3 * cadence + 1ms + 13ms;
    step = pacer.Advance(late, cadence, period, 0ns);
    REQUIRE(step.slipped);
    REQUIRE(step.deadline == start + 3 * cadence + 1ms + period);
    REQUIRE(step.deadline - late <= period / 2);
    REQUIRE(late - step.deadline < period / 2);
}

TEST_CASE("Direct NVN learns the display's period and bins intervals", "[video_core][display_cadence]") {
    Estimator estimator;
    Display display;
    // 30 fps on 90 Hz, unevenly: intervals of 2, 3 and 4 vblanks. The period is what they share.
    const double gaps[] = {33.3, 25.0, 41.0, 33.3, 30.0, 36.0, 24.0, 42.0};
    double queued = 1000.0;
    for (int i = 0; i < 64; ++i) {
        queued += gaps[i % 8];
        (void)estimator.Note(At(queued), At(display.Show(queued)));
    }
    REQUIRE(std::abs(estimator.PeriodNs() / 1e6 - PeriodMs) < 0.05);
    (void)estimator.Take();
    queued += 1000.0;
    display.last = 0;
    for (int i = 0; i < 10; ++i) {
        queued += 3 * PeriodMs;
        (void)estimator.Note(At(queued), At(display.Show(queued)));
    }
    const auto window = estimator.Take();
    REQUIRE(window.shown == 10);
    REQUIRE(window.vblanks[2] == 9);
}

TEST_CASE("Direct NVN phase corrections move frames to the middle of their window",
          "[video_core][display_cadence]") {
    Estimator estimator;
    estimator.ForceRate(90.0);
    Display display;
    // Every phase once, so the latch is learnt.
    double queued = 1000.0;
    for (int i = 0; i < 200; ++i) {
        queued += 3 * PeriodMs + 0.37;
        (void)estimator.Note(At(queued), At(display.Show(queued)));
    }
    REQUIRE(std::abs(estimator.Take().latch_ms - LatchMs) < 0.5);
    // Queued at a fixed phase and moved by what comes back: it settles half a period before the
    // latch, and every interval is 3 vblanks.
    double phase = 0.5; // ms after a vblank: just past the latch window's start
    for (int i = 0; i < 100; ++i) {
        queued = std::ceil(queued / PeriodMs) * PeriodMs + 2 * PeriodMs + phase;
        phase += estimator.Note(At(queued), At(display.Show(queued))) / 1e6;
    }
    const double middle = PeriodMs - LatchMs - PeriodMs / 2;
    REQUIRE(std::abs(phase - middle) < 0.6);
    const auto window = estimator.Take();
    REQUIRE(window.vblanks[2] >= 95);
}

TEST_CASE("Direct NVN keeps the display's period when present waits end half a vblank off",
          "[video_core][display_cadence]") {
    // Under gamescope runs of present waits end half a period late: intervals of n and a half
    // vblanks, whose remainder past whole periods is half a period (180 Hz on a 90 Hz display).
    const auto learn = [](double limit_hz) {
        Estimator estimator;
        estimator.LimitRate(limit_hz);
        Display display;
        const double gaps[] = {33.3, 25.0, 41.0, 33.3, 30.0, 36.0, 24.0, 42.0};
        double queued = 1000.0;
        for (int i = 0; i < 2000; ++i) {
            queued += gaps[i % 8];
            const double late = (i / 13) % 2 ? PeriodMs / 2 : 0.0;
            (void)estimator.Note(At(queued), At(display.Show(queued) + late));
        }
        return estimator.PeriodNs() / 1e6;
    };
    REQUIRE(std::abs(learn(0.0) - PeriodMs / 2) < 0.05);
    REQUIRE(std::abs(learn(125.0) - PeriodMs) < 0.05);
}

namespace {
/// 30 fps unevenly on a display of `hz` (with `before_hz` first, when given), with the default
/// rate limit: the period learned, in ns.
double LearnOn(double hz, double before_hz = 0.0) {
    Estimator estimator;
    estimator.LimitRate(125.0);
    Display display;
    const double gaps[] = {33.3, 25.0, 41.0, 33.3, 30.0, 36.0, 24.0, 42.0};
    double queued = 1000.0;
    for (const double rate : {before_hz, hz}) {
        if (rate <= 0) {
            continue;
        }
        display.period = 1000.0 / rate;
        for (int i = 0; i < 500; ++i) {
            queued += gaps[i % 8];
            (void)estimator.Note(At(queued), At(display.Show(queued)));
        }
    }
    return estimator.PeriodNs();
}
} // namespace

TEST_CASE("Direct NVN takes a learned rate near a common panel rate as that rate",
          "[video_core][display_cadence]") {
    REQUIRE(std::abs(LearnOn(90.6) - 1e9 / 90.0) < 1.0);
    REQUIRE(std::abs(LearnOn(59.5) - 1e9 / 60.0) < 1.0);
    // (no common rate: as learned)
    REQUIRE(std::abs(LearnOn(85.0) - 1e9 / 85.0) < 0.05e6);
}

TEST_CASE("Direct NVN learns the display's period again when its rate changes",
          "[video_core][display_cadence]") {
    // At 60 Hz, 90 Hz intervals of 2 and 4 vblanks leave 180 Hz past whole periods, over the limit:
    // only a common rate that fits them replaces the period.
    REQUIRE(std::abs(LearnOn(60.0) - 1e9 / 60.0) < 1.0);
    REQUIRE(std::abs(LearnOn(90.0, 60.0) - 1e9 / 90.0) < 1.0);
    REQUIRE(std::abs(LearnOn(60.0, 90.0) - 1e9 / 60.0) < 1.0);
}

TEST_CASE("Direct NVN does not take a rate that fits few of the intervals",
          "[video_core][display_cadence]") {
    // On a 90 Hz display, every 13th frame a present wait ends 0.75 vblank after the frame before
    // (8.3 ms, 120 Hz) and the next frame is back on the grid. 120 Hz fits only the intervals of 3
    // vblanks and leaves nothing over the 2 and 4 vblank ones: once taken it stayed.
    Estimator estimator;
    estimator.LimitRate(125.0);
    Display display;
    const double gaps[] = {33.3, 25.0, 41.0, 33.3, 30.0, 36.0, 24.0, 42.0};
    double queued = 1000.0;
    for (int i = 0; i < 2000; ++i) {
        queued += gaps[i % 8];
        const double shown = display.Show(queued);
        (void)estimator.Note(At(queued), At(shown));
        if (i % 13 == 12) {
            (void)estimator.Note(At(queued), At(shown + 0.75 * PeriodMs));
        }
        if (i >= 100) {
            REQUIRE(std::abs(estimator.PeriodNs() - 1e9 / 90.0) < 1.0);
        }
    }
    REQUIRE(estimator.Take().refused > 0);
}

namespace {
double Ms(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(t.time_since_epoch()).count();
}
} // namespace

TEST_CASE("Direct NVN learns where the display's vblank windows close",
          "[video_core][display_cadence]") {
    Estimator estimator;
    estimator.ForceRate(90.0);
    Display display;
    REQUIRE_FALSE(estimator.WindowEdge());
    double queued = 1000.0;
    for (int i = 0; i < 200; ++i) {
        queued += 3 * PeriodMs + 0.37;
        (void)estimator.Note(At(queued), At(display.Show(queued)));
    }
    // A frame queued less than the latch before a vblank misses it: the windows close there.
    const auto edge = estimator.WindowEdge();
    REQUIRE(edge);
    REQUIRE(std::abs(std::fmod(Ms(*edge), PeriodMs) - (PeriodMs - LatchMs)) < 0.5);
}

TEST_CASE("Direct NVN composites held to the grid keep their slots", "[video_core][display_cadence]") {
    using VideoCore::DisplayCadence::GridSlots;
    GridSlots grid;
    const double period = PeriodMs * 1e6;
    const auto edge = At(1000.0 - LatchMs);
    // The first starts the slots at the window it came in.
    auto step = grid.Place(At(1001.0), edge, period, 3);
    REQUIRE(step.restarted);
    REQUIRE(Ms(step.open) <= 1001.0);
    REQUIRE(1001.0 - Ms(step.open) < PeriodMs);
    double open = Ms(step.open);
    // Early by up to a frame, or late by up to a period: its slot, a cadence after the one before,
    // held a quarter period into its window.
    for (const double offset : {-8.0, -2.0, 0.5, 6.0, 10.5, -20.0}) {
        open += 3 * PeriodMs;
        step = grid.Place(At(open + offset), edge, period, 3);
        REQUIRE_FALSE(step.restarted);
        REQUIRE(step.moved == 0);
        REQUIRE(std::abs(Ms(step.open) - open) < 0.001);
        REQUIRE(std::abs(Ms(step.hold) - (open + PeriodMs / 4)) < 0.001);
    }
    // After its window closed: the window it came in, and the slots after it a vblank later
    // (intervals of 4 then 3, not 4 then 2).
    open += 3 * PeriodMs;
    step = grid.Place(At(open + 13.0), edge, period, 3);
    REQUIRE(step.moved == 1);
    REQUIRE(std::abs(Ms(step.open) - (open + PeriodMs)) < 0.001);
    open += PeriodMs + 3 * PeriodMs;
    step = grid.Place(At(open - PeriodMs - 1.0), edge, period, 3);
    REQUIRE_FALSE(step.restarted);
    REQUIRE(step.moved == 0);
    REQUIRE(std::abs(Ms(step.open) - open) < 0.001);
    REQUIRE(step.correction > 0); // (early: the frame starts move later)
    // A frame or more late: the slots start again.
    open += 3 * PeriodMs;
    step = grid.Place(At(open + 3 * PeriodMs + 1.0), edge, period, 3);
    REQUIRE(step.restarted);
}

TEST_CASE("Direct NVN grid corrections bring composites to their window's opening",
          "[video_core][display_cadence]") {
    using VideoCore::DisplayCadence::GridSlots;
    GridSlots grid;
    const double period = PeriodMs * 1e6;
    const auto edge = At(500.0);
    double phase = 7.0; // ms after the cadence's start the composites reach the presenter
    double arrival = 0.0;
    GridSlots::Step step{};
    for (int i = 0; i < 60; ++i) {
        arrival = 1000.0 + 3 * PeriodMs * i + phase;
        step = grid.Place(At(arrival), edge, period, 3);
        REQUIRE(step.moved == 0);
        phase += step.correction / 1e6;
    }
    REQUIRE(std::abs(arrival - Ms(step.open)) < 0.2);
}

TEST_CASE("Direct NVN composites held to the grid show every 3 vblanks",
          "[video_core][display_cadence]") {
    using VideoCore::DisplayCadence::GridSlots;
    Estimator estimator;
    estimator.ForceRate(90.0);
    Display display;
    double queued = 1000.0;
    for (int i = 0; i < 200; ++i) {
        queued += 3 * PeriodMs + 0.37;
        (void)estimator.Note(At(queued), At(display.Show(queued)));
    }
    const auto edge = estimator.WindowEdge();
    REQUIRE(edge);
    // Composites up to 5 ms early and 8 ms late around their window's opening: without the
    // grid the early ones would show a vblank early.
    GridSlots grid;
    const double jitter[] = {1.0, -5.0, 3.0, 8.0, -2.0, 6.0, -4.0, 0.5};
    // (a window's opening, well after the frames above)
    const double base =
        std::ceil(Ms(*edge) / PeriodMs + 100) * PeriodMs + std::fmod(Ms(*edge), PeriodMs);
    double last = 0.0;
    for (int i = 0; i < 64; ++i) {
        const double arrival = base + 3 * PeriodMs * i + jitter[i % 8];
        const auto step = grid.Place(At(arrival), *edge, PeriodMs * 1e6, 3);
        REQUIRE(step.moved == 0);
        const double shown = display.Show(std::max(arrival, Ms(step.hold)));
        if (i > 0) {
            REQUIRE(std::abs(shown - last - 3 * PeriodMs) < 0.01);
        }
        last = shown;
    }
}

namespace {
/// Where present waits ended off the vblank they showed at, in ms: intervals of 3 vblanks at
/// 90 Hz off by up to 1.6 ms, within 60 Hz's tolerance and a third of them outside 90 Hz's.
constexpr double Jitter[] = {1.6, 0.0, 0.5, 0.1, 1.6, 0.1, 0.4, 0.2, -0.1, 0.3, 1.0, 0.3};

/// `frames` frames held to the grid: shown every 33.3 ms after `vblank` ms, the time of the last.
/// Every `late_every`th present wait ends 1.5 vblanks late (intervals of 4.5 and 1.5 vblanks,
/// which 90 Hz does not fit). `check(i)` after each.
template <typename Check>
void HeldToGrid(Estimator& estimator, double& vblank, int frames, int late_every, Check&& check) {
    for (int i = 0; i < frames; ++i) {
        vblank += 3 * PeriodMs;
        double shown = vblank + Jitter[i % std::size(Jitter)];
        if (late_every > 0 && i % late_every == late_every - 1) {
            shown += 1.5 * PeriodMs;
        }
        (void)estimator.Note(At(shown - 15.0), At(shown), false);
        check(i);
    }
}

/// 30 fps unevenly on `display` from `queued` ms: intervals of 2, 3 and 4 vblanks at 90 Hz.
void Uneven(Estimator& estimator, Display& display, double& queued, int frames) {
    const double gaps[] = {33.3, 25.0, 41.0, 33.3, 30.0, 36.0, 24.0, 42.0};
    for (int i = 0; i < frames; ++i) {
        queued += gaps[i % 8];
        (void)estimator.Note(At(queued), At(display.Show(queued)));
    }
}
} // namespace

TEST_CASE("Direct NVN keeps 90 Hz while frames held to the grid show every 3 vblanks",
          "[video_core][display_cadence]") {
    // Intervals of 3 vblanks at 90 Hz are 2 at 60 Hz and 4 at 120 Hz: no evidence for either.
    // With present waits jittered, 60 Hz's wider tolerance fitted more of them and took the
    // period every 20-60 s.
    Estimator estimator;
    estimator.LimitRate(125.0);
    Display display;
    double queued = 1000.0;
    Uneven(estimator, display, queued, 64);
    REQUIRE(std::abs(estimator.PeriodNs() - 1e9 / 90.0) < 1.0);
    double vblank = display.last;
    std::size_t changed = 0;
    HeldToGrid(estimator, vblank, 3000, 50, [&changed, &estimator](int) {
        changed += std::abs(estimator.PeriodNs() - 1e9 / 90.0) >= 1.0;
    });
    REQUIRE(changed == 0);
}

TEST_CASE("Direct NVN learns 90 Hz from frames held to the grid every 3 vblanks",
          "[video_core][display_cadence]") {
    // No rate known: an interval of 2 vblanks and one of 4, then 3 vblanks for good. The period
    // first learnt is the frames' 33.3 ms; 90 Hz fits all 60 and 120 Hz fit, and the 2 and 4.
    Estimator estimator;
    estimator.LimitRate(125.0);
    double vblank = 1000.0;
    for (const int vblanks : {3, 2, 4}) {
        vblank += vblanks * PeriodMs;
        (void)estimator.Note(At(vblank - 15.0), At(vblank), false);
    }
    std::size_t changed = 0;
    HeldToGrid(estimator, vblank, 3000, 0, [&changed, &estimator](int i) {
        if (i >= 64) {
            changed += std::abs(estimator.PeriodNs() - 1e9 / 90.0) >= 1.0;
        }
    });
    REQUIRE(changed == 0);
}

TEST_CASE("Direct NVN learns a display that went from 90 to 60 Hz with frames held to the grid",
          "[video_core][display_cadence]") {
    Estimator estimator;
    estimator.LimitRate(125.0);
    Display display;
    double queued = 1000.0;
    Uneven(estimator, display, queued, 64);
    double vblank = display.last;
    HeldToGrid(estimator, vblank, 600, 0, [](int) {});
    REQUIRE(std::abs(estimator.PeriodNs() - 1e9 / 90.0) < 1.0);
    // At 60 Hz: intervals of 1 and 3 vblanks, which 90 Hz does not fit.
    display.period = 1000.0 / 60.0;
    display.last = 0;
    queued = vblank + 100.0;
    Uneven(estimator, display, queued, 200);
    REQUIRE(std::abs(estimator.PeriodNs() - 1e9 / 60.0) < 1.0);
    // Held to its grid every 2 vblanks: it stays.
    vblank = display.last;
    std::size_t changed = 0;
    HeldToGrid(estimator, vblank, 3000, 0, [&changed, &estimator](int) {
        changed += std::abs(estimator.PeriodNs() - 1e9 / 60.0) >= 1.0;
    });
    REQUIRE(changed == 0);
}
