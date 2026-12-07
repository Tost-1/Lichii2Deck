// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cmath>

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
    double Show(double queued) {
        double vblank = std::ceil((queued + LatchMs) / PeriodMs) * PeriodMs;
        if (vblank <= last + 1e-6) {
            vblank = last + PeriodMs;
        }
        last = vblank;
        return vblank + PeriodMs;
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
