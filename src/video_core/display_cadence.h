// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

/// How Direct NVN's frames reach the host's display, learned from the present waits of their
/// swapchain presents: the display's refresh period, how evenly the frames were shown (intervals
/// in vblanks), and where in its vblank's window each frame was queued. The pacer of the game's
/// frame starts (core/nvn_hook.cpp PaceDirectStart) runs its cadence at whole periods and takes
/// the phase corrections, so each frame is queued in the middle of its vblank's window: a frame
/// up to half a period early or late still shows at the same vblank.
namespace VideoCore::DisplayCadence {

using Clock = std::chrono::steady_clock;

/// One 10 s window of the frames shown.
struct Window {
    std::uint64_t shown{};
    /// Intervals between successive frames shown of 1, 2, 3, 4 and 5 or more vblanks
    std::array<std::uint64_t, 5> vblanks{};
    std::uint64_t unbinned{}; ///< intervals while the period was not known yet
    std::uint64_t queued{};   ///< shown later than the first vblank they could make (queued behind another)
    double period_ms{};
    double latch_ms{};        ///< a frame queued less than this before a vblank (modulo the period) misses it
    double error_ms{};        ///< mean distance of the frames from the middle of their window
    double correction_ms{};   ///< the phase corrections handed out, in all
    std::uint64_t refused{};  ///< periods not taken (over the rate limit and never seen whole, or not fitting the intervals)
};

/// The estimator behind Note: pure, so it can be tested with made-up times.
///
/// A present queued at R and shown at V (its present wait ended) waited w = V - R. Present waits
/// end on the display's vblank grid, so w modulo the period P is where R lay before the vblank it
/// showed at (x), and whole periods of w (k) are the pipeline's latency. Every frame shown at the
/// first vblank it could make lies in one window of a period: a frame queued later than the latch
/// (x below the latch phase) shows a period later (k one higher). The frames' (x, k) pairs give
/// the latch phase; the middle of the window is half a period from it.
///
/// A learned rate within 1.5 % of a common panel rate is taken as that rate. A learned period
/// must fit (be a whole divisor of) most of the recent intervals and at least as many as the
/// period it replaces, and a common rate that fits clearly more of them than the period replaces
/// it: on a 90 Hz display, intervals of 0.75 vblank where present waits ended off the grid made
/// the estimator learn 120 Hz, which fits only the 3-vblank intervals, and keep it.
class Estimator {
public:
    /// The display's refresh rate set by hand (EDEN_NX2_NVN_DISPLAY_HZ), or 0 to learn it.
    void ForceRate(double hz) {
        forced = hz > 0 ? 1e9 / hz : 0.0;
        if (forced > 0) {
            period = forced;
            learned = forced;
        }
    }

    /// Rates above `hz` are taken only when intervals of about one such period are seen as they
    /// are (125 Hz in Note); 0 takes any. Under gamescope present waits sometimes end
    /// half a vblank off the grid, so a 90 Hz display shows intervals of 1.5 vblanks, and what they
    /// leave past whole periods once made the estimator learn 180 Hz. A FIFO display never shows
    /// two frames less than a period apart, so a real period is also seen whole.
    void LimitRate(double hz) {
        min_learned = hz > 0 ? 1e9 / hz : 0.0;
    }

    /// A present queued at `queued` whose wait ended at `shown`. Returns the phase correction for
    /// the frame starts in ns (positive: later), 0 when there is none. `correct` false: none
    /// (frames held to the display's grid, GridSlots, which hands out its own).
    double Note(Clock::time_point queued, Clock::time_point shown, bool correct = true) {
        ++window.shown;
        if (last_shown) {
            const double d = Ns(shown - *last_shown);
            if (d < 1e9) {
                LearnPeriod(d);
                Bin(d);
            }
        }
        last_shown = shown;
        const double w = Ns(shown - queued);
        if (period <= 0 || w < 0) {
            return 0.0;
        }
        TrackGrid(shown);
        const double k = std::floor(w / period);
        const double x = w - k * period;
        if (!base || std::abs(period - base_period) > 0.05 * period) {
            // (the first frame, or a new period: what was learnt in the old one does not hold)
            base = k;
            base_period = period;
            latch = x;
        }
        if (k < *base) {
            // (a lower latency than any before: the frames before were all a period late)
            base = k;
            latch = x;
        }
        if (k > *base + 1) {
            ++window.queued;
            // A latency higher by whole periods for good (a deeper queue in the compositor):
            // learnt again once nothing else was seen for a while.
            if (++queued_run >= 300) {
                base.reset();
                queued_run = 0;
            }
            return 0.0;
        }
        queued_run = 0;
        // (k == base: queued before the latch phase, x at or above it; k == base + 1: below it)
        const bool early = k == *base;
        if (early && x < latch) {
            latch += (x - latch) * LatchStep;
        } else if (!early && x >= latch) {
            latch += (x - latch) * LatchStep;
        }
        const double target = std::fmod(latch + period / 2, period);
        double e = x - target;
        if (e > period / 2) {
            e -= period;
        } else if (e <= -period / 2) {
            e += period;
        }
        error_sum += std::abs(e);
        ++error_n;
        if (!correct) {
            return 0.0;
        }
        const double correction = e * Gain;
        window.correction_ms += correction / 1e6;
        return correction;
    }

    double PeriodNs() const {
        return period;
    }

    /// A time where one vblank's window closes and the next one's opens (the windows lie a period
    /// apart from it): a frame queued in a window shows at that window's vblank. None while the
    /// period or the latch is not known.
    std::optional<Clock::time_point> WindowEdge() const {
        if (period <= 0 || !base || !grid_ref) {
            return std::nullopt;
        }
        return *grid_ref - Dur(latch);
    }

    /// The window so far, then a new one.
    Window Take() {
        Window w = window;
        w.period_ms = period / 1e6;
        w.latch_ms = latch / 1e6;
        w.error_ms = error_n ? error_sum / static_cast<double>(error_n) / 1e6 : 0.0;
        window = {};
        error_sum = 0;
        error_n = 0;
        return w;
    }

private:
    static constexpr double Gain = 0.25;
    static constexpr double LatchStep = 0.25;
    static constexpr double GridStep = 0.25;
    static constexpr double MinPeriod = 4e6;  // 250 Hz
    static constexpr double MaxPeriod = 50e6; // 20 Hz
    static constexpr double FitShare = 0.12;  // an interval within this share of a period of a multiple fits it
    static constexpr std::array<double, 10> CommonRates{40, 45, 48, 50, 60, 72, 75, 90, 120, 144};

    static double Ns(Clock::duration d) {
        return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
    }

    static Clock::duration Dur(double ns) {
        return std::chrono::duration_cast<Clock::duration>(
            std::chrono::nanoseconds{std::llround(ns)});
    }

    /// The vblank grid of the present waits' ends: each one on it moves it a quarter of the way to
    /// itself; one off it by more than an eighth of a period (gamescope's half-vblank waits) does
    /// not, unless eight in a row are.
    void TrackGrid(Clock::time_point shown) {
        if (!grid_ref) {
            grid_ref = shown;
            return;
        }
        const double d = Ns(shown - *grid_ref);
        const double r = d - std::round(d / period) * period;
        if (std::abs(r) < period / 8) {
            grid_ref = shown - Dur(r * (1.0 - GridStep));
            grid_off = 0;
        } else if (++grid_off >= 8) {
            grid_ref = shown;
            grid_off = 0;
        }
    }

    /// The period: the shortest interval the others are whole multiples of. A shorter interval
    /// seen four times, or what is left of an interval past whole periods, replaces it.
    void LearnPeriod(double d) {
        recent[recent_pos++ % recent.size()] = d;
        recent_n = std::min(recent_n + 1, recent.size());
        if (forced > 0) {
            return;
        }
        if (recent_n >= 32 && recent_pos % 16 == 0) {
            Refit();
        }
        if (d < MinPeriod * 0.8) {
            return;
        }
        if (period <= 0) {
            if (d <= MaxPeriod && Plausible(d)) {
                Learn(d);
            }
            return;
        }
        const double n = std::round(d / period);
        if (n >= 1 && std::abs(d - n * period) < FitShare * period) {
            Learn(learned + (d / n - learned) / 32);
            return;
        }
        // Not a multiple: the interval itself if shorter, else what it leaves past whole periods
        const double r = d < period ? d : std::abs(d - n * period);
        if (r < MinPeriod) {
            return;
        }
        if (std::abs(r - candidate) < 0.1 * r) {
            candidate += (r - candidate) / 4;
            if (++candidate_hits >= 4) {
                if (FitsMost(candidate) && Plausible(candidate)) {
                    Learn(candidate);
                }
                candidate_hits = 0;
            }
        } else {
            candidate = r;
            candidate_hits = 1;
        }
    }

    /// The learned period, and the one used: a common panel rate when within 1.5 % of one.
    void Learn(double p) {
        learned = p;
        period = p;
        for (const double hz : CommonRates) {
            if (std::abs(1e9 / p - hz) <= 0.015 * hz) {
                period = 1e9 / hz;
                break;
            }
        }
    }

    /// How many of the recent intervals are whole multiples of `p` (within `tolerance` ns of one).
    std::size_t Fits(double p, double tolerance) const {
        std::size_t fits = 0;
        for (std::size_t i = 0; i < recent_n; ++i) {
            const double n = std::round(recent[i] / p);
            fits += n >= 1 && std::abs(recent[i] - n * p) < tolerance;
        }
        return fits;
    }

    std::size_t Fits(double p) const {
        return Fits(p, FitShare * p);
    }

    /// A period may replace the one learned: once 16 intervals were seen, only when it fits most of
    /// them and more than the period (by a sixteenth of them).
    bool FitsMost(double p) {
        if (recent_n < 16) {
            return true;
        }
        const std::size_t fits = Fits(p);
        if (fits * 2 > recent_n && (period <= 0 || fits >= Fits(period) + recent_n / 16)) {
            return true;
        }
        ++window.refused;
        return false;
    }

    /// Every 16 intervals: of the common panel rates that fit most of the recent intervals, the one
    /// that fits the most replaces the period when it fits clearly more of them (an eighth). A
    /// wrong period no other interval leaves a remainder for, or a display that changed its rate,
    /// is learnt again this way. The rates are compared at one tolerance (the shortest period's):
    /// at its own, 60 Hz took intervals of 33.3 ms jittered by 1.5 ms that 90 Hz did not, and on a
    /// 90 Hz display with frames held to the grid it replaced 90 Hz every 20-60 s. Of the rates
    /// within a sixteenth of the most, the highest one that is not a whole multiple of another:
    /// intervals of 3 vblanks at 90 Hz fit 60 and 120 Hz as well, and only 90 Hz fits the 2 and 4
    /// vblank ones.
    void Refit() {
        std::array<bool, CommonRates.size()> fit{};
        double shortest = period > 0 ? period : MaxPeriod;
        for (std::size_t i = 0; i < CommonRates.size(); ++i) {
            const double p = 1e9 / CommonRates[i];
            if (p >= MinPeriod && p <= MaxPeriod && SeenWhole(p) && Fits(p) * 2 > recent_n) {
                fit[i] = true;
                shortest = std::min(shortest, p);
            }
        }
        const double tolerance = FitShare * shortest;
        std::array<std::size_t, CommonRates.size()> fits{};
        std::size_t most = 0;
        for (std::size_t i = 0; i < CommonRates.size(); ++i) {
            if (fit[i]) {
                fits[i] = Fits(1e9 / CommonRates[i], tolerance);
                most = std::max(most, fits[i]);
            }
        }
        if (most == 0) {
            return;
        }
        const auto near = [&](std::size_t i) { return fit[i] && fits[i] + recent_n / 16 >= most; };
        std::size_t best = CommonRates.size();
        for (std::size_t i = CommonRates.size(); i-- > 0 && best == CommonRates.size();) {
            bool multiple = false;
            for (std::size_t j = 0; j < i; ++j) {
                const double m = CommonRates[i] / CommonRates[j];
                multiple |= near(j) && std::abs(m - std::round(m)) < 0.01;
            }
            if (near(i) && !multiple) {
                best = i;
            }
        }
        const double p = 1e9 / CommonRates[best];
        if (period > 0) {
            if (std::abs(p - period) < 1e-3 * p) {
                return;
            }
            // A learned period that is no common rate and a whole multiple of p (a cadence of
            // frames, 33.3 ms at 30 fps) is replaced by p when p fits as many: p fits all it fits.
            const double m = period / p;
            const bool common = std::any_of(CommonRates.begin(), CommonRates.end(), [&](double hz) {
                return std::abs(1e9 / hz - period) < 1e-3 * period;
            });
            const bool cadence = !common && m > 1.5 && std::abs(m - std::round(m)) < FitShare;
            if (fits[best] < Fits(period, tolerance) + (cadence ? 0 : recent_n / 8)) {
                return;
            }
        }
        Learn(p);
        candidate_hits = 0;
    }

    /// A period shorter than the limit's: only when at least an eighth of the recent intervals
    /// were about one such period long.
    bool SeenWhole(double p) const {
        if (min_learned <= 0 || p >= min_learned) {
            return true;
        }
        std::size_t whole = 0;
        for (std::size_t i = 0; i < recent_n; ++i) {
            whole += recent[i] < 1.5 * p;
        }
        return recent_n >= 16 && whole * 8 >= recent_n;
    }

    bool Plausible(double p) {
        if (SeenWhole(p)) {
            return true;
        }
        ++window.refused;
        return false;
    }

    void Bin(double d) {
        if (period <= 0) {
            ++window.unbinned;
            return;
        }
        const long n = std::lround(d / period);
        ++window.vblanks[static_cast<std::size_t>(std::clamp<long>(n, 1, 5) - 1)];
    }

    double forced{};
    double min_learned{};
    std::array<double, 64> recent{};
    std::size_t recent_n{};
    std::size_t recent_pos{};
    double period{};
    double learned{}; ///< the period as learned, before it is taken as a common rate
    double candidate{};
    int candidate_hits{};
    std::optional<double> base;
    double base_period{};
    double latch{};
    int queued_run{};
    std::optional<Clock::time_point> last_shown;
    std::optional<Clock::time_point> grid_ref;
    int grid_off{};
    double error_sum{};
    std::uint64_t error_n{};
    Window window;
};

/// Direct NVN's composites held to the display's grid, on the
/// presenter's thread: each frame has a slot, the window of one vblank, a cadence after the one
/// before. A composite that reaches the presenter before its slot's window opens is held into it,
/// so it never shows a vblank early; one that comes after the window closed takes the window it
/// came in and the slots after it move on by as many vblanks (4 then 3, never 4 then 2). The
/// frame starts are steered (correction) so composites reach the presenter as the window opens:
/// up to a period late still makes it. Pure, so it can be tested with made-up times.
class GridSlots {
public:
    /// How far into its window, in periods, a composite is held to: the window's edge is learnt
    /// (Estimator::WindowEdge), so not right at it.
    static constexpr double HoldInto = 0.25;
    static constexpr double Gain = 0.25;

    struct Step {
        Clock::time_point open; ///< its slot's window opens
        Clock::time_point hold; ///< presented no earlier than this
        std::int64_t moved{};   ///< vblanks the slots moved on (it came after its window closed)
        bool restarted{};       ///< the first, or a frame or more early or late: slots from it
        double correction{};    ///< for the frame starts, in ns (positive: later)
    };

    /// A composite that reached the presenter at `arrival`, with `edge` a window edge on the
    /// display's grid (Estimator::WindowEdge), `period` its period in ns and `periods` the frames'
    /// cadence in periods.
    Step Place(Clock::time_point arrival, Clock::time_point edge, double period, int periods) {
        const double cadence = period * periods;
        Step step{};
        bool restart = !next;
        if (next) {
            // (the slot on the grid as it is now: its phase follows the display's)
            const auto slot = edge + Dur(std::round(Ns(*next - edge) / period) * period);
            const double late = Ns(arrival - slot);
            if (late < -cadence || late >= cadence) {
                restart = true;
            } else if (late >= period) {
                step.moved = static_cast<std::int64_t>(std::floor(late / period));
                step.open = slot + Dur(static_cast<double>(step.moved) * period);
            } else {
                step.open = slot;
            }
        }
        if (restart) {
            step.open = edge + Dur(std::floor(Ns(arrival - edge) / period) * period);
            step.restarted = true;
        }
        step.hold = step.open + Dur(period * HoldInto);
        next = step.open + Dur(cadence);
        if (!step.restarted) {
            step.correction =
                std::clamp(-Ns(arrival - step.open) * Gain, -period / 2, period / 2);
        }
        return step;
    }

    void Reset() {
        next.reset();
    }

private:
    static double Ns(Clock::duration d) {
        return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
    }

    static Clock::duration Dur(double ns) {
        return std::chrono::duration_cast<Clock::duration>(
            std::chrono::nanoseconds{std::llround(ns)});
    }

    std::optional<Clock::time_point> next; ///< the next slot's window opening
};

/// The grid's counts for the game presents' 10 s line (core/nvn_hook.cpp PaceDirectStart).
struct GridCounts {
    std::uint64_t met{};      ///< composites shown in their slot's window
    std::uint64_t moved{};    ///< composites after their slot's window: the slots moved on
    std::uint64_t vblanks{};  ///< by this many vblanks in all
    std::uint64_t restarts{}; ///< slots started again (a frame or more early or late)
    std::uint64_t held{};     ///< composites held into their window
    std::chrono::nanoseconds held_time{};
};

/// Direct NVN's frame pacer aligns to the display: the presenter gives the replay's frames present
/// ids and waits for them (Note). Set at each game present.
void SetWanted(bool wanted);
[[nodiscard]] bool Wanted();

/// The presenter's present wait thread: a replay frame queued at `queued` was shown at `shown`.
/// `correct` false: no phase correction from it (it was held to the grid). Returns the 10 s
/// window once it is full.
std::optional<Window> Note(Clock::time_point queued, Clock::time_point shown, bool correct = true);

/// The display's refresh period, zero while not known.
[[nodiscard]] std::chrono::nanoseconds Period();

/// Estimator::WindowEdge as last learnt.
[[nodiscard]] std::optional<Clock::time_point> WindowEdge();

/// The phase corrections since the last call (positive: start later), at most a period either way.
[[nodiscard]] std::chrono::nanoseconds TakeCorrection();

/// A phase correction for the frame starts from elsewhere than Note (GridSlots).
void AddCorrection(std::chrono::nanoseconds correction);

/// The frames' cadence in periods of the display while the presenter holds the composites to the
/// grid, else 0. Set at each game present.
void SetGrid(int periods);
[[nodiscard]] int Grid();

/// The presenter: a composite placed on the grid, held for `held`.
void CountGrid(const GridSlots::Step& step, std::chrono::nanoseconds held);
/// The counts since the last call.
[[nodiscard]] GridCounts TakeGridCounts();

/// EDEN_NX2_NVN_PACE_TRACE: one log line for each of the next `frames` frames composited (at
/// most 3600), with when each step of its way to the display happened. Frames by the replay's
/// frame id (nvn_direct_frame::id).
void ArmTrace(int frames);
[[nodiscard]] bool Tracing();
/// The game's present that took the frame: when the game frame that drew it started and presented
/// (the present before, with the default present lag of 1), when this present came, took the
/// frame (it waits for the replay to fill it) and requested its composite.
void TraceGame(std::uint64_t id, Clock::time_point started, Clock::time_point presented,
               Clock::time_point present, Clock::time_point taken, Clock::time_point requested);
/// The GPU thread's composite found the frame's GPU work done.
void TraceGpuDone(std::uint64_t id, Clock::time_point done);
/// The presenter got the composite at `arrived`; on the grid when `step` is given.
void TracePresenter(std::uint64_t id, Clock::time_point arrived,
                    const std::optional<GridSlots::Step>& step);
/// The presenter queued it to the swapchain.
void TraceQueued(std::uint64_t id, Clock::time_point queued);
/// Its present wait ended at `shown` (none: not waited for): logs its line.
void TraceShown(std::uint64_t id, std::optional<Clock::time_point> shown);

} // namespace VideoCore::DisplayCadence
