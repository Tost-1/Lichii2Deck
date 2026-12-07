// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <chrono>
#include <optional>
#include <string>
#include <vector>

#include <fmt/format.h>

namespace VideoCore {

/// The intervals between successive events (presents) over a window, for a log line every
/// `window`: count, p50, p90, p99, max and how many were under or over a frame of `nominal`.
class PresentIntervals {
public:
    using Clock = std::chrono::steady_clock;

    /// Notes an event at `now`. Returns the summary once a window is full, else nothing.
    std::optional<std::string> Note(Clock::time_point now, std::chrono::nanoseconds nominal,
                                    std::chrono::seconds window = std::chrono::seconds{10}) {
        if (last) {
            const double ms = std::chrono::duration<double, std::milli>(now - *last).count();
            // (a pause, a load or a menu: not a frame interval)
            if (ms < 1000.0) {
                intervals.push_back(ms);
            }
        }
        last = now;
        if (!since) {
            since = now;
        }
        if (now - *since < window || intervals.empty()) {
            return std::nullopt;
        }
        std::sort(intervals.begin(), intervals.end());
        const auto at = [this](double q) {
            return intervals[std::min(intervals.size() - 1,
                                      static_cast<size_t>(q * static_cast<double>(intervals.size())))];
        };
        const double frame = std::chrono::duration<double, std::milli>(nominal).count();
        const auto under = std::count_if(intervals.begin(), intervals.end(),
                                         [frame](double v) { return frame > 0 && v < frame * 0.5; });
        const auto over = std::count_if(intervals.begin(), intervals.end(),
                                        [frame](double v) { return frame > 0 && v > frame * 1.5; });
        std::string line = fmt::format(
            "{} intervals, p50 {:.1f} ms, p90 {:.1f}, p99 {:.1f}, max {:.1f}; under half a {:.1f} ms "
            "frame {}, over one and a half {}",
            intervals.size(), at(0.5), at(0.9), at(0.99), intervals.back(), frame, under, over);
        intervals.clear();
        since = now;
        return line;
    }

private:
    std::vector<double> intervals;
    std::optional<Clock::time_point> last;
    std::optional<Clock::time_point> since;
};

} // namespace VideoCore
