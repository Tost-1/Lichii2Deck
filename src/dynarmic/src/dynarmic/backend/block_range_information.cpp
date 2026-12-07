// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/block_range_information.h"

#include <algorithm>
#include <utility>

#include <boost/icl/interval_set.hpp>
#include "common/common_types.h"
#include "common/container/unordered_set.h"

namespace Dynarmic::Backend {

template<typename P>
void BlockRangeInformation<P>::AddRange(boost::icl::discrete_interval<P> range, IR::LocationDescriptor location) {
    if (boost::icl::is_empty(range)) {
        return;
    }
    const P first = boost::icl::first(range);
    const P last = boost::icl::last(range);
    const P first_page = first >> PageBits;
    const P last_page = last >> PageBits;
    const Range entry{first, last, location};
    for (P page = first_page;; ++page) {
        page_buckets[page].push_back(entry);
        if (page == last_page) {
            break;
        }
    }
}

template<typename P>
void BlockRangeInformation<P>::ClearCache() {
    page_buckets.clear();
}

template<typename P>
void BlockRangeInformation<P>::EraseFromOtherPages(const Range& range, P already_erased_page) {
    const P first_page = range.first >> PageBits;
    const P last_page = range.last >> PageBits;
    for (P page = first_page;; ++page) {
        if (page != already_erased_page) {
            if (auto it = page_buckets.find(page); it != page_buckets.end()) {
                auto& vec = it->second;
                std::erase_if(vec, [&](const Range& entry) {
                    return entry.first == range.first && entry.last == range.last &&
                           entry.location == range.location;
                });
                if (vec.empty()) {
                    page_buckets.erase(it);
                }
            }
        }
        if (page == last_page) {
            break;
        }
    }
}

template<typename P>
::Common::unordered_set<IR::LocationDescriptor> BlockRangeInformation<P>::InvalidateRanges(const boost::icl::interval_set<P>& invalidated) {
    ::Common::unordered_set<IR::LocationDescriptor> erase_locations;
    if (page_buckets.empty() || invalidated.empty()) {
        return erase_locations;
    }

    // Fast path for single-page invalidations (e.g. IC IVAU on a 64-byte cache line):
    // one hash lookup and zero heap allocations on a miss.
    if (invalidated.iterative_size() == 1) {
        const auto& iv = *invalidated.begin();
        if (boost::icl::is_empty(iv)) {
            return erase_locations;
        }
        const P first = boost::icl::first(iv);
        const P last = boost::icl::last(iv);
        const P first_page = first >> PageBits;
        const P last_page = last >> PageBits;
        if (first_page == last_page) {
            auto it = page_buckets.find(first_page);
            if (it == page_buckets.end()) {
                return erase_locations;
            }
            std::vector<Range> cross_page_erased;
            auto& vec = it->second;
            std::erase_if(vec, [&](const Range& range) {
                if (range.first <= last && first <= range.last) {
                    erase_locations.insert(range.location);
                    if ((range.first >> PageBits) != (range.last >> PageBits)) {
                        cross_page_erased.push_back(range);
                    }
                    return true;
                }
                return false;
            });
            if (vec.empty()) {
                page_buckets.erase(it);
            }
            for (const Range& range : cross_page_erased) {
                EraseFromOtherPages(range, first_page);
            }
            return erase_locations;
        }
    }

    struct Interval {
        P first;
        P last;
        P first_page;
        P last_page;
    };
    std::vector<Interval> intervals;
    intervals.reserve(invalidated.iterative_size());
    const size_t bucket_count = page_buckets.size();
    size_t total_pages = 0;
    for (const auto& iv : invalidated) {
        if (boost::icl::is_empty(iv)) {
            continue;
        }
        const P first = boost::icl::first(iv);
        const P last = boost::icl::last(iv);
        const P first_page = first >> PageBits;
        const P last_page = last >> PageBits;
        intervals.push_back({first, last, first_page, last_page});
        if (total_pages <= bucket_count) {
            const P span = last_page - first_page;
            if (span >= bucket_count - total_pages) {
                total_pages = bucket_count + 1;
            } else {
                total_pages += static_cast<size_t>(span) + 1;
            }
        }
    }
    if (intervals.empty()) {
        return erase_locations;
    }

    std::vector<std::pair<Range, P>> cross_page_erased;
    if (total_pages <= bucket_count) {
        for (const Interval& iv : intervals) {
            for (P page = iv.first_page;; ++page) {
                if (auto it = page_buckets.find(page); it != page_buckets.end()) {
                    auto& vec = it->second;
                    std::erase_if(vec, [&](const Range& range) {
                        if (range.first <= iv.last && iv.first <= range.last) {
                            erase_locations.insert(range.location);
                            if ((range.first >> PageBits) != (range.last >> PageBits)) {
                                cross_page_erased.emplace_back(range, page);
                            }
                            return true;
                        }
                        return false;
                    });
                    if (vec.empty()) {
                        page_buckets.erase(it);
                    }
                }
                if (page == iv.last_page) {
                    break;
                }
            }
        }
    } else {
        std::vector<P> empty_pages;
        for (auto& [page, vec] : page_buckets) {
            const auto first_iv = std::lower_bound(
                intervals.begin(), intervals.end(), page,
                [](const Interval& iv, P p) { return iv.last_page < p; });
            if (first_iv == intervals.end() || first_iv->first_page > page) {
                continue;
            }
            std::erase_if(vec, [&](const Range& range) {
                for (auto iv = first_iv; iv != intervals.end() && iv->first_page <= page; ++iv) {
                    if (range.first <= iv->last && iv->first <= range.last) {
                        erase_locations.insert(range.location);
                        if ((range.first >> PageBits) != (range.last >> PageBits)) {
                            cross_page_erased.emplace_back(range, page);
                        }
                        return true;
                    }
                }
                return false;
            });
            if (vec.empty()) {
                empty_pages.push_back(page);
            }
        }
        for (P page : empty_pages) {
            page_buckets.erase(page);
        }
    }

    for (const auto& [range, page] : cross_page_erased) {
        EraseFromOtherPages(range, page);
    }
    return erase_locations;
}

template class BlockRangeInformation<u32>;
template class BlockRangeInformation<u64>;

}  // namespace Dynarmic::Backend
