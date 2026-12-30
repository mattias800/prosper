// How often a dispatch reads guest bytes that the one before it wrote (diagnostic, off by default).
#pragma once

#include "diagnostics/env_cache.hpp"
#include "shared/compute/compute_transfer_gate_census.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace prosper::frontend {
// #3157 alias census (PROSPER_COMPUTE_ALIAS_CENSUS=1, default OFF).
//
// Measures how often a dispatch seeds from guest bytes the PREVIOUS dispatch wrote back. That
// overlap is what makes the obvious fix for the per-dispatch fence wait unsound: deferring
// writebacks to batch the waits would let the later dispatch seed from stale guest memory.
// The rate bounds the achievable win -- if consecutive dispatches usually alias, a
// correctness-preserving pipeline drains every time and gains nothing.
//
// Compute submits are serialized (one AGC submit executes at a time), so the previous-writeback
// set needs no lock; the counters are atomic only so the summary can be read from atexit.
inline ComputeAliasCensusCounters g_alias_census{};
inline std::vector<ComputeGuestRange> g_alias_prev_writes;

inline bool alias_census_enabled() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
    return PROSPER_ENV_ON("PROSPER_COMPUTE_ALIAS_CENSUS");
}

inline void report_alias_census() {
    const auto& c = g_alias_census;
    if (c.dispatches == 0) {
        std::fprintf(stderr, "[alias-census] no dispatch declared a guest seed source\n");
        return;
    }
    std::fprintf(stderr,
                 "[alias-census] dispatches_with_seeds=%llu aliasing=%llu (%.1f%%) "
                 "seed_ranges=%llu write_ranges=%llu\n",
                 static_cast<unsigned long long>(c.dispatches),
                 static_cast<unsigned long long>(c.aliasing_dispatches),
                 100.0 * static_cast<double>(c.aliasing_dispatches) /
                     static_cast<double>(c.dispatches),
                 static_cast<unsigned long long>(c.seed_ranges),
                 static_cast<unsigned long long>(c.write_ranges));
}

// Called once per dispatch, with the guest ranges it is filled from and those it writes back.
inline void note_dispatch_aliases(const std::vector<ComputeGuestRange>& seeds,
                                  const std::vector<ComputeGuestRange>& writes) {
    if (!seeds.empty()) {
        g_alias_census.dispatches++;
        g_alias_census.seed_ranges += seeds.size();
        g_alias_census.write_ranges += writes.size();
        bool aliases = false;
        for (const auto& sd : seeds) {
            for (const auto& w : g_alias_prev_writes)
                if (compute_guest_ranges_overlap(sd, w)) {
                    aliases = true;
                    break;
                }
            if (aliases) break;
        }
        if (aliases) g_alias_census.aliasing_dispatches++;
        // Report periodically as well as at exit: a bounded run is usually stopped with
        // SIGTERM, whose default action skips atexit handlers entirely -- so an atexit-only
        // census yields a clean run and no number.
        if (g_alias_census.dispatches % 2048 == 0) report_alias_census();
        static const bool once = [] {
            std::atexit(report_alias_census);
            return true;
        }();
        (void)once;
    }
    g_alias_prev_writes = writes;
}
}   // namespace prosper::frontend
