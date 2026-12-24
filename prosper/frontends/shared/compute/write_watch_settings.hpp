#pragma once

#include "diagnostics/env_cache.hpp"
#include "diagnostics/env_numeric.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace prosper::frontend {

// When the compute caches replace comparing a source with watching its pages: the environment knobs.
// The size half of the promotion policy, which this path has never used.
//
// `should_promote_write_watch`'s contract is "promote large sources only after repeated unchanged
// reuse; smaller sources still arm immediately", and the renderer's texture cache spells that as
// PROSPER_TEXTURE_WRITE_WATCH_DEFER_MIN_KB (default 8 MiB) -- so a 1-8 MiB texture there arms on
// first sight. The compute call site has always passed a literal 1, which makes
// `source_bytes < defer_min_bytes` false for every real source and leaves the stability ladder as
// the only route to a watch.
//
// Whether that asymmetry is deliberate is genuinely open (#3155): a compute source may be a storage
// RESULT that changes every frame, where arming an unproven watch is wasted mprotect/fault/rearm
// work, but the same cache also holds ordinary sampled inputs at a 1 MiB crossover -- and #3155
// measured 87% of this path's compare bytes in 512 KiB-4 MiB sources, exactly the band the renderer
// exempts. Answering it needs production numbers, so this exists to make the A/B an environment
// sweep instead of a patch. THE DEFAULT IS THE HISTORICAL LITERAL and changes nothing:
//   unset  -> 1 byte, i.e. every source must climb the ladder (today's behaviour)
//   =8192  -> 8 MiB, renderer parity
//   =0     -> defer nothing; every source arms on first acquisition
// Pair it with PROSPER_WATCH_PROMOTE_CENSUS, which reports what each setting actually bought.
inline size_t compute_write_watch_defer_min_bytes() {
    static const size_t value = [] {
        // The historical default is 1 BYTE, not 1 KiB, so it cannot be expressed in this knob's own
        // units -- hence the explicit unset case rather than a KiB default handed to the helper.
        constexpr size_t historical_default = 1;
        // NOLINTNEXTLINE(concurrency-mt-unsafe): read once, nothing sets it.
        const char* text = PROSPER_ENV_VALUE("PROSPER_COMPUTE_WATCH_DEFER_MIN_KB");
        if (!text || !*text) return historical_default;
        // #3251 gave this knob a strict parse; #3253 moved that parse into diagnostics/env_numeric
        // so the whole write-watch family shares one, rather than this one being the exception. The
        // sentinel it protects: 0 means "defer nothing", i.e. arm every source on first acquisition.
        uint64_t kib = 0;
        if (!prosper::diag::parse_u64_strict(text, &kib)) {
            std::fprintf(stderr,
                         "[env] PROSPER_COMPUTE_WATCH_DEFER_MIN_KB='%s' is not a plain "
                         "non-negative integer of KiB -- keeping the default (1 byte) and NOTHING "
                         "is being A/B'd\n",
                         text);
            return historical_default;
        }
        return static_cast<size_t>(std::min<uint64_t>(kib, SIZE_MAX / 1024ull) * 1024ull);
    }();
    return value;
}

inline size_t compute_write_watch_promotion_budget_bytes() {
    static const size_t value = [] {
        // 0 here is not "off" either: WriteWatchPromotionBudget::try_consume returns true
        // unconditionally when the byte limit is 0, i.e. UNBOUNDED arming per submit (#3253).
        // NOLINTNEXTLINE(concurrency-mt-unsafe): read once, nothing sets it.
        const char* text = PROSPER_ENV_VALUE("PROSPER_COMPUTE_WRITE_WATCH_PROMOTE_MB");
        const uint64_t mib =
            prosper::diag::env_u64_or_default_capped("PROSPER_COMPUTE_WRITE_WATCH_PROMOTE_MB", text,
                                                     8ull, SIZE_MAX / (1024ull * 1024ull), "MiB");
        return static_cast<size_t>(mib * (1024ull * 1024ull));
    }();
    return value;
}

}   // namespace prosper::frontend
