#include "host/platform/allocator_tuning.hpp"

#include "diagnostics/env_cache.hpp"

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace prosper::host {

bool keep_freed_memory() {
    if (PROSPER_ENV_ON("PROSPER_NO_ALLOCATOR_TUNING")) return false;
#if defined(__GLIBC__)
    // glibc maps large blocks one by one and unmaps them at free, and returns the top of a heap once
    // 128 KiB of it are free. The next frame then faults every page in again. Super Meat Boy 3D's
    // world map spent a tenth of its submission thread there (2026-12-30).
    constexpr int kMiB = 1 << 20;
    // NOLINTBEGIN(concurrency-mt-unsafe): called once, before the first thread.
    bool ok = mallopt(M_MMAP_THRESHOLD, 32 * kMiB) == 1;   // the most that glibc accepts
    ok = mallopt(M_TRIM_THRESHOLD, 512 * kMiB) == 1 && ok;
    ok = mallopt(M_TOP_PAD, 64 * kMiB) == 1 && ok;
    // NOLINTEND(concurrency-mt-unsafe)
    return ok;
#else
    return false;
#endif
}

}   // namespace prosper::host
