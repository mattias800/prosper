// Adapts the compiler's port for launch FLOAT_MODEs the host does not promise to the always-on
// observer.
#include "diagnostics/perf/unrealized_float_mode.hpp"
#include "gpu/recompiler/float_mode_support.hpp"

#include <cstdint>
#include <cstdio>

namespace prosper::gpu {
void observe_float_mode(const char* stage, uint64_t program, const FloatModeVerdict& verdict) {
    if (verdict.missing.empty()) return;
    char mode[8] = "unknown";
    if (verdict.available) std::snprintf(mode, sizeof mode, "0x%02x", unsigned{verdict.mode});
    diagnostics::perf::note_unrealized_float_mode(
        program, {.stage = stage, .mode = mode, .missing = verdict.missing});
}
}   // namespace prosper::gpu
