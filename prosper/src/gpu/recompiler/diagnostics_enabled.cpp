#include "gpu/recompiler/diagnostics_enabled.hpp"

#include <cstdlib>

namespace prosper::gpu {

bool diagnostics_enabled() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): nothing here writes the environment.
    return std::getenv("PROSPER_DBG") != nullptr;
}

}   // namespace prosper::gpu
