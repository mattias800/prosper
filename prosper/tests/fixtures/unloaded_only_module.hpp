// What a compile says of a word the guest never fixed: nothing, or a module of the ADR 0038 retry
// that names the reads which observe it. A module without that mark took the word for a known one.
#pragma once
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include <cstdint>
#include <span>

namespace prosper::test {
inline bool refused_or_unloaded_only(std::span<const uint32_t> module) {
    return module.empty() || gpu::arbitrary_placeholder_reads(module).total() != 0;
}
// A module in which every word is the guest's.
inline bool compiled_from_known_words(std::span<const uint32_t> module) {
    return !refused_or_unloaded_only(module);
}
}   // namespace prosper::test
