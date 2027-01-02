// The instructions of a decoded program whose address lies in [lo, hi). A program is in address
// order, so a proof that walks each block or loop of it need not walk all of it each time.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <span>
#include <vector>

namespace prosper::gpu {
inline std::span<const Rdna2Inst> instructions_in(const std::vector<Rdna2Inst>& ins, uint32_t lo,
                                                  uint32_t hi) {
    assert(std::ranges::is_sorted(ins, {}, &Rdna2Inst::pc));
    if (lo >= hi) return {};
    const auto first = std::ranges::lower_bound(ins, lo, {}, &Rdna2Inst::pc);
    return {first, std::ranges::lower_bound(first, ins.end(), hi, {}, &Rdna2Inst::pc)};
}
}   // namespace prosper::gpu
