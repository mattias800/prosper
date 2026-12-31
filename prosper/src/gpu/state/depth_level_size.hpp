#pragma once
// The size of the level a depth attachment writes. DB_DEPTH_SIZE_XY is level zero's; DB_DEPTH_VIEW
// names the level. In the register's own packing, 0 when the guest programs no size.
#include <algorithm>
#include <cstdint>

#include "gpu/pm4/pm4_registers.hpp"

namespace prosper::gpu {
inline uint32_t depth_level_size_xy(uint32_t size_xy, uint32_t depth_view) {
    namespace Pm4 = prosper::agc::Pm4;
    const uint32_t level =
        (depth_view >> Pm4::DB_DEPTH_VIEW_MIPID_SHIFT) & Pm4::DB_DEPTH_VIEW_MIPID_MASK;
    if (!size_xy || !level) return size_xy;
    const auto of_level = [&](uint32_t shift, uint32_t mask) {
        const uint32_t size = ((size_xy >> shift) & mask) + 1u;
        return (std::max(size >> level, 1u) - 1u) << shift;
    };
    return of_level(Pm4::DB_DEPTH_SIZE_XY_X_MAX_SHIFT, Pm4::DB_DEPTH_SIZE_XY_X_MAX_MASK) |
           of_level(Pm4::DB_DEPTH_SIZE_XY_Y_MAX_SHIFT, Pm4::DB_DEPTH_SIZE_XY_Y_MAX_MASK);
}
}   // namespace prosper::gpu
