#pragma once
#include <cstdint>
#include <vector>

namespace prosper::gpu {

// With a SRC1 blend factor the console blends two colours of one pixel into colour target 0: MRT1 is
// not a second target but the second colour. Whether a program is used that way is blend state, so it
// is recompiled with an ordinary second output; this returns it with that output declared as what it
// is (Location 0, Index 1). Unchanged when it has no second output.
std::vector<uint32_t> with_dual_source_output(const std::vector<uint32_t>& spirv);

// Does this VkBlendFactor read the second colour?
constexpr bool blend_factor_reads_second_color(uint32_t vk_factor) {
    return vk_factor >= 15u && vk_factor <= 18u;   // SRC1_COLOR … ONE_MINUS_SRC1_ALPHA
}

}   // namespace prosper::gpu
