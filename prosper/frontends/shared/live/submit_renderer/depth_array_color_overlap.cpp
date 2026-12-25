// depth_array_color_overlap.cpp -- see depth_array_color_overlap.hpp.
#include "shared/live/submit_renderer/depth_array_color_overlap.hpp"

#include "shared/live/live_renderer_internal.hpp"

#include <algorithm>

namespace prosper::frontend::submit_renderer {

uint64_t newest_depth_write_in_array(uint64_t base, uint32_t width, uint32_t height,
                                     uint32_t layers) {
    uint64_t newest = 0;
    (void)any_depth_target_at(base, [&](const auto& key, const auto& image) {
        if (key.w == width && key.h == height && key.slice < layers)
            newest = std::max(newest, image.last_depth_write);
        return false;   // visit them all
    });
    return newest;
}

uint64_t color_target_guest_bytes(const RttSurf& target) {
    uint32_t texel = color_texel_bytes(target.format);
    if (!texel) texel = 16u;
    const auto padded = [](uint32_t extent) {
        return (static_cast<uint64_t>(extent) + 255u) & ~255ull;
    };
    return std::max<uint64_t>(
        {padded(target.w) * padded(target.h) * texel * std::max(target.samples, 1u),
         target.volume_guest_bytes, 1u});
}

bool color_target_hides_guest_bytes(uint64_t target_base, const RttSurf& target, uint64_t address,
                                    size_t bytes, const SampledDepthArray& array) {
    if (target_base >= address + bytes || address >= target_base + color_target_guest_bytes(target))
        return false;
    if (target.w == array.width && target.h == array.height && array.layer_stride &&
        target_base >= array.base && (target_base - array.base) % array.layer_stride == 0)
        return true;   // a view of one of its layers
    return std::max(target.written_depth_generation, target.volume_claim_depth_generation) >=
           array.newest_depth_write;
}

}   // namespace prosper::frontend::submit_renderer
