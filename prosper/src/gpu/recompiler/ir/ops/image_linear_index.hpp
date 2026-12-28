// image_linear_index.hpp — where a texel lives when a 32-bit storage image is backed by a buffer of
// tightly packed rows and layers, or by the guest's own tiled bytes, and whether the coordinate is inside it.
//
// The layer is part of the bound as well as of the index: Vulkan leaves an out-of-bounds atomic
// undefined and robust buffer access does not cover atomics. EXEC is the caller's.
#pragma once

#include "gpu/recompiler/ir/builder.hpp"
#include "gpu/resources/atomic_image_staging.hpp"

#include <cstdint>
#include <optional>
#include <span>

namespace prosper::gpu {
struct SpirvCompute;
}

namespace prosper::gpu::ir {

struct LinearImage {
    uint32_t width, height, layers;   // `layers` is 0 for a non-arrayed view
};
struct LinearTexel {
    Value index;   // (z * height + y) * width + x
    Value in_bounds;   // Bool
};
// `coordinates` are x, y and, for an arrayed view, z. With `guest`, the index is into the bytes of the
// tiled guest image instead of packed rows.
LinearTexel linear_texel(Builder& ir, std::span<const Value> coordinates, const LinearImage& image,
                         const std::optional<GuestTexelLayout>& guest = {});

struct LinearTexelIds {
    uint32_t index, in_bounds;
};
LinearTexelIds emit_linear_texel(SpirvCompute& b, std::span<const uint32_t> coordinates,
                                 const LinearImage& image,
                                 const std::optional<GuestTexelLayout>& guest = {});

}   // namespace prosper::gpu::ir
