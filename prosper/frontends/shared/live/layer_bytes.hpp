// The guest bytes of one drawn layer.
#pragma once

#include "gpu/state/render_state.hpp"
#include "gpu/texture/tile.hpp"

#include <cstdint>

namespace prosper::frontend {

struct LayerBytes {
    uint64_t begin = 0, bytes = 0;   // what a write touches; the whole block for a tail level
    bool operator==(const LayerBytes&) const = default;
};

inline LayerBytes layer_guest_bytes(const prosper::gpu::TargetGuestLayout& layout) {
    if (!layout.block || !layout.bytes_per_texel || !layout.width || !layout.height) return {};
    if (layout.in_tail)
        return {layout.block,
                layout.tile_mode == static_cast<uint32_t>(prosper::gpu::TileMode::Sw4KbS)
                    ? uint64_t{0x1000}
                    : uint64_t{0x10000}};
    return {layout.block,
            layout.tile_mode
                ? prosper::gpu::tiled_surface_bytes(layout.width, layout.height, layout.tile_mode,
                                                    0, layout.bytes_per_texel)
                : prosper::gpu::linear_sampled_surface_bytes(layout.width, layout.height,
                                                             layout.bytes_per_texel)};
}

}   // namespace prosper::frontend
