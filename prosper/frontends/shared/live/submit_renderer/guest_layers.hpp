#pragma once
// A stack of equal 2D layers in guest memory -- a texture, an array of them or the faces of cubes --
// read with all the game's own levels, in its own texels or blocks where the device samples them.
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>
#include <vulkan/vulkan.h>

namespace prosper::frontend::submit_renderer {

struct LayerFormat {
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    uint32_t block = 1;   // 4 where the image keeps the game's blocks
    uint32_t guest_element_bytes = 0;   // of a texel, or of a block of a block-compressed format
    uint32_t image_element_bytes = 4;   // the same of the image
    bool decode_blocks = false;   // this device cannot sample them
};

struct LayeredSource {   // where the layers and their levels are
    prosper::gpu::ShaderResource layer;
    LayerFormat format;
    prosper::gpu::MipChainPlan plan;
    uint64_t base = 0;   // where the first layer's levels start
    uint64_t stride = 0;
    uint32_t layers = 1;
    uint64_t bytes() const { return stride * (layers - 1u) + plan.allocation_bytes; }
};

using ClearColour = std::array<uint8_t, 4>;

// `can_sample_blocks` says whether the device samples a block-compressed format; blocks of the others
// are decoded.
LayeredSource layered_source(const prosper::gpu::ShaderResource& resource, uint32_t layers,
                             bool (*can_sample_blocks)(VkFormat));

// Per level the layers, tightly packed. A layer with a colour in `cleared` holds only that.
std::shared_ptr<const std::vector<uint8_t>>
read_layers(const prosper::gpu::ShaderResource& resource, const LayeredSource& source,
            const std::vector<std::optional<ClearColour>>& cleared);

}   // namespace prosper::frontend::submit_renderer
