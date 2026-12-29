#include "shared/live/submit_renderer/guest_layers.hpp"

#include "gpu/resources/linear_row_pitch.hpp"
#include "gpu/texture/bc_decode.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/live_renderer.hpp"
#include "shared/live/submit_renderer/guest_mip_levels.hpp"
#include "shared/live/submit_renderer/image_resources.hpp"
#include "shared/live/submit_renderer/native_texel_format.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <utility>

namespace prosper::frontend::submit_renderer {
namespace {

using prosper::gpu::MipChainLevel;
using prosper::gpu::MipChainPlan;
using prosper::gpu::ShaderResource;

// One layer as the 2D texture that it is.
ShaderResource layer_of(const ShaderResource& resource) {
    ShaderResource layer = resource;
    layer.img_dim = 1u;
    layer.depth = 1u;
    if (!resource.in_mip_tail) layer.gpu_addr += resource.layer_mip_offset_bytes;
    layer.layer_stride_bytes = 0;
    layer.layer_mip_offset_bytes = 0;
    layer.compression_enabled = false;
    layer.metadata_addr = 0;
    return layer;
}

LayerFormat layer_format(const ShaderResource& layer, bool (*can_sample_blocks)(VkFormat)) {
    LayerFormat out;
    if (const uint32_t block_bytes = prosper::gpu::bc_block_bytes(layer.format)) {
        out.guest_element_bytes = block_bytes;
        const auto native = static_cast<VkFormat>(native_bc_sampled_format(layer, true));
        out.decode_blocks = native == VK_FORMAT_UNDEFINED || !can_sample_blocks(native);
        if (!out.decode_blocks) {
            out.format = native;
            out.block = 4;
            out.image_element_bytes = block_bytes;
        }
        return out;
    }
    out.guest_element_bytes = guest_texel_bytes(layer);
    // The sRGB view of the image is made from the resource's own flag.
    ShaderResource plain = layer;
    plain.srgb = false;
    const VkFormat native = native_texel_format(plain);
    if (native != VK_FORMAT_UNDEFINED) out.format = native;
    out.image_element_bytes = color_texel_bytes(out.format);
    return out;
}

// Where the levels of a layer are, or only the selected one where the others cannot be placed.
MipChainPlan layer_levels(const ShaderResource& layer) {
    const uint32_t block_bytes = prosper::gpu::bc_block_bytes(layer.format);
    MipChainPlan plan = block_bytes
                            ? prosper::gpu::shader_resource_block_mip_chain_plan(layer, block_bytes)
                            : prosper::gpu::shader_resource_mip_chain_plan(layer);
    if (plan.valid) return plan;
    if (layer.declared_mip_levels > 1u) {
        static std::mutex mutex;
        static std::set<uint64_t> reported;
        const std::lock_guard<std::mutex> lock(mutex);
        if (reported.size() < 32u && reported.insert(layer.gpu_addr).second)
            std::fprintf(
                stderr,
                "[layers] 0x%llx %ux%u format=%u tile=%u: only the first of %u levels can be "
                "placed, so every read gets that one\n",
                static_cast<unsigned long long>(layer.gpu_addr), layer.width, layer.height,
                static_cast<unsigned>(layer.format), layer.tile_mode, layer.declared_mip_levels);
    }
    const uint32_t block = block_bytes ? 4u : 1u;
    const uint32_t width = (layer.width + block - 1u) / block;
    const uint32_t height = (layer.height + block - 1u) / block;
    const uint32_t bytes = block_bytes ? block_bytes : guest_texel_bytes(layer);
    MipChainLevel level;
    level.width = layer.width;
    level.height = layer.height;
    level.in_tail = layer.in_mip_tail;
    level.tail_x = layer.mip_tail_x;
    level.tail_y = layer.mip_tail_y;
    level.tail_block_bytes = layer.mip_tail_bytes;
    level.byte_size =
        prosper::gpu::tile_mode_is_tiled(layer.tile_mode)
            ? prosper::gpu::tiled_elements_bytes(width, height, bytes, layer.tile_mode)
            : size_t{prosper::gpu::resolved_linear_row_pitch(layer, width, bytes)} * height;
    plan = {};
    plan.levels.push_back(level);
    plan.level_count = 1u;
    plan.allocation_bytes = level.in_tail ? level.tail_block_bytes : level.byte_size;
    return plan;
}

size_t level_bytes(const MipChainLevel& level, uint32_t block, uint32_t element_bytes) {
    const size_t width = (level.width + block - 1u) / block;
    const size_t height = (level.height + block - 1u) / block;
    return width * height * element_bytes;
}

// The levels of one layer in the guest's elements, one after the other.
std::vector<uint8_t> read_layer(const ShaderResource& resource, const LayeredSource& source,
                               uint32_t index) {
    const uint32_t block = prosper::gpu::bc_block_bytes(source.layer.format) ? 4u : 1u;
    const uint32_t element = source.format.guest_element_bytes;
    size_t bytes = 0;
    for (const MipChainLevel& level : source.plan.levels)
        bytes += level_bytes(level, block, element);
    std::vector<uint8_t> texels(bytes);
    const uint64_t base = source.base + source.stride * index;
    if (prosper::gpu::tile_mode_is_tiled(resource.tile_mode)) {
        read_guest_mip_levels(resource, source.plan, base, block, element, texels);
        return texels;
    }
    const uint32_t width = (source.layer.width + block - 1u) / block;
    const uint32_t height = (source.layer.height + block - 1u) / block;
    const size_t row = size_t{width} * element;
    const size_t pitch = prosper::gpu::resolved_linear_row_pitch(source.layer, width, element);
    for (uint32_t y = 0; y < height; ++y)
        (void)copy_shader_resource(resource, texels.data() + y * row, base + y * pitch, row);
    return texels;
}

// The guest's texels in the form the image keeps them.
void convert_level(const LayeredSource& source, const MipChainLevel& level, const uint8_t* in,
                   size_t in_bytes, uint8_t* out, size_t out_bytes) {
    if (source.format.decode_blocks) {
        prosper::gpu::bc_decode_surface(out, in, in_bytes, level.width, level.height,
                                        source.layer.format);
        return;
    }
    std::memcpy(out, in, std::min(in_bytes, out_bytes));
}

}   // namespace

LayeredSource layered_source(const ShaderResource& resource, uint32_t layers,
                       bool (*can_sample_blocks)(VkFormat)) {
    LayeredSource out;
    out.layers = layers;
    out.layer = layer_of(resource);
    out.format = layer_format(out.layer, can_sample_blocks);
    out.plan = layer_levels(out.layer);
    out.base = out.layer.gpu_addr - out.plan.levels[0].byte_offset;
    out.stride = resource.layer_stride_bytes ? resource.layer_stride_bytes : out.plan.allocation_bytes;
    return out;
}

std::shared_ptr<const std::vector<uint8_t>>
read_layers(const ShaderResource& resource, const LayeredSource& source,
          const std::vector<std::optional<ClearColour>>& cleared) {
    const LayerFormat& format = source.format;
    size_t layer_bytes = 0;
    for (const MipChainLevel& level : source.plan.levels)
        layer_bytes += level_bytes(level, format.block, format.image_element_bytes);
    std::vector<uint8_t> pixels(layer_bytes * source.layers);
    const uint32_t block = prosper::gpu::bc_block_bytes(source.layer.format) ? 4u : 1u;
    for (uint32_t layer = 0; layer < source.layers; ++layer) {
        if (cleared[layer]) {
            size_t out = 0;
            for (const MipChainLevel& level : source.plan.levels) {
                std::vector<uint8_t> texels(
                    level_bytes(level, format.block, format.image_element_bytes));
                fill_cleared_native_texels(format.format, *cleared[layer], texels);
                std::ranges::copy(texels, pixels.begin() +
                                              static_cast<ptrdiff_t>(out + layer * texels.size()));
                out += texels.size() * source.layers;
            }
            continue;
        }
        const std::vector<uint8_t> guest = read_layer(resource, source, layer);
        size_t in = 0, out = 0;
        for (const MipChainLevel& level : source.plan.levels) {
            const size_t in_bytes = level_bytes(level, block, format.guest_element_bytes);
            const size_t out_bytes = level_bytes(level, format.block, format.image_element_bytes);
            convert_level(source, level, guest.data() + in, in_bytes,
                          pixels.data() + out + layer * out_bytes, out_bytes);
            in += in_bytes;
            out += out_bytes * source.layers;
        }
    }
    return std::make_shared<const std::vector<uint8_t>>(std::move(pixels));
}

}   // namespace prosper::frontend::submit_renderer
