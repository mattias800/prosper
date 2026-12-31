#include "shared/live/submit_renderer/volume_chain_levels.hpp"

#include "gpu/resources/volume_chain_upload.hpp"
#include "gpu/texture/bc_decode.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/submit_renderer/native_texel_format.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <tuple>

namespace prosper::frontend::submit_renderer {

void decode_volume_level_zero(uint8_t* pixels, size_t pixel_bytes, const uint8_t* guest,
                              size_t guest_bytes, const prosper::gpu::ShaderResource& resource,
                              uint32_t bytes_per_texel) {
    std::memset(pixels, 0, pixel_bytes);
    if (prosper::gpu::detile_volume_source(pixels, guest, guest_bytes, resource, bytes_per_texel))
        return;
    static std::atomic<uint32_t> reported{0};
    if (reported.fetch_add(1, std::memory_order_relaxed) < 32)
        std::fprintf(stderr,
                     "[texture-upload] 3D texture addr=0x%llx %ux%ux%u tile_mode=%u: level 0 could "
                     "not be read from %zu guest bytes -- uploading zeros\n",
                     static_cast<unsigned long long>(resource.gpu_addr), resource.width,
                     resource.height, resource.depth, resource.tile_mode, guest_bytes);
}

size_t block_volume_source_bytes(const prosper::gpu::ShaderResource& resource, bool tiled) {
    const prosper::gpu::ShaderResource blocks = prosper::gpu::blocks_as_texels(resource);
    const uint32_t block_bytes = prosper::gpu::bc_block_bytes(resource.format);
    return tiled ? prosper::gpu::volume_source_bytes(blocks, block_bytes)
                 : size_t{blocks.width} * blocks.height * blocks.depth * block_bytes;
}

void decode_block_compressed_volume(
    std::vector<uint8_t>& pixels, const prosper::gpu::ShaderResource& resource,
    const std::function<size_t(uint8_t*, uint64_t, size_t)>& read_guest) {
    const prosper::gpu::ShaderResource blocks = prosper::gpu::blocks_as_texels(resource);
    const uint32_t block_bytes = prosper::gpu::bc_block_bytes(resource.format);
    const size_t slice = size_t{blocks.width} * blocks.height * block_bytes;
    const size_t slice_pixels = size_t{resource.width} * resource.height * 4u;
    std::fill(pixels.begin(), pixels.end(), uint8_t{0});
    if (pixels.size() != slice_pixels * resource.depth) return;
    std::vector<uint8_t> linear(slice * resource.depth);
    if (prosper::gpu::tile_mode_is_tiled(resource.tile_mode)) {
        std::vector<uint8_t> guest(prosper::gpu::volume_source_bytes(blocks, block_bytes));
        const size_t got = read_guest(guest.data(), resource.gpu_addr, guest.size());
        decode_volume_level_zero(linear.data(), linear.size(), guest.data(), got, blocks,
                                 block_bytes);
    } else {
        (void)read_guest(linear.data(), resource.gpu_addr, linear.size());
    }
    for (uint32_t z = 0; z < resource.depth; ++z)
        (void)prosper::gpu::bc_decode_surface(pixels.data() + slice_pixels * z,
                                              linear.data() + slice * z, slice, resource.width,
                                              resource.height, resource.format);
}

bool append_volume_chain_levels(
    std::vector<uint8_t>& pixels, const prosper::gpu::MipChainPlan& plan,
    const prosper::gpu::ShaderResource& resource,
    const std::function<size_t(uint8_t*, uint64_t, size_t)>& read_guest) {
    // The same in the backend and in the guest, unless that is in blocks.
    const uint32_t texel_bytes =
        prosper::gpu::bc_block_bytes(resource.format) ? 4u : guest_texel_bytes(resource);
    const size_t level_zero_bytes = pixels.size();
    const auto staging = prosper::gpu::volume_chain_staging_layout(plan, texel_bytes, texel_bytes);
    const char* failure = nullptr;
    if (staging.offsets.size() < 2u || staging.offsets[1] != level_zero_bytes) {
        failure = "level layout does not match the decoded level zero";
    } else {
        std::vector<uint8_t> guest(static_cast<size_t>(plan.allocation_bytes));
        if (read_guest(guest.data(), resource.gpu_addr, guest.size()) != guest.size()) {
            failure = "guest allocation is not fully readable";
        } else {
            pixels.resize(static_cast<size_t>(staging.total_bytes));
            bool complete = true;
            if (prosper::gpu::bc_block_bytes(resource.format)) {
                for (uint32_t level = 1; complete && level < plan.level_count; ++level) {
                    const auto& size = plan.levels[level];
                    complete = prosper::gpu::decode_volume_chain_level(
                        pixels.data() + staging.offsets[level],
                        size_t{size.width} * size.height * size.depth * texel_bytes, plan, level,
                        guest.data(), guest.size(), resource.tile_mode, resource.format);
                }
            } else {
                complete = prosper::gpu::upload_volume_chain_levels(
                    plan, guest.data(), guest.size(), resource.tile_mode, texel_bytes, texel_bytes,
                    false, pixels.data(), pixels.size(), staging.offsets.data(),
                    staging.offsets.size());
            }
            if (!complete) {
                pixels.resize(level_zero_bytes);
                failure = "a level could not be read";
            }
        }
    }
    if (!failure) return true;
    static std::atomic<uint32_t> reported{0};
    if (reported.fetch_add(1, std::memory_order_relaxed) < 32)
        std::fprintf(stderr,
                     "[texture-upload] 3D mip chain addr=0x%llx %ux%ux%u levels=%u: %s -- "
                     "uploading level 0\n",
                     static_cast<unsigned long long>(resource.gpu_addr), resource.width,
                     resource.height, resource.depth, plan.level_count, failure);
    return false;
}

namespace {
void report_volume_chain_level_zero_only(const prosper::gpu::ShaderResource& r) {
    static std::mutex mutex;
    static std::set<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>> seen;
    {
        const std::scoped_lock lock(mutex);
        if (seen.size() >= 64u || !seen.emplace(static_cast<uint32_t>(r.format), r.num_components,
                                                r.width, r.height, r.depth)
                                       .second)
            return;
    }
    std::fprintf(stderr,
                 "[texture-upload] 3D mip chain addr=0x%llx fmt=%u x%u %ux%ux%u levels=%u: this "
                 "format's smaller levels are not uploaded -- sampling level 0 only\n",
                 static_cast<unsigned long long>(r.gpu_addr), static_cast<unsigned>(r.format),
                 r.num_components, r.width, r.height, r.depth, r.declared_mip_levels);
}

} // namespace

prosper::gpu::MipChainPlan uploaded_volume_chain(const prosper::gpu::ShaderResource& r,
                                                 VkFormat integer_format) {
    if (r.declared_mip_levels < 2u) return {};
    const uint32_t block_bytes = prosper::gpu::bc_block_bytes(r.format);
    prosper::gpu::MipChainPlan plan =
        block_bytes ? prosper::gpu::shader_resource_block_mip_chain_plan(r, block_bytes)
                    : prosper::gpu::shader_resource_mip_chain_plan(r);
    if (!plan.valid) return {};
    if (block_bytes || (r.format == prosper::gpu::DataFormat::Unorm8 && r.num_components == 4u) ||
        (integer_format != VK_FORMAT_UNDEFINED &&
         r.format != prosper::gpu::DataFormat::Uint10_11_11))
        return plan;
    report_volume_chain_level_zero_only(r);
    return {};
}

} // namespace prosper::frontend::submit_renderer
