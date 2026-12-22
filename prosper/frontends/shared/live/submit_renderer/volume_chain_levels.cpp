#include "shared/live/submit_renderer/volume_chain_levels.hpp"

#include "gpu/resources/volume_chain_upload.hpp"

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

bool append_volume_chain_levels(
    std::vector<uint8_t>& pixels, const prosper::gpu::MipChainPlan& plan,
    const prosper::gpu::ShaderResource& resource,
    const std::function<size_t(uint8_t*, uint64_t, size_t)>& read_guest) {
    constexpr uint32_t kTexelBytes = 4u; // RGBA8 in guest memory and in the backend
    const size_t level_zero_bytes = pixels.size();
    const auto staging = prosper::gpu::volume_chain_staging_layout(plan, kTexelBytes, kTexelBytes);
    const char* failure = nullptr;
    if (staging.offsets.size() < 2u || staging.offsets[1] != level_zero_bytes) {
        failure = "level layout does not match the decoded level zero";
    } else {
        std::vector<uint8_t> guest(static_cast<size_t>(plan.allocation_bytes));
        if (read_guest(guest.data(), resource.gpu_addr, guest.size()) != guest.size()) {
            failure = "guest allocation is not fully readable";
        } else {
            pixels.resize(static_cast<size_t>(staging.total_bytes));
            if (!prosper::gpu::upload_volume_chain_levels(
                    plan, guest.data(), guest.size(), resource.tile_mode, kTexelBytes, kTexelBytes,
                    false, pixels.data(), pixels.size(), staging.offsets.data(),
                    staging.offsets.size())) {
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

} // namespace prosper::frontend::submit_renderer
