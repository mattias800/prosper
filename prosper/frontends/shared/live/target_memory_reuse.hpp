#pragma once
// A game puts the images of a frame that do not live at the same time into the same memory. A compute
// program then sees the memory of a render target as an image with other texels: 007 First Light stores
// half floats where an R32F target was. Texel by texel the two have nothing in common, so the
// program takes guest memory, which first gets the bytes of the target.
#include "gpu/execute/renderer_volume_publication.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "shared/live/layer_writeback.hpp"
#include "shared/live/live_target_format.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>

namespace prosper::frontend {

// Whether texel (x, y) of `view` is made of other bytes than texel (x, y) of the target.
inline bool views_other_texels(const RttSurf& surface, const prosper::gpu::ShaderResource& view) {
    using prosper::gpu::DataFormat;
    const uint32_t bytes = guest_view_texel_bytes(view.format, view.num_components);
    if (!bytes) return false;
    if (bytes != surface.guest_layout.bytes_per_texel) return true;
    // The same bytes, but there is no conversion to or from a packed float.
    prosper::gpu::LiveTargetPixelFormat held{};
    if (view.format != DataFormat::Float10_11_11 ||
        !live_target_readable_format(surface.guest_format, host_format(surface), held))
        return false;
    const auto* row = prosper::gpu::color_target_format(held);
    return row && (row->view == DataFormat::Float32 || row->view == DataFormat::Float16);
}

inline void report_memory_reuse(uint64_t base, const RttSurf& surface,
                                const prosper::gpu::ShaderResource& view, const char* what) {
    static std::set<uint64_t> reported;
    if (reported.size() >= 64u || !reported.insert(base).second) return;
    std::fprintf(stderr,
                 "[target-reuse] the memory of target 0x%llx %ux%u (%u bytes a texel) is a %ux%u "
                 "image of %u bytes a texel for a compute program: %s\n",
                 static_cast<unsigned long long>(base), surface.w, surface.h,
                 surface.guest_layout.bytes_per_texel, view.width, view.height,
                 guest_view_texel_bytes(view.format, view.num_components), what);
}

// True when `view` has to take guest memory and may: it sees the memory of a target as other texels, and
// memory has what the game would find there. `reads` is false for a program that stores all of it.
inline bool view_takes_memory_of_target(RttCache& cache, const prosper::gpu::ShaderResource& view,
                                        bool reads) {
    const auto entry = cache.find(view.gpu_addr);
    if (entry == cache.end() || view.host_data || view.in_mip_tail) return false;
    RttSurf& surface = entry->second;
    const prosper::gpu::TargetGuestLayout& layout = surface.guest_layout;
    if (!surface.drawn || surface.volume_depth || layout.one_of_several || layout.in_tail ||
        layout.block != entry->first || !views_other_texels(surface, view))
        return false;
    const LayerBytes range = layer_guest_bytes(layout);
    if (!range.bytes) return false;
    reads = reads || prosper::gpu::gpu_capture_resource_footprint(view) < range.bytes;
    const auto takes = [&](const char* what) {
        report_memory_reuse(entry->first, surface, view, what);
        return true;
    };
    if (!reads) return takes("it stores every texel");
    if (surface.written_back) return true;
    // Without a watch nobody knows what the game has put there since. What it drew in an earlier frame
    // is not what it reads as something else now.
    if (!surface.drawn->since_drawn &&
        prosper::gpu::present_count() - surface.drawn->present > 1u)
        return takes("drawn too long ago, memory stays as it is");
    // Metadata that calls the old target compressed would hide the bytes.
    if (view.compression_enabled || !may_be_written_back(surface)) return false;
    const char* why_not = why_memory_keeps_its_bytes(cache, surface, range);
    if (surface.written_back) return takes(why_not);
    if (!why_not) why_not = write_back_layer(cache, entry->first, surface, range, nullptr);
    if (why_not) {
        report_memory_reuse(entry->first, surface, view, why_not);
        return false;
    }
    guest_gpu_write_drain_epoch().fetch_add(1, std::memory_order_relaxed);
    return takes("its bytes went to guest memory");
}

}   // namespace prosper::frontend
