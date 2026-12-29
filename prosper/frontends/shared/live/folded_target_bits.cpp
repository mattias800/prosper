// Rebuilds the guest's texels of a colour target the renderer folded into RGBA8 UNORM. Declared in
// folded_target_bits.hpp.
#include "shared/live/folded_target_bits.hpp"
#include "diagnostics/exit_reports.hpp"
#include "shared/compute/compute_buffer_bytes.hpp"
#include "shared/live/cpu_rtt_snapshot_pool.hpp"
#include "shared/live/live_target_format.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

namespace prosper::frontend {
namespace {

using prosper::gpu::DataFormat;
using prosper::gpu::LiveTargetPixelFormat;

// The nearest `max` + 1 level step to an eight-bit UNORM value.
constexpr uint32_t requantize(uint8_t value, uint32_t max) {
    return (value * max * 2u + 255u) / 510u;
}

struct GuestLayout {
    uint32_t bytes = 0;   // per texel
    LiveTargetPixelFormat held_as = LiveTargetPixelFormat::Rgba8Unorm;
    bool restorable = false;
};

GuestLayout guest_layout(VkFormat format) {
    switch (format) {
        case VK_FORMAT_R16_UNORM: return {2, LiveTargetPixelFormat::R16Uint, true};
        case VK_FORMAT_R16G16_UNORM: return {4, LiveTargetPixelFormat::Rg16Uint, true};
        case VK_FORMAT_R16G16B16A16_UNORM: return {8, LiveTargetPixelFormat::Rgba16Uint, true};
        case VK_FORMAT_B5G6R5_UNORM_PACK16:
        case VK_FORMAT_R5G6B5_UNORM_PACK16: return {2, LiveTargetPixelFormat::R16Uint, true};
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
            return {4, LiveTargetPixelFormat::Rgb10a2Uint, true};
        default: return {live_target_guest_format_bytes(format)};   // 0 when it is not known
    }
}

// Red is in the low bits of the first format and blue in those of the second.
void restore_unorm10(bool red_low, const uint8_t* rgba8, size_t texels, uint8_t* out) {
    const size_t low = red_low ? 0 : 2;
    for (size_t t = 0; t < texels; ++t) {
        const uint8_t* texel = rgba8 + t * 4;
        const uint32_t word = requantize(texel[low], 1023) | (requantize(texel[1], 1023) << 10) |
                              (requantize(texel[2 - low], 1023) << 20) |
                              (requantize(texel[3], 3) << 30);
        std::memcpy(out + t * 4, &word, sizeof(word));
    }
}

// The same of 5_6_5.
void restore_unorm565(bool red_low, const uint8_t* rgba8, size_t texels, uint8_t* out) {
    const size_t low = red_low ? 0 : 2;
    for (size_t t = 0; t < texels; ++t) {
        const uint8_t* texel = rgba8 + t * 4;
        const auto word = static_cast<uint16_t>(requantize(texel[low], 31) |
                                                (requantize(texel[1], 63) << 5) |
                                                (requantize(texel[2 - low], 31) << 11));
        std::memcpy(out + t * 2, &word, sizeof(word));
    }
}

template <size_t Channels>
void restore_unorm16(const uint8_t* rgba8, size_t texels, uint8_t* out) {
    for (size_t t = 0; t < texels; ++t)
        for (size_t c = 0; c < Channels; ++c) {
            const auto channel = static_cast<uint16_t>(rgba8[t * 4 + c] * 257u);
            std::memcpy(out + (t * Channels + c) * 2, &channel, sizeof(channel));
        }
}

void restore_texels(VkFormat format, const uint8_t* rgba8, size_t texels, uint8_t* out) {
    switch (format) {
        case VK_FORMAT_R16_UNORM: return restore_unorm16<1>(rgba8, texels, out);
        case VK_FORMAT_R16G16_UNORM: return restore_unorm16<2>(rgba8, texels, out);
        case VK_FORMAT_R16G16B16A16_UNORM: return restore_unorm16<4>(rgba8, texels, out);
        case VK_FORMAT_B5G6R5_UNORM_PACK16:
        case VK_FORMAT_R5G6B5_UNORM_PACK16:
            return restore_unorm565(format == VK_FORMAT_B5G6R5_UNORM_PACK16, rgba8, texels, out);
        default:
            return restore_unorm10(format == VK_FORMAT_A2B10G10R10_UNORM_PACK32, rgba8, texels,
                                   out);
    }
}

CpuRttSnapshotPoolStats& pool_stats() {
    static CpuRttSnapshotPoolStats stats;
    static const bool once = [] {
        prosper::diagnostics::register_exit_report(
            [] { print_cpu_rtt_snapshot_pool_stats("rtt-pool-restored", pool_stats()); });
        return true;
    }();
    (void)once;
    return stats;
}

bool reads_bits(DataFormat view) {
    return view == DataFormat::Uint8 || view == DataFormat::Uint16 || view == DataFormat::Uint32 ||
           view == DataFormat::Uint2_10_10_10 || view == DataFormat::Unorm2_10_10_10 ||
           view == DataFormat::Uint10_11_11 || view == DataFormat::Unorm5_6_5 ||
           view == DataFormat::Float32;
}

}   // namespace

bool live_target_holds_guest_bits(VkFormat guest_format, VkFormat host_format) {
    return guest_format == VK_FORMAT_UNDEFINED || guest_format == host_format ||
           live_target_component_order_bgra(guest_format, host_format) ||
           (host_format == VK_FORMAT_R8G8B8A8_UNORM &&
            (guest_format == VK_FORMAT_R8G8B8A8_SRGB || guest_format == VK_FORMAT_B8G8R8A8_UNORM ||
             guest_format == VK_FORMAT_B8G8R8A8_SRGB));
}

void announce_folded_target(VkFormat guest) {
    LiveTargetPixelFormat kept{};
    if (live_target_pixel_format_from_vk(guest, kept) || guest_format_is_bgra_integer(guest) ||
        guest == VK_FORMAT_A2R10G10B10_UINT_PACK32 || guest == VK_FORMAT_A2R10G10B10_UNORM_PACK32 ||
        live_target_holds_guest_bits(guest, VK_FORMAT_R8G8B8A8_UNORM))
        return;
    static std::array<std::atomic<bool>, 256> reported{};
    const auto index = std::min<size_t>(static_cast<size_t>(guest), reported.size() - 1);
    if (reported[index].exchange(true, std::memory_order_relaxed)) return;
    std::fprintf(stderr,
                 "[folded-target] a render target of VkFormat %d is kept as 8-bit RGBA: values "
                 "outside 0..1 and finer steps are lost\n",
                 static_cast<int>(guest));
}

FoldedTarget restore_folded_target_bits(prosper::gpu::LiveTargetSnapshot& snapshot, DataFormat view,
                                        uint32_t components, bool storage) {
    const auto guest = static_cast<VkFormat>(snapshot.guest_format);
    const bool wants_bits =
        reads_bits(view) || (storage && snapshot.format == LiveTargetPixelFormat::Rgba8Unorm);
    if (!wants_bits ||
        live_target_holds_guest_bits(guest, live_target_pixel_format_vk(snapshot.format)))
        return FoldedTarget::Unfolded;
    if (snapshot.guest_memory_current) return FoldedTarget::GuestMemory;
    const GuestLayout layout = guest_layout(guest);
    if (layout.bytes && layout.bytes != guest_view_texel_bytes(view, components))
        return FoldedTarget::GuestMemory;
    if (!layout.restorable || snapshot.format != LiveTargetPixelFormat::Rgba8Unorm ||
        !snapshot.pixels)
        return FoldedTarget::Lost;
    // Pooled: the buffer is as large as the target, and a target is often restored every frame.
    static CpuRttSnapshotPool pool(size_t{128} * 1024 * 1024, 4, &pool_stats());
    const uint8_t* rgba8 = snapshot.pixels->data();
    const size_t texels = snapshot.pixels->size() / 4;
    snapshot.pixels =
        pool.build(texels * layout.bytes,
                   [&](uint8_t* out) {
                       parallel_compute_texels(
                           texels, texels * (4 + layout.bytes), [&](size_t begin, size_t end) {
                               restore_texels(guest, rgba8 + begin * 4, end - begin,
                                              out + begin * layout.bytes);
                           });
                   })
            .pixels;
    snapshot.format = layout.held_as;
    return FoldedTarget::Restored;
}

std::array<char, 96> lost_bits_detail(const prosper::gpu::LiveTargetSnapshot& held,
                                      uint64_t program) {
    std::array<char, 96> text{};
    std::snprintf(text.data(), text.size(), " (guest VkFormat %u held as %s, code=0x%llx)",
                  held.guest_format, live_target_pixel_format_name(held.format),
                  static_cast<unsigned long long>(program));
    return text;
}

void report_store_over_lost_bits(const prosper::gpu::ShaderResource& view,
                                 const prosper::gpu::LiveTargetSnapshot& held, uint64_t program) {
    static std::mutex mutex;
    static std::set<std::pair<uint64_t, uint64_t>> seen;
    {
        const std::scoped_lock lock(mutex);
        if (seen.size() >= 256u || !seen.emplace(program, view.gpu_addr).second) return;
    }
    std::fprintf(stderr,
                 "[compute] program 0x%llx stores to image 0x%llx %ux%u fmt=%u x%u over a render "
                 "target whose bits are gone (guest VkFormat %u held as %s): texels it does not "
                 "write come from guest memory\n",
                 static_cast<unsigned long long>(program),
                 static_cast<unsigned long long>(view.gpu_addr), view.width, view.height,
                 static_cast<unsigned>(view.format), view.num_components, held.guest_format,
                 live_target_pixel_format_name(held.format));
}

void report_renderer_image_cpu_copy(const prosper::gpu::ShaderResource& view,
                                    const prosper::gpu::LiveTargetSnapshot& held, uint64_t program,
                                    bool storage, const char* why_not_in_place) {
    static std::mutex mutex;
    static std::set<std::pair<uint64_t, uint64_t>> seen;
    {
        const std::scoped_lock lock(mutex);
        if (seen.size() >= 256u || !seen.emplace(program, view.gpu_addr).second) return;
    }
    std::fprintf(stderr,
                 "[compute] program 0x%llx %s image 0x%llx %ux%u fmt=%u x%u through a CPU copy of "
                 "the renderer's %ux%u %s target (guest VkFormat %u): not bound on the GPU because "
                 "%s\n",
                 static_cast<unsigned long long>(program), storage ? "stores to" : "samples",
                 static_cast<unsigned long long>(view.gpu_addr), view.width, view.height,
                 static_cast<unsigned>(view.format), view.num_components, held.width, held.height,
                 live_target_pixel_format_name(held.format), held.guest_format, why_not_in_place);
}

}   // namespace prosper::frontend
