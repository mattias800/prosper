// Rebuilds the guest's texels of a colour target the renderer folded into RGBA8 UNORM. Declared in
// folded_target_bits.hpp.
#include "shared/live/folded_target_bits.hpp"
#include "shared/live/live_target_format.hpp"
#include "shared/live/unorm10_snapshot.hpp"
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

static_assert(kUnorm10GuestFormat == VK_FORMAT_A2B10G10R10_UNORM_PACK32);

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
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
            return {4, LiveTargetPixelFormat::Rgb10a2Uint, true};
        default: return {live_target_guest_format_bytes(format)};   // 0 when it is not known
    }
}

void restore_texel(VkFormat format, uint32_t bytes, const uint8_t* rgba8, uint8_t* out) {
    if (format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
        format == VK_FORMAT_A2R10G10B10_UNORM_PACK32) {
        // The first format has red in the low bits, the second has blue there.
        const bool red_low = format == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        const uint32_t word = requantize(rgba8[red_low ? 0 : 2], 1023) |
                              (requantize(rgba8[1], 1023) << 10) |
                              (requantize(rgba8[red_low ? 2 : 0], 1023) << 20) |
                              (requantize(rgba8[3], 3) << 30);
        std::memcpy(out, &word, sizeof(word));
        return;
    }
    for (uint32_t c = 0; c < bytes / 2; ++c) {
        const auto channel = static_cast<uint16_t>(rgba8[c] * 257u);
        std::memcpy(out + size_t{c} * 2, &channel, sizeof(channel));
    }
}

bool reads_bits(DataFormat view) {
    return view == DataFormat::Uint8 || view == DataFormat::Uint16 || view == DataFormat::Uint32 ||
           view == DataFormat::Uint2_10_10_10 || view == DataFormat::Float32;
}

}   // namespace

bool live_target_holds_guest_bits(VkFormat guest_format, VkFormat host_format) {
    return guest_format == VK_FORMAT_UNDEFINED || guest_format == host_format ||
           (host_format == VK_FORMAT_R8G8B8A8_UNORM &&
            (guest_format == VK_FORMAT_R8G8B8A8_SRGB || guest_format == VK_FORMAT_B8G8R8A8_UNORM ||
             guest_format == VK_FORMAT_B8G8R8A8_SRGB));
}

FoldedTarget restore_folded_target_bits(prosper::gpu::LiveTargetSnapshot& snapshot, DataFormat view,
                                        uint32_t components) {
    const auto guest = static_cast<VkFormat>(snapshot.guest_format);
    if (!reads_bits(view) ||
        live_target_holds_guest_bits(guest, live_target_pixel_format_vk(snapshot.format)))
        return FoldedTarget::Unfolded;
    const GuestLayout layout = guest_layout(guest);
    if (layout.bytes && layout.bytes != guest_view_texel_bytes(view, components))
        return FoldedTarget::OtherAllocation;
    if (!layout.restorable || snapshot.format != LiveTargetPixelFormat::Rgba8Unorm ||
        !snapshot.pixels)
        return FoldedTarget::Lost;
    const std::vector<uint8_t>& rgba8 = *snapshot.pixels;
    auto texels = std::make_shared<std::vector<uint8_t>>(rgba8.size() / 4 * layout.bytes);
    for (size_t i = 0; i < rgba8.size() / 4; ++i)
        restore_texel(guest, layout.bytes, &rgba8[i * 4], &(*texels)[i * layout.bytes]);
    snapshot.pixels = std::move(texels);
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

}   // namespace prosper::frontend
