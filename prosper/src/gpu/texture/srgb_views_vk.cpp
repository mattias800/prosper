#include "gpu/texture/srgb_views_vk.hpp"

#include <atomic>
#include <cstdio>

namespace prosper::gpu {

::VkFormat sampled_view_format(::VkFormat stored, bool srgb) {
    if (!srgb) return stored;
    if (const ::VkFormat view = srgb_view_format(stored); view != VK_FORMAT_UNDEFINED) return view;
    static std::atomic<uint32_t> reported{0};
    if (reported.fetch_add(1, std::memory_order_relaxed) < 16)
        std::fprintf(stderr,
                     "[srgb] a texture with an sRGB format is held as VkFormat %d, which has no "
                     "sRGB view: its colours are read without the conversion\n",
                     static_cast<int>(stored));
    return stored;
}

}   // namespace prosper::gpu
