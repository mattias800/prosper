#pragma once
// sRGB surfaces. An image holds the guest's stored bytes in a UNORM format; whether the hardware
// converts is a property of one use of it, so it is chosen by the VIEW:
//   - a texture whose T# format is sRGB is decoded to linear light when it is read;
//   - a colour target whose CB NUMBER_TYPE is SRGB is encoded when it is written, and blended in
//     linear light.
// The same memory can be a UNORM target and an sRGB texture, and the reverse.
#include <vulkan/vulkan.h>

#include <array>

namespace prosper::gpu {

// The sRGB format with the same texels, or VK_FORMAT_UNDEFINED. Only formats that every device with
// the UNORM one can sample.
constexpr ::VkFormat srgb_view_format(::VkFormat stored) {
    switch (stored) {
        case VK_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_SRGB;
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
        case VK_FORMAT_BC2_UNORM_BLOCK: return VK_FORMAT_BC2_SRGB_BLOCK;
        case VK_FORMAT_BC3_UNORM_BLOCK: return VK_FORMAT_BC3_SRGB_BLOCK;
        case VK_FORMAT_BC7_UNORM_BLOCK: return VK_FORMAT_BC7_SRGB_BLOCK;
        default: return VK_FORMAT_UNDEFINED;
    }
}

constexpr bool guest_target_is_srgb(::VkFormat guest_target) {
    return guest_target == VK_FORMAT_R8G8B8A8_SRGB || guest_target == VK_FORMAT_B8G8R8A8_SRGB;
}

// Lets an image be viewed as sRGB. The list names both formats, so a driver keeps its colour
// compression. Must outlive vkCreateImage; `info` keeps a pointer to this object.
class SrgbViewsAllowed {
public:
    explicit SrgbViewsAllowed(VkImageCreateInfo& info)
        : formats_{info.format, srgb_view_format(info.format)} {
        if (formats_[1] == VK_FORMAT_UNDEFINED ||
            (info.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0u)
            return;
        info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        list_.viewFormatCount = 2;
        list_.pViewFormats = formats_.data();
        list_.pNext = info.pNext;
        info.pNext = &list_;
    }
    SrgbViewsAllowed(const SrgbViewsAllowed&) = delete;
    SrgbViewsAllowed& operator=(const SrgbViewsAllowed&) = delete;
    SrgbViewsAllowed(SrgbViewsAllowed&&) = delete;
    SrgbViewsAllowed& operator=(SrgbViewsAllowed&&) = delete;
    ~SrgbViewsAllowed() = default;

private:
    std::array<::VkFormat, 2> formats_;
    VkImageFormatListCreateInfo list_{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
};

// The format of a sampled view of an image that holds `stored`.
::VkFormat sampled_view_format(::VkFormat stored, bool srgb);

// An sRGB format cannot be stored to, so a view of an image that allows storage names its own use.
inline constexpr VkImageViewUsageCreateInfo kSampledViewUsage{
    VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, nullptr, VK_IMAGE_USAGE_SAMPLED_BIT};

}   // namespace prosper::gpu
