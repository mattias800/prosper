// The texels of a storage image of a draw, between guest memory and the Vulkan image that stands for
// it: the guest's own format where the program was translated for it (kDrawStorageFormats), and four raw
// 32-bit channels otherwise.
#pragma once
#include "gpu/resources/shader_resources.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/native_storage_format.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace prosper::frontend {

// The format that a program of a draw declares for this image, if it holds the guest's own texels.
inline VkFormat native_draw_storage_format(const prosper::gpu::SpirvDescriptorBinding& binding,
                                           const prosper::gpu::ShaderResource& r) {
    const bool native =
        binding.storage_image_format == 0u &&
        binding.image_numeric_class == prosper::gpu::SpirvImageNumericClass::Float &&
        binding.image_dim == 1u && !binding.image_arrayed;
    return native ? native_storage_vk_format(r.format, r.num_components ? r.num_components : 1u)
                  : VK_FORMAT_UNDEFINED;
}

struct DrawStorageImage {
    prosper::gpu::DataFormat format{};
    uint32_t components = 1, guest_texel = 0;
    uint32_t mip_tail_bytes = 0;
    bool native = false;
    StorageImageLayout at;

    [[nodiscard]] size_t image_bytes() const {
        const size_t texels = static_cast<size_t>(at.width) * at.height * at.depth;
        return texels <= SIZE_MAX / 16u ? texels * (native ? guest_texel : 16u) : 0u;
    }

    [[nodiscard]] bool load(const std::vector<uint8_t>& guest, std::vector<uint8_t>& image) const {
        if (!native)
            return storage_image_materialize_raw_uvec4(
                guest.data(), guest.size(), format, components, at.width, at.height, at.depth,
                at.tile_mode, at.in_mip_tail, mip_tail_bytes, at.mip_tail_x, at.mip_tail_y,
                reinterpret_cast<uint32_t*>(image.data()), image.size() / sizeof(uint32_t));
        if (!image_bytes() || image.size() < image_bytes()) return false;
        if (at.tile_mode)
            return storage_image_detile_texels(guest.data(), guest.size(), guest_texel, at,
                                               image.data());
        if (guest.size() > image.size()) return false;
        std::memcpy(image.data(), guest.data(), guest.size());
        return true;
    }

    [[nodiscard]] bool store(const uint8_t* image, uint8_t* guest, size_t guest_bytes,
                             size_t row_pitch) const {
        if (native)
            return storage_image_tile_texels(image, guest_texel, at, guest, guest_bytes, row_pitch);
        return storage_image_writeback_raw_uvec4(
            reinterpret_cast<const uint32_t*>(image), image_bytes() / sizeof(uint32_t), format,
            components, at.width, at.height, at.depth, at.tile_mode, at.in_mip_tail, mip_tail_bytes,
            at.mip_tail_x, at.mip_tail_y, guest, guest_bytes, row_pitch);
    }
};

}   // namespace prosper::frontend
