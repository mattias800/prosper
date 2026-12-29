// image_one_row.hpp — a 1D image is a 2D image with one row, and a 1D array a 2D array of those.
//
// The front half publishes both that way (image_descriptor_dim), so textures, storage images, their
// tiling and their views have one path. What is left is the instruction, whose address has no y. The
// MIMG routes lower it as its 2D counterpart, and this file says which address operand of the guest
// each operand of the 2D form comes from.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <cstdint>

namespace prosper::gpu::ir {

inline constexpr uint32_t kDim1d = 0u, kDim2d = 1u, kDim1dArray = 4u, kDim2dArray = 5u;

// Address operands the guest does not have, in place of a VGPR number.
inline constexpr int kOneRowY = -1;          // the middle of the row, or texel row 0
inline constexpr int kOneRowGradient = -2;   // y does not change

// Whether `in` addresses a published one-row image without y. The shader cache keys a program with
// such an instruction by the height. An offset packs one field per axis
// and a level changes the address length, so those forms stay refused.
inline bool one_row_image_access(const Rdna2Inst& in, const ShaderResource& resource) {
    if (in.mimg_dim != kDim1d && in.mimg_dim != kDim1dArray) return false;
    if (resource.img_dim != kDim2d && resource.img_dim != kDim2dArray) return false;
    if (resource.height != 1u) return false;
    const uint32_t sample = rdna2_mimg_sample_opcode(in.opcode);
    const bool sampled = sample >= 0x20u && sample <= 0x4fu && (sample & 0x10u) == 0u;
    const bool atomic = in.opcode == 0x0fu || (in.opcode >= 0x11u && in.opcode <= 0x1au);
    return in.opcode == 0x00u || in.opcode == 0x08u || atomic || sampled;
}

// Whether IMAGE_GET_RESINFO asks the 1D size of a one-row image.
inline bool one_row_image_query(const Rdna2Inst& in, const ShaderResource& resource) {
    return in.opcode == 0x0eu && in.mimg_dim == kDim1d && resource.img_dim == kDim2d &&
           resource.height == 1u;
}

// The guest's address operand for operand `slot` of the 2D form, or one of the two constants above.
constexpr int one_row_guest_slot(uint32_t opcode, uint32_t slot) {
    const uint32_t sample = rdna2_mimg_sample_opcode(opcode);
    uint32_t before = 0, gradients = 0;
    if (sample >= 0x20u) {
        const uint32_t variant = sample & 7u;
        before = ((sample >> 3) & 1u) + (variant == 5u || variant == 6u ? 1u : 0u);
        gradients = variant == 2u || variant == 3u ? 2u : 0u;   // per screen direction, in 2D
    }
    if (slot < before) return static_cast<int>(slot);
    uint32_t body = slot - before;
    if (body < 2u * gradients)
        return body % 2u ? kOneRowGradient : static_cast<int>(before + body / 2u);
    body -= 2u * gradients;
    if (body == 1u) return kOneRowY;
    return static_cast<int>(before + gradients + (body ? body - 1u : 0u));
}

}   // namespace prosper::gpu::ir
