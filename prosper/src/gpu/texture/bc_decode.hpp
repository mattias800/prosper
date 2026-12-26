// bc_decode.hpp — S3TC/BCn block decompression to linear RGBA8.
//
// PS5 art textures are commonly stored block-compressed (BC1/BC2/BC3 = DXT1/3/5). Since #3873 a plain
// 2D sampled BC texture uploads NATIVELY (VK_FORMAT_BC*) when the device can sample it -- see
// native_bc_sampled_format() in live_renderer -- except BC6H, which keeps this decoder and its
// UNORM8 clamp by default (#4496). This decoder remains the path for every other shape
// (cube, volume, array, a declared mip chain the backend must generate, compute), for devices that
// do not advertise BC sampling, for PROSPER_NO_NATIVE_BC=1, and for inspection/dump diagnostics of a
// native texture, whose texels are blocks. Pure + deterministic + testable:
// given the compressed block bytes for a WxH surface, produce W*H*4 RGBA8 (row-major, top-left origin).
//
// Standard S3TC/BPTC decode (Khronos data-format spec §18-19, MS D3D11 §19.5): a 4x4-texel block is
// 8 bytes (BC1/BC4) or 16 bytes (BC2/BC3/BC5/BC6/BC7). Implemented: BC1/BC2/BC3 (Messenger UI/text),
// BC4/BC5 (single/dual-channel ramps) and BC7 (mode-switched; DOLL's material atlases) — #290.
// BC6H UF16 (HDR half-float; DOLL's title skybox/probes, #273) decodes too — then CLAMPS to
// UNORM8, losing >1.0 energy like the fp16-surface path. The signed variants (BC4/5 SNORM, BC6H
// SF16) lose their negative values the same way; shapes that upload natively keep them.
#pragma once
#include <cstdint>
#include "gpu/resources/shader_resources.hpp"

namespace prosper::gpu {

// Bytes per 4x4 block for a block-compressed DataFormat (8 for BC1/BC4, 16 for the rest; 0 if `f` is
// not block-compressed).
uint32_t bc_block_bytes(DataFormat f);

// #325: can this sampled T# be uploaded as a real Vulkan array? BC graphics bindings use this
// resource-wide shape. A layered Float32 graphics binding consumed only through DIM=2D instead
// uses a base-slice 2D view, selected from reflection by live_renderer; a DIM=5 consumer uses
// the full array. The shader declaration and selected uploader view must agree.
//
// BC arrays decode to RGBA8; Float32 arrays expand to RGBA32F without narrowing.
// This is a descriptor-shape contract, independent of source residency or decode budget.
// The uploader rejects unsupported Float32 component/layout contracts explicitly.
//
// Formats whose array a draw sees as what its shader declares: an array for a DIM=5 instruction, the
// base slice for a DIM=2D one.
inline bool guest_array_follows_declaration(DataFormat format) {
    switch (format) {
        case DataFormat::Float32:
        case DataFormat::Float16:
        case DataFormat::Unorm8:
        case DataFormat::Unorm16:
        case DataFormat::Unorm2_10_10_10:
        case DataFormat::Float10_11_11: return true;
        default: return false;
    }
}
inline bool guest_texture_is_uploaded_array(uint32_t img_dim, uint32_t depth, DataFormat format) {
    return img_dim == 5u && depth > 1u &&
           (bc_block_bytes(format) != 0u || guest_array_follows_declaration(format));
}

// Decode a block-compressed surface `src` (bc_block_bytes(fmt) per 4x4 block, blocks row-major over a
// ceil(w/4) x ceil(h/4) grid) into `dst` as W*H*4 RGBA8. `dst` must hold width*height*4 bytes.
// `src_bytes` bounds the read (a short/absent source leaves the unreachable texels transparent-black).
// Returns true if `fmt` is a supported block format (BC1/BC2/BC3/BC4/BC5/BC6H/BC7), false otherwise
// (dst untouched). BC4 decodes to (R,0,0,255), BC5 to (R,G,0,255) — the hardware channel rule; the
// T# DST_SEL swizzle routes them.
bool bc_decode_surface(uint8_t* dst, const uint8_t* src, size_t src_bytes,
                       uint32_t width, uint32_t height, DataFormat fmt);

} // namespace prosper::gpu
