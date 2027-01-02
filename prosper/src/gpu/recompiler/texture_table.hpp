// Textures that a shader picks from a table of T#s with an index only the GPU knows.
//
//     s_lshl_b32       vcc_lo, vcc_hi, 5
//     s_load_dwordx8   s[4:11], s[26:27], vcc_lo offset:0x158
//     image_sample     v[5:6], v[13:15], s[4:11], s[12:15]
//
// The front half reads every T# of the table and publishes each as an ordinary texture whose
// fetch_pc is texture_table_element_pc(use, element). The recompiler keeps the offset the load
// used and switches among those textures at the image instruction.
#pragma once
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/scalar_offset_form.hpp"
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace prosper::gpu {
struct ShaderResourceTable;

inline constexpr uint32_t kMaxTextureTableElements = 64;

// The place of a table's T#s in the memory its load reads: `first` + element * stride, both from
// the base with the load's immediate left out.
struct TextureTableShape {
    uint32_t stride = 0;
    int64_t first = 0;
    bool operator==(const TextureTableShape&) const = default;
};
// The shape for a scalar load of eight dwords whose register offset is unknown but for its `form`
// (ScalarLoadOffsets). Nullopt for another instruction or an offset that is not a whole number of T#s
// apart.
std::optional<TextureTableShape> texture_table_shape(const Rdna2Inst& in,
                                                     const ScalarOffsetForm& form);

// No program is 2^20 dwords long, so these name no instruction.
constexpr uint32_t texture_table_element_pc(uint32_t use_pc, uint32_t element) {
    return 0x80000000u | element << 20 | use_pc;
}

// One image instruction's table: the load, and the elements that hold a texture.
struct TextureTableUse {
    uint32_t load_pc = UINT32_MAX;
    TextureTableShape shape;
    std::vector<uint32_t> elements;
};
// By the pc of the image instruction. An instruction whose T# may also come from elsewhere than one
// load is left out, which leaves it without a texture.
std::map<uint32_t, TextureTableUse> texture_table_uses(const std::vector<Rdna2Inst>& ins,
                                                       const ShaderResourceTable* resources,
                                                       bool wave32);
}   // namespace prosper::gpu
