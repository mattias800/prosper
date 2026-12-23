// graphics_user_data.hpp -- the user SGPR words of a graphics draw, as a resource (#5608).
//
// Compute and the NGG subgroup shell take their user SGPRs from push constants. The vertex and
// fragment shells take them from one small constant buffer in the stage's resource table, which
// binding, upload, capture and replay already handle. Only a program that reads such a word as a
// value has the resource (ir/analysis/value_uses.hpp).
#pragma once

#include "gpu/resources/shader_resources.hpp"

#include <algorithm>
#include <cstdint>

namespace prosper::gpu {

// SRT byte offsets of real descriptors are small, so this one names the resource. It has no guest
// address and no other key, so no instruction resolves to it.
inline constexpr uint32_t kGraphicsUserDataSrtOffset = 0xFFFFFFF0u;
inline constexpr uint32_t kMaxGraphicsUserWords = 32;
// The first user SGPR: a pixel shader has no words before it, and a merged ES/GS stage has eight.
inline constexpr uint32_t kPixelUserSgprBase = 0;
inline constexpr uint32_t kMergedVertexUserSgprBase = 8;

inline bool is_graphics_user_data(const ShaderResource& r) {
    return r.srt_offset == kGraphicsUserDataSrtOffset && r.cls == ResourceClass::ConstantBuffer &&
           r.gpu_addr == 0 && r.fetch_pc == 0xFFFFFFFFu && r.sgpr_base == 0xFFFFFFFFu && r.size &&
           r.size % 4 == 0 && r.size <= kMaxGraphicsUserWords * 4;
}

inline const ShaderResource* graphics_user_data(const ShaderResourceTable* table) {
    if (!table) return nullptr;
    const auto found = std::ranges::find_if(table->resources, is_graphics_user_data);
    return found == table->resources.end() ? nullptr : &*found;
}

// Word i of the resource is the stage's user SGPR i. Zero without the resource.
inline uint32_t graphics_user_words(const ShaderResourceTable* table) {
    const ShaderResource* resource = graphics_user_data(table);
    return resource ? resource->size / 4 : 0;
}

// The table for whoever asks about the program's own resources: null when the user data is all
// there is.
inline const ShaderResourceTable* guest_resources(const ShaderResourceTable* table) {
    return table && table->resources.size() == 1 && graphics_user_data(table) ? nullptr : table;
}

}   // namespace prosper::gpu
