// Copies row 0 of one image to another through the real compute backend: a small dispatch that
// writes part of its storage image. Shared by the renderer-target tests.
#pragma once
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "shared/live/live_compute.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace prosper::test::row_copy {
using namespace prosper::gpu;
inline constexpr uint32_t kWidth = 256, kHeight = 2;

// Copies row 0 of the texture at s[0:7] to the storage image at s[8:15].
inline constexpr uint32_t kCopyRowZero[] = {0x7e080300u, 0x7e0a0280u, 0xf0000f08u, 0x00000004u,
                                            0xbf8c3f70u, 0xf0200f08u, 0x00020004u, 0xbf810000u};

inline std::vector<uint8_t> pattern(size_t bytes, uint32_t seed) {
    std::vector<uint8_t> out(bytes);
    for (size_t i = 0; i < bytes; ++i) out[i] = static_cast<uint8_t>(i * 37 + i / 256 + seed);
    return out;
}

inline ShaderResource image(uint32_t binding, DataFormat format, uint32_t components,
                            std::vector<uint8_t>& guest) {
    ShaderResource r{};
    r.cls = binding == 4 ? ResourceClass::Texture : ResourceClass::StorageImage;
    r.binding = binding;
    r.sgpr_base = binding == 4 ? 0 : 8;
    r.img_dim = 1;
    r.width = kWidth;
    r.height = kHeight;
    r.depth = 1;
    r.format = format;
    r.num_components = components;
    r.gpu_addr = reinterpret_cast<uint64_t>(guest.data());
    r.size = static_cast<uint32_t>(guest.size());
    for (uint32_t c = 0; c < 4; ++c) r.swizzle[c] = 4 + c;
    return r;
}

// The dispatch of a one-row program over the texture at s[0:7] and the storage image at s[8:15].
// `native` false masks every storage-format capability off, so the storage image takes the raw
// uvec4 path. The item's module is empty when the program does not compile.
inline ComputeItem row_item(std::span<const uint32_t> code, const ShaderResource& from,
                            const ShaderResource& to, bool native = true) {
    static std::vector<uint32_t> dummy(4);
    ShaderResource buffer{};
    buffer.cls = ResourceClass::ConstantBuffer;
    buffer.binding = 2;
    buffer.format = DataFormat::Uint32;
    buffer.num_components = 1;
    buffer.stride = 4;
    buffer.size = 16;
    buffer.gpu_addr = reinterpret_cast<uint64_t>(dummy.data());
    ShaderResourceTable table;
    table.resources = {buffer, from, to};
    ComputeShaderConfig config;
    config.user_sgprs.resize(24);
    config.local_x = kWidth;
    config.local_y = config.local_z = 1;
    // The storage image has the view's own format where Vulkan has one, as in a live run.
    config.native_storage_format_support =
        native ? native_storage_format_support_bit(to.format, to.num_components) : 0;
    ComputeItem item;
    item.spirv = recompile_compute(code.data(), code.size(), &table, config);
    item.resources = std::make_shared<ShaderResourceTable>(table);
    item.user_sgprs = config.user_sgprs;
    item.launch.threads_x = item.launch.local_x = kWidth;
    item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    item.code_addr = 0x4713;
    return item;
}

inline bool copy_row_zero(const ShaderResource& from, const ShaderResource& to) {
    const ComputeItem item = row_item(kCopyRowZero, from, to);
    return !item.spirv.empty() && prosper::frontend::execute_live_compute_items({item});
}

}   // namespace prosper::test::row_copy
