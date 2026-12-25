// #3204: does a compute binding's guest format match the SPIR-V storage-image format the module
// declares? Extracted from execute_item, where it was an unnamed `||` chain.
//
// The permissive direction is the dangerous one: a false "native" binds the guest image directly and
// the shader reads it with the wrong element type. Every arm below therefore has a rejection partner.
#include "gpu/resources/spirv_storage_match.hpp"
#include <gtest/gtest.h>
#include <cstdio>

using prosper::gpu::DataFormat;
using prosper::gpu::SpirvStorageDeclaration;
using prosper::gpu::spirv_native_float_storage;
using prosper::gpu::spirv_native_uint_storage;

static constexpr uint32_t R32UI = prosper::gpu::kSpirvImageFormatR32ui,
                          R16UI = prosper::gpu::kSpirvImageFormatR16ui,
                          R8UI = prosper::gpu::kSpirvImageFormatR8ui,
                          RGBA8UI = prosper::gpu::kSpirvImageFormatRgba8ui,
                          RGB10A2UI = prosper::gpu::kSpirvImageFormatRgb10a2ui;

#define CHECK(c, m) EXPECT_TRUE(c) << (m)

static SpirvStorageDeclaration uint_decl(uint32_t fmt, bool atomic = false) {
    SpirvStorageDeclaration d{}; d.numeric_class_is_uint = true; d.atomic_access = atomic;
    d.storage_image_format = fmt; return d;
}

TEST(SpirvStorageMatch, Contract) {
    printf("== spirv storage match (#3204) ==\n");

    // Float: the module's word is sufficient, no format pair to check.
    SpirvStorageDeclaration f{}; f.numeric_class_is_float = true;
    CHECK(spirv_native_float_storage(f), "a float storage image is native on the module's word");
    SpirvStorageDeclaration u{}; u.numeric_class_is_uint = true;
    CHECK(!spirv_native_float_storage(u), "a uint declaration is not a float storage image");

    // The established uint pairs.
    CHECK(spirv_native_uint_storage(uint_decl(R32UI), DataFormat::Uint32, 1),
          "Uint32 x1 <-> R32ui");
    CHECK(spirv_native_uint_storage(uint_decl(R8UI), DataFormat::Uint8, 1), "Uint8 x1 <-> R8ui");
    CHECK(spirv_native_uint_storage(uint_decl(RGBA8UI), DataFormat::Uint8, 4),
          "Uint8 x4 <-> Rgba8ui");
    CHECK(spirv_native_uint_storage(uint_decl(R16UI), DataFormat::Uint16, 1),
          "Uint16 x1 <-> R16ui");

    const auto packed = [](const SpirvStorageDeclaration& decl, DataFormat format, uint32_t n) {
        return spirv_native_uint_storage(decl, format, n);
    };
    CHECK(packed(uint_decl(RGB10A2UI), DataFormat::Uint2_10_10_10, 4),
          "Uint2_10_10_10 x4 <-> Rgb10a2ui");
    // Both are four channels in four bytes, so only the declared format tells them apart.
    CHECK(!packed(uint_decl(RGBA8UI), DataFormat::Uint2_10_10_10, 4),
          "Uint2_10_10_10 is NOT native against an Rgba8ui declaration");
    CHECK(!packed(uint_decl(RGB10A2UI), DataFormat::Uint8, 4),
          "Uint8 x4 is NOT native against an Rgb10a2ui declaration");
    CHECK(!packed(uint_decl(RGB10A2UI), DataFormat::Unorm2_10_10_10, 4),
          "the UNORM reading of the same word is not an integer image");

    // The module's declared format must match the guest's -- a right-width guess is not enough.
    CHECK(!spirv_native_uint_storage(uint_decl(R16UI), DataFormat::Uint32, 1),
          "Uint32 x1 is NOT native against an R16ui declaration");
    CHECK(!spirv_native_uint_storage(uint_decl(R8UI), DataFormat::Uint8, 4),
          "component count is part of the pair: Uint8 x4 is not R8ui");

    CHECK(packed(uint_decl(prosper::gpu::kSpirvImageFormatRg8ui), DataFormat::Uint8, 2),
          "Uint8 x2 <-> Rg8ui");
    CHECK(!packed(uint_decl(R16UI), DataFormat::Uint8, 2),
          "two bytes and one halfword are the same size, not the same texel");
    CHECK(!packed(uint_decl(0), DataFormat::Uint16, 3), "three channels have no format");

    // Atomics are served by a linear SSBO view, so a native bind would hand back the wrong object
    // however well the formats agree. This arm is why the check is not just a format comparison.
    CHECK(!spirv_native_uint_storage(uint_decl(R32UI, /*atomic=*/true), DataFormat::Uint32, 1),
          "atomic access is never a native storage image, even on a matching pair");

    // A float guest format has no uint pair -- absent means "not established", not "equivalent".
    CHECK(!spirv_native_uint_storage(uint_decl(R32UI), DataFormat::Float32, 1),
          "Float32 has no uint pair");
    // ...and a non-uint module never takes this path at all.
    SpirvStorageDeclaration neither{}; neither.storage_image_format = R32UI;
    CHECK(!spirv_native_uint_storage(neither, DataFormat::Uint32, 1),
          "a module declaring neither class is not a native uint storage image");
}
