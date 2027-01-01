// test_shader_variants.cpp — a program that compiles again and again names the key field behind it.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/shader_variants.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <gtest/gtest.h>

#include <iterator>
#include <memory>
#include <string>
#include <vector>

using namespace prosper::gpu;

namespace {
ShaderCompileKey vertex_key() {
    ShaderCompileKey key;
    key.stage = ShaderProgramStage::Vertex;
    key.code = std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{0xbf810000u});
    key.resources.resize(2);
    return key;
}
}   // namespace

// Two mip chains of different lengths give the same module; one level and several do not, and the
// tail counts where the compiler asks about it.
TEST(ShaderVariants, AMipChainCountsAsOneLevelOrSeveral) {
    const auto key = [](ResourceClass cls, uint32_t levels, bool tail, bool loads_at_mip = false) {
        ShaderResource image;
        image.cls = cls;
        image.declared_mip_levels = levels;
        image.in_mip_tail = tail;
        ShaderResourceCompileKey compiled;
        compiled.set_mip_shape(image, loads_at_mip);
        return compiled;
    };
    constexpr auto kTexture = ResourceClass::Texture, kStorage = ResourceClass::StorageImage;
    EXPECT_TRUE(key(kTexture, 3, false) == key(kTexture, 12, true));
    EXPECT_FALSE(key(kTexture, 3, false, true) == key(kTexture, 12, true, true))
        << "a run-time level is clamped to the last one";
    EXPECT_FALSE(key(kTexture, 1, false) == key(kTexture, 2, false));
    EXPECT_FALSE(key(kTexture, 1, false) == key(kTexture, 1, true));
    EXPECT_TRUE(key(kStorage, 3, false) == key(kStorage, 12, false));
    EXPECT_FALSE(key(kStorage, 3, false) == key(kStorage, 3, true));
}

// The same program declares another image for an array of cubes than for one cube.
// A texture gains and loses levels while the game streams it. Ninja Gaiden 4's materials, four seconds
// of translation each, were translated again every time.
TEST(ShaderVariants, OnlyAProgramThatNamesALevelIsMadeForTheirNumber) {
    ShaderResource image;
    image.cls = ResourceClass::Texture;
    image.img_dim = 1;
    image.depth = 1;
    image.width = image.height = image.mip_chain_element_width = image.mip_chain_element_height =
        256;
    image.format = DataFormat::Unorm8;
    image.num_components = 4;
    image.mip_chain_bytes_per_block = 4;
    image.mip_chain_max_level = 8;
    image.tile_mode = 9;
    const auto key = [&](uint32_t levels, uint32_t image_instruction) {
        image.declared_mip_levels = levels;
        ShaderResourceTable table;
        table.resources = {image};
        std::vector<ShaderResourceCompileKey> out;
        append_shader_resource_compile_keys(
            ShaderProgramStage::Compute, table,
            std::make_shared<const std::vector<uint32_t>>(
                std::vector<uint32_t>{image_instruction, 0x00020000u, 0xbf810000u}),
            out);
        return out.at(0);
    };
    constexpr uint32_t load = 0xf0000f08u, load_mip = 0xf0040f08u;
    ASSERT_EQ(key(7, load_mip).materialized_mip_levels, 7u);
    EXPECT_EQ(key(7, load), key(5, load));
    EXPECT_NE(key(7, load_mip), key(5, load_mip));
}

TEST(ShaderVariants, AnArrayOfCubesIsAnotherModuleThanOneCube) {
    const auto keys = [](uint32_t faces) {
        ShaderResourceTable table;
        ShaderResource& cube = table.resources.emplace_back();
        cube.cls = ResourceClass::Texture;
        cube.img_dim = 3;
        cube.width = cube.height = 64;
        cube.depth = faces;
        cube.format = DataFormat::Unorm8;
        cube.num_components = 4;
        std::vector<ShaderResourceCompileKey> out;
        append_shader_resource_compile_keys(
            ShaderProgramStage::Fragment, table,
            std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{0xbf810000u}), out);
        return out;
    };
    EXPECT_FALSE(keys(6) == keys(12));
    EXPECT_TRUE(keys(12) == keys(102)) << "how many cubes there are is no part of the module";
}

TEST(ShaderVariants, NamesEveryKindOfDifference) {
    const auto base = vertex_key();
    EXPECT_TRUE(shader_key_differences(base, vertex_key()).empty()) << "equal words, other storage";
    auto other = base;
    other.numbers_invocations = true;
    other.resources[1].stride = 12;
    EXPECT_EQ(shader_key_differences(base, other),
              (std::vector<std::string>{"numbers_invocations", "resource.stride"}));
    other = base;
    other.resources.pop_back();
    EXPECT_EQ(shader_key_differences(base, other), std::vector<std::string>{"resource-count"});
    other = base;
    other.code = std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{0xbf800000u});
    EXPECT_EQ(shader_key_differences(base, other), std::vector<std::string>{"code"});
}

TEST(ShaderVariants, AnnouncesAProgramOnceItReachesSixteen) {
    reset_shader_variants_for_test();
    constexpr uint64_t program = 0x50d1b50000ull;
    auto key = vertex_key();
    testing::internal::CaptureStderr();
    for (uint32_t i = 0; i < 15; ++i) {
        key.resources[0].stride = i;
        note_shader_variant(program, key, 2.0, {});
    }
    EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
    testing::internal::CaptureStderr();
    for (uint32_t i = 15; i < 20; ++i) {
        key.resources[0].stride = i;
        note_shader_variant(program, key, 2.0, {});
    }
    EXPECT_EQ(testing::internal::GetCapturedStderr(),
              "[perf-alarm] rule=shader-variants program=0x50d1b50000 stage=vertex variants=16 "
              "compile-ms=32 changed=resource.stride:15\n");
    EXPECT_EQ(shader_variant_line(program),
              "program=0x50d1b50000 stage=vertex variants=20 compile-ms=40 "
              "changed=resource.stride:19");
}

// Hi-Fi Rush: one program, hundreds of vertex and instance counts. The draw pushes them.
TEST(ShaderVariants, TheVertexCountIsNoVariant) {
    // v_mov_b32 v1, 0; exp pos0 v0, v0, v1, v1 done; s_endpgm
    static const uint32_t code[] = {0x7e020280u, 0xf80008cfu, 0x01010000u, 0xbf810000u};
    const auto identity = [](uint32_t vertices, uint32_t instances) {
        ShaderResourceTable table;
        table.vertices_per_instance = vertices;
        table.instances = instances;
        uint64_t id = 0;
        const auto module = recompile_graphics_shader_cached_shared(
            ShaderProgramStage::Vertex, code, std::size(code), &table, nullptr, nullptr, &id);
        EXPECT_TRUE(module && !module->empty());
        return id;
    };
    EXPECT_EQ(identity(3, 1), identity(3000, 1));
    EXPECT_EQ(identity(3, 2), identity(3000, 2));
    EXPECT_EQ(identity(3, 1), identity(3000, 0)) << "an unknown instance count";
    EXPECT_NE(identity(3, 1), identity(0, 1)) << "without a count nothing is pushed";
}

TEST(ShaderVariants, TheExitReportNamesTheFieldsOfARepeatedModule) {
    reset_shader_variants_for_test();
    EXPECT_EQ(shader_compile_report(), "");
    const std::vector<uint32_t> first{1, 2, 3}, second{1, 2, 4};
    auto key = vertex_key();
    note_shader_variant(0x1000, key, 5.0, first);
    key.resources[0].stride = 8;
    note_shader_variant(0x1000, key, 6.0, second);   // the stride matters
    key.force_position_w = !key.force_position_w;
    note_shader_variant(0x1000, key, 7.0, second);   // and this does not
    note_shader_variant(0x2000, key, 1.0, second);   // another program
    key.resources[0].stride = 12;
    note_shader_variant(0x1000, key, 9.0, {});
    key.resources[0].stride = 16;
    note_shader_variant(0x1000, key, 9.0, {});
    EXPECT_EQ(shader_compile_report(),
              "[shader-compiles] 6 compiles of 2 programs took 37 ms; 1 (7 ms) gave a module the "
              "program already had; 2 (18 ms) were refused, 1 (9 ms) of them again\n"
              "[shader-compiles]   repeated=1 ms=9 only-changed=resource.stride\n"
              "[shader-compiles]   repeated=1 ms=7 only-changed=force_position_w");
}
