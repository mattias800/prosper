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
        note_shader_variant(program, key, 2.0);
    }
    EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
    testing::internal::CaptureStderr();
    for (uint32_t i = 15; i < 20; ++i) {
        key.resources[0].stride = i;
        note_shader_variant(program, key, 2.0);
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
