// A dispatch's module: equal words are one object, and what is known about them is worked out once.
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/resources/spirv_module.hpp"

namespace {
using prosper::gpu::SpirvModule;

// s_endpgm
std::vector<uint32_t> program() {
    const uint32_t end = 0xbf810000u;
    return prosper::gpu::recompile_compute(&end, 1, nullptr, prosper::gpu::ComputeShaderConfig{});
}

TEST(SpirvModule, EqualWordsAreOneModule) {
    const SpirvModule first(program());
    ASSERT_FALSE(first.empty());
    const SpirvModule second(program());
    EXPECT_EQ(first, second);
    EXPECT_EQ(first.id(), second.id());
    EXPECT_EQ(first.data(), second.data());

    std::vector<uint32_t> words = first;
    words.back() ^= 1u;
    const SpirvModule other(words);
    EXPECT_NE(first, other);
    EXPECT_NE(first.id(), other.id());
    EXPECT_EQ(other.words(), words);
}

TEST(SpirvModule, AnIdentityIsNotGivenAgain) {
    uint64_t gone = 0;
    {
        const SpirvModule first({1, 2, 3});
        gone = first.id();
    }
    const SpirvModule again({1, 2, 3});
    EXPECT_NE(again.id(), gone) << "a cache may still know the old one";
    EXPECT_NE(again.id(), 0u);
}

TEST(SpirvModule, NoWordsIsNoModule) {
    const SpirvModule none;
    EXPECT_EQ(none, SpirvModule(std::vector<uint32_t>{}));
    EXPECT_EQ(none.id(), 0u);
    ASSERT_NE(none.shared_words(), nullptr);
    EXPECT_TRUE(none.shared_words()->empty());
}

TEST(SpirvModule, SharedWordsOutliveTheModule) {
    std::shared_ptr<const std::vector<uint32_t>> words;
    {
        const SpirvModule module({4, 5});
        words = module.shared_words();
    }
    EXPECT_EQ(*words, (std::vector<uint32_t>{4, 5}));
}

TEST(SpirvModule, ItsInterfaceIsTheOneReadFromTheWords) {
    using enum prosper::gpu::SpirvShaderStage;
    const SpirvModule module(program());
    for (const auto stage : {Compute, Fragment}) {
        const auto shared =
            prosper::gpu::validate_spirv_descriptor_interface(module, nullptr, 0, stage, false);
        const auto direct = prosper::gpu::validate_spirv_descriptor_interface(
            module.words(), nullptr, 0, stage, false);
        EXPECT_EQ(shared.ok(), stage == Compute);
        EXPECT_EQ(direct.ok(), shared.ok());
        EXPECT_EQ(direct.descriptors.size(), shared.descriptors.size());
    }
    const SpirvModule broken({0u});
    EXPECT_FALSE(
        prosper::gpu::validate_spirv_descriptor_interface(broken, nullptr, 0, Compute, false).ok());
}

TEST(SpirvModule, TheSubgroupMinimumIsStillFound) {
    // Header, OpModuleProcessed "Prosper.ComputeSubgroupMin=32", OpTypeVoid.
    const char text[32] = "Prosper.ComputeSubgroupMin=32";
    std::vector<uint32_t> words{0x07230203u, 0x00010300u, 0, 2, 0, (9u << 16) | 330u};
    for (size_t at = 0; at < sizeof text; at += 4)
        words.push_back(uint32_t(uint8_t(text[at])) | uint32_t(uint8_t(text[at + 1])) << 8 |
                        uint32_t(uint8_t(text[at + 2])) << 16 |
                        uint32_t(uint8_t(text[at + 3])) << 24);
    words.insert(words.end(), {(2u << 16) | 19u, 1u});
    EXPECT_EQ(prosper::gpu::compute_spirv_min_subgroup_size(words), 32u);
}
}   // namespace
