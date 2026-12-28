// test_constant_level_stores -- image_store_mip to a level the program names as a constant.
//
// Demon's Souls builds mip chains in one dispatch: image_store writes level 0, then the lanes that
// survive a v_cmpx write level 1, 2 and 3 with image_store_mip, the level coming from a v_mov of a
// constant. Only a store proven to go to level 0 of an image without other levels was admitted.
//
// WHAT EACH TEST KILLS:
//   StoreNamesItsLevel            the use keeps the whole chain, or the wrong level
//   LevelBehindANarrowedExec      EXEC changed earlier in the program disables the proof
//   StalePastExecChange           a level written for other lanes is believed
//   LevelOutsideTheChain          a store the hardware drops becomes a write to some level
//   ShapeNamesTheLevelRegister    the level is read from another address register
//   StoresWithoutProofAreRefused  the emitter drops an unproven level
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"

using namespace prosper::gpu;

namespace {

constexpr uint32_t kEnd = 0xBF810000u;
constexpr uint32_t kCmpx = 0x7DA40100u;   // v_cmpx_eq_u32 v0, v0
constexpr uint32_t mov_level(uint32_t level) {
    return 0x7E1E0280u + level;   // v_mov_b32 v15, level
}
// image_store_mip v[0:3], v[13:15], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D, as the game has it.
constexpr std::array<uint32_t, 2> kStore{0xF0240F08u, 0x0000000Du};

// 256x256 RGBA16F, 64KB_R_X, levels 0 to 3.
std::array<uint32_t, 8> chain() {
    std::array<uint32_t, 8> t8{};
    t8[0] = 0x00400000u;
    t8[1] = (71u << 20u) | (3u << 30u);
    t8[2] = 63u | (255u << 14u);
    t8[3] = 0xFACu | (3u << 16u) | (27u << 20u) | (9u << 28u);
    t8[5] = 3u << 4u;
    return t8;
}

std::vector<SrtUse> uses_for(std::vector<uint32_t> code) {
    code.insert(code.end(), {kStore[0], kStore[1], kEnd});
    const auto t8 = chain();
    std::vector<SrtUse> uses;
    resolve_dynamic_fetch(code.data(), code.size(), t8.data(), 8u, 0, &uses);
    return uses;
}

}   // namespace

TEST(ConstantLevelStores, StoreNamesItsLevel) {
    for (uint32_t level = 0; level < 4u; ++level) {
        const auto uses = uses_for({mov_level(level)});
        ASSERT_EQ(uses.size(), 1u);
        EXPECT_TRUE(uses[0].is_storage_image);
        EXPECT_TRUE(uses[0].proven_zero_mip) << "level " << level;
        const DecodedImageDescriptor d = decode_image_descriptor(uses[0].t8.data());
        EXPECT_EQ(d.base_level, level);
        EXPECT_EQ(d.last_level, level);
        EXPECT_EQ(d.max_mip, 3u) << "the allocation still holds the whole chain";
        EXPECT_EQ(d.width, 256u);
    }
}

TEST(ConstantLevelStores, LevelBehindANarrowedExec) {
    const auto uses = uses_for({kCmpx, mov_level(1u)});
    ASSERT_EQ(uses.size(), 1u);
    EXPECT_TRUE(uses[0].proven_zero_mip);
}

TEST(ConstantLevelStores, StalePastExecChange) {
    const auto uses = uses_for({mov_level(1u), kCmpx});
    ASSERT_EQ(uses.size(), 1u);
    EXPECT_FALSE(uses[0].proven_zero_mip);
}

TEST(ConstantLevelStores, LevelOutsideTheChain) {
    const auto uses = uses_for({mov_level(4u)});
    ASSERT_EQ(uses.size(), 1u);
    EXPECT_FALSE(uses[0].proven_zero_mip);
    EXPECT_EQ(uses[0].t8, chain());
}

TEST(ConstantLevelStores, ShapeNamesTheLevelRegister) {
    const auto level_register = [](std::vector<uint32_t> words) {
        uint32_t reg = 0;
        const Rdna2Inst in = rdna2_decode_one(words.data(), words.size());
        return rdna2_mimg_zero_mip_shape(in, &reg) ? static_cast<int>(reg) : -1;
    };
    EXPECT_EQ(level_register({kStore[0], kStore[1]}), 15);
    EXPECT_EQ(level_register({0xF0240F10u, 0x0000000Du}), 16) << "3D: x, y, z, level";
    EXPECT_EQ(level_register({0xF0240F28u, 0x0000000Du}), 16) << "2D array: x, y, layer, level";
    EXPECT_EQ(level_register({0xF0240F12u, 0x0000000Du, 0x00070605u}), 7) << "3D, listed registers";
    EXPECT_EQ(level_register({0xF0240F0Au, 0x0000000Du, 0x00070605u}), -1) << "one too many";
}

TEST(ConstantLevelStores, StoresWithoutProofAreRefused) {
    const std::vector<uint32_t> code{kStore[0], kStore[1], kEnd};
    ShaderResource image;
    image.cls = ResourceClass::StorageImage;
    image.format = DataFormat::Float16;
    image.num_components = 4;
    image.binding = 3;
    image.fetch_pc = 0;
    image.img_dim = 1;
    image.width = image.height = 128;
    image.depth = 1;
    ShaderResourceTable table;
    table.resources.push_back(image);
    ComputeShaderConfig config;
    config.user_sgprs.resize(8u);
    EXPECT_TRUE(recompile_compute(code.data(), code.size(), &table, config).empty());
    table.resources[0].proven_zero_mip = true;
    EXPECT_FALSE(recompile_compute(code.data(), code.size(), &table, config).empty());
}
