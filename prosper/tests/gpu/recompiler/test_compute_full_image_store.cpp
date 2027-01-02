// When does a compute dispatch store every texel of a 3D image?
//
// The program is a volume clear an Unreal title runs each frame: 4x4x4 groups, coordinates
// `group * 4 + local`, one unconditional image_store. The renderer used to refuse it because it still
// owned old volumes in the same memory. Every other case here must stay "not proved".
#include "gpu/recompiler/compute_full_image_store.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <cstdint>
#include <gtest/gtest.h>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

constexpr uint32_t kEnd = 0xbf810000u, kVgpr = 0x100u, kBinding = 5;
constexpr uint32_t inline_int(uint32_t v) {
    return 128u + v;
}

// v_lshl_add_u32 dst, s<sgpr>, <shift>, v<vgpr>
Words lshl_add(uint32_t dst, uint32_t sgpr, uint32_t shift, uint32_t vgpr) {
    return {0xd7460000u | dst, sgpr | inline_int(shift) << 9 | (kVgpr + vgpr) << 18};
}
Words store(uint32_t srsrc = 0, uint32_t dmask = 0xf, uint32_t dim = 2) {
    return {0xf0200000u | dmask << 8 | dim << 3, 4u | (srsrc / 4) << 16};
}
Words operator+(Words a, const Words& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
// NOLINTBEGIN(bugprone-throwing-static-initialization): test programs, a throw fails the run
const Words kCoordinates = lshl_add(4, 10, 2, 0) + lshl_add(5, 11, 2, 1) + lshl_add(6, 12, 2, 2);
const Words kClear = Words{0xbfa00001u} + kCoordinates +
                     Words{0x7e000280u, 0x7e020280u, 0x7e040280u, 0x7e060280u} + store() +
                     Words{0xbf8cc07fu, kEnd};
// NOLINTEND(bugprone-throwing-static-initialization)

class FullImageStore : public ::testing::Test {
protected:
    void SetUp() override {
        config_.user_sgprs.assign(10, 0);
        config_.local_x = config_.local_y = config_.local_z = 4;
        config_.tidig_comp_cnt = 2;
        config_.tgid_x_en = config_.tgid_y_en = config_.tgid_z_en = true;
        config_.dispatch_launch.known = ComputeDispatchLaunchState::kAll;
        config_.dispatch_launch.initiator = 1;
        config_.dispatch_launch.num_thread = {4, 4, 4};
        launch(16, 16, 16);
        ShaderResource image;
        image.cls = ResourceClass::StorageImage;
        image.img_dim = 2;
        image.binding = kBinding;
        image.sgpr_base = 0;
        image.width = image.height = image.depth = 64;
        table_.resources.push_back(image);
    }
    void launch(uint32_t x, uint32_t y, uint32_t z) {
        config_.dispatch_launch.dimensions = {x, y, z};
        config_.threads_x = x * 4, config_.threads_y = y * 4, config_.threads_z = z * 4;
    }
    // Empty when proved, else the reason.
    std::string gap(const Words& code) {
        std::vector<Rdna2Inst> program;
        rdna2_walk(code.data(), code.size(), program);
        const char* reason = compute_full_image_store_gap(program, config_, table_, kBinding);
        return reason ? reason : "";
    }
    ComputeShaderConfig config_;
    ShaderResourceTable table_;
};
constexpr const char* kPosition = "a coordinate is not the thread's own position";
}   // namespace

TEST_F(FullImageStore, AClearOfTheWholeVolumeIsProved) {
    EXPECT_EQ(gap(kClear), "");
    launch(17, 16, 16);
    EXPECT_EQ(gap(kClear), "") << "threads outside the image store nothing";
}

TEST_F(FullImageStore, AFlatImageNeedsTwoCoordinates) {
    const Words program =
        lshl_add(4, 10, 2, 0) + lshl_add(5, 11, 2, 1) + store(0, 0xf, 1) + Words{kEnd};
    EXPECT_EQ(gap(program), "the image is not one complete level") << "one slice of a volume";
    EXPECT_EQ(gap(kClear), "");
    for (const uint32_t dim : {1u, 5u}) {
        table_.resources[0].img_dim = dim;
        table_.resources[0].depth = 1;
        launch(16, 16, 1);
        EXPECT_EQ(gap(program), "") << dim;
        EXPECT_EQ(gap(kClear), "the image is not one complete level") << dim;
        launch(16, 15, 1);
        EXPECT_EQ(gap(program), "too few groups for the image's size") << dim;
        table_.resources[0].depth = 2;
        launch(16, 16, 1);
        EXPECT_EQ(gap(program), "the image is not one complete level") << "one layer of two";
    }
}

TEST_F(FullImageStore, OneGroupShortInAnyDirectionIsNot) {
    for (int axis = 0; axis < 3; ++axis) {
        launch(axis == 0 ? 15 : 16, axis == 1 ? 15 : 16, axis == 2 ? 15 : 16);
        EXPECT_EQ(gap(kClear), "too few groups for the image's size") << axis;
    }
}

TEST_F(FullImageStore, AStoreSomeThreadsMaySkipIsNot) {
    const uint32_t cmpx_gt_u32 = 0x7c000000u | 0xd4u << 17 | 1u << 9 | kVgpr;
    const char* mask = "the thread mask changes before the store";
    EXPECT_EQ(gap(kCoordinates + Words{0xbf850002u} + store() + Words{kEnd}),
              "a branch before the store");
    EXPECT_EQ(gap(kCoordinates + Words{cmpx_gt_u32} + store() + Words{kEnd}), mask);
    EXPECT_EQ(gap(kCoordinates + Words{0xbe94246au} + store() + Words{kEnd}), mask) << "saveexec";
    EXPECT_EQ(gap(kCoordinates + Words{0xbefe0480u} + store() + Words{kEnd}), mask) << "s_mov_b64";
    EXPECT_EQ(gap(kCoordinates + Words{kEnd} + store() + Words{kEnd}),
              "the program does not store to this image");
}

TEST_F(FullImageStore, OtherSpellingsOfTheSamePositionAreProved) {
    // s_lshl_b32 s14, s10, 2 ; v_add_nc_u32 v4, s14, v0 ; v_lshlrev_b32 v7, 2, v7 after v_mov v7, s11
    const Words x{0x8f0e820au, 0x4a08000eu};
    const Words y{0x7e0e020bu, 0x340e0e82u, 0x4a0a0307u};
    ASSERT_EQ(gap(x + y + lshl_add(6, 12, 2, 2) + store() + Words{kEnd}), "");
}

TEST_F(FullImageStore, AnyOtherCoordinateIsNot) {
    const auto with_x = [&](const Words& x) {
        return gap(x + lshl_add(5, 11, 2, 1) + lshl_add(6, 12, 2, 2) + store() + Words{kEnd});
    };
    ASSERT_EQ(with_x(lshl_add(4, 10, 2, 0)), "");
    EXPECT_EQ(with_x(lshl_add(4, 10, 3, 0)), kPosition) << "gaps between the groups";
    EXPECT_EQ(with_x(lshl_add(4, 10, 1, 0)), kPosition) << "groups overlap";
    EXPECT_EQ(with_x(lshl_add(4, 11, 2, 1)), kPosition) << "y twice, x never";
    EXPECT_EQ(with_x(lshl_add(4, 10, 2, 1)), "a coordinate mixes two axes");
    EXPECT_EQ(with_x(lshl_add(4, 3, 2, 0)), kPosition) << "an application value is unknown";
    EXPECT_EQ(with_x(lshl_add(4, 10, 2, 0) + Words{0x4a080881u}), kPosition) << "x + 1";
    EXPECT_EQ(with_x(lshl_add(4, 10, 2, 0) + Words{0x7e080280u}), kPosition) << "x replaced by 0";
    // image_load of four words into v[2:5] replaces x with something read from memory.
    EXPECT_EQ(with_x(lshl_add(4, 10, 2, 0) + Words{0xf0000f10u, 0x00020204u}), kPosition);
    config_.tidig_comp_cnt = 1;   // the launch does not provide the z position
    EXPECT_EQ(with_x(lshl_add(4, 10, 2, 0)), kPosition);
}

TEST_F(FullImageStore, PartOfATexelOrOfTheImageIsNot) {
    EXPECT_EQ(gap(kCoordinates + store(0, 0x7) + Words{kEnd}),
              "the store is not a plain four-component 2D or 3D store");
    EXPECT_EQ(gap(kCoordinates + store(0, 0xf, 5) + Words{kEnd}),
              "the store is not a plain four-component 2D or 3D store");
    table_.resources[0].declared_mip_levels = 2;
    EXPECT_EQ(gap(kClear), "the image is not one complete level");
}

TEST_F(FullImageStore, TheStoreMustReachThisImage) {
    const char* other = "the program does not store to this image";
    EXPECT_EQ(gap(kCoordinates + store(16) + Words{kEnd}), other);
    // s_mov_b32 s2, 0: the descriptor registers no longer hold what the driver put there.
    EXPECT_EQ(gap(kCoordinates + Words{0xbe820380u} + store() + Words{kEnd}), other);
    // Loaded descriptors are known by the store's own place in the program.
    const Words loaded = kCoordinates + store(16) + Words{kEnd};
    table_.resources[0].sgpr_base = 0xffffffffu;
    table_.resources[0].fetch_pc = 6;
    EXPECT_EQ(gap(loaded), "");
    table_.resources[0].fetch_pc = 8;
    EXPECT_EQ(gap(loaded), other);
}

TEST_F(FullImageStore, AnUnprovedLaunchIsNot) {
    config_.dispatch_launch.known &= ~ComputeDispatchLaunchState::kDimZ;
    EXPECT_EQ(gap(kClear), "the dispatch may have partial groups");
    SetUp();
    config_.dispatch_launch.initiator |= 2;   // PARTIAL_TG_EN
    EXPECT_EQ(gap(kClear), "the dispatch may have partial groups");
}
