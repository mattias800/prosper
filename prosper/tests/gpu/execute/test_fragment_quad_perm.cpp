// DPP16 QUAD_PERM in a pixel shader reads another lane of the quad (#5570). Each pixel holds an
// integer that is not linear across its quad, so an estimate from derivatives cannot pass.
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "fixtures/render_runner.h"
#include <gtest/gtest.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;
constexpr uint32_t kSize = 16;
constexpr uint32_t kUntouched = 85;
constexpr uint32_t wqm = 0xbefe0a7e;   // s_wqm_b64 exec, exec

// v7 = 85; narrow EXEC; v7 = v4 of quad lane `control`; EXEC = -1; colour = v7 / 255
// `vop2`: the same in floats, with v7 = max(v4 of quad lane `control`, 0.0).
Words program(uint32_t control, const Words& narrow, bool bound_control = true, bool vop2 = false) {
    Words code{0x7e040f00, 0x7e060f01,               // v2, v3 = pixel x, y
               0xd5690004, 0x00020702,               // v4 = x * y
               0x340a0484, 0x3a080b04, 0x4a080704,   // v4 = (v4 ^ (x << 4)) + y
               0x360808ff, 0x7f,                     // v4 &= 127
               0x3a0c0702, 0x360c0c81,               // v6 = (x ^ y) & 1
               0x7e0e02ff, kUntouched};
    if (vop2) code.insert(code.end(), {0x7e080d04, 0x7e0e0d07});   // v4 and v7 to float
    code.insert(code.end(), narrow.begin(), narrow.end());
    code.insert(code.end(),
                {vop2 ? 0x200e0afau : 0x7e0e02fau,
                 0xff000004 | (control << 8) | (bound_control ? 0x80000u : 0u), 0xbefe04c1,
                 vop2 ? 0x7e0e0f07u : 0xbf800000u, 0x360e0eff, 0xff, 0x7e0e0d07, 0x100e0eff,
                 0x3b808081, 0x7e1002f2, 0xf800180f, 0x08070707, 0xbf810000});
    return code;
}
Words odd_lanes() {
    return {0x7da40c81};
}   // v_cmpx_eq_u32 1, v6: a checkerboard
// v6 = x & 1; v_cmpx_eq_u32 0, v6
Words left_column() {
    return {0x360c0481, 0x7da40c80};
}
bool odd(uint32_t x, uint32_t y) {
    return ((x ^ y) & 1) == 1;
}

uint32_t source(uint32_t x, uint32_t y) {
    return (((x * y) ^ (x << 4)) + y) & 127u;
}

Words compile(const Words& code) {
    const PixelSystemInputMapping inputs{0x300, 0x300};   // POS_X, POS_Y
    const uint64_t address = 0x5570000100ull;
    auto module = recompile_fragment(code.data(), code.size(), nullptr, &inputs, UINT32_MAX,
                                     nullptr, false, {RecompileDiagnosticStage::Fragment, address});
    EXPECT_FALSE(module.empty()) << last_terminal_reject_reason(address);
    return module;
}

Words triangle(float extent = 3.0f) {
    SpirvCompute b;
    b.begin_vertex();
    const auto vertex = b.vertex_invocation_id();
    const auto coordinate = [&](uint32_t index) {
        return b.sel(b.ucmp(Op_IEqual, vertex, b.uconst(index)), b.uconst(fbits(extent)),
                     b.uconst(fbits(-1.0f)));
    };
    b.export_position(coordinate(1), coordinate(2), b.uconst(0), b.uconst(fbits(1.0f)));
    return b.finish();
}

size_t count(const Words& module, uint32_t opcode) {
    size_t found = 0;
    for (size_t at = 5; at < module.size() && module[at] >> 16; at += module[at] >> 16)
        found += (module[at] & 0xffffu) == opcode;
    return found;
}

// `on(x, y)`: whether the guest's EXEC holds that pixel.
template <class On>
void render(uint32_t control, const Words& narrow, On on, bool bound_control = true,
            bool vop2 = false) {
    const auto& context = prosper::test::render_vk_ctx();
    if (!context.ok || !(context.subgroup_stages & VK_SHADER_STAGE_FRAGMENT_BIT) ||
        !(context.subgroup_operations & VK_SUBGROUP_FEATURE_QUAD_BIT))
        GTEST_SKIP() << "device has no quad operations in fragment shaders";
    const auto module = compile(program(control, narrow, bound_control, vop2));
    ASSERT_FALSE(module.empty());
    const auto pixels = prosper::test::render_triangle_rgba(triangle(), module, kSize, kSize);
    ASSERT_EQ(pixels.size(), size_t{kSize} * kSize * 4);
    for (uint32_t y = 0; y < kSize; ++y)
        for (uint32_t x = 0; x < kSize; ++x) {
            const uint32_t lane = (x & 1) + 2 * (y & 1);
            const uint32_t from = (control >> (2 * lane)) & 3;
            const uint32_t sx = (x & ~1u) + (from & 1), sy = (y & ~1u) + (from >> 1);
            const uint32_t value = on(sx, sy) ? source(sx, sy) : bound_control ? 0 : kUntouched;
            EXPECT_EQ(pixels[(size_t{y} * kSize + x) * 4], on(x, y) ? value : kUntouched)
                << "control=" << control << " pixel " << x << "," << y;
        }
}
constexpr std::array<uint32_t, 8> controls{0x00, 0x55, 0xaa, 0xff, 0xa0, 0xee, 0xb1, 0x1b};
}   // namespace

TEST(FragmentQuadPerm, EveryLaneReadsTheSelectedPixelExactly) {
    for (const uint32_t control : controls)
        render(control, {}, [](uint32_t, uint32_t) { return true; });
}

TEST(FragmentQuadPerm, BoundControlSuppliesZeroForALaneThatIsOff) {
    for (const uint32_t control : controls) {
        render(control, odd_lanes(), odd);
        render(control, left_column(), [](uint32_t x, uint32_t) { return (x & 1) == 0; });
    }
}

TEST(FragmentQuadPerm, WithoutBoundControlALaneThatIsOffKeepsTheOldWord) {
    for (const bool vop2 : {false, true})
        for (const uint32_t control : controls) {
            render(control, {}, [](uint32_t, uint32_t) { return true; }, false, vop2);
            render(control, odd_lanes(), odd, false, vop2);
            render(
                control, left_column(), [](uint32_t x, uint32_t) { return (x & 1) == 0; }, false,
                vop2);
        }
    render(0xe4, odd_lanes(), odd, false);   // every lane reads itself
    Words widened = odd_lanes();
    widened.push_back(wqm);
    render(0xb1, widened, [](uint32_t, uint32_t) { return true; }, false);
}

TEST(FragmentQuadPerm, AFullMaskNeedsNoOldWordWithoutBoundControl) {
    Words code = program(0x55, {}, /*bound_control=*/false);
    code.erase(code.begin() + 11, code.begin() + 13);   // v7 = 85
    ASSERT_FALSE(compile(code).empty());
}

TEST(FragmentQuadPerm, AWholeQuadMaskTurnsTheLanesOnAgain) {
    for (const uint32_t control : controls) {
        Words widened = odd_lanes();   // two lanes of every quad
        widened.push_back(wqm);
        render(control, widened, [](uint32_t, uint32_t) { return true; });
        // A quad without a lane stays off: s_wqm of v_cmpx_gt_u32 4, x (v2).
        render(control, {0x7da80484, wqm}, [](uint32_t x, uint32_t) { return x < 4; });
    }
    // Before the mask narrows there is nothing to turn on.
    Words early{wqm};
    early.push_back(odd_lanes().front());
    render(0xb1, early, odd);
}

TEST(FragmentQuadPerm, AnEdgePixelReadsANeighbourOutsideTheTriangle) {
    const auto& context = prosper::test::render_vk_ctx();
    if (!context.ok || !(context.subgroup_stages & VK_SHADER_STAGE_FRAGMENT_BIT) ||
        !(context.subgroup_operations & VK_SUBGROUP_FEATURE_QUAD_BIT))
        GTEST_SKIP() << "device has no quad operations in fragment shaders";
    // The hypotenuse crosses the image, so its quads are partly helper pixels.
    const auto covered = [](const std::vector<uint8_t>& pixels, uint32_t x, uint32_t y) {
        const size_t at = (size_t{y} * kSize + x) * 4;
        return pixels[at] == pixels[at + 2];   // the program writes grey, the background is blue
    };
    uint32_t from_helpers = 0;
    for (const uint32_t control : controls) {
        const auto pixels = prosper::test::render_triangle_rgba(
            triangle(0.9f), compile(program(control, {})), kSize, kSize);
        ASSERT_EQ(pixels.size(), size_t{kSize} * kSize * 4);
        for (uint32_t y = 0; y < kSize; ++y)
            for (uint32_t x = 0; x < kSize; ++x) {
                if (!covered(pixels, x, y)) continue;
                const uint32_t from = (control >> (2 * ((x & 1) + 2 * (y & 1)))) & 3;
                const uint32_t sx = (x & ~1u) + (from & 1), sy = (y & ~1u) + (from >> 1);
                from_helpers += !covered(pixels, sx, sy);
                EXPECT_EQ(pixels[(size_t{y} * kSize + x) * 4], source(sx, sy))
                    << "control=" << control << " pixel " << x << "," << y;
            }
    }
    EXPECT_GT(from_helpers, 0u) << "no read crossed the edge";
}

TEST(FragmentQuadPerm, TheModuleAsksForQuadOperationsAndNoWaveWidth) {
    const auto module = compile(program(0x00, {}));
    ASSERT_FALSE(module.empty());
    EXPECT_EQ(fragment_spirv_required_subgroup_features(module), kFragmentSubgroupQuad);
    EXPECT_EQ(fragment_spirv_required_subgroup_size(module), 0u);
    EXPECT_EQ(count(module, kOpGroupNonUniformQuadBroadcast), 1u) << "one selector, one read";
    EXPECT_EQ(count(module, Op_DPdx) + count(module, Op_DPdy), 0u);
    EXPECT_FALSE(fragment_subgroup_features_supported(
        kFragmentSubgroupQuad, kFragmentSubgroupVote | kFragmentSubgroupArithmetic |
                                   kFragmentSubgroupShuffle | kFragmentSubgroupBallot));
}

TEST(FragmentQuadPerm, TheBackendOffersQuadsOnlyWithFragmentStageSupport) {
    using prosper::test::fragment_subgroup_features_of;
    constexpr VkSubgroupFeatureFlags quad = VK_SUBGROUP_FEATURE_QUAD_BIT;
    EXPECT_EQ(fragment_subgroup_features_of(VK_SHADER_STAGE_FRAGMENT_BIT, quad),
              kFragmentSubgroupQuad);
    EXPECT_EQ(fragment_subgroup_features_of(VK_SHADER_STAGE_COMPUTE_BIT, quad), 0u);
    EXPECT_EQ(
        fragment_subgroup_features_of(VK_SHADER_STAGE_FRAGMENT_BIT, VK_SUBGROUP_FEATURE_VOTE_BIT),
        kFragmentSubgroupVote);
}

TEST(FragmentQuadPerm, ACarryMaskReplacesASavedFullMask) {
    // s[8:9] = EXEC, then the borrow of x - y. Restoring it leaves only the pixels with x < y on.
    const Words narrow{0xbe88047e, 0xd710080b, 0x00020702, 0xbefe0408};
    for (const uint32_t control : controls)
        render(control, narrow, [](uint32_t x, uint32_t y) { return x < y; });
}

TEST(FragmentQuadPerm, AWholeQuadMaskLaterInTheLoopReachesTheNextTrip) {
    // v9 counts trips and v10 = parity + 1 is how many a pixel makes. The s_wqm at the bottom turns
    // the whole quad on for the second trip. Lanes leave a loop one by one, so the module asks for
    // the quad operation that leaves absent lanes out.
    const auto loop = [](uint32_t mask_op) {
        Words code = program(0x00, {});
        const size_t read = 13;   // the quad_perm: every block before it is straight-line set-up
        const Words quad{code.begin() + read, code.begin() + read + 2};
        Words body{0x7e120280, 0x4a140c81, 0xbf880006};
        body.insert(body.end(), quad.begin(), quad.end());
        body.insert(body.end(), {0x4a121281, 0x7da21509, mask_op, 0xbf82fff9});
        code.erase(code.begin() + read, code.begin() + read + 2);
        code.insert(code.begin() + read, body.begin(), body.end());
        return compile(code);
    };
    constexpr uint32_t nop = 0xbf800000;
    const auto exact = loop(nop), widened = loop(wqm);
    ASSERT_FALSE(exact.empty());
    ASSERT_FALSE(widened.empty());
    // One read is the word; the second asks whether the lane is on.
    EXPECT_EQ(count(exact, kOpGroupNonUniformQuadBroadcast), 2u);
    EXPECT_EQ(count(widened, kOpGroupNonUniformQuadBroadcast), 2u);
    constexpr uint32_t kOpGroupNonUniformQuadAnyKHR = 5111;
    EXPECT_EQ(count(exact, kOpGroupNonUniformQuadAnyKHR), 0u);
    EXPECT_EQ(count(widened, kOpGroupNonUniformQuadAnyKHR), 1u);
}
