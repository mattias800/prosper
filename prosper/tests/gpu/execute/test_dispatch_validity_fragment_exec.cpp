// A pixel shader that only the validity analysis lets the dispatcher take, drawn on the GPU: what
// it reads must be what the guest wrote.
#include "fixtures/dispatch_validity.hpp"
#include "fixtures/render_runner.h"
#include "fixtures/spirv_triangle.h"
#include "gpu/recompiler/dispatcher/validity_source.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>

namespace {
using namespace prosper::gpu;
namespace fixture = prosper::test::dispatch_validity;
constexpr uint32_t kWidth = 64, kHeight = 64;

bool draws_fragment_wave64() {
    const auto& ctx = prosper::test::render_vk_ctx();
    return ctx.subgroup_size_control && ctx.min_subgroup_size <= 64 &&
           ctx.max_subgroup_size >= 64 &&
           (ctx.required_subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) &&
           (ctx.subgroup_stages & VK_SHADER_STAGE_FRAGMENT_BIT) &&
           (ctx.subgroup_operations & VK_SUBGROUP_FEATURE_VOTE_BIT);
}
}   // namespace

TEST(DispatchValidityFragmentGpu, ATexelReadUnderANarrowerExecIsTheOneSampled) {
    const auto code = fixture::texel_read_under_a_narrower_exec();
    const auto resources = fixture::sampled_table();
    constexpr uint64_t address = 0x7d2c000000ull;
    dispatcher::ValiditySourceScope scope(dispatcher::ValiditySource::Analysis);
    const auto fragment =
        recompile_fragment(code.data(), code.size(), &resources, nullptr, UINT32_MAX, nullptr,
                           false, {RecompileDiagnosticStage::Fragment, address});
    ASSERT_FALSE(fragment.empty()) << last_terminal_reject_reason(address);
    ASSERT_GE(scope.regions, 1u);
    ASSERT_EQ(fragment_spirv_required_subgroup_size(fragment), 64u);
    if (!draws_fragment_wave64()) GTEST_SKIP() << "no fragment subgroup of 64 lanes";
    const std::vector<uint32_t> vertex(std::begin(kTriVertSpv), std::end(kTriVertSpv));
    const prosper::test::TexDesc texture{4, 2, 2, fixture::half_yellow_texels};
    const auto pixels = prosper::test::render_triangle_rgba(vertex, fragment, kWidth, kHeight,
                                                            nullptr, nullptr, nullptr, &texture);
    ASSERT_EQ(pixels.size(), size_t{kWidth} * kHeight * 4);
    // The clear colour is blue, so the same triangle drawn in green says which pixels to look at.
    constexpr uint32_t green[] = {0x7e000280u, 0x7e0202f2u, 0xf800080fu, 0x01000100u, 0xbf810000u};
    const auto covered = prosper::test::render_triangle_rgba(
        vertex, recompile_fragment(green, std::size(green)), kWidth, kHeight);
    ASSERT_EQ(covered.size(), pixels.size());
    unsigned low = 0, high = 0, wrong = 0;
    for (size_t i = 0; i < pixels.size(); i += 4) {
        if (covered[i + 1] != 255) continue;
        const bool in_low_half = pixels[i + 1] == 255;
        ++(in_low_half ? low : high);
        if (pixels[i] != pixels[i + 1] || pixels[i + 2] != 0) ++wrong;
    }
    EXPECT_GT(low, 64u);
    EXPECT_GT(high, 64u);
    EXPECT_EQ(wrong, 0u);
}
