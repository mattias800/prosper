// A Wave32 loop that takes the lanes it is done with out of EXEC and out of a mask it carries, with a
// waterfall inside that ends on the SCC of its lane mask. Both shapes are Silent Hill 2's (compute
// program 0x4a41102600). Two waves to a group: SCC is a vote of each wave, not of the group.
#include "fixtures/allocated_movrels.hpp"
#include "fixtures/compute_runner.h"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

namespace fixture = prosper::test::allocated_movrels;
using prosper::gpu::ComputeDispatchLaunchState;

constexpr uint32_t kLanes = 64;

// v1 = v0 & 7, v6 = 0; the mask s23 = EXEC. For s3 = 0 .. 5: the lanes with v1 == s3 leave both for
// good; v3 = s3 + v1; every lane of s23 adds v3 to v6 (one waterfall pass per value of v3); the
// lanes with v3 == 7 leave EXEC, but not s23. Stores v6.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization): runs before main, single-threaded
const std::vector<uint32_t> kProgram = {
    0x36020087u, 0x7e0c0280u, 0xbe98037eu, 0xbe830380u, 0xbe97037eu, 0xbf0a8603u, 0x8500807eu,
    0xbeea0300u, 0xbefe0300u, 0xbf860014u, 0xd4c20002u, 0x00020203u, 0x8a7e0200u, 0x8a170217u,
    0xbf88000fu, 0x4a060203u, 0x7daa0685u, 0xbefe0317u, 0xbe84037eu, 0x7e0a0503u, 0x7da40605u,
    0x4a0c0c05u, 0x8a047e04u, 0xbefe0304u, 0xbf85fffau, 0xbefe0317u, 0x7daa0687u, 0xbf880002u,
    0x81038103u, 0xbf82ffe7u, 0xbefe0318u, 0xe0702000u, 0x80020600u, 0xbf810000u};

// The lanes of a wave in step: what EXEC loses decides when the wave leaves the loop.
std::vector<uint32_t> expected() {
    std::vector<uint32_t> sums(kLanes);
    for (uint32_t wave = 0; wave < kLanes; wave += 32) {
        std::vector<bool> exec(32, true), mask(32, true);
        std::vector<uint32_t> known(32);
        const auto any = [&] { return std::ranges::find(exec, true) != exec.end(); };
        for (uint32_t pass = 0; pass < 6 && any(); ++pass) {
            for (uint32_t lane = 0; lane < 32; ++lane)
                if ((lane & 7) == pass) exec[lane] = mask[lane] = false;
            if (!any()) break;
            for (uint32_t lane = 0; lane < 32; ++lane) {
                if (exec[lane]) known[lane] = pass + (lane & 7);
                if (mask[lane]) sums[wave + lane] += known[lane];
                exec[lane] = mask[lane] && known[lane] != 7;
            }
        }
    }
    return sums;
}

TEST(NarrowedMaskLoopGpu, LanesThatLeftKeepTheirWordAndEachWaveVotesAlone) {
    if (!prosper::test::default_compute_required_subgroup_supported(32, kLanes))
        GTEST_SKIP() << "native Wave32 compute unavailable";
    const auto resources = prosper::test::arbitrary_placeholder::table();
    for (const bool indirect : {false, true}) {
        SCOPED_TRACE(indirect ? "group counts from memory" : "group counts from registers");
        auto config = fixture::config(0, 32);
        config.local_x = kLanes;
        prosper::test::complete_compute_launch(config);
        if (indirect) {
            config.dispatch_launch.known &=
                ~(ComputeDispatchLaunchState::kDimX | ComputeDispatchLaunchState::kDimY |
                  ComputeDispatchLaunchState::kDimZ);
            config.dispatch_launch.dimensions = {};
        }
        const auto module =
            prosper::gpu::recompile_compute(kProgram.data(), kProgram.size(), &resources, config);
        ASSERT_FALSE(module.empty());
        std::vector<uint32_t> output;
        prosper::test::run_compute(module, {0.0f}, kLanes, 1, {},
                                   std::vector<uint32_t>(kLanes, 0xdeadbeefu), &output, kLanes,
                                   nullptr, nullptr, nullptr, 32, nullptr, config.user_sgprs);
        EXPECT_EQ(output, expected());
    }
    // Without a vote of its own wave there is no SCC for the inner branch.
    auto portable = fixture::config(0, 32);
    portable.local_x = kLanes;
    portable.native_subgroup_size = 0;
    prosper::test::complete_compute_launch(portable);
    EXPECT_TRUE(
        prosper::gpu::recompile_compute(kProgram.data(), kProgram.size(), &resources, portable)
            .empty());
}

}   // namespace
