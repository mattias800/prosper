// Scalar values the portable CFG dispatcher keeps for a wave, executed lane by lane. The kernels are
// hand-written and assembled with llvm-mc -mcpu=gfx1030 -mattr=+wavefrontsize64.
#include "fixtures/compute_runner.h"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <iterator>
#include <vector>

namespace {

constexpr uint32_t kLanes = 64;

// v0 = lane going in; `out` holds v7 of every lane.
void expect_lanes(const uint32_t* code, size_t dwords, uint32_t (*value)(uint32_t lane)) {
    const auto module = prosper::gpu::recompile_valu(code, dwords, 1, 7, nullptr, 0,
                                                     prosper::gpu::kDefaultComputePgmRsrc1,
                                                     /*force_cfg_for_test*/ true, kLanes, kLanes);
    ASSERT_FALSE(module.empty());
    std::vector<float> lanes(kLanes), expected(kLanes);
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
        lanes[lane] = static_cast<float>(lane);
        expected[lane] = static_cast<float>(value(lane));
    }
    const std::vector<float> out = prosper::test::run_compute(module, lanes, kLanes, kLanes);
    if (out.empty()) GTEST_SKIP() << "no Vulkan compute device";
    EXPECT_EQ(out, expected);
}

}   // namespace

// v1 = lane; s8 = first lane of those above 4; then an index waterfall picks v4 or v5 by the lane's
// own bit; result = pick + s8. The waterfall gives each lane its own index. The read before it is the
// wave's: 5 in every lane (Little Nightmares III 0x418795600).
TEST(DispatcherScalars, AFirstLaneReadBesideAnIndexWaterfallIsTheWaves) {
    const uint32_t code[] = {0x7e020f00u, 0x36040281u, 0x4a0802ffu, 0x000003e8u, 0x4a0a02ffu,
                             0x000007d0u, 0xbe82047eu, 0x7da20284u, 0x7e100501u, 0xbefe0402u,
                             0xbe84047eu, 0xbe86047eu, 0x7e120502u, 0x7da40409u, 0xbefc0309u,
                             0x7e0e8704u, 0x8a867e06u, 0xbefe0406u, 0xbf85fff9u, 0xbefe0404u,
                             0x4a0e0e08u, 0x7e0e0d07u, 0xbf810000u};
    expect_lanes(code, std::size(code),
                 [](uint32_t lane) { return (lane % 2 ? 2000u : 1000u) + lane + 5u; });
}
