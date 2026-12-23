// test_dispatcher_retry.cpp — a compute program the structured emitter refuses is compiled once more
// through the dispatcher, and its result is right; a refusal names both reasons.
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "bpermute_spirv_oracle.hpp"
#include "fixtures/dispatcher_route.hpp"
#include "fixtures/checked_compute_launch.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

using namespace prosper::gpu;

namespace {
ComputeShaderConfig config(uint32_t s0) {
    ComputeShaderConfig c;
    c.local_x = c.wave_size = 64;
    c.user_sgprs.resize(12, 0);
    c.user_sgprs[0] = s0;
    prosper::test::complete_compute_launch(c);
    return c;
}

ShaderResourceTable output() {
    ShaderResource out;
    out.cls = ResourceClass::ConstantBuffer;
    out.format = DataFormat::Uint32;
    out.num_components = 1;
    out.binding = 3;
    out.stride = 4;
    out.sgpr_base = 8;
    ShaderResourceTable table;
    table.resources.push_back(out);
    return table;
}

// if (any lane < s0) v4 = <cross-lane operation>; output[lane] = v4
std::vector<uint32_t> cross_lane_arm(uint32_t word0, uint32_t word1) {
    return {
        0x7e040300u,   // v2 = lane
        0x7e080287u,   // v4 = 7
        0x7d880000u,   // vcc = (s0 > lane)
        0xbf860002u,   // s_cbranch_vccz -> the store
        word0,       word1, 0xe0702000u, 0x80020402u,   // output[lane] = v4
        0xbf810000u,
    };
}

std::vector<uint32_t> run(const std::vector<uint32_t>& code, uint32_t s0) {
    const auto c = config(s0);
    const auto table = output();
    constexpr uint64_t address = 0x5810120100ull;
    const auto module = recompile_compute(code.data(), code.size(), &table, c,
                                          {RecompileDiagnosticStage::Compute, address});
    EXPECT_FALSE(module.empty()) << last_terminal_reject_reason(address);
    if (module.empty()) return {};
    EXPECT_TRUE(prosper::test::uses_dispatcher(module));
    bpermute_oracle::Interpreter vm(module);
    vm.native_subgroup_width = 64;
    vm.push_constants = c.user_sgprs;
    auto out = vm.run_buffers(64, {{3, std::vector<uint32_t>(64, 0xdeadbeefu)}}, 3);
    EXPECT_TRUE(vm.error.empty()) << vm.error;
    return out;
}
}   // namespace

TEST(DispatcherRetry, ALaneCountInsideAConditionalArm) {
    const auto code = cross_lane_arm(0xd7650004u, 0x000100c1u);   // v_mbcnt_lo_u32_b32 v4, -1, 0
    const auto taken = run(code, 40), skipped = run(code, 0);
    ASSERT_EQ(taken.size(), 64u);
    ASSERT_EQ(skipped.size(), 64u);
    for (uint32_t lane = 0; lane < 64; ++lane) {
        EXPECT_EQ(taken[lane], lane < 32 ? lane : 32u) << lane;
        EXPECT_EQ(skipped[lane], 7u) << lane;
    }
}

TEST(DispatcherRetry, ASwizzleInsideAConditionalArm) {
    // ds_swizzle_b32 v4, v2 offset:0x041f -> and 0x1f, or 0, xor 1: the neighbouring lane
    const auto code = cross_lane_arm(0xd8d4041fu, 0x04000002u);
    const auto taken = run(code, 40), skipped = run(code, 0);
    ASSERT_EQ(taken.size(), 64u);
    ASSERT_EQ(skipped.size(), 64u);
    for (uint32_t lane = 0; lane < 64; ++lane) {
        EXPECT_EQ(taken[lane], lane ^ 1u) << lane;
        EXPECT_EQ(skipped[lane], 7u) << lane;
    }
}

TEST(DispatcherRetry, ABarrierInAConditionalArmIsNotRetried) {
    const auto code = cross_lane_arm(0xbf8a0000u, 0xbf800000u);   // s_barrier; s_nop
    const auto c = config(40);
    const auto table = output();
    constexpr uint64_t address = 0x5810120200ull;
    EXPECT_TRUE(recompile_compute(code.data(), code.size(), &table, c,
                                  {RecompileDiagnosticStage::Compute, address})
                    .empty());
    EXPECT_EQ(last_terminal_reject_reason(address).find("retry=dispatcher"), std::string::npos)
        << last_terminal_reject_reason(address);
}

TEST(DispatcherRetry, ARefusalNamesBothReasons) {
    auto code = cross_lane_arm(0xd7650004u, 0x000100c1u);
    code[6] = 0xe0702000u;
    code[7] = 0x80030402u;   // the store's descriptor s[12:15] does not exist
    const auto c = config(40);
    const auto table = output();
    constexpr uint64_t address = 0x5810120300ull;
    EXPECT_TRUE(recompile_compute(code.data(), code.size(), &table, c,
                                  {RecompileDiagnosticStage::Compute, address})
                    .empty());
    EXPECT_NE(last_terminal_reject_reason(address).find("retry=dispatcher["), std::string::npos)
        << last_terminal_reject_reason(address);
}
