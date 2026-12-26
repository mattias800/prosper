// A wide source's high word and an implicit condition can control EXEC without a data read.
// Removing those reader checks must not turn missing real inputs into a zero condition.
#include "bpermute_spirv_oracle.hpp"
#include "fixtures/arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include <gtest/gtest.h>
#include <cstdint>

namespace {
namespace fixture = prosper::test::arbitrary_placeholder;
using namespace prosper::gpu;
void witness(const fixture::Words& words, const ComputeShaderConfig& launch, uint32_t expected) {
    const auto resources = fixture::table();
    const auto module = recompile_compute(words.data(), words.size(), &resources, launch);
    ASSERT_FALSE(module.empty());
    bpermute_oracle::Interpreter vm(module);
    vm.native_subgroup_width = 64;
    vm.supplied_push_constants = launch.user_sgprs;
    const auto actual = vm.run(64, fixture::Words(64, 0xdeadbeefu));
    ASSERT_TRUE(vm.error.empty()) << vm.error;
    EXPECT_EQ(actual, fixture::Words(64, expected));
}
} // namespace

TEST(ArbitraryPlaceholderScalarWords, AnUnknownHighWordCannotControlExecThroughScc) {
    const auto words = fixture::bfe_scc_exec();
    const auto resources = fixture::table();
    auto launch = fixture::config();
    launch.user_sgprs.resize(13);
    constexpr uint64_t address = 0x5497b04000ull;
    const auto module = recompile_compute(words.data(), words.size(), &resources, launch,
                                          {RecompileDiagnosticStage::Compute, address});
    EXPECT_TRUE(module.empty());
    EXPECT_NE(last_terminal_reject_reason(address).find("origin=unknown-launch word=s13"),
              std::string::npos);
    EXPECT_NE(last_terminal_reject_reason(address).find("pc=4 "), std::string::npos);
}

TEST(ArbitraryPlaceholderScalarWords, ASuppliedHighWordControlsTheWholeWave) {
    for (uint32_t high : {0u, 1u}) {
        SCOPED_TRACE(high);
        auto launch = fixture::config();
        launch.user_sgprs.resize(14);
        launch.user_sgprs[13] = high;
        witness(fixture::bfe_scc_exec(), launch, high ? 7 : 11);
    }
}

TEST(ArbitraryPlaceholderScalarWords, AnUnloadedHighWordKeepsItsConsistentZero) {
    witness(fixture::bfe_scc_exec(true), fixture::config(), 11);
}

TEST(ArbitraryPlaceholderScalarWords, AnUnknownImplicitSccCannotSelectExec) {
    const auto words = fixture::implicit_scc_exec();
    const auto resources = fixture::table();
    constexpr uint64_t address = 0x5497b04100ull;
    const auto module = recompile_compute(words.data(), words.size(), &resources, fixture::config(),
                                          {RecompileDiagnosticStage::Compute, address});
    EXPECT_TRUE(module.empty());
    EXPECT_NE(last_terminal_reject_reason(address).find("origin=unknown-launch word=scc"),
              std::string::npos);
}

TEST(ArbitraryPlaceholderScalarWords, ASuppliedImplicitSccControlsTheWholeWave) {
    for (uint32_t input : {0u, 1u}) {
        SCOPED_TRACE(input);
        auto launch = fixture::config();
        launch.user_sgprs[4] = input;
        witness(fixture::implicit_scc_exec(1), launch, input ? 11 : 7);
    }
}

TEST(ArbitraryPlaceholderScalarWords, AnUnloadedImplicitSccKeepsItsComputedValue) {
    witness(fixture::implicit_scc_exec(2), fixture::config(), 7);
}

// v9 is not loaded, so nothing fixed which lanes write v1 and which one V_READFIRSTLANE takes. s18 is
// a number all the same: a branch and a mask half may use it.
TEST(ArbitraryPlaceholderScalarWords, TheFirstLaneOfAnUnfixedExecIsANumber) {
    // s[30:31] = EXEC | v_cmpx_ne_u32 0, v9 | v1 = 3 | s18 = readfirstlane v1 | EXEC = s[30:31] |
    // v2 = s18 == 3 ? 1 : 2, by a branch | vcc_hi = s18 == 3 | SCC = s18 == 1 |
    // s_or_b32 vcc_lo, vcc_hi, scc | output vcc_lo + v2
    const fixture::Words words{0xbe9e047eu, 0x7daa1280u, 0x7e020283u, 0x7e240501u, 0xbefe041eu,
                               0xbf061283u, 0xbf840002u, 0x7e040281u, 0xbf820001u, 0x7e040282u,
                               0xbf061283u, 0x856b8081u, 0xbf061281u, 0x886afd6bu, 0x4a02046au,
                               0xe0702000u, 0x80020100u, 0xbf810000u};
    witness(words, fixture::config(), 2);
}

// s_mov_b64 exec, vcc, where VCC was written as two numbers.
TEST(ArbitraryPlaceholderScalarWords, ExecTakesAScalarVccLaneByLane) {
    // Sonic Frontiers 0x4005a13600, whose EXEC is a constant in each barrier phase:
    // s[30:31] = EXEC | v1 = 22 | s_barrier | s_bitreplicate_b64_b32 exec, 0x10001 | v1 = 22 |
    // s_barrier | vcc_lo = 5 | vcc_hi = 2 | EXEC = vcc | v1 = 11 | EXEC = -1 | vcc = v0 == 0 |
    // s_barrier | EXEC = vcc | if (EXEC) v1 = 7 | EXEC = s[30:31] | output v1
    const fixture::Words words{
        0xbe9e047eu, 0x7e020296u, 0xbf8a0000u, 0xbefe3bffu, 0x00010001u, 0x7e020296u, 0xbf8a0000u,
        0xbeea0385u, 0xbeeb0382u, 0xbefe046au, 0x7e02028bu, 0xbefe04c1u, 0x7d840080u, 0xbf8a0000u,
        0xbefe046au, 0xbf880001u, 0x7e020287u, 0xbefe041eu, 0xe0702000u, 0x80020100u, 0xbf810000u};
    const auto resources = fixture::table();
    auto launch = fixture::config();
    launch.local_y = 3;   // three waves
    prosper::test::complete_compute_launch(launch);
    const auto module = recompile_compute(words.data(), words.size(), &resources, launch);
    ASSERT_FALSE(module.empty());
    bpermute_oracle::Interpreter vm(module);
    vm.native_subgroup_width = 64;
    vm.supplied_push_constants = fixture::config().user_sgprs;
    const auto actual = vm.run(64, fixture::Words(64, 0xdeadbeefu));
    ASSERT_TRUE(vm.error.empty()) << vm.error;
    fixture::Words expected(64, 22);
    expected[0] = 7;
    expected[2] = expected[33] = 11;
    EXPECT_EQ(actual, expected);
}
