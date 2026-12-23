// A lane mask in an SGPR pair that a counted loop writes: each trip reads the mask the one before it
// left, and the code after the loop reads the one the exit found.
#include "fixtures/arbitrary_placeholder.hpp"
#include "gpu/recompiler/bpermute_spirv_oracle.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

namespace fixture = prosper::test::arbitrary_placeholder;
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

namespace {
constexpr uint32_t kLanes = 64;
constexpr uint64_t kSeveralLoops = 0x5589000000ull;   // from here: programs with two loops
// v3 = v3 * 2 + the lane's bit of s[14:15]
Words read_code() {
    return {0x34060681u, 0xd5010002u, 0x00390280u, 0x3a060702u};
}
// s_not_b64 s[14:15], s[14:15]
Words not_code() {
    return {0xbe8e080eu};
}
// v_cmp_lt_u32 s[14:15], 40, v0
Words compare_code() {
    return {0xd4c1000eu, 0x000200a8u};
}
// s14 = s20, s15 = 0
Words data_code() {
    return {0xbe8e0314u, 0xbe8f0380u};
}

Words operator+(Words one, const Words& other) {
    one.insert(one.end(), other.begin(), other.end());
    return one;
}

// v3 = 0, s20 = 0, s[14:15] = lanes below 20.
Words entry() {
    return {0x7e060280u, 0xbe940380u, 0xd4c4000eu, 0x00020094u};
}
Words store() {
    return {0xe0702000u, 0x80020300u, 0xbf810000u};
}   // v3, by lane

uint32_t branch(uint32_t opcode, size_t words) {
    return opcode | (static_cast<uint32_t>(words) & 0xffffu);
}
constexpr uint32_t kCount = 0x81148114u, kTest = 0xbf0a8314u;   // s20 += 1; s_cmp_lt_u32 s20, 3

// Three trips. The exit test is behind the body, or in front of it.
Words test_at_end(const Words& body, const Words& after) {
    const Words loop = body + Words{kCount, kTest};
    return entry() + loop + Words{branch(0xbf850000u, 0 - loop.size() - 1)} + after + store();
}
Words test_at_start(const Words& body, const Words& after) {
    const size_t trip = body.size() + 2;
    return entry() + Words{kTest, branch(0xbf840000u, trip)} + body +
           Words{kCount, branch(0xbf820000u, 0 - trip - 2)} + after + store();
}

// `native`: the device's exact subgroup size, or 0 without one. With one, a mask keeps its dwords.
Words compile(const Words& code, uint64_t address, uint32_t native = 0) {
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code.data(), code.size(), ins);
    EXPECT_EQ(detect_counted_loop(ins).found, address < kSeveralLoops);
    const auto table = fixture::table();
    auto config = fixture::config();
    config.native_subgroup_size = native;
    return recompile_compute(code.data(), code.size(), &table, config,
                             {RecompileDiagnosticStage::Compute, address});
}

template <typename Expected>
void expect(const Words& code, uint64_t address, Expected&& expected, uint32_t native) {
    SCOPED_TRACE(testing::Message() << "native subgroup " << native);
    const auto module = compile(code, address, native);
    ASSERT_FALSE(module.empty()) << last_terminal_reject_reason(address);
    bpermute_oracle::Interpreter machine(module);
    machine.native_subgroup_width = native;
    machine.partial_collectives = true;
    machine.supplied_push_constants = fixture::config().user_sgprs;
    const auto got = machine.run(kLanes, Words(kLanes, 0xdeadbeefu));
    ASSERT_TRUE(machine.error.empty()) << machine.error;
    for (uint32_t lane = 0; lane < kLanes; ++lane)
        EXPECT_EQ(got[lane], expected(lane)) << "lane " << lane;
}
template <typename Expected>
void expect(const Words& code, uint64_t address, Expected&& expected) {
    expect(code, address, expected, 0);
    expect(code, address + 0x80, expected, kLanes);
}
}   // namespace

TEST(CountedLoopMasks, ATripReadsTheMaskOfTheTripBefore) {
    const auto inverted = [](uint32_t lane) { return lane < 20 ? 0b101u : 0b010u; };
    expect(test_at_end(read_code() + not_code(), {}), 0x5588000100ull, inverted);
    expect(test_at_start(read_code() + not_code(), {}), 0x5588000101ull, inverted);
    const auto compared = [](uint32_t lane) { return (lane < 20) * 0b100u + (lane > 40) * 0b011u; };
    expect(test_at_end(read_code() + compare_code(), {}), 0x5588000102ull, compared);
    expect(test_at_start(read_code() + compare_code(), {}), 0x5588000103ull, compared);
}

TEST(CountedLoopMasks, TheExitTakesTheMaskItFound) {
    const auto inverted = [](uint32_t lane) { return lane < 20 ? 0u : 1u; };
    expect(test_at_end(not_code(), read_code()), 0x5588000200ull, inverted);
    expect(test_at_start(not_code(), read_code()), 0x5588000201ull, inverted);
}

// exec = the mask after the loop; v3 = 1; exec = all.
TEST(CountedLoopMasks, ExecIsRestoredFromTheMaskThatTheLoopSaved) {
    const Words save{0xbe8e047eu};   // s_mov_b64 s[14:15], exec
    const Words restore{0xbefe040eu, 0x7e060281u, 0xbefe04c1u};
    const auto all = [](uint32_t) { return 1u; };
    expect(test_at_end(save, restore), 0x5588000400ull, all);
    expect(test_at_start(save, restore), 0x5588000401ull, all);
    // Two loops are not a counted loop's program: each is an EXEC, VCC or SCC loop.
    const Words again{0xbe940380u, kTest, branch(0xbf840000u, 2), kCount,
                      branch(0xbf820000u, 0 - size_t{4})};
    expect(test_at_start(save, restore + again), kSeveralLoops, all);
}

// loop { v_cmp_lt_u32 s[14:15], 40, v0; test; s[14:15] = exec }; exec = s[14:15]; v3 = 1.
TEST(CountedLoopMasks, ExecIsRestoredFromTheMaskOfTheExitTest) {
    const Words code = entry() + compare_code() +
                       Words{kTest, branch(0xbf840000u, 3), 0xbe8e047eu, kCount,
                             branch(0xbf820000u, 0 - size_t{7})} +
                       Words{0xbefe040eu, 0x7e060281u, 0xbefe04c1u} + store();
    expect(code, 0x5588000600ull, [](uint32_t lane) { return lane > 40 ? 1u : 0u; });
}

// s[14:15] is a mask before the loop and data in it: s14 = s20 on each trip; v3 = s14 after it.
TEST(CountedLoopMasks, DataInThePlaceOfAMaskLeavesTheLoop) {
    expect(test_at_end(data_code(), {0x7e06020eu}), 0x5588000700ull, [](uint32_t) { return 2u; });
}

// loop { v_cmpx_gt_u32 30, v0; test; exec = all }; v3 = 1: the exit leaves with the compare's EXEC.
TEST(CountedLoopMasks, TheExitTakesTheExecOfItsTest) {
    const Words code = entry() + Words{0x7da8009eu, kTest,  branch(0xbf840000u, 3),
                                       0xbefe04c1u, kCount, branch(0xbf820000u, 0 - size_t{6})} +
                       Words{0x7e060281u, 0xbefe04c1u} + store();
    expect(code, 0x5588000500ull, [](uint32_t lane) { return lane < 30 ? 1u : 0u; });
}

TEST(CountedLoopMasks, AMaskThatTheBodyReplacesWithDataIsNotReadAgain) {
    for (const bool at_end : {false, true}) {
        const uint64_t address = 0x5588000300ull + at_end;
        const Words body = read_code() + data_code();
        EXPECT_TRUE(
            compile(at_end ? test_at_end(body, {}) : test_at_start(body, {}), address).empty());
        const std::string why = last_terminal_reject_reason(address);
        EXPECT_NE(why.find("the lane mask in s14 is scalar data"), std::string::npos) << why;
    }
    // The next trip compares again before it reads: nothing is missing.
    const auto compared = [](uint32_t lane) { return (lane > 40) * 0b111u; };
    expect(test_at_end(compare_code() + read_code() + data_code(), {}), 0x5588000310ull, compared);
    expect(test_at_start(compare_code() + read_code() + data_code(), {}), 0x5588000311ull,
           compared);
}
