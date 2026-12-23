// A loop tested on SCC whose trips switch lanes off or store a lane mask: the header and the code
// after the loop must not take EXEC, or a mask they restore it from, for complete.
#include "fixtures/arbitrary_placeholder.hpp"
#include "gpu/recompiler/bpermute_spirv_oracle.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace fixture = prosper::test::arbitrary_placeholder;
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

namespace {
constexpr uint32_t kLanes = 64;
constexpr uint32_t kAll = 0xbefe04c1u;   // s_mov_b64 exec, -1
constexpr uint32_t kOne = 0x7e060281u;   // v_mov_b32 v3, 1
constexpr uint32_t kAdd = 0x4a060681u;   // v_add_nc_u32 v3, 1, v3
constexpr uint32_t kRestore = 0xbefe040eu;   // s_mov_b64 exec, s[14:15]

uint32_t branch(uint32_t opcode, size_t words) {
    return opcode | (static_cast<uint32_t>(words) & 0xffffu);
}
void append(Words& out, const Words& words) {
    out.insert(out.end(), words.begin(), words.end());
}
// s20 = 0; loop { head; if (s20 >= 3) break; body; s20 += 1 }
void append_loop(Words& out, const Words& head, const Words& body) {
    out.push_back(0xbe940380u);
    append(out, head);
    append(out, {0xbf0a8314u, branch(0xbf840000u, body.size() + 2)});
    append(out, body);
    append(out, {0x81148114u, branch(0xbf820000u, 0 - head.size() - body.size() - 4)});
}

// v3 = 0; s[14:15] = vcc = exec; the loop; after; exec = all; a second loop; the store of v3 by lane. The
// second loop keeps the program from being a counted loop's.
template <typename Expected>
void expect(const Words& head, const Words& body, const Words& after, uint64_t address,
            Expected&& expected) {
    Words code{0x7e060280u, 0xbe8e047eu, 0xbeea047eu};
    append_loop(code, head, body);
    append(code, after);
    code.push_back(kAll);
    append_loop(code, {}, {});
    append(code, {0xe0702000u, 0x80020300u, 0xbf810000u});
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code.data(), code.size(), ins);
    ASSERT_FALSE(detect_counted_loop(ins).found);
    const auto table = fixture::table();
    for (const uint32_t native : {0u, kLanes}) {
        SCOPED_TRACE(testing::Message() << "native subgroup " << native);
        auto config = fixture::config();
        config.native_subgroup_size = native;
        const auto module =
            recompile_compute(code.data(), code.size(), &table, config,
                              {RecompileDiagnosticStage::Compute, address + native});
        ASSERT_FALSE(module.empty()) << last_terminal_reject_reason(address + native);
        bpermute_oracle::Interpreter machine(module);
        machine.native_subgroup_width = native;
        machine.partial_collectives = true;
        machine.supplied_push_constants = config.user_sgprs;
        const auto got = machine.run(kLanes, Words(kLanes, 0xdeadbeefu));
        ASSERT_TRUE(machine.error.empty()) << machine.error;
        for (uint32_t lane = 0; lane < kLanes; ++lane)
            EXPECT_EQ(got[lane], expected(lane)) << "lane " << lane;
    }
}
}   // namespace

// loop { v3 += 1; test; v_cmpx_gt_u32 57, v0 }
TEST(LoopExecFlags, TheHeaderRunsForTheLanesThatTheBodyLeft) {
    expect({kAdd}, {0x7da800b9u}, {}, 0x558a000000ull,
           [](uint32_t lane) { return lane < 57 ? 4u : 1u; });
}

// loop { v3 += 1; test; v_cmpx_gt_u32 57, v0; if (s20 < 1) exec = all }
TEST(LoopExecFlags, ATripThatGoesAroundTheFullExecLeavesLanesOut) {
    expect({kAdd}, {0x7da800b9u, 0xbf0a8114u, 0xbf840001u, kAll}, {}, 0x558a000600ull,
           [](uint32_t lane) { return lane < 57 ? 4u : 2u; });
}

// loop { v_cmpx_gt_u32 30, v0; test; exec = all }; v3 = 1
TEST(LoopExecFlags, TheExitHasTheExecOfItsTest) {
    expect({0x7da8009eu}, {kAll}, {kOne}, 0x558a000100ull,
           [](uint32_t lane) { return lane < 30 ? 1u : 0u; });
}

// loop { v_cmp_gt_u32 vcc, 30, v0; test; vcc = exec }; exec = vcc; v3 = 1
TEST(LoopExecFlags, TheExitHasTheVccOfItsTest) {
    expect({0x7d88009eu}, {0xbeea047eu}, {0xbefe046au, kOne}, 0x558a000200ull,
           [](uint32_t lane) { return lane < 30 ? 1u : 0u; });
}

// loop { exec = s[14:15]; v3 += 1; exec = all; test; v_cmp_gt_u32 s[14:15], 57, v0 }
TEST(LoopExecFlags, TheHeaderRestoresExecFromTheMaskThatTheBodyLeft) {
    expect({kRestore, kAdd, kAll}, {0xd4c4000eu, 0x000200b9u}, {}, 0x558a000300ull,
           [](uint32_t lane) { return lane < 57 ? 4u : 1u; });
}

// The same with VCC.
TEST(LoopExecFlags, TheHeaderRestoresExecFromTheVccThatTheBodyLeft) {
    expect({0xbefe046au, kAdd, kAll}, {0x7d8800b9u}, {}, 0x558a000400ull,
           [](uint32_t lane) { return lane < 57 ? 4u : 1u; });
}
