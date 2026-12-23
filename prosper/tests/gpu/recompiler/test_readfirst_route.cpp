// test_readfirst_route.cpp -- what is said of each V_READFIRSTLANE_B32 of a module: whether the
// lane's own value is the first active lane's (rdna2_lane_agreement.hpp, rdna2_readfirst_route.hpp).
#include "gpu/recompiler/ir/word_facts_fixture.hpp"
#include "gpu/recompiler/rdna2_cfg_branch_helpers.hpp"
#include "gpu/recompiler/rdna2_lane_agreement.hpp"
#include "gpu/recompiler/rdna2_readfirst_route.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <unordered_set>
#include <vector>

namespace {
using namespace prosper::test::word_facts;
using Words = std::vector<uint32_t>;

constexpr uint32_t kEnd = 0xbf810000u, kSeven = 135;
constexpr uint32_t kNarrow = 0xbea0246au;   // s_and_saveexec_b64 s[32:33], vcc
constexpr uint32_t kRestore = 0xbefe0420u;   // s_mov_b64 exec, s[32:33]
constexpr uint32_t kAllOn = 0xbefe04c1u;   // s_mov_b64 exec, -1

std::vector<Rdna2Inst> decode(const Words& code) {
    std::vector<Rdna2Inst> ins;
    EXPECT_EQ(rdna2_walk(code.data(), code.size(), ins), code.size());
    return ins;
}

// Whether the active lanes agree on v6 where the program ends. v0 and v1 differ between lanes.
bool agrees(Words code, bool entry_full = true) {
    code.push_back(kEnd);
    const auto ins = decode(code);
    return LaneAgreement(ins, 64, entry_full).active_lanes_agree(ins.back().pc, 6);
}

ReadfirstRoute route_of(const Words& code, bool entry_full = true) {
    const auto ins = decode(code);
    for (const auto& in : ins) {
        if (in.fmt != Rdna2Format::VOP1 || in.opcode != 0x02) continue;
        const auto sites =
            explain_readfirst_sites({{in.pc, in.dst.value, in.src[0].value}}, ins, 64, entry_full);
        return sites.at(0).route;
    }
    ADD_FAILURE() << "no v_readfirstlane_b32";
    return ReadfirstRoute::Wave;
}
}   // namespace

TEST(LaneAgreement, FollowsValuesOfTheWave) {
    EXPECT_TRUE(agrees({v_mov(6, kSeven)}));
    EXPECT_TRUE(agrees({v_mov(6, 12)}));   // s12
    EXPECT_TRUE(agrees({v_mov(7, 12), v_add(6, 13, 7)}));
    EXPECT_FALSE(agrees({v_mov(6, v(1))}));
    EXPECT_FALSE(agrees({v_mov(7, 12), v_add(6, v(1), 7)}));
    EXPECT_FALSE(agrees({}));   // the launch value
}

TEST(LaneAgreement, ALaneMaskIsNotOneValue) {
    // v6 = vcc ? v7 : 7 with equal inputs: each lane has a VCC bit of its own.
    EXPECT_FALSE(agrees({v_mov(7, 12), v_cmp(v(1), 0), v_cndmask(6, kSeven, 7)}));
    // The same with the mask named: v_cndmask_b32_e64 v6, 7, v7, vcc
    EXPECT_FALSE(agrees(
        {v_mov(7, 12), v_cmp(v(1), 0), 0xd5010006u, kSeven | v(7) << 9 | uint32_t{kVcc} << 18}));
    // v_mbcnt_lo_u32_b32 v6, -1, 0: the lane's number
    EXPECT_FALSE(agrees({0xd7650006u, 0x000100c1u}));
}

TEST(LaneAgreement, AWriteCountsForTheLanesItReached) {
    const Words narrowed{v_cmp(v(1), 0), kNarrow, v_mov(6, kSeven)};
    EXPECT_TRUE(agrees(narrowed));
    auto restored = narrowed;
    restored.push_back(kRestore);
    EXPECT_FALSE(agrees(restored));   // the other lanes still hold their launch value
    restored.insert(restored.begin(), v_mov(6, 128));
    EXPECT_FALSE(agrees(restored));   // two values
}

TEST(LaneAgreement, LanesThatWereOffAtTheEntryCount) {
    const Words widened{v_mov(6, kSeven), kAllOn};
    EXPECT_TRUE(agrees(widened, true));
    EXPECT_FALSE(agrees(widened, false));
}

TEST(LaneAgreement, AJoinNeedsBothSides) {
    // s_cbranch_scc0 over a second write of v6
    EXPECT_TRUE(agrees({v_mov(6, 12), 0xbf840001u, v_mov(6, 13)}));   // either way one value
    EXPECT_FALSE(agrees({v_mov(6, 12), 0xbf840001u, v_mov(6, v(1))}));
}

TEST(LaneAgreement, AJoinOfTwoExecValuesAgreesWhereEachSideDoes) {
    constexpr uint32_t kSkip1 = 0xbf840001u, kSkip2 = 0xbf840002u;   // s_cbranch_scc0
    // One arm turns every lane on. It must then write them all, or the lanes that were off keep theirs.
    EXPECT_TRUE(agrees({v_mov(6, kSeven), kSkip2, kAllOn, v_mov(6, 12)}, false));
    EXPECT_FALSE(agrees({v_mov(6, kSeven), kSkip2, v_mov(6, 12), kAllOn}, false));
    EXPECT_FALSE(agrees({v_mov(6, kSeven), kSkip1, kAllOn}, false));
    // The same around the back edge (s_cbranch_scc1), read at the top of the loop.
    const auto in_loop = [](uint32_t first, uint32_t second) {
        const auto ins =
            decode({v_mov(6, kSeven), v_mov(7, v(6)), first, second, 0xbf85fffcu, kEnd});
        return LaneAgreement(ins, 64, false).active_lanes_agree(ins[1].pc, 6);
    };
    EXPECT_TRUE(in_loop(kAllOn, v_mov(6, 12)));
    EXPECT_FALSE(in_loop(v_mov(6, 12), kAllOn));
}

TEST(LaneAgreement, OnlyLoadsThatEveryLaneMakesAlike) {
    const auto ds = [](uint32_t op, uint32_t addr) { return Words{op, 0x06000000u | addr}; };
    const auto after = [](Words load) {
        load.insert(load.begin(), v_mov(7, 12));
        return load;
    };
    EXPECT_TRUE(agrees(after(ds(0xd8d80000u, 7))));   // ds_read_b32 v6, v7
    EXPECT_FALSE(agrees(after(ds(0xd8d80000u, 1))));   // v1 differs
    // ds_add_rtn_u32 v6, v7, v7: the lanes take turns, so equal operands return different sums.
    EXPECT_FALSE(agrees(after(ds(0xd8800000u, 7 | 7 << 8))));
}

TEST(ReadfirstRoute, NamesTheCaseOfASite) {
    EXPECT_EQ(route_of({v_mov(6, 12), v_readfirstlane(20, 6), kEnd}), ReadfirstRoute::EqualLanes);
    EXPECT_EQ(route_of({v_readfirstlane(20, 1), kEnd}), ReadfirstRoute::OwnLane);
    const Words widened{v_mov(6, 12), kAllOn, v_readfirstlane(20, 6), kEnd};
    EXPECT_EQ(route_of(widened, true), ReadfirstRoute::EqualLanes);
    EXPECT_EQ(route_of(widened, false), ReadfirstRoute::OwnLane);
}

namespace {
// while: s4 = readfirstlane(v2); cmpx_eq(s4, v2); body; remaining &= ~exec; exec = remaining; scc1
Words waterfall(uint32_t compare, uint32_t body) {
    return {s_mov64(8, kExec),       v_readfirstlane(4, 2), compare,     body,
            s_andn2_64(8, 8, kExec), s_mov64(kExec, 8),     0xbf85fffau, kEnd};
}
constexpr uint32_t kCmpxS4V2 = 0x7da40404u;   // v_cmpx_eq_u32 s4, v2
constexpr uint32_t kCmpxS4V3 = 0x7da40604u;   // v_cmpx_eq_u32 s4, v3
}   // namespace

TEST(ReadfirstRoute, AWaterfallComparesTheResultWithItsSource) {
    EXPECT_EQ(route_of(waterfall(kCmpxS4V2, v_mov(5, 4))), ReadfirstRoute::Waterfall);
    // Another register: a lane does not run the body with its own index.
    EXPECT_EQ(route_of(waterfall(kCmpxS4V3, v_mov(5, 4))), ReadfirstRoute::OwnLane);
    // No loop.
    EXPECT_EQ(route_of({v_readfirstlane(4, 2), kCmpxS4V2, kEnd}), ReadfirstRoute::OwnLane);
}

TEST(ReadfirstRoute, RepeatedAttemptsCountOnce) {
    const auto ins = decode({v_readfirstlane(20, 1), v_readfirstlane(21, 1), kEnd});
    const ReadfirstSite first{0, 20, 1}, second{1, 21, 1, ReadfirstRoute::Wave};
    const auto sites = explain_readfirst_sites({second, first, second}, ins, 64, true);
    ASSERT_EQ(sites.size(), 2u);
    EXPECT_EQ(sites[0], first);
    EXPECT_EQ(sites[1], second);   // the emitter's word stands
}

TEST(LinearizedWaterfalls, NamesTheReadsOfDroppedLoopsWhileItStands) {
    const auto ins = decode(waterfall(kCmpxS4V2, v_readfirstlane(5, 1)));
    const auto latches = waterfall_branches(ins);
    ASSERT_EQ(latches.size(), 1u);
    SpirvCompute b;
    {
        const LinearizedWaterfalls kept(b, ins, {});   // the back edge is taken
        EXPECT_TRUE(b.linearized_waterfall_reads.empty());
    }
    {
        const LinearizedWaterfalls dropped(b, ins, {latches.begin(), latches.end()});
        EXPECT_EQ(b.linearized_waterfall_reads, (std::unordered_set<uint32_t>{1u, 3u}));
        {
            const LinearizedWaterfalls dispatcher(b);
            EXPECT_TRUE(b.linearized_waterfall_reads.empty());
        }
        EXPECT_EQ(b.linearized_waterfall_reads.size(), 2u);
    }
    EXPECT_TRUE(b.linearized_waterfall_reads.empty());
}
