// test_readfirst_route.cpp -- what is said of each V_READFIRSTLANE_B32 of a module: whether the
// lane's own value is the first active lane's (rdna2_lane_agreement.hpp, rdna2_readfirst_route.hpp).
#include "gpu/recompiler/ir/word_facts_fixture.hpp"
#include "gpu/recompiler/rdna2_cfg_branch_helpers.hpp"
#include "gpu/recompiler/rdna2_lane_agreement.hpp"
#include "gpu/recompiler/rdna2_readfirst_route.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <unordered_set>
#include <utility>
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

// v6 holds 7 in the lanes VCC lets through, which agree. The first of them reads s8 = v6.
TEST(ReadfirstRoute, AnAgreedValueIsNotTheWavesForALaneThatWasOff) {
    const auto route = [](Words after) {
        Words code{v_cmp(v(1), 0), kNarrow, v_mov(6, kSeven), v_readfirstlane(8, 6)};
        code.insert(code.end(), after.begin(), after.end());
        code.push_back(kEnd);
        return route_of(code);
    };
    constexpr auto kSame = ReadfirstRoute::EqualLanes, kOther = ReadfirstRoute::OwnLane;
    const uint32_t use = v_mov(3, 8);
    EXPECT_EQ(route({use, kRestore}), kSame);
    EXPECT_EQ(route({kRestore, use}), kOther);
    EXPECT_EQ(route({kRestore}), kSame);
    // A copy or a sum carries it on, also through SCC; another write of s8 ends it.
    EXPECT_EQ(route({sop2(0x00, 9, 8, kSeven), kRestore, v_mov(3, 9)}), kOther);
    EXPECT_EQ(route({0xbf068708u, kRestore, sop2(0x0a, 9, kSeven, 128), v_mov(3, 9)}), kOther);
    EXPECT_EQ(route({sop2(0x00, 8, 12, kSeven), kRestore, use}), kSame);
    // Fewer lanes than at the read may use it. As a mask it says which lanes are on.
    EXPECT_EQ(route({v_cmpx(v(0), 1), use}), kSame);
    EXPECT_EQ(route({sop1(0x04, kExec, 8)}), kOther);
    // s_cbranch_scc1 on it: the lanes that were off would take their own way.
    EXPECT_EQ(route({0xbf068708u, kRestore, 0xbf850000u}), kOther);
    // And before EXEC is whole again: s9 = s8 == 7 ? 2 : 1, by a branch. By s_cselect it is s8's.
    EXPECT_EQ(route({0xbf008708u, 0xbf850002u, 0xbe890381u, 0xbf820001u, 0xbe890382u, kRestore,
                     v_mov(3, 9)}),
              kOther);
}

TEST(ReadfirstRoute, EveryKindOfReaderCounts) {
    const auto route = [](Words after) {
        Words code{v_cmp(v(1), 0), kNarrow, v_mov(6, kSeven), v_readfirstlane(8, 6)};
        code.insert(code.end(), after.begin(), after.end());
        code.push_back(kEnd);
        return route_of(code);
    };
    constexpr auto kSame = ReadfirstRoute::EqualLanes, kOther = ReadfirstRoute::OwnLane;
    // buffer_store_dword v1, off, s[0:3], s8
    EXPECT_EQ(route({0xe0700000u, 0x08000100u, kRestore}), kSame);
    EXPECT_EQ(route({kRestore, 0xe0700000u, 0x08000100u}), kOther);
    // The same with s[8:11] as its descriptor, and s8 = 7 before it.
    EXPECT_EQ(route({kRestore, 0xe0700000u, 0x80020100u}), kOther);
    EXPECT_EQ(route({sop1(0x03, 8, kSeven), kRestore, 0xe0700000u, 0x80020100u}), kSame);
    // v_writelane_b32 v40, s8, 0 and v_readlane_b32 s9, v5, s8 do not ask EXEC.
    EXPECT_EQ(route({0xd7610028u, 0x00010008u, kRestore}), kOther);
    EXPECT_EQ(route({0xd7600009u, 0x00001105u, kRestore, v_mov(3, 9)}), kOther);
    // s_movrels_b32 s9, s8 and, reaching s8 from below, s9, s2
    EXPECT_EQ(route({0xbe892e08u, kRestore, v_mov(3, 9)}), kOther);
    EXPECT_EQ(route({0xbe892e02u, kRestore, v_mov(3, 9)}), kOther);
    // s_cmov_b32 s8, 7 may leave s8 as it was.
    EXPECT_EQ(route({0xbe880587u, kRestore, v_mov(3, 8)}), kOther);
}

TEST(ReadfirstRoute, AValueFromAnEarlierRoundOfTheLoopHasOtherLanes) {
    // loop: use s8; cmpx; v6 = 7; s8 = first v6; exec = s[32:33]; back while SCC1.
    const auto loop = [](uint32_t use) {
        return route_of({0xbea0047eu, use, v_cmpx(v(1), 0), v_mov(6, kSeven), v_readfirstlane(8, 6),
                         v_mov(3, 8), kRestore, 0xbf85fff9u, kEnd});
    };
    EXPECT_EQ(loop(0xbf800000u), ReadfirstRoute::EqualLanes);
    EXPECT_EQ(loop(v_mov(4, 8)), ReadfirstRoute::OwnLane);
}

// The lanes outside the compare read s0 after EXEC is whole again, in a pixel program that needs the
// dispatcher (the branch at 6 enters the loop at 7..21 in its middle).
TEST(ReadfirstRoute, APixelOutsideTheMaskGetsTheBroadcastValue) {
    const Words code{0xbe82047eu, 0xc8100000u, 0xc8110001u, 0xbe860380u, 0xd404006au, 0x0001e904u,
                     0xbf87000cu, 0x80068106u, 0xd414007eu, 0x0001e104u, 0xbf880006u,
                     0x7e120206u,   // 11: v9 = s6
                     0x7e000509u,   // 12: s0 = first v9
                     0xbefe0402u, 0x7e040200u, 0x7e060302u, 0xbf820002u, 0xbefe0402u, 0x7e060280u,
                     0xbefe0402u, 0xbf0a8306u, 0xbf85fff1u, 0xf800180fu, 0x03030303u, kEnd};
    const auto shuffles = [](const Words& program) {
        const ShaderResourceTable none;
        const auto module = recompile_fragment(program.data(), program.size(), &none);
        EXPECT_FALSE(module.empty());
        size_t found = 0;
        for (size_t at = 5; at < module.size() && module[at] >> 16; at += module[at] >> 16)
            found += (module[at] & 0xffffu) == 345;   // OpGroupNonUniformShuffle
        return found;
    };
    EXPECT_EQ(shuffles(code), 1u);
    Words inside = code;   // v2 = s0 before EXEC is restored
    std::swap(inside[13], inside[14]);
    EXPECT_EQ(shuffles(inside), 0u);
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
