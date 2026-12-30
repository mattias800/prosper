// test_ir_index_ranges -- ir/analysis/index_ranges: what M0 can be at a relative VGPR access.
#include "gpu/recompiler/ir/analysis/index_ranges.hpp"
#include "gpu/recompiler/ir/analysis/word_facts.hpp"
#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <vector>

namespace {
using namespace prosper::gpu;
using namespace prosper::gpu::ir::analysis;
namespace cfg = prosper::gpu::ir::cfg;

constexpr uint32_t kEndpgm = 0xBF810000u, kNop = 0xBF800000u;
constexpr uint32_t kMovS14Zero = 0xBE8E0380u;   // s_mov_b32 s14, 0
constexpr uint32_t kMovM0S14 = 0xBEFC030Eu;   // s_mov_b32 m0, s14
constexpr uint32_t kIncS14 = 0x810E810Eu;   // s_add_i32 s14, s14, 1
constexpr uint32_t kCmpxLtS14V11 = 0x7DA2160Eu;   // v_cmpx_lt_u32 s14, v11
constexpr uint32_t kMovrelsV8V0 = 0x7E108700u;   // v_movrels_b32 v8, v0
constexpr uint32_t kMovreldV0V8 = 0x7E008508u;   // v_movreld_b32 v0, v8
constexpr uint32_t kSelectV11 = 0x02160280u;   // v_cndmask_b32 v11, 0, v1
constexpr uint32_t kMovV1Seven = 0x7E020287u;   // v_mov_b32 v1, 7
constexpr uint32_t kIncV11 = 0x4A161681u;   // v_add_nc_u32 v11, 1, v11
constexpr uint32_t kExeczForward = 0xBF880000u;
constexpr uint32_t kBranch = 0xBF820000u;
constexpr uint32_t kReadfirstS14V11 = 0x7E1C050Bu;   // v_readfirstlane_b32 s14, v11

std::optional<IndexRange> range_at(const std::vector<uint32_t>& words, uint32_t pc) {
    std::vector<Rdna2Inst> ins;
    rdna2_walk(words.data(), words.size(), ins);
    const auto graph = cfg::build_guest_cfg(ins, {});
    const auto values = cfg::build_exec_values(graph, ins, {.ancestor_relations = true});
    const WordFacts facts(graph, ins, values,
                          [](WordId) { return uniform_fact(Validity::Defined); }, {});
    const auto ranges = relative_index_ranges(graph, ins, facts);
    const auto found = ranges.find(pc);
    return found == ranges.end() ? std::nullopt : std::optional(found->second);
}

// v11 = vcc ? 7 : 0, plus one; for (s14 = 0; s14 < v11; ++s14) v8 = v[0 + s14]
std::vector<uint32_t> counted(uint32_t guard) {
    return {kMovV1Seven, kSelectV11,   kIncV11, kMovS14Zero,       guard,  kExeczForward | 4u,
            kMovM0S14,   kMovrelsV8V0, kIncS14, kBranch | 0xfffau, kEndpgm};
}

TEST(IrIndexRanges, ALoopRunsWhileItsCounterIsBelowTheCount) {
    EXPECT_EQ(range_at(counted(kCmpxLtS14V11), 7), (IndexRange{0, 7}));
    EXPECT_EQ(range_at(counted(kNop), 7), std::nullopt) << "nothing stops the counter";
}

TEST(IrIndexRanges, AGuardHoldsOnlyInTheLanesItLeft) {
    // EXEC is all lanes again before the read: a lane may be on that the compare turned off.
    std::vector<uint32_t> words = {kMovV1Seven, kSelectV11,    kMovS14Zero,
                                   0xBE80047Eu, kCmpxLtS14V11, 0xBEFE0400u,
                                   kMovM0S14,   kMovrelsV8V0,  kEndpgm};
    EXPECT_EQ(range_at(words, 7), (IndexRange{0, 0})) << "s14 is a constant here";
    words[2] = kNop;   // s14 is what the program was launched with
    EXPECT_EQ(range_at(words, 7), std::nullopt);
    words[5] = kNop;   // EXEC stays narrowed
    EXPECT_EQ(range_at(words, 7), (IndexRange{0, 6}));
}

TEST(IrIndexRanges, AWriteOfTheCounterAfterTheGuardEndsIt) {
    auto words = counted(kCmpxLtS14V11);
    std::swap(words[6], words[8]);   // s14 + 1, the read, then m0 = s14: m0 is an older one
    EXPECT_EQ(range_at(words, 7), std::nullopt);
}

TEST(IrIndexRanges, AWaterfallTakesOneOfTheConstantsALaneCanHave) {
    std::vector<uint32_t> words = {kMovV1Seven, kSelectV11,   kReadfirstS14V11,
                                   kMovM0S14,   kMovreldV0V8, kEndpgm};
    EXPECT_EQ(range_at(words, 4), (IndexRange{0, 7}));
    words[0] = kNop;   // v1 can be anything
    EXPECT_EQ(range_at(words, 4), std::nullopt);
}

TEST(IrIndexRanges, AWriteUnderFewerLanesDoesNotDecideForTheOthers) {
    // s[0:1] = exec; v_cmpx; v11 = 0; exec = s[0:1]; s14 = first lane of v11
    std::vector<uint32_t> words = {0xBE80047Eu,      0x7C280080u, 0x7E160280u,  0xBEFE0400u,
                                   kReadfirstS14V11, kMovM0S14,   kMovrelsV8V0, kEndpgm};
    EXPECT_EQ(range_at(words, 6), std::nullopt);
    words[3] = kNop;
    EXPECT_EQ(range_at(words, 6), (IndexRange{0, 0}));
}

TEST(IrIndexRanges, RegistersPastTheLastOneAreNotNamed) {
    // v_movrels_b32 v8, v250 with M0 up to 7
    std::vector<uint32_t> words = {kMovV1Seven, kSelectV11,  kReadfirstS14V11,
                                   kMovM0S14,   0x7E1087FAu, kEndpgm};
    EXPECT_EQ(range_at(words, 4), std::nullopt);
}

TEST(IrIndexRanges, ABitFieldTimesTheRowLengthIsBounded) {
    // s14 = three bits of s3, times five, times two; m0 = s14
    std::vector<uint32_t> words = {0x938EFF03u, 0x0003000Fu,  0x930E850Eu, 0x8F0E810Eu,
                                   kMovM0S14,   kMovrelsV8V0, kEndpgm};
    EXPECT_EQ(range_at(words, 5), (IndexRange{0, 70}));
    words[1] = 0x0020000Fu;   // the field is the whole word
    EXPECT_EQ(range_at(words, 5), std::nullopt);
    words[1] = 0x0008000Fu;   // 255 * 5 * 2 is no register
    EXPECT_EQ(range_at(words, 5), std::nullopt);
}

// for (s14 = first; ...; ++s14) v8 = v[0 + s14 * 2]: the counter alone decides, in a scalar branch.
constexpr uint32_t kCmpLtS14Four = 0xBF04840Eu;   // s_cmp_lt_i32 s14, 4
constexpr uint32_t kBackIfScc1 = 0xBF85FFFAu, kBackIfScc0 = 0xBF84FFFAu;   // to the shift
std::vector<uint32_t> counted_loop(uint32_t compare, uint32_t back, uint32_t first = kMovS14Zero,
                                   uint32_t step = kIncS14) {
    return {first, 0x8F6A810Eu, 0xBEFC036Au, kMovrelsV8V0,   // s_lshl_b32 vcc_lo; m0 = vcc_lo
            step,  compare,     back,        kEndpgm};
}

TEST(IrIndexRanges, AScalarCounterStaysBelowItsCount) {
    EXPECT_EQ(range_at(counted_loop(kCmpLtS14Four, kBackIfScc1), 3), (IndexRange{0, 6}));
    EXPECT_EQ(range_at(counted_loop(0xBF0A840Eu, kBackIfScc1), 3), (IndexRange{0, 6})) << "lt_u32";
    EXPECT_EQ(range_at(counted_loop(0xBF05840Eu, kBackIfScc1), 3), (IndexRange{0, 8})) << "le_i32";
    EXPECT_EQ(range_at(counted_loop(0xBF03840Eu, kBackIfScc0), 3), (IndexRange{0, 6})) << "ge_i32";
    EXPECT_EQ(range_at(counted_loop(0xBF07840Eu, kBackIfScc1), 3), (IndexRange{0, 6})) << "lg_u32";
    // Starting at 9: the first trip reads at 18 whatever the compare says later.
    EXPECT_EQ(range_at(counted_loop(kCmpLtS14Four, kBackIfScc1, 0xBE8E0389u), 3),
              (IndexRange{18, 18}));
}

TEST(IrIndexRanges, ACounterCanStepDown) {
    constexpr uint32_t kThree = 0xBE8E0383u, kDecS14 = 0x810EC10Eu, kGe0 = 0xBF03800Eu;
    EXPECT_EQ(range_at(counted_loop(kGe0, kBackIfScc1, kThree, kDecS14), 3), (IndexRange{0, 6}));
    EXPECT_EQ(range_at(counted_loop(0xBF02800Eu, kBackIfScc1, kThree, 0x808E810Eu), 3),
              (IndexRange{2, 6}))
        << "s_sub_u32, while it is above zero";
    EXPECT_EQ(range_at(counted_loop(0xBF04800Eu, kBackIfScc0, kThree, kDecS14), 3),
              (IndexRange{0, 6}))
        << "until it is below zero";
    EXPECT_EQ(range_at(counted_loop(0xBF09800Eu, kBackIfScc1, kThree, kDecS14), 3), std::nullopt)
        << "every unsigned number is at least zero";
    EXPECT_EQ(range_at(counted_loop(kGe0, kBackIfScc1, kNop, kDecS14), 3), std::nullopt)
        << "starts anywhere";
    EXPECT_EQ(range_at(counted_loop(kGe0, kBackIfScc1, kThree), 3), std::nullopt)
        << "steps up while it is above zero";
}

// for (s14 = 0; s14 < 4; ++s14) if (s14 > 0) v8 = v[0 + s14]
TEST(IrIndexRanges, ALowerBoundInsideTheLoopHidesNoUpperOne) {
    const std::vector<uint32_t> loop{0xBE8E0380u, 0xBF02800Eu, 0xBF840002u, kMovM0S14, kMovrelsV8V0,
                                     0x800E810Eu, 0xBF04840Eu, 0xBF85FFF9u, kEndpgm};
    EXPECT_EQ(range_at(loop, 4), (IndexRange{0, 3}));
}

// for (s14 = 3; a lane finds s14 >= 0; --s14) v8 = v[0 + s14], as Uncharted walks its bit masks.
TEST(IrIndexRanges, ALoopEndsWhenNoLaneFindsTheCounterAboveZero) {
    const auto loop = [](uint32_t compare, uint32_t operands, uint32_t branch) {
        return std::vector<uint32_t>{0xBE8E0383u, compare,           operands,
                                     branch,      kMovM0S14,         kMovrelsV8V0,
                                     0x810EC10Eu, kBranch | 0xfff9u, kEndpgm};
    };
    EXPECT_EQ(range_at(loop(0x7D2D00F9u, 0x8686000Eu, kExeczForward | 4u), 5), (IndexRange{0, 3}))
        << "v_cmpx_ge_i32_sdwa s14, 0";
    EXPECT_EQ(range_at(loop(0xD494007Eu, 0x0001820Eu, kExeczForward | 4u), 5), (IndexRange{0, 3}))
        << "v_cmpx_gt_i32 s14, -1";
    EXPECT_EQ(range_at(loop(0xD493007Eu, 0x00001C80u, kExeczForward | 4u), 5), (IndexRange{0, 3}))
        << "v_cmpx_le_i32 0, s14";
    EXPECT_EQ(range_at(loop(0xD493007Eu, 0x0001000Eu, kExeczForward | 4u), 5), std::nullopt)
        << "v_cmpx_le_i32 s14, 0";
    EXPECT_EQ(range_at(loop(0x7D2D00F9u, 0x8686000Eu, kNop), 5), std::nullopt)
        << "goes on below zero";
}

TEST(IrIndexRanges, AScalarCounterNeedsAStartAStepAndACompare) {
    const auto unbounded = [](const std::vector<uint32_t>& words) {
        return range_at(words, 3) == std::nullopt;
    };
    EXPECT_TRUE(unbounded(counted_loop(kCmpLtS14Four, kBackIfScc0))) << "round while it is above";
    EXPECT_TRUE(unbounded(counted_loop(kNop, kBackIfScc1))) << "an SCC from elsewhere";
    EXPECT_TRUE(unbounded(counted_loop(0xBF04840Fu, kBackIfScc1))) << "another register";
    EXPECT_TRUE(unbounded(counted_loop(kCmpLtS14Four, kBackIfScc1, kNop))) << "starts anywhere";
    EXPECT_TRUE(unbounded(counted_loop(kCmpLtS14Four, kBackIfScc1, kMovS14Zero, 0x810EC10Eu)))
        << "s14 - 1 passes below zero";
    EXPECT_TRUE(unbounded(counted_loop(0xBF07840Eu, kBackIfScc1, kMovS14Zero, 0x810E830Eu)))
        << "0, 3, 6, ... is never four";
    EXPECT_TRUE(unbounded(counted_loop(0xBF07840Eu, kBackIfScc1, 0xBE8E0389u)))
        << "9, 10, ... is never four";
    // The step comes after the compare, and SCC is its own.
    EXPECT_TRUE(unbounded({kMovS14Zero, 0x8F6A810Eu, 0xBEFC036Au, kMovrelsV8V0, kCmpLtS14Four,
                           kIncS14, kNop, 0xBF85FFF9u, kEndpgm}));
    // A second way round the loop that passes no compare.
    EXPECT_TRUE(unbounded({kMovS14Zero, 0x8F6A810Eu, 0xBEFC036Au, kMovrelsV8V0, kIncS14,
                           0xBF86FFFBu, kCmpLtS14Four, 0xBF85FFF9u, kEndpgm}));
}

}   // namespace
