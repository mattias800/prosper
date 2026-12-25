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

}   // namespace
