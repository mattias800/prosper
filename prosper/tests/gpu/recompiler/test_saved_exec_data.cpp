// A complete genuine write belongs to every lane of current EXEC. Saving that exact mask before
// the write must not freeze its DATA snapshot forever: restoring the unchanged value reads the
// written word. A narrower mask, overwritten alias or one-predecessor equality cannot grant it.
#include "fixtures/dispatcher_route.hpp"
#include "fixtures/checked_compute_launch.hpp"
#include "gpu/recompiler/rdna2_active_vector_words.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace prosper::gpu;
// The old value of the read word in the lanes no writer covers: hard on every route. s2 is not
// loaded at launch here (no user SGPR or system value names it), so its value is real but unknown.
// A never-written VGPR would not do: under #5185 it holds an arbitrary value hardware could hold,
// which a fresh predicate may read on any route (#5039). Shifts every pc by one.
std::vector<uint32_t> hard_old(std::vector<uint32_t> code, uint32_t vgpr) {
    code.insert(code.begin(), 0x7e000200u | (vgpr << 17u) | 2u);   // v_mov_b32 vN, s2
    return code;
}

struct Result {
    std::vector<uint32_t> module;
    std::string reject;
};

Result compile(const std::vector<uint32_t>& code, uint32_t native_width = 64) {
    ComputeShaderConfig config;
    config.user_sgprs.assign(1, 0);
    config.tgid_x_en = true; // s1 is genuine, runtime workgroup X for scalar branch controls
    config.local_x = 64;
    config.wave_size = 64;
    config.native_subgroup_size = native_width;
    config.force_exchange_dispatcher = true;
    prosper::test::complete_compute_launch(config, 2);
    static uint64_t next = 0x5069000100ull;
    const uint64_t address = next++;
    auto module = recompile_compute(code.data(), code.size(), nullptr, config,
                                    {RecompileDiagnosticStage::Compute, address});
    return {std::move(module), last_terminal_reject_reason(address)};
}

void dispatcher(const Result& result) {
    ASSERT_FALSE(result.module.empty()) << result.reject;
    EXPECT_TRUE(prosper::test::uses_dispatcher(result.module));
}

void missing(const Result& result, uint32_t pc) {
    EXPECT_TRUE(result.module.empty());
    EXPECT_NE(result.reject.find("mode=unresolved-operand"), std::string::npos) << result.reject;
    EXPECT_NE(result.reject.find("pc=" + std::to_string(pc) + " "), std::string::npos)
        << result.reject;
}

// Local-ID subset controls use V_CMPX_NE_U32: only v0 is a launch input. A U64
// compare would also read the absent v1 and refuse before the saved-DATA consumer.
std::vector<uint32_t> unchanged_mask(bool genuine = true) {
    return {
        0x7daa0080u, // A = actual incoming EXEC & (local-ID != 0)
        0xbe84047eu, // s[4:5] = actual A, before the word is written
        genuine ? 0x7e040281u : 0x7e040202u,
        0x7da40080u, // another narrowing cannot remove DATA already genuine throughout A
        0xbefe0404u, // restore the unchanged A
        0x7d280480u,
        0xbf810000u,
    };
}

std::vector<uint32_t> both_paths_equal(bool equal) {
    return {
        0x7daa0080u,
        0xbe84047eu,
        0xbf068001u,
        0xbf840002u, // genuine runtime workgroup X selects the scalar predecessor
        0xbf800000u,
        0xbf820001u,
        equal ? 0xbefe0404u : 0x7da40081u, // keep A or narrow to local-ID 1 on this predecessor
        0x7e040281u, // write under the actual path's CURRENT EXEC
        0xbefe0404u,
        0x7d280480u,
        0xbf810000u,
    };
}
} // namespace

TEST(SavedExecData, UnchangedSavedMaskReceivesTheLaterCompleteWord) {
    dispatcher(compile(unchanged_mask()));
}

TEST(SavedExecData, PortableUnchangedSavedMaskReceivesTheLaterCompleteWord) {
    dispatcher(compile(unchanged_mask(), 0));
}

TEST(SavedExecData, SavedMaskCannotAuthenticateAMissingWriterSource) {
    missing(compile(unchanged_mask(false)), 5);
}

TEST(SavedExecData, PortableSavedMaskCannotAuthenticateAMissingWriterSource) {
    missing(compile(unchanged_mask(false), 0), 5);
}

TEST(SavedExecData, CopiedEqualMasksReceiveOnlyTheirCurrentValueData) {
    auto code = unchanged_mask();
    code.insert(code.begin() + 2, 0xbe860404u);
    code[5] = 0xbefe0406u;
    dispatcher(compile(code));
}

TEST(SavedExecData, ACurrentSubsetCannotRefreshItsWiderSavedParent) {
    auto code = unchanged_mask();
    code.insert(code.begin(), 0xbe86047eu); // retain wider ENTRY before A is selected
    code[5] = 0xbefe0406u;
    missing(compile(hard_old(code, 2)), 7);
}

TEST(SavedExecData, EveryScalarPredecessorRetainsTheSameActualMask) {
    dispatcher(compile(both_paths_equal(true)));
}

TEST(SavedExecData, OneScalarPredecessorCannotBorrowTheOthersEquality) {
    missing(compile(hard_old(both_paths_equal(false), 2)), 10);
}

TEST(SavedExecData, WiderReplacementCannotUseTheRetiredParentEquality) {
    auto code = unchanged_mask();
    code.insert(code.begin(), 0xbe86047eu);
    code.insert(code.begin() + 3,
                0xbe840406u); // replace s[4:5] with wider ENTRY while A stays active
    missing(compile(hard_old(code, 2)), 8);
}

TEST(SavedExecData, IndependentEqualCopySurvivesTheOriginalPairReplacement) {
    auto code = unchanged_mask();
    code.insert(code.begin(), 0xbe88047eu); // retain ENTRY separately
    code.insert(code.begin() + 3, 0xbe860404u); // retain A independently
    code.insert(code.begin() + 4, 0xbe840408u); // original pair now holds wider ENTRY
    code[7] = 0xbefe0406u;
    dispatcher(compile(code));
}

TEST(SavedExecData, AndOfTheSameActualMaskRetainsEquality) {
    auto code = unchanged_mask();
    code.insert(code.begin() + 2, 0x87fe047eu); // EXEC = actual A & saved A
    dispatcher(compile(code));
}

TEST(SavedExecData, OrOfTheSameActualMaskRetainsEquality) {
    auto code = unchanged_mask();
    code.insert(code.begin() + 2, 0x88fe047eu); // EXEC = actual A | saved A
    dispatcher(compile(code));
}

TEST(SavedExecData, AndWithANarrowerValueCannotRefreshTheWiderOperand) {
    auto code = unchanged_mask();
    code.insert(code.begin() + 2, {0x7da40081u, 0x87fe047eu});
    missing(compile(hard_old(code, 2)), 8);
}

TEST(SavedExecData, ReversedAndOperandsCannotAuthenticateTheWiderMask) {
    auto code = unchanged_mask();
    code.insert(code.begin() + 2, {0x7da40081u, 0x87fe7e04u});
    missing(compile(hard_old(code, 2)), 8);
}

TEST(SavedExecData, AndOfDistinctValuesCannotTreatEitherAsTheResult) {
    const std::vector<uint32_t> code{
        0xbe88047eu, 0x7da40080u, 0xbe84047eu, 0xbefe0408u, 0x7da40081u, 0xbe86047eu, 0xbefe0404u,
        0x87fe7e06u, // B & A is empty, while saved B itself still enables lane 1
        0x7e040281u, 0xbefe0406u, 0x7d280480u, 0xbf810000u,
    };
    missing(compile(hard_old(code, 2)), 11);
}

TEST(SavedExecData, AndOfIdenticalSavedValuesWritesThroughoutThatActualValue) {
    const std::vector<uint32_t> code{
        0xbe88047eu, 0x7da40080u, 0xbe84047eu, 0xbefe0408u, 0x7da40081u, 0xbe86047eu, 0xbefe0404u,
        0x87fe0606u, // B & B enables every lane of saved B, independently of old current A
        0x7e040281u, 0xbefe0406u, 0x7d280480u, 0xbf810000u,
    };
    dispatcher(compile(code));
}

TEST(SavedExecData, SaveexecWithAnEqualOperandCapturesTheSameCurrentValue) {
    auto code = unchanged_mask();
    code.insert(code.begin() + 2, 0xbe862404u);
    code[5] = 0xbefe0406u;
    dispatcher(compile(code));
}

TEST(SavedExecData, SaveexecWithAWiderOperandCannotRefreshThatOperand) {
    auto code = unchanged_mask();
    code.insert(code.begin() + 2, {0x7da40081u, 0xbe862404u});
    missing(compile(hard_old(code, 2)), 8);
}

TEST(SavedExecData, OverlappingDestinationCopiesTheOldSourceBeforeRetirement) {
    auto code = unchanged_mask();
    code.insert(code.begin() + 2, 0xbe850404u); // s[5:6] = old s[4:5], overlapping by one word
    code[5] = 0xbefe0405u;
    dispatcher(compile(code));
}

TEST(SavedExecData, SelfCopyKeepsTheSameActualPairValue) {
    auto code = unchanged_mask();
    code.insert(code.begin() + 2, 0xbe840404u);
    dispatcher(compile(code));
}

namespace {
std::vector<uint32_t> backedge(bool genuine) {
    return {
        0x7daa0080u,
        0xbe84047eu,
        0x7e040281u,
        0xbe860380u,
        0x7d280480u, // header must consume the CURRENT generation, not its preheader writer
        genuine ? 0x7e040281u : 0x7e040202u,
        0xbefe0404u,
        0x80068106u,
        0xbf0a8206u,
        0xbf85fffau,
        0xbf810000u,
    };
}
} // namespace

TEST(SavedExecData, EveryBackedgeRetainsTheGenuineWrittenWord) {
    dispatcher(compile(backedge(true)));
}

TEST(SavedExecData, SavedEqualityCannotReviveAnEarlierDataGeneration) {
    missing(compile(backedge(false)), 4);
}

// Pin the actual MUST boundary directly, so an independent missing-mask emission guard cannot
// conceal a broken equality join or pair lifetime. v0 is the sole genuine hand-supplied input;
// every later word and mask relationship comes from decoded production transfers.

namespace {
// v2 belongs to A before C is saved. ANDN1 selects nonempty A\C, whereas ORN1 may
// enable lanes outside A. Neither instruction's old-EXEC destination is its result.
std::vector<uint32_t> andn1_subset(bool genuine = true, bool widening = false) {
    return {0x7daa0080u, 0xbe84047eu, genuine ? 0x7e040281u : 0x7e040202u,  0x7da40081u,
            0xbe86047eu, 0xbefe0404u, widening ? 0xbe883806u : 0xbe883706u, 0x7d280480u,
            0xbf810000u};
}

} // namespace

TEST(SavedExecData, Andn1KeepsGenuineDataUnderItsOldExecSubset) {
    dispatcher(compile(andn1_subset()));
}

TEST(SavedExecData, Andn1PortableKeepsGenuineDataUnderItsOldExecSubset) {
    dispatcher(compile(andn1_subset(), 32));
}

TEST(SavedExecData, Andn1CannotAuthenticateAMissingWriterSource) {
    missing(compile(andn1_subset(false)), 7);
}

TEST(SavedExecData, Andn1MatchedOrn1WideningCannotBorrowOldExecData) {
    missing(compile(hard_old(andn1_subset(true, true), 2)), 8);
}

TEST(SavedExecData, Andn1SourceDestinationAliasUsesTheOldSourceValue) {
    auto code = andn1_subset();
    code[6] = 0xbe863706u;
    dispatcher(compile(code));
}

TEST(SavedExecData, Andn1DestinationRetainsOldExecDataForARestore) {
    auto code = andn1_subset();
    code.insert(code.begin() + 7, 0xbefe0408u);
    dispatcher(compile(code));
}

TEST(SavedExecData, Andn1OldValueCannotReceiveANewSubsetOnlyWord) {
    auto code = andn1_subset();
    code.insert(code.begin() + 7, {0x7e060281u, 0xbefe0408u});
    code[9] = 0x7d280680u;
    missing(compile(hard_old(code, 3)), 10);
}
