// Saving exact B=P&~A, narrowing for an inner region, then restoring unchanged B must retain
// the first-half DATA obligation under A. Complete genuine writes under both halves cover P;
// an unrelated restore or an incomplete half must never authenticate P's untouched lanes.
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
// The old value of the read word in the lanes no writer covers: hard on every route. s30 is not
// loaded at launch here (no user SGPR or system value names it), so its value is real but unknown.
// A never-written VGPR would not do: under #5185 it holds an arbitrary value hardware could hold,
// which a fresh predicate may read on any route (#5039). Shifts every pc by one.
std::vector<uint32_t> hard_old(std::vector<uint32_t> code, uint32_t vgpr) {
    code.insert(code.begin(),
                0x7e000200u | (vgpr << 17u) | 1u);   // v_mov_b32 vN, unknown scratch-offset s1
    return code;
}
struct Result {
    std::vector<uint32_t> module;
    std::string reject;
};

Result compile(const std::vector<uint32_t>& code, uint32_t native_width = 64) {
    ComputeShaderConfig config;
    config.user_sgprs.assign(1, 0);
    config.local_x = 64;
    config.wave_size = 64;
    config.native_subgroup_size = native_width;
    config.force_exchange_dispatcher = true;
    prosper::test::complete_compute_launch(config, 2);
    static uint64_t next = 0x5075000100ull;
    const auto address = next++;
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

// A missing half writes v2 from s1 (0x7e040201): only s0 is a user SGPR, so hardware never loads
// s1 and the word is hard on every route. A never-loaded VGPR would be arbitrary under #5185 on
// every route (#5039).
std::vector<uint32_t> saved_complement(bool first = true, bool second = true) {
    return {
        0xbe84047eu, // P is the actual producer EXEC, not a width-derived full-wave certificate
        0x7da40080u, // A=P & (local-ID==0)
        first ? 0x7e040281u : 0x7e040201u,
        0x8afe7e04u, // exact B=P & ~A
        0xbe86047eu, // save actual B before the nested EXEC change
        0x7da40081u, // C=B & (local-ID==1), a strict subset for the supplied 64-lane workgroup
        0xbefe0406u, // restore unchanged B, including its lanes outside C
        second ? 0x7e040282u : 0x7e040201u,
        0xbefe0404u,
        0x7d280480u,
        0xbf810000u,
    };
}
} // namespace

TEST(SavedComplementData, RestoringTheSavedExactComplementRetainsTheFirstHalfData) {
    dispatcher(compile(saved_complement()));
}

TEST(SavedComplementData, MissingFirstHalfCannotBeRepairedByTheSecondHalf) {
    missing(compile(saved_complement(false, true)), 9);
}

TEST(SavedComplementData, PortableWave64RetainsTheSavedExactComplement) {
    dispatcher(compile(saved_complement(), 32));
}

TEST(SavedComplementData, PortableWave64CannotRepairTheMissingFirstHalf) {
    missing(compile(saved_complement(false, true), 32), 9);
}

TEST(SavedComplementData, MissingSecondHalfCannotAuthenticateTheSavedParent) {
    missing(compile(saved_complement(true, false)), 9);
}

TEST(SavedComplementData, InnerSubsetWithoutRestoreCannotCoverTheSavedComplement) {
    auto code = saved_complement();
    code[6] = 0xbf800000u;
    missing(compile(hard_old(code, 2)), 10);
}

TEST(SavedComplementData, AnUnrelatedSavedMaskCannotRestoreComplementMembership) {
    auto code = saved_complement();
    code.insert(code.begin() + 3, 0xbe88047eu); // retain A separately before selecting B
    code[7] = 0xbefe0408u; // restoring A again leaves B's lanes unwritten
    missing(compile(hard_old(code, 2)), 11);
}

TEST(SavedComplementData, CopyingTheSavedComplementRetainsItsEquation) {
    auto code = saved_complement();
    code.insert(code.begin() + 5, 0xbe8a0406u);
    code[7] = 0xbefe040au;
    dispatcher(compile(code));
}

TEST(SavedComplementData, ReplacingTheCopyByAnUnrelatedMaskCannotCoverTheParent) {
    auto code = saved_complement();
    code.insert(code.begin() + 6, 0xbe8a047eu); // copy actual inner C, not the saved exact B
    code[7] = 0xbefe040au;
    missing(compile(hard_old(code, 2)), 11);
}

namespace {
std::vector<uint32_t> backedge(bool genuine) {
    auto code = saved_complement();
    code.resize(9);   // both halves completed and the original P restored before the header
    code.insert(code.end(), {0xbe8a0380u, 0x7d280480u, genuine ? 0x7e040281u : 0x7e040201u,
                             0x800a810au, 0xbf0a820au, 0xbf85fffbu, 0xbf810000u});
    return code;
}
}   // namespace

TEST(SavedComplementData, LoopBackedgeRetainsTheGenuineCurrentGeneration) {
    dispatcher(compile(backedge(true)));
}

TEST(SavedComplementData, LoopBackedgeCannotReviveStoredEarlierFirstHalfData) {
    missing(compile(backedge(false)), 10);
}
