// test_ngg_draw_candidate -- a lost NGG draw is tried by the subgroup path or says why it is not.
#include "gpu/execute/ngg_draw_candidate.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace {

using namespace prosper::gpu;

NggCandidateFacts merged() {
    NggCandidateFacts facts;
    facts.ngg_class = "merged-gs";
    facts.vertex_failed = true;
    facts.chained = true;
    facts.names_back_half = true;
    return facts;
}

std::string why(const NggCandidateFacts& facts) {
    const NggCandidate c = classify_ngg_candidate(facts);
    return !c.of_class ? "not-of-class" : c.not_tried ? c.not_tried : "tried";
}

TEST(NggDrawCandidate, OnlyALostNggDrawIsOfTheClass) {
    EXPECT_EQ(why(merged()), "tried");
    NggCandidateFacts facts = merged();
    facts.vertex_failed = false;
    EXPECT_EQ(why(facts), "not-of-class");
    facts = merged();
    facts.ngg_class = "legacy";
    EXPECT_EQ(why(facts), "not-of-class");
}

TEST(NggDrawCandidate, UnlinkedHalvesNameTheLinkRefusal) {
    NggCandidateFacts facts = merged();
    facts.chained = false;
    EXPECT_EQ(why(facts), "ngg-halves-not-linked");
    facts.link_refusal = "ngg-front-exports";
    EXPECT_EQ(why(facts), "ngg-front-exports");
    facts.fragment_refused = true;
    EXPECT_EQ(why(facts), "ngg-front-exports") << "the link comes first";
    facts.names_back_half = false;
    EXPECT_EQ(why(facts), "ngg-no-back-half");
}

TEST(NggDrawCandidate, AVertexProgramWithoutAGsMayBeItsOwnPrimitiveShader) {
    NggCandidateFacts facts;
    facts.ngg_class = "ngg-vs";
    facts.vertex_failed = true;
    facts.link_refusal = "ngg-front-ends";   // every complete program "refuses" to be a prolog
    EXPECT_EQ(why(facts), "tried");
    facts.names_back_half = true;
    EXPECT_EQ(why(facts), "tried") << "PGM_GS is sticky: another program there is not a half";
    facts.fused = true;
    EXPECT_EQ(why(facts), "ngg-front-ends") << "with a back half it is only the front";
    facts.chained = true;
    EXPECT_EQ(why(facts), "tried");
}

TEST(NggDrawCandidate, AMergedProgramThatHoldsBothHalvesIsTriedAlone) {
    NggCandidateFacts facts = merged();
    facts.chained = facts.names_back_half = false;
    EXPECT_EQ(why(facts), "ngg-no-back-half");
    facts.whole_program = true;
    EXPECT_EQ(why(facts), "tried");
    facts.fused = true;
    EXPECT_NE(why(facts), "tried") << "another program follows it";

    const uint32_t store[] = {0xd8340000u, 0x00000001u};   // ds_write_b32 v1, v0
    const uint32_t load[] = {0xd8d80000u, 0x04000001u};    // ds_read_b32 v4, v1
    const uint32_t alloc = 0xbf900009u, end = 0xbf810000u;
    const uint32_t prim[] = {0xf8000941u, 0x00000009u};
    const auto whole = [](std::vector<uint32_t> code) {
        return ngg_program_is_whole(code.data(), code.size());
    };
    EXPECT_TRUE(whole({store[0], store[1], load[0], load[1], alloc, prim[0], prim[1], end}));
    EXPECT_FALSE(whole({load[0], load[1], alloc, prim[0], prim[1], end})) << "a geometry half";
    EXPECT_FALSE(whole({store[0], store[1], end})) << "a vertex half";
    EXPECT_FALSE(whole({store[0], store[1], alloc, end})) << "no primitive export";
}

TEST(NggDrawCandidate, TheOtherReasonsAreNamedOneByOne) {
    NggCandidateFacts facts = merged();
    facts.dcc_decompress = true;
    EXPECT_EQ(why(facts), "ngg-dcc-decompress");
    facts.fragment_refused = true;
    EXPECT_EQ(why(facts), "ngg-fragment-refused");
    facts.scalar_bank = true;
    EXPECT_EQ(why(facts), "ngg-scalar-bank");
    facts.owned_fragment = true;
    EXPECT_EQ(why(facts), "ngg-owned-fragment");
}

TEST(NggDrawCandidate, APairIsReportedOnce) {
    EXPECT_TRUE(first_ngg_refusal_report(0x100, "a"));
    EXPECT_FALSE(first_ngg_refusal_report(0x100, "a"));
    EXPECT_TRUE(first_ngg_refusal_report(0x100, "b"));
    EXPECT_TRUE(first_ngg_refusal_report(0x200, "a"));
}

TEST(VertexPrologRefusal, NamesWhereAFrontHalfStopsBeingAPrologue) {
    const auto refusal = [](std::vector<uint32_t> code) -> std::string {
        const VertexPrologInfo info = rdna2_vertex_prolog_info(code.data(), code.size());
        if (info.valid) return "valid@" + std::to_string(info.setpc_pc);
        return (info.refusal ? info.refusal : "none") + std::string("@") +
               std::to_string(info.refusal_pc);
    };
    constexpr uint32_t kMov = 0x7e000280u;   // v_mov_b32 v0, 0
    EXPECT_EQ(refusal({kMov, 0xbe802006u}), "valid@1");
    EXPECT_EQ(refusal({kMov, 0xbefd2106u}), "valid@1") << "s_swappc_b64 null, s[6:7]";
    EXPECT_EQ(refusal({kMov, 0xbe882106u}), "ngg-front-transfer-returns@1")
        << "s_swappc_b64 s[8:9], s[6:7] keeps its return address";
    EXPECT_EQ(refusal({kMov, 0xbefd2108u}), "ngg-front-transfer-register@1")
        << "s_swappc_b64 null, s[8:9]";
    EXPECT_EQ(refusal({kMov, 0xbf810000u}), "ngg-front-ends@1");
    EXPECT_EQ(refusal({kMov, kMov, 0xf8000941u, 0u}), "ngg-front-exports@2");
    EXPECT_EQ(refusal({kMov, 0xbe802008u}), "ngg-front-transfer-register@1");
    EXPECT_EQ(refusal({kMov, 0xbf820004u, 0xbe802006u}), "ngg-front-branch-range@2");
    EXPECT_EQ(refusal({kMov, kMov}), "ngg-front-no-transfer@2");
}

}   // namespace
