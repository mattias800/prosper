// What settle_lost_scalar_words finds: a marker that only dead values take becomes zero, and one
// that reaches an effect refuses the program, along the edges the guest has.
#include "fixtures/arbitrary_placeholder.hpp"
#include "gpu/recompiler/bpermute_spirv_oracle.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_lost_scalar_words.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;

constexpr uint32_t kWord = 90, kPointer = 91, kOutput = 92, kReg = 20;   // ids nothing defines

// A function body made by hand. Its values are plain numbers below 90.
class Body {
public:
    void op(uint32_t opcode, std::initializer_list<uint32_t> words) {
        b.code.push_back(static_cast<uint32_t>(words.size() + 1) << 16 | opcode);
        b.code.insert(b.code.end(), words);
    }
    void variable(uint32_t id) { op(59, {kPointer, id, 7}); }
    void load(uint32_t id, uint32_t variable) { op(61, {kWord, id, variable}); }
    void store(uint32_t variable, uint32_t value) { op(62, {variable, value}); }
    void effect(uint32_t value) { op(62, {kOutput, value}); }
    uint32_t lost() { return lost_scalar_marker(b, kReg); }

    void dispatcher(uint32_t cases) {
        b.lost_scalars.dispatchers.push_back(
            {0, kActive, 0, std::vector<LostScalarWords::Case>(cases)});
    }
    // One case: the variable is loaded as `loads` (0: not), then `stores` goes into it (0: nothing).
    void one_case(uint32_t number, std::vector<uint32_t> successors, uint32_t loads,
                  uint32_t stores, bool ends = false) {
        auto& one = b.lost_scalars.dispatchers.back().cases[number];
        one.begin = b.code.size();
        op(248, {200 + number});
        if (loads) load(loads, kVariable);
        if (loads && used == number) effect(loads);
        if (stores) store(kVariable, stores);
        if (ends) store(kActive, 1);
        one.end = b.code.size();
        one.successors = std::move(successors);
    }
    void dispatcher_ends() { b.lost_scalars.dispatchers.back().end = b.code.size(); }

    bool settles() { return settle_lost_scalar_words(b); }
    bool has_marker() const {
        return std::ranges::any_of(b.code, [](uint32_t word) { return word >= 0x7f000000u; });
    }

    static constexpr uint32_t kVariable = 50, kActive = 51;
    uint32_t used = UINT32_MAX;   // the case whose loaded value reaches an effect
    SpirvCompute b;
};

// Case 0 loses the word and case 1 writes it again; case 2 may follow either, or only case 1.
bool case_two_settles(std::vector<uint32_t> after_zero) {
    Body body;
    body.variable(Body::kVariable);
    body.variable(Body::kActive);
    body.used = 2;
    body.dispatcher(3);
    body.one_case(0, std::move(after_zero), 0, body.lost());
    body.one_case(1, {2}, 0, 2);
    body.one_case(2, {}, 30, 0, true);
    body.dispatcher_ends();
    return body.settles();
}
}   // namespace

TEST(LostScalarWordFlow, AMarkerNobodyUsesBecomesZero) {
    Body body;
    body.op(245, {kWord, 10, body.lost(), 200, 2, 201});   // phi
    body.op(128, {kWord, 11, 10, 2});   // add
    body.effect(2);
    EXPECT_TRUE(body.settles());
    EXPECT_FALSE(body.has_marker());
    EXPECT_EQ(body.b.code[3], body.b.uconst(0));
}

TEST(LostScalarWordFlow, AMarkerReachesAStoreThroughABackEdge) {
    Body body;
    body.op(245, {kWord, 10, 2, 200, 11, 201});   // takes 11 from below
    body.op(128, {kWord, 12, 10, 2});
    body.effect(12);
    body.op(128, {kWord, 11, body.lost(), 2});
    EXPECT_FALSE(body.settles());
}

TEST(LostScalarWordFlow, AnInstructionThatReadsALostWordTakesTheMarker) {
    for (const bool written : {false, true}) {
        Body body;
        RegState state;
        if (written) state.sreg_written.insert(kReg);
        bool ok = true;
        const uint32_t value =
            operand_bits(body.b, state, Rdna2Inst{}, Operand{OperandKind::SGPR, kReg}, &ok);
        EXPECT_TRUE(ok);
        body.effect(value);
        EXPECT_EQ(body.settles(), !written);
    }
}

TEST(LostScalarWordFlow, AMarkerOfSccIsABool) {
    Body dead;
    const uint32_t scc = lost_scc_marker(dead.b);
    dead.op(245, {6, 20, scc, 210, 21, 211});   // OpPhi
    EXPECT_TRUE(dead.settles());
    EXPECT_EQ(dead.b.code[3], dead.b.bfalse());

    Body branches;
    branches.op(250, {lost_scc_marker(branches.b), 201, 202});   // OpBranchConditional
    EXPECT_FALSE(branches.settles());

    // Where all lanes vote, the SCC of a lane mask is "any lane set".
    Body votes;
    votes.b.is_compute = true;
    votes.b.wave_size = votes.b.native_subgroup_size = 32;
    votes.op(250, {lost_scc_marker(votes.b, 40), 201, 202});
    EXPECT_TRUE(votes.settles());
    EXPECT_FALSE(votes.has_marker());
    EXPECT_EQ(votes.b.code[0] & 0xffffu, 335u);   // OpGroupNonUniformAny
}

TEST(LostScalarWordFlow, AMarkerReachesABranchAndAnAtomic) {
    Body branch;
    branch.op(170, {kWord, 10, branch.lost(), 2});   // compare
    branch.op(250, {10, 200, 201});
    EXPECT_FALSE(branch.settles());
    Body atomic;
    atomic.op(234, {kWord, 10, kOutput, 3, 4, atomic.lost()});
    EXPECT_FALSE(atomic.settles());
}

TEST(LostScalarWordFlow, ACaseSeesTheWordsOfTheCasesBeforeItOnly) {
    EXPECT_TRUE(case_two_settles({1}));
    EXPECT_FALSE(case_two_settles({1, 2}));
}

TEST(LostScalarWordFlow, ACaseThatDropsAWordWithoutAStoreStillLosesIt) {
    for (const bool dropped : {false, true}) {
        Body body;
        body.variable(Body::kVariable);
        body.used = 1;
        body.dispatcher(2);
        body.store(Body::kVariable, 2);   // at entry
        body.one_case(0, {1}, 30, 0);
        if (dropped)
            body.b.lost_scalars.dispatchers.back().cases[0].dropped.emplace_back(Body::kVariable,
                                                                                 body.lost());
        body.one_case(1, {}, 31, 0, true);
        body.dispatcher_ends();
        body.op(245, {kWord, 40, body.lost(), 200, 2, 201});
        EXPECT_EQ(body.settles(), !dropped);
    }
}

TEST(LostScalarWordFlow, AWordLostAtTheEntryIsGoneOnceACaseWritesIt) {
    for (const uint32_t used : {0u, 1u}) {
        Body body;
        body.variable(Body::kVariable);
        body.used = used;
        body.dispatcher(2);
        body.store(Body::kVariable, body.lost());
        body.one_case(0, {1}, 30, 2);
        body.one_case(1, {}, 31, 0, true);
        body.dispatcher_ends();
        EXPECT_EQ(body.settles(), used == 1);
    }
}

TEST(LostScalarWordFlow, AfterTheDispatcherOnlyTheEndingCasesCount) {
    for (const bool lost_at_end : {false, true}) {
        Body body;
        body.variable(Body::kVariable);
        body.variable(Body::kActive);
        body.dispatcher(2);
        body.one_case(0, {1}, 0, body.lost());
        body.one_case(1, {}, 30, lost_at_end ? body.lost() : 2, true);
        body.dispatcher_ends();
        body.load(40, Body::kVariable);
        body.effect(40);
        EXPECT_EQ(body.settles(), !lost_at_end);
    }
}

// The common phase stores select(chosen, result, what the variable holds) to a service's register.
TEST(LostScalarWordFlow, ACommonPhaseHandsOnWhatTheCasesLeft) {
    for (const bool lost_result : {false, true}) {
        Body body;
        body.variable(Body::kVariable);
        body.variable(Body::kActive);
        body.used = 2;
        body.dispatcher(3);
        body.one_case(0, {1}, 0, body.lost());
        body.one_case(1, {2}, 0, 2);   // the service: its result comes below
        body.one_case(2, {}, 30, 0, true);
        body.load(40, Body::kVariable);
        body.op(169, {kWord, 41, 3, lost_result ? body.lost() : 4, 40});
        body.store(Body::kVariable, 41);
        body.dispatcher_ends();
        EXPECT_EQ(body.settles(), !lost_result);
    }
}

// S_MOV_B64 s[80:81], s[60:61]: what nothing has written is copied as zero, what was lost stays lost.
TEST(LostScalarWords, ACopyOfAPairIsLostOnlyWhereItsSourceIs) {
    Body body;
    RegState state;
    state.sreg_written = {61, 80, 81};
    Rdna2Inst copy;
    copy.src[0] = {OperandKind::SGPR, 60};
    copy.dst = {OperandKind::SGPR, 80};
    EXPECT_TRUE(copy_s_mov_b64_scalar_pair(body.b, state, copy, false));
    EXPECT_FALSE(scalar_word_lost(state, 80));
    EXPECT_TRUE(scalar_word_lost(state, 81));
}

// The loop reads vcc_lo and then puts a field of s[20:21] in VCC, but s20 has a value on one path
// only. A lowering that keeps no dword refuses the program instead of reading zero; one that keeps
// it says that it met an arbitrary word and gives s20's field on the other path.
TEST(LostScalarWords, ALoopThatNeedsADroppedWordNeverReadsZero) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    const fixture::Words loop{0xbf078a08u, 0xbf840001u,   // s_cmp_lg_u32 s8, 10; skip one if equal
                              0xbe94038au,   // s_mov_b32 s20, 10
                              0xbe950380u, 0xbeea0383u, 0xbe9a0380u,
                              0x4a02006au,   // v_add_nc_u32 v1, vcc_lo, v0
                              0x94eaff14u, 0x00040000u,   // s_bfe_u64 vcc, s[20:21], 0x40000
                              0x811a811au, 0xbf04821au, 0xbf85fffau,
                              0xe0702000u, 0x80020100u, 0xbf810000u};
    // A loop with two ways out ahead of it leaves the program to the CFG dispatcher.
    fixture::Words dispatched{0x7e040280u, 0x7c020100u, 0xbf860001u, 0x7e040281u,
                              0x7d840100u, 0xbf870001u, 0xbf82fffdu};
    dispatched.insert(dispatched.end(), loop.begin(), loop.end());
    const auto table = fixture::table();
    uint64_t address = 0x5587000100ull;
    for (const fixture::Words& code : {loop, dispatched})
        for (const uint32_t wave : {32u, 64u}) {
            auto config = fixture::config();
            config.wave_size = config.native_subgroup_size = wave;
            ++address;
            config.user_sgprs[8] = 0;   // not 10, so s20 = 10
            const auto module = recompile_compute(code.data(), code.size(), &table, config,
                                                  {RecompileDiagnosticStage::Compute, address});
            if (!module.empty()) {
                EXPECT_GT(arbitrary_placeholder_reads(module).total(), 0u);
                bpermute_oracle::Interpreter vm(module);
                vm.native_subgroup_width = wave;
                vm.push_constants = config.user_sgprs;
                const auto got = vm.run(64, std::vector<uint32_t>(64, 0xdeadbeefu));
                ASSERT_TRUE(vm.error.empty()) << vm.error;
                ASSERT_EQ(got.size(), 64u);
                for (uint32_t lane = 0; lane < 64; ++lane) EXPECT_EQ(got[lane], 10 + lane) << lane;
                continue;
            }
            const std::string reason = last_terminal_reject_reason(address);
            // The Wave64 dispatcher knows at the read that no case left it the word.
            const bool at_the_read = wave == 64 && code != loop;
            EXPECT_NE(reason.find(at_the_read ? "no-value vcc_lo" : "lost-scalar-word s106"),
                      std::string::npos)
                << "wave " << wave << (code == loop ? "" : ", dispatcher") << ": " << reason;
        }
}

namespace {
// Why the program is refused, or "" when it compiles.
std::string refusal(const std::vector<uint32_t>& code, uint64_t address, uint32_t native = 64,
                    uint32_t wave = 64) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    const auto table = fixture::table();
    auto config = fixture::config();
    config.wave_size = wave;
    config.native_subgroup_size = native;
    const auto spirv = recompile_compute(code.data(), code.size(), &table, config,
                                         {RecompileDiagnosticStage::Compute, address});
    return spirv.empty() ? last_terminal_reject_reason(address) : "";
}
}   // namespace

// Lanes leave this loop one by one (v_cmpx, s_cbranch_execnz), so a ballot in it would miss those
// that have left. VCC = s[14:15], a compare's mask; one arm in the loop puts a number in vcc_lo.
TEST(LostScalarWords, ALoopThatLanesLeaveOneByOneTakesNoBallot) {
    const std::string why = refusal(
        {0x7e060280u, 0x7e020281u, 0xbe98047eu, 0xd4c4000eu, 0x00020085u, 0xbe940380u, 0xbeea040eu,
         0xbf069014u, 0xbf850001u, 0x876a8514u, 0x34060684u, 0x3a06066au, 0x81149014u, 0x7da20014u,
         0xbf89fff7u, 0xbefe0418u, 0xe0702000u, 0x80020300u, 0xbf810000u},
        0x5587000200ull);
    // The join of the arm may refuse first, when nothing kept the words of the mask.
    EXPECT_NE(why.find("s106"), std::string::npos) << why;
}

// s14 = s15 = 9; loop { read one of them; write s[14:15] as a lane mask }: the second trip does not
// read 9. (Exact native subgroups keep both words of the compare; there the program compiles.)
TEST(LostScalarWords, ALoopThatWritesAMaskOverANumberDoesNotKeepTheNumber) {
    const std::string compared = refusal(
        {0x7e060280u, 0xbe940380u, 0xbe8e0389u, 0xbe8f0389u, 0x3a06060eu, 0xd4c1000eu, 0x000200a8u,
         0x81148114u, 0xbf0a8314u, 0xbf85fffau, 0xe0702000u, 0x80020300u, 0xbf810000u},
        0x5587000300ull, 0);
    EXPECT_NE(compared.find("lost-scalar-word s14"), std::string::npos) << compared;
    const std::string inverted =
        refusal({0x7e060280u, 0xbe940380u, 0xbe8e0389u, 0xbe8f0389u, 0x3a06060fu, 0xbe8e087eu,
                 0x81148114u, 0xbf0a8314u, 0xbf85fffbu, 0xe0702000u, 0x80020300u, 0xbf810000u},
                0x5587000301ull, 0);
    EXPECT_NE(inverted.find("lost-scalar-word s15"), std::string::npos) << inverted;
}

// s[26:27] is written in a loop's body only, by s_and_b64 of two numbers. The loop tests at its
// start, so its exit does not have the number, and v3 ^= s27 after it is refused.
TEST(LostScalarWords, ANumberMadeInALoopBodyDoesNotReachTheExitOfItsTest) {
    const std::string why = refusal(
        {0x7e060280u, 0xbe940380u, 0xbe8e0389u, 0xbe8f0380u, 0xbf0a8314u, 0xbf840003u, 0x879ac10eu,
         0x81148114u, 0xbf82fffbu, 0x3a06061bu, 0xe0702000u, 0x80020300u, 0xbf810000u},
        0x5587000400ull);
    EXPECT_FALSE(why.empty()) << "the module reads a number of another path";
}

// Two Wave32 waves. s_and_saveexec_b32 s42 (lanes 0..24), s_cbranch_execz, and an arm that ANDs s42
// with lanes 0..8. No edge has the dword of s42; both have its mask, so exec = s42 takes that one.
// The second wave skips the arm and restores every lane.
TEST(LostScalarWords, AMaskThatBothEdgesOfAnIfHoldIsReadAsAMask) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    const std::vector<uint32_t> code = {0x7e060280u, 0x7d880099u, 0xbeaa3c6au, 0xbf880002u,
                                        0x7d880089u, 0x872a2a6au, 0xbefe032au, 0x7e060281u,
                                        0xbefe03c1u, 0xe0702000u, 0x80020300u, 0xbf810000u};
    const auto table = fixture::table();
    auto config = fixture::config();
    config.wave_size = 32;
    const auto spirv = recompile_compute(code.data(), code.size(), &table, config,
                                         {RecompileDiagnosticStage::Compute, 0x5587000500ull});
    ASSERT_FALSE(spirv.empty()) << last_terminal_reject_reason(0x5587000500ull);
    bpermute_oracle::Interpreter machine(spirv);
    machine.supplied_push_constants = config.user_sgprs;
    const auto got = machine.run(64, std::vector<uint32_t>(64, 0xdeadbeefu));
    ASSERT_TRUE(machine.error.empty()) << machine.error;
    for (uint32_t lane = 0; lane < 64; ++lane)
        EXPECT_EQ(got[lane], lane < 9 || lane >= 32 ? 1u : 0u) << "lane " << lane;
}

// The same kind of join in a loop that lanes leave one by one: s_and_saveexec_b32 s42, -1 in its body
// and again in an arm, and v3 = v3 * 16 ^ s42 behind the arm. The ballot of the mask there would miss
// the lanes that have left.
TEST(LostScalarWords, AJoinInALoopThatLanesLeaveKeepsTheLostNumber) {
    const std::string why =
        refusal({0x7e060280u, 0xbe940380u, 0xbe98037eu, 0xbeaa3cc1u, 0xbf069014u, 0xbf850001u,
                 0xbeaa3cc1u, 0x34060684u, 0x3a06062au, 0x81148114u, 0x7da20014u, 0xbf89fff7u,
                 0xbefe0318u, 0xe0702000u, 0x80020300u, 0xbf810000u},
                0x5587000600ull, 32, 32);
    EXPECT_NE(why.find("lost-scalar-word s42"), std::string::npos) << why;
}

// Two arms: one leaves a number in s[42:43], the other a compare's mask, whose dword nothing kept.
// The join reads s42 as a number, so the edge from the second arm must hand over the mask's bits.
// The loop with two ways out at the start leaves the program to the CFG dispatcher, where each arm
// is a case of its own. (The structured routes refuse such a join by name.)
TEST(LostScalarWords, AMaskAndANumberMeetWhereNobodyReadsThem) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    const auto table = fixture::table();
    auto config = fixture::config();
    config.native_subgroup_size = 64;
    uint64_t address = 0x5587000700ull;
    for (const bool mask : {false, true}) {
        const std::vector<uint32_t> code = {0x7e040280u,
                                            0x7c020100u,
                                            0xbf860001u,
                                            0x7e040281u,
                                            0x7d840100u,
                                            0xbf870001u,
                                            0xbf82fffdu,
                                            0x7e060280u,
                                            0x7d880099u,   // v3 = 0; vcc = 25 > lane
                                            mask ? 0xbe940390u : 0xbe940380u,   // s20 = 16 or 0
                                            0xbf069014u,
                                            0xbf850003u,   // if (s20 != 16)
                                            0xbeaa0387u,
                                            0xbeab0380u,
                                            0xbf820001u,   // s[42:43] = 7
                                            0xbeaa046au,   // else s[42:43] = vcc
                                            0xbf840001u,   // if (scc) skip
                                            0xbf800000u,
                                            0xbeaa0383u,   // s42 = 3
                                            0x7e06022au,
                                            0xe0702000u,
                                            0x80020300u,
                                            0xbf810000u};
        ++address;
        const auto spirv = recompile_compute(code.data(), code.size(), &table, config,
                                             {RecompileDiagnosticStage::Compute, address});
        ASSERT_FALSE(spirv.empty()) << mask << ": " << last_terminal_reject_reason(address);
        bpermute_oracle::Interpreter machine(spirv);
        machine.native_subgroup_width = 64;
        machine.supplied_push_constants = config.user_sgprs;
        const auto got = machine.run(64, std::vector<uint32_t>(64, 0xdeadbeefu));
        ASSERT_TRUE(machine.error.empty()) << machine.error;
        for (uint32_t lane = 0; lane < 64; ++lane) EXPECT_EQ(got[lane], 3u) << "lane " << lane;
    }
}
