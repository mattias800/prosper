// A fixed range of random programs through the recompiler, against the reference model
// (tools/shader_fuzz). It fails for a wrong value that known_failures.txt does not list, and for a
// listed one that is gone: remove its entry then.
#include "shader_fuzz/generate.hpp"
#include "shader_fuzz/known.hpp"
#include "shader_fuzz/shrink.hpp"
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace prosper::shader_fuzz;

constexpr uint32_t kSeeds = 160;   // seeds 1..kSeeds, on every target

const std::vector<Known>& known_failures() {
    static const auto list = [] {
        std::ifstream in(PROSPER_SHADER_FUZZ_KNOWN, std::ios::binary);
        std::vector<Known> out;
        std::string error = "the list cannot be opened";
        const bool good =
            in && read_known(std::string(std::istreambuf_iterator<char>(in), {}), out, error);
        EXPECT_TRUE(good) << error;
        return out;
    }();
    return list;
}

Words replace_opcode(Words module, uint32_t from, uint32_t to) {
    for (size_t at = 5; at < module.size(); at += std::max(module[at] >> 16, 1u))
        if ((module[at] & 0xffffu) == from) module[at] = (module[at] & 0xffff0000u) | to;
    return module;
}

struct Planted {
    const char* name;
    uint32_t from, to;             // SPIR-V opcodes with the same operands
    std::vector<Target> targets;   // where the recompiler emits `from`
    size_t size;                   // the shrunk program is not longer than this
};
class ShaderFuzzPlanted : public testing::TestWithParam<Planted> {};
}   // namespace

class ShaderFuzzRange : public testing::TestWithParam<Target> {};

TEST_P(ShaderFuzzRange, OnlyTheKnownSeedsFail) {
    const auto target = GetParam();
    std::map<uint32_t, std::string> listed;
    for (const auto& entry : known_failures())
        for (const auto& [seed, where] : entry.seeds)
            if (where == target) listed[seed] = entry.name;
    const Harness harness;
    std::map<Verdict, unsigned> verdicts;
    for (uint32_t seed = 1; seed <= kSeeds; ++seed) {
        const auto program = for_target(generate(seed), target);
        if (!fits(program, target)) continue;
        const auto outcome = harness.run(program, target);
        ++verdicts[outcome.verdict];
        const auto entry = listed.find(seed);
        if (entry != listed.end()) {
            EXPECT_TRUE(is_failure(outcome.verdict))
                << "seed " << seed << " no longer shows " << entry->second << " ("
                << name(outcome.verdict) << "): take it out of known_failures.txt";
        } else if (is_failure(outcome.verdict) &&
                   known_name(known_failures(), program, target, outcome).empty()) {
            const auto small = shrink(program, harness, target, outcome.verdict);
            ADD_FAILURE() << "seed " << seed << " " << name(outcome.verdict) << ": "
                          << harness.run(small, target).detail << "\n"
                          << to_text(small);
        }
    }
    EXPECT_EQ(verdicts[Verdict::CannotRun], 0u) << "the SPIR-V interpreter lacks an instruction";
    // A range that is refused, or has no answer, tests nothing.
    EXPECT_GE(verdicts[Verdict::Pass], kSeeds / 4);
    RecordProperty("passed", static_cast<int>(verdicts[Verdict::Pass]));
    RecordProperty("refused", static_cast<int>(verdicts[Verdict::Refused]));
}

INSTANTIATE_TEST_SUITE_P(Targets, ShaderFuzzRange, testing::ValuesIn(kTargets),
                         [](const auto& each) {
                             std::string text(name(each.param));
                             std::erase(text, '-');
                             return text;
                         });

// Lanes that left the inner loop wait for the rest of it before the next round of the outer one. An
// evaluator that let them run ahead put lane 33 into the masks of the wrong round (the GPU did not).
TEST(ShaderFuzzEvaluator, LanesThatLeftALoopWaitForTheOthers) {
    constexpr std::string_view text = R"(v_mov_b32_e32 v3, 0
v_and_b32_e32 v9, 3, v0
L0:
v_readfirstlane_b32 s23, v9
v_cmp_eq_u32_e32 vcc, s23, v9
s_and_saveexec_b64 s[42:43], vcc
s_mov_b32 s31, 0
s_mov_b64 s[44:45], exec
L1:
v_cmp_eq_u32_e32 vcc, 33, v0
v_xor_b32_e32 v3, vcc_hi, v3
s_add_i32 s31, s31, 27
v_cmpx_lt_u32_e32 s31, v0
s_cbranch_execnz L1
s_mov_b64 exec, s[44:45]
s_andn2_b64 exec, s[42:43], exec
s_cbranch_execnz L0
)";
    std::string error;
    const auto program = parse(text, error);
    ASSERT_TRUE(program) << error;
    const auto outcome = Harness{}.run(program.value_or(Program{}), Target::Compute64);
    EXPECT_EQ(name(outcome.verdict), "pass") << outcome.detail;
}

Outcome outcome_of(std::string_view text, Target target) {
    std::string error;
    const auto program = parse(text, error);
    EXPECT_TRUE(program) << error;
    return Harness{}.run(program.value_or(Program{}), target);
}

// VCC_HI written alone filed the whole mask under s107, where the next comparison left it.
TEST(ShaderFuzzFound, AComparisonReplacesAVccWhoseHalfWasWritten) {
    const auto outcome = outcome_of(R"(v_mov_b32_e32 v3, 0
s_mov_b32 s20, 37
v_cmp_lt_u32_e32 vcc, 33, v0
s_and_b32 vcc_hi, 0, s20
s_mov_b64 s[16:17], vcc
v_cmp_le_u32_e32 vcc, 24, v0
v_xor_b32_e32 v3, vcc_hi, v3
)",
                                    Target::Ballot64);
    EXPECT_EQ(name(outcome.verdict), "pass") << outcome.detail;
}

// Lane 21 is out of the loop, or never in it, when the loop writes its word; the lane reads it after.
TEST(ShaderFuzzFound, ALoopWritesTheWordOfALaneThatLeftIt) {
    const auto outcome = outcome_of(R"(v_mov_b32_e32 v3, 0
v_mov_b32_e32 v2, 37
s_mov_b32 s20, 28
v_cmp_le_u32_e64 s[18:19], 22, v0
s_and_saveexec_b64 s[40:41], s[18:19]
s_mov_b32 s30, 0
L2:
v_cmpx_lt_u32_e32 s30, v0
s_cbranch_execz L3
v_writelane_b32 v2, s20, 21
s_add_i32 s30, s30, 25
s_branch L2
L3:
s_andn2_b64 exec, s[40:41], exec
v_xor_b32_e32 v3, v2, v3
)",
                                    Target::Compute64);
    EXPECT_EQ(name(outcome.verdict), "pass") << outcome.detail;
}

// Seed 946607364. The lane number is a scalar the loop computes; lane 0 leaves after one round and
// the later rounds write its word.
TEST(ShaderFuzzFound, ALoopWritesTheWordOfALaneItComputes) {
    const auto outcome = outcome_of(R"(v_mov_b32_e32 v3, 0
v_mov_b32_e32 v2, 19
s_mov_b32 s23, 6
v_readfirstlane_b32 s21, v0
s_mov_b32 s30, 0
L0:
v_cmpx_le_u32_e32 s30, v0
s_cbranch_execz L1
s_add_u32 s22, 0, s23
s_addc_u32 s23, 0, s21
v_writelane_b32 v2, s22, s22
s_add_i32 s30, s30, 35
s_branch L0
L1:
s_mov_b64 exec, 1
v_xor_b32_e32 v3, v2, v3
)",
                                    Target::Compute64);
    EXPECT_NE(name(outcome.verdict), "wrong") << outcome.detail;
}

TEST(ShaderFuzzKnown, EveryListedProgramStillFailsTheWayTheListSays) {
    std::set<std::string> names;
    for (const auto& entry : known_failures()) {
        EXPECT_TRUE(names.insert(entry.name).second) << entry.name << " is listed twice";
        for (const auto target : kTargets) {
            const auto outcome = Harness{}.run(entry.program, target);
            const auto want = entry.verdicts.find(target);
            if (want == entry.verdicts.end())
                EXPECT_FALSE(is_failure(outcome.verdict))
                    << entry.name << " now fails on " << name(target) << ": " << outcome.detail;
            else
                EXPECT_EQ(name(outcome.verdict), name(want->second))
                    << entry.name << " on " << name(target)
                    << ": take the target (or the entry) out of known_failures.txt if this is a "
                       "fix";
        }
    }
}

TEST(ShaderFuzzKnown, TheListIsReadExactlyOrNotAtAll) {
    std::vector<Known> list;
    std::string error;
    ASSERT_TRUE(read_known("# note\n== one\ntargets: compute-portable=wrong pixel-native64=broken\n"
                           "seeds: 7/compute-portable\nevery: some detail\ns_mov_b32 s20, 1\n"
                           "== two\ntargets: compute-native64=wrong\nv_mov_b32_e32 v3, v0\n",
                           list, error))
        << error;
    ASSERT_EQ(list.size(), 2u);
    EXPECT_EQ(list[0].name, "one");
    EXPECT_EQ(list[0].verdicts.at(Target::Compute0), Verdict::Wrong);
    EXPECT_EQ(list[0].verdicts.at(Target::Pixel64), Verdict::Broken);
    EXPECT_FALSE(list[0].verdicts.contains(Target::Compute64));
    ASSERT_EQ(list[0].seeds.size(), 1u);
    EXPECT_EQ(list[0].seeds[0], (std::pair{7u, Target::Compute0}));
    EXPECT_EQ(list[0].every, "some detail");

    // Another program is known only by its detail, and only on a listed target.
    Outcome outcome;
    outcome.verdict = Verdict::Wrong;
    const auto other = list[1].program;
    EXPECT_EQ(known_name(list, other, Target::Compute0, outcome), "");
    EXPECT_EQ(known_name(list, other, Target::Compute64, outcome), "two");
    outcome.detail = "some detail";
    EXPECT_EQ(known_name(list, other, Target::Compute0, outcome), "one");

    for (const char* bad :
         {"s_mov_b32 s20, 1\n", "== a\ns_mov_b32 s20, 1\n",
          "== a\ntargets: compute-portable=pass\ns_mov_b32 s20, 1\n",
          "== a\ntargets: nowhere=wrong\ns_mov_b32 s20, 1\n",
          "== a\ntargets: compute-portable=wrong\n",
          "== a\ntargets: compute-portable=wrong\nnot_an_op s20\n",
          "== a\ntargets: compute-portable=wrong\nseeds: x/compute-portable\ns_mov_b32 m0, 1\n"}) {
        std::vector<Known> none;
        EXPECT_FALSE(read_known(bad, none, error)) << bad;
    }
}

TEST_P(ShaderFuzzPlanted, IsCaughtAndShrunk) {
    const Harness sound;
    Harness broken;
    broken.compile = [](const Words& code, Target target, std::string& reason) {
        return replace_opcode(recompile(code, target, reason), GetParam().from, GetParam().to);
    };
    for (const auto target : GetParam().targets) {
        bool caught = false;
        for (uint32_t seed = 1; seed <= 60 && !caught; ++seed) {
            const auto program = generate(seed);
            if (sound.run(program, target).verdict != Verdict::Pass) continue;
            if (broken.run(program, target).verdict != Verdict::Wrong) continue;
            caught = true;
            const auto small = shrink(program, broken, target, Verdict::Wrong);
            EXPECT_LE(small.size(), GetParam().size) << to_text(small);
            EXPECT_EQ(broken.run(small, target).verdict, Verdict::Wrong);
            EXPECT_EQ(sound.run(small, target).verdict, Verdict::Pass) << to_text(small);
        }
        EXPECT_TRUE(caught) << name(target);
    }
}

// One error of a single lane's arithmetic, and one of the wave: "any lane" becomes "every lane".
// The second needs a loop that lanes leave one after the other, which is eight lines at least.
INSTANTIATE_TEST_SUITE_P(
    Errors, ShaderFuzzPlanted,
    testing::Values(Planted{"XorBecomesOr", 198, 197, {kTargets.begin(), kTargets.end()}, 6},
                    Planted{"AnyBecomesAll", 335, 334, {Target::Compute64, Target::Pixel64}, 12}),
    [](const auto& each) { return std::string(each.param.name); });
