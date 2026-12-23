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
        const auto program = generate(seed);
        if (!worth_running(program, target)) continue;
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

    for (const char* bad : {"s_mov_b32 s20, 1\n", "== a\ns_mov_b32 s20, 1\n",
                            "== a\ntargets: compute-portable=pass\ns_mov_b32 s20, 1\n",
                            "== a\ntargets: nowhere=wrong\ns_mov_b32 s20, 1\n",
                            "== a\ntargets: compute-portable=wrong\n",
                            "== a\ntargets: compute-portable=wrong\nnot_an_op s20\n",
                            "== a\ntargets: compute-portable=wrong\nseeds: x/compute-portable\n"
                            "s_mov_b32 s20, 1\n"}) {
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
