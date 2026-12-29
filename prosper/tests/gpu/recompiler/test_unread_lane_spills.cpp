// A v_writelane_b32 spill whose lane is written again before anything reads it saves a word that
// nobody uses, so not knowing the word is no reason to refuse the shader. Silent Hill 2's pixel program
// 0x4c011cb000 leaves half of a lane mask behind that way.
#include "gpu/recompiler/rdna2_unread_lane_spills.hpp"

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_whole_lane_vgprs.hpp"
#include "shader_fuzz/target.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace {
using namespace prosper::shader_fuzz;

Program read(const std::string& text) {
    std::string error;
    auto program = parse(text.c_str(), error);
    EXPECT_TRUE(program) << error;
    return program.value_or(Program{});
}

// The unread spills, as ordinals among the v_writelane_b32 of the program.
std::vector<int> unread(const std::string& text) {
    const auto code = encode(read(text));
    if (!code) {
        ADD_FAILURE() << "not a program: " << text;
        return {};
    }
    std::vector<prosper::gpu::Rdna2Inst> ins;
    prosper::gpu::rdna2_walk(code->data(), code->size(), ins);
    const auto pcs =
        prosper::gpu::unread_lane_spills(ins, 64, prosper::gpu::find_whole_lane_vgprs(ins, 64, {}));
    std::vector<int> result;
    int ordinal = 0;
    for (const auto& in : ins)
        if (in.fmt == prosper::gpu::Rdna2Format::VOP3 && in.opcode == 0x361) {
            if (pcs.contains(in.pc)) result.push_back(ordinal);
            ++ordinal;
        }
    return result;
}

// NOLINTBEGIN(bugprone-throwing-static-initialization): short strings, in a test binary
const std::string kFirst = "v_writelane_b32 v2, s18, 5\n";
const std::string kSecond = "v_writelane_b32 v2, 41, 5\n";
const std::string kReload = "v_readlane_b32 s24, v2, 5\n";
// NOLINTEND(bugprone-throwing-static-initialization)
using Ordinals = std::vector<int>;
}   // namespace

TEST(UnreadLaneSpills, ASpillIsUnreadUntilItsLaneIsReadBeforeTheNextSpill) {
    EXPECT_EQ(unread(kFirst + kSecond + kReload), Ordinals{0});
    EXPECT_EQ(unread(kFirst + kReload + kSecond + kReload), Ordinals{});
    EXPECT_EQ(unread(kFirst + "v_writelane_b32 v2, 41, 6\n" + kReload), Ordinals{1})
        << "another lane replaces nothing, and nobody reads it";
    // The register as a whole is read, so every lane of it is.
    EXPECT_EQ(unread(kFirst + "v_mov_b32_e32 v3, v2\n" + kSecond + kReload), Ordinals{});
}

TEST(UnreadLaneSpills, EveryPathCounts) {
    const std::string test = "s_mov_b32 s20, 1\ns_cmp_eq_u32 s20, 3\ns_cbranch_scc1 L0\n";
    EXPECT_EQ(unread(kFirst + test + kSecond + "L0:\n" + kReload), Ordinals{})
        << "the branch goes past the second spill";
    EXPECT_EQ(unread(kFirst + test + "s_mov_b32 s21, 2\nL0:\n" + kSecond + kReload), Ordinals{0});
    // The reload at the top of the loop reads what the pass before spilled at its bottom.
    EXPECT_EQ(unread("s_mov_b32 s20, 0\n" + kSecond + "L0:\n" + kReload +
                     "s_add_i32 s20, s20, 1\n" + kFirst +
                     "s_cmp_lt_u32 s20, 3\ns_cbranch_scc1 L0\n"),
              Ordinals{});
}

// Portable compute keeps a lane mask without the number of its halves.
TEST(UnreadLaneSpills, HalfOfALaneMaskMayBeSpilledWhereNobodyReadsIt) {
    const std::string mask = "v_cmp_ne_u32_e64 s[18:19], 58, v0\n";
    const std::string use = "v_add_nc_u32_e32 v3, s24, v0\n";
    const Program unread_half = read(mask + kFirst + kSecond + kReload + use);
    for (Target target : kWave64Targets) {
        const Outcome dead = Harness{}.run(unread_half, target);
        EXPECT_EQ(name(dead.verdict), name(Verdict::Pass)) << name(target) << ": " << dead.detail;
    }
    const Outcome live = Harness{}.run(read(mask + kFirst + kReload + use), Target::Compute0);
    EXPECT_EQ(name(live.verdict), name(Verdict::Refused)) << live.detail;
}
