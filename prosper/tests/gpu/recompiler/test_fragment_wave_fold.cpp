// The guest's WaveActiveMin reads lanes 31 and 63 of a fold over every lane. In a wave the draw does
// not fill, prosper has no such lanes: the fold's two reads become a minimum over the lanes that are
// on (fragment_wave_fold.hpp).
#include "fixtures/fragment_wave_fold.hpp"
#include "fixtures/native_fragment_lane_values.hpp"
#include "fixtures/native_fragment_readfirst.hpp"
#include "fixtures/native_pixel_parameter.hpp"
#include "gpu/recompiler/fragment_wave_fold.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_whole_lane_vgprs.hpp"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fixture = prosper::test::fragment_wave_fold;
namespace input = prosper::test::native_pixel_parameter;
using fixture::Words;
using prosper::gpu::rewrite_wave_folds;

bool rewritten(const Words& code, uint32_t wave_size = 64) {
    return !rewrite_wave_folds(code.data(), code.size(), wave_size).pcs.empty();
}

Words with(size_t at, uint32_t word) {
    Words code = fixture::program();
    code.at(at) = word;
    return code;
}

Words inserted(size_t at, const Words& words) {
    Words code = fixture::program();
    code.insert(code.begin() + static_cast<ptrdiff_t>(at), words.begin(), words.end());
    return code;
}

auto compile(const Words& code) {
    return input::compile(code, prosper::test::native_fragment_readfirst::mapping());
}

TEST(FragmentWaveFold, TheReadsBecomeAReadUnderTheMask) {
    const Words code = fixture::program();
    const auto result = rewrite_wave_folds(code.data(), code.size(), 64);
    Words expected = code;
    expected[fixture::kReadlane] = 0xbefe0404u;   // s_mov_b64 exec, s[4:5]
    expected[fixture::kReadlane + 1] = 0x7e100501u;   // v_readfirstlane_b32 s8, v1
    expected[fixture::kReadlane + 2] = 0xbefe0406u;   // s_mov_b64 exec, s[6:7]
    expected[fixture::kReadlane + 3] = 0xbf800000u;
    expected[fixture::kMin] = 0x83880808u;   // s_min_u32 s8, s8, s8
    EXPECT_EQ(result.code, expected);
    EXPECT_EQ(result.pcs.size(), 1u);
    EXPECT_EQ(result.pcs.at(fixture::kReadlane + 1), prosper::gpu::WaveFoldOp::Min);
}

TEST(FragmentWaveFold, OnlyTheWholeFoldIsOne) {
    ASSERT_TRUE(rewritten(fixture::program()));
    // The wait states a compiler puts between them do not count.
    EXPECT_TRUE(rewritten(inserted(fixture::kFold, {0xbf8cffffu})));
    const std::pair<const char*, Words> others[] = {
        {"another step", with(fixture::kFirstMin + 1, 0xff011302u)},
        {"another opcode", with(fixture::kMin, 0x84080908u)},   // s_max_i32
        {"another lane", with(fixture::kReadlane + 1, 0x00013d02u)},   // lane 30
        {"another vector's lane", with(fixture::kReadlane + 1, 0x00013f03u)},
        {"another EXEC restored", with(fixture::kRestore, 0xbefe0408u)},
        {"another value folded", with(fixture::kFold + 2, 0x001202c0u)},   // none: 0
        {"a min of other words", with(fixture::kMin, 0x83880a08u)},
        {"a result over the saved mask", with(fixture::kMin, 0x83860908u)},
        {"a use of the fold's inside",
         inserted(fixture::kRestore, {0x7e0e0302u})},   // v_mov_b32 v7, v2
    };
    for (const auto& [what, code] : others) EXPECT_FALSE(rewritten(code)) << what;
}

TEST(FragmentWaveFold, TheMaskHasToBeWithinExec) {
    EXPECT_FALSE(rewritten(with(fixture::kMaskWrite, 0xbe84046au)));   // s_mov_b64 s[4:5], vcc
    EXPECT_FALSE(rewritten(with(fixture::kMaskWrite, 0x8784086au)));   // vcc & s[8:9]
    // EXEC changes between the mask and the fold.
    EXPECT_FALSE(rewritten(inserted(fixture::kFold, {0xbefe046au})));
    // s_cbranch_scc1 from the start to the fold, past the mask.
    EXPECT_FALSE(rewritten(inserted(0, {0xbf850004u})));
    EXPECT_TRUE(rewritten(inserted(0, {0xbf850002u}))) << "to before the mask is written";
}

TEST(FragmentWaveFold, WhatTheFoldAlsoLeavesBehindMustNotBeRead) {
    EXPECT_FALSE(rewritten(inserted(fixture::kMin + 1, {0x7e0e0209u})));   // v_mov_b32 v7, s9
    EXPECT_FALSE(rewritten(inserted(fixture::kMin + 1, {0x85070808u})));   // s_cselect_b32 on SCC
    EXPECT_TRUE(rewritten(inserted(fixture::kMin + 1, {0xbe890380u, 0x7e0e0209u})))
        << "s9 written again first";
}

// Lanes 31 and 63 hold what the fold needs in a full wave; helper lanes are not in EXEC.
TEST(FragmentWaveFold, TheLeastValueOfTheLanesUnderTheMask) {
    std::vector<float> x(64);
    for (size_t lane = 0; lane < 64; ++lane) x[lane] = static_cast<float>(63 - lane) + 0.5f;
    std::vector<bool> helpers(64);
    helpers[63 - 20] = helpers[63 - 21] = true;
    const auto result = compile(fixture::program(20));
    ASSERT_FALSE(result.module.empty()) << result.reason;
    EXPECT_EQ(prosper::gpu::arbitrary_placeholder_reads(result.module).total(), 0u);
    for (const bool with_helpers : {false, true}) {
        const float least = with_helpers ? 22.0f : 20.0f;
        const auto bits = std::bit_cast<uint32_t>(least / 8.0f);
        const auto pixels = prosper::test::native_fragment_lane_values(
            result.module, x, with_helpers ? helpers : std::vector<bool>{});
        for (size_t lane = 0; lane < 64; ++lane)
            if (!with_helpers || !helpers[lane])
                EXPECT_EQ(pixels[lane], (std::array<uint32_t, 4>{bits, bits, bits, 0x3f800000u}));
    }
}

// The pixels of lanes that are off: helpers, in the last lanes, which the guest's fold reads.
std::array<uint32_t, 4> colour_without(const Words& code, std::initializer_list<size_t> off,
                                       bool is_wave32 = false) {
    const size_t lanes = is_wave32 ? 32 : 64;
    std::vector<float> x(lanes);
    for (size_t lane = 0; lane < lanes; ++lane)
        x[lane] = static_cast<float>(lanes - 1 - lane) + 0.5f;
    std::vector<bool> helpers(lanes);
    for (const size_t lane : off) helpers[lane] = true;
    const auto result =
        input::compile(code, prosper::test::native_fragment_readfirst::mapping(), is_wave32);
    EXPECT_FALSE(result.module.empty()) << result.reason;
    if (result.module.empty()) return {};
    const auto pixels = prosper::test::native_fragment_lane_values(result.module, x, helpers);
    const size_t first = off.size() && *off.begin() == 0 ? off.size() : 0;
    for (size_t lane = first; lane < lanes; ++lane)
        if (!helpers[lane]) EXPECT_EQ(pixels[lane], pixels[first]) << lane;
    return pixels[first];
}
std::array<uint32_t, 4> colour(float folded) {
    const auto bits = std::bit_cast<uint32_t>(folded / 8.0f);
    return {bits, bits, bits, 0x3f800000u};
}

TEST(FragmentWaveFold, TheLeastValueOfTheLanesThatAreOn) {
    const Words code = fixture::over_exec();
    EXPECT_TRUE(rewritten(code));
    Words elsewhere = code;
    elsewhere[fixture::kRestore] = 0xbefe0406u;   // EXEC from s[6:7]
    EXPECT_FALSE(rewritten(elsewhere));
    Words jump = code;
    jump.insert(jump.begin(), 0xbf850005u);   // s_cbranch_scc1 into the fold
    EXPECT_FALSE(rewritten(jump));
    EXPECT_EQ(colour_without(code, {62, 63}), colour(2));
}

TEST(FragmentWaveFold, TheBitsOfTheLanes) {
    EXPECT_TRUE(rewritten(fixture::bits_or()));
    Words mixed = fixture::bits_or();
    mixed[fixture::kMin] = 0x83880908u;   // s_min_u32
    EXPECT_FALSE(rewritten(mixed));
    // SCC says whether any bit is set, before and after.
    Words tested = fixture::bits_or();
    tested.insert(tested.begin() + fixture::kMin + 1, 0x85078081u);   // s_cselect_b32 s7, 1, 0
    EXPECT_TRUE(rewritten(tested));
    EXPECT_EQ(colour_without(fixture::bits_or(0, 0x36020c84u), {}),   // v_and_b32 v1, 4, v6
              colour(4));
    EXPECT_EQ(colour_without(fixture::bits_or(61), {0, 1}), colour(61));
}

TEST(FragmentWaveFold, TheSwappedRowsMayTakeTheSourcesRegister) {
    Words code = fixture::bits_or(61);
    code[fixture::kSwap] = 0xd7781001u;   // v_permlanex16_b32 v1, v2, -1, -1
    code[fixture::kSwap + 2] = 0x38040302u;   // v_or_b32 v2, v2, v1
    EXPECT_TRUE(rewritten(code));
    EXPECT_EQ(colour_without(code, {0, 1}), colour(61));
    for (const uint32_t reader : {0x7e0e0301u, 0x7e0e0302u}) {   // v_mov_b32 v7, v1 or v2
        Words read_later = code;
        read_later.insert(read_later.begin() + fixture::kMin + 1, reader);
        EXPECT_FALSE(rewritten(read_later));
        // Written again first, or past the end.
        read_later.insert(read_later.begin() + fixture::kMin + 1,
                          0x7e000280u | (reader & 3u) << 17);   // v_mov_b32 v1 or v2, 0
        EXPECT_TRUE(rewritten(read_later));
        // s_cbranch_scc0 over that write.
        read_later.insert(read_later.begin() + fixture::kMin + 1, 0xbf840001u);
        EXPECT_FALSE(rewritten(read_later));
    }
}

TEST(FragmentWaveFold, AStoreOrExportOfTheSourceKeepsTheSwap) {
    Words code = fixture::bits_or(61);
    code[fixture::kSwap] = 0xd7781001u;
    code[fixture::kSwap + 2] = 0x38040302u;
    ASSERT_TRUE(rewritten(code));
    for (const Words& sends : {Words{0xe0702000u, 0x80000100u},   // buffer_store_dword v1, v0 idxen
                               Words{0xe0702000u, 0x80000002u},   // the folded word is its index
                               Words{0xf8000001u, 0x00000001u}}) {   // exp mrt0 v1, off, off, off
        Words sent = code;
        sent.insert(sent.begin() + fixture::kMin + 1, sends.begin(), sends.end());
        EXPECT_FALSE(rewritten(sent)) << std::hex << sends[0] << ' ' << sends[1];
    }
    Words between = code;   // v_mov_b32 v7, v2 before the lanes are read
    between.insert(between.begin() + fixture::kReadlane, 0x7e0e0302u);
    EXPECT_FALSE(rewritten(between));
}

TEST(FragmentWaveFold, AWaveOf32WithOtherWorkInBetween) {
    const Words code = fixture::wave32();
    EXPECT_TRUE(rewritten(code, 32));
    EXPECT_FALSE(rewritten(code, 64));
    EXPECT_EQ(colour_without(code, {31}, true), colour(1));
    EXPECT_EQ(colour_without(fixture::wave32(7), {}, true), colour(7));
    const auto with_at = [&](size_t at, uint32_t word) {
        Words other = code;
        other.at(at) = word;
        return other;
    };
    EXPECT_FALSE(rewritten(with_at(17, 0x7e020280u), 32)) << "v1 written before the reads";
    EXPECT_FALSE(rewritten(with_at(17, 0xbe840380u), 32)) << "s4, the mask";
    EXPECT_FALSE(rewritten(with_at(17, 0xbeea0380u), 32)) << "vcc_lo, the saved EXEC";
    EXPECT_FALSE(rewritten(with_at(17, 0xbefe0380u), 32)) << "EXEC";
    EXPECT_FALSE(rewritten(with_at(22, 0xbe850380u), 32)) << "s5 before the join";
    EXPECT_FALSE(rewritten(with_at(22, 0x7e120205u), 32)) << "s5 read before the join";
    EXPECT_FALSE(rewritten(with_at(4, 0xbe840380u), 32)) << "another mask";
    // v_cmp_le_u32_e64 s4, 0, v6: a compare gives no lane that is off.
    Words compared = code;
    compared[3] = 0xd4c30004u;
    compared[4] = 0x00020c80u;
    EXPECT_TRUE(rewritten(compared, 32));
}

// v10 holds a spilled scalar and is an ordinary register again under a narrower EXEC. The lanes that
// leaves out keep what they had: the scalar in lane 0 and what nobody loaded in the rest. Where the
// module does not hold the register whole, whoever reads one of them is refused.
TEST(FragmentSpillRegister, IsAnOrdinaryWordAgainWhereItWasWritten) {
    const auto program = [](bool restore) {
        Words code{
            0x7e0c0301u,   // v_mov_b32 v6, v1, which nothing loads
            0x7d840c81u,   // v_cmp_eq_u32 vcc, 1, v6: needs the placeholder retry
            0xbe820387u,   // s_mov_b32 s2, 7
            0xd761000au, 0x00010002u,   // v_writelane_b32 v10, s2, 0
            0x7c0200f4u,   // v_cmp_lt_f32 vcc, 2.0, v0
            0xbe84246au,   // s_and_saveexec_b64 s[4:5], vcc
            0x7e140300u,   // v_mov_b32 v10, v0
        };
        if (restore) code.push_back(0xbefe0404u);   // s_mov_b64 exec, s[4:5]
        const Words rest{
            0x7c0214ffu, 0x40400000u,   // v_cmp_lt_f32 vcc, 3.0, v10
            0xbefe0404u,   // s_mov_b64 exec, s[4:5]
            0x02080080u,   // v_cndmask_b32 v4, 0, v0, vcc
            0x7e0a02f2u,   // v_mov_b32 v5, 1.0
            0xf800180fu, 0x05040404u, 0xbf810000u,
        };
        code.insert(code.end(), rest.begin(), rest.end());
        return code;
    };
    const auto inside = compile(program(false));
    EXPECT_FALSE(inside.module.empty()) << inside.reason;
    const auto whole = compile(program(true));
    ASSERT_FALSE(whole.module.empty()) << whole.reason;
    std::vector<float> x(64);
    for (size_t lane = 0; lane < 64; ++lane) x[lane] = static_cast<float>(lane) / 8.0f;
    const auto pixels = prosper::test::native_fragment_lane_values(whole.module, x, {});
    for (size_t lane = 0; lane < 64; ++lane)   // 7 as a float is below 3 too
        EXPECT_EQ(pixels[lane][0], std::bit_cast<uint32_t>(x[lane] > 3.0f ? x[lane] : 0.0f))
            << lane;
    const prosper::gpu::WholeLaneWithholdForTest lost;
    const auto outside = compile(program(true));
    EXPECT_TRUE(outside.module.empty());
    EXPECT_NE(outside.reason.find("hard-placeholder-read pc=9 "), std::string::npos)
        << outside.reason;
    EXPECT_NE(outside.reason.find("origin=lost-definition word=v10 at=3"), std::string::npos)
        << outside.reason;
}

// The same with a V_READLANE_B32 of the lane that kept the scalar: only the slot had it.
TEST(FragmentSpillRegister, ALaneReadAfterAnOrdinaryWriteIsRefused) {
    const auto program = [](bool overwrite, bool placeholder, Words after = {}) {
        Words code;
        if (placeholder) code = {0x7e0c0301u, 0x7d840c81u};   // reads v1, which nothing loads
        const Words spill{
            0xbe820387u,   // s_mov_b32 s2, 7
            0x7e140300u,   // v_mov_b32 v10, v0
            0xd761000au, 0x00010602u,   // v_writelane_b32 v10, s2, 3
            0x7c0200f4u,   // v_cmp_lt_f32 vcc, 2.0, v0
            0xbe84246au,   // s_and_saveexec_b64 s[4:5], vcc
        };
        const Words rest{
            0xd7600008u, 0x0001070au,   // v_readlane_b32 s8, v10, 3
            0x7e080208u,   // v_mov_b32 v4, s8
            0x7e0a02f2u,   // v_mov_b32 v5, 1.0
            0xf800180fu, 0x05040404u, 0xbf810000u,
        };
        code.insert(code.end(), spill.begin(), spill.end());
        code.push_back(overwrite ? 0x7e140300u : 0xbf800000u);   // v_mov_b32 v10, v0, or nothing
        code.push_back(0xbefe0404u);   // s_mov_b64 exec, s[4:5]
        code.insert(code.end(), after.begin(), after.end());
        code.insert(code.end(), rest.begin(), rest.end());
        return code;
    };
    for (const bool placeholder : {false, true}) {
        const auto kept = compile(program(false, placeholder));
        EXPECT_FALSE(kept.module.empty()) << kept.reason;
        const auto lost = compile(program(true, placeholder));
        EXPECT_TRUE(lost.module.empty()) << placeholder;
        EXPECT_NE(lost.reason.find("lane-read-of-overwritten-spill"), std::string::npos)
            << lost.reason;
        const auto replaced = compile(program(true, placeholder, {0x7e140300u}));
        EXPECT_FALSE(replaced.module.empty()) << "every lane written again: " << replaced.reason;
    }
    // Lost on one way only: s_cbranch_scc1 around the narrowed write.
    Words branch = program(true, false);
    ASSERT_EQ(branch[6], 0x7e140300u);
    branch.insert(branch.begin() + 6, {0xbf038002u, 0xbf850001u});   // s_cmp_eq_i32 s2, 0
    const auto one_way = compile(branch);
    EXPECT_TRUE(one_way.module.empty());
}

}   // namespace
