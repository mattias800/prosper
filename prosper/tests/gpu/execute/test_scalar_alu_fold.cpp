// The scalar arithmetic the CPU front end folds, against hand-computed words (RDNA 2 ISA, 12.1).
#include "gpu/execute/scalar_alu_fold.hpp"

#include "gpu/execute/gpu_execute.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

using namespace prosper::gpu;

namespace {

struct Case {
    uint32_t opcode, a, b;
    int scc;
    uint32_t value;
    int scc_after;
};

TEST(ScalarAluFold, ResultsAndScc) {
    constexpr uint32_t kMin = 0x80000000u, kMax = 0x7fffffffu, kOnes = 0xffffffffu;
    constexpr auto cases = std::to_array<Case>({
        {0x00, kOnes, 2, 0, 1, 1},
        {0x01, 1, 2, 0, kOnes, 1},
        {0x02, kMax, 1, 0, kMin, 1},
        {0x02, kOnes, 1, 1, 0, 0},
        {0x03, kMin, 1, 0, kMax, 1},
        {0x04, kOnes, 0, 1, 0, 1},
        {0x05, 5, 5, 1, kOnes, 1},
        {0x05, 5, 4, 1, 0, 0},
        {0x05, 0, kOnes, 1, 0, 1},
        {0x06, kOnes, 1, 0, kOnes, 1},
        {0x06, 3, 3, 1, 3, 0},
        {0x07, kOnes, 1, 1, 1, 0},
        {0x08, kOnes, 1, 1, 1, 0},
        {0x09, kOnes, 1, 0, kOnes, 1},
        {0x0a, 7, 9, 1, 7, 1},
        {0x0a, 7, 9, 0, 9, 0},
        {0x0e, 0xf0, 0x0f, 1, 0, 0},
        {0x10, 0xf0, 0x0f, 0, 0xff, 1},
        {0x12, 0xff, 0x0f, 0, 0xf0, 1},
        {0x14, 0xff, 0x0f, 0, 0xf0, 1},
        {0x16, 0, 0x0f, 0, 0xfffffff0u, 1},
        {0x18, kOnes, kOnes, 1, 0, 0},
        {0x1a, 0xf0, 0x0f, 0, 0xffffff00u, 1},
        {0x1c, 0xff, 0x0f, 0, 0xffffff0fu, 1},
        {0x1e, 1, 33, 0, 2, 1},
        {0x20, kMin, 31, 0, 1, 1},
        {0x22, kMin, 31, 0, kOnes, 1},
        {0x24, 12, 12, 0, 0x00fff000u, 0},
        {0x24, 32, 3, 1, 0, 1},
        {0x26, 0x10000, 0x10000, 1, 0, 1},
        {0x27, 0xabcd, 0x00080004u, 0, 0xbc, 1},
        {0x27, 0xabcd, 0x00000004u, 1, 0, 0},
        {0x28, 0xabcd, 0x00080004u, 0, 0xffffffbcu, 1},
        {0x28, 0xabcd, 0x00080001u, 0, 0xffffffe6u, 1},
        {0x28, 0x70, 0x00040004u, 0, 7, 1},
        {0x28, kMin, 0x0020001fu, 0, 0xffffffffu, 1},
        {0x2c, 2, 5, 0, 3, 1},
        {0x2c, kMin, 0, 0, kMin, 1},
        {0x2c, kMin, 1, 0, kMax, 1},
        {0x2c, 4, 4, 1, 0, 0},
        {0x31, 0x10000000u, 1, 0, 1, 1},
        {0x2e, 3, 4, 1, 10, 0},
        {0x32, 0x11112222u, 0x33334444u, 1, 0x44442222u, 1},
        {0x33, 0x11112222u, 0x33334444u, 0, 0x33332222u, 0},
        {0x34, 0x11112222u, 0x33334444u, 0, 0x33331111u, 0},
        {0x35, kOnes, kOnes, 0, 0xfffffffeu, 0},
        {0x36, kOnes, kOnes, 1, 0, 1},
        {0x36, kMin, 2, 0, kOnes, 0},
    });
    for (const Case& c : cases) {
        const auto r = fold_sop2_b32(c.opcode, c.a, c.b, c.scc);
        if (!r) {
            ADD_FAILURE() << std::hex << c.opcode;
            continue;
        }
        EXPECT_EQ(r->value, c.value) << std::hex << c.opcode << " " << c.a << " " << c.b;
        EXPECT_EQ(r->scc, c.scc_after) << std::hex << c.opcode << " " << c.a << " " << c.b;
    }
}

TEST(ScalarAluFold, AnUnknownSccOrAnotherOperationIsNotAnswered) {
    for (const uint32_t reads_scc : {0x04u, 0x05u, 0x0au})
        EXPECT_FALSE(fold_sop2_b32(reads_scc, 1, 2, -1)) << reads_scc;
    // 64-bit logic, shifts and fields are pairs of words, not one.
    for (const uint32_t pair : {0x0bu, 0x0fu, 0x11u, 0x1fu, 0x21u, 0x23u, 0x25u, 0x29u, 0x2au})
        EXPECT_FALSE(fold_sop2_b32(pair, 1, 2, 0)) << pair;
    // An operation that leaves SCC alone keeps it unknown.
    EXPECT_EQ(fold_sop2_b32(0x24, 1, 2, -1).value_or(FoldedScalar{0, 7}).scc, -1);
}

// The address `s_load_dword s6, <pair>, 4` reads, after `middle` ran with a pointer in s[4:5].
std::optional<uint64_t> address_after(const std::vector<uint32_t>& middle, uint32_t load) {
    alignas(16) static std::array<uint64_t, 4> table{};
    const auto base = reinterpret_cast<uint64_t>(table.data());
    table.fill(base);
    const std::array<uint32_t, 2> seed{static_cast<uint32_t>(base),
                                       static_cast<uint32_t>(base >> 32u)};
    std::vector<uint32_t> code{0xf4040100u, 0xfa000000u};   // s_load_dwordx2 s[4:5], s[0:1], 0
    code.insert(code.end(), middle.begin(), middle.end());
    const auto pc = static_cast<uint32_t>(code.size());
    code.insert(code.end(), {load, 0xfa000004u, 0xbf810000u});
    std::vector<SrtUse> uses;
    resolve_dynamic_fetch(code.data(), code.size(), seed.data(), 2, 0, &uses);
    const auto use = std::ranges::find(uses, pc, &SrtUse::use_pc);
    if (use == uses.end()) return std::nullopt;
    EXPECT_EQ((use->v4[0] | uint64_t{use->v4[1] & 0xffffu} << 32u) & ~uint64_t{31},
              base & ~uint64_t{31});
    return base;
}

constexpr uint32_t kLoadThroughS4 = 0xf4000182u, kLoadThroughS8 = 0xf4000184u;

// Demon's Souls 0x404892b200 lost its launch pointer in s[72:73] to `s_ff1_i32_b32 s71`.
TEST(ScalarAluFold, AnUnknownOperationForgetsExactlyWhatItWrites) {
    EXPECT_TRUE(address_after({}, kLoadThroughS4));
    EXPECT_TRUE(address_after({0xbe831302u}, kLoadThroughS4)) << "s_ff1_i32_b32 s3, s2";
    EXPECT_FALSE(address_after({0xbe823003u}, kLoadThroughS4)) << "s_movreld_b32 s2: S[2 + M0]";
    const uint32_t copy = 0xbe880404u,
                   low = 0xbe880304u;   // s_mov_b64 s[8:9], s[4:5]; s_mov_b32 s8, s4
    EXPECT_TRUE(address_after({copy, low}, kLoadThroughS8));
    EXPECT_FALSE(address_after({copy, 0x87886a6au, low}, kLoadThroughS8))
        << "s_and_b64 s[8:9], vcc, vcc also writes s9";
}

// The Forgotten City 0x500d180000: the sampler is built from constants, one word by S_BFM_B32.
// The published sampler of the one sample in `head` + the sample, or nothing.
std::optional<std::array<uint32_t, 4>> sampler_of(const std::vector<uint32_t>& head,
                                                  uint32_t fifth_word = 0) {
    alignas(16) static std::array<uint32_t, 8> table{};
    for (uint32_t i = 0; i < 8; ++i) table[i] = 0xD1000000u + i;
    if (fifth_word) table[4] = fifth_word;
    const auto base = reinterpret_cast<uint64_t>(table.data());
    const std::array<uint32_t, 2> seed{static_cast<uint32_t>(base),
                                       static_cast<uint32_t>(base >> 32u)};
    std::vector<uint32_t> code{0xf40c0100u, 0xfa000000u};   // s_load_dwordx8 s[4:11], s[0:1], 0
    code.insert(code.end(), head.begin(), head.end());
    // image_sample_l v[1:3], v[4:6], s[4:11], s[16:19]
    code.insert(code.end(), {0xf0900708u, 0x00810104u, 0xbf810000u});
    std::vector<SrtUse> uses;
    resolve_dynamic_fetch(code.data(), code.size(), seed.data(), 2, 0, &uses);
    const auto use = std::ranges::find(uses, 0, &SrtUse::kind);
    if (use == uses.end()) ADD_FAILURE() << "the image itself is not published";
    return use != uses.end() && use->has_samp ? std::optional(use->s4) : std::nullopt;
}

constexpr uint32_t kMov64 = 0xbe9204ffu, kMov64Literal = 0x05500000u;   // s_mov_b64 s[18:19], ..
constexpr uint32_t kMovk = 0xb0100092u;   // s_movk_i32 s16, 0x92
constexpr uint32_t kBfm = 0x92118c8cu;   // s_bfm_b32 s17, 12, 12
constexpr uint32_t kSkipNext = 0xbf840001u;   // s_cbranch_scc0 +1
constexpr uint32_t kBorderEverywhere = 0x1b6u;   // CLAMP_BORDER on all three axes

TEST(ConstantSampler, WordsWrittenInTheSameBlockAreTheSampler) {
    const std::array<uint32_t, 4> built{0x92u, 0x00fff000u, 0x05500000u, 0u};
    EXPECT_EQ(sampler_of({kMov64, kMov64Literal, kMovk, kBfm}), built);
    EXPECT_EQ(sampler_of({0xbe9204c1u, kMovk, kBfm}),   // s_mov_b64 s[18:19], -1
              (std::array<uint32_t, 4>{0x92u, 0x00fff000u, ~0u, ~0u}));
    EXPECT_EQ(sampler_of({kSkipNext, 0xbf800000u, kMov64, kMov64Literal, kMovk, kBfm}), built);
}

TEST(ConstantSampler, WordsThatDependOnTheWayHereAreNot) {
    EXPECT_FALSE(sampler_of({kMov64, kMov64Literal, kMovk})) << "s17 is never written";
    EXPECT_FALSE(sampler_of({kMov64, kMov64Literal, kMovk, kBfm, kSkipNext, kBfm}))
        << "a branch and a label lie in between";
    EXPECT_FALSE(sampler_of({kMov64, kMov64Literal, kMovk, kSkipNext, kBfm}))
        << "one way skips s17";
    EXPECT_FALSE(sampler_of({kMov64, kMov64Literal, kMovk, kBfm, 0x7e220500u}))
        << "v_readfirstlane_b32 s17, v0";
    EXPECT_FALSE(sampler_of({kMov64, kMov64Literal, kMovk, kBfm, 0xbe920302u}))
        << "s_mov_b32 s18, s2";
    EXPECT_FALSE(sampler_of({0xbf840002u, kMov64, kMov64Literal, kMovk, kBfm}))
        << "one way skips s18 and s19, and joins before the rest";
    EXPECT_FALSE(sampler_of({0xbf840040u, kMov64, kMov64Literal, kMovk, kBfm}))
        << "the code behind the program's end may jump back";
    EXPECT_FALSE(sampler_of({kMov64, kMov64Literal, kMovk, kBfm, 0xf40c0301u, 0xfa000000u}))
        << "s_load_dwordx8 s[12:19], from an unknown address";
}

// GTA V ORs a quad mask into the last word, which holds nothing but the border colour.
TEST(ConstantSampler, AnUnknownBorderColourCountsOnlyWhereABorderCanShow) {
    constexpr uint32_t kUnknownLastWord = 0x7e260500u;   // v_readfirstlane_b32 s19, v0
    EXPECT_EQ(sampler_of({kMov64, kMov64Literal, kMovk, kBfm, kUnknownLastWord}),
              (std::array<uint32_t, 4>{0x92u, 0x00fff000u, 0x05500000u, 0u}));
    EXPECT_FALSE(sampler_of(
        {kMov64, kMov64Literal, 0xb0100000u | kBorderEverywhere, kBfm, kUnknownLastWord}));

    // s_load_dwordx4 s[16:19], s[0:1], 16; s_or_b32 s19, s19, s30
    const std::vector<uint32_t> loaded{0xf4080400u, 0xfa000010u, 0x87131e13u};
    EXPECT_EQ(sampler_of(loaded, 0x92u),
              (std::array<uint32_t, 4>{0x92u, 0xD1000005u, 0xD1000006u, 0u}));
    EXPECT_FALSE(sampler_of(loaded, kBorderEverywhere));
    // One axis is enough: s_movk_i32 s16, 4 << 3
    EXPECT_FALSE(sampler_of({kMov64, kMov64Literal, 0xb0100020u, kBfm, kUnknownLastWord}));
}

}   // namespace

TEST(ScalarAluFold, CompareWithAConstantReadsItsRegister) {
    constexpr uint32_t kMinusOne = ~0u;
    EXPECT_EQ(fold_s_cmpk(0x03, kMinusOne, -1), true);   // s_cmpk_eq_i32
    EXPECT_EQ(fold_s_cmpk(0x04, kMinusOne, -1), false);   // lg_i32
    EXPECT_EQ(fold_s_cmpk(0x05, 1, -1), true);   // gt_i32
    EXPECT_EQ(fold_s_cmpk(0x06, kMinusOne, -1), true);   // ge_i32
    EXPECT_EQ(fold_s_cmpk(0x07, kMinusOne, 0), true);   // lt_i32
    EXPECT_EQ(fold_s_cmpk(0x08, 1, 0), false);   // le_i32
    EXPECT_EQ(fold_s_cmpk(0x09, 0xffff, -1), true);   // eq_u32: the constant is not sign-extended
    EXPECT_EQ(fold_s_cmpk(0x0a, kMinusOne, -1), true);   // lg_u32
    EXPECT_EQ(fold_s_cmpk(0x0b, kMinusOne, 0), true);   // gt_u32
    EXPECT_EQ(fold_s_cmpk(0x0c, 0x80, 0x80), true);   // ge_u32
    EXPECT_EQ(fold_s_cmpk(0x0c, 0x7f, 0x80), false);
    EXPECT_EQ(fold_s_cmpk(0x0d, kMinusOne, 0), false);   // lt_u32
    EXPECT_EQ(fold_s_cmpk(0x0e, 0xffff, -1), true);   // le_u32
    EXPECT_FALSE(fold_s_cmpk(0x0f, 1, 1).has_value());   // s_addk_i32
    EXPECT_FALSE(fold_s_cmpk(0x02, 1, 1).has_value());   // s_cmovk_i32
}
