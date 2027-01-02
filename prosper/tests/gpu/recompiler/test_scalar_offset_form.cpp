// The multiple and the constant of a computed scalar offset, and every way to not know them.
#include "gpu/recompiler/scalar_offset_form.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using namespace prosper::gpu;

namespace {
// The form of a register, s4, where the last instruction reads it.
ScalarOffsetForm form(const std::vector<uint32_t>& words, int reg = 4, bool wave32 = false) {
    std::vector<Rdna2Inst> ins;
    EXPECT_EQ(rdna2_walk(words.data(), words.size(), ins), words.size());
    return scalar_offset_form(ins, ins.size() - 1, reg, wave32);
}
constexpr uint32_t sop2(uint32_t op, uint32_t dst, uint32_t a, uint32_t b) {
    return 0x80000000u | op << 23 | dst << 16 | b << 8 | a;
}
constexpr uint32_t kAdd = 2, kShift = 0x1e, kMul = 0x26, kXor = 0x12, kEnd = 0xbf810000u;
constexpr uint32_t number(uint32_t value) {
    return 128 + value;
}
constexpr ScalarOffsetForm kAny{1, 0};
}   // namespace

TEST(ScalarOffsetForm, AProductAndASum) {
    // s_mul_i32 s5, s20, 0x78 ; s_add_i32 s4, 8, s5
    EXPECT_EQ(form({sop2(kMul, 5, 20, 255), 0x78, sop2(kAdd, 4, number(8), 5), kEnd}),
              (ScalarOffsetForm{120, 8}));
    // s_mulk_i32 s4, 0x78 ; s_addk_i32 s4, -4
    EXPECT_EQ(form({0xb8040078u, 0xb784fffcu, kEnd}), (ScalarOffsetForm{120, 0xfffffffcu}));
    // (s20 + 3) << 4
    EXPECT_EQ(form({sop2(kAdd, 4, 20, number(3)), sop2(kShift, 4, 4, number(4)), kEnd}),
              (ScalarOffsetForm{16, 48}));
    // 48 * s20 + 32 * s21
    EXPECT_EQ(form({sop2(kMul, 4, 20, number(48)), sop2(kMul, 5, 21, number(32)),
                    sop2(kAdd, 4, 4, 5), kEnd}),
              (ScalarOffsetForm{16, 0}));
    EXPECT_EQ(form({0xbe840388u, kEnd}), (ScalarOffsetForm{0, 8}));   // s_mov_b32 s4, 8
}

// Resident Evil Requiem keeps the offset in VCC_HI across a compare.
// Grand Theft Auto V keeps other bits above a texture's number: (s20 << 5) & 0x1fffffe0.
TEST(ScalarOffsetForm, AMaskKeepsTheZerosBelow) {
    constexpr uint32_t kAnd = 0x0e, kLshl2Add = 0x2f;
    const auto and_of = [&](uint32_t shift, uint32_t mask) {
        return form({sop2(kShift, 4, 20, number(shift)), sop2(kAnd, 4, 4, 255), mask, kEnd});
    };
    EXPECT_EQ(and_of(5, 0x1fffffe0u), (ScalarOffsetForm{32, 0}));
    EXPECT_EQ(and_of(5, 0xffffffffu), (ScalarOffsetForm{32, 0}));
    EXPECT_EQ(and_of(2, 0xffu << 4), (ScalarOffsetForm{16, 0}));
    EXPECT_EQ(and_of(5, 0), (ScalarOffsetForm{0, 0}));
    // ((s20 << 4) + 8) & ~3: the 8 may reach any bit from 3 on.
    EXPECT_EQ(form({sop2(kShift, 4, 20, number(4)), sop2(kAdd, 4, 4, number(8)),
                    sop2(kAnd, 4, 4, 255), 0xfffffffcu, kEnd}),
              (ScalarOffsetForm{8, 0}));
    // (s20 << 2) + 48
    EXPECT_EQ(form({sop2(kLshl2Add, 4, 20, number(48)), kEnd}), (ScalarOffsetForm{4, 48}));
}

TEST(ScalarOffsetForm, ACompareLeavesVccHiInWave32) {
    constexpr uint32_t kVccLo = 106, kVccHi = 107,
                       kCompare = 0x7c041480u;   // v_cmp_eq_f32 vcc, 0, v10
    const auto product = [&](uint32_t to) {
        return form({sop2(kMul, to, 55, number(48)), kCompare, kEnd}, static_cast<int>(to), true);
    };
    EXPECT_EQ(product(kVccHi), (ScalarOffsetForm{48, 0}));
    EXPECT_EQ(product(kVccLo), kAny);
    EXPECT_EQ(form({sop2(kMul, kVccHi, 55, number(48)), kCompare, kEnd}, kVccHi, false), kAny);
}

// Onimusha keeps it in VCC_LO across a compare that names VCC_HI.
TEST(ScalarOffsetForm, ACompareIntoVccHiLeavesVccLoInWave32) {
    const auto product = [](uint32_t to, bool wave32) {
        // v_cmp_gt_f32_sdwa vcc_hi, s31, 0
        return form({sop2(kMul, to, 74, number(48)), 0x7c0900f9u, 0x8686eb1fu, kEnd},
                    static_cast<int>(to), wave32);
    };
    EXPECT_EQ(product(106, true), (ScalarOffsetForm{48, 0}));
    EXPECT_EQ(product(107, true), kAny);
    EXPECT_EQ(product(106, false), kAny);
}

TEST(ScalarOffsetForm, WhatIsNotKnownIsAnyValue) {
    const uint32_t product = sop2(kMul, 4, 20, number(48));
    EXPECT_EQ(form({kEnd}), kAny);
    EXPECT_EQ(form({product, sop2(kXor, 4, 4, number(1)), kEnd}), kAny);
    EXPECT_EQ(form({product, 0xbe840414u, kEnd}), kAny);   // s_mov_b64 s[4:5], s[20:21]
    EXPECT_EQ(form({product, 0xbe830414u, kEnd}), kAny);   // s_mov_b64 s[3:4], s[20:21]
    // The product is only made on one of the two ways: s_cbranch_scc0 over it, or over the end.
    EXPECT_EQ(form({0xbf840001u, product, kEnd}), kAny);
    EXPECT_EQ(form({product, 0xbf840001u, 0xbf800000u, kEnd}), kAny);
}

TEST(ScalarOffsetForm, ANegativeFactorStepsByItsMagnitude) {
    EXPECT_EQ(form({0xb804fffcu, kEnd}), (ScalarOffsetForm{4, 0}));   // s_mulk_i32 s4, -4
}

// SOFFSET / stride is the record, so a constant outside one record moves it to another.
TEST(ScalarOffsetForm, TheConstantIsAPlaceInOneRecord) {
    EXPECT_EQ((ScalarOffsetForm{120, 8}.constant_in(120)), 8u);
    EXPECT_EQ((ScalarOffsetForm{120, 120}.constant_in(120)), 0u);
    EXPECT_EQ((ScalarOffsetForm{120, 0u - 120u}.constant_in(120)), 0u);
    EXPECT_EQ((ScalarOffsetForm{120, 0u - 8u}.constant_in(120)), 112u);
}

TEST(ScalarOffsetForm, TheLoadsOfAProgramEachSeeTheirOwnBlock) {
    const auto load = [](uint32_t op) { return 0xf4000200u | op << 18; };   // s_load_* s8, s[0:1]
    constexpr uint32_t kOffset = 4u << 25;   // s4
    const auto multiple = [](uint32_t shift) { return sop2(kShift, 4, 20, number(shift)); };
    const std::vector<uint32_t> words{multiple(5), load(3),     kOffset,              // pc 1
                                      0xbf840001u, multiple(7),                       // scc0: pc 5
                                      load(3),     kOffset,     multiple(6), load(2),   // pc 5, 8
                                      kOffset,     load(0),     kOffset,     kEnd};     // pc 10
    std::vector<Rdna2Inst> ins;
    ASSERT_EQ(rdna2_walk(words.data(), words.size(), ins), words.size());
    const ScalarLoadOffsets offsets(ins);
    std::vector<ScalarOffsetForm> found;
    for (size_t at = 0; at < ins.size(); ++at) {
        if (ins[at].fmt != Rdna2Format::SMEM) {
            EXPECT_EQ(offsets.at(at, false), kAny) << at;
            continue;
        }
        found.push_back(offsets.at(at, false));
        EXPECT_EQ(offsets.at(at, true), found.back());
        if (ins[at].pc != 10) EXPECT_EQ(scalar_offset_form(ins, at, 4, false), found.back()) << at;
    }
    // The last one loads a single dword, which is never a descriptor.
    EXPECT_EQ(found, (std::vector<ScalarOffsetForm>{{32, 0}, kAny, {64, 0}, kAny}));
}
