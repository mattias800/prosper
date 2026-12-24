// The multiple and the constant of a computed scalar offset, and every way to not know them.
#include "gpu/recompiler/scalar_offset_form.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using namespace prosper::gpu;

namespace {
// The form of s4 where the last instruction reads it.
ScalarOffsetForm form(const std::vector<uint32_t>& words) {
    std::vector<Rdna2Inst> ins;
    EXPECT_EQ(rdna2_walk(words.data(), words.size(), ins), words.size());
    return scalar_offset_form(ins, ins.size() - 1, 4);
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
