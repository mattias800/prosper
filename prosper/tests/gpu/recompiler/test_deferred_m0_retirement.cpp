// #5497: deferred M0 retirement must authenticate literals and every legacy M0 read.
#include "gpu/recompiler/rdna2_cfg_m0_retirement.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include <gtest/gtest.h>
#include <cstdint>
#include <initializer_list>
#include <utility>
#include <vector>
namespace {
using namespace prosper::gpu;
std::vector<Rdna2Inst> instructions(std::initializer_list<uint32_t> words) {
    const std::vector<uint32_t> code(words);
    std::vector<Rdna2Inst> result;
    EXPECT_EQ(rdna2_walk(code.data(), code.size(), result), code.size());
    return result;
}
}   // namespace
TEST(DeferredM0Prefix, APlainScalarLoadCanPrecedeTheIndependentOverwrite) {
    const auto ins = instructions({0xf4080406u, 0xfa0000a0u, 0xbefc0380u});
    ASSERT_EQ(ins.size(), 2u);
    ASSERT_EQ(ins.front().fmt, Rdna2Format::SMEM);
    ASSERT_EQ(ins.front().opcode, 0x02u);
    EXPECT_TRUE(deferred_waterfall_m0_retirement(ins, 0, 3));
}
TEST(DeferredM0Prefix, AStoreCannotHideAnImplicitSdataReadAcrossM0) {
    const auto ins = instructions({0xf4441ec6u, 0xfa0000a0u, 0xbefc0380u});
    ASSERT_EQ(ins.size(), 2u);
    ASSERT_EQ(ins.front().fmt, Rdna2Format::SMEM);
    ASSERT_EQ(ins.front().opcode, 0x11u);
    ASSERT_EQ(ins.front().dst.value, 123);
    EXPECT_FALSE(deferred_waterfall_m0_retirement(ins, 0, 3));
}

TEST(DeferredM0Prefix, LiteralMadmkAndLiteralOverwriteReadBackExactly) {
    const auto ins = instructions({0x40500904u, 0x40000000u, 0xbefc03ffu, 0x12345678u});
    ASSERT_EQ(ins.size(), 2u);
    ASSERT_TRUE(ins[0].has_literal);
    ASSERT_EQ(ins[0].literal, 0x40000000u);
    ASSERT_TRUE(ins[1].has_literal);
    EXPECT_TRUE(deferred_waterfall_m0_retirement(ins, 0, 3));
    const auto wide = instructions({0xd5410006u, 0x1bc8c8ffu, 0xc0400000u, 0xbefc0380u});
    ASSERT_EQ(wide.size(), 2u);
    ASSERT_EQ(wide[0].len_dwords, 3u);
    ASSERT_TRUE(wide[0].has_literal);
    EXPECT_TRUE(deferred_waterfall_m0_retirement(wide, 0, 3));
}
TEST(DeferredM0Prefix, ParsedOperandsAndLiteralMetadataMustMatchTheEncoding) {
    const auto original = instructions({0x40500904u, 0x40000000u, 0xbefc0380u});
    ASSERT_TRUE(deferred_waterfall_m0_retirement(original, 0, 3));
    for (int mutation = 0; mutation < 5; ++mutation) {
        auto ins = original;
        switch (mutation) {
            case 0: ins[0].src[0].value = 124; break;
            case 1: ins[0].opcode = 0x21; break;
            case 2: ins[0].has_literal = false; break;
            case 3: ins[0].len_dwords = 1; break;
            case 4: ins[1].dst.value = 123; break;
        }
        EXPECT_FALSE(deferred_waterfall_m0_retirement(ins, 0, 3)) << mutation;
    }
}
TEST(DeferredM0Prefix, ScalarPairAndLoadAddressCannotHideM0Reads) {
    for (const auto words : {std::initializer_list<uint32_t>{0xbe82047bu, 0xbefc0380u},
                             {0xf408043eu, 0xfa0000a0u, 0xbefc0380u}}) {
        const auto ins = instructions(words);
        EXPECT_FALSE(deferred_waterfall_m0_retirement(ins, 0, 3));
    }
}
TEST(DeferredM0Prefix, AWriteToM0BeforeTheIndependentKillIsObservable) {
    const auto ins = instructions({0x807c8180u, 0xbefc0380u}); // s_add_u32 M0, 0, 1
    ASSERT_EQ(ins.front().fmt, Rdna2Format::SOP2);
    ASSERT_EQ(ins.front().opcode, 0u);
    ASSERT_EQ(ins.front().dst.value, 124);
    EXPECT_FALSE(deferred_waterfall_m0_retirement(ins, 0, 3));
}
TEST(DeferredM0Prefix, DiscontinuousOrSyntheticInstructionsCannotRetireM0) {
    const auto original = instructions({0xbf800000u, 0xbefc0380u});
    ASSERT_TRUE(deferred_waterfall_m0_retirement(original, 0, 3));
    for (int mutation = 0; mutation < 3; ++mutation) {
        auto ins = original;
        if (mutation == 0) ++ins[1].pc;
        if (mutation == 1) ins[0].synthetic_terminator = true;
        if (mutation == 2) ins[0].is_end = true;
        EXPECT_FALSE(deferred_waterfall_m0_retirement(ins, 0, 3)) << mutation;
    }
}

TEST(DeferredM0Prefix, AnImageReadHasNoOperandThatCouldBeM0) {
    // image_sample v[0:3], v[4:5], s[8:15], s[16:19], then M0 = 0.
    const auto ins = instructions({0xf0800f08u, 0x00820004u, 0xbefc0380u});
    ASSERT_EQ(ins.size(), 2u);
    ASSERT_EQ(ins.front().fmt, Rdna2Format::MIMG);
    EXPECT_TRUE(deferred_waterfall_m0_retirement(ins, 0, 3));
}

// Hi-Fi Rush's pixel program 0x5099b00000 loads from a buffer (pc 1160) behind its index waterfalls.
TEST(DeferredM0Prefix, ABufferLoadReadsM0OnlyAsItsOffsetOrForLds) {
    // buffer_load_dword_xyz v[0:2], v0, s[8:11], <soffset> idxen
    const auto load = [](uint32_t soffset, uint32_t lds) {
        return std::pair{0xe03c2000u | lds << 16, soffset << 24 | 0x00020000u};
    };
    const auto retired = [](std::pair<uint32_t, uint32_t> buffer) {
        const auto ins = instructions({buffer.first, buffer.second, 0xbefc0380u});
        return deferred_waterfall_m0_retirement(ins, 0, 42);
    };
    EXPECT_TRUE(retired(load(0x80, 0)));
    EXPECT_FALSE(retired(load(124, 0)));
    EXPECT_FALSE(retired(load(0x80, 1)));
}

// Little Nightmares III's compute program 0x418795600 works on LDS behind its index waterfall.
TEST(DeferredM0Prefix, AnLdsInstructionReadsM0OnlyWhereItSaysSo) {
    const auto retired = [](uint32_t opcode, uint32_t gds) {
        const auto ins =
            instructions({0xd8000000u | opcode << 18 | gds << 17, 0x00000100u, 0xbefc0380u});
        return deferred_waterfall_m0_retirement(ins, 0, 42);
    };
    EXPECT_TRUE(retired(0x0d, 0));   // ds_write_b32
    EXPECT_TRUE(retired(0x36, 0));   // ds_read_b32
    EXPECT_FALSE(retired(0x36, 1)) << "GDS";
    EXPECT_FALSE(retired(0x3e, 0)) << "ds_append";
    EXPECT_FALSE(retired(0xb1, 0)) << "ds_read_addtid_b32";
}

// buffer_store_dword v0, v0, s[8:11], <soffset> idxen
TEST(DeferredM0Prefix, ABufferStoreIsJudgedLikeALoad) {
    for (const uint32_t soffset : {0x80u, 124u}) {
        const auto ins = instructions({0xe0702000u, soffset << 24 | 0x00020000u, 0xbefc0380u});
        EXPECT_EQ(deferred_waterfall_m0_retirement(ins, 0, 42), soffset == 0x80u);
    }
}

TEST(DeferredM0Prefix, M0MayTakeTheIndexRegisterOnceItHoldsAnotherValue) {
    // s3 = readfirstlane(v20); M0 = s3: the next waterfall's index, not this one's.
    EXPECT_TRUE(deferred_waterfall_m0_retirement(instructions({0x7e060514u, 0xbefc0303u}), 0, 3));
    // s4 = readfirstlane(v20); M0 = s3: still this waterfall's index.
    EXPECT_FALSE(deferred_waterfall_m0_retirement(instructions({0x7e080514u, 0xbefc0303u}), 0, 3));
}

TEST(DeferredM0Prefix, EveryPathMustReplaceM0OrEnd) {
    // s_cbranch_execz over `skipped`; then `after`; s_endpgm.
    const auto retired = [](uint32_t skipped, uint32_t after) {
        return deferred_waterfall_m0_retirement(
            instructions({0xbf880001u, skipped, after, 0xbf810000u}), 0, 3);
    };
    constexpr uint32_t nop = 0xbf800000u, kill = 0xbefc0380u;
    constexpr uint32_t relative = 0x7e0e8701u;   // v7 = VGPR[1 + M0]
    EXPECT_TRUE(retired(nop, nop));
    EXPECT_TRUE(retired(kill, kill));
    EXPECT_TRUE(retired(kill, nop));
    EXPECT_FALSE(retired(relative, kill));
    EXPECT_FALSE(retired(kill, relative)) << "the branch goes round the overwrite";
    EXPECT_FALSE(retired(0x7e060514u, 0xbefc0303u)) << "s3 is the old index on the other path";
    // A loop that reads M0 on its second pass; a branch out of the listing.
    EXPECT_FALSE(deferred_waterfall_m0_retirement(
        instructions({relative, nop, 0xbf85fffdu, 0xbf810000u}), 1, 3));
    EXPECT_FALSE(
        deferred_waterfall_m0_retirement(instructions({0xbf880007u, kill, 0xbf810000u}), 0, 3));
}

// A compiler clears M0 with s_movk_i32, and keeps its word around an access that needs M0 for itself
// whether or not anything wants that word afterwards (Ninja Gaiden 4 does both behind its waterfalls).
namespace {
constexpr uint32_t kSave = 0xbe80037cu;   // s_mov_b32 s0, m0
constexpr uint32_t kReturn = 0xbefc0300u;   // s_mov_b32 m0, s0
constexpr uint32_t kClear = 0xb07c0000u;   // s_movk_i32 m0, 0
constexpr uint32_t kUse = 0x7e4a8704u;   // v_movrels_b32 v37, v4
constexpr uint32_t kReadCopy = 0x7e000200u;   // v_mov_b32 v0, s0
constexpr uint32_t kEnd = 0xbf810000u;
bool retired(std::initializer_list<uint32_t> words) {
    return deferred_waterfall_m0_retirement(instructions(words), 0, 3);
}
}   // namespace
TEST(DeferredM0Copies, AConstantMoveReplacesTheWord) {
    EXPECT_TRUE(retired({kClear, kUse, kEnd}));
    EXPECT_FALSE(retired({kUse, kClear, kEnd}));
}
TEST(DeferredM0Copies, ASaveThatIsOnlyPutBackUsesNothing) {
    EXPECT_TRUE(retired({kSave, kClear, kUse, kReturn, kClear, kUse, kEnd}));
    EXPECT_TRUE(retired({kSave, kClear, kUse, kReturn, kEnd}));
    EXPECT_FALSE(retired({kSave, kClear, kReadCopy, kReturn, kEnd})) << "the copy is a number";
}
TEST(DeferredM0Copies, AWordPutBackCanBeUsedAgain) {
    EXPECT_FALSE(retired({kSave, kClear, kReturn, kUse, kClear, kEnd}));
    // The save is on one path only, so the first walk has met neither when it passes the other.
    EXPECT_FALSE(retired({0xbf850001u, kSave, kClear, kReturn, kUse, kEnd}));   // s_cbranch_scc1 +1
}
