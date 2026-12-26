// A descriptor that a program parks in the lanes of a VGPR is still only a descriptor.
//
// The Pathless' vertex programs run out of SGPRs, load a V# at an offset from a register and save its
// words with v_writelane_b32 until a later buffer load. The proof took the save for a numeric use, so
// the load needed captured bytes and the draw was refused.
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <array>
#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

using namespace prosper::gpu;

namespace {
using Words = std::array<uint32_t, 2>;   // one instruction; a short one ends in s_nop
constexpr uint32_t kNop = 0xbf800000u;

constexpr Words kSave{0xd7610014u, 0x00010603u};   // v_writelane_b32 v20, s3, 3
constexpr Words kSaveOther{0xd7610014u, 0x00010609u};   // v_writelane_b32 v20, s9, 3
constexpr Words kReload{0xd7600007u, 0x00010714u};   // v_readlane_b32 s7, v20, 3
constexpr Words kReloadTwo{0xd7600007u, 0x00010514u};   // v_readlane_b32 s7, v20, 2
constexpr Words kReloadAny{0xd7600007u, 0x00001314u};   // v_readlane_b32 s7, v20, s9
constexpr Words kFetch{0xf4200202u, 0xfa000000u};   // s_buffer_load_dword s8, s[4:7], 0
constexpr Words kNumber{0x7e020207u, kNop};   // v_mov_b32 v1, s7
constexpr Words kVectorRead{0x06022914u, kNop};   // v_add_f32 v1, v20, v20
constexpr Words kSkipNext{kNop, 0xbf840002u};   // s_cbranch_scc0 +2

// Whether the load above `parts` counts as numeric data.
bool numeric(std::initializer_list<Words> parts, WaveWidth width = WaveWidth::Wave64) {
    std::vector<uint32_t> code{0xf4080011u,
                               0xd4000000u};   // s_load_dwordx4 s[0:3], s[34:35], vcc_lo
    for (const Words& part : parts) code.insert(code.end(), part.begin(), part.end());
    code.push_back(0xbf810000u);
    std::vector<Rdna2Inst> instructions;
    EXPECT_EQ(rdna2_walk(code.data(), code.size(), instructions), code.size());
    const auto loads = rdna2_raw_wide_data_loads(instructions, width);
    return !loads.empty() && loads.front() == 0;
}
}   // namespace

TEST(RawWideLaneSpill, ASavedDescriptorWordIsADescriptorAgainAfterItsReload) {
    for (const WaveWidth width : {WaveWidth::Wave32, WaveWidth::Wave64, WaveWidth::Unknown})
        EXPECT_FALSE(numeric({kSave, kReload, kFetch}, width));
}

TEST(RawWideLaneSpill, ASavedWordThatNobodyReloadsIsNoRead) {
    EXPECT_FALSE(numeric({kSave}));
}

TEST(RawWideLaneSpill, ANumberMadeOfTheReloadedWordIsANumber) {
    EXPECT_TRUE(numeric({kSave, kReload, kNumber}));
}

TEST(RawWideLaneSpill, AnotherLaneHoldsAnotherWord) {
    constexpr Words save_two{0xd7610014u, 0x00010409u};   // v_writelane_b32 v20, s9, 2
    EXPECT_FALSE(numeric({save_two, kSave, kReloadTwo, kNumber}));
}

TEST(RawWideLaneSpill, ALaterSaveReplacesTheWord) {
    EXPECT_FALSE(numeric({kSave, kSaveOther, kReload, kNumber}));
}

// The later save is skipped on one path, so the first word may still be there.
TEST(RawWideLaneSpill, ASaveOnOnePathOnlyDoesNotReplaceIt) {
    EXPECT_TRUE(numeric({kSave, kSkipNext, kSaveOther, kReload, kNumber}));
}

TEST(RawWideLaneSpill, ARegisterReadAsAVectorHidesNothing) {
    EXPECT_TRUE(numeric({kSave, kVectorRead}));
}

TEST(RawWideLaneSpill, AReloadOfAnyLaneMayBeTheWord) {
    EXPECT_TRUE(numeric({kSave, kReloadAny, kNumber}));
}
