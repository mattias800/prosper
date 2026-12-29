// #5518: ANCILLARY packs several fields and this backend binds only some of them. Whether a missing
// one matters depends on the bits the program reads before it replaces the word.
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_launch_vgprs.hpp"
#include "gpu/recompiler/rdna2_launch_word_use.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

constexpr uint32_t end = 0xbf810000u;
constexpr uint32_t read_whole = 0x7e0c0300u;   // v_mov_b32 v6, v0
constexpr uint32_t replace = 0x7e000281u;   // v_mov_b32 v0, 1
constexpr uint32_t bfe = 0xd5480006u;   // v_bfe_u32 v6, v0, offset, width
constexpr uint32_t bfe_sample = 0x02111100u, bfe_layer = 0x022d2100u;   // (8, 4) and (16, 11)

std::vector<Rdna2Inst> decode(const Words& code) {
    std::vector<Rdna2Inst> instructions;
    EXPECT_EQ(rdna2_walk(code.data(), code.size(), instructions), code.size());
    return instructions;
}
uint32_t bits(Words code) {
    code.push_back(end);
    return launch_word_bits_read(decode(code), 0, 64);
}
LaunchVgprState ancillary_state(const Words& code, bool single_sample) {
    PixelSystemInputMapping inputs{1u << 13, 1u << 13};
    inputs.single_sample = single_sample;
    const auto program = decode(code);
    return pixel_launch_vgprs(inputs, false, &program).at(0).state;
}
}   // namespace

TEST(LaunchWordUse, ConstantExtractionsNameTheirBits) {
    EXPECT_EQ(bits({}), 0u);
    EXPECT_EQ(bits({bfe, bfe_sample}), 0x00000f00u);
    EXPECT_EQ(bits({bfe, bfe_layer}), 0x07ff0000u);
    EXPECT_EQ(bits({bfe, bfe_sample, bfe, bfe_layer}), 0x07ff0f00u);
    EXPECT_EQ(bits({0x360c00ffu, 0x00000f00u}), 0x00000f00u);   // v_and_b32 v6, 0xf00, v0
    EXPECT_EQ(bits({0x2c0c0090u}), 0xffff0000u);   // v_lshrrev_b32 v6, 16, v0
}

TEST(LaunchWordUse, AnyOtherReadObservesTheWholeWord) {
    EXPECT_EQ(bits({read_whole}), UINT32_MAX);
    EXPECT_EQ(bits({bfe, 0x02120100u | (6u << 9)}), UINT32_MAX);   // a register offset
    EXPECT_EQ(bits({0x2c0c0005u}), UINT32_MAX);   // v_lshrrev_b32 v6, s5, v0
    EXPECT_EQ(bits({0x56000cf2u}), UINT32_MAX);   // v_fmac_f32 v0, 1.0, v6 reads its old v0
    EXPECT_EQ(bits({0x7e0c8700u}), UINT32_MAX);   // v_movrels_b32 v6, v0 selects any register
}

TEST(LaunchWordUse, OnlyACompleteWriteOnEveryPathEndsTheEntryValue) {
    EXPECT_EQ(bits({replace, read_whole}), 0u);
    // A narrowed EXEC leaves the entry value in the other lanes, which a read under the same EXEC
    // does not see.
    constexpr uint32_t narrow = 0x7da6029fu, all_lanes = 0xbefe04c1u;   // v_cmpx_le_u32 31, v1
    EXPECT_EQ(bits({narrow, replace, read_whole}), 0u);
    EXPECT_EQ(bits({narrow, replace, all_lanes, read_whole}), UINT32_MAX);
    // s_cbranch_scc0 skips the write on one path.
    EXPECT_EQ(bits({0xbf840001u, replace, read_whole}), UINT32_MAX);
    // A back edge returns to a read above the write.
    EXPECT_EQ(bits({0xbf840001u, 0xbf820001u, read_whole, replace, 0xbf82fffbu}), UINT32_MAX);
}

TEST(LaunchWordUse, AncillaryIsSuppliedExactlyWhenEveryReadBitIsBound) {
    using S = LaunchVgprState;
    EXPECT_EQ(ancillary_state({end}, false), S::Supplied);
    EXPECT_EQ(ancillary_state({bfe, bfe_layer, end}, false), S::Supplied);
    // Every draw is rasterized with one sample, so the sample number is 0 for a multisampled one too.
    EXPECT_EQ(ancillary_state({bfe, bfe_sample, end}, false), S::Supplied);
    EXPECT_EQ(ancillary_state({bfe, bfe_sample, end}, true), S::Supplied);
    EXPECT_EQ(ancillary_state({read_whole, end}, true), S::Partial);
}

TEST(LaunchWordUse, APartlyBoundWordSaysNothingOfLaterRegisters) {
    // A field of the word is extracted, and v3 -- which hardware never loads -- is compared. That is
    // admitted as an arbitrary value (#5174) whether or not every bit of the field is supplied.
    constexpr uint32_t bfe_low = 0x02110100u;   // (0, 4), which nothing supplies
    Words code{bfe,         bfe_low,   0x7d040080u | (3u << 9),
                     0x7e120280u, 0x021012f2u, 0x7e140280u,
                     0x7e1602f2u, 0xf800180fu, 0x0b0a0a08u,
                     end};
    PixelSystemInputMapping inputs{1u << 13, 1u << 13};
    const auto compile = [&](uint64_t address) {
        return recompile_fragment(code.data(), code.size(), nullptr, &inputs, UINT32_MAX, nullptr,
                                  false, {RecompileDiagnosticStage::Fragment, address});
    };
    EXPECT_FALSE(compile(0x5518000100ull).empty()) << last_terminal_reject_reason(0x5518000100ull);
    code[1] = bfe_sample;
    EXPECT_FALSE(compile(0x5518000200ull).empty()) << last_terminal_reject_reason(0x5518000200ull);
}

TEST(LaunchWordUse, AReadOfAnUnboundBitIsAnnouncedOncePerProgram) {
    // v_bfe_u32 v0, v0, 8, 4 exported as the colour: the sample number, compiled as zero.
    const Words code{0xd5480000u, bfe_sample, 0xf800180fu, 0x00000000u, end};
    PixelSystemInputMapping inputs{1u << 13, 1u << 13};
    const auto printed = [&](uint64_t address) {
        testing::internal::CaptureStderr();
        const auto module =
            recompile_fragment(code.data(), code.size(), nullptr, &inputs, UINT32_MAX, nullptr,
                               false, {RecompileDiagnosticStage::Fragment, address});
        const std::string text = testing::internal::GetCapturedStderr();
        EXPECT_FALSE(module.empty()) << last_terminal_reject_reason(address);
        return text.find("[launch-input-unbound]") == std::string::npos ? std::string{} : text;
    };
    const std::string first = printed(0x5518000300ull);
    EXPECT_NE(first.find("program=0x5518000300 field=ANCILLARY bits=0x00000f00"), std::string::npos)
        << first;
    EXPECT_EQ(printed(0x5518000300ull), "");
    inputs.retain_sample_count(true, 0);
    EXPECT_EQ(printed(0x5518000400ull), "") << "one sample per pixel: zero is the hardware value";
}
