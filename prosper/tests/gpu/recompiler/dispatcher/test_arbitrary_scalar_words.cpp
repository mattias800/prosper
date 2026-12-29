// A scalar word that hardware could have had any value of, carried from one dispatcher case to the
// next (EntryValidity::arbitrary_scalars and arbitrary_slots). The case that reads it may use the
// dword prosper holds as data; a word that is lost, or a lane mask made of either, is still refused.
#include "fixtures/dispatcher_route.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

// Encodings from llvm-mc -mcpu=gfx1013 -mattr=+wavefrontsize64.
// Some lanes of the slot v1 is read from were never spilled to. s9 is what the buffer holds there.
constexpr std::array kLoadAtAnyOffset{0x7d840501u,
                                      0xbea8246au,   // vcc = v1 == v2; s_and_saveexec s[40:41], vcc
                                      0xdac00000u, 0x00000100u,   // ds_write_addtid_b32 v1
                                      0xbefe0428u,   // s_mov_b64 exec, s[40:41]
                                      0xdac40000u, 0x01000000u,   // ds_read_addtid_b32 v1
                                      0x7e100501u,   // v_readfirstlane_b32 s8, v1
                                      0xf4200242u, 0x10000000u,   // s_buffer_load_dword s9, s[4:7], s8
                                      0xbf8cc07fu};
constexpr std::array kNewCase{0xbf068080u, 0xbf840000u};   // s_cmp_eq_u32 0, 0; s_cbranch_scc0 +0
constexpr std::array kUse{0x7e020209u};   // v_mov_b32 v1, s9
constexpr std::array kPark{0xd7610018u, 0x00011409u};   // v_writelane_b32 v24, s9, 10
constexpr std::array kUnpark{0xd760000au, 0x00011518u, 0x7e02020au};   // s10 = v24[10]; v1 = s10
constexpr std::array kLose{0xbe890327u};   // s_mov_b32 s9, s39: nobody said what is in it
constexpr std::array kMaskOf{0xd404006au, 0x00001280u,   // v_cmp_gt_f32_e64 vcc, 0, s9
                             0x02020280u};   // v_cndmask_b32 v1, 0, v1, vcc

struct Result {
    Words module;
    std::string reason;
};

Result compile(std::initializer_list<std::span<const uint32_t>> pieces) {
    static uint64_t address = 0x5570000000ull;
    address += 0x100;
    Words code = {0xbefe0a7eu, 0x7e020280u, 0x7e040280u,
                  0xbefc0380u};   // whole quads; v1 = v2 = 0; m0 = 0
    for (const auto piece : pieces) code.insert(code.end(), piece.begin(), piece.end());
    // An irreducible loop, so that the program needs the dispatcher; then v1 is exported.
    const Words end = {0x7e100280u, 0x7e120280u, 0x7e140280u, 0x7c021308u, 0xbf860001u, 0x7e140281u,
                       0x7d841108u, 0xbf870001u, 0xbf82fffdu, 0xf800180fu, 0x01010101u, 0xbf810000u};
    code.insert(code.end(), end.begin(), end.end());
    ShaderResource buffer;
    buffer.cls = ResourceClass::ConstantBuffer;
    buffer.format = DataFormat::Uint32;
    buffer.num_components = 1;
    buffer.binding = 3;
    buffer.size = 256;
    buffer.sgpr_base = 4;
    ShaderResourceTable table;
    table.resources.push_back(buffer);
    auto module = recompile_fragment(code.data(), code.size(), &table, nullptr, UINT32_MAX, nullptr,
                                     false, {RecompileDiagnosticStage::Fragment, address});
    return {std::move(module), last_terminal_reject_reason(address)};
}

void accepted(std::initializer_list<std::span<const uint32_t>> pieces) {
    const auto result = compile(pieces);
    ASSERT_FALSE(result.module.empty()) << "reason: " << result.reason;
    EXPECT_TRUE(prosper::test::uses_dispatcher(result.module));
}

void refused(std::initializer_list<std::span<const uint32_t>> pieces, const char* reason) {
    const auto result = compile(pieces);
    EXPECT_TRUE(result.module.empty());
    EXPECT_NE(result.reason.find(reason), std::string::npos) << "reason: " << result.reason;
}

TEST(ArbitraryScalarWords, ALoadedWordIsReadInALaterCase) {
    accepted({kLoadAtAnyOffset, kUse});
    accepted({kLoadAtAnyOffset, kNewCase, kUse});
    accepted({kLoadAtAnyOffset, kNewCase, kNewCase, kUse});
}

TEST(ArbitraryScalarWords, SoIsOneParkedInALane) {
    accepted({kLoadAtAnyOffset, kPark, kUnpark});
    accepted({kLoadAtAnyOffset, kPark, kNewCase, kUnpark});
    accepted({kLoadAtAnyOffset, kNewCase, kPark, kUnpark});
    accepted({kLoadAtAnyOffset, kNewCase, kPark, kNewCase, kUnpark});
}

TEST(ArbitraryScalarWords, ALostWordIsNotOne) {
    refused({kLoadAtAnyOffset, kNewCase, kLose, kUse}, "hard-placeholder-read");
    refused({kLoadAtAnyOffset, kLose, kNewCase, kUse}, "hard-placeholder-read");
    refused({kLoadAtAnyOffset, kNewCase, kLose, kPark, kNewCase, kUnpark}, "hard-placeholder-read");
}

TEST(ArbitraryScalarWords, ALaneMaskIsNotMadeOfOne) {
    refused({kLoadAtAnyOffset, kNewCase, kMaskOf}, "fabricated-fresh-mask-source");
}

}   // namespace
