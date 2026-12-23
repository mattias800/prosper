// s_cbranch_vccz and s_cbranch_vccnz on the CFG dispatcher when VCC holds a number, not a compare
// result. Silent Hill 2's pixel program 0x4c011cb000 reloads a spilled constant into the pair and
// branches on it; every draw of it was refused as `missing-vcc-mask`.
#include "fixtures/dispatcher_route.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

// Encodings from llvm-mc -mcpu=gfx1013 -mattr=+wavefrontsize64.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization): four words, in a test binary
const Words kReloadPair = {0xd760006au, 0x00010109u,   // v_readlane_b32 vcc_lo, v9, 0
                           0xd760006bu, 0x00010309u};   // v_readlane_b32 vcc_hi, v9, 1
// NOLINTNEXTLINE(bugprone-throwing-static-initialization): four words, in a test binary
const Words kReloadHalf = {0xd760006au, 0x00010109u,   // vcc_lo as above
                           0xbeeb0328u};   // s_mov_b32 vcc_hi, s40 (never written)
constexpr uint32_t kVccz = 0xbf860001u, kVccnz = 0xbf870001u;

Words program(const Words& write_vcc, uint32_t branch) {
    Words code = {0x7e020280u,   // v1 = 0
                  0xf4240100u, 0xfa000000u,   // s_buffer_load_dwordx2 s[4:5], s[0:3], 0
                  0xd7610009u, 0x00010004u,   // v_writelane_b32 v9, s4, 0
                  0xd7610009u, 0x00010205u};   // v_writelane_b32 v9, s5, 1
    code.insert(code.end(), write_vcc.begin(), write_vcc.end());
    const Words rest = {
        branch,
        0x7e0202f2u,   // skipped when the branch is taken: v1 = 1.0
        0xbe860380u, 0xbe870380u,   // s6 = 0, s7 = 0
        0xbf068006u,   // SCC = (s6 == 0)
        0xbf850001u,   // into the middle of the loop: only the dispatcher expresses it
        0x80078107u, 0x80078107u,   // s7 += 1, twice
        0xbf0a8307u,   // SCC = (s7 < 3)
        0xbf85fffcu, 0xf800180fu, 0x01010101u, 0xbf810000u};
    code.insert(code.end(), rest.begin(), rest.end());
    return code;
}

struct Result {
    Words module;
    std::string reason;
};

Result compile(const Words& code) {
    namespace P = prosper::agc::Pm4;
    static uint64_t address = 0x4808130000ull;
    address += 0x100;
    PixelSystemInputMapping inputs;
    inputs.ena = inputs.addr = 2u;
    inputs.parameter_launch = {true, 4u << P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_SHIFT};
    ShaderResource buffer;
    buffer.cls = ResourceClass::ConstantBuffer;
    buffer.format = DataFormat::Uint32;
    buffer.binding = 32;
    buffer.sgpr_base = 0;
    buffer.size = 8;
    ShaderResourceTable table;
    table.resources.push_back(buffer);
    auto module = recompile_fragment(code.data(), code.size(), &table, &inputs, UINT32_MAX, nullptr,
                                     false, {RecompileDiagnosticStage::Fragment, address});
    return {std::move(module), last_terminal_reject_reason(address)};
}

// How often each opcode occurs in the module.
size_t count(const Words& module, uint32_t opcode) {
    size_t n = 0;
    for (size_t at = 5; at < module.size() && (module[at] >> 16u); at += module[at] >> 16u)
        n += (module[at] & 0xffffu) == opcode;
    return n;
}
}   // namespace

TEST(VccNumberBranch, TakesTheWholePairAsOneScalarCondition) {
    constexpr uint32_t kOpBitwiseOr = 197, kOpLogicalNot = 168;
    const auto zero = compile(program(kReloadPair, kVccz));
    ASSERT_FALSE(zero.module.empty()) << zero.reason;
    EXPECT_TRUE(prosper::test::uses_dispatcher(zero.module));
    // Every lane holds the same number: no vote, so no required subgroup size.
    EXPECT_EQ(fragment_spirv_required_subgroup_size(zero.module), 0u);
    EXPECT_EQ(count(zero.module, kOpBitwiseOr), 1u) << "both words decide";

    const auto nonzero = compile(program(kReloadPair, kVccnz));
    ASSERT_FALSE(nonzero.module.empty()) << nonzero.reason;
    EXPECT_EQ(count(zero.module, kOpLogicalNot), count(nonzero.module, kOpLogicalNot) + 1u)
        << "vccz is the negation of vccnz";
}

TEST(VccNumberBranch, AMissingWordStaysRefused) {
    const auto result = compile(program(kReloadHalf, kVccz));
    EXPECT_TRUE(result.module.empty());
    EXPECT_NE(result.reason.find("missing-vcc-mask"), std::string::npos) << result.reason;
}
