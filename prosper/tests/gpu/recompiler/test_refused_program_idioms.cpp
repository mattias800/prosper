// Idioms that real programs were refused for, each as the smallest program that has it, next to the
// neighbour that must stay refused. The comments are the assembler text (llvm-mc, gfx1030, Wave64).
#include "fixtures/checked_compute_launch.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

// clang-format off
// v_mov_b32 v8, v1; s_mov_b64 s[30:31], exec; v_cmpx_lt_f32 4.0, v2; v_mov_b32 v8, 3; s_mov_b64 s[10:11], exec; s_mov_b64 exec, s[30:31]; v_cndmask_b32 v8, 0, v8, s[10:11]; v_cmp_eq_u32 vcc, v8, v8; v_mov_b32 v9, 0; v_cndmask_b32 v9, 1.0, v9, vcc; v_mov_b32 v10, 0; v_mov_b32 v11, 1.0; exp mrt0 v9, v10, v10, v11 done vm; s_endpgm
constexpr std::array kSelectTaken{0x7e100301u, 0xbe9e047eu, 0x7c2204f6u, 0x7e100283u, 0xbe8a047eu, 0xbefe041eu, 0xd5010008u, 0x002a1080u, 0x7d841108u, 0x7e120280u, 0x021212f2u, 0x7e140280u, 0x7e1602f2u, 0xf800180fu, 0x0b0a0a09u, 0xbf810000u};
// v_mov_b32 v8, v1; s_mov_b64 s[30:31], exec; v_cmpx_lt_f32 4.0, v2; v_mov_b32 v8, 3; s_mov_b64 s[10:11], exec; s_mov_b64 exec, s[30:31]; v_cndmask_b32 v8, 0, v8, s[30:31]; v_cmp_eq_u32 vcc, v8, v8; v_mov_b32 v9, 0; v_cndmask_b32 v9, 1.0, v9, vcc; v_mov_b32 v10, 0; v_mov_b32 v11, 1.0; exp mrt0 v9, v10, v10, v11 done vm; s_endpgm
constexpr std::array kSelectAll{0x7e100301u, 0xbe9e047eu, 0x7c2204f6u, 0x7e100283u, 0xbe8a047eu, 0xbefe041eu, 0xd5010008u, 0x007a1080u, 0x7d841108u, 0x7e120280u, 0x021212f2u, 0x7e140280u, 0x7e1602f2u, 0xf800180fu, 0x0b0a0a09u, 0xbf810000u};
// v_mov_b32 v8, v1; s_mov_b64 s[30:31], exec; v_cmpx_lt_f32 4.0, v2; v_mov_b32 v8, 3; s_mov_b64 s[10:11], exec; s_mov_b64 exec, s[30:31]; s_mov_b64 vcc, s[10:11]; v_cmp_lt_f32 vcc, 1.0, v2; v_cndmask_b32 v8, 0, v8, vcc; v_cmp_eq_u32 vcc, v8, v8; v_mov_b32 v9, 0; v_cndmask_b32 v9, 1.0, v9, vcc; v_mov_b32 v10, 0; v_mov_b32 v11, 1.0; exp mrt0 v9, v10, v10, v11 done vm; s_endpgm
constexpr std::array kSelectStaleVcc{0x7e100301u, 0xbe9e047eu, 0x7c2204f6u, 0x7e100283u, 0xbe8a047eu, 0xbefe041eu, 0xbeea040au, 0x7c0204f2u, 0x02101080u, 0x7d841108u, 0x7e120280u, 0x021212f2u, 0x7e140280u, 0x7e1602f2u, 0xf800180fu, 0x0b0a0a09u, 0xbf810000u};
// v_mov_b32 v8, v1; v_mov_b32 v12, 0; v_cmpx_lt_f32 1.0, v2; v_mov_b32 v8, 3; s_mov_b64 s[30:31], exec; loop:; v_cmpx_gt_u32 3, v12; s_cbranch_execz out; v_add_nc_u32 v12, 1, v12; v_writelane_b32 v20, exec_lo, 3; v_writelane_b32 v20, exec_hi, 4; v_cmpx_lt_f32 2.0, v2; v_cmp_eq_u32 vcc, v8, v8; v_cndmask_b32 v13, 0, v12, vcc; s_nop 0; v_readlane_b32 s0, v20, 3; v_readlane_b32 s1, v20, 4; s_mov_b64 exec, s[0:1]; s_branch loop; out:; s_mov_b64 exec, s[30:31]; v_cmp_eq_u32 vcc, v8, v8; v_mov_b32 v9, 0; v_cndmask_b32 v9, 1.0, v9, vcc; v_mov_b32 v10, 0; v_mov_b32 v11, 1.0; exp mrt0 v9, v10, v10, v11 done vm; s_endpgm
constexpr std::array kHalvesKept{0x7e100301u, 0x7e180280u, 0x7c2204f2u, 0x7e100283u, 0xbe9e047eu, 0x7da81883u, 0xbf88000fu, 0x4a181881u, 0xd7610014u, 0x0001067eu, 0xd7610014u, 0x0001087fu, 0x7c2204f4u, 0x7d841108u, 0x021a1880u, 0xbf800000u, 0xd7600000u, 0x00010714u, 0xd7600001u, 0x00010914u, 0xbefe0400u, 0xbf82ffefu, 0xbefe041eu, 0x7d841108u, 0x7e120280u, 0x021212f2u, 0x7e140280u, 0x7e1602f2u, 0xf800180fu, 0x0b0a0a09u, 0xbf810000u};
// v_mov_b32 v8, v1; v_mov_b32 v12, 0; v_cmpx_lt_f32 1.0, v2; v_mov_b32 v8, 3; s_mov_b64 s[30:31], exec; loop:; v_cmpx_gt_u32 3, v12; s_cbranch_execz out; v_add_nc_u32 v12, 1, v12; v_writelane_b32 v20, exec_lo, 3; v_writelane_b32 v20, exec_hi, 4; v_cmpx_lt_f32 2.0, v2; v_cmp_eq_u32 vcc, v8, v8; v_cndmask_b32 v13, 0, v12, vcc; v_writelane_b32 v20, s31, 4; v_readlane_b32 s0, v20, 3; v_readlane_b32 s1, v20, 4; s_mov_b64 exec, s[0:1]; s_branch loop; out:; s_mov_b64 exec, s[30:31]; v_cmp_eq_u32 vcc, v8, v8; v_mov_b32 v9, 0; v_cndmask_b32 v9, 1.0, v9, vcc; v_mov_b32 v10, 0; v_mov_b32 v11, 1.0; exp mrt0 v9, v10, v10, v11 done vm; s_endpgm
constexpr std::array kHalvesLost{0x7e100301u, 0x7e180280u, 0x7c2204f2u, 0x7e100283u, 0xbe9e047eu, 0x7da81883u, 0xbf880010u, 0x4a181881u, 0xd7610014u, 0x0001067eu, 0xd7610014u, 0x0001087fu, 0x7c2204f4u, 0x7d841108u, 0x021a1880u, 0xd7610014u, 0x0001081fu, 0xd7600000u, 0x00010714u, 0xd7600001u, 0x00010914u, 0xbefe0400u, 0xbf82ffeeu, 0xbefe041eu, 0x7d841108u, 0x7e120280u, 0x021212f2u, 0x7e140280u, 0x7e1602f2u, 0xf800180fu, 0x0b0a0a09u, 0xbf810000u};
// s_mov_b32 s20, m0; s_mov_b32 s21, s20; s_mov_b32 m0, 4; s_mov_b32 m0, s21; s_endpgm
constexpr std::array kM0Copy{0xbe94037cu, 0xbe950314u, 0xbefc0384u, 0xbefc0315u, 0xbf810000u};
// s_mov_b32 s20, m0; s_mov_b32 s21, s20; s_mov_b32 m0, 4; s_mov_b32 m0, s21; v_mov_b32 v3, s21; buffer_store_dword v3, v0, s[12:15], 0 offen; s_endpgm
constexpr std::array kM0CopyRead{0xbe94037cu, 0xbe950314u, 0xbefc0384u, 0xbefc0315u, 0x7e060215u, 0xe0701000u, 0x80030300u, 0xbf810000u};
// s_mov_b32 m0, 7; s_mov_b32 s4, 0; loop:; s_mov_b32 s20, m0; s_mov_b32 m0, s4; s_mov_b32 m0, s20; s_add_u32 s4, s4, 1; s_cmp_lt_u32 s4, 3; s_cbranch_scc1 loop; v_mov_b32 v3, m0; buffer_store_dword v3, v0, s[12:15], 0 offen; s_endpgm
constexpr std::array kLoopWordM0{0xbefc0387u, 0xbe840380u, 0xbe94037cu, 0xbefc0304u, 0xbefc0314u, 0x80048104u, 0xbf0a8304u, 0xbf85fffau, 0x7e06027cu, 0xe0701000u, 0x80030300u, 0xbf810000u};
// s_nop 0; s_mov_b32 s4, 0; loop:; s_mov_b32 s20, m0; s_mov_b32 m0, s4; s_mov_b32 m0, s20; s_add_u32 s4, s4, 1; s_cmp_lt_u32 s4, 3; s_cbranch_scc1 loop; v_mov_b32 v3, m0; buffer_store_dword v3, v0, s[12:15], 0 offen; s_endpgm
constexpr std::array kLoopTokenM0{0xbf800000u, 0xbe840380u, 0xbe94037cu, 0xbefc0304u, 0xbefc0314u, 0x80048104u, 0xbf0a8304u, 0xbf85fffau, 0x7e06027cu, 0xe0701000u, 0x80030300u, 0xbf810000u};
// s_mov_b32 m0, 7; s_mov_b32 s4, 0; loop:; s_mov_b32 s20, m0; s_mov_b32 m0, s4; s_mov_b32 m0, s20; s_add_u32 s4, s4, 1; s_cmp_lt_u32 s4, 3; s_cbranch_scc1 loop; v_mov_b32 v3, m0; v_cmp_eq_u32 vcc, 7, v3; v_mov_b32 v9, 0; v_cndmask_b32 v9, 1.0, v9, vcc; v_mov_b32 v10, 0; v_mov_b32 v11, 1.0; exp mrt0 v9, v10, v10, v11 done vm; s_endpgm
constexpr std::array kPixelLoopWordM0{0xbefc0387u, 0xbe840380u, 0xbe94037cu, 0xbefc0304u, 0xbefc0314u, 0x80048104u, 0xbf0a8304u, 0xbf85fffau, 0x7e06027cu, 0x7d840687u, 0x7e120280u, 0x021212f2u, 0x7e140280u, 0x7e1602f2u, 0xf800180fu, 0x0b0a0a09u, 0xbf810000u};
// s_mov_b32 s22, m0; s_mov_b32 s4, 0; loop:; s_mov_b32 s20, s22; s_mov_b32 m0, s4; s_mov_b32 m0, s20; s_add_u32 s4, s4, 1; s_cmp_lt_u32 s4, 3; s_cbranch_scc1 loop; s_endpgm
constexpr std::array kLoopTokenCopy{0xbe96037cu, 0xbe840380u, 0xbe940316u, 0xbefc0304u, 0xbefc0314u, 0x80048104u, 0xbf0a8304u, 0xbf85fffau, 0xbf810000u};
// v_mov_b32 v3, v0; v_min_u32_dpp v4, v3, v3 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf; buffer_store_dword v4, v0, s[12:15], 0 offen; s_endpgm
constexpr std::array kQuadMin{0x7e060300u, 0x260806fau, 0xff005503u, 0xe0701000u, 0x80030400u, 0xbf810000u};
// v_mov_b32 v3, v0; v_add_nc_u32_dpp v4, v3, v3 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf; buffer_store_dword v4, v0, s[12:15], 0 offen; s_endpgm
constexpr std::array kQuadAdd{0x7e060300u, 0x4a0806fau, 0xff005503u, 0xe0701000u, 0x80030400u, 0xbf810000u};
// clang-format on

struct Result {
    Words module;
    std::string reason;
};

uint64_t next_address() {
    static uint64_t address = 0x5590000000ull;
    return address += 0x100;
}

// v2 is the pixel's x; hardware loads v0 and v1 too, but prosper supplies no value for them.
const PixelSystemInputMapping kInputs{0x102u, 0x102u};   // PERSP_CENTER, POS_X
Result fragment(std::span<const uint32_t> code) {
    const uint64_t address = next_address();
    auto module = recompile_fragment(code.data(), code.size(), nullptr, &kInputs, UINT32_MAX,
                                     nullptr, false, {RecompileDiagnosticStage::Fragment, address});
    return {std::move(module), last_terminal_reject_reason(address)};
}

// One buffer to store to, described by s[12:15]. `native`: a host subgroup is the guest's wave.
Result compute(std::span<const uint32_t> code, bool native = true) {
    ComputeShaderConfig config;
    config.local_x = 64;
    config.wave_size = 64;
    config.native_subgroup_size = native ? 64 : 0;
    config.user_sgprs.resize(8);
    prosper::test::complete_compute_launch(config, 2);
    ShaderResourceTable table;
    ShaderResource output;
    output.cls = ResourceClass::ConstantBuffer;
    output.format = DataFormat::Uint32;
    output.num_components = 1;
    output.binding = 3;
    output.stride = 4;
    output.sgpr_base = 12;
    table.resources.push_back(output);
    const uint64_t address = next_address();
    auto module = recompile_compute(code.data(), code.size(), &table, config,
                                    {RecompileDiagnosticStage::Compute, address});
    return {std::move(module), last_terminal_reject_reason(address)};
}

void accepted(const Result& result) {
    EXPECT_FALSE(result.module.empty()) << result.reason;
}
void refused(const Result& result, const std::string& reason) {
    EXPECT_TRUE(result.module.empty());
    EXPECT_NE(result.reason.find(reason), std::string::npos) << result.reason;
}

TEST(RefusedProgramIdioms, ASelectReadsItsSecondSourceInTheLanesThatTakeIt) {
    accepted(fragment(kSelectTaken));
    refused(fragment(kSelectAll), "fabricated-fresh-mask-source");
    // VCC held those lanes, and a comparison has since given it others.
    refused(fragment(kSelectStaleVcc), "fabricated-fresh-mask-source");
}

TEST(RefusedProgramIdioms, AMaskSavedByHalvesInAVgprIsTheSameMask) {
    accepted(fragment(kHalvesKept));
    refused(fragment(kHalvesLost), "scalar-fabricated-lane-mask");
}

TEST(RefusedProgramIdioms, ACopyOfTheEntryM0IsThatM0) {
    accepted(compute(kM0Copy));
    refused(compute(kM0CopyRead), "unresolved-operand pc=4 ");
}

TEST(RefusedProgramIdioms, ALoopMaySaveAnM0ThatIsAWord) {
    accepted(compute(kLoopWordM0));
    accepted(fragment(kPixelLoopWordM0));
    refused(compute(kLoopTokenM0), "entry-M0 save inside a loop body");
    // A copy of a token is no value a loop could carry; the dispatcher follows it instead.
    accepted(compute(kLoopTokenCopy));
}

TEST(RefusedProgramIdioms, AnIntegerQuadPermuteNeedsTheWholeWave) {
    for (const std::span<const uint32_t> code : {std::span(kQuadMin), std::span(kQuadAdd)}) {
        accepted(compute(code));
        refused(compute(code, false), "unresolved-operand pc=1 ");
    }
}
}   // namespace
