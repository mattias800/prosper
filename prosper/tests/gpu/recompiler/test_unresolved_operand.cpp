// #5529: `mode=unresolved-operand` sent the reader to a second, gated log line to learn which input
// was missing. The one line that is always recorded now names it.
#include "fixtures/checked_compute_launch.hpp"
#include "gpu/resources/descriptor_decline.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_unresolved_operand.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;

// The recorded refusal of a compute program whose resource table is present but empty.
std::string refusal(std::vector<uint32_t> code, uint64_t address) {
    ComputeShaderConfig config;
    config.local_x = config.wave_size = config.native_subgroup_size = 64;
    config.user_sgprs.resize(20);
    prosper::test::complete_compute_launch(config);
    code.push_back(0xbf810000u);
    const ShaderResourceTable table;
    const auto module = recompile_compute(code.data(), code.size(), &table, config,
                                          {RecompileDiagnosticStage::Compute, address});
    EXPECT_TRUE(module.empty());
    return last_terminal_reject_reason(address);
}

TEST(UnresolvedOperand, ABufferLoadNamesTheBaseItCouldNotResolve) {
    // s_buffer_load_dword s20, s[8:11], 0
    const auto launch = refusal({0xf4200504u, 0xfa000000u}, 0x5529000100ull);
    EXPECT_NE(launch.find(
                  " unresolved=[no buffer for launch base s8 (front end: no record of this use)]"),
              std::string::npos)
        << launch;
    // The same load after s_mov_b32 s9, 0: its descriptor is no longer launch data.
    const auto computed = refusal({0xbe890380u, 0xf4200504u, 0xfa000000u}, 0x5529000200ull);
    EXPECT_NE(
        computed.find(
            " unresolved=[no buffer for computed base s8 (front end: no record of this use)]"),
        std::string::npos)
        << computed;
}

TEST(UnresolvedOperand, AnImageLoadNamesItsDescriptor) {
    // v4 = v5 = 0; image_load v[0:3], v[4:5], s[8:15]
    const auto reason =
        refusal({0x7e080280u, 0x7e0a0280u, 0xf0000f08u, 0x00020004u}, 0x5529000300ull);
    EXPECT_NE(
        reason.find(
            " unresolved=[no image for launch descriptor s8 (front end: no record of this use)]"),
        std::string::npos)
        << reason;
}

TEST(UnresolvedOperand, ARefusalRepeatsWhyTheFrontEndPublishedNothing) {
    note_descriptor_decline(0x5529000400ull, 2, {}, "words-unknown");
    const auto image =
        refusal({0x7e080280u, 0x7e0a0280u, 0xf0000f08u, 0x00020004u}, 0x5529000400ull);
    EXPECT_NE(image.find("descriptor s8 (front end: words-unknown)]"), std::string::npos) << image;

    // buffer_load_dword v0, s[8:11] and buffer_load_format_x v0, s[8:11]
    const std::array<uint32_t, 4> words{};
    note_descriptor_decline(0x5529000500ull, 0, words, "buffer-base-zero");
    const auto raw = refusal({0xe0300000u, 0x80020000u}, 0x5529000500ull);
    EXPECT_NE(raw.find("[no buffer for launch descriptor s8 (front end: buffer-base-zero, words "
                       "00000000 00000000 00000000 00000000)]"),
              std::string::npos)
        << raw;
    note_descriptor_decline(0x5529000600ull, 0, {}, "soffset-unknown");
    const auto typed = refusal({0xe0000000u, 0x80020000u}, 0x5529000600ull);
    EXPECT_NE(typed.find("descriptor s8 (front end: soffset-unknown)]"), std::string::npos)
        << typed;
}

TEST(UnresolvedOperand, AnAbsentRegisterIsNamed) {
    // s_cselect_b64 s[14:15], exec, 0
    const uint32_t word = 0x858e807eu;
    std::vector<Rdna2Inst> select;
    ASSERT_EQ(rdna2_walk(&word, 1, select), 1u);
    const SpirvCompute builder;
    RegState state;
    EXPECT_EQ(unresolved_operand_text(builder, state, select[0]), " unresolved=[no-value scc]");
    state.scc = 1;
    EXPECT_EQ(unresolved_operand_text(builder, state, select[0]), "");
}

TEST(UnresolvedOperand, ANamedCauseBelongsToItsOwnInstruction) {
    Rdna2Inst other;
    other.pc = 7;
    SpirvCompute builder;
    name_unresolved_operand(builder, 6, "x");
    EXPECT_EQ(unresolved_operand_text(builder, {}, other), "");
    other.pc = 6;
    EXPECT_EQ(unresolved_operand_text(builder, {}, other), " unresolved=[x]");
}

TEST(UnresolvedOperand, ADescriptorOrUnusedSamplerFieldIsNotReportedAsAMissingValue) {
    Rdna2Inst load;
    load.fmt = Rdna2Format::MIMG;
    load.n_src = 3;
    load.src[0] = {OperandKind::VGPR, 7};
    load.src[1] = {OperandKind::SGPR, 24};
    load.src[2] = {OperandKind::SGPR, 0};
    const SpirvCompute builder;
    RegState state;
    EXPECT_EQ(unresolved_operand_text(builder, state, load), " unresolved=[no-value v7]");
    state.vreg[7] = 1;
    EXPECT_EQ(unresolved_operand_text(builder, state, load), "");
}
}   // namespace
