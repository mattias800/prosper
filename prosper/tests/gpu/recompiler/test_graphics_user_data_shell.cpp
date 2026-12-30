// test_graphics_user_data_shell -- what the vertex and fragment shells do with the draw's user
// SGPR words (#5608): load the ones the program reads as values, and refuse them as lane masks.
#include "fixtures/dispatcher_route.hpp"
#include "gpu/recompiler/graphics_user_data_entry.hpp"
#include "gpu/recompiler/rdna2_missing_register_reads.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/graphics_user_data.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

using namespace prosper::gpu;

namespace {

using Words = std::vector<uint32_t>;

constexpr uint32_t kEnd = 0xBF810000u;
constexpr uint32_t kMovV0S5 = 0x7E000205u, kMovV0S6 = 0x7E000206u, kMovV0S9 = 0x7E000209u;
Words export_pixel() {
    return {0xF800180Fu, 0u, kEnd};   // exp mrt0 v0, v0, v0, v0 done vm
}
Words export_position() {
    return {0xF80008CFu, 0u, kEnd};   // exp pos0 v0, v0, v0, v0 done
}

Words program(Words words, const Words& tail) {
    words.insert(words.end(), tail.begin(), tail.end());
    return words;
}

ShaderResourceTable user_data(uint32_t words, uint32_t binding) {
    ShaderResource resource;
    resource.cls = ResourceClass::ConstantBuffer;
    resource.format = DataFormat::Uint32;
    resource.num_components = 1;
    resource.srt_offset = kGraphicsUserDataSrtOffset;
    resource.size = words * 4;
    resource.binding = binding;
    ShaderResourceTable table;
    table.resources.push_back(resource);
    return table;
}

Words pixel(const Words& code, const ShaderResourceTable* table) {
    return recompile_fragment(code.data(), code.size(), table);
}

// The registers the alarm names, and "refused" for a program without a module.
std::string missing(const Words& code, const ShaderResourceTable* table, bool vertex = false) {
    const MissingRegisterReadCapture capture;
    const Words module =
        vertex ? recompile_vertex(code.data(), code.size(), table) : pixel(code, table);
    if (module.empty()) return "refused";
    std::string text;
    for (const auto& read : capture.reads())
        text += (text.empty() ? "s" : " s") + std::to_string(read.reg);
    return text;
}

// How many OpLoad a module has.
size_t loads(const Words& module) {
    size_t count = 0;
    for (size_t at = 5; at < module.size() && module[at] >> 16; at += module[at] >> 16)
        count += (module[at] & 0xFFFFu) == 61;
    return count;
}

TEST(GraphicsUserDataShell, AWordTheDrawSuppliesIsNotMissing) {
    const Words code = program({kMovV0S5}, export_pixel());
    const auto six = user_data(6, 32), five = user_data(5, 32);
    EXPECT_EQ(missing(code, nullptr), "s5");
    EXPECT_EQ(missing(code, &six), "");
    EXPECT_EQ(missing(code, &five), "s5") << "the launch loads s0..s4 only";
}

TEST(GraphicsUserDataShell, TheVertexStageCountsFromS8) {
    const auto two = user_data(2, 4);
    EXPECT_EQ(missing(program({kMovV0S9}, export_position()), &two, true), "");
    EXPECT_EQ(missing(program({kMovV0S5}, export_position()), &two, true), "s5")
        << "s0..s7 are system words, which no shell supplies";
}

TEST(GraphicsUserDataShell, LoadsTheWordsTheProgramReadsAndNoOthers) {
    const auto table = user_data(16, 32);
    const Words none = pixel(program({0x7E000280u}, export_pixel()), &table);   // v_mov_b32 v0, 0
    const Words one = pixel(program({kMovV0S5}, export_pixel()), &table);
    const Words two = pixel(program({kMovV0S5, kMovV0S6}, export_pixel()), &table);
    ASSERT_FALSE(none.empty() || one.empty() || two.empty());
    EXPECT_EQ(loads(one), loads(none) + 1);
    EXPECT_EQ(loads(two), loads(none) + 2);
}

TEST(GraphicsUserDataShell, ARedefinedWordIsTheProgramsOwn) {
    const auto table = user_data(16, 32);
    const Words code = program({0xBE850380u, kMovV0S5}, export_pixel());   // s_mov_b32 s5, 0
    const Words zero = program({0xBE850380u, 0x7E000280u}, export_pixel());
    EXPECT_EQ(loads(pixel(code, &table)), loads(pixel(zero, &table)));
}

// The user data is no guest resource: a program that needs one is refused with it and without it.
TEST(GraphicsUserDataShell, IsNoBufferForAnUnresolvedLoad) {
    // s_buffer_load_dword s5, s[8:11], 0; v_mov_b32 v0, s5
    const Words code = program({0xF4200144u, 0xFA000000u, kMovV0S5}, export_pixel());
    const auto table = user_data(16, 32);
    EXPECT_EQ(missing(code, nullptr), missing(code, &table));
    const auto second = user_data(16, 2);
    EXPECT_EQ(guest_resources(&second), nullptr);
}

// A user word is one pattern for the whole wave, not a ballot of it. Host lanes need not be the
// guest's, so a pattern used as a mask can select other pixels, as one loaded from memory can.
TEST(GraphicsUserDataShell, AUserWordIsNoLaneMaskInAPixelShader) {
    const auto table = user_data(16, 32);
    const Words masks[] = {
        {0xBEFE0402u},   // s_mov_b64 exec, s[2:3]
        {0x87FE027Eu},   // s_and_b64 exec, exec, s[2:3]
        {0xBEEA0402u, 0x02000280u},   // s_mov_b64 vcc, s[2:3]; v_cndmask_b32 v0, 0, v1, vcc
        {0xD5010000u, 0x00090280u},   // v_cndmask_b32_e64 v0, 0, v1, s[2:3]
        // The same pair behind a branch: s_mov_b64 vcc, s[2:3]; s_branch +0; v_cndmask ... vcc
        {0xBEEA0402u, 0xBF820000u, 0x02000280u},
        {0xBE840402u, 0xBF820000u, 0xD5010000u, 0x00110280u},   // through s[4:5]
        // An execz skip between them, so that the block edge cannot be merged away.
        {0xBEEA0402u, 0xBF880001u, 0x7E020280u, 0x02000280u},
    };
    for (const Words& mask : masks) {
        const Words code = program(program({0x7E0202F2u, 0x7E000280u}, mask), export_pixel());
        EXPECT_EQ(missing(code, &table), "refused") << std::hex << mask[0];
    }
    // The same words as numbers are admitted, SCC included.
    const Words number = program({0xBF060302u, 0x85048180u, 0x7E000204u}, export_pixel());
    EXPECT_EQ(missing(number, &table), "");   // s_cmp_eq_u32 s2, s3; s_cselect_b32 s4, 0, 1
}

// The dispatcher keeps each register's facts beside its variable, the memory mark included.
TEST(GraphicsUserDataShell, AUserWordIsNoLaneMaskInADispatchedPixelShader) {
    const auto table = user_data(16, 32);
    // A loop with two entries and two exits.
    const Words loop = {0xBE940380u,   // s_mov_b32 s20, 0
                        0xBF068004u,   // s_cmp_eq_u32 s4, 0
                        0xBF850001u,   // s_cbranch_scc1 +1
                        0x80148114u,   // s_add_u32 s20, s20, 1
                        0x80148114u,   // s_add_u32 s20, s20, 1
                        0xBF068914u,   // s_cmp_eq_u32 s20, 9
                        0xBF850002u,   // s_cbranch_scc1 +2
                        0xBF0A8414u,   // s_cmp_lt_u32 s20, 4
                        0xBF85FFFAu,   // s_cbranch_scc1 -6
                        0x7E000202u};   // v_mov_b32 v0, s2
    const Words mask = program(loop, {0x87FE027Eu});   // s_and_b64 exec, exec, s[2:3]
    const Words accepted = program(loop, export_pixel());
    EXPECT_EQ(missing(accepted, &table), "");
    EXPECT_TRUE(prosper::test::uses_dispatcher(
        prosper::gpu::recompile_fragment(accepted.data(), accepted.size(), &table)));
    EXPECT_EQ(missing(program(mask, export_pixel()), &table), "refused");
}

// Requiem's menu: one lane at a time with s_ff1, and VCC is a mask on one way to the join and a number
// from memory on the other. The number is no mask, which matters only where one is read.
TEST(GraphicsUserDataShell, ANumberIsNotTakenForAMaskNothingReads) {
    const auto table = user_data(16, 32);
    const auto loop = [](uint32_t behind_the_join) {
        return program({0xC8060002u,   // v_interp_mov_f32 v1, p0, attr0.x
                        0x7E000280u,   // v_mov_b32 v0, 0
                        0xBE9A047Eu,   // s_mov_b64 s[26:27], exec
                        0x7E020F01u,   // v_cvt_u32_f32 v1, v1
                        0xBEEA141Au,   // s_ff1_i32_b64 vcc_lo, s[26:27]
                        0xD760000Cu, 0x0000D501u,   // v_readlane_b32 s12, v1, vcc_lo
                        0xD4C2001Cu, 0x0002020Cu,   // v_cmp_eq_u32 s[28:29], s12, v1
                        0xBE9E241Cu,   // s_and_saveexec_b64 s[30:31], s[28:29]
                        0x7D820283u,   // v_cmp_lt_u32 vcc, 3, v1
                        0xBF860002u,   // s_cbranch_vccz +2
                        0xBEEA0402u,   // s_mov_b64 vcc, s[2:3]
                        0x0600006Au,   // v_add_f32 v0, vcc_lo, v0
                        behind_the_join,
                        0x02000080u,   // v_cndmask_b32 v0, 0, v0, vcc
                        0x8A9A1C1Au,   // s_andn2_b64 s[26:27], s[26:27], s[28:29]
                        0xBEFE041Eu,   // s_mov_b64 exec, s[30:31]
                        0xBF85FFF1u},   // s_cbranch_scc1 -15
                       export_pixel());
    };
    EXPECT_EQ(missing(loop(0x7D820285u), &table), "") << "v_cmp_lt_u32 vcc, 5, v1";
    EXPECT_EQ(missing(loop(0xBF800000u), &table), "refused") << "s_nop: v_cndmask reads the number";
}

}   // namespace
