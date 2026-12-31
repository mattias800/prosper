// A finished module may only name ids that were made. Two pixel shaders of the corpus compiled to a
// load from pointer id 0, because a buffer fetch asked a pixel shader for gl_VertexIndex.
#include "gpu/recompiler/ir/lowering_fixture.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/spirv/module_ids.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace prosper::gpu;

namespace {

std::vector<uint32_t> words(uint32_t opcode, std::vector<uint32_t> operands) {
    operands.insert(operands.begin(), (static_cast<uint32_t>(operands.size() + 1) << 16) | opcode);
    return operands;
}

std::string terminal_reasons(const std::vector<std::pair<std::string, std::string>>& records) {
    std::string all;
    for (const auto& [tag, payload] : records)
        all.append(tag).append(" ").append(payload).append("\n");
    return all;
}

// v_mov_b32 v[vaddr], 3; buffer_load_format_xyzw v[1:4], v[vaddr], s[0:3], 0 idxen; exp mrt0.
std::vector<uint32_t> fetching_fragment(uint32_t vaddr) {
    return {0x7e000283u | (vaddr << 17),
            0xe00c2000u,
            0x80000100u | vaddr,
            0xf800180fu,
            0x04030201u,
            0xbf810000u};
}

ShaderResourceTable fetch_table(VertexFetchIndexMode mode) {
    ShaderResource buffer{};
    buffer.cls = ResourceClass::VertexBuffer;
    buffer.format = DataFormat::Float32;
    buffer.num_components = 4;
    buffer.binding = 8;
    buffer.size = 0x1000;
    buffer.stride = 16;
    buffer.fetch_pc = 1;
    buffer.fetch_index_mode = mode;
    ShaderResourceTable table;
    table.resources.push_back(buffer);
    return table;
}

}   // namespace

TEST(ModuleIds, AZeroIdIsFoundWhereAnIdIsRequired) {
    const struct {
        uint32_t opcode;
        std::vector<uint32_t> operands;
        uint32_t operand;
    } cases[] = {
        {Op_Load, {5, 55, 0}, 3},
        {Op_IAdd, {5, 6, 7, 0}, 4},
        {Op_Store, {0, 6}, 1},
        {Op_Phi, {5, 6, 7, 8, 0, 0}, 5},
        {Op_ExtInst, {5, 6, 1, 0, 0}, 5},
        {Op_EntryPoint, {5, 6, 0x6e69616d, 0, 9, 0}, 6},
        {Op_ImageSampleExplicitLod, {5, 6, 7, 8, 2, 0}, 6},
        {Op_ImageGather, {5, 6, 7, 8, 0, 0}, 5},
        {Op_ImageWrite, {5, 6, 7, 0x40, 0}, 5},
        {Op_Switch, {5, 6, 0, 0}, 4},
        {Op_GroupNonUniformIAdd, {5, 6, 7, 0, 0}, 5},
        {Op_TypePointer, {5, 0, 0}, 3},
        {Op_Variable, {5, 6, 12, 0}, 4},
        {Op_Function, {5, 6, 0, 0}, 4},
    };
    for (const auto& c : cases) {
        auto section = words(Op_Label, {9});
        const auto bad = words(c.opcode, c.operands);
        section.insert(section.end(), bad.begin(), bad.end());
        const auto zero = find_zero_id_operand(section);
        if (!zero) {
            ADD_FAILURE() << "not found, opcode " << c.opcode;
            continue;
        }
        EXPECT_EQ(zero->opcode, c.opcode);
        EXPECT_EQ(zero->operand, c.operand) << c.opcode;
        EXPECT_EQ(zero->at, 2u);
    }
}

TEST(ModuleIds, AMergeStandsRightInFrontOfItsBranch) {
    const auto section = [](const std::vector<std::vector<uint32_t>>& instructions) {
        std::vector<uint32_t> all;
        for (const auto& one : instructions) all.insert(all.end(), one.begin(), one.end());
        return all;
    };
    const auto label = words(Op_Label, {9}), merge = words(Op_SelectionMerge, {8, 0}),
               loop = words(Op_LoopMerge, {8, 7, 0}), sum = words(Op_IAdd, {5, 6, 7, 8}),
               branch = words(Op_BranchConditional, {6, 7, 8});
    EXPECT_FALSE(find_stray_merge(section({label, merge, branch, label, loop, branch})));
    EXPECT_EQ(find_stray_merge(section({label, merge, sum, branch})), 2u);
    EXPECT_EQ(find_stray_merge(section({label, loop, sum, branch})), 2u);
    EXPECT_EQ(find_stray_merge(section({label, merge})), 2u);
}

// The branch's condition is often emitted after its merge was asked for.
TEST(ModuleIds, TheBuilderKeepsAMergeForItsBranch) {
    SpirvCompute b;
    b.begin(1);
    const uint32_t then = b.id(), after = b.id();
    b.emit_selmerge(after);
    b.emit_condbranch(b.ucmp(Op_IEqual, b.ibin(Op_IAdd, b.gidx, b.gidx), b.uconst(3)), then,
                      after);
    b.emit_label(then);
    b.emit_branch(after);
    b.emit_label(after);
    EXPECT_FALSE(find_stray_merge(b.code));
}

TEST(ModuleIds, ALiteralMayBeZero) {
    const std::vector<std::vector<uint32_t>> valid = {
        words(Op_Constant, {5, 6, 0}),
        words(Op_CompositeExtract, {5, 6, 7, 0}),
        words(Op_Decorate, {5, Dec_Location, 0}),
        words(Op_MemberDecorate, {5, 0, Dec_Offset, 0}),
        words(Op_TypeInt, {5, 32, 0}),
        words(Op_TypeImage, {5, 6, 1, 0, 0, 0, 1, 0}),
        words(Op_TypePointer, {5, SC_UniformConstant, 6}),
        words(Op_Variable, {5, 6, SC_UniformConstant}),
        words(Op_Function, {5, 6, FC_None, 7}),
        words(Op_EntryPoint, {Exec_Vertex, 6, 0x6e69616d, 0, 9}),
        words(Op_SelectionMerge, {5, 0}),
        words(Op_LoopMerge, {5, 6, 0}),
        words(Op_Switch, {5, 6, 0, 7, 1, 8}),
        words(Op_GroupNonUniformIAdd, {5, 6, 7, 0, 8}),
        words(68 /*OpArrayLength*/, {5, 6, 7, 0}),
        words(Op_Return, {}),
    };
    for (const auto& section : valid) EXPECT_FALSE(find_zero_id_operand(section)) << section[0];
}

TEST(ModuleIds, FinishRefusesByNameAndGuestPc) {
    prosper::test::ir::LoweringFixture t;
    auto& b = t.b;
    b.mark_guest_pc(7);
    b.ibin(Op_IAdd, b.uconst(1), b.uconst(2));
    b.mark_guest_pc(9);
    b.ibin(Op_IAdd, b.uconst(1), 0);
    b.mark_guest_pc(11);
    // A variable made late is inserted before all of this code and moves it.
    uint32_t pointer_type = 0;
    for (int i = 0; i < 4; ++i) b.function_var(b.t_u32, pointer_type);
    TerminalRejectCapture capture;
    EXPECT_TRUE(b.finish().empty());
    EXPECT_NE(
        terminal_reasons(capture.take()).find("reason=emitted-zero-id pc=9 spirv-op=128 operand=4"),
        std::string::npos);
}

TEST(ModuleIds, APixelShaderFetchesWithItsOwnElementIndex) {
    const auto table = fetch_table(VertexFetchIndexMode::Automatic);
    const auto v0 = fetching_fragment(0), v5 = fetching_fragment(5);
    const auto module = recompile_fragment(v0.data(), v0.size(), &table);
    ASSERT_FALSE(module.empty());   // finish() refuses a load from an index it never declared
    // The register that holds the index has no meaning of its own outside a vertex shader.
    EXPECT_EQ(module, recompile_fragment(v5.data(), v5.size(), &table));
}

TEST(ModuleIds, ADrawIndexOutsideAVertexShaderIsRefused) {
    const auto code = fetching_fragment(0);
    for (const auto mode : {VertexFetchIndexMode::Vertex, VertexFetchIndexMode::Instance}) {
        const auto table = fetch_table(mode);
        TerminalRejectCapture capture;
        EXPECT_TRUE(recompile_fragment(code.data(), code.size(), &table).empty());
        const auto reasons = terminal_reasons(capture.take());
        EXPECT_NE(reasons.find("draw-index-fetch-outside-vertex-stage"), std::string::npos)
            << reasons;
    }
}
