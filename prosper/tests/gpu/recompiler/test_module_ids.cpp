// A finished module may only name ids that were made; finish() refuses any other by name.
#include "gpu/recompiler/ir/lowering_fixture.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/spirv/module_ids.hpp"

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
