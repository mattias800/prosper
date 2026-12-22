// Compute DPP source values must retain FI0 zeroing and BC0 destination preservation.
#include "gpu/recompiler/ir/dpp16_source_cases.hpp"
#include "gpu/recompiler/bpermute_spirv_oracle.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/ir/builder.hpp"
#include "gpu/recompiler/ir/eval_lanes.hpp"
#include "gpu/recompiler/ir/lower/vector_dpp_source_lowering.hpp"
#include "gpu/recompiler/ir/ir.hpp"
#include "gpu/recompiler/ir/ops/vector_dpp_source.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <gtest/gtest.h>
#include <optional>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {
using namespace prosper::gpu;
namespace cases = prosper::test::ir::dpp16_source;
namespace ir = prosper::gpu::ir;
void check(const cases::Case& c) {
    const auto p = cases::program(c);
    const auto module = recompile_compute(p.code.data(), p.code.size(), &p.table, p.config);
    ASSERT_FALSE(module.empty());
    bool shuffled = false;
    for (std::size_t pc = 5; pc < module.size();) {
        const uint32_t words = module[pc] >> 16u;
        ASSERT_NE(words, 0u);
        shuffled |= (module[pc] & 0xffffu) == Op_GroupNonUniformShuffle;
        pc += words;
    }
    EXPECT_TRUE(shuffled);
    for (uint32_t mask : {0u, 1u, 2u}) {
        bpermute_oracle::Interpreter vm(module);
        vm.native_subgroup_width = c.wave;
        const auto in = cases::inputs(c, mask);
        auto got = vm.run_buffers(c.wave, {{3, cases::buffer(in)}}, 3);
        ASSERT_TRUE(vm.error.empty()) << vm.error;
        got.resize(c.wave);
        EXPECT_EQ(got, cases::expected(c, in));
        ir::Block block;
        ir::Builder builder(block);
        const auto source = builder.input(ir::Type::U32), active = builder.input(ir::Type::Bool);
        ir::Value transformed;
        std::optional<ir::Value> in_bounds;
        if (c.control >= 0x111) {
            const auto row =
                ir::dpp_row_shr_source(builder, source, active, c.control - 0x110, c.bound);
            transformed = row.word;
            in_bounds = row.in_bounds;
        } else {
            transformed = ir::dpp_quad_source(builder, source, active, c.control);
        }
        std::vector<ir::InvocationInputs> inputs;
        inputs.reserve(c.wave);
        for (uint32_t lane = 0; lane < c.wave; ++lane)
            inputs.push_back({in.s0[lane], uint32_t(in.active[lane])});
        const auto evaluated = ir::evaluate_lanes(block, inputs);
        auto lowered = in;
        for (uint32_t lane = 0; lane < c.wave; ++lane) {
            ASSERT_TRUE(evaluated[lane][transformed.index].has_value());
            lowered.s0[lane] = evaluated[lane][transformed.index].value_or(0);
            if (in_bounds && !c.bound)
                lowered.active[lane] =
                    in.active[lane] && evaluated[lane][in_bounds->index].value_or(0);
        }
        // Identity DPP leaves only the hand-worked ALU combiner; SRC0 now comes from IR eval.
        const cases::Case identity{c.wave, 0xe4, c.op, true};
        EXPECT_EQ(got, cases::expected(identity, lowered));
    }
}
TEST(IrDppSourceExecution, RowShiftControlBeforeValueMigration) {
    for (uint32_t wave : {32u, 64u})
        for (bool bound : {false, true}) check({wave, 0x111, cases::Op::Mov, bound});
}
TEST(IrDppSourceExecution, QuadControlBeforeValueMigration) {
    for (uint32_t wave : {32u, 64u}) check({wave, 0xb1, cases::Op::Mov, true});
}
TEST(IrDppSourceExecution, EveryRowCombinerMatchesEvalAndIsa) {
    for (const auto& c : cases::cases()) {
        if (c.control < 0x111) continue;
        SCOPED_TRACE(::testing::Message()
                     << c.wave << ':' << c.control << ':' << int(c.op) << ':' << c.bound);
        check(c);
    }
}
TEST(IrDppSourceExecution, EveryQuadCombinerMatchesEvalAndIsa) {
    for (const auto& c : cases::cases()) {
        if (c.control >= 0x111) continue;
        SCOPED_TRACE(::testing::Message()
                     << c.wave << ':' << c.control << ':' << int(c.op) << ':' << c.bound);
        check(c);
    }
}
// The pixel-shader form has no compute program to run it, so the definition is emitted into a compute
// module of one wave. A lane with no source keeps its own word and reports that it has none.
TEST(IrDppSourceExecution, FragmentRowShiftReportsLanesWithoutASource) {
    constexpr uint32_t kLanes = 64;
    const auto word = [](uint32_t lane) { return 0x40000000u + lane * 0x10001u; };
    const auto active = [](uint32_t lane) { return lane % 5 != 2; };
    for (uint32_t shift : {1u, 2u, 4u, 8u, 15u}) {
        SpirvCompute b;
        b.begin(4, nullptr, kLanes, 1, 1, kLanes, 0, true, true);
        const uint32_t lane_id = b.linear_localid;
        const uint32_t source =
            b.ibin(Op_IAdd, b.uconst(0x40000000u), b.ibin(Op_IMul, lane_id, b.uconst(0x10001u)));
        const uint32_t exec =
            b.ucmp(Op_INotEqual, b.ibin(Op_UMod, lane_id, b.uconst(5)), b.uconst(2));
        const auto got = ir::emit_dpp_fragment_row_shr_source(b, source, exec, shift);
        b.store_output_word(got.word, 2, 0, b.btrue());
        b.store_output_word(b.sel(got.in_bounds, b.uconst(1), b.uconst(0)), 2, 1, b.btrue());
        bpermute_oracle::Interpreter vm(b.finish());
        vm.native_subgroup_width = kLanes;
        const auto out =
            vm.run_buffers(kLanes, {{1, std::vector<uint32_t>(std::size_t(2) * kLanes)}}, 1);
        ASSERT_TRUE(vm.error.empty()) << vm.error;
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
            const bool sourced = lane % 16 >= shift && active(lane - shift);
            EXPECT_EQ(out[std::size_t(2) * lane], word(sourced ? lane - shift : lane))
                << "shift " << shift << " lane " << lane;
            EXPECT_EQ(out[std::size_t(2) * lane + 1], uint32_t(sourced))
                << "shift " << shift << " lane " << lane;
        }
    }
}
TEST(IrDppSourceExecution, FetchInactiveOneAndRowConversionRemainRefused) {
    for (uint32_t wave : {32u, 64u}) {
        for (uint32_t control : {0x111u, 0xb1u}) {
            const auto p = cases::program({wave, control, cases::Op::Mov, true}, true);
            EXPECT_TRUE(
                recompile_compute(p.code.data(), p.code.size(), &p.table, p.config).empty());
        }
        const auto p = cases::program({wave, 0x111, cases::Op::Cvt, true});
        EXPECT_TRUE(recompile_compute(p.code.data(), p.code.size(), &p.table, p.config).empty());
    }
}
}   // namespace
