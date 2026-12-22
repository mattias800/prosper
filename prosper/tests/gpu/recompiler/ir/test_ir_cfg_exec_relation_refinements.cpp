// Step 7b identity recovery: every new read has a matching refusal mutation and a per-lane
// execution witness. The loops are admitted native-wave loops; no static induction is consumed.
#include "gpu/recompiler/ir/cfg/exec_relation_consumer.hpp"
#include "gpu/recompiler/ir/cfg/dispatch_blocks.hpp"
#include "gpu/recompiler/bpermute_spirv_oracle.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/ir/cfg_streams.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <gtest/gtest.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ios>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::gpu::ir::cfg;
using namespace prosper::test::cfg_streams;
namespace {
constexpr uint32_t kCmpx = 0x7DA80702u;
constexpr uint32_t kWrite = 0x7E280302u;   // v20 = v2
constexpr uint32_t kFresh = 0x7D880714u;   // v_cmp_gt_u32 vcc,v20,v3
constexpr uint32_t kRead = 0x02022901u;   // v_cndmask_b32 v1,v1,v20,vcc

std::vector<uint32_t> saved_loop() {
    // Save G; a one-iteration native-wave loop narrows to zero; restore G from the saved pair.
    // The loop carries the saved mask through a fresh Bool phi although its guest value is G.
    return {0xBE8E047Eu, 0x7E2A0281u,       0x7DAA2A80u, sopp(kExecz, 2),
            0x7E2A0280u, sopp(kBranch, -4), 0xBEFE040Eu};
}
std::vector<uint32_t> saved_copy() {
    std::vector<uint32_t> out{kWrite};
    const auto loop = saved_loop();
    out.insert(out.end(), loop.begin(), loop.end());
    out.insert(out.end(), {kFresh, kRead});
    return out;
}
std::vector<uint32_t> id_churn(uint32_t flag) {
    // Load the uniform condition at runtime so scalar folding cannot remove either merge arm.
    // Binding 3 starts with S0[0]=0 and S0[1]=1; flag selects which arm executes.
    // s_buffer_load_dword s20,s[8:11],flag*4; s_waitcnt lgkmcnt(0); s_cmp_eq_u32 s20,0.
    std::vector<uint32_t> out{kWrite, 0xF4200504u, 0xFA000000u | (flag * 4u),
                              0xBF8CC07Fu, 0xBF068014u, 0u};
    const auto loop = saved_loop();
    out.insert(out.end(), loop.begin(), loop.end());
    const size_t jump = out.size();
    out.push_back(0);
    const size_t otherwise = out.size();
    out.push_back(kNop);
    out[5] = sopp(kScc0, static_cast<int>(otherwise) - 6);
    out[jump] = sopp(kBranch, static_cast<int>(out.size() - jump - 1));
    out.insert(out.end(), {kFresh, kRead});
    return out;
}
std::vector<uint32_t> dispatcher_reload() {
    // Crossed VCC regions require the dispatcher. At the final case, save its reloaded G in s14,
    // write v20 under the other saved view s16 of G, then restore the case-entry view for the read.
    return {0xBE90047Eu,    0x7E2C0280u, 0x7E2E0280u,      0x7E300280u, 0x7E320280u, 0x7D842F16u,
            sopp(kVccz, 3), 0x7D842F16u, sopp(kVccz, 2),   0x7E2C0281u, 0x7E2E0281u, 0x7D842F16u,
            sopp(kVccz, 2), 0x7E300281u, sopp(kBranch, 1), 0x7E320281u, 0xBE8E047Eu, 0xBEFE0410u,
            kWrite,         0xBEFE040Eu, kFresh,           kRead};
}

struct Compiled {
    std::vector<uint32_t> module;
    std::string reason;
};
Compiled compile(const prosper::test::ir::LaneProgram& p) {
    const auto address = prosper::test::ir::lane_harness_address();
    auto module = recompile_compute(p.code.data(), p.code.size(), &p.table, p.config,
                                    {RecompileDiagnosticStage::Compute, address});
    return {std::move(module), last_terminal_reject_reason(address)};
}
bool has_opcode(const std::vector<uint32_t>& module, uint32_t op) {
    for (size_t i = 5; i < module.size();) {
        const uint32_t width = module[i] >> 16;
        if (!width || width > module.size() - i) return false;
        if ((module[i] & 0xffffu) == op) return true;
        i += width;
    }
    return false;
}
void execute(const std::vector<uint32_t>& module, uint32_t wave) {
    const auto in = prosper::test::ir::lane_inputs(0x7143u, wave);
    std::vector<uint32_t> buffer;
    for (const auto* array : {&in.s0, &in.s1, &in.old_d})
        buffer.insert(buffer.end(), array->begin(), array->end());
    for (bool active : in.active) buffer.push_back(active ? 1u : 0u);
    bpermute_oracle::Interpreter vm(module);
    vm.native_subgroup_width = wave;
    const auto out = vm.run_buffers(wave, {{3, buffer}}, 3);
    ASSERT_TRUE(vm.error.empty()) << vm.error;
    ASSERT_GE(out.size(), wave);
    size_t inactive = 0, selected = 0;
    for (size_t lane = 0; lane < wave; ++lane) {
        inactive += !in.active[lane];
        const bool choose = in.active[lane] && in.s0[lane] > in.s1[lane];
        selected += choose;
        EXPECT_EQ(out[lane], choose ? in.s0[lane] : in.old_d[lane]) << "lane " << lane;
    }
    EXPECT_GT(selected, 0u);
    EXPECT_GT(inactive, 0u);
    EXPECT_LT(inactive, wave);
}
void export_module(const std::vector<uint32_t>& module, const std::string& name, uint32_t wave) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): fixed at process launch, never changed by a test.
    const char* configured = std::getenv("PROSPER_IR_WITNESS_DIR");
    if (!configured) return;
    const std::filesystem::path root(configured);
    std::filesystem::create_directories(root);
    std::ofstream output(root / ("exec-identity-" + name + "-wave" + std::to_string(wave) + ".spv"),
                         std::ios::binary);
    output.write(reinterpret_cast<const char*>(module.data()),
                 static_cast<std::streamsize>(module.size() * sizeof(uint32_t)));
    output.close();
    ASSERT_TRUE(output.good());
}

void witness(const std::vector<uint32_t>& body, const std::string& name, ExecIdentityKind kind,
             ExecRelationCapture::Mode mutation, uint32_t wave, bool newly_accepted = true) {
    // The absent scalar produces HARD lanes. A subsequent full-word write defines G only. This
    // prevents the arbitrary-launch-value rule from accepting the read when its relation is removed.
    std::vector<uint32_t> words{0x7E28021Eu};   // v_mov_b32 v20,s30 (not supplied)
    words.insert(words.end(), body.begin(), body.end());
    auto p = prosper::test::ir::lane_program(words, wave, wave);
    p.config.native_subgroup_size = wave;
    const auto at = std::find(p.code.begin(), p.code.end(), kFresh);
    ASSERT_NE(at, p.code.end());
    const std::string read_pc = "pc=" + std::to_string(at - p.code.begin()) + " ";
    ExecRelationCapture observed;
    const auto result = compile(p);
    ASSERT_FALSE(result.module.empty()) << result.reason;
    EXPECT_EQ(has_opcode(result.module, 251), kind == ExecIdentityKind::DispatchReload);
    execute(result.module, wave);
    export_module(result.module, name, wave);
    const bool witnessed =
        std::any_of(observed.refinements().begin(), observed.refinements().end(),
                    [&](const ExecIdentityRead& read) {
                        return read.kind == kind && read.admitted &&
                               read.pc == static_cast<uint32_t>(at - p.code.begin());
                    });
    EXPECT_EQ(witnessed, newly_accepted);
    ExecRelationCapture removed(mutation);
    const auto without = compile(p);
    if (!newly_accepted) {
        EXPECT_EQ(without.module, result.module);
        return;
    }
    EXPECT_TRUE(without.module.empty());
    EXPECT_NE(without.reason.find("fabricated-fresh-mask-source"), std::string::npos)
        << without.reason;
    EXPECT_NE(without.reason.find(read_pc), std::string::npos) << without.reason;
    ExecRelationCapture old(ExecRelationCapture::Mode::Withhold);
    const auto legacy = compile(p);
    EXPECT_TRUE(legacy.module.empty());
    EXPECT_NE(legacy.reason.find(read_pc), std::string::npos) << legacy.reason;
}

TEST(IrExecRelationRefinements, SavedExecMoveNeedsTheIdentityAtTheRead) {
    for (uint32_t wave : {32u, 64u})
        witness(saved_copy(), "saved-copy", ExecIdentityKind::SavedCopy,
                ExecRelationCapture::Mode::DropSavedCopy, wave);
}
TEST(IrExecRelationRefinements, IfElseIdChurnNeedsTheIdentityAtTheRead) {
    for (uint32_t wave : {32u, 64u})
        for (uint32_t flag : {0u, 1u})
            witness(id_churn(flag), "churn-" + std::to_string(flag), ExecIdentityKind::IdChurn,
                    ExecRelationCapture::Mode::DropIdChurn, wave);
}
TEST(IrExecRelationRefinements, DispatcherReloadNeedsTheIdentityAtTheRead) {
    // Wave64 already has the id relation and remains an accepted byte-identical control.
    for (uint32_t wave : {32u, 64u})
        witness(dispatcher_reload(), "reload", ExecIdentityKind::DispatchReload,
                ExecRelationCapture::Mode::DropReload, wave, wave == 32);
}

TEST(IrExecRelationRefinements, StaticSubsetChainsCannotSupplyANewAnswer) {
    const auto ins = walk({kCmpx, kCmpx, kEndpgm});
    SpirvCompute b;
    RegState rs;
    ExecRelationScope scope(b);
    scope.begin_program(build_guest_cfg(ins, SplitPolicy{}), ins, false);
    rs.exec = 10;
    scope.observe(b, rs, ins[0], false);
    rs.exec = 20;
    scope.observe(b, rs, ins[0], true);
    rs.exec = 30;
    scope.observe(b, rs, ins[1], true);
    ASSERT_EQ(scope.within(30, 10), true);
    EXPECT_FALSE(guarded_exec_within(30, 10, false));
}
TEST(IrExecRelationRefinements, UnadmittedLoopInductionCannotSupplyANewAnswer) {
    // This back edge lacks the canonical exit the emitter requires. The static pass still has
    // its general induction, but the consumer must not turn that subset into a new answer.
    const auto ins = walk({kNop, kCmpx, sopp(kBranch, -2), kEndpgm});
    SpirvCompute b;
    RegState rs;
    ExecRelationScope scope(b);
    scope.begin_program(build_guest_cfg(ins, SplitPolicy{}), ins, false);
    rs.exec = 10;
    scope.observe(b, rs, ins[0], false);
    rs.exec = 20;
    scope.observe(b, rs, ins[1], false);
    ASSERT_EQ(scope.within(20, 10), true);
    EXPECT_FALSE(guarded_exec_within(20, 10, false));
}
TEST(IrExecRelationRefinements, WqmCopyRemainsEqualityGuarded) {
    const auto ins = walk({kCmpx, 0xBEFE0A7Eu, kEndpgm});
    SpirvCompute b;
    RegState rs;
    ExecRelationScope scope(b);
    scope.begin_program(build_guest_cfg(ins, SplitPolicy{}), ins, false);
    rs.exec = 10;
    scope.observe(b, rs, ins[0], false);
    rs.exec = 20;
    scope.observe(b, rs, ins[0], true);
    rs.exec = 30;
    scope.observe(b, rs, ins[1], true);
    ASSERT_EQ(scope.within(30, 20), true);
    EXPECT_FALSE(guarded_exec_within(30, 20, false));
    // A later nested emission must also retain the policy of the enclosing WQM program.
    const auto clean = walk({kCmpx, 0xBEFE047Eu, kEndpgm});
    ExecRelationScope child(b);
    child.begin_program(build_guest_cfg(clean, SplitPolicy{}), clean, false);
    rs.exec = 40;
    child.observe(b, rs, clean[0], false);
    rs.exec = 50;
    child.observe(b, rs, clean[0], true);
    rs.exec = 60;
    child.observe(b, rs, clean[1], true);
    ASSERT_EQ(child.within(60, 50), true);
    EXPECT_FALSE(guarded_exec_within(60, 50, false));
}
TEST(IrExecRelationRefinements, ForeignBuildersAndReusedIdsCannotSupplyANewIdentity) {
    const auto ins = walk({kCmpx, 0xBEFE047Eu, kEndpgm});
    SpirvCompute b, foreign;
    RegState rs;
    ExecRelationScope scope(b);
    scope.begin_program(build_guest_cfg(ins, SplitPolicy{}), ins, false);
    rs.exec = 10;
    scope.observe(b, rs, ins[0], false);
    b.next_id = 100;
    rs.exec = 20;
    scope.observe(b, rs, ins[0], true);
    rs.exec = 30;
    scope.observe(b, rs, ins[1], true);
    ASSERT_TRUE(guarded_exec_within(30, 20, false));
    auto missing = ins[1];
    missing.pc = 99;
    scope.observe(b, rs, missing, true);
    EXPECT_FALSE(guarded_exec_within(30, 20, false));
    scope.observe(b, rs, ins[1], true);
    ASSERT_TRUE(guarded_exec_within(30, 20, false));
    scope.observe(foreign, rs, ins[1], true);
    EXPECT_FALSE(guarded_exec_within(30, 20, false));
    b.next_id = 50;
    scope.observe(b, rs, ins[1], true);
    EXPECT_FALSE(guarded_exec_within(30, 20, false));
}
TEST(IrExecRelationRefinements, UnmatchedDispatcherDisablesIdentitiesInItsCaller) {
    const auto ins = walk({kCmpx, 0xBEFE047Eu, kEndpgm});
    SpirvCompute b;
    RegState rs;
    ExecRelationScope outer(b);
    outer.begin_program(build_guest_cfg(ins, SplitPolicy{}), ins, false);
    rs.exec = 10;
    outer.observe(b, rs, ins[0], false);
    rs.exec = 20;
    outer.observe(b, rs, ins[0], true);
    rs.exec = 30;
    outer.observe(b, rs, ins[1], true);
    ASSERT_TRUE(guarded_exec_within(30, 20, false));
    {
        ExecRelationScope inner(b);
        const auto literal = walk({sopp(kScc1, 1), kSMovS0Zero, kSMovS0Zero, sopp(kScc0, -3),
                                   sopp(kVccz, 1), 0xBE8003FFu, 7u, kEndpgm});
        std::vector<uint32_t> starts{0, 1, 2, 4, 5, 6, 7};
        std::vector<std::vector<uint32_t>> successors(starts.size());
        SplitPolicy policy;
        policy.split_at_services = true;
        DispatchBlocksCapture capture;
        EXPECT_FALSE(adopt_guest_cfg_blocks(literal, policy, starts, successors));
        ASSERT_EQ(capture.records().size(), 1u);
        EXPECT_EQ(capture.records()[0].difference, "block 5 starts at pc 6, guest cfg pc 7");
    }
    EXPECT_FALSE(guarded_exec_within(30, 20, false));
}
}   // namespace
