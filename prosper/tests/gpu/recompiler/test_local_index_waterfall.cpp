// #5497: a once-through local index waterfall may read a word defined only in its
// current EXEC cohort. The scalar temporary must not invent an undefined lane.
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_native_fragment_collectives.hpp"
#include "gpu/recompiler/spirv/fragment_reconvergence.hpp"
#include "gpu/recompiler/rdna2_cfg_local_index_waterfall.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "bpermute_spirv_oracle.hpp"
#include "gpu/recompiler/rdna2_cfg_scalar_sources.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"
#include "gpu/recompiler/rdna2_saved_mask_words.hpp"
#include "gpu/recompiler/rdna2_scalar_exec_scopes.hpp"

#include <gtest/gtest.h>
#include <cstdint>
#include <cstddef>
#include <string>
#include <utility>
#include <unordered_set>
#include <vector>

namespace {
using namespace prosper::gpu;

std::vector<uint32_t> program() {
    return {
        0x7e000f00u,                 // v0 = uint(FragCoord.x)
        0x7e4a02ffu, 0x40400000u,    // v37 = 3.0, retained outside the body
        0x7e0802ffu, 0x3f800000u,    // v4 = 1.0
        0x7e1002ffu, 0x40000000u,    // v8 = 2.0
        0x7da6009fu,                 // EXEC = (31 <= v0), includes both Wave64 halves
        0xbea0047eu,                 // saved cohort s[32:33] = EXEC
        0xbea4047eu,                 // remaining s[36:37] = EXEC
        0x36420081u,                 // v33 = v0 & 1
        0x34444282u,                 // v34 = v33 << 2, local indices 0 or 4
        0x7e060522u,                 // L: s3 = readfirstlane(v34)
        0x7da44403u,                 // EXEC &= (s3 == v34)
        0xbefc0303u,                 // M0 = s3
        0x7e4a8704u,                 // v37 = VGPR[4 + M0]
        0x8aa47e24u,                 // remaining &= ~EXEC
        0xbefe0424u,                 // EXEC = remaining
        0xbf85fff9u,                 // s_cbranch_scc1 L
        0xbefe0420u,                 // restore cohort
        0xbefc0380u,                 // M0 = 0; index s3 is dead
        0xf800180fu, 0x25252525u,    // export v37 to every colour component
        0xbf810000u,
    };
}

std::vector<uint32_t> compile(const std::vector<uint32_t>& code, uint64_t address) {
    PixelSystemInputMapping inputs;
    inputs.ena = inputs.addr = 1u << 8; // genuine varying FragCoord.x
    return recompile_fragment(code.data(), code.size(), nullptr, &inputs, UINT32_MAX, nullptr,
                              false, {RecompileDiagnosticStage::Fragment, address});
}

uint32_t latch(const std::vector<uint32_t>& code) {
    std::vector<Rdna2Inst> ins;
    if (rdna2_walk(code.data(), code.size(), ins) != code.size()) return UINT32_MAX;
    return local_index_waterfall_latch(ins, 12);
}

// The oracle executes a compute transport with fragment ALU policy. Guest input
// v0 has exactly float(lane), and the three stored words expose v37, EXEC and VCC.
// The public fragment compiler above separately checks the real input/export shell.
std::vector<uint32_t> emitted_body(const std::vector<uint32_t>& code, uint32_t& refused_pc) {
    std::vector<Rdna2Inst> ins;
    if (rdna2_walk(code.data(), code.size(), ins) != code.size()) return {};
    SpirvCompute b;
    b.native_subgroup_size = 64;
    b.begin(4, nullptr, 64, 1, 1, 64, 0, true, true);
    b.is_compute = false;
    b.is_fragment = true;
    b.saved_mask_original_words = code;
    RegState rs;
    rs.exec = b.btrue();
    rs.vcc = b.ucmp(Op_ULessThan, b.localid_comp[0], b.uconst(17));
    rs.scc = b.bfalse();
    rs.vreg[0] = b.cvt_u2f(b.localid_comp[0]);
    rs.max_vgpr = 37;
    seed_vector_word_definedness(rs, ins, true, 64);
    const uint32_t back = local_index_waterfall_latch(ins, 12);
    if (back == UINT32_MAX) return {};
    const std::unordered_set<uint32_t> safe{back};
    for (const auto& in : ins) {
        if (in.fmt == Rdna2Format::EXP || in.is_end) break;
        prepare_saved_mask_word_write(b, rs, in);
        const auto before = snapshot_saved_b64_masks(b, rs, in);
        bool ok = true;
        if (!emit_alu(b, rs, in, ok, true, &safe) || !ok) {
            refused_pc = in.pc;
            return {};
        }
        record_scalar_write(rs, in, false, before);
        retain_saved_mask_words(b, rs, in);
    }
    b.store_output_word(rs.vreg.at(37), 3, 0);
    b.store_output_word(b.sel(rs.exec, b.uconst(1), b.uconst(0)), 3, 1);
    b.store_output_word(b.sel(rs.vcc, b.uconst(1), b.uconst(0)), 3, 2);
    return b.finish();
}
} // namespace

TEST(LocalIndexWaterfall, CurrentCohortIndexReachesTheFragmentExport) {
    EXPECT_FALSE(compile(program(), 0x5497030100ull).empty())
        << last_terminal_reject_reason(0x5497030100ull);
}

TEST(LocalIndexWaterfall, NeverWrittenIndexStillRefusesAtThePredicate) {
    auto code = program();
    code[11] = 0x7e440227u;   // v34 = unsupplied s39; the actual index relay still reads it
    EXPECT_TRUE(compile(code, 0x5497030200ull).empty());
    EXPECT_NE(
        last_terminal_reject_reason(0x5497030200ull).find("fabricated-fresh-mask-source pc=13"),
        std::string::npos);
}

TEST(LocalIndexWaterfall, EveryLaneSelectsItsOwnBankAndPreservesInactiveWordsAndVcc) {
    uint32_t refused = UINT32_MAX;
    const auto module = emitted_body(program(), refused);
    ASSERT_FALSE(module.empty()) << "refused at PC " << refused;
    bpermute_oracle::Interpreter vm(module);
    vm.native_subgroup_width = 64;
    const auto result =
        vm.run_buffers(64, {{1, std::vector<uint32_t>(std::size_t{64} * 3, 0xdeadbeefu)}}, 1);
    ASSERT_TRUE(vm.error.empty()) << vm.error;
    ASSERT_EQ(result.size(), 64u * 3);
    for (uint32_t lane = 0; lane < 64; ++lane) {
        const uint32_t value = lane < 31 ? 0x40400000u : lane % 2 ? 0x40000000u : 0x3f800000u;
        const size_t at = static_cast<size_t>(lane) * 3;
        EXPECT_EQ(result[at], value) << "bank/old word, lane " << lane;
        EXPECT_EQ(result[at + 1], lane >= 31 ? 1u : 0u) << "EXEC, lane " << lane;
        EXPECT_EQ(result[at + 2], lane < 17 ? 1u : 0u) << "VCC, lane " << lane;
    }
}

// Sonic CrossWorlds reads several banks in a row: the next loop over the same lanes reuses the index
// register and takes its remaining lanes from the saved mask instead of from EXEC.
std::vector<uint32_t> chained_program() {
    auto code = program();
    const std::vector<uint32_t> second{
        0xbea40420u,   // remaining = saved cohort
        0x7e060522u,   // L2: s3 = readfirstlane(v34)
        0x7da44403u, 0xbefc0303u,   // EXEC &= (s3 == v34); M0 = s3
        0x7e4a8704u,   // v37 = VGPR[4 + M0]
        0x8aa47e24u, 0xbefe0424u,   // remaining &= ~EXEC; EXEC = remaining
        0xbf85fff9u,   // s_cbranch_scc1 L2
        0xbefe0420u,   // restore cohort
    };
    code.insert(code.begin() + 20, second.begin(), second.end());
    return code;
}

TEST(LocalIndexWaterfall, ASecondLoopOverTheSameLanesIsProvenToo) {
    const auto matched = [](const std::vector<uint32_t>& code, uint32_t read_pc) {
        std::vector<Rdna2Inst> ins;
        rdna2_walk(code.data(), code.size(), ins);
        return local_index_waterfall(ins, read_pc).has_value();
    };
    const auto code = chained_program();
    EXPECT_TRUE(matched(code, 12));
    EXPECT_TRUE(matched(code, 21));
    EXPECT_FALSE(compile(code, 0x5497030800ull).empty())
        << last_terminal_reject_reason(0x5497030800ull);
    auto other_lanes = code;
    other_lanes[20] = 0xbea40422u;   // remaining = s[34:35], some other mask
    EXPECT_FALSE(matched(other_lanes, 21));
    auto stale = program();   // remaining = the old s[32:33], and only then s[32:33] = EXEC
    stale[8] = 0xbea40420u;
    stale[9] = 0xbea0047eu;
    ASSERT_TRUE(matched(program(), 12));
    EXPECT_FALSE(matched(stale, 12));
    auto narrowed = code;
    narrowed.insert(narrowed.begin() + 20, 0x7da6009fu);   // EXEC changes after the restore
    EXPECT_FALSE(matched(narrowed, 22));
}

TEST(LocalIndexWaterfall, MissingIndexCannotBecomeAnExecutedPredicate) {
    auto code = program();
    code[11] = 0xbf800000u;
    uint32_t refused = UINT32_MAX;
    EXPECT_TRUE(emitted_body(code, refused).empty());
    EXPECT_EQ(refused, 13u);
}

TEST(LocalIndexWaterfall, ClosedRegisterOnlyBodyHasOneLocalIteration) {
    EXPECT_EQ(latch(program()), 18u);
}

TEST(LocalIndexWaterfall, AReadOfTheScalarIndexAfterTheBodyInvalidatesTheProof) {
    auto code = program();
    code.insert(code.begin() + 21, 0xbe850303u); // s5 = s3, observable outside the body
    EXPECT_EQ(latch(code), UINT32_MAX);
}

TEST(LocalIndexWaterfall, CmpxPreservesVccSoAnOutsideDataReadCanRemainLive) {
    auto code = program();
    code.insert(code.begin() + 21, 0x7e4a026au); // v37 = VCC_LO
    EXPECT_EQ(latch(code), 18u);
}

TEST(LocalIndexWaterfall, DifferentCompareOrRestoredCohortDoesNotProveTheIndex) {
    for (const auto [at, word] : std::vector<std::pair<size_t, uint32_t>>{
             {13, 0x7da44203u}, // compares v33 instead of the RFL source v34
             {9, 0xbea40480u},  // remaining = 0, rather than the current EXEC cohort
             {19, 0xbefe0424u}, // restores the exhausted remainder, rather than saved EXEC
             {20, 0xbefc0303u}, // M0 retains the lane-varying scalar index
             {20, 0xbefc037cu}, // M0 = M0 also retains that index
         }) {
        auto code = program();
        code[at] = word;
        EXPECT_EQ(latch(code), UINT32_MAX) << "mutation at " << at;
    }
}

TEST(LocalIndexWaterfall, ABranchIntoTheBodyOrAnExecChangeAfterSavingInvalidatesIt) {
    auto code = program();
    code[7] = 0xbf820005u; // PC 7 enters the compare at PC 13 before the cohort saves
    EXPECT_EQ(latch(code), UINT32_MAX);
    code = program();
    code[10] = 0xbf880001u; // PC 10 targets the RFL at PC 12 inside the saved-cohort span
    EXPECT_EQ(latch(code), UINT32_MAX);
    code = program();
    code[10] = 0xbefe04c1u; // widen after the saved cohort
    EXPECT_EQ(latch(code), UINT32_MAX);
}

// The dispatcher drops a pixel program's waterfall branch as the structured body does, so there too
// each lane runs the loop's body once and has to find its own index in it. The module broadcasts
// other V_READFIRSTLANEs; the first lane's index here would leave out every lane with another one.
TEST(LocalIndexWaterfall, TheDispatcherRunsTheBodyForEveryIndex) {
    auto code = program();
    code[14] = 0xbe850303u;   // s5 = s3, so that the loop is not the closed form above
    code[15] = 0x7e4a0205u;   // v37 = s5
    std::vector<Rdna2Inst> ins;
    ASSERT_EQ(rdna2_walk(code.data(), code.size(), ins), code.size());
    const auto latches = waterfall_branches(ins);
    ASSERT_EQ(latches.size(), 1u);
    const std::unordered_set<uint32_t> safe{latches.begin(), latches.end()};
    bool collectives = true;
    const auto module = recompile_native_fragment_collectives(
        [&]() -> std::vector<uint32_t> {
            SpirvCompute b;
            b.native_subgroup_size = 64;
            b.begin(4, nullptr, 64, 1, 1, 64, 0, true, true);
            b.is_compute = false;
            b.is_fragment = true;
            b.guest_stage = GuestShaderStage::Fragment;
            b.physical_domain = PhysicalExecutionDomain::Invocation;
            b.saved_mask_original_words = code;
            RegState rs;
            rs.exec = b.btrue();
            rs.vcc = rs.scc = b.bfalse();
            rs.vreg[0] = b.cvt_u2f(b.localid_comp[0]);
            rs.max_vgpr = 37;
            seed_vector_word_definedness(rs, ins, true, 64);
            const auto store = [&](RegState& at_export, const Rdna2Inst&) {
                b.store_output_word(at_export.vreg.at(37), 3, 0);
                return true;
            };
            if (!emit_cfg_state_machine(b, rs, ins, safe, nullptr, true, false, store, code.data(),
                                        code.size()))
                return {};
            return b.finish();
        },
        collectives);
    ASSERT_FALSE(module.empty());
    bpermute_oracle::Interpreter vm(module);
    vm.native_subgroup_width = 64;
    const auto result =
        vm.run_buffers(64, {{1, std::vector<uint32_t>(std::size_t{64} * 3, 0xdeadbeefu)}}, 1);
    ASSERT_TRUE(vm.error.empty()) << vm.error;
    ASSERT_EQ(result.size(), 64u * 3);
    for (uint32_t lane = 0; lane < 64; ++lane)
        EXPECT_EQ(result[size_t{lane} * 3], lane < 31 ? 0x40400000u : (lane % 2) * 4) << lane;
}

TEST(LocalIndexWaterfall, MemoryOrScalarCopiesInsideTheBodyNeedAnotherProof) {
    for (const uint32_t word : {0xbe850303u, 0xbf800000u}) {
        auto code = program();
        code[15] = word; // a scalar copy, or no relative move at all
        EXPECT_EQ(latch(code), UINT32_MAX);
    }
    auto code = program();
    code.insert(code.begin() + 15, {0xe0302000u, 0x80020000u}); // buffer_load_dword
    code[20] = 0xbf85fff7u; // retain the same RFL branch target after the insertion
    EXPECT_EQ(latch(code), UINT32_MAX);
}

namespace {
struct HardCohort {
    SpirvCompute builder;
    RegState registers;
    ScalarSourceMarks source;
    Rdna2Inst read;
    HardCohort() {
        builder.is_fragment = true;
        builder.wave_size = 64;
        builder.saved_mask_original_words = program();
        read = rdna2_decode_one(builder.saved_mask_original_words.data() + 12, 1);
        read.pc = 12;
        registers.exec = 7;
        registers.exec_narrowed = true;
        registers.vector_wave_size = 64;
        registers.sreg[3] = 101;
        registers.sreg_merge_placeholder.insert(3);
        registers.vreg[1] = 201;
        source.placeholder = source.hard = source.arbitrary = source.scoped_complete_word = true;
        source.outside_exec = registers.exec;
    }
    void record(bool local = true) {
        record_scalar_exec_scope(registers, read, 3, false, source, false, local);
    }
    bool compare() {
        const uint32_t word = 0x7d840203u; // vcc = s3 == v1
        return fresh_mask_sources_defined(builder, registers, rdna2_decode_one(&word, 1));
    }
};
} // namespace

TEST(LocalIndexWaterfall, HardScalarViewNeedsTheExactOriginalFragmentRoute) {
    HardCohort cohort;
    EXPECT_TRUE(scalar_scope_local_index_waterfall(cohort.builder, cohort.read));
    auto changed = cohort.read;
    changed.src[0].value = 33;
    EXPECT_FALSE(scalar_scope_local_index_waterfall(cohort.builder, changed));
    cohort.builder.is_fragment = false;
    cohort.builder.is_compute = true;
    EXPECT_TRUE(scalar_scope_local_index_waterfall(cohort.builder, cohort.read));
    cohort.builder.is_compute = false;
    EXPECT_FALSE(scalar_scope_local_index_waterfall(cohort.builder, cohort.read));
    cohort.builder.is_compute = true;
    cohort.record(false);
    EXPECT_EQ(current_scalar_exec_scope(cohort.registers, 3), nullptr);
    EXPECT_FALSE(cohort.compare());
}

TEST(LocalIndexWaterfall, HardScalarViewCannotAuthenticateExpandedExec) {
    HardCohort cohort;
    cohort.record();
    const auto* scope = current_scalar_exec_scope(cohort.registers, 3);
    ASSERT_NE(scope, nullptr);
    EXPECT_FALSE(scope->arbitrary);
    EXPECT_TRUE(cohort.compare());
    cohort.registers.exec = 8;
    EXPECT_FALSE(cohort.compare());
}

TEST(LocalIndexWaterfall, HardScalarViewExpiresWithValuePhysicalBackingAndGlobalMarks) {
    for (int mutation = 0; mutation < 4; ++mutation) {
        HardCohort cohort;
        cohort.record();
        ASSERT_NE(current_scalar_exec_scope(cohort.registers, 3), nullptr);
        if (mutation == 0) cohort.registers.sreg[3] = 102;
        if (mutation == 1) cohort.registers.unavailable_saved_mask_words.insert(3);
        if (mutation == 2) cohort.registers.sreg_loop_blanket[3] = {blanket_root(5, 256)};
        if (mutation == 3) cohort.registers.sreg_memory_pattern.insert(3);
        EXPECT_EQ(current_scalar_exec_scope(cohort.registers, 3), nullptr) << mutation;
        if (mutation == 2) {
            // The original scalar policy admits a soft loop root and records its
            // back-edge obligation; invalidating this view must preserve that contract.
            EXPECT_TRUE(cohort.compare());
            EXPECT_TRUE(cohort.builder.loop_blanket_roots_read.contains(blanket_root(5, 256)));
        } else {
            EXPECT_FALSE(cohort.compare()) << mutation;
        }
    }
}

TEST(LocalIndexWaterfall, GeneralAgreementAndScalarRelaysCannotCreateHardViews) {
    HardCohort cohort;
    record_scalar_exec_scope(cohort.registers, cohort.read, 3, false, cohort.source, true);
    EXPECT_EQ(current_scalar_exec_scope(cohort.registers, 3), nullptr);
    const uint32_t word = 0xbe830303u;   // s3 = s3
    record_scalar_exec_scope(cohort.registers, rdna2_decode_one(&word, 1), 3, false, cohort.source,
                             false, true);
    EXPECT_EQ(current_scalar_exec_scope(cohort.registers, 3), nullptr);
    EXPECT_FALSE(cohort.compare());
}

TEST(LocalIndexWaterfall, IncompleteUnownedAndBallotSourcesCannotCreateHardViews) {
    for (int mutation = 0; mutation < 3; ++mutation) {
        HardCohort cohort;
        if (mutation == 0) cohort.source.scoped_complete_word = false;
        if (mutation == 1) cohort.source.outside_exec = 8;
        record_scalar_exec_scope(cohort.registers, cohort.read, 3, mutation == 2, cohort.source,
                                 false, true);
        EXPECT_EQ(current_scalar_exec_scope(cohort.registers, 3), nullptr) << mutation;
        EXPECT_FALSE(cohort.compare()) << mutation;
    }
}

TEST(LocalIndexWaterfall, ExistingTerminalTailInventoryParticipatesInIndexDeadness) {
    for (const bool reads_index : {false, true}) {
        HardCohort cohort;
        auto& code = cohort.builder.saved_mask_original_words;
        code.insert(code.begin() + 21, 0xbf850003u);   // branch past the first END
        code.push_back(reads_index ? 0xbe850303u : 0xbe850381u);   // tail s5 = s3 or 1
        code.push_back(0xbf810000u);
        auto& inventory = cohort.builder.saved_mask_liveness_instructions;
        for (uint32_t pc = 0; pc < code.size();) {
            auto in = rdna2_decode_one(code.data() + pc, code.size() - pc);
            ASSERT_NE(in.len_dwords, 0u);
            in.pc = pc;
            inventory.push_back(in);
            pc += in.len_dwords;
        }
        EXPECT_EQ(scalar_scope_local_index_waterfall(cohort.builder, cohort.read), !reads_index);
        inventory.clear();   // an unparsed target never proves deadness
        EXPECT_FALSE(scalar_scope_local_index_waterfall(cohort.builder, cohort.read));
    }
}

TEST(LocalIndexWaterfall, SdwaSelectionDoesNotProveThePlainIdentityCompare) {
    const auto code = program();
    for (const uint32_t pc : {12u, 13u, 15u}) {
        std::vector<Rdna2Inst> instructions;
        ASSERT_EQ(rdna2_walk(code.data(), code.size(), instructions), code.size());
        bool changed = false;
        for (auto& in : instructions) {
            if (in.pc != pc) continue;
            in.has_sdwa = true;   // independent of has_modifier in the decoded inventory
            changed = true;
        }
        ASSERT_TRUE(changed);
        EXPECT_EQ(local_index_waterfall_latch(instructions, 12), UINT32_MAX) << pc;
    }
}

// Mutation: replace an already exact local-index retry with the new general broadcast.
TEST(LocalIndexWaterfall, AnAlreadyAdmittedRetryRetainsItsExistingModuleContract) {
    auto code = program();
    // Same unloaded-only marker as the native READFIRST witness. Its VMOV creates real SSA;
    // the fixed READLANE comparison requests the retry independently of the waterfall.
    code.insert(code.begin(), {0x7e0e037fu, 0xd7600028u, 0x00010107u, 0x7d840e28u});
    PixelSystemInputMapping inputs{1u << 8, 1u << 8};
    inputs.parameter_launch = {true, 0};
    const auto module = recompile_fragment(code.data(), code.size(), nullptr, &inputs);
    ASSERT_FALSE(module.empty());
    EXPECT_GT(arbitrary_placeholder_reads(module).total(), 0u);
    EXPECT_EQ(fragment_spirv_reconvergence(module), FragmentReconvergence::None);
}

// #5518: GTA V reloads spilled scalars between the latch and the EXEC restore. V_READLANE_B32
// ignores EXEC, so it means the same on either side of the restore.
namespace {
constexpr size_t kRestore = 19;   // the program's s_mov_b64 exec, s[32:33]
constexpr uint32_t kReadlane = 0xd7600000u;   // v_readlane_b32 s<low byte>, v20, 3
constexpr uint32_t kV20Lane3 = 0x00010714u;
std::vector<uint32_t> reloading(uint32_t sgpr, uint32_t source = kV20Lane3, int count = 1) {
    auto code = program();
    for (int n = 0; n < count; ++n)
        code.insert(code.begin() + kRestore, {kReadlane | sgpr, source});
    return code;
}
}   // namespace

TEST(LocalIndexWaterfall, ScalarReloadsMayPrecedeTheExecRestore) {
    const uint32_t expected = latch(program());
    ASSERT_NE(expected, UINT32_MAX);
    EXPECT_EQ(latch(reloading(40)), expected);
    EXPECT_EQ(latch(reloading(3)), expected) << "the index register may take its next value";
    EXPECT_EQ(latch(reloading(40, kV20Lane3, 8)), expected);
}

TEST(LocalIndexWaterfall, AReloadThatTouchesTheWaterfallsOwnWordsInvalidatesIt) {
    EXPECT_EQ(latch(reloading(32)), UINT32_MAX) << "the saved EXEC";
    EXPECT_EQ(latch(reloading(33)), UINT32_MAX);
    EXPECT_EQ(latch(reloading(36)), UINT32_MAX) << "the remaining lanes";
    EXPECT_EQ(latch(reloading(37)), UINT32_MAX);
    EXPECT_EQ(latch(reloading(40, 0x00010725u)), UINT32_MAX) << "v37, which the body writes";
    EXPECT_EQ(latch(reloading(40, 0x00000d14u)), UINT32_MAX) << "a lane chosen by s6";
    EXPECT_EQ(latch(reloading(40, kV20Lane3, 9)), UINT32_MAX) << "past the bound";
}

TEST(LocalIndexWaterfall, AnImageReadBeforeM0IsReplacedMustNotUseTheIndex) {
    const auto sampling = [](uint32_t registers) {   // image_sample v[0:3], v[4:5], T#, S#
        auto code = program();
        code.insert(code.begin() + kRestore + 1, {0xf0800f08u, registers});
        return latch(code);
    };
    EXPECT_NE(sampling(0x00820004u), UINT32_MAX);   // s[8:15], s[16:19]
    EXPECT_EQ(sampling(0x00800004u), UINT32_MAX);   // s[0:7] holds the index s3
    EXPECT_EQ(sampling(0x00020004u), UINT32_MAX);   // the sampler s[0:3] does
}

TEST(LocalIndexWaterfall, ALaneReadEndsTheOldScalarsLifetime) {
    const auto dead = [](const std::vector<uint32_t>& code) {
        std::vector<Rdna2Inst> ins;
        EXPECT_EQ(rdna2_walk(code.data(), code.size(), ins), code.size());
        return sgpr_dead_at_merge(ins, 0, 5);
    };
    constexpr uint32_t use = 0xbe860305u;   // s_mov_b32 s6, s5
    EXPECT_FALSE(dead({use, 0xbf810000u}));
    EXPECT_TRUE(dead({kReadlane | 5u, kV20Lane3, use, 0xbf810000u}));
    EXPECT_TRUE(dead({0x7e0a0514u /* v_readfirstlane_b32 s5, v20 */, use, 0xbf810000u}));
    EXPECT_FALSE(dead({kReadlane | 4u, kV20Lane3, use, 0xbf810000u}));
}

TEST(LocalIndexWaterfall, AMissingOldDestinationSurvivesAnArbitraryRetry) {
    // v37 is never written before the waterfall, and a compare of the never-loaded v36 makes the
    // compiler retry with arbitrary values. Every lane that reads v37 was written by the body.
    auto code = program();
    code[1] = code[2] = 0xbf800000u;
    code.insert(code.begin() + 1, 0x7d844924u);   // v_cmp_eq_u32 vcc, v36, v36
    EXPECT_FALSE(compile(code, 0x5518020100ull).empty())
        << last_terminal_reject_reason(0x5518020100ull);
}

// Ninja Gaiden 4 lets M0 go after the waterfall, and the head of its next loop stands right behind the
// restore of EXEC. A branch there enters no part of the packet.
TEST(LocalIndexWaterfall, ALoopMayStartBehindTheExecRestore) {
    constexpr size_t kBehind = kRestore + 1;   // s_mov_b32 m0, 0
    constexpr uint32_t kBackToIt = 0xbf85fffeu;   // s_cbranch_scc1, to the instruction before it
    auto code = program();
    code.insert(code.begin() + kBehind + 1, kBackToIt);
    EXPECT_EQ(latch(code), UINT32_MAX) << "the packet ends with that move";
    code[kBehind] = 0xbf800000u;   // s_nop
    EXPECT_EQ(latch(code), latch(program()));
}
