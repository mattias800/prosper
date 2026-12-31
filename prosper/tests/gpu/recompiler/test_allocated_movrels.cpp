// The runtime bank must use its declared allocation and current VGPR0, not a zero fallback.
// Omitting the allocated lowering or the per-candidate Hard guard must redden these arms.
#include "bpermute_spirv_oracle.hpp"
#include "fixtures/allocated_movrels.hpp"
#include "fixtures/arbitrary_placeholder.hpp"
#include "fixtures/inactive_old_word_values.hpp"
#include "gpu/recompiler/rdna2_relative_vgpr_source.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_whole_lane_vgprs.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include <gtest/gtest.h>
#include <bit>
#include <cstdint>
#include <cstddef>
#include <memory>
#include <set>
#include <vector>
namespace {
using namespace prosper::gpu;
namespace fixture = prosper::test::allocated_movrels;
void execute(uint32_t offset, uint32_t wave, bool rewrite = false) {
    SCOPED_TRACE(offset);
    SCOPED_TRACE(wave);
    auto module = fixture::compile(offset, wave, rewrite);
    ASSERT_FALSE(module.empty());
    bpermute_oracle::Interpreter vm(module);
    vm.native_subgroup_width = wave;
    vm.supplied_push_constants = fixture::config(offset, wave).user_sgprs;
    const auto result = vm.run(wave, std::vector<uint32_t>(wave, 0xdeadbeefu));
    ASSERT_TRUE(vm.error.empty()) << vm.error;
    EXPECT_EQ(result, fixture::expected(offset, wave, rewrite));
}
// As if WRITELANE dropped the words of the lanes it does not name: the vertex shell still does.
std::vector<uint32_t> recompile_with_lost_words(const std::vector<uint32_t>& words,
                                                const ShaderResourceTable& resources,
                                                const ComputeShaderConfig& launch) {
    const WholeLaneWithholdForTest lost;
    return recompile_compute(words.data(), words.size(), &resources, launch);
}
void expect_output(const std::vector<uint32_t>& words, const ShaderResourceTable& resources,
                   const ComputeShaderConfig& launch, const std::vector<uint32_t>& expected) {
    constexpr uint64_t address = 0x5497b0a000ull;
    const auto module = recompile_compute(words.data(), words.size(), &resources, launch,
                                          {RecompileDiagnosticStage::Compute, address});
    ASSERT_FALSE(module.empty()) << last_terminal_reject_reason(address);
    bpermute_oracle::Interpreter vm(module);
    vm.native_subgroup_width = 64;
    vm.supplied_push_constants = launch.user_sgprs;
    const auto output = vm.run(64, std::vector<uint32_t>(64, 0xdeadbeefu));
    ASSERT_TRUE(vm.error.empty()) << vm.error;
    EXPECT_EQ(output, expected);
}
} // namespace
TEST(AllocatedMovrels, RuntimeOffsetsReadTheDeclaredBankAndOobVgprZero) {
    for (uint32_t wave : {32u, 64u})
        for (uint32_t offset : {0u, 1u, 6u, 8u, 22u, 23u, 255u, UINT32_MAX}) execute(offset, wave);
}
TEST(AllocatedMovrels, OutOfRangeUsesCurrentRatherThanLaunchVgprZero) {
    execute(23, 64, true);
    execute(UINT32_MAX, 32, true);
}
TEST(AllocatedMovrels, UserValuesDoNotSpecializeTheRuntimeChoice) {
    EXPECT_EQ(fixture::compile(0), fixture::compile(23));
}
TEST(AllocatedMovrels, UnknownAllocationCannotAuthorizeAnUnboundedIndex) {
    auto c = fixture::config(23);
    c.allocated_vgprs = 0;
    c.compute_pgm_rsrc1 = 0;   // the launch does not tell either
    const auto words = fixture::program();
    const auto resources = prosper::test::arbitrary_placeholder::table();
    EXPECT_TRUE(recompile_compute(words.data(), words.size(), &resources, c).empty());
}
TEST(AllocatedMovrels, ADeclaredAllocationCannotSupplyALostCandidate) {
    const auto resources = prosper::test::arbitrary_placeholder::table();
    auto c = fixture::config(1);
    c.user_sgprs[0] = 13;
    c.user_sgprs[4] = 1;
    const auto words = prosper::test::arbitrary_placeholder::relative_after_writelane();
    EXPECT_TRUE(recompile_with_lost_words(words, resources, c).empty());
    std::vector<uint32_t> expected(64, 7u);   // WRITELANE leaves the other lanes of v6 alone
    expected[0] = 13;
    expect_output(words, resources, c, expected);
    const auto provided = prosper::test::arbitrary_placeholder::relative_after_writelane(false);
    EXPECT_FALSE(recompile_compute(provided.data(), provided.size(), &resources, c).empty());
}
// Gollum's program also adds to a 3D image: three coordinates, and data that it reads.
TEST(AllocatedMovrels, AnImageAtomicsRegistersAreCounted) {
    const auto fits = [](uint32_t registers, uint32_t instruction = 0xf0440110u) {
        const std::vector<uint32_t> words{instruction, registers, 0xbf810000u};
        std::vector<Rdna2Inst> ins;
        rdna2_walk(words.data(), words.size(), ins);
        return allocated_vgpr_inventory_fits(ins, 24);
    };
    EXPECT_TRUE(fits(0x1710u)) << "v23, v[16:18]";
    EXPECT_FALSE(fits(0x1810u)) << "data past the bank";
    EXPECT_FALSE(fits(0x1016u)) << "the third coordinate past the bank";
    // RE Village loads with 16-bit coordinates: three of them take two registers.
    EXPECT_TRUE(fits(0x40001016u, 0xf0000110u)) << "v[22:23]";
    EXPECT_FALSE(fits(0x40001017u, 0xf0000110u)) << "the second register past the bank";
}

// A live dispatch names no allocation; its launch register holds it.
TEST(AllocatedMovrels, TheLaunchRegisterGivesTheBank) {
    const auto words = fixture::program();
    std::vector<Rdna2Inst> ins;
    rdna2_walk(words.data(), words.size(), ins);
    const uint32_t rsrc1 = fixture::config(23).compute_pgm_rsrc1;
    EXPECT_EQ(compute_relative_allocation(ins, rsrc1, 64), 24u);
    EXPECT_EQ(compute_relative_allocation(ins, 0, 64), 0u);
    EXPECT_EQ(compute_relative_allocation(ins, UINT32_MAX, 64), 0u);
    EXPECT_EQ(compute_relative_allocation(ins, kDefaultComputePgmRsrc1, 64), 0u);
    EXPECT_EQ(compute_relative_allocation(std::vector<Rdna2Inst>{ins.back()}, rsrc1, 64),
              0u);   // no computed index
    // The program names registers past a bank of four.
    EXPECT_EQ(compute_relative_allocation(ins, rsrc1 & ~63u, 64), 0u);

    const auto resources = prosper::test::arbitrary_placeholder::table();
    auto c = fixture::config(23);
    c.allocated_vgprs = 0;
    EXPECT_EQ(recompile_compute(words.data(), words.size(), &resources, c), fixture::compile(23));
}
TEST(AllocatedMovrels, AllocationMustAgreeWithRsrc1GranularityAndWaveSize) {
    EXPECT_TRUE(compute_vgpr_allocation_is_canonical(0, UINT32_MAX, 64));
    EXPECT_TRUE(compute_vgpr_allocation_is_canonical(24, 5, 64));
    EXPECT_TRUE(compute_vgpr_allocation_is_canonical(24, 2, 32));
    for (uint32_t words : {1u, 20u, 28u, 260u})
        EXPECT_FALSE(compute_vgpr_allocation_is_canonical(words, 5, 64));
    EXPECT_FALSE(compute_vgpr_allocation_is_canonical(24, UINT32_MAX, 64));
    EXPECT_FALSE(compute_vgpr_allocation_is_canonical(24, 5, 32));
    auto c = fixture::config(23);
    c.allocated_vgprs = 20;
    const auto words = fixture::program();
    EXPECT_TRUE(recompile_compute(words.data(), words.size(), nullptr, c).empty());
}

TEST(AllocatedMovrels, RelativeWritesToAllocationPaddingSurviveACfgReload) {
    for (uint32_t wave : {32u, 64u}) {
        for (uint32_t offset : {20u, 22u, 23u}) {
            auto module = fixture::compile(offset, wave, false, true);
            ASSERT_FALSE(module.empty()) << wave << ',' << offset;
            bpermute_oracle::Interpreter vm(module);
            vm.native_subgroup_width = wave;
            vm.supplied_push_constants = fixture::config(offset, wave).user_sgprs;
            const auto output = vm.run(wave, std::vector<uint32_t>(wave, 0xdeadbeefu));
            ASSERT_TRUE(vm.error.empty()) << vm.error;
            EXPECT_EQ(output, offset < 23 ? std::vector<uint32_t>(wave, 105u)
                                          : fixture::expected(offset, wave));
        }
    }
}
TEST(AllocatedMovrels, AnExplicitWordBeyondTheDeclaredAllocationStaysUnsupported) {
    auto c = fixture::config(0);
    c.allocated_vgprs = 20;
    c.compute_pgm_rsrc1 = (c.compute_pgm_rsrc1 & ~63u) | 4u;
    const auto words = fixture::program(); // explicit v20 does not fit in v0..v19
    const auto resources = prosper::test::arbitrary_placeholder::table();
    EXPECT_TRUE(recompile_compute(words.data(), words.size(), &resources, c).empty());
}
TEST(AllocatedMovrels, StrictReadsCannotLoseSpillStorageOrTheCurrentZeroFallback) {
    const auto resources = prosper::test::arbitrary_placeholder::table();
    auto c = fixture::config(0);
    c.user_sgprs[0] = 13;
    for (bool fallback : {false, true}) {
        for (bool alias : {false, true}) {
            const auto lost = fixture::strict_spill_source(fallback, alias, true);
            EXPECT_TRUE(recompile_with_lost_words(lost, resources, c).empty())
                << fallback << ',' << alias;
            std::vector<uint32_t> spilled(64, 7u);
            spilled[0] = 13;
            expect_output(lost, resources, c, spilled);
            const auto provided = fixture::strict_spill_source(fallback, alias, false);
            const auto module = recompile_compute(provided.data(), provided.size(), &resources, c);
            ASSERT_FALSE(module.empty());
            bpermute_oracle::Interpreter vm(module);
            vm.native_subgroup_width = 64;
            vm.supplied_push_constants = c.user_sgprs;
            const auto output = vm.run(64, std::vector<uint32_t>(64, 0xdeadbeefu));
            ASSERT_TRUE(vm.error.empty()) << vm.error;
            EXPECT_EQ(output, std::vector<uint32_t>(64, 7u));
        }
    }
}
TEST(AllocatedMovrels, AllocationAlsoBoundsTheSecondTerminatingArm) {
    const auto resources = prosper::test::arbitrary_placeholder::table();
    for (uint32_t condition : {0u, 1u}) {
        const auto c = fixture::config(condition);
        const auto outside = fixture::terminating_arms(24);
        EXPECT_TRUE(recompile_compute(outside.data(), outside.size(), &resources, c).empty());
        const auto inside = fixture::terminating_arms(23);
        const auto module = recompile_compute(inside.data(), inside.size(), &resources, c);
        ASSERT_FALSE(module.empty());
        bpermute_oracle::Interpreter vm(module);
        vm.native_subgroup_width = 64;
        vm.supplied_push_constants = c.user_sgprs;
        const auto output = vm.run(64, std::vector<uint32_t>(64, 0xdeadbeefu));
        ASSERT_TRUE(vm.error.empty()) << vm.error;
        EXPECT_EQ(output, std::vector<uint32_t>(64, condition == 0 ? 7u : 13u));
    }
}
TEST(AllocatedMovrels, AllocationBoundsArmsExposedByConstantBranchSpecialization) {
    const auto resources = prosper::test::arbitrary_placeholder::table();
    for (uint32_t condition : {0u, 1u}) {
        const auto c = fixture::config(condition);
        const auto outside = fixture::terminating_arms(24, true);
        EXPECT_TRUE(recompile_compute(outside.data(), outside.size(), &resources, c).empty());
        const auto inside = fixture::terminating_arms(23, true);
        const auto module = recompile_compute(inside.data(), inside.size(), &resources, c);
        ASSERT_FALSE(module.empty());
        bpermute_oracle::Interpreter vm(module);
        vm.native_subgroup_width = 64;
        vm.supplied_push_constants = c.user_sgprs;
        const auto output = vm.run(64, std::vector<uint32_t>(64, 0xdeadbeefu));
        ASSERT_TRUE(vm.error.empty()) << vm.error;
        EXPECT_EQ(output, std::vector<uint32_t>(64, condition == 0 ? 7u : 13u));
    }
}
TEST(AllocatedMovrels, AllocationCountsActualDsWordsRatherThanStoragePadding) {
    auto c = fixture::config(0);
    c.lds_bytes = 512;
    for (bool wide : {false, true}) {
        const auto resources = fixture::ds_table(wide);
        const auto words = fixture::ds_boundary(wide);
        const auto module = recompile_compute(words.data(), words.size(), &resources, c);
        ASSERT_FALSE(module.empty()) << wide;
        bpermute_oracle::Interpreter vm(module);
        vm.native_subgroup_width = 64;
        vm.supplied_push_constants = c.user_sgprs;
        std::vector<uint32_t> expected(std::size_t{64} * (wide ? 2u : 1u), 7u);
        if (wide)
            for (std::size_t i = 1; i < expected.size(); i += 2) expected[i] = 13;
        const auto output = vm.run(64, std::vector<uint32_t>(expected.size(), 0xdeadbeefu));
        ASSERT_TRUE(vm.error.empty()) << vm.error;
        EXPECT_EQ(output, expected);
    }
    const auto resources = fixture::ds_table(true);
    for (bool source : {false, true}) {
        const auto outside = fixture::ds_boundary(true, source, !source);
        EXPECT_TRUE(recompile_compute(outside.data(), outside.size(), &resources, c).empty());
    }
}
TEST(AllocatedMovrels, RelativeBaseIsAnIndexAndAnOutOfBankDestinationIsANop) {
    auto c = fixture::config(0);
    c.user_sgprs[0] = 13;
    const auto resources = prosper::test::arbitrary_placeholder::table();
    for (bool write : {false, true}) {
        for (bool retry : {false, true}) {
            const auto words = fixture::outside_relative(write, retry);
            const auto module = recompile_compute(words.data(), words.size(), &resources, c);
            ASSERT_FALSE(module.empty()) << write << ',' << retry;
            bpermute_oracle::Interpreter vm(module);
            vm.native_subgroup_width = 64;
            vm.supplied_push_constants = c.user_sgprs;
            const auto output = vm.run(64, std::vector<uint32_t>(64, 0xdeadbeefu));
            ASSERT_TRUE(vm.error.empty()) << vm.error;
            EXPECT_EQ(output, std::vector<uint32_t>(64, write ? 7u : 13u));
            if (write) {
                const auto real_write = fixture::outside_relative(true, retry, 1);
                EXPECT_TRUE(recompile_with_lost_words(real_write, resources, c).empty());
                std::vector<uint32_t> moved(64, 7u);   // v1 = v5, lane by lane
                moved[0] = 13;
                expect_output(real_write, resources, c, moved);
            }
        }
    }
}

TEST(AllocatedMovrels, GuestBarriersRetainTheExistingPhaseBoundary) {
    auto words = fixture::program(false, true);
    words.insert(words.begin() + 19, 0xbf8a0000u); // after the indexed write, before its reload
    std::vector<Rdna2Inst> instructions;
    ASSERT_EQ(rdna2_walk(words.data(), words.size(), instructions), words.size());
    EXPECT_FALSE(allocated_relative_write_needs_dispatcher(instructions));
    for (auto& in : instructions)
        if (in.fmt == Rdna2Format::SOPP && in.opcode == 0x0a) in.len_dwords = 0;
    EXPECT_TRUE(allocated_relative_write_needs_dispatcher(instructions))
        << "emitter-only phase markers remain eligible";
    const auto resources = prosper::test::arbitrary_placeholder::table();
    const auto c = fixture::config(20);
    const auto module = recompile_compute(words.data(), words.size(), &resources, c);
    ASSERT_FALSE(module.empty());
    bpermute_oracle::Interpreter vm(module);
    vm.native_subgroup_width = 64;
    vm.supplied_push_constants = c.user_sgprs;
    const auto output = vm.run(64, std::vector<uint32_t>(64, 0xdeadbeefu));
    ASSERT_TRUE(vm.error.empty()) << vm.error;
    EXPECT_EQ(output, std::vector<uint32_t>(64, 105u));
}

TEST(AllocatedMovrels, APlaceholderIndexCannotNarrowDiagnosticRoots) {
    auto p = std::make_shared<PlaceholderOriginProgram>();
    const std::vector<uint32_t> words{0x7e0c8704u, 0xbf810000u};
    ASSERT_EQ(rdna2_walk(words.data(), words.size(), p->instructions), words.size());
    SpirvCompute b;
    b.begin(16, nullptr, 64, 1, 1, 64, 0);
    b.allocated_vgprs = 24;
    RegState rs;
    rs.exec = b.btrue();
    rs.placeholder_origin_program = p;
    rs.sreg[124] = b.uconst(0);
    rs.sreg_merge_placeholder.insert(124);
    note_placeholder_resources(b, rs, p->instructions.front());
    EXPECT_TRUE(p->observations->unbounded_relative.contains(0));
    EXPECT_FALSE(p->observations->relative_words.contains(0));
    p->observations = std::make_shared<PlaceholderOriginObservations>();
    rs.sreg_merge_placeholder.clear();
    note_placeholder_resources(b, rs, p->instructions.front());
    EXPECT_EQ(p->observations->relative_words.at(0), std::set<int>{4});
    EXPECT_TRUE(p->observations->unbounded_relative.empty());
}

// Hi-Fi Rush keeps an array of colours in v70 and up and reads it with the loop counter. The launch
// says how many VGPRs the program has, so the index reaches the array, the program's other registers
// or, past the allocation, v0; each of them is judged as a source of its own.
namespace {
std::vector<uint32_t> array_loop(uint32_t step, uint32_t limit) {
    return {
        0x7e0002ffu,
        0x3e000000u,   // v0 = 0.125
        0x7e1002ffu,
        0x3e800000u,   // v8 = 0.25
        0x7e1202f0u,   // v9 = 0.5
        0x7e1402ffu,
        0x3f400000u,   // v10 = 0.75
        0x7e180280u,   // v12 = 0
        0xbe940380u,   // s20 = 0
        0xbefc0314u,   // loop: m0 = s20
        0x7e1a8708u,   // v13 = v[8 + m0]
        0x7c1a110du,   // vcc = v13 != v8
        0x021e1a80u,   // v15 = vcc ? v13 : 0
        0x06181f0cu,   // v12 += v15
        0x80140014u | step << 8,   // s20 += step
        0xbf0a0014u | limit << 8,   // scc = s20 < limit
        0xbf85fff8u,   // s_cbranch_scc1 loop
        0xf800180fu,
        0x0c0c0c0cu,   // export v12
        0xbf810000u,
    };
}
std::vector<uint32_t> compile_pixel(const std::vector<uint32_t>& code, FragmentLaunchRsrc1 launch,
                                    uint64_t address) {
    PixelSystemInputMapping inputs;   // the launch supplies v0 and no other register
    inputs.ena = inputs.addr = 1u << 8;
    return recompile_fragment(code.data(), code.size(), nullptr, &inputs, UINT32_MAX, nullptr,
                              false, {RecompileDiagnosticStage::Fragment, address}, {}, {}, {}, {},
                              launch);
}
constexpr FragmentLaunchRsrc1 kSixteenVgprs{.available = true, .value = 3};
float pixel_value(const std::vector<uint32_t>& module, size_t lane = 37) {
    const std::vector<float> zero(64);
    return std::bit_cast<float>(
        prosper::test::inactive_old_word::values(module, zero, zero, false).at(lane)[0]);
}
}   // namespace

TEST(AllocatedMovrels, APixelProgramReadsItsArrayWithALoopCounter) {
    const auto module = compile_pixel(array_loop(0x81, 0x83), kSixteenVgprs, 0x50d0760010ull);
    ASSERT_FALSE(module.empty()) << last_terminal_reject_reason(0x50d0760010ull);
    EXPECT_FLOAT_EQ(pixel_value(module), 1.25f);
}

TEST(AllocatedMovrels, APixelIndexPastTheAllocationReadsVgprZero) {
    const auto module = compile_pixel(array_loop(0x88, 0x89), kSixteenVgprs, 0x50d0760011ull);
    ASSERT_FALSE(module.empty()) << last_terminal_reject_reason(0x50d0760011ull);
    EXPECT_FLOAT_EQ(pixel_value(module), 0.125f);
}

TEST(AllocatedMovrels, APixelIndexStaysUnboundedWithoutTheLaunchWord) {
    EXPECT_TRUE(compile_pixel(array_loop(0x81, 0x83), {}, 0x50d0760012ull).empty());
    // Too few for v15: the word does not describe this program.
    EXPECT_TRUE(
        compile_pixel(array_loop(0x81, 0x83), {.available = true, .value = 2}, 0x50d0760013ull)
            .empty());
}

// Sonic Racing: CrossWorlds' colour table program (0x4b40504000) keeps scalars in the lanes of a VGPR
// its index could name. The module holds that register whole: the lane the spill names has the
// scalar, and the others hold what nobody loaded.
TEST(AllocatedMovrels, APixelIndexMayNameARegisterThatHoldsASpill) {
    auto code = array_loop(0x81, 0x84);   // v8 to v11
    const std::vector<uint32_t> spill{0xbe9603f0u, 0xd761000bu, 0x00010616u};   // s22 = 0.5, to
    code.insert(code.begin() + 9, spill.begin(), spill.end());   // lane 3 of v11
    const auto module = compile_pixel(code, kSixteenVgprs, 0x50d0760017ull);
    ASSERT_FALSE(module.empty()) << last_terminal_reject_reason(0x50d0760017ull);
    EXPECT_FLOAT_EQ(pixel_value(module, 3), 1.75f);
    EXPECT_FLOAT_EQ(pixel_value(module), 1.25f);
    const WholeLaneWithholdForTest lost;
    EXPECT_TRUE(compile_pixel(code, kSixteenVgprs, 0x50d0760018ull).empty());
}

// The index is supplied on the first lap only: the loop counts in s21 and reloads s20 from a register
// nobody wrote. The read assumed s20 at the header, so the back edge has to refuse.
TEST(AllocatedMovrels, APixelIndexLostAtTheBackEdgeIsRefused) {
    const auto loop = [](uint32_t next_index) {
        auto code = array_loop(0x81, 0x83);
        code.insert(code.begin() + 9, 0xbe950380u);   // s21 = 0
        code[15] = next_index;
        code[16] = 0xbf0a8315u;   // scc = s21 < 3
        code[17] = 0xbf85fff7u;   // s_cbranch_scc1 loop
        code.insert(code.begin() + 16, 0x80158115u);   // s21 += 1
        return code;
    };
    const auto kept =
        compile_pixel(loop(0xbe940381u /* s20 = 1 */), kSixteenVgprs, 0x50d0760014ull);
    ASSERT_FALSE(kept.empty()) << last_terminal_reject_reason(0x50d0760014ull);
    EXPECT_FLOAT_EQ(pixel_value(kept), 1.0f);   // v8 is skipped, then v9 twice
    EXPECT_TRUE(
        compile_pixel(loop(0xbe94031eu /* s20 = s30 */), kSixteenVgprs, 0x50d0760015ull).empty());
}

TEST(AllocatedMovrels, APixelProgramThatAlsoWritesThroughM0HasNoBound) {
    auto code = array_loop(0x81, 0x83);
    code.insert(code.begin() + 10, 0x7e1c850cu);   // v_movreld_b32 v14, v12
    code[17] = 0xbf85fff7u;   // s_cbranch_scc1 loop
    EXPECT_TRUE(compile_pixel(code, kSixteenVgprs, 0x50d0760016ull).empty());
}

// Astro Bot picks a row of attributes by a bit field of its material word, multiplied out. v0 and v1
// hold barycentrics that prosper has no value for, and v13 is a register nobody loaded: what the
// compare sees is one of two words, never v0, although the launch allows more registers.
namespace {
std::vector<uint32_t> row_by_field(uint32_t field_source) {
    return {
        0xbe8e03ffu,
        field_source,   // s14
        0x938eff0eu,
        0x00010000u,   // s14 = bit 0 of s14
        0x930e850eu,   // s14 *= 5
        0xbefc030eu,   // m0 = s14
        0x7e1002ffu,
        0x3e800000u,   // v8 = 0.25
        0x7e1e0280u,   // v15 = 0
        0x7e188708u,   // v12 = v[8 + m0]
        0xbe90047eu,   // s[16:17] = exec
        0x7c260480u,   // exec = 0 <= v2, the position
        0x100218f4u,   // v1 = 2 * v12, over the barycentric
        0x7c020280u,   // vcc = 0 < v1
        0x021e0280u,   // v15 = vcc ? v1 : 0
        0xbefe0410u,   // exec = s[16:17]
        0xf800180fu,
        0x0f0f0f0fu,   // export v15
        0xbf810000u,
    };
}
std::vector<uint32_t> compile_barycentric_pixel(const std::vector<uint32_t>& code,
                                                uint64_t address) {
    PixelSystemInputMapping inputs;
    inputs.ena = inputs.addr = 1u << 1 | 1u << 8;   // v0, v1 = PERSP_CENTER; v2 = position
    return recompile_fragment(code.data(), code.size(), nullptr, &inputs, UINT32_MAX, nullptr,
                              false, {RecompileDiagnosticStage::Fragment, address}, {}, {}, {}, {},
                              kSixteenVgprs);
}
}   // namespace

TEST(AllocatedMovrels, APixelIndexFromABitFieldReachesOnlyItsRows) {
    auto module = compile_barycentric_pixel(row_by_field(0xa4), 0x50d0760017ull);
    ASSERT_FALSE(module.empty()) << last_terminal_reject_reason(0x50d0760017ull);
    EXPECT_FLOAT_EQ(pixel_value(module), 0.5f);
    module = compile_barycentric_pixel(row_by_field(0xa5), 0x50d0760018ull);
    ASSERT_FALSE(module.empty()) << last_terminal_reject_reason(0x50d0760018ull);
    EXPECT_FLOAT_EQ(pixel_value(module), 0.0f);
}

TEST(AllocatedMovrels, AMaskOfAWordOnlyOtherLanesOweIsStillRefusedForThoseLanes) {
    auto code = row_by_field(0xa4);
    std::swap(code[13], code[15]);   // every lane is back before the compare reads v1
    const uint64_t address = 0x50d0760019ull;
    EXPECT_TRUE(compile_barycentric_pixel(code, address).empty());
    EXPECT_NE(last_terminal_reject_reason(address).find("origin=launch-input word=v1"),
              std::string::npos)
        << last_terminal_reject_reason(address);
}
