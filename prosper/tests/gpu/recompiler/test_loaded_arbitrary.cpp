// #5193: reads at arbitrary-lane addresses, and the arbitrary property across a loop header.
//
// Decision on #5193 (2026-10-15): data loaded at an address whose lanes are arbitrary is itself
// arbitrary, for reads only, when (1) the resource is genuine, (2) the read is bounds-checked and
// side-effect free, and (3) per lane: a lane with a hard address input stays hard. Each accepted
// arm below has a refused twin that differs in exactly one of those: a hard descriptor, a store or
// atomic at the same arbitrary address, a cross-lane LDS form, and a read at a hard address.
//
// The companion rule: an arbitrary value met with a loop-carried word keeps the property and the
// loop's obligations, and a loop header keeps a word arbitrary. The back edge re-checks it: one
// that brings in a hard lane refuses every read that relied on the header.
#include "fixtures/checked_compute_launch.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_launch_vgprs.hpp"
#include "gpu/recompiler/rdna2_loaded_arbitrary.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <map>
#include <algorithm>
#include <gtest/gtest.h>

#include <cstdint>
#include <initializer_list>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

constexpr uint32_t end = 0xbf810000u;
constexpr uint32_t compare6 = 0x7d840d06u;   // v_cmp_eq_u32 vcc, v6, v6 (a fresh predicate)
constexpr uint32_t mov6_3 = 0x7e0c0283u;     // v_mov_b32 v6, 3
constexpr uint32_t mov6_v7 = 0x7e0c0307u;    // v_mov_b32 v6, v7 (never written: arbitrary)
constexpr uint32_t mov6_s8 = 0x7e0c0208u;   // v_mov_b32 v6, s8 (unknown scratch-offset input)
constexpr uint32_t mov7_s8 = 0x7e0e0208u;   // v_mov_b32 v7, s8
constexpr uint32_t add6_v6_v7 = 0x4a0c0f06u;   // v_add_nc_u32 v6, v6, v7 (accumulates)
// DS packets: word0 selects the opcode, word1 = vdst<<24 | data0<<8 | addr.
constexpr uint32_t ds_read_b32 = 0xd8d80000u;
constexpr uint32_t ds_add_rtn_u32 = 0xd8800000u;      // atomic, returns the old LDS word
constexpr uint32_t ds_wrxchg_rtn_b32 = 0xd8b40000u;   // a store that returns the old LDS word
constexpr uint32_t ds_bpermute_b32 = 0xdacc0000u;     // each lane reads another lane's DATA0
Words ds(uint32_t op, uint32_t vdst, uint32_t addr) {
    return {op, vdst << 24 | addr};
}

constexpr uint32_t mov8_0 = 0x7e100280u;   // v_mov_b32 v8, 0
constexpr uint32_t cmpx_v0 = 0x7da40080u;  // v_cmpx_eq_u32 0, v0: a genuine narrower EXEC
// image_load v6, v[addr:addr+1], s[16:23], dmask 1, 2D
Words image_load(uint32_t addr) {
    return {0xf0000108u, 0x00040600u | addr};
}

Words cat(std::initializer_list<Words> pieces) {
    Words code;
    for (const auto& piece : pieces) code.insert(code.end(), piece.begin(), piece.end());
    return code;
}
std::vector<Rdna2Inst> decode(const Words& code) {
    std::vector<Rdna2Inst> instructions;
    EXPECT_EQ(rdna2_walk(code.data(), code.size(), instructions), code.size());
    return instructions;
}

struct Result {
    Words module;
    std::string reason;
};
void accepted(const Result& result) {
    EXPECT_FALSE(result.module.empty()) << result.reason;
}
void refused(const Result& result, const char* reason = "fabricated-fresh-mask-source") {
    EXPECT_TRUE(result.module.empty());
    EXPECT_NE(result.reason.find(reason), std::string::npos) << result.reason;
}

// A Wave64 compute program, TIDIG_COMP_CNT = 0 (hardware loads v0 only), with a genuine output
// store of the last predicate: v9 = vcc ? 1 : 0; buffer_store_dword v9, v0, s[12:15] offen.
Result compile_compute(const Words& body) {
    ComputeShaderConfig config;
    config.local_x = 64;
    config.wave_size = 64;
    config.native_subgroup_size = 64;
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
    ShaderResource texture;
    texture.cls = ResourceClass::Texture;
    texture.binding = 4;
    texture.img_dim = 1;
    texture.width = texture.height = 8;
    texture.format = DataFormat::Float32;
    texture.num_components = 4;
    texture.sgpr_base = 16;
    table.resources.push_back(texture);
    const Words code = cat({body, {0x7e140281u, 0x02121480u, 0xe0702000u, 0x80030900u, end}});
    static uint64_t next_address = 0x5193000000ull;
    const uint64_t address = ++next_address;
    config.dispatcher_retry =
        false;   // What the structured emitter refuses, not what its retry compiles.
    auto module = recompile_compute(code.data(), code.size(), &table, config,
                                    {RecompileDiagnosticStage::Compute, address});
    return {std::move(module), last_terminal_reject_reason(address)};
}

// A scalar, top-tested loop (s22 from 0 to 3) whose body reads v6 as lane bits, then runs
// `rewrite`: the back edge carries whatever `rewrite` leaves in v6 into the next read.
Words loop_over_v6(const Words& rewrite) {
    const uint32_t body_size = static_cast<uint32_t>(rewrite.size() + 3);
    return cat({{0xbe960380u, 0xbe970383u, 0xbf0a1716u, 0xbf840000u | body_size, compare6},
                rewrite,
                {0x80168116u, 0xbf820000u | ((0x10000u - body_size - 2u) & 0xffffu)}});
}

size_t count_opcode(const Words& module, uint32_t opcode) {
    size_t count = 0;
    for (size_t at = 5; at < module.size();) {
        const uint32_t words = module[at] >> 16;
        if (!words) break;
        if ((module[at] & 0xffffu) == opcode) ++count;
        at += words;
    }
    return count;
}

// The producing emitter, for the unit arms: compute, launch inventory for TIDIG_COMP_CNT = 0.
struct Emitter {
    SpirvCompute b;
    RegState rs;
    Emitter() {
        b.begin(4, nullptr, 64, 1, 1, 64, 0, true, true);
        rs.exec = b.btrue();
        rs.vcc = b.bfalse();
        rs.vreg[0] = b.localid_comp[0];
        rs.absent_sgpr_reads_fabricated_zero = true;
        rs.max_vgpr = 20;
        const auto inventory = decode({mov6_3, mov6_v7, 0x7e260314u});
        const auto launch = compute_launch_vgprs(0);
        seed_vector_word_definedness(rs, inventory, false, 64, &launch);
    }
};
// buffer_load_dword v6, v<addr>, s[12:15], 0 offen
Rdna2Inst buffer_load(uint32_t addr) {
    const Words code{0xe0301000u, 0x80030600u | addr};
    return decode(code).at(0);
}
}   // namespace

TEST(LoadedArbitrary, EncodingsNameTheFormsTheyClaim) {
    const auto in = decode(cat({ds(ds_read_b32, 6, 7),
                                ds(ds_add_rtn_u32, 6, 7),
                                ds(ds_wrxchg_rtn_b32, 6, 7),
                                ds(ds_bpermute_b32, 6, 7),
                                {add6_v6_v7}}));
    ASSERT_EQ(in.size(), 5u);
    EXPECT_EQ(in[0].opcode, 0x36u);
    EXPECT_EQ(in[1].opcode, 0x20u);
    EXPECT_EQ(in[2].opcode, 0x2du);
    EXPECT_EQ(in[3].opcode, kDsOpcodeBpermuteB32);
    for (int k = 0; k < 4; ++k) {
        EXPECT_EQ(in[k].fmt, Rdna2Format::DS);
        EXPECT_EQ(in[k].src[0].value, 7);
        EXPECT_EQ(in[k].dst.value, 6);
    }
    EXPECT_EQ(in[4].fmt, Rdna2Format::VOP2);
    EXPECT_EQ(in[4].opcode, 0x25u);
    const auto load = buffer_load(7);
    EXPECT_EQ(load.fmt, Rdna2Format::MUBUF);
    EXPECT_EQ(load.src[0].value, 7);
    EXPECT_EQ(load.src[1].value, 12);
    EXPECT_TRUE(arbitrary_read_form(load));
}

// ---- Reads at arbitrary addresses --------------------------------------------------------------

TEST(LoadedArbitrary, AnLdsReadAtAnArbitraryAddressIsArbitrary) {
    accepted(compile_compute(cat({ds(ds_read_b32, 6, 7), {compare6}})));
}

TEST(LoadedArbitrary, AnLdsReadAtAHardAddressStaysHard) {
    // v7 = s8, which nothing wrote: a fabricated scalar, so every lane of the address is hard.
    refused(compile_compute(cat({{mov7_s8}, ds(ds_read_b32, 6, 7), {compare6}})));
}

// The four lanes sets an image result can be asked about: EXEC full or narrowed, and an old
// destination that is missing or already defined. The address question is the same in all four, so
// neither a full EXEC (#5064) nor a clean old word may hide a hard address.
TEST(LoadedArbitrary, AnImageReadAnswersForItsAddressUnderEveryExecAndOldWord) {
    for (const bool narrowed : {false, true}) {
        for (const bool old_defined : {false, true}) {
            SCOPED_TRACE(testing::Message() << "narrowed " << narrowed << " old " << old_defined);
            const Words before =
                cat({old_defined ? Words{mov6_3} : Words{}, narrowed ? Words{cmpx_v0} : Words{}});
            // v7 = 0, a defined address.
            accepted(
                compile_compute(cat({{0x7e0e0280u, mov8_0}, before, image_load(7), {compare6}})));
            // v7 = s8, a fabricated scalar: every lane of the address is hard.
            refused(compile_compute(cat({{mov7_s8, mov8_0}, before, image_load(7), {compare6}})));
            // v7 never written: a value hardware could have held, so the bounded read is too.
            accepted(compile_compute(cat({{mov8_0}, before, image_load(7), {compare6}})));
        }
    }
}

// The marks themselves: a program the marks refuse can still be admitted by its origins on a retry,
// so the arm above does not tell an arbitrary result from a hard one.
TEST(LoadedArbitrary, AnImageResultCarriesItsAddressMarks) {
    const auto image = decode(image_load(7)).at(0);
    const auto result = [&](int address, bool hard, bool genuine) {
        Emitter e;
        if (hard) {
            const auto relay = decode({mov7_s8}).at(0);
            e.rs.vreg[7] = e.b.uconst(0);
            record_vector_word_marks(e.rs, relay, scalar_source_marks(e.rs, relay));
        }
        if (!genuine) e.rs.sreg_merge_placeholder.insert(17);
        begin_mimg_source_proof(e.rs, image.pc);
        record_mimg_source_word(e.rs, address);
        e.rs.vreg[6] = e.b.uconst(0);
        record_vector_word_marks(e.rs, image, scalar_source_marks(e.rs, image));
        const auto found = e.rs.vreg_source_marks.find(6);
        return found == e.rs.vreg_source_marks.end() ? ScalarSourceMarks{} : found->second;
    };
    EXPECT_FALSE(result(0, false, true).placeholder) << "v0 is a launch input";
    const auto arbitrary = result(7, false, true);
    EXPECT_TRUE(arbitrary.hard && arbitrary.arbitrary);
    const auto hard = result(7, true, true);
    EXPECT_TRUE(hard.hard);
    EXPECT_FALSE(hard.arbitrary);
    const auto descriptor = result(7, false, false);
    EXPECT_TRUE(descriptor.hard);
    EXPECT_FALSE(descriptor.arbitrary) << "a T# word merged from an edge that never wrote it";
}

TEST(LoadedArbitrary, AnAtomicOrStoreAtAnArbitraryAddressStaysHard) {
    // Positive control: the same atomic at the defined address v0 returns ordinary data.
    accepted(compile_compute(cat({ds(ds_add_rtn_u32, 6, 0), {compare6}})));
    refused(compile_compute(cat({ds(ds_add_rtn_u32, 6, 7), {compare6}})));
    refused(compile_compute(cat({ds(ds_wrxchg_rtn_b32, 6, 7), {compare6}})));
}

TEST(LoadedArbitrary, ACrossLaneLdsFormAtAnArbitraryAddressStaysHard) {
    // ds_bpermute_b32 v6, v7, v0: each lane reads lane (v7 >> 2)'s v0, so its result depends on
    // another lane's address. Positive control: the same gather at the defined address v0.
    accepted(compile_compute(cat({ds(ds_bpermute_b32, 6, 0), {compare6}})));
    refused(compile_compute(cat({ds(ds_bpermute_b32, 6, 7), {compare6}})));
    // ds_swizzle_b32 reads another lane's v7. This unit arm reads the instruction's input marks,
    // which its transfer applies.
    constexpr uint32_t ds_swizzle_b32 = 0xd8d40000u;
    Emitter e;
    const auto in = decode(cat({ds(ds_read_b32, 6, 7), ds(ds_swizzle_b32, 6, 7)}));
    ASSERT_EQ(in.at(1).opcode, 0x35u);
    const auto read = scalar_source_marks(e.rs, in[0]);
    EXPECT_TRUE(read.hard && read.arbitrary);
    const auto swizzle = scalar_source_marks(e.rs, in[1]);
    EXPECT_TRUE(swizzle.placeholder && swizzle.hard);
    EXPECT_FALSE(swizzle.arbitrary);
}

TEST(LoadedArbitrary, AnLdsReadAtAnArbitraryAddressBoundsItsIndex) {
    // Workgroup storage has no robust bound: the admitted read selects index 0 outside the
    // allocation and returns zero there (one OpULessThan per bounded dword).
    const Result arbitrary = compile_compute(cat({ds(ds_read_b32, 6, 7), {compare6}}));
    const Result defined = compile_compute(cat({ds(ds_read_b32, 6, 0), {compare6}}));
    ASSERT_FALSE(arbitrary.module.empty()) << arbitrary.reason;
    ASSERT_FALSE(defined.module.empty()) << defined.reason;
    constexpr uint32_t kOpULessThan = 176;
    EXPECT_EQ(count_opcode(arbitrary.module, kOpULessThan),
              count_opcode(defined.module, kOpULessThan) + 1);
}

// The compares that decide whether a block runs, alone or in a conjunction (`joined`).
size_t guarding_compares(const Words& module, bool joined) {
    constexpr uint32_t kOpLogicalAnd = 167, kOpULessThan = 176, kOpBranchConditional = 250;
    std::set<uint32_t> compares, direct, conjoined;
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> ands;
    for (size_t at = 5; at < module.size() && module[at] >> 16; at += module[at] >> 16) {
        const uint32_t op = module[at] & 0xffffu;
        if (op == kOpULessThan) compares.insert(module[at + 2]);
        if (op == kOpLogicalAnd) ands[module[at + 2]] = {module[at + 3], module[at + 4]};
        if (op != kOpBranchConditional) continue;
        direct.insert(module[at + 1]);
        if (const auto both = ands.find(module[at + 1]); both != ands.end())
            conjoined.insert({both->second.first, both->second.second});
    }
    const auto& guards = joined ? conjoined : direct;
    return std::ranges::count_if(compares, [&](uint32_t id) { return guards.contains(id); });
}

// The same for the forms that write: nothing bounds a Workgroup index, and a write outside the
// allocation is undefined behaviour where hardware drops it.
TEST(LoadedArbitrary, AnLdsWriteAtAnUnknownAddressBoundsItsIndex) {
    constexpr uint32_t ds_write_b32 = 0xd8340000u, ds_add_u32 = 0xd8000000u;
    constexpr uint32_t ds_write2_b32 = 0xd8380100u;
    const std::pair<uint32_t, size_t> forms[] = {
        {ds_write_b32, 1}, {ds_write2_b32, 2}, {ds_add_u32, 1}, {ds_add_rtn_u32, 1}};
    const Words predicate = {mov6_3, compare6};
    for (const bool narrowed : {false, true}) {
        const Words exec = narrowed ? Words{cmpx_v0} : Words{};
        for (const auto& [op, dwords] : forms) {
            SCOPED_TRACE(testing::Message() << std::hex << op << " narrowed " << narrowed);
            const auto guards = [&](const Words& address, uint32_t reg) {
                const Result r = compile_compute(cat({address, exec, ds(op, 11, reg), predicate}));
                accepted(r);
                return guarding_compares(r.module, narrowed);
            };
            EXPECT_EQ(guards({}, 0), 0u) << "v0 is a launch input";
            EXPECT_EQ(guards({}, 7), dwords) << "v7 is not loaded: arbitrary";
            EXPECT_EQ(guards({mov7_s8}, 7), dwords) << "v7 is hard";
        }
    }
}

TEST(LoadedArbitrary, ABufferReadIsArbitraryOnlyThroughAGenuineDescriptor) {
    Emitter e;
    const auto load = buffer_load(7);
    const auto marks = vector_source_marks(e.rs, load);
    EXPECT_TRUE(marks.placeholder && marks.hard);
    EXPECT_TRUE(marks.arbitrary) << "a bounded read at an arbitrary address";
    EXPECT_FALSE(vector_source_marks(e.rs, buffer_load(0)).placeholder) << "a defined address";
    // One V# word merged from an edge that never wrote it: a hard descriptor.
    e.rs.sreg_merge_placeholder.insert(13);
    const auto hard = vector_source_marks(e.rs, load);
    EXPECT_TRUE(hard.placeholder && hard.hard);
    EXPECT_FALSE(hard.arbitrary);
}

TEST(LoadedArbitrary, TheDispatcherAnswersTheSameForms) {
    const auto in =
        decode(cat({ds(ds_read_b32, 6, 7), ds(ds_add_rtn_u32, 6, 7), ds(ds_bpermute_b32, 6, 7)}));
    EXPECT_TRUE(dispatcher_arbitrary_read(in[0], {}, {}, true, nullptr));
    EXPECT_FALSE(dispatcher_arbitrary_read(in[1], {}, {}, true, nullptr));
    EXPECT_FALSE(dispatcher_arbitrary_read(in[2], {}, {}, true, nullptr));
    const auto load = buffer_load(7);
    EXPECT_TRUE(dispatcher_arbitrary_read(load, {}, {}, true, nullptr));
    EXPECT_FALSE(dispatcher_arbitrary_read(load, {}, {13}, true, nullptr)) << "a relayed V# word";
}

// global_load_dword v6, v7, s[12:13]; the same with v[7:8] alone; then what may not hand on a value it
// read anywhere: a store and a scratch load.
TEST(LoadedArbitrary, ALoadFromAnAddressIsArbitraryThroughAGenuineBase) {
    const auto in = decode({0xdc308000u, 0x060c0007u, 0xdc308000u, 0x067d0007u, 0xdc708000u,
                            0x000c0607u, 0xdc304000u, 0x060c0007u, 0xbf810000u});
    ASSERT_GE(in.size(), 4u);
    EXPECT_EQ(rdna2_flat_saddr_words(in[0]), 2u);
    EXPECT_EQ(rdna2_flat_saddr_words(in[1]), 0u);
    EXPECT_EQ(rdna2_flat_saddr_words(in[3]), 1u);
    EXPECT_EQ(rdna2_vgpr_source_span(in[0], 0), 1u) << "an offset beside a base";
    EXPECT_EQ(rdna2_vgpr_source_span(in[1], 0), 2u) << "the whole address";
    EXPECT_TRUE(arbitrary_read_form(in[0]));
    EXPECT_TRUE(arbitrary_read_form(in[1]));
    EXPECT_FALSE(arbitrary_read_form(in[2]));
    EXPECT_TRUE(arbitrary_read_form(in[3])) << "the lane's own memory, bounded";
    EXPECT_TRUE(dispatcher_arbitrary_read(in[0], {}, {}, true, nullptr));
    EXPECT_FALSE(dispatcher_arbitrary_read(in[0], {}, {13}, true, nullptr)) << "a relayed base";
    EXPECT_TRUE(dispatcher_arbitrary_read(in[1], {}, {13}, true, nullptr)) << "no base to relay";

    Emitter e;
    const auto marks = vector_source_marks(e.rs, in[0]);
    EXPECT_TRUE(marks.placeholder && marks.hard && marks.arbitrary);
    e.rs.sreg_merge_placeholder.insert(13);
    EXPECT_FALSE(vector_source_marks(e.rs, in[0]).arbitrary);
}

// ---- The loop header (companion rule) ----------------------------------------------------------

TEST(LoadedArbitrary, AHeaderKeepsAnArbitraryWordWhoseBackEdgeIsArbitraryOrDefined) {
    // v6 is never written before the loop: arbitrary on entry, read in the body.
    accepted(compile_compute(loop_over_v6({mov6_v7})));
    accepted(compile_compute(loop_over_v6({mov6_3})));
    accepted(compile_compute(loop_over_v6(ds(ds_read_b32, 6, 7))));
}

TEST(LoadedArbitrary, ABackEdgeThatBringsInAHardLaneRefusesTheArbitraryHeader) {
    refused(compile_compute(loop_over_v6({mov6_s8})), "fabricated on the back edge");
    refused(compile_compute(loop_over_v6(ds(ds_add_rtn_u32, 6, 7))), "fabricated on the back edge");
}

TEST(LoadedArbitrary, ADefinedHeaderWordHoldsWeaklyThroughAnArbitraryBackEdge) {
    // v6 = 3 before the loop: the header assumes the back edge defined. An arbitrary back edge
    // keeps the weaker promise a fresh predicate needs; an accumulation keeps it too (the GTA
    // 0x413e1ac shape: an arbitrary value met with a loop-carried word).
    accepted(compile_compute(cat({{mov6_3}, loop_over_v6({mov6_v7})})));
    accepted(compile_compute(cat({{mov6_3}, loop_over_v6({add6_v6_v7})})));
    // A hard back edge breaks it.
    refused(compile_compute(cat({{mov6_3}, loop_over_v6({mov6_s8})})),
            "fabricated on the back edge");
}

TEST(LoadedArbitrary, AnUnboundedAddressReadNeedsTheHeaderDefined) {
    // The body also uses v6 as an LDS address. A defined back edge keeps the address defined; an
    // arbitrary one would make that unbounded read reach any index, so the hold is not weak.
    accepted(
        compile_compute(cat({{mov6_3}, loop_over_v6(cat({ds(ds_read_b32, 8, 6), {mov6_3}}))})));
    refused(compile_compute(cat({{mov6_3}, loop_over_v6(cat({ds(ds_read_b32, 8, 6), {mov6_v7}}))})),
            "fabricated on the back edge");
}

TEST(LoadedArbitrary, ALoopMayPublishAnUnloadedVectorButNotAHardOne) {
    // The host subgroup is the guest wave, so the read publishes one value of the wave.
    constexpr uint32_t readfirstlane_s21_v6 = 0x7e2a0506u;
    const auto in = decode({readfirstlane_s21_v6});
    ASSERT_EQ(in.at(0).fmt, Rdna2Format::VOP1);
    ASSERT_EQ(in.at(0).opcode, 0x02u);
    accepted(compile_compute(cat({{mov6_3}, loop_over_v6({readfirstlane_s21_v6, mov6_3})})));
    accepted(compile_compute(cat({{mov6_3}, loop_over_v6({readfirstlane_s21_v6, mov6_v7})})));
    refused(compile_compute(cat({{mov6_3}, loop_over_v6({readfirstlane_s21_v6, mov6_s8})})),
            "fabricated on the back edge");
}

TEST(LoadedArbitrary, ALoadedAddressRetainsItsWeakHeaderObligation) {
    // buffer_load_dword v8, v6, s[12:15], 0 offen; then use that value as an LDS address.
    // The first bounded read cannot grant the second read an unconditionally defined address.
    const Words load{0xe0301000u, 0x80030806u};
    const Words strong_read = ds(ds_read_b32, 9, 8);
    for (const auto& loads : {load, cat({load, {0xe0301000u, 0x80030808u}})}) {
        accepted(
            compile_compute(cat({{mov6_3}, loop_over_v6(cat({loads, strong_read, {mov6_3}}))})));
        accepted(compile_compute(cat({{mov6_3}, loop_over_v6(cat({loads, {mov6_v7}}))})));
        refused(
            compile_compute(cat({{mov6_3}, loop_over_v6(cat({loads, strong_read, {mov6_v7}}))})),
            "fabricated on the back edge");
    }
}
