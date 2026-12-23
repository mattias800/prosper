// The compiler names every register it reads as zero for want of a value, and only in the module
// it returns.
#include "diagnostics/perf/perf_ledger.hpp"
#include "fixtures/arbitrary_placeholder.hpp"
#include "gpu/recompiler/dispatcher/validity_source.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_missing_register_reads.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;
using prosper::gpu::dispatcher::ValiditySource;
using prosper::gpu::dispatcher::ValiditySourceScope;
namespace fixture = prosper::test::arbitrary_placeholder;
using Words = std::vector<uint32_t>;

std::string text(const std::vector<MissingRegisterRead>& reads) {
    std::string out;
    for (const auto& read : reads)
        out += (out.empty() ? "" : " ") +
               std::string(read.file == PlaceholderFile::Scalar ? "s" : "v") +
               std::to_string(read.reg) + "@" + std::to_string(read.pc) + ":" +
               missing_read_cause_name(read.cause);
    return out;
}

// v_mov_b32 v1, `source`; store v1.
Words stores(uint32_t source) {
    return {0x7e020200u | source, 0xe0702000u, 0x80020100u, 0xbf810000u};
}

std::string compute_reads(const Words& code, const ComputeShaderConfig& config) {
    const auto table = fixture::table();
    const MissingRegisterReadCapture capture;
    EXPECT_FALSE(recompile_compute(code.data(), code.size(), &table, config).empty());
    return text(capture.reads());
}

// Wave64, one thread row: a region the CFG dispatcher owns. `arm` runs on one side of the first
// branch only, and `join` is where the two sides meet.
std::string dispatched_reads(uint32_t arm, uint32_t join) {
    const Words code{
        0x7d8400f9u, 0x06069400u,   // v_cmp_eq_u32 s[20:21], v0, v0
        0xbf880002u,   // s_cbranch_execz +2
        0xbe940380u,   // s_mov_b32 s20, 0
        arm,
        join,   // pc 5
        0xbe940480u,   // s_mov_b64 s[20:21], 0
        0x7e040280u, 0x7c020100u, 0xbf860001u, 0x7e040281u, 0x7d840100u,
        0xbf870001u, 0xbf82fffdu, 0x7e040d02u, 0xbf810000u,
    };
    ComputeShaderConfig config;
    config.local_x = config.wave_size = config.native_subgroup_size = 64;
    config.local_y = 1;
    const MissingRegisterReadCapture capture;
    EXPECT_FALSE(recompile_compute(code.data(), code.size(), nullptr, config).empty());
    return text(capture.reads());
}
constexpr uint32_t kSetS30 = 0xbe9e03c1u;   // s_mov_b32 s30, -1
constexpr uint32_t kSetS31 = 0xbe9f03c1u;
constexpr uint32_t kSetV40 = 0x7e500281u;   // v_mov_b32 v40, 1
constexpr uint32_t kSetV41 = 0x7e520281u;
constexpr uint32_t kReadS30 = 0x7e0a021eu;   // v_mov_b32 v5, s30
constexpr uint32_t kReadV40 = 0x7e0a0328u;   // v_mov_b32 v5, v40

std::string explained(const Words& code, std::vector<MissingRegisterRead> reads) {
    std::vector<Rdna2Inst> ins;
    EXPECT_EQ(rdna2_walk(code.data(), code.size(), ins), code.size());
    return text(explain_missing_register_reads(std::move(reads), ins, nullptr));
}
constexpr PlaceholderFile kScalar = PlaceholderFile::Scalar;
constexpr uint32_t kAllocate = 0xbf900009u;   // s_sendmsg GS_ALLOC_REQ: a merged vertex stage
constexpr uint32_t kNop = 0xbf800000u;   // s_nop 0
constexpr uint32_t kPosition = 0xf80008cfu;   // exp pos0 done
constexpr uint32_t kEnd = 0xbf810000u;

// The reads a finished module reports, or the reason that there is none.
std::string outcome(const std::vector<uint32_t>& module, const MissingRegisterReadCapture& capture,
                    TerminalRejectCapture& rejects) {
    if (!module.empty()) return text(capture.reads());
    const auto records = rejects.take();
    return "refused: " + (records.empty() ? std::string{} : records.back().second);
}

// A pixel program launched with `users` user SGPRs.
std::string pixel(uint32_t users, Words code) {
    code.insert(code.end(), {0xf800180fu, 0u, kEnd});   // exp mrt0 v0, v0, v0, v0 done vm
    PixelSystemInputMapping inputs;
    inputs.parameter_launch = {true, users << 1};   // SPI_SHADER_PGM_RSRC2_PS.USER_SGPR
    const MissingRegisterReadCapture capture;
    TerminalRejectCapture rejects;
    return outcome(recompile_fragment(code.data(), code.size(), nullptr, &inputs), capture,
                   rejects);
}
}   // namespace

TEST(MissingRegisterReads, NamesARegisterTheLaunchNeverLoads) {
    EXPECT_EQ(compute_reads(stores(60), fixture::config()), "s60@0:never-loaded");
    EXPECT_EQ(compute_reads(stores(0x100 + 40), fixture::config()), "v40@0:never-loaded");
}

TEST(MissingRegisterReads, StaysQuietForASuppliedRegister) {
    EXPECT_EQ(compute_reads(stores(4), fixture::config()), "");
    EXPECT_EQ(compute_reads(stores(0x100), fixture::config()), "");
}

TEST(MissingRegisterReads, ReachTheAlwaysOnAlarmCounters) {
    using namespace prosper::diagnostics::perf;
    const auto programs = [] {
        return ledger().counters[static_cast<size_t>(Counter::MissingReadPrograms)].load();
    };
    const auto before = programs();
    compute_reads(stores(4), fixture::config());
    EXPECT_EQ(programs(), before);
    compute_reads(stores(60), fixture::config());
    EXPECT_EQ(programs(), before + 1);
}

TEST(MissingRegisterReads, DoesNotCallAnUnprovedLaunchUnloaded) {
    ComputeShaderConfig config;
    config.local_x = config.wave_size = config.native_subgroup_size = 64;
    config.user_sgprs.resize(12);
    EXPECT_EQ(compute_reads(stores(60), config), "s60@0:launch-unknown");
}

// A graphics user SGPR reaches the compiler through the resource table alone. One that no resource
// names is read as zero, and nothing says whether the launch loaded it.
TEST(MissingRegisterReads, NamesAGraphicsUserSgprNoResourceNames) {
    const uint32_t move = 0x7e000205u, end = 0xbf810000u;   // v_mov_b32 v0, s5
    const Words fragment{move, 0xf800180fu, 0u, end};   // exp mrt0 v0, v0, v0, v0 done vm
    const Words vertex{move, 0xf80008cfu, 0u, end};   // exp pos0 v0, v0, v0, v0 done
    {
        const MissingRegisterReadCapture capture;
        EXPECT_FALSE(recompile_fragment(fragment.data(), fragment.size()).empty());
        EXPECT_EQ(text(capture.reads()), "s5@0:launch-unknown");
    }
    const MissingRegisterReadCapture capture;
    EXPECT_FALSE(recompile_vertex(vertex.data(), vertex.size()).empty());
    EXPECT_EQ(text(capture.reads()), "s5@0:launch-unknown");
}

// #3867: the join reads 0 on the path that did write s30 as well. EXEC enables every lane, so that
// is the only path the guest takes; the validity analysis knows it and refuses the program
// (DispatchValiditySource.ADefinedWordNoVariableHoldsIsRefused).
TEST(MissingRegisterReads, NamesAScalarTheDispatcherLosesAtAJoin) {
    const ValiditySourceScope scope(ValiditySource::Plan);
    EXPECT_EQ(dispatched_reads(kSetS30, kReadS30), "s30@5:lost-write");
    EXPECT_EQ(dispatched_reads(kSetS31, kReadS30), "s30@5:launch-unknown");
}

// The dispatcher's variable for v40 starts as zero, so the zero arrives there as a loaded value.
TEST(MissingRegisterReads, NamesAVectorVariableNothingHasWritten) {
    EXPECT_EQ(dispatched_reads(kSetV41, kReadV40), "v40@5:never-loaded");
    EXPECT_EQ(dispatched_reads(kSetV40, kReadV40), "");
}

TEST(MissingRegisterReads, ReportsOnlyTheModuleTheCompilerReturns) {
    unsigned attempts = 0;
    const MissingRegisterReadCapture capture;
    const auto result = recompile_with_arbitrary_placeholders({}, [&] {
        for (int reg : {7, 9}) {
            ++attempts;
            SpirvCompute b;
            Rdna2Inst in;
            in.pc = static_cast<uint32_t>(reg);
            note_missing_register_read(b, in, kScalar, reg);
            retain_missing_register_reads(b, {},
                                          std::vector<uint32_t>{0x07230203u, 0u, uint32_t(reg)});
        }
        return std::vector<uint32_t>{0x07230203u, 0u, 9u};
    });
    EXPECT_FALSE(result.empty());
    EXPECT_EQ(attempts, 2u);
    EXPECT_EQ(text(capture.reads()), "s9@9:launch-unknown");
}

TEST(MissingRegisterReads, LeavesOutPrimMaskOnlyWhileInterpolationAloneReadsIt) {
    const uint32_t move = 0xbefc0305u, interpolate = 0xc8080000u;   // m0 = s5; v_interp_p1 v2
    const uint32_t relative = 0x7e028703u;   // v_movrels_b32 v1, v3
    EXPECT_EQ(explained({move, interpolate, 0xbf810000u}, {{0, kScalar, 5}}), "");
    EXPECT_EQ(explained({move, interpolate, relative, 0xbf810000u}, {{0, kScalar, 5}}),
              "s5@0:launch-unknown");
    // A later M0 is another value.
    EXPECT_EQ(explained({move, interpolate, 0xbefc0380u, relative, 0xbf810000u}, {{0, kScalar, 5}}),
              "");
}

TEST(MissingRegisterReads, LeavesOutTheProgramCounterOnlyWhileLoadsAloneReadIt) {
    // s_getpc_b64 s[8:9]; s_add_u32 s8, 0x744, s8; s_addc_u32 s9, 0, s9; s_load_dword vcc, s[8:9]
    const Words code{0xbe881f00u, 0x800808ffu, 0x744u,     0x82090980u,
                     0xf4001a84u, 0xfa000000u, 0xbf810000u};
    const std::vector<MissingRegisterRead> reads{{1, kScalar, 8}, {3, kScalar, 9}};
    EXPECT_EQ(explained(code, reads), "");
    Words leaks = code;
    leaks.insert(leaks.end() - 1, 0x7e020208u);   // v_mov_b32 v1, s8
    EXPECT_EQ(explained(leaks, reads), "s8@1:lost-write");
}

TEST(MissingRegisterReads, LeavesOutAWordThatOnlyFeedsADescriptor) {
    // s_and_b32 s17, s17, s2; image_sample v[0:3], v[0:1], s[8:15], s[16:19]
    const Words code{0x87110211u, 0xf0800f08u, 0x00820000u, 0xbf810000u};
    const std::vector<MissingRegisterRead> reads{{0, kScalar, 2}, {0, kScalar, 17}};
    EXPECT_EQ(explained(code, reads), "");
    Words number = code;
    number.insert(number.end() - 1, 0x7e020211u);   // v_mov_b32 v1, s17
    EXPECT_EQ(explained(number, reads), "s2@0:launch-unknown s17@0:launch-unknown");
}

// A pixel shader with a discard keeps its PRIM_MASK exemption.
TEST(MissingRegisterReads, LeavesOutPrimMaskBesideAnEarlyEnd) {
    // s_mov_b32 m0, s3; v_interp_p1_f32 v2, v0, attr0.x; s_cbranch_execz +3, past the
    // end; v_mov_b32 v0, s4; s_nop 0; s_endpgm
    const Words code{0xbefc0303u, 0xc8080000u, 0xbf880003u, 0x7e000204u, 0xbf800000u, 0xbf810000u};
    EXPECT_EQ(explained(code, {{0, kScalar, 3}, {3, kScalar, 4}}), "s4@3:launch-unknown");
}

// v_nop encodes source 0, which is s0. A merged vertex stage has a launch word there.
TEST(MissingRegisterReads, ANopReadsNoRegister) {
    const auto reads = [](uint32_t first) {
        const Words code{first, kAllocate, 0x7e000280u, kPosition, 0u, kEnd};
        const MissingRegisterReadCapture capture;
        EXPECT_FALSE(recompile_vertex(code.data(), code.size()).empty());
        return text(capture.reads());
    };
    EXPECT_EQ(reads(0x7e000000u), "");   // v_nop
    EXPECT_EQ(reads(0x7e000208u), "s8@0:launch-unknown");   // v_mov_b32 v0, s8
}

// Five user SGPRs, so hardware puts PRIM_MASK in s5 (ISA 70648 3.12.2).
TEST(MissingRegisterReads, RefusesAPixelProgramThatComputesWithPrimMask) {
    const uint32_t interpolate = 0xc8080000u, to_m0 = 0xbefc0305u;   // s_mov_b32 m0, s5
    EXPECT_EQ(pixel(5, {to_m0, interpolate, 0x7e000280u}), "");   // v_mov_b32 v0, 0
    EXPECT_EQ(pixel(5, {0x7e000205u}),
              "refused: launch-system-word s5 pc=0 has no value");   // v_mov_b32 v0, s5
    EXPECT_EQ(pixel(5, {to_m0, interpolate, 0x7e00027cu}),   // v_mov_b32 v0, m0
              "refused: launch-system-word s5 pc=0 has no value");
    EXPECT_EQ(pixel(5, {0xbe850380u, 0x7e000205u}), "");   // s_mov_b32 s5, 0
    // The words on either side of it keep the alarm: one is user data, the other is not known.
    EXPECT_EQ(pixel(6, {0x7e000205u}), "s5@0:launch-unsupplied");
    EXPECT_EQ(pixel(4, {0x7e000205u}), "s5@0:launch-unknown");
}

TEST(MissingRegisterReads, RefusesAMergedVertexProgramThatComputesWithASystemWord) {
    const auto vertex = [](uint32_t allocate, uint32_t source) {
        const Words code{allocate, 0x7e000200u | source, kPosition, 0u, kEnd};
        const MissingRegisterReadCapture capture;
        TerminalRejectCapture rejects;
        return outcome(recompile_vertex(code.data(), code.size()), capture, rejects);
    };
    EXPECT_EQ(vertex(kAllocate, 0), "refused: launch-system-word s0 pc=1 has no value");
    EXPECT_EQ(vertex(kAllocate, 7), "refused: launch-system-word s7 pc=1 has no value");
    EXPECT_EQ(vertex(kAllocate, 1), "refused: launch-system-word s1 pc=1 has no value");
    EXPECT_EQ(vertex(kAllocate, 4), "refused: launch-system-word s4 pc=1 has no value: "
                                    "off-chip LDS base (tessellation)");
    EXPECT_EQ(vertex(kAllocate, 2), "s2@1:launch-unknown");   // compiled, with the alarm
    EXPECT_EQ(vertex(kAllocate, 3), "");   // the merged wave information is supplied
    EXPECT_EQ(vertex(kAllocate, 8), "s8@1:launch-unknown");
    EXPECT_EQ(vertex(kNop, 0), "s0@1:launch-unknown");   // not known to be a merged stage
}

// Another path may still bring the launch word, but the zero is the emitter's: the alarm names it.
TEST(MissingRegisterReads, DoesNotCallALostWriteALaunchWord) {
    const auto refuses = [](uint32_t first) {
        const Words code{first, 0x7e000205u, kEnd};   // v_mov_b32 v0, s5
        std::vector<Rdna2Inst> ins;
        rdna2_walk(code.data(), code.size(), ins);
        SpirvCompute b;
        note_missing_register_read(b, ins.at(1), kScalar, 5);
        return refuse_launch_system_read(b, ins, 5, 1);
    };
    EXPECT_TRUE(refuses(kNop));
    EXPECT_FALSE(refuses(0xbe850380u));   // s_mov_b32 s5, 0
}
