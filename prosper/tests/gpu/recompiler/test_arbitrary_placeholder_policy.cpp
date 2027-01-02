// One Hard root vetoes admission; empty/lost/unknown slices must never become unloaded.
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_whole_lane_vgprs.hpp"
#include "gpu/recompiler/rdna2_diagnostic_attempt.hpp"
#include "gpu/recompiler/ir/lower/ds_case_lowering.hpp"
#include "diagnostics/perf/perf_ledger.hpp"
#include <vector>
#include <memory>
#include <cstdint>
#include <algorithm>
#include <string>
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "fixtures/arbitrary_placeholder.hpp"
#include "bpermute_spirv_oracle.hpp"
#include "diagnostics/perf/arbitrary_placeholder.hpp"
#include "diagnostics/perf/perf_alarms.hpp"
#include "diagnostics/exit_reports.hpp"
#include <gtest/gtest.h>

namespace {
using namespace prosper::gpu;
PlaceholderRoots roots(PlaceholderOrigin kind) {
    return {{PlaceholderOrigin::Unloaded, {PlaceholderFile::Vector, 8}},
            {kind, {PlaceholderFile::Scalar, 60}}};
}
} // namespace

TEST(ArbitraryPlaceholderPolicy, EveryOtherOriginIsAHardVeto) {
    EXPECT_TRUE(placeholder_roots_are_unloaded(roots(PlaceholderOrigin::Unloaded)));
    EXPECT_FALSE(placeholder_roots_are_unloaded({}));
    for (auto kind :
         {PlaceholderOrigin::LaunchInput, PlaceholderOrigin::Spill,
          PlaceholderOrigin::UnknownLaunch, PlaceholderOrigin::LostDefinition,
          PlaceholderOrigin::UnmodelledTransfer, PlaceholderOrigin::TraceBudget,
          PlaceholderOrigin::Unreachable, PlaceholderOrigin::UnprovedMemoryResult,
          PlaceholderOrigin::UnprovedStrongRead, PlaceholderOrigin::UnmodelledScalarPublication})
        EXPECT_FALSE(placeholder_roots_are_unloaded(roots(kind))) << static_cast<int>(kind);
}

TEST(ArbitraryPlaceholderPolicy, ASecondOperandCannotHideALostDefinition) {
    const std::vector<uint32_t> code{0x7e0c0281u, 0x7d841106u, 0xbf810000u};
    auto program = std::make_shared<PlaceholderOriginProgram>();
    ASSERT_EQ(rdna2_walk(code.data(), code.size(), program->instructions), code.size());
    program->entry_full_exec = program->vector_profile_known = true;
    RegState rs;
    rs.placeholder_origin_program = program;
    rs.vreg[6] = rs.vreg[8] = 1;
    rs.vreg_source_marks[6].placeholder = rs.vreg_source_marks[8].placeholder = true;
    const auto found = fresh_placeholder_roots(rs, program->instructions[1]);
    const auto text = format_placeholder_origins(found);
    EXPECT_NE(text.find("origin=lost-definition word=v6"), std::string::npos) << text;
    EXPECT_NE(text.find("origin=unloaded word=v8"), std::string::npos) << text;
    EXPECT_FALSE(placeholder_roots_are_unloaded(found));
}

TEST(ArbitraryPlaceholderPolicy, OnlyTheSelectedRetryPublishesReadMetadata) {
    unsigned attempts = 0;
    const auto result = recompile_with_arbitrary_placeholders({}, [&] {
        ++attempts;
        SpirvCompute b;
        if (!admit_arbitrary_placeholder_read(b, 7, ArbitraryPlaceholderRead::FreshMask,
                                              roots(PlaceholderOrigin::Unloaded)))
            return std::vector<uint32_t>{};
        std::vector<uint32_t> module{0x07230203u, 0x00010300u, 0, 1, 0};
        module.insert(module.end(), b.debug.begin(), b.debug.end());
        return module;
    });
    EXPECT_EQ(attempts, 2u);
    EXPECT_EQ(arbitrary_placeholder_reads(result).fresh_mask, 1u);
}

// The dispatcher would take the program at once, but its module can be many times slower.
TEST(ArbitraryPlaceholderPolicy, TheStructuredRetryComesBeforeTheDispatcher) {
    std::vector<uint32_t> structured{1}, dispatcher{2}, dispatcher_retry{3};
    for (const bool structured_works : {true, false}) {
        std::string order;
        const auto result = recompile_with_arbitrary_placeholders({}, [&] {
            SpirvCompute b;
            const bool allowed = admit_arbitrary_placeholder_read(
                b, 7, ArbitraryPlaceholderRead::FreshMask, roots(PlaceholderOrigin::Unloaded));
            order += allowed ? 'S' : 's';
            if (allowed && structured_works) return structured;
            if (defer_dispatcher_retry()) return std::vector<uint32_t>{};
            order += allowed ? 'D' : 'd';
            return allowed ? dispatcher_retry : dispatcher;
        });
        EXPECT_EQ(result, structured_works ? structured : dispatcher);
        EXPECT_EQ(order, structured_works ? "sS" : "sSsd");
    }
    EXPECT_FALSE(defer_dispatcher_retry());
}

// The same words through the same emitter refuse again: the second time around starts where the
// first one turned back, with the refusal it had.
TEST(ArbitraryPlaceholderPolicy, TheSecondRoundDoesNotRepeatTheStructuredRefusal) {
    constexpr uint64_t kProgram = 0x5e0u;
    const RecompileDiagnosticContext program{RecompileDiagnosticStage::Compute, kProgram};
    std::string order;
    const auto result = recompile_with_arbitrary_placeholders(program, [&] {
        SpirvCompute b;
        const bool allowed = arbitrary_placeholder_retry_active();
        RecompileDiagnosticAttempt refusal;
        StructuredRefusal structured;
        if (const StructuredRefusal* const known = known_structured_refusal()) {
            order += allowed ? 'K' : 'k';
            structured = *known;
            refusal.say_again(known->diagnostics);
        } else {
            order += allowed ? 'S' : 's';
            admit_arbitrary_placeholder_read(b, 7, ArbitraryPlaceholderRead::FreshMask,
                                             roots(PlaceholderOrigin::Unloaded));
            log_recompile_diagnostic(program, "structured", "terminal", "allowed=%d", allowed);
            structured = {.dispatcher_untried = allowed, .diagnostics = refusal.records()};
        }
        if (defer_dispatcher_retry(structured)) return std::vector<uint32_t>{};
        EXPECT_EQ(structured.dispatcher_untried, allowed);
        order += allowed ? 'D' : 'd';
        refusal.commit();
        return std::vector<uint32_t>{};
    });
    EXPECT_TRUE(result.empty());
    EXPECT_EQ(order, "sSkdKD");
    EXPECT_EQ(last_terminal_reject_reason(kProgram), "structured allowed=1");
}

// A pass that ran to its end without putting anything off is not run again at all.
TEST(ArbitraryPlaceholderPolicy, TheSecondRoundSkipsAPassThatWasRefusedForGood) {
    std::string order;
    const std::vector<uint32_t> dispatcher{2};
    const auto result = recompile_with_arbitrary_placeholders({}, [&] {
        const bool allowed = arbitrary_placeholder_retry_active();
        order += allowed ? 'S' : 's';
        if (!allowed) {   // nothing to wait for yet, and then the dispatcher reads such a word
            EXPECT_FALSE(defer_dispatcher_retry());
            order += 'd';
            doubt_unwritten_word();
            return std::vector<uint32_t>{};
        }
        if (defer_dispatcher_retry()) return std::vector<uint32_t>{};
        order += 'D';
        return std::vector<uint32_t>(dispatcher);
    });
    EXPECT_EQ(result, dispatcher);
    EXPECT_EQ(order, "sdSSD");
}

// Another layout of a pixel program does not supply a word that no path wrote.
TEST(ArbitraryPlaceholderPolicy, OtherLayoutsWaitForTheRetry) {
    std::vector<uint32_t> retried{1}, layout{2};
    for (const bool retry_works : {true, false}) {
        std::string order;
        const auto result = recompile_with_arbitrary_placeholders({}, [&] {
            SpirvCompute b;
            const bool allowed = admit_arbitrary_placeholder_read(
                b, 7, ArbitraryPlaceholderRead::FreshMask, roots(PlaceholderOrigin::Unloaded));
            order += allowed ? 'U' : 'u';
            if (allowed && retry_works) return std::vector<uint32_t>(retried);
            if (defer_other_routes()) return std::vector<uint32_t>{};
            order += allowed ? 'L' : 'l';
            return allowed ? std::vector<uint32_t>{} : layout;
        });
        EXPECT_EQ(result, retry_works ? retried : layout);
        EXPECT_EQ(order, retry_works ? "uU" : "uULul");
    }
}

TEST(ArbitraryPlaceholderPolicy, OneChangedLaunchOrSpillRootKeepsTheReadRefused) {
    for (auto kind : {PlaceholderOrigin::LaunchInput, PlaceholderOrigin::Spill}) {
        unsigned attempts = 0;
        const auto result = recompile_with_arbitrary_placeholders({}, [&] {
            ++attempts;
            SpirvCompute b;
            if (attempts == 1) {
                EXPECT_FALSE(admit_arbitrary_placeholder_read(
                    b, 7, ArbitraryPlaceholderRead::FreshMask, roots(PlaceholderOrigin::Unloaded)));
                return std::vector<uint32_t>{};
            }
            EXPECT_FALSE(admit_arbitrary_placeholder_read(b, 7, ArbitraryPlaceholderRead::FreshMask,
                                                          roots(kind)));
            EXPECT_TRUE(b.debug.empty());
            return std::vector<uint32_t>{};
        });
        EXPECT_TRUE(result.empty());
        EXPECT_EQ(attempts, 2u);
    }
}

TEST(ArbitraryPlaceholderPolicy, ASuccessfulOriginalAttemptIsNeverRetried) {
    unsigned attempts = 0;
    const std::vector<uint32_t> original{1, 2, 3};
    const auto result = recompile_with_arbitrary_placeholders({}, [&] {
        ++attempts;
        SpirvCompute b;
        EXPECT_FALSE(admit_arbitrary_placeholder_read(b, 7, ArbitraryPlaceholderRead::FreshMask,
                                                      roots(PlaceholderOrigin::Unloaded)));
        return std::vector<uint32_t>(original);
    });
    EXPECT_EQ(result, original);
    EXPECT_EQ(attempts, 1u);
}

TEST(ArbitraryPlaceholderPolicy, SelectingANestedAttemptKeepsOnlyItsDiagnostics) {
    constexpr uint64_t address = 0x5497b00300ull;
    RecompileDiagnosticContext context{RecompileDiagnosticStage::Compute, address};
    TerminalRejectCapture capture;
    RecompileDiagnosticAttempt original;
    log_recompile_diagnostic(context, "recompile-reject", "terminal", "original record");
    RecompileDiagnosticAttempt selected;
    log_recompile_diagnostic(context, "recompile-reject", "terminal", "selected record");
    original.replace_with(selected);
    const auto records = capture.take();
    ASSERT_EQ(records.size(), 1u);
    EXPECT_NE(records.front().second.find("selected record"), std::string::npos);
    EXPECT_EQ(records.front().second.find("original record"), std::string::npos);
}

TEST(ArbitraryPlaceholderPolicy, ARejectedRetryReportsItsActualHardCause) {
    constexpr uint64_t address = 0x5497b00500ull;
    const RecompileDiagnosticContext context{RecompileDiagnosticStage::Compute, address};
    TerminalRejectCapture capture;
    unsigned attempts = 0;
    const auto result = recompile_with_arbitrary_placeholders(context, [&] {
        SpirvCompute b;
        const bool first = ++attempts == 1;
        const auto input = roots(first ? PlaceholderOrigin::Unloaded : PlaceholderOrigin::Spill);
        EXPECT_FALSE(
            admit_arbitrary_placeholder_read(b, 7, ArbitraryPlaceholderRead::FreshMask, input));
        log_recompile_diagnostic(context, "recompile-reject", "terminal",
                                 first ? "original unloaded refusal" : "actual missing spill");
        return std::vector<uint32_t>{};
    });
    EXPECT_TRUE(result.empty());
    EXPECT_EQ(attempts, 2u);
    const auto records = capture.take();
    ASSERT_EQ(records.size(), 1u);
    EXPECT_NE(records.front().second.find("actual missing spill"), std::string::npos);
    EXPECT_EQ(records.front().second.find("original unloaded refusal"), std::string::npos);
}

TEST(ArbitraryPlaceholderPolicy, ActualCompilerAdmissionReachesTheWindowAndExitReport) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    namespace perf = prosper::diagnostics::perf;
    auto& ledger = perf::ledger();
    perf::AlarmEngine engine({.window_ns = 1'000'000'000, .log = nullptr});
    engine.on_flip(1'000'000'000, ledger, 60);
    const auto words = fixture::scalar_relay();
    const auto resources = fixture::table();
    constexpr uint64_t address = 0x5497b10400ull;
    testing::internal::CaptureStderr();
    const auto module = recompile_compute(words.data(), words.size(), &resources, fixture::config(),
                                          {RecompileDiagnosticStage::Compute, address});
    prosper::diagnostics::flush_exit_reports();
    const auto output = testing::internal::GetCapturedStderr();
    ASSERT_FALSE(module.empty()) << last_terminal_reject_reason(address);
    const auto reads = arbitrary_placeholder_reads(module);
    EXPECT_GT(reads.total(), 0u);
    const auto alarms = engine.on_flip(2'000'000'000, ledger, 60);
    const auto alarm = std::find_if(alarms.begin(), alarms.end(), [](const auto& row) {
        return std::string_view(row.rule) == "arbitrary-placeholder-admitted";
    });
    ASSERT_NE(alarm, alarms.end());
    EXPECT_EQ(alarm->value, 1);
    EXPECT_NE(alarm->detail.find("reads=" + std::to_string(reads.total())), std::string::npos);
    EXPECT_NE(output.find("rule=arbitrary-placeholder-admitted program=0x5497b10400"),
              std::string::npos);
    EXPECT_NE(output.find("summary observer=arbitrary-placeholder-admitted program=0x5497b10400"),
              std::string::npos);
}

TEST(ArbitraryPlaceholderPolicy, AnAtomicAtAnUnloadedAddressKeepsItsResultHard) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    auto words = fixture::Words{0xd8800000u, 0x06000007u, 0x7d840d06u};
    fixture::append_output(words);
    const auto resources = fixture::table();
    constexpr uint64_t address = 0x5497b00600ull;
    const auto module = recompile_compute(words.data(), words.size(), &resources, fixture::config(),
                                          {RecompileDiagnosticStage::Compute, address});
    EXPECT_TRUE(module.empty());
    const auto reason = last_terminal_reject_reason(address);
    EXPECT_NE(reason.find("origin=unproved-memory-result word=v6 at=0"), std::string::npos)
        << reason;
}

// Gollum's transparency lists (cs 0x5018a30000) add a count that its indexed register writes leave
// in doubt. The result is the counter's old value, and the address is known.
TEST(ArbitraryPlaceholderPolicy, AnAtomicOfAnUnloadedAmountGivesTheOldWord) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    const auto refusal = [](uint32_t operands, uint64_t address) {
        // ds_add_rtn_u32 v6, <address>, <amount>; v_cmp_eq_u32 vcc, v6, v6
        auto words = fixture::Words{0xd8800000u, operands, 0x7d840d06u};
        fixture::append_output(words);
        const auto resources = fixture::table();
        const auto module =
            recompile_compute(words.data(), words.size(), &resources, fixture::config(),
                              {RecompileDiagnosticStage::Compute, address});
        return module.empty() ? "refused: " + last_terminal_reject_reason(address) : std::string{};
    };
    EXPECT_EQ(refusal(0x06000700u, 0x5497b00610ull), "") << "address v0, amount v7";
    EXPECT_NE(refusal(0x06000007u, 0x5497b00620ull), "") << "address v7, amount v0";
}

TEST(ArbitraryPlaceholderPolicy, AnUnboundedLoopReadRetainsItsStrongObligation) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    auto words = fixture::loop_relay();
    words.insert(words.begin(), 0x7e0c0283u); // genuine preheader v6=3
    words.insert(words.begin() + 2, {0xd8d80000u, 0x08000006u}); // unbounded LDS address v6
    words[8] = 0xbf85fff9u; // back edge to the LDS read at header2
    const auto resources = fixture::table();
    auto launch = fixture::config();
    launch.dispatcher_retry =
        false;   // What the structured emitter refuses, not what its retry compiles.
    constexpr uint64_t address = 0x5497b00700ull;
    const auto module = recompile_compute(words.data(), words.size(), &resources, launch,
                                          {RecompileDiagnosticStage::Compute, address});
    EXPECT_TRUE(module.empty());
    const auto reason = last_terminal_reject_reason(address);
    EXPECT_NE(reason.find("origin=unproved-strong-read word=v6 at=2"), std::string::npos) << reason;
}

namespace {
// loop: vcc = v6 == v0, with v6 unloaded on the first pass; a buffer load then writes v6.
std::vector<uint32_t> admit_before_the_load(const std::vector<bool>& emitted) {
    const std::vector<uint32_t> words{0x7d840106u, 0xe0302000u, 0x80010600u, 0xbf85fffcu,
                                      0xbf810000u};
    return recompile_with_arbitrary_placeholders({}, [&]() -> std::vector<uint32_t> {
        PlaceholderOriginProgram program;
        rdna2_walk(words.data(), words.size(), program.instructions);
        program.vectors = compute_launch_vgprs(0);
        program.supplied_vectors.insert(0);
        program.entry_full_exec = program.vector_profile_known = program.scalar_profile_known =
            true;
        for (int word = 4; word < 8; ++word) program.loaded_scalars.insert(word);
        program.observations->genuine_resources[1] = true;
        const auto roots = placeholder_roots_before(program, 0, {{PlaceholderFile::Vector, 6}});
        SpirvCompute b;
        if (!admit_arbitrary_placeholder_read(b, 0, ArbitraryPlaceholderRead::FreshMask, roots))
            return {};
        for (const bool holds : emitted) settle_memory_contract(1, holds);
        return {0x07230203u, 0x00010300u, 0u, 1u, 0u};
    });
}
}   // namespace

// The predicate asks about v6 before the load that makes it is emitted, so the module waits for that
// load's contract.
TEST(ArbitraryPlaceholderPolicy, ALoadRoundTheBackEdgeIsProvedWhenItIsEmitted) {
    EXPECT_FALSE(admit_before_the_load({true}).empty());
    EXPECT_TRUE(admit_before_the_load({false}).empty());
    EXPECT_TRUE(admit_before_the_load({true, false}).empty());   // on one of its two paths
    EXPECT_TRUE(admit_before_the_load({}).empty());   // it was never emitted
}

// A form of the program that was given up says nothing about the form that is returned.
TEST(ArbitraryPlaceholderPolicy, EachFormOfAProgramProvesItsOwnLoads) {
    const auto compile = [](bool first, bool second) {
        int attempt = 0;
        return recompile_with_arbitrary_placeholders({}, [&]() -> std::vector<uint32_t> {
            if (++attempt == 1) {   // only this makes the wrapper try again
                SpirvCompute b;
                admit_arbitrary_placeholder_read(
                    b, 0, ArbitraryPlaceholderRead::FreshMask,
                    {{PlaceholderOrigin::Unloaded, {PlaceholderFile::Vector, 6}, 0}});
                return {};
            }
            const auto form = [](bool holds) {
                const MemoryContractScope contracts;
                assume_memory_contract(1);
                settle_memory_contract(1, holds);
                return MemoryContractScope::holds({});
            };
            EXPECT_EQ(form(first), first);
            if (!form(second)) return {};
            return {0x07230203u, 0x00010300u, 0u, 1u, 0u};
        });
    };
    EXPECT_FALSE(compile(false, true).empty());
    EXPECT_TRUE(compile(true, false).empty());
}

namespace {
// An exact host subgroup supplies the whole-wave value, so the retry may publish it.
void publishes(const std::vector<uint32_t>& words, uint64_t address,
               const std::vector<uint32_t>& expected) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    const auto resources = fixture::table();
    const auto module = recompile_compute(words.data(), words.size(), &resources, fixture::config(),
                                          {RecompileDiagnosticStage::Compute, address});
    ASSERT_FALSE(module.empty()) << last_terminal_reject_reason(address);
    bpermute_oracle::Interpreter vm(module);
    vm.native_subgroup_width = 64;
    vm.supplied_push_constants = fixture::config().user_sgprs;
    const auto actual = vm.run(64, fixture::Words(64, 0xdeadbeefu));
    ASSERT_TRUE(vm.error.empty()) << vm.error;
    EXPECT_EQ(actual, expected);
}
}   // namespace

TEST(ArbitraryPlaceholderPolicy, AReadfirstLoopPublishesTheFirstLanesValue) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    // Each lane's own value would store 7 + lane.
    publishes(fixture::readfirst_loop_relay(), 0x5497b00900ull, fixture::Words(64, 7));
}

TEST(ArbitraryPlaceholderPolicy, AStraightReadfirstPublishesTheFirstLanesValue) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    // Only lane 0 equals the value it published; each lane's own value would store 11 everywhere.
    publishes(fixture::readfirst_straight_relay(), 0x5497b00a00ull, fixture::cmpx_expected());
}

TEST(ArbitraryPlaceholderPolicy, AnIndependentPublicationIsTheWavesBeforeAndAfterAdmission) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    for (bool after : {false, true})
        publishes(fixture::readfirst_independent_relay(after), 0x5497b00b00ull + after,
                  fixture::Words(64, 7));
}

// A broadcast makes the value the wave's, not a defined one. A spill the guest may have lost is no
// arbitrary word, and v_readfirstlane_b32 may not turn it into one.
TEST(ArbitraryPlaceholderPolicy, ABroadcastKeepsAHardMissingValueHard) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    const auto compile = [](std::vector<uint32_t> words, bool lost, uint64_t address) {
        words.insert(words.end(), {0x7e280506u, 0x7d840014u});   // s20 = first(v6); vcc = s20 == v0
        fixture::append_output(words);
        if (lost)
            words = fixture::with_missing_spill_root(words, 60);
        else
            words.insert(words.begin(), 0xbebc0380u);   // s60 = 0
        const auto resources = fixture::table();
        return recompile_compute(words.data(), words.size(), &resources, fixture::config(),
                                 {RecompileDiagnosticStage::Compute, address});
    };
    const std::vector<uint32_t> everywhere{0x7e0c023cu};   // v6 = s60
    // v6 = 7 in the lanes from 32 on: lane 0, the first behind it, still has the lost word.
    const std::vector<uint32_t> partly{
        0x7e0c023cu, 0xbe94047eu, 0xd4c6006au, 0x100u | (0xa0u << 9u),
        0xbe96246au, 0x7e0c0287u, 0xbefe0414u};
    uint64_t address = 0x5497b01a00ull;
    for (const auto& words : {everywhere, partly}) {
        EXPECT_FALSE(compile(words, false, ++address).empty())
            << last_terminal_reject_reason(address);
        EXPECT_TRUE(compile(words, true, ++address).empty());
        EXPECT_NE(last_terminal_reject_reason(address).find("origin=spill"), std::string::npos)
            << last_terminal_reject_reason(address);
    }
}

// The structured emitters run each lane through an index waterfall once with its own value, so
// there is no broadcast to publish, and the refusal stands.
TEST(ArbitraryPlaceholderPolicy, AWaterfallThatRunsOncePerLanePublishesNothing) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    std::vector<uint32_t> words{
        0x7e0c023cu, 0x7d840d06u,   // v6 = unloaded s60; vcc = (v6 == v6)
        0xbe94047eu, 0xbe96047eu,   // s[20:21] = remaining lanes = s[22:23] = exec
        0x7e300506u,   // s24 = readfirstlane(v6)
        0x7da40c18u,   // v_cmpx_eq_u32 s24, v6
        0x7e020218u,   // v1 = s24
        0x8a947e14u, 0xbefe0414u,   // remaining &= ~exec; exec = remaining
        0xbf85fffau,   // s_cbranch_scc1 to the read
        0xbefe0416u,
    };
    fixture::append_output(words);
    const auto resources = fixture::table();
    auto launch = fixture::config();
    launch.dispatcher_retry =
        false;   // What the structured emitter refuses, not what its retry compiles.
    constexpr uint64_t address = 0x5497b01b00ull;
    EXPECT_TRUE(recompile_compute(words.data(), words.size(), &resources, launch,
                                  {RecompileDiagnosticStage::Compute, address})
                    .empty());
    EXPECT_NE(last_terminal_reject_reason(address).find(
                  "origin=unmodelled-scalar-publication word=s24 at=4"),
              std::string::npos)
        << last_terminal_reject_reason(address);
}

TEST(ArbitraryPlaceholderPolicy, AnUnrelatedUnknownLaunchReadStaysHardBeforeAndAfterThePredicate) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    const auto resources = fixture::table();
    for (bool before : {false, true}) {
        const auto words = fixture::data_after_predicate(true, before);
        const uint64_t address = 0x5497b00e00ull + before;
        const auto module =
            recompile_compute(words.data(), words.size(), &resources, fixture::config(),
                              {RecompileDiagnosticStage::Compute, address});
        EXPECT_TRUE(module.empty());
        EXPECT_NE(last_terminal_reject_reason(address).find("origin=unknown-launch word=s12"),
                  std::string::npos)
            << last_terminal_reject_reason(address);
    }
}

TEST(ArbitraryPlaceholderPolicy, ADirectExportCannotPublishAnUnsuppliedLaunchWordAfterAdmission) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    PixelSystemInputMapping inputs;
    inputs.ena = inputs.addr = 1; // raw perspective v0/v1 are real, unsupplied launch inputs
    for (bool unknown : {false, true}) {
        const auto words = fixture::pixel_export_after_predicate(unknown);
        const uint64_t address = 0x5497b00f00ull + unknown;
        const auto module =
            recompile_fragment(words.data(), words.size(), nullptr, &inputs, UINT32_MAX, nullptr,
                               false, {RecompileDiagnosticStage::Fragment, address});
        EXPECT_EQ(module.empty(), unknown) << last_terminal_reject_reason(address);
        if (!unknown) EXPECT_GT(arbitrary_placeholder_reads(module).total(), 0u);
        if (unknown)
            EXPECT_NE(last_terminal_reject_reason(address).find("origin=launch-input word=v0"),
                      std::string::npos)
                << last_terminal_reject_reason(address);
    }
}

// s40 is 7 on one path and was never loaded on the other: the join keeps the 7.
TEST(ArbitraryPlaceholderPolicy, AWordWrittenOnOneSideSurvivesAJoinWithAnUnloadedOne) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    const auto words = fixture::dropped_definition_after_join();
    const auto resources = fixture::table();
    for (uint32_t path : {0u, 1u}) {
        auto launch = fixture::config();
        launch.user_sgprs[4] = path;
        launch.force_exchange_dispatcher = true;
        const auto module = recompile_compute(words.data(), words.size(), &resources, launch);
        ASSERT_FALSE(module.empty());
        bpermute_oracle::Interpreter vm(module);
        vm.native_subgroup_width = 64;
        vm.supplied_push_constants = launch.user_sgprs;
        const auto actual = vm.run(64, fixture::Words(64, 0xdeadbeefu));
        ASSERT_TRUE(vm.error.empty()) << vm.error;
        EXPECT_EQ(actual, fixture::Words(64, path ? 11 : 22));
    }
}

// The number of lanes that take the arm is 3 on one path and was never loaded on the other. Each arm
// writes v7, so v7 is the program's whichever lanes those are.
TEST(ArbitraryPlaceholderPolicy, ANumberLoadedOnOnePathMayChooseTheLanesOfAnArm) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    fixture::Words words = {
        0xbf068004,   // s_cmp_eq_u32 s4, 0
        0xbf850001,   // s_cbranch_scc1 +1
        0xbea90383,   // s_mov_b32 s41, 3
        0x7e0e0285,   // v_mov_b32 v7, 5
        0x7d880029,   // v_cmp_gt_u32 vcc, s41, v0
        0xbe94246a,   // s_and_saveexec_b64 s[20:21], vcc
        0xbf880001,   // s_cbranch_execz +1
        0x7e0e0289,   // v_mov_b32 v7, 9
        0xbefe0414,   // s_mov_b64 exec, s[20:21]
        0xbf068004,   // s_cmp_eq_u32 s4, 0
        0xbf850000,   // s_cbranch_scc1 +0
        0x7e020307,   // v_mov_b32 v1, v7
        0xe0702000, 0x80020100,   // buffer_store_dword v1, v0, s[8:11] idxen
        0xbf810000,
    };
    const auto resources = fixture::table();
    for (uint32_t path : {0u, 1u}) {
        auto launch = fixture::config();
        launch.user_sgprs[4] = path;
        launch.force_exchange_dispatcher = true;
        const uint64_t address = 0x5497b02100ull + path;
        const auto module = recompile_compute(words.data(), words.size(), &resources, launch,
                                              {RecompileDiagnosticStage::Compute, address});
        ASSERT_FALSE(module.empty()) << last_terminal_reject_reason(address);
        bpermute_oracle::Interpreter vm(module);
        vm.native_subgroup_width = 64;
        vm.supplied_push_constants = launch.user_sgprs;
        const auto actual = vm.run(64, fixture::Words(64, 0xdeadbeefu));
        ASSERT_TRUE(vm.error.empty()) << vm.error;
        for (uint32_t lane = 0; lane < 64; ++lane)
            EXPECT_EQ(actual[lane], path && lane < 3 ? 9u : 5u) << "lane " << lane;
    }
}

TEST(ArbitraryPlaceholderPolicy, ImplicitScalarOperandsRemainHardOnTheRetry) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    const auto words = fixture::implicit_compare_after_predicate(true);
    const auto resources = fixture::table();
    constexpr uint64_t address = 0x5497b01200ull;
    const auto module = recompile_compute(words.data(), words.size(), &resources, fixture::config(),
                                          {RecompileDiagnosticStage::Compute, address});
    EXPECT_TRUE(module.empty());
    EXPECT_NE(last_terminal_reject_reason(address).find("origin=unknown-launch word=s12"),
              std::string::npos)
        << last_terminal_reject_reason(address);
}

TEST(ArbitraryPlaceholderPolicy, ABufferStoreCannotPublishAnUnsuppliedLaunchWordAfterAdmission) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    PixelSystemInputMapping inputs;
    inputs.ena = inputs.addr = 1;
    const auto resources = fixture::table();
    for (bool unknown : {false, true}) {
        const auto words = fixture::pixel_store_after_predicate(unknown);
        const uint64_t address = 0x5497b01400ull + unknown;
        const auto module =
            recompile_fragment(words.data(), words.size(), &resources, &inputs, UINT32_MAX, nullptr,
                               false, {RecompileDiagnosticStage::Fragment, address});
        EXPECT_EQ(module.empty(), unknown) << last_terminal_reject_reason(address);
        if (!unknown) EXPECT_GT(arbitrary_placeholder_reads(module).total(), 0u);
        if (unknown)
            EXPECT_NE(last_terminal_reject_reason(address).find("origin=launch-input word=v0"),
                      std::string::npos)
                << last_terminal_reject_reason(address);
    }
}

// The way around the spill (s4 = 1) reads v255 as it was launched: no word the program could depend
// on. The way through it must still find the spilled one.
TEST(ArbitraryPlaceholderPolicy, ASpillOneWayIntoALoopSkipsIsReadAsTheRegisterCame) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    const auto words = fixture::spill_skipped_before_loop();
    const auto resources = fixture::table();
    for (uint32_t path : {0u, 1u}) {
        auto launch = fixture::config();
        launch.user_sgprs[0] = 7;
        launch.user_sgprs[4] = path;
        const auto module = recompile_compute(words.data(), words.size(), &resources, launch);
        ASSERT_FALSE(module.empty());
        bpermute_oracle::Interpreter vm(module);
        vm.native_subgroup_width = 64;
        vm.supplied_push_constants = launch.user_sgprs;
        const auto out = vm.run_buffers(64, {{3, fixture::Words(64, 0xdeadbeefu)}}, 3);
        ASSERT_TRUE(vm.error.empty()) << vm.error;
        if (path == 0)
            EXPECT_EQ(out, fixture::Words(64, 7)) << "the way that spills keeps its word";
    }
}

namespace {
// A constant-lane WRITELANE keeps the other lanes' words. `lost` compiles as if it did not, as the
// vertex shell does: the guards must then refuse the reader instead of handing it a zero.
void expect_lost_word_refused(const std::vector<uint32_t>& words,
                              const prosper::gpu::ShaderResourceTable& resources,
                              const prosper::gpu::ComputeShaderConfig& launch, uint64_t address,
                              const char* reader) {
    const WholeLaneWithholdForTest lost;
    EXPECT_TRUE(recompile_compute(words.data(), words.size(), &resources, launch,
                                  {RecompileDiagnosticStage::Compute, address})
                    .empty());
    const auto reason = last_terminal_reject_reason(address);
    EXPECT_NE(reason.find(reader), std::string::npos) << reason;
}

void expect_values(const std::vector<uint32_t>& words,
                   const prosper::gpu::ShaderResourceTable& resources,
                   const prosper::gpu::ComputeShaderConfig& launch, uint64_t address,
                   const std::vector<uint32_t>& expected) {
    const auto module = recompile_compute(words.data(), words.size(), &resources, launch,
                                          {RecompileDiagnosticStage::Compute, address});
    ASSERT_FALSE(module.empty()) << last_terminal_reject_reason(address);
    bpermute_oracle::Interpreter vm(module);
    vm.native_subgroup_width = 64;
    vm.supplied_push_constants = launch.user_sgprs;
    const auto actual = vm.run(64, std::vector<uint32_t>(64, 0xdeadbeefu));
    ASSERT_TRUE(vm.error.empty()) << vm.error;
    EXPECT_EQ(actual, expected);
}
}   // namespace

TEST(ArbitraryPlaceholderPolicy, AnEarlyAddtidStoreCannotReplaceARetainedWritelaneValueWithZero) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    const auto words = fixture::addtid_after_writelane();
    const auto resources = fixture::table();
    auto launch = fixture::config();
    launch.user_sgprs[0] = 13;
    launch.lds_bytes = 256;
    // WRITELANE preserves the other 63 initialized lanes.
    fixture::Words expected(64, 7);
    expected[0] = 13;
    expect_values(words, resources, launch, 0x5497b02000ull, expected);
    expect_lost_word_refused(words, resources, launch, 0x5497b02001ull, "pc=4 ");
}

TEST(ArbitraryPlaceholderPolicy, EarlyDsShuffleAndGdsReadersCannotPublishALostOrdinaryWord) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    constexpr uint32_t kBpermute = 0xdacc0000u, kQuadPermute = 0xd8d4801fu, kGdsRead = 0xd8da0000u;
    for (uint32_t operation : {kBpermute, kQuadPermute, kGdsRead}) {
        SCOPED_TRACE(operation);
        auto words = fixture::addtid_after_writelane();
        words[4] = operation;
        words[5] = operation == kBpermute ? 0x01000600u : 0x01000006u;
        words[7] = words[8] = 0xbf800000u; // use the direct result, without the ADDTID reload
        const auto resources = fixture::table();
        auto launch = fixture::config();
        launch.user_sgprs[0] = 13;
        launch.lds_bytes = 256;
        const uint64_t address = 0x5497b02100ull + operation;
        expect_lost_word_refused(words, resources, launch, address, "pc=4 ");
        // v6 is 13 in lane 0 and 7 elsewhere.
        fixture::Words expected(64, 7);
        if (operation == kBpermute)   // lane i reads lane v0[i] / 4, and v0 is the lane number
            std::fill_n(expected.begin(), 4, 13u);
        else
            expected[3] = 13;   // the lanes of a quad read its lanes 3, 3, 1 and 0
        if (operation != kGdsRead)
            expect_values(words, resources, launch, address + 1, expected);
        else
            // Nothing here says what GDS holds: the address is a real word, so the read compiles.
            EXPECT_FALSE(recompile_compute(words.data(), words.size(), &resources, launch,
                                           {RecompileDiagnosticStage::Compute, address + 1})
                             .empty());
    }
}

TEST(ArbitraryPlaceholderPolicy, EarlyDsImplicitM0ReadersKeepAnUnknownLaunchRootHard) {
    // Model a join's present but fabricated M0 SSA. A value in the map is not a supplied input.
    for (unsigned family : {0u, 1u, 2u}) {
        SCOPED_TRACE(family);
        const uint32_t words[]{family == 2 ? 0xd8f40000u : 0xdac00000u, 0x00000600u};
        auto program = std::make_shared<PlaceholderOriginProgram>();
        ASSERT_EQ(rdna2_walk(words, 2, program->instructions), 2u);
        std::string reason;
        const auto module = recompile_with_arbitrary_placeholders({}, [&] {
            SpirvCompute b;
            b.begin(1, nullptr, 64, 1, 1, 64, 0, true, true);
            b.native_subgroup_size = 64;
            b.is_compute = family != 1;
            b.is_fragment = family == 1;
            RegState rs;
            rs.exec = b.btrue();
            rs.sreg[124] = b.uconst(0);
            rs.sreg_merge_placeholder.insert(124);
            rs.vreg[6] = b.uconst(7);
            rs.placeholder_origin_program = program;
            if (!admit_arbitrary_placeholder_read(b, 0, ArbitraryPlaceholderRead::FreshMask,
                                                  roots(PlaceholderOrigin::Unloaded)))
                return std::vector<uint32_t>{};
            bool ok = true;
            ir::lower_ds_case(b, rs, program->instructions[0], ok, true);
            if (b.diagnostic.placeholder_origins) reason = *b.diagnostic.placeholder_origins;
            return ok ? b.finish() : std::vector<uint32_t>{};
        });
        EXPECT_TRUE(module.empty()) << family;
        EXPECT_NE(reason.find("origin=unknown-launch word=s124"), std::string::npos) << reason;
    }
}

TEST(ArbitraryPlaceholderPolicy, APartialWriteCannotInventTheLostInactiveDestinationValue) {
    namespace fixture = prosper::test::arbitrary_placeholder;
    const auto words = fixture::partial_old_after_writelane();
    const auto resources = fixture::table();
    auto launch = fixture::config();
    launch.user_sgprs[0] = 13;
    expect_values(words, resources, launch, 0x5497b02400ull, fixture::partial_old_expected());
    expect_lost_word_refused(words, resources, launch, 0x5497b02401ull, "pc=4 ");
}
