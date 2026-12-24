// A pixel shader's ADDTID spill slot that one dispatcher case writes and another reloads. The slot has
// a Function variable (dispatcher/addtid_slots.cpp), which holds a word and no validity: a reload is
// accepted only where every lane it reads for is proven to have spilled a genuine word, or
// spilled earlier in the same case.
// test_addtid_spill_exec draws the accepted form.
#include "fixtures/dispatcher_route.hpp"
#include "gpu/recompiler/dispatcher/validity_source.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

// Encodings from llvm-mc -mcpu=gfx1013 -mattr=+wavefrontsize64.
constexpr std::array kSpillV5{0xdac00000u, 0x00000500u};   // ds_write_addtid_b32 v5
constexpr std::array kSpillV6{0xdac00000u, 0x00000600u};
constexpr std::array kSpillV6At4{0xdac00004u,
                                 0x00000600u};   // offset 4: lane k writes lane k + 1's slot
constexpr std::array kSpillV5At4{0xdac00004u, 0x00000500u};
constexpr std::array kReload{0xdac40000u, 0x01000000u};   // ds_read_addtid_b32 v1
constexpr std::array kNarrow{0x7d840d06u,
                             0xbea8246au};   // vcc = v6 == v6; s_and_saveexec_b64 s[40:41], vcc
constexpr std::array kRestore{0xbefe0428u};   // s_mov_b64 exec, s[40:41]
constexpr std::array kOtherLanes{0x8afe7e28u};   // s_andn2_b64 exec, s[40:41], exec
constexpr std::array kV5Missing{0x7e0a023cu};   // v_mov_b32 v5, s60 (never written)
constexpr std::array kNewCase{0xbf068080u, 0xbf840000u};   // s_cmp_eq_u32 0, 0; s_cbranch_scc0 +0
constexpr std::array kSkipTwo{0xbf068080u, 0xbf850002u};   // s_cbranch_scc1 +2

Words cat(std::initializer_list<std::span<const uint32_t>> pieces) {
    Words code;
    for (const auto piece : pieces) code.insert(code.end(), piece.begin(), piece.end());
    return code;
}

// v5 = 1.0, v6 = 0, m0 = 0; `body` leaves v1; compare v1; an irreducible loop; export.
Words program(const Words& body, bool dispatched) {
    const Words loop = {0x7e100280u, 0x7e120280u, 0x7e140280u, 0x7c021308u, 0xbf860001u,
                        0x7e140281u, 0x7d841108u, 0xbf870001u, 0xbf82fffdu};
    return cat({Words{0x7e020280u, 0x7e040280u, 0x7e0a02f2u, 0x7e0c0280u, 0xbefc0380u, 0xbefe0a7eu},
                body, Words{0x7c080280u, 0x02040280u},   // vcc = 0 > v1; v2 = vcc ? v1 : 0
                dispatched ? loop : Words{}, Words{0xf800180fu, 0x02020202u, 0xbf810000u}});
}

struct Result {
    Words module;
    std::string reason;
};

using dispatcher::ValiditySource;

Result compile(const Words& body, ValiditySource source = ValiditySource::Plan,
               bool dispatched = true) {
    static uint64_t address = 0x5560000000ull;
    address += 0x100;
    const Words code = program(body, dispatched);
    dispatcher::ValiditySourceScope scope(source);
    auto module = recompile_fragment(code.data(), code.size(), nullptr, nullptr, UINT32_MAX,
                                     nullptr, false, {RecompileDiagnosticStage::Fragment, address});
    return {std::move(module), last_terminal_reject_reason(address)};
}

void accepted_from(ValiditySource source, const Words& body) {
    const auto result = compile(body, source);
    ASSERT_FALSE(result.module.empty()) << result.reason;
    EXPECT_TRUE(prosper::test::uses_dispatcher(result.module));
}

void expect_unproven_spill(const Result& result) {
    EXPECT_TRUE(result.module.empty());
    EXPECT_NE(result.reason.find("addtid-reload-without-a-proven-spill"), std::string::npos)
        << result.reason;
}

void refused_from(ValiditySource source, const Words& body) {
    expect_unproven_spill(compile(body, source));
}

void refused_structured(const Words& body) {
    expect_unproven_spill(compile(body, ValiditySource::Plan, false));
}

void accepted_structured(const Words& body) {
    const auto result = compile(body, ValiditySource::Plan, false);
    ASSERT_FALSE(result.module.empty()) << result.reason;
    EXPECT_FALSE(prosper::test::uses_dispatcher(result.module));
}

void accepted(const Words& body) {
    accepted_from(ValiditySource::Plan, body);
    accepted_from(ValiditySource::Analysis, body);
}

void refused(const Words& body) {
    refused_from(ValiditySource::Plan, body);
    refused_from(ValiditySource::Analysis, body);
}

TEST(AddtidSpillCases, AReloadInALaterCaseIsAccepted) {
    accepted(cat({kSpillV5, kNewCase, kReload}));
    accepted(cat({kSpillV5, kNarrow, kNewCase, kReload}));
    // Narrowed after the first spill and restored in the case that reloads.
    accepted(cat({kSpillV5, kNarrow, kNewCase, kSpillV6, kNewCase, kRestore, kReload}));
    accepted(cat({kSpillV5, kNewCase, kNarrow, kSpillV6, kRestore, kReload}));
}

TEST(AddtidSpillCases, ALaneThatNeverSpilledRefusesTheReload) {
    refused(cat({kNarrow, kSpillV5, kNewCase, kRestore, kReload}));
    accepted(cat({kNarrow, kSpillV5, kNewCase, kReload}));
    refused(cat({kSkipTwo, kSpillV5, kReload}));   // one path spills nothing
}

// The spill before the reload reached fewer lanes than the reload asks for. The others read what the
// wave found in its memory, an arbitrary word, unless another access of the program reaches it too.
TEST(AddtidSpillCases, APartialSpillInTheSameCaseIsNotEveryLanes) {
    const auto partial = cat({kNarrow, kSpillV6, kRestore, kReload});
    const auto twice = cat({partial, kNewCase, kReload});
    accepted(partial);
    refused(twice);   // a dispatcher case reloads the variable, which does not say who spilled
    refused(cat({kSpillV6At4, partial}));
    refused(cat({kSpillV6At4, twice}));
    accepted(cat({kNarrow, kSpillV6, kReload, kRestore}));
    accepted(cat({kNarrow, kSpillV6, kRestore, kSpillV5, kReload}));
    // The first spill of the slot is gone: lane k of offset 4 is lane k + 1 of offset 0.
    refused(cat({kSpillV5, kNewCase, kReload, kNewCase, kSpillV5At4, kNarrow, kSpillV6, kRestore,
                 kReload}));
    // Without that, the lanes outside keep it.
    accepted(cat({kSpillV5, kNewCase, kReload, kNewCase, kNarrow, kSpillV6, kRestore, kReload}));
    accepted(cat({kSpillV5, kNarrow, kSpillV6, kRestore, kReload}));
}

// The two arms of an if/else spill, and between them every lane does.
TEST(AddtidSpillCases, TwoArmsThatTogetherSpillEveryLaneAreEnough) {
    const auto arms = cat({kNarrow, kSpillV6, kOtherLanes, kSpillV5, kRestore, kReload});
    accepted(arms);
    accepted_structured(arms);
    refused(
        cat({kSpillV6At4, kNarrow, kSpillV6, kOtherLanes, kNarrow, kSpillV5, kRestore, kReload}));
}

// The same without a dispatcher.
TEST(AddtidSpillCases, APartialSpillInStructuredCodeIsNotEveryLanes) {
    accepted_structured(cat({kNarrow, kSpillV6, kRestore, kReload}));
    refused_structured(cat({kSpillV6At4, kNarrow, kSpillV6, kRestore, kReload}));
    // One path of a branch spills nothing.
    accepted_structured(cat({kSkipTwo, kSpillV5, kReload}));
    refused_structured(cat({kSpillV6At4, kSkipTwo, kSpillV5, kReload}));
    refused_structured(cat({kSpillV5, kSpillV5At4, kNarrow, kSpillV6, kRestore, kReload}));
    accepted_structured(cat({kSpillV5, kNarrow, kSpillV6, kRestore, kReload}));
    accepted_structured(cat({kNarrow, kSpillV6, kReload, kRestore}));
}

TEST(AddtidSpillCases, AMissingWordIsNotReloadedAsGenuine) {
    refused(cat({kV5Missing, kSpillV5, kNewCase, kReload}));
    // It replaces a genuine one in its own lanes only, but the facts do not say in which.
    refused(cat({kSpillV6, kNarrow, kV5Missing, kSpillV5, kNewCase, kRestore, kReload}));
}

TEST(AddtidSpillCases, ASlotIsNamedByTheM0ThatAddressesIt) {
    constexpr std::array same{0xbefc0380u}, other{0xbefc0384u};   // s_mov_b32 m0, 0; m0, 4
    accepted(cat({kSpillV5, kNewCase, same, kReload}));
    refused(cat({kSpillV5, kNewCase, other, kReload}));
    // M0 is 0 again, so the address is the spill's and the analysis proves the reload: M0 may hold
    // something else in between, also at the end of the case that spills (Silent Hill 2's 0x4c011cb000).
    for (const auto& back : {cat({kSpillV5, kNewCase, other, kNewCase, same, kReload}),
                             cat({kSpillV5, other, kNewCase, same, kReload})}) {
        refused_from(ValiditySource::Plan, back);
        accepted_from(ValiditySource::Analysis, back);
    }
    // An M0 the facts have no constant for, unchanged between the two.
    constexpr std::array copied{0xbe940380u, 0xbefc0314u};   // s_mov_b32 s20, 0; s_mov_b32 m0, s20
    accepted_from(ValiditySource::Plan, cat({copied, kSpillV5, kNewCase, kReload}));
    // The analysis names a slot by its address, so it needs the constant.
    refused_from(ValiditySource::Analysis, cat({copied, kSpillV5, kNewCase, kReload}));
    refused(cat({copied, kSpillV5, kNewCase, copied, kReload}));
}

// M0 + offset is 4 for all three, so the analysis has one slot; the emitter has a variable for
// offset 0 and one for offset 4, and the second spill reaches only the latter.
TEST(AddtidSpillCases, TwoNamesOfOneAddressAreNotOneVariable) {
    constexpr std::array four{0xbefc0384u}, zero{0xbefc0380u};
    refused(cat({four, kSpillV5, zero, kSpillV6At4, kNewCase, four, kReload}));
    // The address has M0's low 16 bits only, and the emitter tells these two values of M0 apart.
    constexpr std::array high{0xbefc03ffu, 0x00010000u};   // s_mov_b32 m0, 0x10000
    refused(cat({zero, kSpillV5, kNewCase, high, kSpillV6, kNewCase, zero, kReload}));
}

TEST(AddtidSpillCases, ASpillToOverlappingMemoryEndsTheSlot) {
    refused(cat({kSpillV5, kNewCase, kSpillV6At4, kNewCase, kReload}));
}

// A slot whose reloads all follow a spill in their own case needs no variable.
TEST(AddtidSpillCases, ASlotOfOneCaseHasNoVariable) {
    const auto variables = [](const Words& body) {
        const auto module = compile(body).module;
        size_t count = 0;
        for (size_t i = 5; i < module.size(); i += std::max(module[i] >> 16, 1u))
            count += (module[i] & 0xffffu) == 59u;   // OpVariable
        return count;
    };
    const Words one = cat({kSpillV5, kReload, kNewCase});
    const Words two = cat({kSpillV5, kNewCase, kReload});
    ASSERT_GT(variables(one), 0u);
    EXPECT_EQ(variables(two), variables(one) + 1);
}
}   // namespace
