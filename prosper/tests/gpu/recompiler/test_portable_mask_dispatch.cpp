// Current symbolic words are genuine Bool halves, while missing/overwritten halves remain
// unusable at SCC consumers and barrier reloads. Existing portable fixtures stay unchanged.
#include "fixtures/portable_mask_common.hpp"
#include "fixtures/portable_mask_slots.hpp"
#include "fixtures/portable_mask_half.hpp"
#include "bpermute_spirv_oracle.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_portable_mask_dispatch.hpp"
#include "gpu/recompiler/rdna2_portable_mask_slots.hpp"
#include "gpu/recompiler/rdna2_spilled_mask_halves.hpp"
#include "gpu/recompiler/rdna2_spill_slot_domain.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace {
namespace c = prosper::test::portable_mask_common;
namespace f = prosper::test::portable_mask_slots;
namespace base = prosper::test::portable_mask_half;
std::vector<uint32_t> relayed(bool reverse = false) {
    auto code = c::halves(false, true, reverse);
    code.insert(code.end(), {base::mov(24, 20), base::mov(25, 21)});
    return code;
}
void values(const std::vector<uint32_t>& code, uint32_t expected) {
    const auto attempt = f::compile(code, true);
    ASSERT_FALSE(attempt.module.empty()) << attempt.refusal;
    bpermute_oracle::Interpreter oracle(attempt.module);
    const auto actual = oracle.run_buffers(64, {{3, std::vector<uint32_t>(64, 0xdeadbeef)}}, 3);
    ASSERT_TRUE(oracle.error.empty()) << oracle.error;
    EXPECT_EQ(actual, std::vector<uint32_t>(64, expected));
}
void pair_refuses(const std::vector<uint32_t>& prefix, uint32_t root = 24) {
    const auto attempt = f::compile(c::branch(prefix, root), true);
    EXPECT_TRUE(attempt.module.empty());
    EXPECT_NE(attempt.refusal.find("portable-mask-half-pair-unavailable"), std::string::npos)
        << attempt.refusal;
    EXPECT_NE(attempt.refusal.find("pc=" + std::to_string(prefix.size() + 1)), std::string::npos)
        << "the original comparison must refuse: " << attempt.refusal;
}
std::vector<uint32_t> crossed_slots(bool numeric_high) {
    auto code = c::halves(false, true);
    f::spill(code, 20, 13);
    if (numeric_high) code.push_back(base::mov(22, 128));
    f::spill(code, numeric_high ? 22 : 21, 17);
    code.push_back(0xbf8a0000u);
    f::reload(code, 21, 17);
    f::reload(code, 20, 13);
    return code;
}
} // namespace

TEST(PortableMaskDispatch, LowFirstRelayedPairKeepsTheActualSccVote) {
    values(c::branch(relayed(), 24), 9);
}
TEST(PortableMaskDispatch, HighFirstRelayedPairKeepsTheActualSccVote) {
    values(c::branch(relayed(true), 24), 9);
}
TEST(PortableMaskDispatch, OverwrittenHighRelayCannotProduceTheOldVote) {
    auto code = relayed();
    code.push_back(base::mov(25, 128));
    pair_refuses(code);
}
TEST(PortableMaskDispatch, OverwrittenLowRelayCannotProduceTheOldVote) {
    auto code = relayed();
    code.push_back(base::mov(24, 128));
    pair_refuses(code);
}
TEST(PortableMaskDispatch, OppositeRelayRolesCannotAuthorizeThePair) {
    auto code = c::halves(false, true);
    code.insert(code.end(), {base::mov(24, 21), base::mov(25, 20)});
    pair_refuses(code);
}
TEST(PortableMaskDispatch, OneArmHighOverwriteCannotBorrowTheOtherArm) {
    auto code = relayed();
    code.insert(code.end(), {0xbf068000u, 0xbf840001u, base::mov(25, 128)});
    pair_refuses(code);
}
TEST(PortableMaskDispatch, OneArmGenuineHighRelayKeepsItsVote) {
    auto code = relayed();
    code.insert(code.end(), {0xbf068000u, 0xbf840001u, base::mov(25, 21)});
    values(c::branch(code, 24), 9);
}
TEST(PortableMaskDispatch, BarrierCarriesGenuineRespilledSlotRoles) {
    values(c::reduction(crossed_slots(false), 0x10), 32);
}
TEST(PortableMaskDispatch, NumericRespillAfterBarrierCannotBorrowTheOldHighRole) {
    const auto prefix = crossed_slots(true);
    const auto attempt = f::compile(c::reduction(prefix, 0x10), true);
    EXPECT_TRUE(attempt.module.empty());
    EXPECT_NE(attempt.refusal.find("portable-mask-half-pair-unavailable"), std::string::npos)
        << attempt.refusal;
    EXPECT_NE(attempt.refusal.find("pc=" + std::to_string(prefix.size() + 1)), std::string::npos)
        << attempt.refusal;
}
TEST(PortableMaskDispatch, OneArmLegacyHighOverwriteCannotBorrowTheOtherDomain) {
    auto code = relayed();
    code.push_back(base::mov(28, 126, true));
    code.insert(code.end(), {0xbf068000u, 0xbf840001u, base::mov(29, 128)});
    const auto attempt = f::compile(c::branch(code, 24, false, 28), true);
    EXPECT_TRUE(attempt.module.empty());
}
TEST(PortableMaskDispatch, RetiredDataStorageCannotShadowCurrentBoolSlotsAcrossABarrier) {
    std::vector<uint32_t> code{0x7e060280u, base::mov(126, 128, true)};
    f::spill(code, 135, 0);
    f::spill(code, 126, 0);
    code.push_back(base::mov(126, 193, true));
    f::spill(code, 136, 1);
    f::spill(code, 127, 1);
    code.push_back(0xbf8a0000u);
    f::reload(code, 21, 1);
    f::reload(code, 20, 0);
    values(c::reduction(code, 0x10), 32);
}
TEST(PortableMaskDispatch, OneEdgeDataSlotCannotImportTheOldHighMaskRole) {
    for (const bool numeric : {false, true}) {
        auto code = c::halves(false, true);
        code.resize(7);
        code.insert(code.end(), {0xbf068000u, 0xbf840002u});
        f::spill(code, numeric ? 128 : 127, 1);
        code.push_back(0xbf8a0000u);
        f::reload(code, 21, 1);
        f::reload(code, 20, 0);
        const auto completed = c::reduction(code, 0x10);
        if (numeric) {
            const auto attempt = f::compile(completed, true);
            EXPECT_TRUE(attempt.module.empty()) << "one edge replaced HIGH with DATA";
        } else
            values(completed, 32);
    }
}
TEST(PortableMaskDispatch, BarrierAfterLoopRequiresOneCurrentSlotRoleOnEveryBackedge) {
    using namespace prosper::gpu;
    for (const bool conflicting : {false, true}) {
        auto code = f::loop_slots(conflicting);
        std::vector<Rdna2Inst> ins;
        ASSERT_TRUE(rdna2_walk(code.data(), code.size(), ins));
        const auto reload = std::find_if(ins.begin(), ins.end(), [](const auto& in) {
            return in.fmt == Rdna2Format::VOP3 && in.opcode == 0x360;
        });
        ASSERT_NE(reload, ins.end());
        const uint32_t boundary = reload->pc;
        code.resize(boundary + 4);
        // The existing scalar exit targets this boundary; it now reaches the original barrier,
        // and the unchanged backedge stays entirely in the first phase.
        code.insert(code.begin() + boundary, 0xbf8a0000u);
        const auto completed = c::reduction(code, 0x10);
        if (conflicting) {
            const auto attempt = f::compile(completed, true);
            EXPECT_TRUE(attempt.module.empty()) << "HIGH may hold a LOW projection on the backedge";
        } else
            values(completed, 32);
    }
}

TEST(PortableMaskDispatch, ExecHalfCompositionNeedsEveryGuestLaneAcrossABarrier) {
    using namespace prosper::gpu;
    auto code = f::program(false, true);
    code.insert(code.begin() + 7, 0xbf8a0000u);
    for (uint32_t threads : {33u, 64u}) {
        ComputeShaderConfig config;
        config.local_x = config.wave_size = 64;
        config.exact_thread_extent = true;
        config.threads_x = threads;
        const auto attempt = c::compile(code, config);
        if (threads == 33) {
            EXPECT_TRUE(attempt.module.empty());
            EXPECT_NE(attempt.refusal.find("pc=12 words=befe0414"), std::string::npos)
                << attempt.refusal;
        } else {
            ASSERT_FALSE(attempt.module.empty()) << attempt.refusal;
            bpermute_oracle::Interpreter oracle(attempt.module);
            const auto actual =
                oracle.run_buffers(64, {{3, std::vector<uint32_t>(64, 0xdeadbeef)}}, 3);
            ASSERT_TRUE(oracle.error.empty()) << oracle.error;
            std::vector<uint32_t> expected(64);
            std::fill(expected.begin() + 32, expected.end(), 9);
            EXPECT_EQ(actual, expected);
        }
    }
}

TEST(PortableMaskDispatch, ExplicitActiveCallerCannotPublishACompleteHalfPair) {
    using namespace prosper::gpu;
    const auto run = [](uint32_t mode, bool compare, bool producer_partial) {
        auto code = compare ? c::branch(c::halves(false, true)) : f::program(false, true);
        code.resize(compare ? code.size() - 3 : 12);
        code.push_back(base::end);
        std::vector<Rdna2Inst> ins;
        ASSERT_TRUE(rdna2_walk(code.data(), code.size(), ins));
        SpirvCompute b;
        b.begin(1, nullptr, 64, 1, 1, 64);
        b.portable_mask_common_partial_entry = producer_partial;
        b.diagnostic = {RecompileDiagnosticStage::Compute,
                        0x493506000000ull + mode + 5ull * compare + 10ull * producer_partial};
        RegState rs;
        rs.exec = b.btrue();
        rs.vcc = rs.scc = b.bfalse();
        uint32_t active = 0;
        if (mode == 1)
            active = b.btrue();
        else if (mode == 2)
            active = b.ucmp(Op_IEqual, b.localid_comp[0], b.uconst(0));
        else if (mode == 3)
            active = b.bfalse();
        else if (mode == 4) {
            active = b.id();
            SpirvCompute::put(b.types, 48,
                              {b.t_bool, active});   // OpSpecConstantTrue is no runtime entry proof
        }
        const bool ok = emit_cfg_state_machine(
            b, rs, ins, {}, nullptr, true, true, [](RegState&, const Rdna2Inst&) { return false; },
            code.data(), code.size(), active);
        if (mode >= 2 || producer_partial) {
            EXPECT_FALSE(ok);
            const auto refusal = last_terminal_reject_reason(b.diagnostic.program_address);
            EXPECT_NE(refusal.find(compare ? "portable-mask-half-incomplete-wave"
                                           : "pc=11 words=befe0414"),
                      std::string::npos)
                << refusal;
        } else
            EXPECT_TRUE(ok);
    };
    for (bool compare : {false, true}) {
        for (uint32_t mode : {0u, 1u, 2u, 3u, 4u}) run(mode, compare, false);
        for (uint32_t mode : {0u, 1u}) run(mode, compare, true);
    }
}

// The validity analysis has no rule for the typed halves of a mask that a portable wave keeps in
// Bools. It may refuse a good pair, but never accepts one that is no mask.
TEST(PortableMaskDispatch, TheValidityAnalysisRefusesEveryPairThatIsNoMask) {
    using namespace prosper::gpu;
    auto high = relayed(), low = relayed(), one_arm = relayed(), crossed = c::halves(false, true);
    high.push_back(base::mov(25, 128));
    low.push_back(base::mov(24, 128));
    one_arm.insert(one_arm.end(), {0xbf068000u, 0xbf840001u, base::mov(25, 128)});
    crossed.insert(crossed.end(), {base::mov(24, 21), base::mov(25, 20)});
    const std::vector<uint32_t> programs[] = {
        c::branch(high, 24),
        c::branch(low, 24),
        c::branch(one_arm, 24),
        c::branch(crossed, 24),
        c::reduction(crossed_slots(true), 0x10),
    };
    for (const auto& program : programs) EXPECT_TRUE(f::compile(program, true).module.empty());
}
