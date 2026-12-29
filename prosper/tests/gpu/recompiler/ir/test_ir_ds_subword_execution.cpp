// DS loads and stores of 8 and 16 bits per lane through the recompiler. LDS is an array of dwords in
// the module, so what matters is which bits of a dword an access touches, and that lanes which store
// into one dword keep each other's bits.
#include "gpu/recompiler/bpermute_spirv_oracle.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include <gtest/gtest.h>
#include <cstdint>
#include <vector>
using namespace prosper::test::ir;
namespace {
constexpr uint32_t kAllLanes = 0xbefe04c1, kNarrow = 0x7daa0880, kBarrier = 0xbf8a0000;
constexpr uint32_t kDwordAddress = 6, kHalfAddress = 7, kLane = 0;   // VGPRs: 4 * L, 2 * L, L
constexpr uint32_t ds(uint32_t opcode, uint32_t offset = 0) {
    return 0xd8000000u | (opcode << 18) | offset;
}
struct Half {   // what a D16 form does with its destination or its data
    bool d16 = false, high = false;
};

// Lane L puts S0 into LDS dword L; `tail` runs with EXEC narrowed.
LaneRun run(const std::vector<uint32_t>& tail, const LaneInputs& in, uint32_t wave) {
    const auto lanes = static_cast<uint32_t>(in.lanes());
    std::vector<uint32_t> words{kAllLanes,
                                0x34000082u | (kDwordAddress << 17),   // v_lshlrev_b32 v6, 2, v0
                                0x34000081u | (kHalfAddress << 17),   // v_lshlrev_b32 v7, 1, v0
                                ds(0x0d),
                                kDwordAddress | (kVsrc0 << 8),
                                kBarrier,
                                kNarrow};
    words.insert(words.end(), tail.begin(), tail.end());
    auto p = lane_program(words, lanes, wave);
    p.config.lds_bytes = 512;
    const auto module =
        prosper::gpu::recompile_compute(p.code.data(), p.code.size(), &p.table, p.config);
    if (module.empty()) return {{}, "refused"};
    bpermute_oracle::Interpreter vm(module);
    auto out = vm.run_buffers(lanes, {{3, lane_buffer(in)}}, 3);
    out.resize(lanes);
    return {out, vm.error};
}
LaneInputs first_lanes(uint32_t lanes) {
    auto in = lane_inputs(70648);
    for (auto* words : {&in.s0, &in.s1, &in.old_d}) words->resize(lanes);
    in.active.resize(lanes);
    return in;
}
uint32_t extended(uint32_t value, uint32_t bits, bool sign) {
    value &= (1u << bits) - 1u;
    return sign && (value >> (bits - 1u)) != 0u ? value | ~((1u << bits) - 1u) : value;
}
}   // namespace

TEST(IrDsSubwordExecution, ALoadTakesItsBitsOfTheDword) {
    struct Load {
        uint32_t opcode, bits;
        bool sign;
        Half half;
    };
    constexpr Load kLoads[] = {{0x39, 8, true, {}},
                               {0x3a, 8, false, {}},
                               {0x3b, 16, true, {}},
                               {0x3c, 16, false, {}},
                               {0xa2, 8, false, {true, false}},
                               {0xa3, 8, false, {true, true}},
                               {0xa4, 8, true, {true, false}},
                               {0xa5, 8, true, {true, true}},
                               {0xa6, 16, false, {true, false}},
                               {0xa7, 16, false, {true, true}}};
    for (const uint32_t wave : {64u, 32u})
        for (const Load& load : kLoads)
            for (uint32_t byte = 0; byte < 4; byte += load.bits / 8) {
                const auto in = first_lanes(wave);
                const auto got =
                    run({ds(load.opcode, byte), kDwordAddress | (kVdst << 24)}, in, wave);
                ASSERT_TRUE(got.error.empty()) << got.error << " opcode " << load.opcode;
                for (uint32_t lane = 0; lane < wave; ++lane) {
                    const uint32_t old = in.old_d[lane];
                    uint32_t value = extended(in.s0[lane] >> (8 * byte), load.bits, load.sign);
                    if (load.half.high)
                        value = (old & 0xffffu) | (value << 16u);
                    else if (load.half.d16)
                        value = (old & 0xffff0000u) | (value & 0xffffu);
                    ASSERT_EQ(got.d[lane], in.active[lane] ? value : old)
                        << "opcode " << load.opcode << " byte " << byte << " wave " << wave
                        << " lane " << lane;
                }
            }
}

TEST(IrDsSubwordExecution, LanesThatShareADwordKeepEachOthersBits) {
    struct Store {
        uint32_t opcode, bits;
        Half half;
    };
    constexpr Store kStores[] = {
        {0x1e, 8, {}}, {0x1f, 16, {}}, {0xa0, 8, {true, true}}, {0xa1, 16, {true, true}}};
    for (const uint32_t wave : {64u, 32u})
        for (const Store& store : kStores) {
            const auto in = first_lanes(wave);
            const uint32_t address = store.bits == 8 ? kLane : kHalfAddress;
            const auto got = run({ds(store.opcode, 4), address | (kVdst << 8), kAllLanes, kBarrier,
                                  ds(0x36), kDwordAddress | (kVdst << 24)},   // ds_read_b32 v1, v6
                                 in, wave);
            ASSERT_TRUE(got.error.empty()) << got.error << " opcode " << store.opcode;
            auto lds = in.s0;
            for (uint32_t lane = 0; lane < wave; ++lane) {
                if (!in.active[lane]) continue;
                const uint32_t bit = 32u + lane * store.bits, shift = bit % 32u;
                const uint32_t mask = ((1u << store.bits) - 1u) << shift;
                const uint32_t data = in.old_d[lane] >> (store.half.high ? 16u : 0u);
                uint32_t& dword = lds.at(bit / 32u);
                dword = (dword & ~mask) | ((data << shift) & mask);
            }
            EXPECT_EQ(got.d, lds) << "opcode " << store.opcode << " wave " << wave;
        }
}
