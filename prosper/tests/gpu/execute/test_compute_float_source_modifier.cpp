// ABS and NEG on this machine's driver (#5281). V_MOV_B32 shows the bits; V_RCP_F32 shows that the
// sign of a zero reaches the arithmetic.
#include "fixtures/compute_runner.h"
#include "fixtures/float_source_modifier.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include <gtest/gtest.h>
#include <cstddef>
#include <cstdint>
#include <vector>
using namespace prosper::test::float_source;
using namespace prosper::test::ir;
namespace {
std::vector<uint32_t> dispatch(uint32_t opcode, bool absolute, bool negate, const LaneInputs& in) {
    const auto lanes = static_cast<uint32_t>(in.lanes());
    const auto p = lane_program(vop1_words(opcode, absolute, negate), lanes, 64);
    const auto module =
        prosper::gpu::recompile_compute(p.code.data(), p.code.size(), &p.table, p.config);
    EXPECT_FALSE(module.empty());
    if (module.empty()) return {};
    std::vector<uint32_t> buffer;
    for (const auto* a : {&in.s0, &in.s1, &in.old_d})
        buffer.insert(buffer.end(), a->begin(), a->end());
    for (bool active : in.active) buffer.push_back(active ? 1 : 0);
    std::vector<uint32_t> out;
    const auto done = prosper::test::run_compute(module, std::vector<float>(lanes), lanes, lanes,
                                                 {}, buffer, &out);
    EXPECT_EQ(done.size(), lanes);
    if (out.size() < lanes) return {};
    out.resize(lanes);
    return out;
}
}   // namespace
TEST(ComputeFloatSourceModifier, MoveKeepsEveryOtherBit) {
    const auto in = inputs();
    for (bool absolute : {false, true})
        for (bool negate : {false, true}) {
            const auto out = dispatch(0x01, absolute, negate, in);
            ASSERT_EQ(out.size(), in.lanes());
            for (size_t lane = 0; lane < in.lanes(); ++lane)
                EXPECT_EQ(out[lane],
                          in.active[lane] ? expected_move(lane, absolute, negate) : in.old_d[lane])
                    << "abs=" << absolute << " neg=" << negate << " lane=" << lane;
        }
}
TEST(ComputeFloatSourceModifier, ReciprocalOfANegatedZeroHasTheNegatedSign) {
    auto in = inputs();
    for (size_t lane = 0; lane < in.lanes(); ++lane) in.s0[lane] = lane & 1 ? 0x80000000u : 0u;
    const auto out = dispatch(0x2a, false, true, in);
    ASSERT_EQ(out.size(), in.lanes());
    for (size_t lane = 0; lane < in.lanes(); ++lane)
        EXPECT_EQ(out[lane], !in.active[lane] ? in.old_d[lane]
                             : lane & 1       ? 0x7f800000u    // 1 / -(-0) = +inf
                                              : 0xff800000u)   // 1 / -(+0) = -inf
            << "lane=" << lane;
}
