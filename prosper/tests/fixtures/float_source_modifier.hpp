// Binary32 words with their negation and absolute value worked out by hand from the sign bit.
#pragma once
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>
namespace prosper::test::float_source {
struct Case {
    uint32_t bits, negated, absolute;
};
inline constexpr Case kCases[] = {
    {0x00000000, 0x80000000, 0x00000000},   // +0
    {0x80000000, 0x00000000, 0x00000000},   // -0
    {0x3f800000, 0xbf800000, 0x3f800000},   // 1.0
    {0xc0200000, 0x40200000, 0x40200000},   // -2.5
    {0x7f800000, 0xff800000, 0x7f800000},   // +inf
    {0xff800000, 0x7f800000, 0x7f800000},   // -inf
    {0x7fc12345, 0xffc12345, 0x7fc12345},   // a quiet NaN keeps its payload
    {0xffc54321, 0x7fc54321, 0x7fc54321},
    {0x7f800001, 0xff800001, 0x7f800001},   // a signalling NaN is not quieted
    {0x00000001, 0x80000001, 0x00000001},   // the least subnormal is not flushed
    {0x807fffff, 0x007fffff, 0x007fffff},   // the greatest negative subnormal
};
// `op v1, [-][|]v2[|]` as SDWA with DWORD selects; bit 20 is SRC0_NEG and bit 21 SRC0_ABS.
inline std::vector<uint32_t> vop1_words(uint32_t opcode, bool absolute, bool negate) {
    return {ir::vop1(opcode, ir::kVdst, 249), ir::kVsrc0 | (6u << 8) | (6u << 16) |
                                                  (uint32_t(negate) << 20) |
                                                  (uint32_t(absolute) << 21)};
}
inline ir::LaneInputs inputs() {
    auto in = ir::lane_inputs(5281);
    for (size_t lane = 0; lane < in.lanes(); ++lane)
        in.s0[lane] = kCases[lane % std::size(kCases)].bits;
    return in;
}
inline uint32_t expected_move(size_t lane, bool absolute, bool negate) {
    const auto& c = kCases[lane % std::size(kCases)];
    if (absolute) return negate ? c.absolute | 0x80000000u : c.absolute;
    return negate ? c.negated : c.bits;
}
}   // namespace prosper::test::float_source
