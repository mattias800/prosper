// Sub-dword selects and merges (ir/ops/vector_subword.hpp): values worked by hand from AMD 70648
// 13.3.7 (SDWA) against evaluation, then real SDWA programs per lane against a byte-array model that
// shares no code with the definitions.
#include "gpu/recompiler/ir/eval.hpp"
#include "gpu/recompiler/ir/ops/vector_subword.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

using namespace prosper::gpu::ir;
using namespace prosper::test::ir;
namespace {
template <class Build>
Known value(const Build& build, std::vector<Known> inputs) {
    Block block;
    Builder ir(block);
    std::vector<Value> x;
    x.reserve(inputs.size());
    for (size_t k = 0; k < inputs.size(); ++k) x.push_back(ir.input(Type::U32));
    const Value d = build(ir, x);
    return evaluate(block, inputs)[d.index];
}
Known extract(Known raw, uint32_t sel, bool sext) {
    return value(
        [&](Builder& ir, const auto& x) {
            return extract_field(ir, [&] { return x[0]; }, sdwa_field(sel), sext);
        },
        {raw});
}
Known half(Known raw, bool high) {
    return value([&](Builder& ir, const auto& x) { return select_half(ir, x[0], high); }, {raw});
}
Known merge_half(Known old, Known word, bool high) {
    return value([&](Builder& ir,
                     const auto& x) { return place_half(ir, x[0], [&] { return x[1]; }, high); },
                 {old, word});
}
Known merge(Known old, Known result, uint32_t sel, bool preserve) {
    return value(
        [&](Builder& ir, const auto& x) {
            return place_field(ir, x[0], x[1], sdwa_field(sel), preserve);
        },
        {old, result});
}

// The model: a register is four bytes, least significant first.
std::array<uint8_t, 4> bytes(uint32_t v) {
    return {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
}
uint32_t dword(const std::array<uint8_t, 4>& x) {
    return x[0] | uint32_t(x[1]) << 8 | uint32_t(x[2]) << 16 | uint32_t(x[3]) << 24;
}
uint32_t model_source(uint32_t raw, uint32_t sel, bool sext) {
    if (sel == 6) return raw;
    const auto from = bytes(raw);
    const uint32_t first = sel <= 3 ? sel : (sel - 4) * 2, count = sel <= 3 ? 1 : 2;
    std::array<uint8_t, 4> out;
    out.fill(sext && (from[first + count - 1] & 0x80) ? 0xff : 0);
    for (uint32_t k = 0; k < count; ++k) out[k] = from[first + k];
    return dword(out);
}
uint32_t model_destination(uint32_t old, uint32_t result, uint32_t sel, bool preserve) {
    if (sel == 6) return result;
    auto out = preserve ? bytes(old) : std::array<uint8_t, 4>{};
    const auto from = bytes(result);
    const uint32_t first = sel <= 3 ? sel : (sel - 4) * 2, count = sel <= 3 ? 1 : 2;
    for (uint32_t k = 0; k < count; ++k) out[first + k] = from[k];
    return dword(out);
}
struct Sdwa {
    uint32_t dst = 6, unused = 0, src0 = 6, src1 = 6;
    bool sext = false;
    uint32_t word() const {
        return kVsrc0 | (dst << 8) | (unused << 11) | (src0 << 16) | (uint32_t(sext) << 19) |
               (src1 << 24);
    }
    std::string name() const {
        return "dst=" + std::to_string(dst) + " unused=" + std::to_string(unused) +
               " src0=" + std::to_string(src0) + " sext=" + std::to_string(sext);
    }
};
template <class Expected>
void check(const std::vector<uint32_t>& words, const Expected& expected) {
    for (uint32_t wave : {64u, 32u}) {
        LaneInputs in = lane_inputs(0x5b0d + wave);
        // The harness's old VDST has empty middle bytes; every preserved byte must be visible.
        for (size_t lane = 0; lane < in.lanes(); ++lane)
            in.old_d[lane] = 0xd6c5b4a3u ^ (0x01030507u * uint32_t(lane));
        const LaneRun run = run_vector_op_per_lane(words, in, wave);
        ASSERT_TRUE(run.error.empty()) << run.error;
        ASSERT_EQ(run.d.size(), in.lanes());
        for (size_t lane = 0; lane < in.lanes(); ++lane)
            ASSERT_EQ(run.d[lane], in.active[lane] ? expected(in, lane) : in.old_d[lane])
                << "wave " << wave << " lane " << lane;
    }
}
}   // namespace

TEST(IrVectorSubword, HandWorkedSelectsAndMerges) {
    constexpr uint32_t x = 0x81f27384u;   // bytes 84 73 f2 81
    const std::array<uint32_t, 6> zero = {0x84, 0x73, 0xf2, 0x81, 0x7384, 0x81f2};
    const std::array<uint32_t, 6> sign = {0xffffff84u, 0x73,   0xfffffff2u,
                                          0xffffff81u, 0x7384, 0xffff81f2u};
    for (uint32_t sel = 0; sel < 6; ++sel) {
        EXPECT_EQ(extract(x, sel, false), Known(zero[sel])) << sel;
        EXPECT_EQ(extract(x, sel, true), Known(sign[sel])) << sel;
    }
    EXPECT_EQ(half(x, false), Known(0x7384u));
    EXPECT_EQ(half(x, true), Known(0x81f2u));

    constexpr uint32_t old = 0xd0c1b2a3u;
    EXPECT_EQ(merge_half(old, 0x9876u, false), Known(0xd0c19876u));
    EXPECT_EQ(merge_half(old, 0x9876u, true), Known(0x9876b2a3u));
    // Only the low bits of the result are written, however large it is.
    const std::array<uint32_t, 6> kept = {0xd0c1b298u, 0xd0c198a3u, 0xd098b2a3u,
                                          0x98c1b2a3u, 0xd0c17698u, 0x7698b2a3u};
    const std::array<uint32_t, 6> padded = {0x98u,       0x9800u, 0x980000u,
                                            0x98000000u, 0x7698u, 0x76980000u};
    for (uint32_t sel = 0; sel < 6; ++sel) {
        EXPECT_EQ(merge(old, 0x54327698u, sel, true), Known(kept[sel])) << sel;
        EXPECT_EQ(merge(old, 0x54327698u, sel, false), Known(padded[sel])) << sel;
    }
}

TEST(IrVectorSubword, AnUnknownSourceStaysUnknown) {
    EXPECT_FALSE(extract(std::nullopt, 0, false));
    EXPECT_FALSE(half(std::nullopt, true));
    EXPECT_FALSE(merge_half(std::nullopt, 1u, true));
    EXPECT_FALSE(merge_half(1u, std::nullopt, false));
    EXPECT_FALSE(merge(std::nullopt, 1u, 3, true));
    EXPECT_EQ(merge(std::nullopt, 1u, 3, false), Known(0x01000000u));   // padding reads no old word
}

TEST(IrVectorSubword, MovSdwaSelectsEverySourceAndPreservesTheOtherHalf) {
    std::vector<Sdwa> forms;
    for (uint32_t src = 0; src < 6; ++src)
        for (bool sext : {false, true}) forms.push_back({.src0 = src, .sext = sext});
    for (uint32_t dst : {4u, 5u})
        for (uint32_t src : {4u, 5u, 6u}) forms.push_back({.dst = dst, .unused = 2, .src0 = src});
    for (const Sdwa& f : forms) {
        SCOPED_TRACE(f.name());
        check({vop1(0x01, kVdst, 249), f.word()}, [&](const LaneInputs& in, size_t lane) {
            return model_destination(in.old_d[lane], model_source(in.s0[lane], f.src0, f.sext),
                                     f.dst, f.unused == 2);
        });
    }
}

TEST(IrVectorSubword, IntegerVop2SdwaPlacesEveryFieldWithBothUnusedRules) {
    // v_or_b32_sdwa v1, v2, v3
    for (uint32_t dst = 0; dst < 7; ++dst)
        for (uint32_t unused : {0u, 2u})
            for (uint32_t src : {0u, 3u, 5u, 6u}) {
                const Sdwa f{.dst = dst, .unused = unused, .src0 = src};
                SCOPED_TRACE(f.name());
                check({vop2(0x1c, kVdst, 249), f.word()}, [&](const LaneInputs& in, size_t lane) {
                    return model_destination(in.old_d[lane],
                                             model_source(in.s0[lane], src, false) | in.s1[lane],
                                             dst, unused == 2);
                });
            }
}

TEST(IrVectorSubword, Vop3OpselReadsAndWritesEachHalf) {
    // v_add_nc_u16 v1, v2, v3 op_sel:[a,b,d]
    for (uint32_t opsel = 0; opsel < 16; ++opsel) {
        if (opsel & 4u) continue;   // no third source
        SCOPED_TRACE("opsel=" + std::to_string(opsel));
        const std::vector<uint32_t> words = {0xd7030000u | (opsel << 11) | kVdst,
                                             (256u + kVsrc0) | ((256u + kVsrc1) << 9)};
        check(words, [&](const LaneInputs& in, size_t lane) {
            const uint32_t s0 = model_source(in.s0[lane], 4 + (opsel & 1u), false);
            const uint32_t s1 = model_source(in.s1[lane], 4 + ((opsel >> 1) & 1u), false);
            return model_destination(in.old_d[lane], s0 + s1, opsel & 8u ? 5 : 4, true);
        });
    }
}
