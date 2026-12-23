// What DX10_CLAMP and IEEE_MODE decide about a NaN, on the executing device: every min/max form and
// every clamp form, against the V_MIN/V_MAX/V_MED3 tables of AMD 70648 12.7 and 12.12.
#include "fixtures/compute_runner.h"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace {
using namespace prosper::gpu;
using namespace prosper::test::ir;

constexpr uint32_t kIeee = 1u << 23, kDx10 = 1u << 21, kUsualMode = 0xc0u << 12;
constexpr uint32_t kOne = 0x3f800000u;

// A quiet NaN, two signaling ones, and numbers. Zeros stay out: SPIR-V does not order their signs.
constexpr std::array<uint32_t, 8> kSingles{0x7fc12340, 0x7f812340, 0xffa00000, 0x3fa00000,
                                           0xbf000000, 0x7f800000, 0xff800000, 0x3e800000};
constexpr std::array<uint32_t, 8> kHalves{0x7e55, 0x7c01, 0xfd55, 0x3d00,
                                          0xb800, 0x7c00, 0xfc00, 0x3400};

bool nan(uint32_t bits) { return (bits & 0x7fffffffu) > 0x7f800000u; }
bool signaling(uint32_t bits) { return nan(bits) && !(bits & 0x00400000u); }
uint32_t widen(uint32_t half) {
    const uint32_t sign = (half & 0x8000u) << 16, rest = half & 0x7fffu;
    if (rest >= 0x7c00u) return sign | 0x7f800000u | ((rest & 0x3ffu) << 13);
    return sign | ((rest << 13) + (112u << 23));   // the numbers above are normal
}

// The guest tables. A NaN answer keeps its operand's bits.
uint32_t extremum(bool max, bool ieee, uint32_t a, uint32_t b) {
    if (ieee && signaling(a)) return a | 0x00400000u;
    if (ieee && signaling(b)) return b | 0x00400000u;
    if (nan(a)) return b;
    if (nan(b)) return a;
    const float x = std::bit_cast<float>(a), y = std::bit_cast<float>(b);
    return (max ? x > y : x < y) ? a : b;
}
uint32_t extremum3(bool max, bool ieee, uint32_t a, uint32_t b, uint32_t c) {
    return extremum(max, ieee, extremum(max, ieee, a, b), c);
}
uint32_t median(bool ieee, uint32_t a, uint32_t b, uint32_t c) {
    if (nan(a) || nan(b) || nan(c)) return extremum3(false, ieee, a, b, c);
    std::array<float, 3> v{std::bit_cast<float>(a), std::bit_cast<float>(b),
                           std::bit_cast<float>(c)};
    std::ranges::sort(v);
    return std::bit_cast<uint32_t>(v[1]);
}
uint32_t clamped(bool dx10, uint32_t bits) {
    if (nan(bits)) return dx10 ? 0 : bits;
    return std::bit_cast<uint32_t>(std::clamp(std::bit_cast<float>(bits), 0.0f, 1.0f));
}

std::vector<uint32_t> run(const std::vector<uint32_t>& instruction,
                          const std::array<uint32_t, 8>& values, uint32_t rsrc1, uint32_t wave) {
    auto p = lane_program(instruction, 64, wave);
    p.config.compute_pgm_rsrc1 = rsrc1;
    const auto module = recompile_compute(p.code.data(), p.code.size(), &p.table, p.config);
    if (module.empty()) return {};
    std::vector<uint32_t> buffer(256), out;
    for (uint32_t lane = 0; lane < 64; ++lane) {
        buffer[lane] = values[lane / 8];
        buffer[64 + lane] = values[lane % 8];
        buffer[192 + lane] = 1;
    }
    prosper::test::run_compute(module, std::vector<float>(64), 64, 64, {}, buffer, &out);
    out.resize(out.size() < 64 ? 0 : 64);
    return out;
}

// Two NaNs are the same answer. The quiet bit of an f32 min or max is checked by its own test.
bool same(uint32_t got, uint32_t want) { return got == want || (nan(got) && nan(want)); }

enum class Op { Min, Max, Min3, Max3, Med3, Min3First, Max3First, Med3First };
uint32_t answer(Op op, bool ieee, uint32_t a, uint32_t b) {
    switch (op) {
        case Op::Min: return extremum(false, ieee, a, b);
        case Op::Max: return extremum(true, ieee, a, b);
        case Op::Min3: return extremum3(false, ieee, a, b, kOne);
        case Op::Max3: return extremum3(true, ieee, a, b, kOne);
        case Op::Med3: return median(ieee, a, b, kOne);
        case Op::Min3First: return extremum3(false, ieee, kOne, a, b);
        case Op::Max3First: return extremum3(true, ieee, kOne, a, b);
        case Op::Med3First: return median(ieee, kOne, a, b);
    }
    return 0;
}
constexpr uint32_t kS0 = 256 + kVsrc0, kS1 = 256 + kVsrc1, kInlineOne = 242;
std::vector<uint32_t> vop3(uint32_t op, uint32_t a, uint32_t b, uint32_t c, bool clamp = false) {
    return {0xd4000000u | (op << 16) | (clamp ? 1u << 15 : 0) | kVdst, a | (b << 9) | (c << 18)};
}
std::vector<uint32_t> packed(uint32_t op) {
    return {0xcc004000u | (op << 16) | kVdst, kS0 | (kS1 << 9) | (3u << 27)};
}
}   // namespace

TEST(ComputeFloatSpecials, SingleMinMaxFollowsIeeeMode) {
    const struct {
        const char* name;
        std::vector<uint32_t> words;
        Op op;
    } forms[] = {{"V_MIN_F32", {vop2(0x0f)}, Op::Min},
                 {"V_MAX_F32", {vop2(0x10)}, Op::Max},
                 {"V_MIN_F32 e64", vop3(0x10f, kS0, kS1, 0), Op::Min},
                 {"V_MAX_F32 e64", vop3(0x110, kS0, kS1, 0), Op::Max},
                 {"V_MIN3_F32", vop3(0x151, kS0, kS1, kInlineOne), Op::Min3},
                 {"V_MAX3_F32", vop3(0x154, kS0, kS1, kInlineOne), Op::Max3},
                 {"V_MED3_F32", vop3(0x157, kS0, kS1, kInlineOne), Op::Med3},
                 {"V_MIN3_F32 1.0 first", vop3(0x151, kInlineOne, kS0, kS1), Op::Min3First},
                 {"V_MAX3_F32 1.0 first", vop3(0x154, kInlineOne, kS0, kS1), Op::Max3First},
                 {"V_MED3_F32 1.0 first", vop3(0x157, kInlineOne, kS0, kS1), Op::Med3First}};
    for (const auto& form : forms)
        for (const bool ieee : {false, true})
            for (const uint32_t wave : {64u, 32u}) {
                const auto out =
                    run(form.words, kSingles, kUsualMode | kDx10 | (ieee ? kIeee : 0), wave);
                ASSERT_EQ(out.size(), 64u) << form.name;
                for (uint32_t lane = 0; lane < 64; ++lane) {
                    const uint32_t a = kSingles[lane / 8], b = kSingles[lane % 8];
                    const uint32_t want = answer(form.op, ieee, a, b);
                    EXPECT_PRED2(same, out[lane], want)
                        << form.name << std::hex << " 0x" << a << " 0x" << b << " ieee " << ieee;
                    if (ieee && nan(want)) EXPECT_FALSE(signaling(out[lane])) << form.name;
                }
            }
}

// The cross-lane form has its own emitter. ROW_ROR 8 gives a lane the S0 of its neighbour at +-8.
TEST(ComputeFloatSpecials, DppRowMinMaxFollowsIeeeMode) {
    for (const bool max : {false, true})
        for (const bool ieee : {false, true}) {
            const auto out = run({vop2(max ? 0x10 : 0x0f, kVdst, 250),
                                  kVsrc0 | (0x128u << 8) | (0xffu << 24)},
                                 kSingles, kUsualMode | kDx10 | (ieee ? kIeee : 0), 64);
            ASSERT_EQ(out.size(), 64u);
            for (uint32_t lane = 0; lane < 64; ++lane) {
                const uint32_t a = kSingles[(lane / 8) ^ 1], b = kSingles[lane % 8];
                EXPECT_PRED2(same, out[lane], extremum(max, ieee, a, b))
                    << std::hex << "max " << max << " 0x" << a << " 0x" << b << " ieee " << ieee;
            }
        }
}

TEST(ComputeFloatSpecials, HalfMinMaxFollowsIeeeMode) {
    const struct {
        const char* name;
        std::vector<uint32_t> words;
        Op op;
    } forms[] = {{"V_MIN_F16", {vop2(0x3a)}, Op::Min},
                 {"V_MAX_F16", {vop2(0x39)}, Op::Max},
                 {"V_PK_MIN_F16", packed(0x11), Op::Min},
                 {"V_PK_MAX_F16", packed(0x12), Op::Max},
                 {"V_MIN3_F16", vop3(0x351, kS0, kS1, kInlineOne), Op::Min3},
                 {"V_MAX3_F16", vop3(0x354, kS0, kS1, kInlineOne), Op::Max3},
                 {"V_MED3_F16", vop3(0x357, kS0, kS1, kInlineOne), Op::Med3}};
    for (const auto& form : forms)
        for (const bool ieee : {false, true}) {
            const auto out =
                run(form.words, kHalves, kUsualMode | kDx10 | (ieee ? kIeee : 0), 64);
            ASSERT_EQ(out.size(), 64u) << form.name;
            for (uint32_t lane = 0; lane < 64; ++lane) {
                const uint32_t a = kHalves[lane / 8], b = kHalves[lane % 8];
                EXPECT_PRED2(same, widen(out[lane] & 0xffffu),
                             answer(form.op, ieee, widen(a), widen(b)))
                    << form.name << std::hex << " 0x" << a << " 0x" << b << " ieee " << ieee;
            }
        }
}

TEST(ComputeFloatSpecials, ClampPassesANanOnlyWithoutDx10Clamp) {
    constexpr uint32_t kInlineZero = 128;
    const struct {
        const char* name;
        std::vector<uint32_t> words;
        bool half;
    } forms[] = {{"V_ADD_F32 clamp", vop3(0x103, kS1, kInlineZero, 0, true), false},
                 {"V_FMA_MIX_F32 clamp",
                  {0xcc208000u | kVdst, kS1 | (kInlineOne << 9) | (kInlineZero << 18)},
                  false},
                 {"V_MAX_F16 SDWA clamp",
                  {vop2(0x39, kVdst, 249),
                   kVsrc1 | (6u << 8) | (1u << 13) | (6u << 16) | (6u << 24)},
                  true},
                 {"V_MIN3_F16 clamp", vop3(0x351, kS1, kS1, kS1, true), true},
                 {"V_PK_MAX_F16 clamp", {0xcc12c000u | kVdst, kS1 | (kS1 << 9) | (3u << 27)}, true}};
    for (const auto& form : forms)
        for (const bool dx10 : {false, true}) {
            const auto& values = form.half ? kHalves : kSingles;
            const auto out = run(form.words, values, kUsualMode | (dx10 ? kDx10 : 0), 64);
            ASSERT_EQ(out.size(), 64u) << form.name;
            for (uint32_t lane = 0; lane < 64; ++lane) {
                const uint32_t in = values[lane % 8];
                const uint32_t got = form.half ? widen(out[lane] & 0xffffu) : out[lane];
                const uint32_t want = clamped(dx10, form.half ? widen(in) : in);
                if (form.half && !want)
                    EXPECT_EQ(out[lane] & 0xffffu, 0u) << form.name << std::hex << " 0x" << in;
                else
                    EXPECT_PRED2(same, got, want)
                        << form.name << std::hex << " 0x" << in << " dx10 " << dx10;
            }
        }
}
