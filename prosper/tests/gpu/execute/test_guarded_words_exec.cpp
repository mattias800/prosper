// A scalar word that one path never wrote, read by an s_cselect_b32 under the test that skipped the
// write (dispatcher/guarded_words.hpp). The select has a defined result; without that relation the
// word stays marked as missing. The device test runs waves of both kinds.
#include "fixtures/compute_runner.h"
#include "gpu/recompiler/dispatcher/dispatcher_matrix.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <vector>

namespace {
namespace matrix = prosper::test::dispatcher;
using matrix::Words;

constexpr uint32_t kWave = 64, kInputs = 8, kOutputs = 12;
constexpr uint32_t kVccHi = 107, kLiteral = 255, kZero = 128;

uint32_t sop2(uint32_t op, uint32_t dst, uint32_t a, uint32_t b) {
    return 0x80000000u | op << 23 | dst << 16 | b << 8 | a;
}
uint32_t compare(uint32_t op, uint32_t a, uint32_t b) {
    return 0xbf000000u | op << 16 | b << 8 | a;
}
uint32_t select(uint32_t dst, uint32_t a, uint32_t b) {
    return sop2(0x0a, dst, a, b);
}
uint32_t first_lane(uint32_t dst, uint32_t vgpr) {
    return 0x7e000400u | dst << 17 | (256u + vgpr);
}
uint32_t to_vgpr(uint32_t dst, uint32_t sgpr) {
    return 0x7e000200u | dst << 17 | sgpr;
}
void append(Words& code, std::initializer_list<uint32_t> words) {
    code.insert(code.end(), words);
}

struct Shape {
    uint32_t branch = 0xbf840000u;   // s_cbranch_scc0: skips the writes when s38 is zero
    Words before_test;   // between the join and the test
    uint32_t test = compare(0x07, 38, kZero);   // s_cmp_lg_u32 s38, 0
    Words after_test;
    bool swapped = false;   // the selects take the missing word when s38 is zero
    Words else_path;
};

// s34 = s38 ? s37 : s22 and s35 = s38 ? s41 : 0, where only the path with s38 != 0 wrote s41 and
// VCC_HI and s37 is their difference. v4 and v5 get them in a later block.
Words program(const Shape& shape = {}) {
    Words code{first_lane(20, 1), first_lane(21, 2), sop2(0x0e, 38, 20, kLiteral), 0x2000u};
    const Words writes{sop2(0x20, 41, 21, kZero + 3), sop2(0x02, kVccHi, 21, kZero + 5)};
    code.push_back(shape.branch | static_cast<uint32_t>(writes.size() + 1));
    code.insert(code.end(), writes.begin(), writes.end());
    code.push_back(0xbf820000u | static_cast<uint32_t>(shape.else_path.size()));   // s_branch
    code.insert(code.end(), shape.else_path.begin(), shape.else_path.end());
    append(code, {sop2(0x01, 37, kVccHi, 41), sop2(0x0e, 22, 21, kLiteral), 0xffu});
    code.insert(code.end(), shape.before_test.begin(), shape.before_test.end());
    code.push_back(shape.test);
    code.insert(code.end(), shape.after_test.begin(), shape.after_test.end());
    append(code, {shape.swapped ? select(34, 22, 37) : select(34, 37, 22),
                  shape.swapped ? select(35, kZero, 41) : select(35, 41, kZero)});
    append(code, {compare(0x06, 20, kZero), 0xbf850001u, 0xbf800000u, to_vgpr(4, 34),
                  to_vgpr(5, 35), 0xbf810000u});
    return code;
}

// Whether s34 and s35 are marked as missing at the end. Nothing when the program is refused.
struct Marks {
    bool difference, word;
    bool operator==(const Marks&) const = default;
};
constexpr Marks kDefined{false, false}, kMissing{true, true};

std::optional<Marks> marks(const Shape& shape, uint32_t native = 64) {
    std::optional<Marks> out;
    const auto compiled = matrix::compile_compute(
        program(shape), {.wave = 64, .native = native, .lanes = 64}, {},
        [&](const prosper::gpu::RegState& state) {
            using prosper::gpu::sreg_word_may_be_fabricated;
            out = Marks{sreg_word_may_be_fabricated(state, 34),
                        sreg_word_may_be_fabricated(state, 35)};
        });
    if (compiled.module.empty()) return std::nullopt;
    return out;
}

TEST(GuardedWords, ASelectUnderTheTestThatSkippedTheWriteIsDefined) {
    EXPECT_EQ(marks({}), kDefined);
    EXPECT_EQ(marks({}, 0), kDefined);
}
TEST(GuardedWords, TheInverseCompareSelectsTheOtherSource) {
    EXPECT_EQ(marks({.test = compare(0x06, 38, kZero), .swapped = true}), kDefined);
    EXPECT_EQ(marks({.test = compare(0x06, kZero, 38), .swapped = true}), kDefined);
}
TEST(GuardedWords, ASelectOfTheMissingWordStaysMarked) {
    EXPECT_EQ(marks({.swapped = true}), kMissing);
    EXPECT_EQ(marks({.test = compare(0x06, 38, kZero)}), kMissing);
}
TEST(GuardedWords, TheBranchMustSkipTheWritesWhenTheRegisterIsZero) {
    EXPECT_EQ(marks({.branch = 0xbf850000u}), kMissing);
}
TEST(GuardedWords, AnotherTestedRegisterSaysNothing) {
    EXPECT_EQ(marks({.test = compare(0x07, 20, kZero)}), kMissing);
    EXPECT_EQ(marks({.test = compare(0x07, 38, kZero + 1)}), kMissing);
}
TEST(GuardedWords, AWriteOfTheTestedRegisterEndsTheRelation) {
    EXPECT_EQ(marks({.before_test = {sop2(0x02, 38, 20, kZero + 1)}}), kMissing);
}
TEST(GuardedWords, ALaterSccWriterEndsTheTest) {
    EXPECT_EQ(marks({.after_test = {sop2(0x02, 50, 20, kZero + 1)}}), kMissing);
    EXPECT_EQ(marks({.after_test = {select(50, 20, kZero)}}), kDefined);
}
TEST(GuardedWords, AVccMaskOnTheOtherPathIsStillAConflict) {
    EXPECT_EQ(marks({.else_path = {0x7d8a0280u}}), std::nullopt);   // v_cmp_ne_u32 vcc, 0, v1
}

void check(const matrix::Variant& variant) {
    if (variant.native &&
        !prosper::test::default_compute_required_subgroup_supported(variant.native, variant.lanes))
        GTEST_SKIP() << "no Vulkan device with a required subgroup of 64";
    const auto compiled = matrix::compile_compute(program(), variant);
    ASSERT_FALSE(compiled.module.empty()) << compiled.rejection;
    constexpr uint32_t waves = 4;
    std::vector<float> input(size_t{waves} * kWave * kInputs);
    const auto tested = [](uint32_t wave) { return wave & 1 ? 0x2001u : 0x1000u; };
    const auto word = [](uint32_t wave) { return 0x12345u + wave * 0x101u; };
    for (uint32_t lane = 0; lane < waves * kWave; ++lane) {
        input[lane * kInputs + 1] = std::bit_cast<float>(tested(lane / kWave));
        input[lane * kInputs + 2] = std::bit_cast<float>(word(lane / kWave));
    }
    const auto got = prosper::test::run_compute(compiled.module, input, waves * kWave,
                                                waves * kWave * kOutputs, {}, {}, nullptr,
                                                variant.lanes, nullptr, nullptr, nullptr,
                                                variant.native);
    if (got.empty()) GTEST_SKIP() << "no Vulkan compute device";
    for (uint32_t lane = 0; lane < waves * kWave; ++lane) {
        const uint32_t wave = lane / kWave, s21 = word(wave);
        const bool wrote = tested(wave) & 0x2000u;
        SCOPED_TRACE(testing::Message() << "wave " << wave << " lane " << lane % kWave);
        const auto at = [&](uint32_t reg) {
            return std::bit_cast<uint32_t>(got[lane * kOutputs + reg]);
        };
        ASSERT_EQ(at(4), wrote ? s21 + 5 - (s21 >> 3) : s21 & 0xffu);
        ASSERT_EQ(at(5), wrote ? s21 >> 3 : 0u);
    }
}

TEST(GuardedWords, NativeWaveTakesTheValueThatItsPathWrote) {
    check({.wave = 64, .native = 64, .lanes = 64});
}
TEST(GuardedWords, PortableWaveTakesTheValueThatItsPathWrote) {
    check({.wave = 64, .native = 0, .lanes = 64});
}
TEST(GuardedWords, PortableWorkgroupOfTwoWavesKeepsThemApart) {
    check({.wave = 64, .native = 0, .lanes = 128});
}

}   // namespace
