// Which FLOAT_MODE a module declares for which device, and what it says when it cannot.
#include "gpu/recompiler/compiler_choices.hpp"
#include "gpu/recompiler/float_mode_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;
using Declaration = FloatModeDeclaration;
constexpr uint32_t kFlush = kModeDenormFlushToZero, kPreserve = kModeDenormPreserve,
                   kRte = kModeRoundingRte, kRtz = kModeRoundingRtz;

FloatModePlan plan(uint8_t mode, uint32_t support, bool uses32 = true, bool uses16 = true) {
    return plan_float_mode({true, mode, uses32, uses16}, support);
}
std::set<std::pair<uint32_t, uint32_t>> declared(const Words& module) {
    std::set<std::pair<uint32_t, uint32_t>> out;
    for (size_t at = 5; at < module.size(); at += module[at] >> 16)
        if ((module[at] & 0xffff) == 16 && (module[at] >> 16) == 4 && module[at + 2] != 4461)
            out.insert({module[at + 2], module[at + 3]});
    return out;
}
std::set<uint32_t> capabilities(const Words& module) {
    std::set<uint32_t> out;
    for (size_t at = 5; at < module.size(); at += module[at] >> 16)
        if ((module[at] & 0xffff) == 17 && module[at + 1] >= 4464 && module[at + 1] <= 4468 &&
            module[at + 1] != 4466)
            out.insert(module[at + 1]);
    return out;
}
// v0 = 2.0 ; v0 = 1.0 + v0 ; [v0 = v0 + v0 as halves ;] exp mrt0
Words compile(FragmentFloatMode mode, bool half = false) {
    Words code{0x7e0002f4u, 0x060000f2u};
    if (half) code.push_back(0x64000100u);
    code.insert(code.end(), {0xf800180fu, 0u, 0xbf810000u});
    return recompile_fragment(code.data(), code.size(), nullptr, nullptr, UINT32_MAX, nullptr,
                              false, {RecompileDiagnosticStage::Fragment, 0}, mode);
}
class FloatModeSupport : public testing::Test {
protected:
    void SetUp() override { reset_float_mode_support_for_test(); }
    void TearDown() override { reset_float_mode_support_for_test(); }
};
}   // namespace

TEST_F(FloatModeSupport, EachFieldPicksTheModeOfItsWidth) {
    const auto usual = plan(0xc0, kFloatModeSupportAll);
    EXPECT_TRUE(usual.missing.empty()) << usual.missing;
    EXPECT_EQ(usual.declarations,
              (std::vector<Declaration>{{kFlush, 32}, {kPreserve, 16}, {kRte, 32}, {kRte, 16}}));
    EXPECT_EQ(plan(0x3f, kFloatModeSupportAll).declarations,
              (std::vector<Declaration>{{kPreserve, 32}, {kFlush, 16}, {kRtz, 32}, {kRtz, 16}}));
    EXPECT_EQ(plan(0xc0, kFloatModeSupportAll, true, false).declarations,
              (std::vector<Declaration>{{kFlush, 32}, {kRte, 32}}));
    EXPECT_TRUE(plan(0xc0, 0, false, false).missing.empty());
}

TEST_F(FloatModeSupport, WhatCannotBeDeclaredIsNamedAndTheRestIsDeclared) {
    const auto split = plan(0x10, kFloatModeSupportAll, true, false);
    EXPECT_EQ(split.missing, "FP_DENORM32-has-no-execution-mode");
    EXPECT_EQ(split.declarations, (std::vector<Declaration>{{kRte, 32}}));
    EXPECT_EQ(plan(0x01, kFloatModeSupportAll, true, false).missing,
              "FP_ROUND32-has-no-execution-mode");
    const auto weak = plan(0xc0, kFloatModeSupportAll & ~kFloatFlush32);
    EXPECT_EQ(weak.missing, "shaderDenormFlushToZeroFloat32");
    EXPECT_EQ(weak.declarations.size(), 3u);
    EXPECT_EQ(plan_float_mode({}, kFloatModeSupportAll).missing, "");
    EXPECT_EQ(plan_float_mode({true, 0xc0, true, true, true}, kFloatModeSupportAll).missing,
              "shaderFloat16");
    EXPECT_EQ(plan_float_mode({false, 0, true, false}, kFloatModeSupportAll).missing,
              "launch-FLOAT_MODE");
}

// VUID-RuntimeSpirv-denormBehaviorIndependence-06289/06290 and the rounding pair 06291/06292.
TEST_F(FloatModeSupport, WidthsDifferOnlyWhereTheDeviceLetsThem) {
    constexpr uint32_t kOnly32 =
        kFloatModeSupportAll & ~(kFloatDenormAllIndependent | kFloatRoundAllIndependent);
    EXPECT_EQ(
        plan(0xc0, kOnly32).declarations,
        (std::vector<Declaration>{
            {kFlush, 32}, {kPreserve, 16}, {kPreserve, 64}, {kRte, 32}, {kRte, 16}, {kRte, 64}}));
    EXPECT_EQ(plan(0xc0, kOnly32 & ~kFloatPreserve64).missing, "denormBehaviorIndependence");
    constexpr uint32_t kNone = kOnly32 & ~(kFloatDenorm32Independent | kFloatRound32Independent);
    const auto equal = plan(0xf0, kNone);
    EXPECT_TRUE(equal.missing.empty()) << equal.missing;
    EXPECT_EQ(equal.declarations.size(), 6u);
    const auto differing = plan(0xc0, kNone);
    EXPECT_EQ(differing.missing, "denormBehaviorIndependence");
    EXPECT_EQ(differing.declarations,
              (std::vector<Declaration>{{kRte, 32}, {kRte, 16}, {kRte, 64}}));
    // A width that the program does not use puts nothing in the way of the 32-bit mode.
    for (const uint8_t mode : {uint8_t(0x00), uint8_t(0xcc)}) {
        const auto single = plan(mode, kNone, true, false);
        EXPECT_TRUE(single.missing.empty()) << single.missing;
        EXPECT_EQ(
            single.declarations,
            (std::vector<Declaration>{
                {kFlush, 32}, {kFlush, 16}, {kFlush, 64}, {kRte, 32}, {kRte, 16}, {kRte, 64}}))
            << uint32_t(mode);
    }
}

TEST_F(FloatModeSupport, AModuleDeclaresOnlyWhatAPublishedDeviceHas) {
    EXPECT_TRUE(declared(compile({true, 0xc0})).empty());
    publish_float_mode_support(kFloatModeSupportAll);
    const auto module = compile({true, 0xc0});
    EXPECT_EQ(declared(module),
              (std::set<std::pair<uint32_t, uint32_t>>{{kFlush, 32}, {kRte, 32}}));
    EXPECT_EQ(capabilities(module), (std::set<uint32_t>{4465, 4467}));
    EXPECT_EQ(declared(compile({true, 0xc0}, true)),
              (std::set<std::pair<uint32_t, uint32_t>>{
                  {kFlush, 32}, {kRte, 32}, {kPreserve, 16}, {kRte, 16}}));
    EXPECT_TRUE(declared(compile({})).empty());
    // A weaker second device decides for both.
    publish_float_mode_support(kFloatRte32 | kFloatRound32Independent);
    EXPECT_EQ(declared(compile({true, 0xc0})),
              (std::set<std::pair<uint32_t, uint32_t>>{{kRte, 32}}));
    publish_float_mode_support(kFloatModeSupportAll);
    EXPECT_EQ(declared(compile({true, 0xc0})).size(), 1u);
}

TEST_F(FloatModeSupport, TheRequestDecidesAndIsNoRecordedRead) {
    CompilerChoiceSet request;
    request.set(CompilerChoice::FloatModeSupport, kFloatModeSupportAll);
    CompilerChoiceTrace trace;
    const CompilerChoiceScope supplied(request);
    const CompilerChoiceScope recording(trace);
    EXPECT_EQ(declared(compile({true, 0xc0})).size(), 2u);
    EXPECT_FALSE(std::ranges::any_of(trace.reads, [](const auto& read) {
        return read.choice == CompilerChoice::FloatModeSupport;
    }));
}

TEST_F(FloatModeSupport, AStoredModuleLosesTheModesThisDeviceLacks) {
    publish_float_mode_support(kFloatModeSupportAll);
    const auto module = compile({true, 0xc0}, true);
    auto same = module;
    EXPECT_EQ(strip_unsupported_float_modes(same, kFloatModeSupportAll), 0u);
    EXPECT_EQ(same, module);

    auto stripped = module;
    EXPECT_EQ(strip_unsupported_float_modes(stripped, kFloatModeSupportAll & ~kFloatFlush32), 1u);
    EXPECT_EQ(declared(stripped),
              (std::set<std::pair<uint32_t, uint32_t>>{{kRte, 32}, {kPreserve, 16}, {kRte, 16}}));
    EXPECT_EQ(capabilities(stripped), (std::set<uint32_t>{4464, 4467}));

    // Without independence, 32-bit flushing and 16-bit preserving exclude each other.
    auto dependent = module;
    EXPECT_EQ(strip_unsupported_float_modes(
                  dependent,
                  kFloatModeSupportAll & ~(kFloatDenorm32Independent | kFloatDenormAllIndependent)),
              2u);
    EXPECT_EQ(declared(dependent),
              (std::set<std::pair<uint32_t, uint32_t>>{{kRte, 32}, {kRte, 16}}));

    auto none = module;
    EXPECT_EQ(strip_unsupported_float_modes(none, 0), 5u);
    EXPECT_TRUE(declared(none).empty());
    EXPECT_TRUE(capabilities(none).empty());
    EXPECT_LT(none.size(), module.size());
}

TEST_F(FloatModeSupport, AHalfResultConvertsUnderTheModeOnlyWhereFloat16IsEnabled) {
    const auto has = [](const Words& module, uint32_t op, size_t at_word, uint32_t value) {
        for (size_t at = 5; at < module.size(); at += module[at] >> 16)
            if ((module[at] & 0xffff) == op && (module[at] >> 16) > at_word &&
                module[at + at_word] == value)
                return true;
        return false;
    };
    constexpr uint32_t kCapability = 17, kFloat16 = 9, kExtInst = 12, kPackHalf2x16 = 58,
                       kExecutionMode = 16, kSpecials = 4461;
    publish_float_mode_support(kFloatModeSupportAll);
    const auto native = compile({true, 0xc0}, true);
    EXPECT_TRUE(has(native, kCapability, 1, kFloat16));
    EXPECT_TRUE(has(native, kExecutionMode, 3, 16));
    EXPECT_TRUE(has(native, kExecutionMode, 2, kSpecials));
    EXPECT_FALSE(has(native, kExtInst, 4, kPackHalf2x16));
    publish_float_mode_support(kFloatModeSupportAll & ~kFloatConvert16);
    const auto packed = compile({true, 0xc0}, true);
    EXPECT_FALSE(has(packed, kCapability, 1, kFloat16));
    EXPECT_TRUE(has(packed, kExtInst, 4, kPackHalf2x16));
}

// Half arithmetic follows FLOAT_MODE and format conversions do not, but one mode covers both.
TEST_F(FloatModeSupport, FormatConversionsKeepDenormalsUnlessHalfArithmeticFlushes) {
    const auto formats = [](uint8_t mode, bool arithmetic) {
        return plan_float_mode({true, mode, false, arithmetic, false, false, true},
                               kFloatModeSupportAll);
    };
    const auto only = formats(0x00, false);
    EXPECT_TRUE(only.missing.empty()) << only.missing;
    EXPECT_EQ(only.declarations, (std::vector<Declaration>{{kPreserve, 16}, {kRte, 16}}));
    const auto both = formats(0x00, true);
    EXPECT_EQ(both.missing, "format-conversion-under-FP_DENORM16-flush");
    EXPECT_EQ(both.declarations, (std::vector<Declaration>{{kFlush, 16}, {kRte, 16}}));
    EXPECT_TRUE(formats(0xc0, true).missing.empty());
    // A flush that was not declared does not reach the conversions.
    EXPECT_EQ(plan_float_mode({true, 0x00, false, true, false, false, true},
                              kFloatModeSupportAll & ~kFloatFlush16)
                  .missing,
              "shaderDenormFlushToZeroFloat16");

    publish_float_mode_support(kFloatModeSupportAll);
    // exp mrt0 v0, v0 compressed: two 16-bit float channels per word.
    const Words exports{0x7e0002f4u, 0xf8001c0fu, 0u, 0xbf810000u};
    const auto module = recompile_fragment(
        exports.data(), exports.size(), nullptr, nullptr, UINT32_MAX, nullptr, false,
        {RecompileDiagnosticStage::Fragment, 0}, FragmentFloatMode{true, 0x00});
    ASSERT_FALSE(module.empty());
    EXPECT_TRUE(declared(module).contains({kPreserve, 16}));
    EXPECT_TRUE(declared(compile({true, 0x00}, true)).contains({kFlush, 16}));
}

TEST_F(FloatModeSupport, AStoredModuleWithHalfResultsNamesTheFeatureItNeeds) {
    constexpr uint32_t kSpecials = 4461;
    const auto specials = [](const Words& module) {
        size_t modes = 0, declared_capabilities = 0;
        for (size_t at = 5; at < module.size(); at += module[at] >> 16) {
            modes += (module[at] & 0xffff) == 16 && module[at + 2] == kSpecials;
            declared_capabilities += (module[at] & 0xffff) == 17 && module[at + 1] == 4466;
        }
        return std::pair(modes, declared_capabilities);
    };
    publish_float_mode_support(kFloatModeSupportAll);
    const auto halves = compile({true, 0xc0}, true);
    EXPECT_EQ(missing_float_feature(halves, kFloatModeSupportAll), nullptr);
    EXPECT_STREQ(missing_float_feature(halves, kFloatModeSupportAll & ~kFloatConvert16),
                 "shaderFloat16");
    EXPECT_EQ(missing_float_feature(compile({true, 0xc0}), 0), nullptr);

    EXPECT_EQ(specials(halves), (std::pair<size_t, size_t>{1, 1}));
    auto stripped = halves;
    EXPECT_EQ(strip_unsupported_float_modes(stripped, kFloatModeSupportAll & ~kFloatSpecials16),
              1u);
    EXPECT_EQ(specials(stripped), (std::pair<size_t, size_t>{0, 0}));
    EXPECT_EQ(declared(stripped), declared(halves));

    // The float transport's 32-bit declaration keeps the shared capability.
    auto both = halves;
    for (size_t at = 5; at < both.size(); at += both[at] >> 16)
        if ((both[at] & 0xffff) == 16 && both[at + 2] == kSpecials) {
            const Words wide{4u << 16 | 16u, both[at + 1], kSpecials, 32};
            both.insert(both.begin() + static_cast<ptrdiff_t>(at), wide.begin(), wide.end());
            break;
        }
    ASSERT_EQ(specials(both), (std::pair<size_t, size_t>{2, 1}));
    EXPECT_EQ(strip_unsupported_float_modes(both, kFloatModeSupportAll & ~kFloatSpecials16), 1u);
    EXPECT_EQ(specials(both), (std::pair<size_t, size_t>{1, 1}));
}
