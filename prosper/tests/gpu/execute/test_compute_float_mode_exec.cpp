// The launch FLOAT_MODE decides what a compute shader's arithmetic answers, on the executing
// device: subnormal operands and results, and inexact ones, under each mode it can declare.
#include "fixtures/compute_runner.h"
#include "fixtures/float_mode_cases.hpp"
#include "gpu/execute/float_controls_probe.hpp"
#include "gpu/recompiler/float_mode_support.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>
#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace {
using namespace prosper::gpu;
namespace modes = prosper::test::float_mode;
using namespace prosper::test::ir;

// The answers of the physical device run_compute() uses. It enables the extension where it exists.
uint32_t measured_support() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ci, nullptr, &instance) != VK_SUCCESS) return 0;
    uint32_t count = 0, bits = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    if (count) vkEnumeratePhysicalDevices(instance, &count, devices.data());
    if (count) {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(devices[0], nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> extensions(n);
        vkEnumerateDeviceExtensionProperties(devices[0], nullptr, &n, extensions.data());
        for (const auto& e : extensions) {
            if (std::strcmp(e.extensionName, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) == 0) {
                VkPhysicalDeviceShaderFloat16Int8Features half{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
                VkPhysicalDeviceFeatures2 f{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &half, {}};
                vkGetPhysicalDeviceFeatures2(devices[0], &f);
                if (half.shaderFloat16) bits |= kFloatConvert16;
            }
            if (std::strcmp(e.extensionName, VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME) != 0)
                continue;
            VkPhysicalDeviceFloatControlsProperties controls{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
            VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p.pNext = &controls;
            vkGetPhysicalDeviceProperties2(devices[0], &p);
            bits |= float_mode_support_bits(controls);
        }
    }
    vkDestroyInstance(instance, nullptr);
    return bits;
}

// One value of `a` and `b` per lane, repeated.
std::vector<uint32_t> run(const std::vector<uint32_t>& instructions, const std::vector<uint32_t>& a,
                          const std::vector<uint32_t>& b, uint32_t mode, uint32_t wave) {
    auto p = lane_program(instructions, 64, wave);
    p.config.compute_pgm_rsrc1 = mode << 12;
    const auto module = recompile_compute(p.code.data(), p.code.size(), &p.table, p.config);
    if (module.empty()) return {};
    std::vector<uint32_t> buffer(256), out;
    for (uint32_t lane = 0; lane < 64; ++lane) {
        buffer[lane] = a[lane % a.size()];
        buffer[64 + lane] = b[lane % b.size()];
        buffer[192 + lane] = 1;
    }
    prosper::test::run_compute(module, std::vector<float>(64), 64, 64, {}, buffer, &out);
    out.resize(out.size() < 64 ? 0 : 64);
    return out;
}

class ComputeFloatMode : public testing::Test {
protected:
    void SetUp() override {
        reset_float_mode_support_for_test();
        support = measured_support();
        publish_float_mode_support(support);
    }
    void TearDown() override { reset_float_mode_support_for_test(); }
    bool realizable(uint32_t mode) const {
        return plan_float_mode({true, uint8_t(mode), true, true, !(support & kFloatConvert16),
                                (support & kFloatConvert16) != 0},
                               support)
            .missing.empty();
    }
    uint32_t support = 0;
};

// An f32 and its half: rounded to nearest even, and toward zero (AMD 70648 V_CVT_F16_F32).
struct Conversion {
    uint32_t single, nearest, truncated;
};
const std::vector<Conversion>& conversions() {
    static const std::vector<Conversion> all = {
        {0x3f801000, 0x3c00, 0x3c00},   // a tie, to the even half below
        {0x3f803000, 0x3c02, 0x3c01},   // a tie, to the even half above
        {0x3f801001, 0x3c01, 0x3c00},   // just above a tie
        {0xbf801001, 0xbc01, 0xbc00}, {0x3f800fff, 0x3c00, 0x3c00},   // just below a tie
        {0x477fe000, 0x7bff, 0x7bff},   // the largest half
        {0x477fefff, 0x7bff, 0x7bff},   // the last value that rounds to it
        {0x477ff000, 0x7c00, 0x7bff},   // overflow
        {0xc9742400, 0xfc00, 0xfbff}, {0x7f800000, 0x7c00, 0x7c00},
        {0x80000000, 0x8000, 0x8000}, {0x33800000, 0x0001, 0x0001},   // the smallest subnormal half
        {0x33c00000, 0x0002, 0x0001},   // a tie between two subnormal halves
        {0xb8000001, 0x8200, 0x8200}, {0x387fc000, 0x03ff, 0x03ff},   // the largest one
    };
    return all;
}
}   // namespace

TEST_F(ComputeFloatMode, ArithmeticFollowsEveryModeTheDeviceDeclares) {
    size_t compared = 0;
    // Each field at 0 and at 3; 0xc0 is the mode every recorded title uses.
    for (const uint32_t mode : {0xc0u, 0x00u, 0x30u, 0x03u, 0xf3u, 0xffu}) {
        if (!realizable(mode)) continue;
        for (const auto& c : modes::cases())
            for (uint32_t wave : {64u, 32u}) {
                if (wave == 32 && mode != 0xc0) continue;
                const auto out =
                    run({modes::word(c, kVdst, kVsrc0, kVsrc1)}, {c.a}, {c.b}, mode, wave);
                ASSERT_EQ(out.size(), 64u) << c.name;
                EXPECT_EQ(out, std::vector<uint32_t>(64, modes::answer(c, mode)))
                    << c.name << " mode 0x" << std::hex << mode << " wave" << std::dec << wave;
                compared += out.size();
            }
    }
    if (!compared) GTEST_SKIP() << "this device can declare no whole FLOAT_MODE";
}

// `if (weight > 0) sum / weight` (#4059): a subnormal weight must fail the test, and its reciprocal
// is an infinity by the mode, not a large number by the host. NVIDIA has no flushing mode, so there
// the module flushes these inputs itself. Without that, only the reciprocal fails on NVIDIA. The
// test runs on every device that publishes its controls.
TEST_F(ComputeFloatMode, ASubnormalIsZeroWhereItWouldBeAmplified) {
    if (!support) GTEST_SKIP() << "this device publishes no float controls";
    const std::vector<uint32_t> values = {0x00000001u, 0x007fffffu, 0x80000001u, 0x00800000u,
                                          0x3f800000u, 0x00000000u, 0x00400000u, 0x80800000u};
    const auto vop1 = [](uint32_t op) {
        return 0x7e000000u | (kVdst << 17) | (op << 9) | (256 + kVsrc0);
    };
    for (uint32_t wave : {64u, 32u}) {
        const auto rcp = run({vop1(0x2a)}, values, {0}, 0xc0, wave);
        const auto rsq = run({vop1(0x2e)}, values, {0}, 0xc0, wave);
        // v_cmp_lt_f32 vcc, 0, vsrc0 ; v_cndmask_b32 vdst, 0, vsrc1
        const auto positive = run(
            {0x7c020000u | (kVsrc0 << 9) | 128, 0x02000000u | (kVdst << 17) | (kVsrc1 << 9) | 128},
            values, {1}, 0xc0, wave);
        ASSERT_EQ(positive.size(), 64u);
        ASSERT_EQ(rcp.size(), 64u);
        ASSERT_EQ(rsq.size(), 64u);
        const auto ceil = run({vop1(0x22)}, values, {0}, 0xc0, wave);
        ASSERT_EQ(ceil.size(), 64u);
        for (size_t lane = 0; lane < 64; ++lane) {
            const uint32_t in = values[lane % values.size()];
            EXPECT_EQ(positive[lane], (in & 0x7f800000u) && !(in >> 31)) << std::hex << in;
            // Measured, not promised: the pass leaves CEIL alone, and NVIDIA flushes its input itself.
            if (!(in & 0x7f800000u)) EXPECT_EQ(ceil[lane] & 0x7fffffffu, 0u) << std::hex << in;
            if (in & 0x7f800000u) {
                EXPECT_NE(rcp[lane] & 0x7fffffffu, 0x7f800000u) << std::hex << in;
            } else {
                EXPECT_EQ(rcp[lane], 0x7f800000u | (in & 0x80000000u)) << std::hex << in;
                EXPECT_EQ(rsq[lane] & 0x7fffffffu, 0x7f800000u) << std::hex << in;
            }
        }
    }
}

TEST_F(ComputeFloatMode, HalfConversionRoundsAndFlushesAsTheModeSays) {
    std::vector<uint32_t> values;
    for (const auto& c : conversions()) values.push_back(c.single);
    const uint32_t convert = 0x7e000000u | (kVdst << 17) | (0x0au << 9) | (256 + kVsrc0);
    size_t compared = 0;
    for (const uint32_t mode : {0xc0u, 0xccu, 0x00u, 0x0cu}) {
        if (!realizable(mode)) continue;
        const auto out = run({convert}, values, {0}, mode, 64);
        ASSERT_EQ(out.size(), 64u);
        for (size_t lane = 0; lane < out.size(); ++lane, ++compared) {
            const auto& c = conversions()[lane % conversions().size()];
            uint32_t want = (mode & 0x0c) ? c.truncated : c.nearest;
            if (!(mode & 0xc0) && !(want & 0x7c00)) want &= 0x8000;   // flushed
            EXPECT_EQ(out[lane], want)
                << std::hex << "V_CVT_F16_F32 0x" << c.single << " mode 0x" << mode;
        }
    }
    if (!compared) GTEST_SKIP() << "this device cannot convert to a half by the guest's mode";
}

TEST_F(ComputeFloatMode, PkRtzTruncatesInEveryMode) {
    std::vector<uint32_t> low, high;
    for (const auto& c : conversions()) {
        low.push_back(c.single);
        high.push_back(c.single ^ 0x80000000u);
    }
    // v_cvt_pkrtz_f16_f32 vdst, vsrc0, vsrc1
    const uint32_t pack = (0x2fu << 25) | (kVdst << 17) | (kVsrc1 << 9) | (256 + kVsrc0);
    for (const uint32_t mode : {0xc0u, 0xccu}) {
        const auto out = run({pack}, low, high, mode, 64);
        ASSERT_EQ(out.size(), 64u);
        for (size_t lane = 0; lane < out.size(); ++lane) {
            const uint32_t half = conversions()[lane % conversions().size()].truncated;
            EXPECT_EQ(out[lane], half | ((half ^ 0x8000u) << 16))
                << std::hex << low[lane % low.size()] << " mode 0x" << mode;
        }
    }
}
