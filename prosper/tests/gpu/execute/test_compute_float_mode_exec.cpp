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
            if (std::strcmp(e.extensionName, VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME) != 0)
                continue;
            VkPhysicalDeviceFloatControlsProperties controls{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
            VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p.pNext = &controls;
            vkGetPhysicalDeviceProperties2(devices[0], &p);
            bits = float_mode_support_bits(controls);
        }
    }
    vkDestroyInstance(instance, nullptr);
    return bits;
}

std::vector<uint32_t> run(const modes::Case& c, uint32_t mode, uint32_t wave) {
    auto p = lane_program({modes::word(c, kVdst, kVsrc0, kVsrc1)}, 64, wave);
    p.config.compute_pgm_rsrc1 = mode << 12;
    const auto module = recompile_compute(p.code.data(), p.code.size(), &p.table, p.config);
    if (module.empty()) return {};
    std::vector<uint32_t> buffer(256), out;
    for (uint32_t lane = 0; lane < 64; ++lane) {
        buffer[lane] = c.a;
        buffer[64 + lane] = c.b;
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
    uint32_t support = 0;
};
}   // namespace

TEST_F(ComputeFloatMode, ArithmeticFollowsEveryModeTheDeviceDeclares) {
    size_t compared = 0;
    // Each field at 0 and at 3; 0xc0 is the mode every recorded title uses.
    for (const uint32_t mode : {0xc0u, 0x00u, 0x30u, 0x03u, 0xf3u, 0xffu}) {
        if (!plan_float_mode({true, uint8_t(mode), true, true}, support).missing.empty()) continue;
        for (const auto& c : modes::cases())
            for (uint32_t wave : {64u, 32u}) {
                if (wave == 32 && mode != 0xc0) continue;
                const auto out = run(c, mode, wave);
                ASSERT_EQ(out.size(), 64u) << c.name;
                EXPECT_EQ(out, std::vector<uint32_t>(64, modes::answer(c, mode)))
                    << c.name << " mode 0x" << std::hex << mode << " wave" << std::dec << wave;
                compared += out.size();
            }
    }
    if (!compared) GTEST_SKIP() << "this device can declare no whole FLOAT_MODE";
}
