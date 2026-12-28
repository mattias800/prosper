// A typed load from a buffer that holds one element smaller than a dword. The guest's V# ends inside
// the dword Vulkan reads, so the host binds that element with zeros above it. Demon's Souls' tile
// lighting reads one byte this way (V# stride 1, one record, R8_UINT); its dispatches were skipped.
#include "bpermute_spirv_oracle.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <map>
#include <vector>

using namespace prosper::gpu;

namespace {

// buffer_load_format_x v1, v0, s[0:3], 0 idxen; buffer_store_dword v1, v0, s[4:7], 0 idxen; end
constexpr std::array<uint32_t, 5> kProgram = {0xe0002000u, 0x80000100u, 0xe0702000u, 0x80010100u,
                                              0xbf810000u};

struct Element {
    uint32_t format;   // of the V#
    uint32_t bytes;
    uint32_t expected;   // from the bytes 0x01 0x3c 0xee 0xee
};
constexpr std::array<Element, 2> kElements = {{
    {.format = 5, .bytes = 1, .expected = 0x01},   // R8_UINT
    {.format = 11, .bytes = 2, .expected = 0x3c01},   // R16_UINT
}};

template <typename T>
uint64_t address(const T& object) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): the guest names it by address.
    return reinterpret_cast<uint64_t>(object.data());
}

}   // namespace

TEST(OneRecordBuffer, OnlyRecordZeroHasTheElementAndNothingAboveItIsRead) {
    alignas(16) const std::array<uint8_t, 4> guest = {0x01, 0x3c, 0xee, 0xee};
    alignas(16) const std::array<uint32_t, 64> out{};
    for (const Element& element : kElements) {
        SCOPED_TRACE(element.format);
        ComputeShaderConfig config;
        config.local_x = 64;
        config.user_sgprs = {static_cast<uint32_t>(address(guest)),
                             static_cast<uint32_t>(address(guest) >> 32u) | (element.bytes << 16u),
                             1,
                             0xfacu | (element.format << 12u),
                             static_cast<uint32_t>(address(out)),
                             static_cast<uint32_t>(address(out) >> 32u) | (4u << 16u),
                             64,
                             0x00014facu};
        ShaderResourceTable table;
        add_compute_buffer_resources(table, kProgram.data(), kProgram.size(),
                                     config.user_sgprs.data(),
                                     static_cast<uint32_t>(config.user_sgprs.size()));
        assign_convention_bindings(table, 2);
        const ShaderResource* small = table.by_fetch_pc(0);
        ASSERT_NE(small, nullptr);
        ASSERT_EQ(small->size, element.bytes);

        const auto spirv = recompile_compute(kProgram.data(), kProgram.size(), &table, config);
        ASSERT_FALSE(spirv.empty());
        const auto report =
            validate_spirv_descriptor_interface(spirv, &table, 0, SpirvShaderStage::Compute, false);
        EXPECT_TRUE(report.ok()) << "the dispatch is skipped otherwise";

        std::map<uint32_t, std::vector<uint32_t>> buffers;
        uint32_t store = 0;
        for (const SpirvDescriptorBinding& binding : report.descriptors) {
            if (binding.binding != small->binding) {
                store = binding.binding;
                buffers[store].assign(out.size(), 0xdeadbeefu);
                continue;
            }
            const auto plan = plan_storage_buffer_materialization(binding, *small);
            ASSERT_TRUE(plan.valid);
            EXPECT_EQ(plan.logical_bytes, element.bytes);
            std::array<uint8_t, 4> host = {0xff, 0xff, 0xff, 0xff};
            ASSERT_TRUE(materialize_storage_buffer_bytes(plan, guest.data(), element.bytes,
                                                         host.data(), host.size()));
            buffers[binding.binding] = {host[0] | (uint32_t{host[1]} << 8u) |
                                        (uint32_t{host[2]} << 16u) | (uint32_t{host[3]} << 24u)};
        }
        bpermute_oracle::Interpreter vm(spirv);
        vm.native_subgroup_width = 64;
        vm.supplied_push_constants = config.user_sgprs;
        const auto result = vm.run_buffers(64, buffers, store);
        ASSERT_TRUE(vm.error.empty()) << vm.error;
        ASSERT_EQ(result.size(), out.size());
        EXPECT_EQ(result[0], element.expected);
        for (size_t record = 1; record < result.size(); ++record)
            EXPECT_EQ(result[record], 0u) << "record " << record << " lies outside the buffer";
    }
}
