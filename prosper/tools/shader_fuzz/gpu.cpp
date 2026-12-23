// Runs one module on the GPU the way the renderer runs a guest dispatch.
#include "gpu.hpp"

#include "fixtures/arbitrary_placeholder.hpp"
#include "fixtures/render_runner.h"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "shared/live/live_compute.hpp"

#include <memory>

namespace prosper::shader_fuzz {
namespace {
gpu::ComputeShaderConfig launch_config() {
    auto config = test::arbitrary_placeholder::config();
    config.native_subgroup_size = kLanes;
    return config;
}
}   // namespace

bool open_gpu(std::string& error) {
    error = "no Vulkan device with a 64-lane compute subgroup";
    if (!test::render_vk_ctx().ok) return false;
    const auto shared = gpu::shared_vulkan_context();
    if (!shared.valid() ||
        gpu::select_native_compute_subgroup_size(shared, launch_config(), false, false) != kLanes)
        return false;
    frontend::execute_live_compute_items({});
    return frontend::live_compute_storage_image_device().adopted;
}

Execution execute_on_gpu(const Words& module, Target) {
    static uint64_t address = 0x5f10000000ull;
    Words output(size_t{kSlots} * kLanes, 0xdeadbeefu);
    auto resources = test::arbitrary_placeholder::table(reinterpret_cast<uint64_t>(output.data()));
    resources.resources.at(0).size = static_cast<uint32_t>(output.size() * sizeof(uint32_t));
    const auto config = launch_config();
    gpu::ComputeItem item;
    item.code_addr = address += 0x100;
    item.spirv = module;
    item.required_subgroup_size = kLanes;
    item.resources = std::make_shared<gpu::ShaderResourceTable>(resources);
    item.user_sgprs = config.user_sgprs;
    item.recompile_config_available = true;
    item.recompile_config = config;
    item.launch.local_x = item.launch.threads_x = kLanes;
    item.launch.local_y = item.launch.local_z = item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    if (!frontend::execute_live_compute_items({item}))
        return {{}, "unsupported: the live compute path did not run the item"};
    return {std::move(output), {}};
}

}   // namespace prosper::shader_fuzz
