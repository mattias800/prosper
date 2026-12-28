// A sampled guest image that changes every frame -- a decoded movie frame, a user interface the CPU
// draws -- filled from the guest's own pages on the GPU, instead of being untiled on a CPU thread and
// uploaded.
//
// Same-TU companion of render_runner.h, included inside prosper::test after draw_guest_memory.h.
#pragma once

// What a detile writes and the image is then copied from. Kept for the next frame's: an allocation
// of this size costs more than the dispatch.
struct GuestDetileOutputs {
    struct Block {
        VkDeviceSize bytes = 0;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
    };
    static constexpr size_t kMostFree = 8;
    std::mutex mutex;
    std::vector<Block> unused;

    Block take(VkDeviceSize bytes) {
        const std::scoped_lock lock(mutex);
        for (auto it = unused.begin(); it != unused.end(); ++it) {
            if (it->bytes != bytes) continue;
            const Block block = *it;
            unused.erase(it);
            return block;
        }
        return {};
    }
    // The caller's GPU work with it has completed.
    void give_back(VkDevice device, const Block& block) {
        Block oldest{};
        {
            const std::scoped_lock lock(mutex);
            if (unused.size() >= kMostFree) {
                oldest = unused.front();
                unused.erase(unused.begin());
            }
            unused.push_back(block);
        }
        if (oldest.buffer) vkDestroyBuffer(device, oldest.buffer, nullptr);
        if (oldest.memory) prosper::gpu::free_device_memory(device, oldest.memory);
    }
};
inline GuestDetileOutputs& guest_detile_outputs() {
    static GuestDetileOutputs& outputs = *new GuestDetileOutputs();   // outlives every upload
    return outputs;
}

// The 2D image at `resource`, one level, whose texels the upload takes unchanged in `format`. Null when the pages
// cannot be bound in place or no kernel knows the layout: then the CPU does it.
inline std::shared_ptr<GpuDetileUpload>
prepare_guest_page_detile(const prosper::gpu::ShaderResource& resource, uint64_t address,
                          uint32_t bytes_per_texel, VkFormat format) {
    using prosper::frontend::GpuRetilePipeline;
    if (resource.host_data) return {};
    BackendPersistentResourceGuard guard;
    const auto& ctx = render_vk_ctx();
    if (!ctx.ok || !ctx.queue_supports_compute) return {};
    auto upload = std::make_shared<GpuDetileUpload>();
    upload->device = ctx.dev;
    upload->guest.format = format;
    upload->width = resource.width;
    upload->height = resource.height;
    upload->faces = 1;
    if (!resource.tile_mode) {   // rows one after another: the image is copied from them
        const uint32_t pitch =
            prosper::gpu::resolved_linear_row_pitch(resource, resource.width, bytes_per_texel);
        const VkDeviceSize row = VkDeviceSize{resource.width} * bytes_per_texel;
        if (pitch < row || pitch % bytes_per_texel || address % std::max(4u, bytes_per_texel))
            return {};
        upload->source_bytes = VkDeviceSize{pitch} * (resource.height - 1) + row;
        const auto pages = draw_guest_window(ctx, address, upload->source_bytes, true);
        if (!pages) return {};
        upload->guest.pages = pages.buffer;
        upload->guest.offset = pages.offset;
        upload->guest.row_texels = pitch / bytes_per_texel;
        prosper::frontend::gpu_detile_counters().changing_textures.fetch_add(
            1, std::memory_order_relaxed);
        return upload;
    }
    prosper::frontend::GpuRetileParameters layout;
    if (!layout.initialize_tiled(resource, bytes_per_texel, false, false, ctx.detile_limits) ||
        layout.linear_bytes != VkDeviceSize{resource.width} * resource.height * bytes_per_texel)
        return {};
    // Recorded before the pass begins, so nothing the pass stores can come first.
    const auto pages = draw_guest_window(ctx, address, layout.tiled_bytes, true);
    if (!pages) return {};
    // One per layout family, as long-lived as the device.
    static std::array<GpuRetilePipeline, prosper::gpu::kRetileShaderKinds>& kernels =
        *new std::array<GpuRetilePipeline, prosper::gpu::kRetileShaderKinds>();
    GpuRetilePipeline& kernel = kernels[size_t(layout.kind)];
    kernel.detile = true;
    if (kernel.initialize(ctx.dev, VK_NULL_HANDLE, layout.kind) != VK_SUCCESS) return {};

    upload->guest.kernel = &kernel;
    upload->guest.layout = layout;
    upload->guest.pages = pages.buffer;
    upload->source_bytes = layout.tiled_bytes;
    upload->output_bytes = layout.linear_bytes;
    upload->guest.give_back_output = [](VkDevice device, VkDeviceSize bytes, VkBuffer buffer,
                                        VkDeviceMemory memory) {
        guest_detile_outputs().give_back(device, {bytes, buffer, memory});
    };
    const auto kept = guest_detile_outputs().take(layout.linear_bytes);
    upload->output = kept.buffer;
    upload->output_memory = kept.memory;
    if (!upload->output) {
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = layout.linear_bytes;
        ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (vkCreateBuffer(ctx.dev, &ci, nullptr, &upload->output) != VK_SUCCESS) return {};
        VkMemoryRequirements needs{};
        vkGetBufferMemoryRequirements(ctx.dev, upload->output, &needs);
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceMemoryProperties(ctx.phys, &memory);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = needs.size;
        if (prosper::gpu::allocate_gpu_only_memory(
                ctx.dev, prosper::gpu::GpuOnlyMemoryClass::DetileOutput, memory,
                needs.memoryTypeBits, ai, &upload->output_memory) != VK_SUCCESS ||
            vkBindBufferMemory(ctx.dev, upload->output, upload->output_memory, 0) != VK_SUCCESS) {
            upload->guest.give_back_output = nullptr;
            return {};
        }
    }
    if (kernel.bind(upload->output, pages.buffer, layout, upload->pool, upload->descriptors,
                    VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, 0, pages.offset) != VK_SUCCESS)
        return {};
    prosper::frontend::gpu_detile_counters().changing_textures.fetch_add(1,
                                                                         std::memory_order_relaxed);
    return upload;
}
