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

// One per layout family, as long-lived as the device.
inline std::array<prosper::frontend::GpuRetilePipeline, prosper::gpu::kRetileShaderKinds>&
guest_detile_kernels() {
    static auto& kernels =
        *new std::array<prosper::frontend::GpuRetilePipeline, prosper::gpu::kRetileShaderKinds>();
    return kernels;
}

// The 2D image at `resource`, whose texels the upload takes unchanged in `format`: one level, or those of
// `chain`. Null when the pages cannot be bound in place or no kernel knows a level's layout: then the CPU
// does it.
inline std::shared_ptr<GpuDetileUpload>
prepare_guest_page_detile(const prosper::gpu::ShaderResource& resource, uint64_t address,
                          uint32_t bytes_per_texel, VkFormat format,
                          const prosper::gpu::MipChainPlan* chain = nullptr) {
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
    if (!resource.tile_mode && !chain) {   // rows one after another: the image is copied from them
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
    // Levels start where a storage buffer descriptor may; the kernels store whole words.
    const VkDeviceSize alignment =
        std::max<VkDeviceSize>(ctx.detile_limits.minStorageBufferOffsetAlignment, 16);
    const size_t level_count = chain ? chain->level_count : 1;
    std::vector<VkDeviceSize> sources(level_count, 0);
    VkDeviceSize linear_bytes = 0;
    uint64_t source_bytes = 0;
    for (size_t i = 0; i < level_count; ++i) {
        prosper::gpu::ShaderResource level = resource;
        if (chain) {
            const prosper::gpu::MipChainLevel& placed = chain->levels[i];
            level.width = placed.width;
            level.height = placed.height;
            level.in_mip_tail = placed.in_tail;
            level.mip_tail_x = placed.tail_x;
            level.mip_tail_y = placed.tail_y;
            sources[i] = placed.byte_offset;
        }
        const uint32_t height = level.height;
        const uint32_t texels_per_word = std::max(1u, 4u / bytes_per_texel);
        level.width = (level.width + texels_per_word - 1) / texels_per_word * texels_per_word;
        GpuDetileUpload::GuestPages::Level made;
        made.row_texels = level.width;
        if (!made.layout.initialize_tiled(level, bytes_per_texel, false, false,
                                          ctx.detile_limits) ||
            made.layout.linear_bytes != VkDeviceSize{level.width} * height * bytes_per_texel)
            return {};
        GpuRetilePipeline& kernel = guest_detile_kernels()[size_t(made.layout.kind)];
        kernel.detile = true;
        if (kernel.initialize(ctx.dev, VK_NULL_HANDLE, made.layout.kind) != VK_SUCCESS) return {};
        made.kernel = &kernel;
        made.offset = linear_bytes;
        linear_bytes += (made.layout.linear_bytes + alignment - 1) / alignment * alignment;
        source_bytes = std::max<uint64_t>(source_bytes, sources[i] + made.layout.tiled_bytes);
        upload->guest.levels.push_back(made);
    }
    // Recorded before the pass begins, so nothing the pass stores can come first.
    const auto pages = draw_guest_window(ctx, address, source_bytes, true);
    if (!pages) return {};

    upload->guest.pages = pages.buffer;
    upload->source_bytes = source_bytes;
    upload->output_bytes = linear_bytes;
    upload->guest.give_back_output = [](VkDevice device, VkDeviceSize bytes, VkBuffer buffer,
                                        VkDeviceMemory memory) {
        guest_detile_outputs().give_back(device, {bytes, buffer, memory});
    };
    const auto kept = guest_detile_outputs().take(linear_bytes);
    upload->output = kept.buffer;
    upload->output_memory = kept.memory;
    if (!upload->output) {
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = linear_bytes;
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
    for (size_t i = 0; i < level_count; ++i) {
        GpuDetileUpload::GuestPages::Level& level = upload->guest.levels[i];
        if (level.kernel->bind(upload->output, pages.buffer, level.layout, level.pool,
                               level.descriptors, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, 0,
                               pages.offset + sources[i], level.offset) != VK_SUCCESS)
            return {};
    }
    prosper::frontend::gpu_detile_counters().changing_textures.fetch_add(1,
                                                                         std::memory_order_relaxed);
    return upload;
}
