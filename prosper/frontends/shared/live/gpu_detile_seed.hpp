// Fills an image from the guest's bytes on the GPU: gpu_retile.hpp run backwards for tiled bytes, a
// plain copy for linear ones.
#pragma once
#include "gpu/memory/guest_memory_import_vk.hpp"
#include "host/memory/deferred_guest_result.hpp"
#include "shared/compute/host_image_census.hpp"
#include "shared/live/gpu_retile.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <numeric>

namespace prosper::frontend {

// Below this the CPU is done before a dispatch would be set up. Tests lower it.
inline std::atomic<uint64_t>& gpu_detile_fewest_bytes() {
    static std::atomic<uint64_t> bytes{uint64_t{256} * 1024};
    return bytes;
}

struct DetileRequest {
    const prosper::gpu::ShaderResource* resource = nullptr;
    const uint8_t* bytes = nullptr;   // the tiled bytes, when neither place below has them
    const host::GuestResultView* kept = nullptr;
    uint64_t guest_bytes = 0, linear_bytes = 0;
    uint32_t bytes_per_texel = 0;
    uint64_t row_pitch = 0;   // of linear guest bytes, 0 when the rows follow each other
    bool array = false, volume = false;
    bool discrete = false;
};

// One image's detile. `linear` is the row-major buffer the image is then copied from.
struct GpuDetileSeed {
    // `Context` supplies `device`, `physical`, `memory`, `guest_memory`, `detile_pipelines`,
    // `pipeline_cache`, `pipeline_cache_mutex`, `device_memory_backoff`, `allocate_memory`,
    // `release_memory`, `map_memory`, `unmap_memory` and `host_memory_type`. False: nothing is
    // held and the CPU has to do it. `staging` holds at least `linear_bytes`.
    template <class Context, class Copy>
    bool prepare(Context& ctx, const DetileRequest& q, VkBuffer staging, Copy&& copy) {
        const auto& r = *q.resource;
        // The CPU would have to wait for bytes that the GPU still writes, which costs more than a
        // dispatch of any size.
        const bool gpu_is_writing = host::pending_gpu_write(r.gpu_addr, q.guest_bytes) != 0;
        if ((q.guest_bytes < gpu_detile_fewest_bytes() && !gpu_is_writing) || !staging ||
            r.layer_mip_offset_bytes || r.sample_count > 1)
            return false;
        if (!r.tile_mode) return prepare_linear(ctx, q);
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(ctx.physical, &properties);
        if (!parameters_.initialize_tiled(r, q.bytes_per_texel, q.array, q.volume,
                                          properties.limits) ||
            parameters_.tiled_bytes != q.guest_bytes || parameters_.linear_bytes != q.linear_bytes)
            return false;
        if (q.array && r.layer_stride_bytes &&
            r.layer_stride_bytes != parameters_.tiled_bytes / r.depth)
            return false;
        pipeline_ = &ctx.detile_pipelines[size_t(parameters_.kind)];
        {
            const std::lock_guard<std::timed_mutex> lock(ctx.pipeline_cache_mutex);
            pipeline_->detile = true;
            if (pipeline_->initialize(ctx.device, ctx.pipeline_cache, parameters_.kind) !=
                VK_SUCCESS)
                return false;
        }
        linear = staging;
        if (!find_tiled_bytes(ctx, q, properties.limits, copy)) {
            release(ctx);
            return false;
        }
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(ctx.device, staging, &requirements);
        device_output_.prepare(ctx, q.discrete, requirements.memoryTypeBits, q.linear_bytes);
        if (device_output_.buffer) linear = device_output_.buffer;
        if (compute_device_buffers_enabled())
            device_input_.prepare(ctx, q.discrete, requirements.memoryTypeBits, q.guest_bytes);
        const bool device = device_input_.buffer != VK_NULL_HANDLE;
        if (pipeline_->bind(linear, device ? device_input_.buffer : tiled_, parameters_, pool_,
                            set_, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, 0,
                            device ? 0 : tiled_offset_) != VK_SUCCESS) {
            release(ctx);
            return false;
        }
        ready = true;
        (kept_     ? gpu_detile_counters().kept
         : copied_ ? gpu_detile_counters().copied
                   : gpu_detile_counters().in_place)
            .fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // Where level 0 begins in `linear`, and how many texels apart its rows are (0: tight).
    [[nodiscard]] VkDeviceSize offset() const { return pipeline_ ? 0 : tiled_offset_; }
    [[nodiscard]] uint32_t row_texels() const { return row_texels_; }

    // Leaves `linear` ready to be copied from.
    void record(VkCommandBuffer command) const {
        if (!pipeline_) {
            record_recycled_output_barrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           VK_ACCESS_TRANSFER_READ_BIT);
            return;
        }
        if (device_input_.buffer) {
            record_recycled_output_barrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           VK_ACCESS_TRANSFER_READ_BIT |
                                               VK_ACCESS_TRANSFER_WRITE_BIT);
            const VkBufferCopy whole{tiled_offset_, 0, parameters_.tiled_bytes};
            vkCmdCopyBuffer(command, tiled_, device_input_.buffer, 1, &whole);
        }
        record_recycled_output_barrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_->pipeline);
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_->layout, 0, 1,
                                &set_, 0, nullptr);
        vkCmdPushConstants(command, pipeline_->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(parameters_.words), parameters_.words.data());
        vkCmdDispatch(command, parameters_.groups_x, parameters_.groups_y, parameters_.groups_z);
        VkMemoryBarrier written{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        written.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        written.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        VkPipelineStageFlags readers = VK_PIPELINE_STAGE_TRANSFER_BIT;
        if (!device_output_.buffer) {
            // `linear` is mapped memory that goes back to the pool, whose next user compares the
            // bytes it finds there with its own.
            written.dstAccessMask |= VK_ACCESS_HOST_READ_BIT;
            readers |= VK_PIPELINE_STAGE_HOST_BIT;
        }
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, readers, 0, 1, &written,
                             0, nullptr, 0, nullptr);
    }

    // Only for work that was never submitted or has completed.
    template <class Context>
    void release(Context& ctx) {
        prosper::gpu::descriptor_pool_cache().release(ctx.device, pool_);
        device_output_.destroy(ctx);
        device_input_.destroy(ctx);
        if (copied_) vkDestroyBuffer(ctx.device, copied_, nullptr);
        if (copied_memory_) ctx.release_memory(copied_memory_);
        *this = {};
    }

    bool ready = false;
    VkBuffer linear = VK_NULL_HANDLE;

private:
    // `linear` becomes the guest's own pages or an earlier result. Nothing is held: the caller keeps
    // the result alive, and a window lives as long as its memory is mapped.
    template <class Context>
    bool prepare_linear(Context& ctx, const DetileRequest& q) {
        const auto& r = *q.resource;
        const uint64_t texel = q.bytes_per_texel, row = r.width * texel;
        if (q.array || !texel || !r.height) return false;
        if (q.row_pitch ? q.volume || q.row_pitch < row || q.row_pitch % texel ||
                              q.linear_bytes != row * r.height ||
                              q.guest_bytes != q.row_pitch * (r.height - 1u) + row
                        : q.guest_bytes != q.linear_bytes)
            return false;
        // vkCmdCopyBufferToImage wants whole texels, and whole dwords on some queues.
        const uint64_t alignment = std::lcm(uint64_t{4}, texel);
        if (q.kept && q.kept->gpu_handle) {
            if (q.kept->gpu_offset % alignment) return false;
            linear = reinterpret_cast<VkBuffer>(q.kept->gpu_handle);
            tiled_offset_ = q.kept->gpu_offset;
        } else {
            if (r.host_data || (q.kept && q.kept->version)) return false;
            const auto window = ctx.guest_memory.window(r.gpu_addr, q.guest_bytes);
            if (!window || window.offset % alignment) return false;
            ctx.guest_pages_needed.add(ctx.guest_memory, r.gpu_addr, q.guest_bytes, false);
            linear = window.buffer;
            tiled_offset_ = window.offset;
        }
        row_texels_ = static_cast<uint32_t>(q.row_pitch / texel);
        ready = true;
        gpu_detile_counters().linear.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    template <class Context, class Copy>
    bool find_tiled_bytes(Context& ctx, const DetileRequest& q,
                          const VkPhysicalDeviceLimits& limits, Copy&& copy) {
        if (q.kept && q.kept->gpu_handle &&
            q.kept->gpu_offset % limits.minStorageBufferOffsetAlignment == 0) {
            // The caller keeps the result alive until the dispatch is done.
            tiled_ = reinterpret_cast<VkBuffer>(q.kept->gpu_handle);
            tiled_offset_ = q.kept->gpu_offset;
            kept_ = true;
            return true;
        }
        if (!q.resource->host_data && !(q.kept && q.kept->version)) {
            if (const auto window = ctx.guest_memory.window(q.resource->gpu_addr, q.guest_bytes)) {
                // Parts of the range may be results that never came home. The GPU cannot fault them
                // in as a CPU read would.
                ctx.guest_pages_needed.add(ctx.guest_memory, q.resource->gpu_addr, q.guest_bytes,
                                           false);
                tiled_ = window.buffer;
                tiled_offset_ = window.offset;
                return true;
            }
        }
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = q.guest_bytes;
        ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (vkCreateBuffer(ctx.device, &ci, nullptr, &copied_) != VK_SUCCESS) {
            copied_ = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(ctx.device, copied_, &requirements);
        copied_memory_ = ctx.allocate_memory(
            requirements.size, ctx.host_memory_type(requirements.memoryTypeBits), true);
        void* mapped = nullptr;
        if (!copied_memory_ ||
            vkBindBufferMemory(ctx.device, copied_, copied_memory_, 0) != VK_SUCCESS ||
            ctx.map_memory(copied_memory_, 0, q.guest_bytes, &mapped) != VK_SUCCESS)
            return false;
        if (q.kept) q.kept->wait();
        host::await_pending_gpu_writes(reinterpret_cast<uint64_t>(q.bytes), q.guest_bytes);
        copy(static_cast<uint8_t*>(mapped), q.bytes, static_cast<size_t>(q.guest_bytes));
        ctx.unmap_memory(copied_memory_);
        tiled_ = copied_;
        return true;
    }

    GpuRetileParameters parameters_{};
    GpuRetilePipeline* pipeline_ = nullptr;
    VkBuffer tiled_ = VK_NULL_HANDLE;
    VkDeviceSize tiled_offset_ = 0;
    bool kept_ = false;
    uint32_t row_texels_ = 0;
    VkBuffer copied_ = VK_NULL_HANDLE;
    VkDeviceMemory copied_memory_ = VK_NULL_HANDLE;
    RetileDeviceBuffer device_output_, device_input_;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
};

}   // namespace prosper::frontend
