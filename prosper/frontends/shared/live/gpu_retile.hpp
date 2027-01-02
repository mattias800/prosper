// Exact device-side guest tiling from linear staging or a typed storage image.
#pragma once
#include "shared/live/discrete_compute_memory.hpp"
#include "gpu/recompiler/spirv_builder.hpp"
#include "gpu/diagnostics/vk_object_names.hpp"   // #3578
#include "gpu/texture/tile.hpp"
#include "gpu/resources/descriptor_pool_cache_vk.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/execute/host_read_barrier.hpp"
#include <vulkan/vulkan.h>
#include <array>
#include <atomic>
#include <algorithm>
#include <bit>
#include <cstdint>

namespace prosper::frontend {
inline std::atomic<uint64_t>& gpu_retile_recordings() {
    static std::atomic<uint64_t> count{0};
    return count;
}
inline std::atomic<uint64_t>& gpu_separate_image_compare_recordings() {
    static std::atomic<uint64_t> count{0};
    return count;
}
inline std::atomic<uint64_t>& gpu_retile_compare_recordings() {
    static std::atomic<uint64_t> count{0};
    return count;
}
inline std::atomic<VkResult>& gpu_retile_compare_bind_failure_for_test() {
    static std::atomic<VkResult> result{VK_SUCCESS};
    return result;
}
inline std::atomic<VkResult>& gpu_retile_bind_failure_for_test() {
    static std::atomic<VkResult> result{VK_SUCCESS};
    return result;
}
inline std::atomic<uint64_t>& gpu_direct_retile_recordings() {
    static std::atomic<uint64_t> count{0};
    return count;
}
inline std::atomic<bool>& gpu_retile_poison_output_for_test() {
    static std::atomic<bool> enabled{false};
    return enabled;
}

// A result buffer's memory is pooled, so any earlier command may have written it as another buffer.
inline void record_recycled_output_barrier(VkCommandBuffer command, VkPipelineStageFlags stage,
                                           VkAccessFlags access) {
    VkMemoryBarrier recycled{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    recycled.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    recycled.dstAccessMask = access;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, stage, 0, 1, &recycled, 0,
                         nullptr, 0, nullptr);
}

// A linear guest image's bytes, straight from the finished image (TRANSFER_SRC_OPTIMAL) into the
// buffer that holds a result until the guest reads it. `output` may be recycled memory.
inline void record_linear_result(VkCommandBuffer command, VkImage image, VkBuffer output,
                                 const VkBufferImageCopy& region) {
    record_recycled_output_barrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdCopyImageToBuffer(command, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, output, 1,
                           &region);
    prosper::gpu::record_host_read_barrier(command, output);
}

// Descriptor-only admission for packed byte/halfword planes. Dimensionality, selected-layer offset,
// exact backend representation and byte/stride bounds are checked by the caller.
// Keep this separate from layout math: a valid base-level fallback does not prove
// that the descriptor declares only that level or sample. Compression (DCC) does not matter: the
// result is stored uncompressed, and its metadata says so afterwards, whoever tiled it.
inline bool gpu_retile_packed_descriptor_supported(const prosper::gpu::ShaderResource& resource,
                                                     uint32_t bpe, uint32_t materialized_mip_levels) {
    return !((bpe != 1 && bpe != 2) || resource.sample_count != 1 || resource.declared_mip_levels != 1 ||
        materialized_mip_levels != 1 || resource.mip_chain_base_level || resource.mip_chain_max_level ||
        resource.linear_row_pitch_bytes || resource.mip_tail_offset || resource.mip_tail_bytes ||
        resource.mip_tail_x || resource.mip_tail_y ||
        (resource.mip_chain_element_width && resource.mip_chain_element_width != resource.width) ||
        (resource.mip_chain_element_height && resource.mip_chain_element_height != resource.height) ||
        (resource.mip_chain_bytes_per_block && resource.mip_chain_bytes_per_block != bpe));
}

struct GpuRetileParameters {
    std::array<uint32_t, 26> words{};
    uint64_t linear_bytes = 0, tiled_bytes = 0;
    uint32_t groups_x = 0, groups_y = 0, groups_z = 1;
    prosper::gpu::RetileShaderKind kind = prosper::gpu::RetileShaderKind::Words2D;
    bool linear_copy = false;   // the guest layout is the row-major one: no shader, one copy

    bool initialize_linear(uint64_t bytes) {
        *this = {};
        linear_copy = true;
        linear_bytes = tiled_bytes = bytes;
        return bytes != 0;
    }

    bool initialize(uint32_t width, uint32_t height, uint32_t bpe, uint32_t mode,
                    const VkPhysicalDeviceLimits& limits) {
        *this = {};
        std::array<uint32_t, 16> equation{};
        uint32_t bw = 0, bh = 0;
        if (!width || !height ||
            !prosper::gpu::tile64_word_equation(mode, bpe, equation, bw, bh)) return false;
        if (!std::has_single_bit(bw) || !std::has_single_bit(bh) ||
            !std::has_single_bit(bpe / 4)) return false;
        const uint64_t row_words = uint64_t(width) * (bpe / 4);
        const uint64_t blocks_x = (uint64_t(width) + bw - 1) / bw;
        const uint64_t blocks_y = (uint64_t(height) + bh - 1) / bh;
        // Bound arithmetic before products; shader byte/word indices stay below 2^32.
        if (row_words > UINT32_MAX / uint64_t(height) ||
            blocks_x > UINT32_MAX / 65536u / blocks_y) return false;
        linear_bytes = row_words * height * 4;
        tiled_bytes = blocks_x * blocks_y * 65536;
        const uint64_t padded_row_words = blocks_x * bw * (bpe / 4);
        const uint64_t padded_height = blocks_y * bh;
        if (linear_bytes > limits.maxStorageBufferRange ||
            tiled_bytes > limits.maxStorageBufferRange ||
            limits.maxComputeWorkGroupSize[0] < 128 ||
            limits.maxComputeWorkGroupInvocations < 128 ||
            limits.maxPushConstantsSize < sizeof(words) ||
            (padded_row_words + 127) / 128 > limits.maxComputeWorkGroupCount[0] ||
            padded_height > limits.maxComputeWorkGroupCount[1]) return false;
        // Power-of-two widths travel as shifts, avoiding per-word integer division.
        words[0] = width; words[1] = height; words[2] = std::countr_zero(bpe / 4);
        words[3] = std::countr_zero(bw); words[4] = std::countr_zero(bh);
        words[5] = uint32_t(blocks_x);
        std::copy(equation.begin(), equation.end(), words.begin() + 6);
        groups_x = uint32_t((padded_row_words + 127) / 128);
        groups_y = uint32_t(padded_height);
        return true;
    }
    bool initialize_packed_array(uint32_t width, uint32_t height, uint32_t layers,
                                   uint32_t bpe, uint32_t mode, const VkPhysicalDeviceLimits& limits) {
        *this = {};
        std::array<uint32_t, 16> equation{};
        uint32_t bw = 0, bh = 0;
        if ((bpe != 1 && bpe != 2) || !width || (width % (4 / bpe)) || !height || !layers)
            return false;
        const bool quads = bpe == 1 && prosper::gpu::tile64_quad_equation(mode, equation, bw, bh);
        if (!quads && !prosper::gpu::tile64_packed_equation(mode, bpe, equation, bw, bh))
            return false;
        const uint32_t packed_shift = std::countr_zero(4 / bpe);
        const uint64_t row_words = width >> packed_shift;
        const uint64_t bx = (uint64_t(width) + bw - 1) / bw;
        const uint64_t by = (uint64_t(height) + bh - 1) / bh;
        // Bound each product before multiplication, including every array layer.
        // Conservative byte bounds also keep all shader word indices representable.
        if (row_words > UINT32_MAX / 4u / uint64_t(height) ||
            row_words * height > UINT32_MAX / 4u / uint64_t(layers) ||
            bx > UINT32_MAX / 65536u / by ||
            bx * by > UINT32_MAX / 65536u / uint64_t(layers)) return false;
        const uint64_t linear_words = row_words * height, tiled_words = bx * by * 16384;
        linear_bytes = linear_words * layers * 4; tiled_bytes = tiled_words * layers * 4;
        const uint64_t gx = (bx * (bw >> packed_shift) + 127) / 128, gy = by * bh / (quads ? 2 : 1);
        if (linear_bytes > limits.maxStorageBufferRange || tiled_bytes > limits.maxStorageBufferRange ||
            limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeWorkGroupInvocations < 128 ||
            limits.maxPushConstantsSize < sizeof(words) || gx > limits.maxComputeWorkGroupCount[0] ||
            gy > limits.maxComputeWorkGroupCount[1] || layers > limits.maxComputeWorkGroupCount[2])
            return false;
        words[0] = width; words[1] = height; words[2] = packed_shift;
        words[3] = std::countr_zero(bw); words[4] = std::countr_zero(bh); words[5] = uint32_t(bx);
        std::copy(equation.begin(), equation.end(), words.begin() + 6);
        words[22] = layers; words[23] = uint32_t(linear_words); words[24] = uint32_t(tiled_words);
        groups_x = uint32_t(gx); groups_y = uint32_t(gy); groups_z = layers;
        kind = quads ? prosper::gpu::RetileShaderKind::PackedQuadArray
                     : prosper::gpu::RetileShaderKind::PackedSubwordArray;
        return true;
    }
    // The layout of a whole tiled plane, array or volume, as its T# gives it.
    bool initialize_tiled(const prosper::gpu::ShaderResource& r, uint32_t bpe, bool array,
                          bool volume, const VkPhysicalDeviceLimits& limits) {
        if (r.in_mip_tail)
            return !array && !volume && !r.layer_mip_offset_bytes &&
                   initialize_tail(r, bpe, limits);
        if (shader_resource_in_volume_chain(r)) return false;   // interleaved with its other levels
        if (volume) return initialize_volume(r.width, r.height, r.depth, bpe, r.tile_mode, limits);
        if (r.tile_mode == uint32_t(prosper::gpu::TileMode::Sw4KbS) ||
            (!array && bpe < 4 && r.tile_mode == uint32_t(prosper::gpu::TileMode::Sw64KbS)))
            return initialize_standard_plane(r.width, r.height, array ? r.depth : 1u, bpe,
                                             r.tile_mode, limits);
        if (bpe < 4)
            return initialize_packed_array(r.width, r.height, array ? r.depth : 1u, bpe,
                                           r.tile_mode, limits);
        return array ? initialize_word_array(r.width, r.height, r.depth, bpe, r.tile_mode, limits)
                     : initialize(r.width, r.height, bpe, r.tile_mode, limits);
    }
    // One level of a mip tail, somewhere inside a 64 KiB block that other levels share.
    bool initialize_tail(const prosper::gpu::ShaderResource& r, uint32_t bpe,
                         const VkPhysicalDeviceLimits& limits) {
        *this = {};
        std::array<uint32_t, 16> equation{};
        uint32_t bw = 0, bh = 0;
        const bool packed = bpe == 1 || bpe == 2;
        if (!r.width || !r.height ||
            !(packed ? prosper::gpu::tile64_packed_equation(r.tile_mode, bpe, equation, bw, bh)
                     : prosper::gpu::tile64_word_equation(r.tile_mode, bpe, equation, bw, bh)) ||
            r.width > bw || r.mip_tail_x > bw - r.width || r.height > bh ||
            r.mip_tail_y > bh - r.height)
            return false;
        // Whole words only: a narrower level would need the texels next to it.
        const uint32_t texels_per_word = packed ? 4 / bpe : 1;
        if (r.width % texels_per_word || r.mip_tail_x % texels_per_word) return false;
        const uint32_t row_words = packed ? r.width / texels_per_word : r.width * (bpe / 4);
        linear_bytes = uint64_t{4} * row_words * r.height;
        tiled_bytes = 65536;
        if (limits.maxComputeWorkGroupSize[0] < 128 ||
            limits.maxComputeWorkGroupInvocations < 128 ||
            limits.maxPushConstantsSize < sizeof(words) ||
            tiled_bytes > limits.maxStorageBufferRange)
            return false;
        words[0] = r.width;
        words[1] = r.height;
        words[2] = std::countr_zero(packed ? texels_per_word : bpe / 4);
        words[3] = std::countr_zero(bw);
        words[4] = std::countr_zero(bh);
        words[5] = 1;
        std::copy(equation.begin(), equation.end(), words.begin() + 6);
        words[22] = r.mip_tail_x;
        words[23] = r.mip_tail_y;
        groups_x = (row_words + 127) / 128;
        groups_y = r.height;
        kind = packed ? prosper::gpu::RetileShaderKind::TailPacked
                      : prosper::gpu::RetileShaderKind::TailWords;
        return true;
    }
    bool writes_whole_blocks() const {
        return kind != prosper::gpu::RetileShaderKind::TailWords &&
               kind != prosper::gpu::RetileShaderKind::TailPacked;
    }
    bool initialize_volume(uint32_t width, uint32_t height, uint32_t depth,
                           uint32_t bpe, uint32_t mode, const VkPhysicalDeviceLimits& limits) {
        *this = {};
        std::array<uint32_t, 16> equation{};
        uint32_t bw = 0, bh = 0, bd = 0, bits = 0;
        const bool packed = bpe < 4;
        if (!width || !height || !depth) return false;
        if (packed
                ? !prosper::gpu::tile_volume_packed_equation(mode, bpe, equation, bw, bh, bd,
                                                             bits) ||
                      width % (4 / bpe)
                : !prosper::gpu::tile_volume_word_equation(mode, bpe, equation, bw, bh, bd, bits))
            return false;
        return initialize_blocks(width, height, depth, bpe, equation, {bw, bh, bd, bits}, packed,
                                 limits);
    }
    bool initialize_standard_plane(uint32_t width, uint32_t height, uint32_t layers, uint32_t bpe,
                                   uint32_t mode, const VkPhysicalDeviceLimits& limits) {
        *this = {};
        std::array<uint32_t, 16> equation{};
        uint32_t bw = 0, bh = 0, bits = 0;
        if (!width || !height || !layers ||
            !prosper::gpu::tile_plane_standard_equation(mode, bpe, equation, bw, bh, bits))
            return false;
        const bool packed = bpe < 4;   // the kernel stores whole words of horizontal neighbours
        if (packed && width % (4 / bpe)) return false;
        return initialize_blocks(width, height, layers, bpe, equation, {bw, bh, 1, bits}, packed,
                                 limits);
    }
    // The layers of an array of whole words: slices one texel deep, each tiled as a plane.
    bool initialize_word_array(uint32_t width, uint32_t height, uint32_t layers, uint32_t bpe,
                               uint32_t mode, const VkPhysicalDeviceLimits& limits) {
        *this = {};
        std::array<uint32_t, 16> equation{};
        uint32_t bw = 0, bh = 0;
        if (!width || !height || !layers ||
            !prosper::gpu::tile64_word_equation(mode, bpe, equation, bw, bh))
            return false;
        for (uint32_t& bit : equation) {   // x and y are 16 bits each there, 8 bits here
            if (bit & 0xff00ff00u) return false;
            bit = (bit & 0xffu) | (bit >> 8);
        }
        return initialize_blocks(width, height, layers, bpe, equation, {bw, bh, 1, 16}, false,
                                 limits);
    }

private:
    struct Block {
        uint32_t width, height, depth, bits;
    };
    bool initialize_blocks(uint32_t width, uint32_t height, uint32_t depth, uint32_t bpe,
                           const std::array<uint32_t, 16>& equation, const Block& block,
                           bool packed, const VkPhysicalDeviceLimits& limits) {
        const auto [bw, bh, bd, bits] = block;
        if (!std::has_single_bit(bw) || !std::has_single_bit(bh) || !std::has_single_bit(bd))
            return false;
        const uint64_t row_words = uint64_t(width) * bpe / 4;
        const uint64_t bx = (uint64_t(width) + bw - 1) / bw;
        const uint64_t by = (uint64_t(height) + bh - 1) / bh;
        const uint64_t bz = (uint64_t(depth) + bd - 1) / bd;
        const uint64_t block_bytes = uint64_t{1} << bits;
        if (row_words > UINT32_MAX / uint64_t(height) ||
            row_words * height > UINT32_MAX / uint64_t(depth) ||
            bx > UINT32_MAX / block_bytes / by ||
            bx * by > UINT32_MAX / block_bytes / bz) return false;
        linear_bytes = row_words * height * depth * 4;
        tiled_bytes = bx * by * bz * block_bytes;
        const uint64_t gx = (bx * bw * bpe / 4 + 127) / 128;
        const uint64_t gy = by * bh, gz = bz * bd;
        if (linear_bytes > limits.maxStorageBufferRange || tiled_bytes > limits.maxStorageBufferRange ||
            limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeWorkGroupInvocations < 128 ||
            limits.maxPushConstantsSize < sizeof(words) || gx > limits.maxComputeWorkGroupCount[0] ||
            gy > limits.maxComputeWorkGroupCount[1] || gz > limits.maxComputeWorkGroupCount[2])
            return false;
        words[0] = width;
        words[1] = height;
        words[2] = std::countr_zero(packed ? 4 / bpe : bpe / 4);
        words[3] = std::countr_zero(bw); words[4] = std::countr_zero(bh); words[5] = uint32_t(bx);
        std::copy(equation.begin(), equation.end(), words.begin() + 6);
        words[22] = depth; words[23] = std::countr_zero(bd); words[24] = uint32_t(by);
        words[25] = bits - 2; // Word offset of a whole block.
        groups_x = uint32_t(gx); groups_y = uint32_t(gy); groups_z = uint32_t(gz);
        kind = packed ? prosper::gpu::RetileShaderKind::PackedVolume3D
                      : prosper::gpu::RetileShaderKind::Volume3D;
        return true;
    }
};

// Context-owned pipeline. Per-dispatch buffers and descriptors remain owned by
// BoundImage until completion; this helper never submits or waits independently.
struct GpuRetilePipeline {
    VkDevice device = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptors = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    prosper::gpu::RetileImageSource image_source = prosper::gpu::RetileImageSource::LinearBuffer;
    bool compare_result = false;
    bool attempted = false;
    bool detile = false;   // set before initialize: tiled words to row-major ones
    VkResult setup_result = VK_ERROR_INITIALIZATION_FAILED;
    void destroy() {
        if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
        if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
        if (descriptors) vkDestroyDescriptorSetLayout(device, descriptors, nullptr);
        pipeline = VK_NULL_HANDLE; layout = VK_NULL_HANDLE; descriptors = VK_NULL_HANDLE;
    }
    VkResult initialize(VkDevice dev, VkPipelineCache cache,
                        prosper::gpu::RetileShaderKind kind = prosper::gpu::RetileShaderKind::Words2D,
                        prosper::gpu::RetileImageSource source_kind = prosper::gpu::RetileImageSource::LinearBuffer,
                        bool image_arrayed = false, VkPhysicalDevice physical = VK_NULL_HANDLE,
                        bool compare = false) {
        if (attempted) return setup_result;
        attempted = true; device = dev; image_source = source_kind; compare_result = compare;
        const bool from_image = image_source != prosper::gpu::RetileImageSource::LinearBuffer;
        if (from_image) {
            if (!physical || kind != prosper::gpu::RetileShaderKind::Words2D)
                return setup_result = VK_ERROR_FORMAT_NOT_SUPPORTED;
            VkFormatProperties format{};
            vkGetPhysicalDeviceFormatProperties(physical,
                source_kind == prosper::gpu::RetileImageSource::Rgba8Uint
                    ? VK_FORMAT_R8G8B8A8_UINT : VK_FORMAT_R32_UINT, &format);
            if (!(format.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT))
                return setup_result = VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        VkDescriptorSetLayoutBinding bindings[]{
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        if (!from_image && compare_result) { bindings[2] = bindings[3]; bindings[3] = bindings[4]; }
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dci.bindingCount = 2 + unsigned(from_image) + 2 * unsigned(compare_result); dci.pBindings = bindings;
        setup_result = vkCreateDescriptorSetLayout(device, &dci, nullptr, &descriptors);
        if (setup_result != VK_SUCCESS) return setup_result;
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 26 * sizeof(uint32_t)};
        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lci.setLayoutCount = 1; lci.pSetLayouts = &descriptors;
        lci.pushConstantRangeCount = 1; lci.pPushConstantRanges = &push;
        setup_result = vkCreatePipelineLayout(device, &lci, nullptr, &layout);
        if (setup_result != VK_SUCCESS) { destroy(); return setup_result; }
        const auto words = detile ? prosper::gpu::build_compute_detile_words(kind)
                                  : prosper::gpu::build_compute_retile_words(
                                        kind, source_kind, image_arrayed, compare_result);
        VkShaderModuleCreateInfo sci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sci.codeSize = words.size() * sizeof(uint32_t); sci.pCode = words.data();
        VkShaderModule shader = VK_NULL_HANDLE;
        setup_result = vkCreateShaderModule(device, &sci, nullptr, &shader);
        if (setup_result == VK_SUCCESS)   // #3578
            prosper::gpu::vk_name_object(device, VK_OBJECT_TYPE_SHADER_MODULE, (uint64_t)shader,
                                         "prosper gpu_retile");
        if (setup_result != VK_SUCCESS) { destroy(); return setup_result; }
        VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pci.stage.module = shader; pci.stage.pName = "main"; pci.layout = layout;
        setup_result = vkCreateComputePipelines(device, cache, 1, &pci, nullptr, &pipeline);
        vkDestroyShaderModule(device, shader, nullptr);
        if (setup_result != VK_SUCCESS) destroy();
        return setup_result;
    }
    VkResult bind(VkBuffer source, VkBuffer output, const GpuRetileParameters& p,
                  VkDescriptorPool& pool, VkDescriptorSet& set,
                  VkImageView image_view = VK_NULL_HANDLE, VkBuffer baseline = VK_NULL_HANDLE,
                  VkBuffer flag = VK_NULL_HANDLE, VkDeviceSize flag_offset = 0,
                  VkDeviceSize output_offset = 0, VkDeviceSize source_offset = 0) const {
        const bool from_image = image_source != prosper::gpu::RetileImageSource::LinearBuffer;
        if (from_image && (!image_view || p.kind != prosper::gpu::RetileShaderKind::Words2D || p.words[2]))
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        if (compare_result && (!baseline || !flag)) return VK_ERROR_INITIALIZATION_FAILED;
        if (compare_result) {
            const auto injected = gpu_retile_compare_bind_failure_for_test().exchange(VK_SUCCESS);
            if (injected != VK_SUCCESS) return injected;
        }
        const auto injected = gpu_retile_bind_failure_for_test().exchange(VK_SUCCESS);
        if (injected != VK_SUCCESS) return injected;
        // The caller gives it back to the cache.
        pool = prosper::gpu::descriptor_pool_cache().acquire(
            device, prosper::gpu::DescriptorPoolCache::rounded(1, 4, 0, 1));
        if (!pool) return VK_ERROR_OUT_OF_POOL_MEMORY;
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &descriptors;
        const VkResult result = vkAllocateDescriptorSets(device, &ai, &set);
        if (result != VK_SUCCESS) return result; // caller releases the partial binding
        const VkDescriptorBufferInfo infos[]{{source, source_offset, p.linear_bytes},
                                             {output, output_offset, p.tiled_bytes},
                                             {baseline, 0, p.linear_bytes},
                                             {flag, flag_offset, sizeof(uint32_t)}};
        VkWriteDescriptorSet writes[5]{};
        const uint32_t buffers = compare_result ? 4 : 2;
        for (uint32_t i = 0; i < buffers; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set; writes[i].dstBinding = i < 2 ? i : i + 1;
            writes[i].descriptorCount = 1; writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        const VkDescriptorImageInfo image_info{VK_NULL_HANDLE, image_view, VK_IMAGE_LAYOUT_GENERAL};
        if (from_image) {
            writes[buffers].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[buffers].dstSet = set; writes[buffers].dstBinding = 2;
            writes[buffers].descriptorCount = 1; writes[buffers].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[buffers].pImageInfo = &image_info;
        }
        vkUpdateDescriptorSets(device, buffers + unsigned(from_image), writes, 0, nullptr);
        return VK_SUCCESS;
    }
    void record(VkCommandBuffer command, VkBuffer source, VkBuffer output, VkDescriptorSet set,
                const GpuRetileParameters& p, VkImage image = VK_NULL_HANDLE,
                VkBuffer baseline = VK_NULL_HANDLE, VkBuffer flag = VK_NULL_HANDLE,
                VkDeviceSize flag_offset = 0, const RetileDeviceBuffer& device_output = {},
                bool source_on_host = true) const {
        // The shader's own target; `set` must bind the same buffer.
        const VkBuffer written = device_output.buffer ? device_output.buffer : output;
        const bool from_image = image_source != prosper::gpu::RetileImageSource::LinearBuffer;
        if (compare_result) {
            VkBufferMemoryBarrier before[2]{};
            for (auto& barrier : before) {
                barrier = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                        VK_ACCESS_SHADER_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            }
            before[0].buffer = baseline; before[0].size = p.linear_bytes;
            before[1].buffer = flag; before[1].offset = flag_offset; before[1].size = sizeof(uint32_t);
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 0, nullptr, 2, before, 0, nullptr);
        }
        // A pooled allocation can have a previous device writer under a different
        // buffer handle. Every word of a whole block, including padding, is shader-written.
        if (gpu_retile_poison_output_for_test().load(std::memory_order_relaxed) &&
            p.writes_whole_blocks()) {
            // Dirty padding makes a missing shader store fail even on fresh memory.
            record_recycled_output_barrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdFillBuffer(command, written, 0, p.tiled_bytes, 0xa5a5a5a5u);
        }
        record_recycled_output_barrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                       VK_ACCESS_SHADER_WRITE_BIT);
        if (from_image) {
            VkImageMemoryBarrier before{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            before.srcQueueFamilyIndex = before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            before.image = image; before.oldLayout = before.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            before.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            before.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            before.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &before);
        } else {
            VkBufferMemoryBarrier before{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            before.srcQueueFamilyIndex = before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            before.size = VK_WHOLE_SIZE; before.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            before.buffer = source; before.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &before, 0, nullptr);
        }
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(command, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p.words), p.words.data());
        vkCmdDispatch(command, p.groups_x, p.groups_y, p.groups_z);
        if (compare_result) {
            gpu_retile_compare_recordings().fetch_add(1, std::memory_order_relaxed);
            prosper::gpu::record_host_read_barrier(command, baseline,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
            prosper::gpu::record_host_read_barrier(command, flag,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        }
        gpu_retile_recordings().fetch_add(1, std::memory_order_relaxed);
        if (from_image) gpu_direct_retile_recordings().fetch_add(1, std::memory_order_relaxed);
        if (from_image && source_on_host) {
            // Linear output is now shader-produced, including any allocation later adopted as
            // a comparison baseline or recycled and read through another buffer handle.
            prosper::gpu::record_host_read_barrier(command, source,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        }
        // The host reads the entire tiled output, even if exact-result comparison later skips
        // this mapping.
        if (written != output) {
            device_output.record_copy_to(command, output, p.tiled_bytes);
            gpu_retile_device_output_copies().fetch_add(1, std::memory_order_relaxed);
        } else
            prosper::gpu::record_host_read_barrier(
                command, output, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }
};
} // namespace prosper::frontend
