#pragma once
// A sampled 2D array whose layers were stored one at a time. Each store saw a one-layer image at the
// layer's own address, so no kept image matches the array, yet its layers may all be on the GPU.
// One layer comes from the kept image that stored it; any other must still hold what the array image
// was last filled with. When a layer is neither, the whole array is read from guest memory as before.
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "host/memory/guest_write_watch.hpp"
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace prosper::frontend {
struct ImageLayers {
    uint32_t count = 0;
    uint64_t stride = 0;
};

// The layers of `r` when each is a whole one-layer image of its own in guest memory.
inline std::optional<ImageLayers> separate_image_layers(const prosper::gpu::ShaderResource& r,
                                                        uint64_t guest_bytes) {
    if (r.img_dim != 5 || r.depth < 2 || r.host_data || r.depth_compare || r.compression_enabled ||
        r.in_mip_tail || r.layer_mip_offset_bytes)
        return std::nullopt;
    const uint64_t stride = r.layer_stride_bytes ? r.layer_stride_bytes : guest_bytes / r.depth;
    if (!stride || stride > guest_bytes || guest_bytes > stride * r.depth) return std::nullopt;
    return ImageLayers{r.depth, stride};
}

// True when the image stored under `key` is one layer of `r`, at `address`.
template <class Key>
bool stores_layer_of(const Key& key, const prosper::gpu::ShaderResource& r, uint64_t address,
                     uint32_t native_format) {
    return key.storage && key.gpu_addr == address && !key.host_data &&
           (key.img_dim == 1 || key.img_dim == 5) && key.depth == 1 && key.mip_levels == 1 &&
           key.width == r.width && key.height == r.height && key.tile_mode == r.tile_mode &&
           key.format == static_cast<uint32_t>(r.format) &&
           key.components == (r.num_components ? r.num_components : 1u) &&
           key.linear_row_pitch == r.linear_row_pitch_bytes && key.srgb == r.srgb &&
           !key.in_mip_tail && !key.depth_compare && key.vk_format == native_format;
}

// The images of `cache`, which a key finds, that store a layer of `r`, with the number of that layer.
// There are thousands of images and tens of layers, so the images are gone through once.
template <class Cache>
auto images_that_store_layers(const Cache& cache, const prosper::gpu::ShaderResource& r,
                              const ImageLayers& layers, uint32_t native_format) {
    std::vector<std::pair<uint32_t, const typename Cache::key_type*>> found;
    for (const auto& [key, unused] : cache) {
        const uint64_t offset = key.gpu_addr - r.gpu_addr;   // a lower address wraps round
        if (!layers.stride || offset % layers.stride || offset / layers.stride >= layers.count)
            continue;
        if (stores_layer_of(key, r, key.gpu_addr, native_format))
            found.emplace_back(static_cast<uint32_t>(offset / layers.stride), &key);
    }
    return found;
}

// The same for one level of `r`'s mip chain. Levels of the packed tail share an address and differ in
// their place inside.
template <class Key>
bool stores_level_of(const Key& key, const prosper::gpu::ShaderResource& r,
                     const prosper::gpu::MipChainLevel& level, uint64_t address,
                     uint32_t native_format) {
    return key.storage && key.gpu_addr == address && !key.host_data &&
           (key.img_dim == 1 || key.img_dim == 5) && key.depth == 1 && key.mip_levels == 1 &&
           key.width == level.width && key.height == level.height && key.tile_mode == r.tile_mode &&
           key.format == static_cast<uint32_t>(r.format) &&
           key.components == (r.num_components ? r.num_components : 1u) && key.srgb == r.srgb &&
           key.in_mip_tail == level.in_tail &&
           (!level.in_tail || (key.mip_tail_x == level.tail_x && key.mip_tail_y == level.tail_y)) &&
           !key.depth_compare && key.vk_format == native_format;
}

// Once per array: why its layers were read from guest memory. `layers` has one word per layer.
inline void report_layers_from_guest_memory(const prosper::gpu::ShaderResource& r,
                                            const std::string& layers) {
    static std::unordered_set<uint64_t> reported;
    if (reported.size() >= 32 || !reported.insert(r.gpu_addr).second) return;
    std::fprintf(stderr, "[image-handoff] array 0x%llx %ux%ux%u%s is read from guest memory:%s\n",
                 static_cast<unsigned long long>(r.gpu_addr), r.width, r.height, r.depth,
                 r.compression_enabled ? " compressed" : "", layers.c_str());
}

// Per layer or mip level, whether guest memory changed since the array image was last filled from it.
struct ImageLayerWatches {
    std::vector<prosper::host::GuestWriteWatch> watches;

    bool kept(uint32_t part, uint32_t parts, bool image_valid) const {
        return image_valid && watches.size() == parts && watches[part] &&
               watches[part].query() == prosper::host::GuestWriteWatchQuery::Unchanged;
    }
    // Only for a fill that follows: a rearmed watch forgets the change it saw.
    void arm(const ImageLayers& layers, uint64_t address) {
        for (uint32_t l = 0; l < layers.count; ++l)
            arm(l, layers.count, address + l * layers.stride, layers.stride);
    }
    void arm(uint32_t part, uint32_t parts, uint64_t address, uint64_t bytes) {
        watches.resize(parts);
        if (!watches[part] || !watches[part].rearm())
            watches[part] = prosper::host::GuestWriteWatch::create(address, bytes);
    }
    void forget(uint32_t part, uint32_t parts) {
        watches.resize(parts);
        watches[part] = {};
    }
};
}   // namespace prosper::frontend
