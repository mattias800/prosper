#include "gpu/execute/result_handover.hpp"

#include "diagnostics/env_submit.hpp"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "host/memory/guest_memory_topology.hpp"
#include <algorithm>
#include <tuple>

namespace prosper::gpu {
namespace {
// Not known to be apart counts as overlapping, also through another address of the same memory.
bool may_overlap(const GuestByteRange& a, const GuestByteRange& b) {
    return a.bytes && b.bytes &&
           guest_memory_topology_relation(a.base, a.bytes, b.base, b.bytes) !=
               GuestMemoryTopologyRelation::Disjoint;
}

GuestByteRange range_of(const ShaderResource& resource) {
    return {resource.gpu_addr, gpu_capture_resource_footprint(resource)};
}

// Everything the dispatch can reach is a plain guest range that its table names.
bool plain_resources(const ComputeItem& item) {
    if (!item.resources || item.indirect_args_addr ||
        item.cpu_fast_path != ComputeCpuFastPath::None || item.null_guarded_raw_store_validated ||
        item.nullable_output_raw_buffer_validated || item.gta5_cf9200_no_backing_validated ||
        item.terminator_only_program_validated)
        return false;
    return std::ranges::none_of(item.resources->resources, [](const ShaderResource& r) {
        return r.host_data || r.guest_table || r.heap_records || r.indirect_buffer_contract_tag ||
               r.indirect_pointer_relocation.proof_schema;
    });
}

bool leavable(const ShaderResource& r) {
    return r.cls == ResourceClass::StorageImage && r.gpu_addr && r.table_entries.empty() &&
           !r.in_mip_tail && !r.compression_enabled && !r.metadata_addr && r.sample_count <= 1 &&
           range_of(r).bytes >= kSmallestHandedOverImage;
}

bool same_image(const ShaderResource& a, const ShaderResource& b) {
    const auto identity = [](const ShaderResource& r) {
        return std::tie(r.cls, r.binding, r.gpu_addr, r.size, r.format, r.num_components, r.img_dim,
                        r.width, r.height, r.depth, r.sample_count, r.tile_mode,
                        r.linear_row_pitch_bytes, r.declared_mip_levels, r.mip_chain_element_width,
                        r.mip_chain_element_height, r.mip_chain_bytes_per_block,
                        r.mip_chain_max_level, r.mip_chain_base_level, r.layer_stride_bytes,
                        r.layer_mip_offset_bytes, r.srgb);
    };
    return identity(a) == identity(b) && std::ranges::equal(a.swizzle, b.swizzle);
}

// The one resource of `table` that reaches `image`, or null when there are several or none.
const ShaderResource* only_user(const ShaderResourceTable& table, const GuestByteRange& image) {
    const ShaderResource* user = nullptr;
    for (const ShaderResource& r : table.resources) {
        const bool reaches = may_overlap(range_of(r), image) ||
                             (r.metadata_addr && may_overlap({r.metadata_addr, 1}, image)) ||
                             std::ranges::any_of(r.table_entries, [&](const auto& entry) {
                                 return may_overlap({entry.gpu_addr, entry.size}, image);
                             });
        if (!reaches) continue;
        if (user) return nullptr;
        user = &r;
    }
    return user;
}
}   // namespace

bool result_handover_enabled() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): sampled per submit, so that a test can set it
    return !PROSPER_ENV_ON_PER_SUBMIT("PROSPER_WRITE_BACK_EVERY_DISPATCH");
}

bool may_leave_images(const ComputeItem& item) {
    return plain_resources(item) && std::ranges::any_of(item.resources->resources, leavable);
}

std::vector<uint64_t> images_taken_over(const ComputeItem& first, const ComputeItem& next,
                                        const std::vector<GuestByteRange>& read_early) {
    // The same module binds the same descriptor in the same way, so the backend finds the image again.
    if (!plain_resources(first) || !plain_resources(next) || first.code_addr != next.code_addr ||
        first.required_subgroup_size != next.required_subgroup_size || first.spirv != next.spirv)
        return {};
    const DispatchWrites writes = possible_dispatch_writes(*first.resources);
    for (const GuestByteRange& read : read_early)
        if (std::ranges::any_of(writes.ranges, [&](const auto& w) { return may_overlap(read, w); }))
            return {};
    std::vector<uint64_t> images;
    for (const ShaderResource& image : first.resources->resources) {
        if (!leavable(image)) continue;
        const GuestByteRange range = range_of(image);
        const ShaderResource* const taker = only_user(*next.resources, range);
        if (taker && same_image(*taker, image) && only_user(*first.resources, range) == &image)
            images.push_back(image.gpu_addr);
    }
    return images;
}

ComputeItem write_back_only(ComputeItem item) {
    item.gives = nullptr;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 0;
    item.launch.threads_x = item.launch.threads_y = item.launch.threads_z = 0;
    return item;
}
}   // namespace prosper::gpu
