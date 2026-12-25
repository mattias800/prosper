#pragma once

// An image one dispatch stored and a later one samples is copied between the two on the GPU. This
// names the outcome of looking for such an image, and says so when the consumer had to load guest
// memory instead: `[host-images] ... reason=handoff:...` and `[image-handoff]`.
#include "gpu/resources/shader_resources.hpp"
#include "shared/compute/compute_image_borrow_census.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_set>

namespace prosper::frontend {

enum class ComputeTransferBorrowResult : uint8_t {
    NotAttempted,
    Hit,
    NoCache,
    InvalidCache,
    AuthorityChanged,
    MetadataUnproven,
};

inline const char* compute_transfer_borrow_result_name(ComputeTransferBorrowResult result) {
    switch (result) {
        case ComputeTransferBorrowResult::NotAttempted: return "not-attempted";
        case ComputeTransferBorrowResult::Hit: return "hit";
        case ComputeTransferBorrowResult::NoCache: return "no-cache";
        case ComputeTransferBorrowResult::InvalidCache: return "invalid-cache";
        case ComputeTransferBorrowResult::AuthorityChanged: return "authority-changed";
        case ComputeTransferBorrowResult::MetadataUnproven: return "metadata-unproven";
    }
    return "unknown";
}

// The reason column of the [host-images] report.
inline const char* image_handoff_refusal(ComputeTransferBorrowResult result) {
    switch (result) {
        case ComputeTransferBorrowResult::InvalidCache: return "handoff:result-not-published";
        case ComputeTransferBorrowResult::AuthorityChanged: return "handoff:written-since";
        case ComputeTransferBorrowResult::MetadataUnproven: return "handoff:compression-unproven";
        default: return "changed-in-guest-memory";   // nothing on the GPU to hand over
    }
}

inline const char* image_handoff_refusal(uint32_t mip_levels, bool view, bool format) {
    return mip_levels != 1u ? "handoff:mip-chain"
           : !view          ? "handoff:dimension-or-format"
           : !format        ? "handoff:format"
                            : "handoff:off";
}

// Once per image: one is held for this address, under a key that differs in these fields.
inline void report_image_handoff_near_miss(uint64_t gpu_addr, uint32_t width, uint32_t height,
                                           const ComputeImageBorrowObservation& seen) {
    static std::unordered_set<uint64_t> reported;
    if (!seen.no_entry_same_addr || reported.size() >= 32 || !reported.insert(gpu_addr).second)
        return;
    std::string fields;
    for (uint32_t i = 0; i < 32; ++i)
        if (seen.no_entry_field_diff_mask & (1u << i))
            fields.append(" ").append(
                compute_image_key_field_name(static_cast<ComputeImageKeyField>(i)));
    std::fprintf(stderr,
                 "[image-handoff] 0x%llx %ux%u: the GPU image held for it differs in%s; the "
                 "consumer loads it from guest memory\n",
                 static_cast<unsigned long long>(gpu_addr), width, height, fields.c_str());
}

// Once per program and image: the program stores raw integers where the format has a typed image. Such
// an image is unpacked to 16 bytes per texel and packed again on the CPU, every dispatch.
inline void report_raw_storage_image(uint64_t code_addr, uint32_t wave_size,
                                     const prosper::gpu::ShaderResource& r,
                                     const prosper::gpu::SpirvDescriptorBinding& declared,
                                     bool has_typed_format, uint32_t supported_formats) {
    static std::unordered_set<uint64_t> reported;
    if (!has_typed_format || uint64_t{r.width} * r.height * r.depth < 65536 ||
        reported.size() >= 32 || !reported.insert(code_addr ^ (r.gpu_addr << 1)).second)
        return;
    std::fprintf(stderr,
                 "[raw-storage] cs=0x%llx w%u binding=%u 0x%llx %ux%ux%u dim=%u fmt=%u/%u srgb=%d "
                 "swizzle=%u%u%u%u: declared dim=%u arrayed=%d ms=%d depth=%d float=%u format=%u; "
                 "typed formats 0x%x\n",
                 static_cast<unsigned long long>(code_addr), wave_size, r.binding,
                 static_cast<unsigned long long>(r.gpu_addr), r.width, r.height, r.depth, r.img_dim,
                 static_cast<unsigned>(r.format), r.num_components, static_cast<int>(r.srgb),
                 r.swizzle[0], r.swizzle[1], r.swizzle[2], r.swizzle[3], declared.image_dim,
                 static_cast<int>(declared.image_arrayed),
                 static_cast<int>(declared.image_multisampled), static_cast<int>(declared.image_depth),
                 static_cast<unsigned>(declared.storage_float), declared.storage_image_format,
                 supported_formats);
}

}   // namespace prosper::frontend
