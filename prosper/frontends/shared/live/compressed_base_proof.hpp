// Whether a compressed image's base allocation holds ordinary texels, according to its metadata, and
// the announcement for a compute read that goes ahead without that proof.
#pragma once
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/compressed_source_authority.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <unordered_map>

namespace prosper::frontend {

// A retained storage image represents the producer's plain pixels. Its base-allocation journal
// and write watch say nothing about a separate metadata allocation. Recheck the consumer's complete
// plane at each borrow; address identity or an earlier all-0xff scan cannot prove current contents.
inline bool compressed_base_proves_plain(const prosper::gpu::ShaderResource& resource) {
    using namespace prosper::gpu;
    if (!resource.compression_enabled) return true;
    // The published DCC footprint describes one base-level plane, or one per slice of a volume.
    // Do not use its all-0xff prefix to certify a selected mip, multisample or layered allocation.
    const bool volume = resource.img_dim == 2u && resource.depth != 0u;
    const bool plane = (resource.img_dim == 1u || resource.img_dim == 5u) && resource.depth == 1u;
    if (!resource.metadata_addr || resource.sample_count != 1u || (!plane && !volume) ||
        resource.declared_mip_levels != 1u || resource.mip_chain_base_level ||
        resource.mip_chain_max_level || resource.in_mip_tail || resource.layer_stride_bytes ||
        resource.layer_mip_offset_bytes)
        return false;
    const uint32_t components = resource.num_components ? resource.num_components : 1u;
    // A plane is told from HTILE by the surface the renderer retains there. A volume needs no such
    // witness, and one that only compute writes has none: depth surfaces are never 3D.
    const auto kind =
        volume
            ? CompressionMetadataKind::Dcc
            : classify_compression_metadata_kind({resource.metadata_addr, resource.gpu_addr,
                                                  resource.format, components, resource.img_dim});
    if (kind != CompressionMetadataKind::Dcc) return false;
    const uint64_t bytes = gpu_capture_dcc_metadata_footprint(resource);
    if (!bytes || bytes > SIZE_MAX || bytes > UINT32_MAX) return false;
    const uint8_t* metadata = resource.dcc_metadata_host_data;
    if (metadata) {
        // A replay-owned plane is the selected source even when truncated. Guest memory at the
        // same virtual address belongs to a different source and cannot repair this proof.
        if (resource.dcc_metadata_host_data_size < bytes) return false;
    } else {
        if (!guest_readable(resource.metadata_addr, static_cast<uint32_t>(bytes))) return false;
        metadata = reinterpret_cast<const uint8_t*>(uintptr_t(resource.metadata_addr));
    }
    const MetadataPlaneShape shape{
        .kind = kind,
        .width = resource.width,
        .height = resource.height,
        .depth = resource.depth,
        .img_dim = resource.img_dim,
        .sample_count = resource.sample_count,
        .tile_mode = resource.tile_mode,
        .format = resource.format,
        .num_components = components,
        .meta_pipe_aligned = resource.meta_pipe_aligned,
    };
    return resolve_metadata_proof(shape, metadata, static_cast<size_t>(bytes)) ==
           MetadataProof::ProvesPlain;
}

// Announces, once per image, that compute is about to read a compressed image's base bytes as plain
// texels with no proof that they are. If they are still encoded, the dispatch computes from garbage.
// The proof scans the metadata plane, so it is repeated only at power-of-two reads of an image: one
// that starts plain and is compressed later is still reported.
inline void announce_unproven_compressed_source(const prosper::gpu::ShaderResource& resource,
                                                uint64_t program) {
    if (!resource.compression_enabled) return;
    static std::mutex mutex;
    static std::unordered_map<uint64_t, uint64_t> reads;   // UINT64_MAX once announced
    static uint32_t announced = 0;
    const std::lock_guard<std::mutex> lock(mutex);
    uint64_t& count = reads[resource.gpu_addr];
    if (count == UINT64_MAX || announced >= 256) return;
    if (!std::has_single_bit(++count) || compressed_base_proves_plain(resource)) return;
    count = UINT64_MAX;
    ++announced;
    std::fprintf(
        stderr,
        "[compute] unproven compressed source 0x%llx %ux%ux%u format=%u/%u tile=%u "
        "meta=0x%llx program=0x%llx: read as plain texels; wrong pixels if still encoded\n",
        static_cast<unsigned long long>(resource.gpu_addr), resource.width, resource.height,
        resource.depth, static_cast<unsigned>(resource.format), resource.num_components,
        resource.tile_mode, static_cast<unsigned long long>(resource.metadata_addr),
        static_cast<unsigned long long>(program));
}

}   // namespace prosper::frontend
