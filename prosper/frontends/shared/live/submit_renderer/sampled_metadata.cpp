#include "shared/live/submit_renderer/sampled_metadata.hpp"

#include "gpu/texture/tile.hpp"
#include "shared/live/submit_renderer/image_resources.hpp"

#include <utility>

namespace prosper::frontend::submit_renderer {

SampledMetadataCodes::Code SampledMetadataCodes::at(const prosper::gpu::ShaderResource& image,
                                                    uint64_t bytes, uint64_t span,
                                                    uint64_t write_epoch) {
    if (!bytes) return {};
    const bool next_span = std::exchange(span_, span) != span;
    const bool renderer_wrote = std::exchange(write_epoch_, write_epoch) != write_epoch;
    if (next_span || renderer_wrote) known_.clear();
    const bool in_guest_memory = !image.dcc_metadata_host_data;
    if (const auto known = known_.find(image.metadata_addr);
        in_guest_memory && known != known_.end() && known->second.bytes == bytes) {
        if (prosper::gpu::guest_gpu_writes_since(known->second.snapshot, image.metadata_addr,
                                                 bytes) ==
            prosper::gpu::GuestGpuWriteQuery::Unchanged) {
            known->second.snapshot = prosper::gpu::guest_gpu_write_snapshot();
            return known->second.code;
        }
    }
    // Before the read: a write during it must be seen by the next question.
    const auto snapshot = prosper::gpu::guest_gpu_write_snapshot();
    thread_local std::vector<uint8_t> plane;
    plane.resize(static_cast<size_t>(bytes));
    Code code;
    code.bytes_read = copy_shader_dcc_metadata(image, plane.data(), plane.size());
    code.complete = code.bytes_read == plane.size();
    if (code.complete && prosper::gpu::every_byte_is(plane.data(), plane.size(), plane[0]))
        code.everywhere = plane[0];
    if (in_guest_memory) {
        Known& known = known_[image.metadata_addr] = {bytes, snapshot, code};
        known.code.bytes_read = 0;
    }
    return code;
}

}   // namespace prosper::frontend::submit_renderer
