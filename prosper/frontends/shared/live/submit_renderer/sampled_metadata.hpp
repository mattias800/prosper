#pragma once
// The compression metadata of a sampled image, and whether it is one code all over, which is what a
// draw has to know. The planes are large (Sifu copied 56 GB of them in 75 s) and the draws of a pass
// sample the same images, so the answer is remembered as long as their decoded texels would be: for one
// span of draws, until something is written there.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace prosper::frontend::submit_renderer {

class SampledMetadataCodes {
public:
    struct Code {
        bool complete = false;   // all of it could be read
        std::optional<uint8_t> everywhere;
        size_t bytes_read = 0;   // now; none when it was remembered
    };
    // `write_epoch` counts what the renderer itself put into guest memory.
    Code at(const prosper::gpu::ShaderResource& image, uint64_t bytes, uint64_t span,
            uint64_t write_epoch);

private:
    struct Known {
        uint64_t bytes = 0;
        prosper::gpu::GuestGpuWriteSnapshot snapshot;
        Code code;
    };
    std::unordered_map<uint64_t, Known> known_;   // by address
    uint64_t span_ = 0, write_epoch_ = 0;
};

}   // namespace prosper::frontend::submit_renderer
