// renderer_cpu_copies.hpp -- which renderer images came through the CPU, and why no copy on the GPU did.
//
// Each of these waits for the GPU, reads a whole image back and copies it at least twice. The run ends
// with the costly ones ([renderer-cpu-copies]); the first of each is also logged when it happens.
#pragma once
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <chrono>
#include <cstdint>

namespace prosper::frontend {

// A dispatch stores to or samples `view` through a CPU copy of what the renderer holds there.
void note_renderer_image_cpu_copy(const prosper::gpu::ShaderResource& view,
                                  const prosper::gpu::LiveTargetSnapshot& held, uint64_t program,
                                  bool storage, const char* why_not_in_place,
                                  std::chrono::nanoseconds took);

// Names the dispatch that what happens on this thread is done for, until it ends.
class RendererCopyReader {
public:
    RendererCopyReader(uint64_t program, uint64_t view_address, const char* use);
    ~RendererCopyReader();
    RendererCopyReader(const RendererCopyReader&) = delete;
    RendererCopyReader& operator=(const RendererCopyReader&) = delete;
};

// A volume that was drawn slice by slice went to guest memory for a reader.
void note_volume_cpu_copy(uint64_t address, uint32_t width, uint32_t height, uint32_t depth,
                          uint64_t bytes, std::chrono::nanoseconds took);

}   // namespace prosper::frontend
