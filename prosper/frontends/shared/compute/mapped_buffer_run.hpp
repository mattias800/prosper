#pragma once
// A guest reserves the address range of a growable buffer once, maps pages as the buffer fills, and
// describes the whole range to its shaders. Nothing is behind the rest: a console reads zero there and
// drops stores, which is what a shorter Vulkan range does (robustBufferAccess).
#include "gpu/execute/oversize_buffer_window.hpp"
#include "gpu/resources/shader_resources.hpp"

namespace prosper::frontend {

// Shortens a buffer that is not mapped to its end to the mapped run at its start, in whole records.
// Leaves it alone, and so refused as unreadable, when no record is mapped or when there is a hole with
// more memory after it: the shader could read that memory.
inline bool shorten_to_mapped_run(prosper::gpu::ShaderResource& buffer) {
    using prosper::gpu::ResourceClass;
    if (buffer.cls != ResourceClass::ConstantBuffer && buffer.cls != ResourceClass::VertexBuffer)
        return false;
    uint64_t mapped = 0;
    if (!prosper::gpu::clamp_oversized_buffer_window_live(
            buffer.gpu_addr, buffer.size, buffer.stride,
            {.window = 0, .run = prosper::gpu::kLargestRawBufferBytes}, mapped))
        return false;
    buffer.size = static_cast<uint32_t>(mapped);
    return true;
}

}   // namespace prosper::frontend
