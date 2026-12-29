#pragma once
// A guest reserves the address range of a growable buffer once, maps pages as the buffer fills, and
// describes the whole range to its shaders. Nothing is behind the rest: a console reads zero there and
// drops stores, which is what a shorter Vulkan range does (robustBufferAccess).
#include "gpu/execute/oversize_buffer_window.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>

extern "C" bool prosper_renderer_guest_range_is_unmapped(uint64_t addr, uint64_t bytes);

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
    // The dwords that scalar loads may read are those of the buffer, and are checked against its size.
    if (buffer.scalar_buffer_dword_count)
        buffer.scalar_buffer_dword_count = buffer.size / sizeof(uint32_t);
    return true;
}

// A buffer where the guest has mapped nothing (RE Engine describes its light probes before it has any)
// is one of no records: every read gives zero and every store is dropped. Binds `zeros` in its place.
// CONFIDENCE: HIGH -- the console's GPU faults on such an address, so a program that runs there goes
// around every access. MED -- that it is the guest's doing and not a mapping prosper lost: hence the line.
inline bool bind_unmapped_buffer_as_empty(prosper::gpu::ShaderResource& buffer,
                                          std::array<uint32_t, 4>& zeros) {
    using prosper::gpu::ResourceClass;
    if ((buffer.cls != ResourceClass::ConstantBuffer &&
         buffer.cls != ResourceClass::VertexBuffer) ||
        !prosper_renderer_guest_range_is_unmapped(buffer.gpu_addr, buffer.size))
        return false;
    static std::mutex mutex;
    static std::array<uint64_t, 16> reported{};
    static size_t count = 0;
    {
        const std::scoped_lock lock(mutex);
        if (count < reported.size() && std::find(reported.begin(), reported.begin() + count,
                                                 buffer.gpu_addr) == reported.begin() + count) {
            reported[count++] = buffer.gpu_addr;
            std::fprintf(
                stderr,
                "[unmapped-buffer] a dispatch has the buffer at 0x%llx (%u bytes), where the "
                "guest has mapped nothing: it is bound as an empty one\n",
                static_cast<unsigned long long>(buffer.gpu_addr), buffer.size);
        }
    }
    buffer.gpu_addr = 0;
    buffer.size = sizeof(uint32_t);
    buffer.scalar_buffer_dword_count = 0;
    buffer.host_data = reinterpret_cast<uint8_t*>(zeros.data());
    buffer.host_data_size = zeros.size() * sizeof(uint32_t);
    buffer.host_data_prefix_bytes = 0;
    return true;
}

}   // namespace prosper::frontend
