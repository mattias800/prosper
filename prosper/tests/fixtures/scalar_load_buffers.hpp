// scalar_load_buffers.hpp -- completes a hand-written resource table with the buffers the front end
// binds for the scalar loads such a table leaves out.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace prosper::test {

// Every scalar load that produces data and has no buffer of its own gets one: 4 KiB at an address no
// other resource uses, on the next free binding.
inline void bind_remaining_scalar_loads(gpu::ShaderResourceTable& table,
                                        std::span<const uint32_t> code) {
    std::vector<gpu::Rdna2Inst> ins;
    gpu::rdna2_walk(code.data(), code.size(), ins);
    const std::vector<uint32_t> raw = gpu::rdna2_raw_data_loads(ins);
    uint32_t binding = 1u;
    for (const gpu::ShaderResource& resource : table.resources)
        binding = std::max(binding, resource.binding);
    for (const gpu::Rdna2Inst& in : ins) {
        if (in.is_end || in.fmt != gpu::Rdna2Format::SMEM || in.opcode > 0xCu) continue;
        const bool data =
            in.opcode == 0u || in.opcode >= 8u || std::binary_search(raw.begin(), raw.end(), in.pc);
        if (!data || table.by_fetch_pc(in.pc)) continue;
        gpu::ShaderResource resource;
        resource.cls = gpu::ResourceClass::ConstantBuffer;
        resource.binding = ++binding;
        resource.gpu_addr = 0x6000000000ull + uint64_t{in.pc} * 0x10000u;
        resource.size = 4096u;
        resource.stride = 4u;
        resource.fetch_pc = in.pc;
        table.resources.push_back(resource);
    }
}

}   // namespace prosper::test
