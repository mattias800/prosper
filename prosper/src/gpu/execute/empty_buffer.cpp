#include "gpu/execute/empty_buffer.hpp"

#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/scalar_buffer_bounds.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <array>
#include <cstdint>
#include <optional>

namespace prosper::gpu {
namespace {

// The s_load of a null_pointer_use: one or two words, with no descriptor at all.
bool reads_through_null(const Rdna2Inst& load, const SrtUse& use) {
    return load.fmt == Rdna2Format::SMEM && load.opcode <= 0x1u && use.key == UINT32_MAX &&
           use.v4 == std::array<uint32_t, 4>{};
}

// What each component selects from an empty buffer must be a zero. SQ_SEL_1 yields one, and 2/3 are
// reserved.
bool selectors_read_zero(uint32_t components, uint32_t descriptor_word3) {
    for (uint32_t component = 0; component < components; ++component)
        if (const uint32_t selector = (descriptor_word3 >> (component * 3u)) & 0x7u;
            selector != 0u && selector < 4u)
            return false;
    return true;
}

}   // namespace

bool reads_zero_from_empty_buffer(const Rdna2Inst& in, uint32_t descriptor_word3) {
    return in.fmt == Rdna2Format::MUBUF && in.opcode <= 0x3u &&
           selectors_read_zero(in.opcode + 1u, descriptor_word3);
}

std::optional<ShaderResource> empty_buffer_resource(const SrtUse& use, const uint32_t* code,
                                                    size_t dwords) {
    if (!code || use.kind != 1 || !use.zero_record_raw || use.instruction_format != UINT32_MAX ||
        use.required_size != 0u || use.use_pc >= dwords)
        return std::nullopt;
    const auto descriptor = decode_buffer_descriptor(use.v4.data());
    if (descriptor.num_records != 0u || descriptor.size_bytes != 0u) return std::nullopt;
    auto instruction = rdna2_decode_one(code + use.use_pc, dwords - use.use_pc);
    instruction.pc = use.use_pc;
    if (!instruction.len_dwords || instruction.len_dwords > dwords - use.use_pc)
        return std::nullopt;
    if (instruction.fmt == Rdna2Format::MUBUF) {
        // The fold admits only accesses that an empty buffer answers: see zero_record_raw there.
        if (instruction.opcode <= 0x3u && !reads_zero_from_empty_buffer(instruction, use.v4[3]))
            return std::nullopt;
    } else if (!reads_through_null(instruction, use) &&
               !sbuffer_access_is_fully_oob(instruction, descriptor, use.scalar_oob_offset_known,
                                            use.scalar_oob_byte_offset)) {
        return std::nullopt;
    }
    // CONFIDENCE: HIGH for this existing fold/materializer contract, shared with compute.
    // A no-backing per-PC marker reaches the emitter's constant-zero path without an SRT tag.
    ShaderResource resource;
    resource.cls = ResourceClass::ConstantBuffer;
    resource.format = DataFormat::Unknown;
    resource.num_components = 0;
    resource.fetch_pc = use.use_pc;
    for (uint32_t component = 0; component < 4u; ++component)
        resource.swizzle[component] = (use.v4[3] >> (component * 3u)) & 0x7u;
    return resource;
}
} // namespace prosper::gpu
