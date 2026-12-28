#include "gpu/execute/qword_atomic_shape.hpp"

namespace prosper::gpu {

static constexpr uint32_t kMubufIdxen = 1u << 13u, kMubufOffen = 1u << 12u;

void bind_constant_qword(const Rdna2Inst& in, std::array<uint32_t, 4>& v) {
    const DecodedBufferDescriptor d = decode_buffer_descriptor(v.data());
    const uint32_t offset = in.literal & 0xfffu;
    const uint64_t record = d.stride ? d.stride : d.size_bytes;
    if ((in.literal & (kMubufIdxen | kMubufOffen)) != 0u || (offset & 7u) != 0u ||
        d.num_records == 0u || offset + 8ull > record || d.base > (1ull << 48u) - 0x1000u ||
        (v[1] & 0xc0000000u) != 0u)
        return;
    const uint64_t at = d.base + offset;
    v[0] = static_cast<uint32_t>(at);
    v[1] = static_cast<uint32_t>(at >> 32u) | 8u << 16u;
    v[2] = 1;
}

// GTA V rebuilds the same linear qword-atomic V# shape with dispatch-sized record counts (the routed
// scene exercises 25, 2, 3, and 1). RDNA2 range-checks INDEX against NUM_RECORDS and OFFSET against
// STRIDE, so the exact concrete count can be compiled as the all-or-nothing qword bound. Keep every
// other packet/descriptor control deliberately narrow; SLC/TFE/reserved dword1 variants have
// different or invalid contracts and the decoder does not otherwise retain those bits.
uint32_t exact_atomic_x2_record_count(const Rdna2Inst& in,
                                      const DecodedBufferDescriptor& descriptor,
                                      const uint32_t descriptor_words[4]) {
    const uint32_t offset = in.literal & 0xfffu;
    const bool offen = ((in.literal >> 12u) & 1u) != 0;
    const bool idxen = ((in.literal >> 13u) & 1u) != 0;
    const bool zero_soffset = (in.src[2].kind == OperandKind::Special && in.src[2].value == 125) ||
                              (in.src[2].kind == OperandKind::InlineInt && in.src[2].value == 0);
    const bool supported_opcode = in.opcode == 0x50u || in.opcode == 0x5au;
    const bool exact =
        in.fmt == Rdna2Format::MUBUF && supported_opcode &&
        (idxen ? offset == 0u && in.src[0].kind == OperandKind::VGPR
               : descriptor.num_records == 1u) &&
        !offen && zero_soffset && !in.mubuf_dlc && !in.mubuf_lds &&
        (in.words[0] & 0x00020000u) == 0u && (in.words[1] & 0x00e00000u) == 0u &&
        descriptor.base > 0x10000u && (descriptor.base & 7u) == 0u && descriptor.stride == 8u &&
        descriptor.num_records != 0u && descriptor.num_records <= 0x02000000u &&
        descriptor.size_bytes == static_cast<uint64_t>(descriptor.num_records) * 8u &&
        (descriptor_words[1] & 0xc0000000u) == 0u &&   // no swizzled addressing
        // Exact observed upper controls: no INDEX_STRIDE/ADD_TID/RESOURCE_LEVEL/reserved bits,
        // OOB_SELECT=0, and buffer TYPE=0. The normalized ShaderResource retains none of these.
        (descriptor_words[3] & 0xfff80000u) == 0u;
    return exact ? descriptor.num_records : 0u;
}

}   // namespace prosper::gpu
