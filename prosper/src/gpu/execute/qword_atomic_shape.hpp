// The one buffer shape that a 64-bit atomic is translated for: linear records of eight bytes.
#pragma once

#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <array>
#include <cstdint>

namespace prosper::gpu {

// A qword atomic with neither index nor address offset reaches one qword of record 0. Its V# is
// rewritten to be that qword, so that the record rules below hold for it too.
void bind_constant_qword(const Rdna2Inst& in, std::array<uint32_t, 4>& descriptor_words);

// The number of records that bounds the index, or 0 when the instruction or V# is of another shape.
uint32_t exact_atomic_x2_record_count(const Rdna2Inst& in,
                                      const DecodedBufferDescriptor& descriptor,
                                      const uint32_t descriptor_words[4]);

}   // namespace prosper::gpu
