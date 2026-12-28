// pointer_window.hpp -- the memory a load reads through a bare guest pointer.
//
// A V# states its size; a pointer does not. When the offset is an immediate, the load itself says
// how far it reaches. When the offset is a register, the program computes it on the GPU, and the
// guest's own bound (a loop count, an index range) is not recorded anywhere the CPU can read. Such
// a load gets a window of mapped memory from the pointer onwards.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace prosper::gpu {

struct SrtUse;

// The largest window. The builders cap a pointer's buffer at the same size.
inline constexpr uint32_t kPointerWindowBytes = 1u << 20;

// Mapped bytes at `address`, at most kPointerWindowBytes; 0 when `at_least` bytes are not mapped.
uint32_t pointer_window_bytes(uint64_t address, uint32_t at_least);

// True when the CPU cannot know every offset a scalar load uses: a register offset that has no known
// value, or one inside a loop, where the CPU sees the first pass only.
bool scalar_offset_varies(const std::vector<Rdna2Inst>& ins, const Rdna2Inst& load,
                          bool offset_known);

// The buffer of an s_load of `dwords` words through `pointer`.
std::optional<SrtUse> scalar_pointer_use(const std::vector<Rdna2Inst>& ins, const Rdna2Inst& load,
                                         uint32_t dwords, uint64_t pointer, bool offset_known);

// The use of an s_load through a null pointer, or through one read from behind a null pointer. The
// program guards such a load, so nothing it computes is seen; the load reads zero and needs no
// buffer.
SrtUse null_pointer_use(uint32_t pc);

// True for `global_load vD, vOffset, s[base:base+1]`.
bool global_load_has_scalar_base(const Rdna2Inst& in);

// The buffer of such a load. It starts at pointer + immediate, so the index is the VGPR alone.
std::optional<SrtUse> global_pointer_use(const Rdna2Inst& load, uint64_t pointer);

}   // namespace prosper::gpu
