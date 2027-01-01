// known_fills.hpp -- guest memory that the GPU is filling with one 32-bit value. Whoever needs the value
// can have it at once; for any other pending write they wait. Renderers ask for the compression
// metadata of every surface they use, and games clear that metadata on the GPU just before.
#pragma once
#include <cstdint>
#include <optional>

namespace prosper::gpu {

// A submitted write of `word` to all of [addr, addr + bytes), noted after the write was announced
// (notify_guest_gpu_write). Any later announced write ends it.
void note_known_fill(uint64_t addr, uint64_t bytes, uint32_t word);

// The value, when the newest pending write to all of [addr, addr + bytes) is such a fill.
std::optional<uint32_t> known_fill(uint64_t addr, uint64_t bytes);

// The bytes of [addr, addr + bytes) after everything submitted so far: guest memory, or a stand-in
// with the same content while the GPU still fills it. Waits when neither will do. Null: unreadable.
// Only to read, and not to keep for longer than one draw or dispatch is prepared.
const uint8_t* guest_bytes_after_gpu(uint64_t addr, uint64_t bytes);

}   // namespace prosper::gpu
