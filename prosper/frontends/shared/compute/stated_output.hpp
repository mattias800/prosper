#pragma once

#include "gpu/state/guest_depth_plane.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace prosper::frontend {

// One storage buffer of a dispatch, as its shader uses it.
struct BufferAccess {
    uint64_t address = 0, bytes = 0;
    bool reads = false, writes = false;   // an atomic is both
};

// The dispatch says what `output` holds from now on: it writes there and has looked neither at what
// was there before nor at any image. That is how a depth surface is cleared through its metadata
// (HTILE), and it stays a clear when the bytes come out as they were: prosper never writes rendered
// metadata back, so a plane that is cleared every frame is cleared to what it holds.
//
// A program that updates metadata reads it first. Grand Theft Auto V does that between drawing its
// depth and sampling it, and unchanged bytes then mean an unchanged surface. A program that builds
// metadata from a depth image is not a clear either, hence no images.
inline bool states_output_anew(std::span<const BufferAccess> buffers, size_t output,
                               bool uses_images) {
    const BufferAccess& out = buffers[output];
    if (!out.writes || !out.address || uses_images) return false;
    for (const BufferAccess& other : buffers)
        if (other.reads && other.address &&
            prosper::gpu::guest_write_may_alias_plane(out.address, out.bytes, other.address,
                                                      other.bytes))
            return false;
    return true;
}

// The words a dispatch stated name cleared tiles only. The low four bits of an HTILE word are its ZMASK:
// 0 for a cleared tile, 15 for one whose depth is in the plane, which is the opposite of a clear.
inline bool states_cleared_tiles(const void* bytes, size_t size) {
    const auto* from = static_cast<const uint8_t*>(bytes);
    for (; size >= sizeof(uint64_t); from += sizeof(uint64_t), size -= sizeof(uint64_t)) {
        uint64_t words = 0;
        std::memcpy(&words, from, sizeof words);
        if (words & 0x0000000f'0000000full) return false;
    }
    uint32_t last = 0;
    if (size >= sizeof last) std::memcpy(&last, from, sizeof last);
    return !(last & 0xfu);
}

}   // namespace prosper::frontend
