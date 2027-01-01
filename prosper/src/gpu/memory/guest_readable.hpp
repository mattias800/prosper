// guest_readable.hpp -- may prosper read these bytes of guest memory, and what the GPU wrote there.
#pragma once
#include <cstdint>
#include <source_location>

namespace prosper::gpu {

// The bytes are mapped, and every dispatch that stores there has finished: this WAITS for the GPU. The
// run ends with the places that waited ([guest-reads]), which is why it wants to know its caller.
bool guest_readable(uint64_t address, uint32_t bytes,
                    std::source_location reader = std::source_location::current());

// The same as a plain function, to be passed as a callback.
inline bool guest_bytes_readable(uint64_t address, uint32_t bytes) {
    return guest_readable(address, bytes);
}

// Only whether they are mapped, for a caller that does not read the bytes, or not yet. During a submit
// the mappings found are remembered until it ends. Outside one, every call asks the operating system, so
// no guest pointer can fault prosper.
bool guest_mapped_readable(uint64_t address, uint32_t bytes);

}   // namespace prosper::gpu
