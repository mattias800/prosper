#pragma once
// The guest-memory writes prosper made most recently, for one question: a descriptor table holds
// garbage -- did prosper write over it, or did the guest reuse the memory? Always on: a write costs
// one slot of a fixed ring, and the ring is only searched when something is reported.
#include <cstdint>
#include <string>

namespace prosper::gpu {

// `origin` must outlive the process (a literal). `preserving`: the bytes did not change.
void note_recent_guest_write(uint64_t addr, uint64_t size, const char* origin, bool preserving);

// "prosper last wrote here 12.3 ms ago: dma-data 0x... +4096", or that none of the writes still
// remembered touched [addr, addr + size), with how far back they reach.
std::string describe_recent_guest_write(uint64_t addr, uint64_t size);

}   // namespace prosper::gpu
