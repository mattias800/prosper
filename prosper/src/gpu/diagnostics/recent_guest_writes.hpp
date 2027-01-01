#pragma once
// The guest-memory writes prosper made most recently, for two questions: a descriptor table holds
// garbage -- did prosper write over it, or did the guest reuse the memory? And of two ranges, which
// one did prosper write last? Always on: a write costs
// one slot of a fixed ring, and the ring is only searched on a rare path.
#include <cstdint>
#include <string>

namespace prosper::gpu {

// `origin` must outlive the process (a literal). `preserving`: the bytes did not change.
void note_recent_guest_write(uint64_t addr, uint64_t size, const char* origin, bool preserving);

// The place in that order of the newest remembered write that touched [addr, addr + size) and came
// after the place `after`; zero: none. `changed`: leave out those that changed no byte. Costs a look
// at each write since the one it finds.
uint64_t recent_guest_write_serial(uint64_t addr, uint64_t size, uint64_t after = 0,
                                   bool changed = false);
// The place of the newest write there is.
uint64_t latest_guest_write_serial();

// "prosper last wrote here 12.3 ms ago: dma-data 0x... +4096", or that none of the writes still
// remembered touched [addr, addr + size), with how far back they reach.
std::string describe_recent_guest_write(uint64_t addr, uint64_t size);

}   // namespace prosper::gpu
