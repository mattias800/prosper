// Says that a dispatch was declined for a mip chain which its binding cannot hold.
#pragma once
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>

namespace prosper::frontend {
// Once for each power of two, as the dispatch comes back every frame.
inline void note_declined_mip_chain(uint32_t binding, uint64_t address, uint32_t levels) {
    static std::atomic<uint64_t> declines{0};
    const uint64_t occurrence = declines.fetch_add(1, std::memory_order_relaxed) + 1u;
    if (!std::has_single_bit(occurrence)) return;
    std::fprintf(stderr,
                 "[compute-mip-chain] declined binding=%u addr=0x%llx levels=%u (occurrence %llu; "
                 "this dispatch is dropped every frame)\n",
                 binding, static_cast<unsigned long long>(address), levels,
                 static_cast<unsigned long long>(occurrence));
}
}   // namespace prosper::frontend
