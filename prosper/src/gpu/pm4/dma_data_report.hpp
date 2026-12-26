#pragma once
// What the log says about a DMA_DATA packet that was not executed. A dropped copy leaves whatever the
// destination held: a moved texture then shows another texture's texels.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/pm4/pm4_decode.hpp"

#include <bit>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace prosper::gpu {

inline const char* dma_data_refusal(const Pm4Command& c, bool address_source,
                                    bool destination_writable) {
    if (!c.dd_bytes) return "no bytes";
    if (address_source && !guest_readable(c.dd_src, c.dd_bytes)) return "source not readable";
    if (!destination_writable) return "destination neither writable nor direct memory";
    return "form not supported";
}

// The first 24 in full, then the running total each time it doubles.
// `reason`: null to name the end that failed.
inline void report_dropped_dma_data(const Pm4Command& c, const char* reason, bool address_source,
                                    bool destination_writable) {
    static std::mutex mutex;
    static uint64_t packets = 0, bytes = 0;
    const std::lock_guard lock(mutex);
    ++packets;
    bytes += c.dd_bytes;
    if (packets <= 24)
        std::fprintf(stderr,
                     "[agc] DMA_DATA not executed (%s): dst=0x%llx src=0x%llx bytes=%u sels=0x%x\n",
                     reason ? reason : dma_data_refusal(c, address_source, destination_writable),
                     static_cast<unsigned long long>(c.dd_dst),
                     static_cast<unsigned long long>(c.dd_src), c.dd_bytes, c.dd_sels);
    else if (std::has_single_bit(packets))
        std::fprintf(stderr, "[agc] DMA_DATA not executed: %llu packets, %llu KiB so far\n",
                     static_cast<unsigned long long>(packets),
                     static_cast<unsigned long long>(bytes >> 10));
}

}   // namespace prosper::gpu
