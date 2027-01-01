#include "gpu/diagnostics/recent_guest_writes.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>

namespace prosper::gpu {
namespace {
struct Slot {
    // Written last and cleared first, so a half-written slot is skipped instead of misread.
    std::atomic<uint64_t> serial{0};
    std::atomic<uint64_t> addr{0}, size{0};
    std::atomic<int64_t> when_ns{0};
    std::atomic<const char*> origin{nullptr};
    std::atomic<bool> preserving{false};
};
struct Ring {
    static constexpr size_t kSlots = size_t{1} << 16;
    std::array<Slot, kSlots> slots;
    std::atomic<uint64_t> next{1};
};
// Never destroyed: writers may still run while the process exits.
Ring& ring() {
    static Ring* made = std::make_unique<Ring>().release();
    return *made;
}
int64_t now_ns() {
    return std::chrono::steady_clock::now().time_since_epoch() / std::chrono::nanoseconds(1);
}
}   // namespace

void note_recent_guest_write(uint64_t addr, uint64_t size, const char* origin, bool preserving) {
    Ring& r = ring();
    const uint64_t serial = r.next.fetch_add(1, std::memory_order_relaxed);
    Slot& slot = r.slots[serial % Ring::kSlots];
    slot.serial.store(0, std::memory_order_release);
    slot.addr.store(addr, std::memory_order_relaxed);
    slot.size.store(size, std::memory_order_relaxed);
    slot.when_ns.store(now_ns(), std::memory_order_relaxed);
    slot.origin.store(origin, std::memory_order_relaxed);
    slot.preserving.store(preserving, std::memory_order_relaxed);
    slot.serial.store(serial, std::memory_order_release);
}

uint64_t latest_guest_write_serial() {
    return ring().next.load(std::memory_order_relaxed) - 1;
}

uint64_t recent_guest_write_serial(uint64_t addr, uint64_t size, uint64_t after, bool changed) {
    const Ring& r = ring();
    const uint64_t newest = latest_guest_write_serial();
    const uint64_t oldest = std::max(after, newest > Ring::kSlots ? newest - Ring::kSlots : 0);
    for (uint64_t serial = newest; serial > oldest; --serial) {
        const Slot& slot = r.slots[serial % Ring::kSlots];
        if (slot.serial.load(std::memory_order_acquire) != serial) continue;
        const uint64_t a = slot.addr.load(std::memory_order_relaxed),
                       n = slot.size.load(std::memory_order_relaxed);
        const bool kept = slot.preserving.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.serial.load(std::memory_order_relaxed) != serial) continue;
        if (changed && kept) continue;
        if (a < addr ? addr - a < n : a - addr < size) return serial;
    }
    return 0;
}

std::string describe_recent_guest_write(uint64_t addr, uint64_t size) {
    const Ring& r = ring();
    const int64_t now = now_ns();
    uint64_t newest = 0, seen = 0, hit_addr = 0, hit_size = 0;
    int64_t hit_ns = 0, oldest_ns = now;
    const char* origin = nullptr;
    bool preserving = false;
    for (const Slot& slot : r.slots) {
        const uint64_t serial = slot.serial.load(std::memory_order_acquire);
        if (!serial) continue;
        const uint64_t a = slot.addr.load(std::memory_order_relaxed),
                       n = slot.size.load(std::memory_order_relaxed);
        const int64_t when = slot.when_ns.load(std::memory_order_relaxed);
        const char* const from = slot.origin.load(std::memory_order_relaxed);
        const bool kept = slot.preserving.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.serial.load(std::memory_order_relaxed) != serial) continue;
        ++seen;
        oldest_ns = std::min(oldest_ns, when);
        // Overlap without overflow at the top of the address space.
        if (serial <= newest || !(a < addr ? addr - a < n : a - addr < size)) continue;
        newest = serial;
        hit_addr = a, hit_size = n, hit_ns = when, origin = from, preserving = kept;
    }
    char text[240];
    if (newest)
        std::snprintf(text, sizeof text, "prosper last wrote here %.1f ms ago: %s 0x%llx +%llu%s",
                      static_cast<double>(now - hit_ns) / 1e6, origin ? origin : "unknown",
                      static_cast<unsigned long long>(hit_addr),
                      static_cast<unsigned long long>(hit_size),
                      preserving ? " (bytes unchanged)" : "");
    else
        std::snprintf(text, sizeof text,
                      "none of prosper's last %llu writes (%.0f ms) touched it: the guest did",
                      static_cast<unsigned long long>(seen),
                      static_cast<double>(now - oldest_ns) / 1e6);
    return text;
}

}   // namespace prosper::gpu
