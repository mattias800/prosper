#include "gpu/memory/known_fills.hpp"

#include "diagnostics/env_submit.hpp"
#include "gpu/diagnostics/recent_guest_writes.hpp"
#include "gpu/memory/guest_readable.hpp"
#include "host/memory/gpu_completion.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace prosper::gpu {
namespace {
constexpr size_t kMostFills = 64;   // between two waits there are a few
constexpr uint64_t kLargestStandIn = 4ull << 20;   // the metadata of a 16384x16384 surface
constexpr size_t kMostStandIns = 8;

struct Fill {
    uint64_t addr = 0, bytes = 0, serial = 0, number = 0;
    uint32_t word = 0;
};
struct State {
    std::mutex mutex;
    std::array<Fill, kMostFills> fills;
    size_t next = 0;
    std::map<uint32_t, std::vector<uint32_t>>
        stand_ins;   // by value; never freed, as readers hold them
};
State& state() {
    static State* const made =
        std::make_unique<State>().release();   // read while the process exits
    return *made;
}

// Null when there are too many values already.
const uint8_t* stand_in(uint32_t word) {
    State& s = state();
    const std::scoped_lock lock(s.mutex);
    auto found = s.stand_ins.find(word);
    if (found == s.stand_ins.end()) {
        if (s.stand_ins.size() == kMostStandIns) return nullptr;
        found = s.stand_ins.emplace(word, std::vector<uint32_t>(kLargestStandIn / 4, word)).first;
    }
    return reinterpret_cast<const uint8_t*>(found->second.data());
}
}   // namespace

void note_known_fill(uint64_t addr, uint64_t bytes, uint32_t word) {
    // Nothing to remember when the memory is up to date already.
    const uint64_t number = host::pending_gpu_write(addr, bytes);
    if (!number) return;
    State& s = state();
    const std::scoped_lock lock(s.mutex);
    s.fills[s.next++ % kMostFills] = {addr, bytes, latest_guest_write_serial(), number, word};
}

std::optional<uint32_t> known_fill(uint64_t addr, uint64_t bytes) {
    const uint64_t number = host::pending_gpu_write(addr, bytes);
    if (!number || host::gpu_completion_reached(number) || !bytes) return std::nullopt;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): sampled per call, so that a test can set it
    if (PROSPER_ENV_ON_PER_SUBMIT("PROSPER_NO_KNOWN_FILLS")) return std::nullopt;
    State& s = state();
    const std::scoped_lock lock(s.mutex);
    const Fill* newest = nullptr;
    for (const Fill& fill : s.fills)
        if (addr >= fill.addr && addr - fill.addr < fill.bytes &&
            bytes <= fill.bytes - (addr - fill.addr) && (!newest || fill.serial > newest->serial))
            newest = &fill;
    // Another number: something wrote there since, perhaps at another address of the same memory.
    if (!newest || newest->number != number || (addr - newest->addr) % 4 ||
        recent_guest_write_serial(addr, bytes, newest->serial))
        return std::nullopt;
    return newest->word;
}

const uint8_t* guest_bytes_after_gpu(uint64_t addr, uint64_t bytes) {
    if (bytes <= kLargestStandIn)
        if (const auto word = known_fill(addr, bytes))
            if (const uint8_t* same = stand_in(*word)) return same;
    return bytes <= UINT32_MAX && guest_readable(addr, static_cast<uint32_t>(bytes))
               ? reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(addr))
               : nullptr;
}

}   // namespace prosper::gpu
