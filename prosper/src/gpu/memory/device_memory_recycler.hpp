// device_memory_recycler.hpp -- keeps device memory that was just freed, and hands it out again.
//
// The driver clears new GPU-only memory before it hands it out. On an AMD APU that is about 2 ms per
// MiB and up to 70 ms for one call, and a title that rebuilds textures of the same sizes picture after
// picture pays it every time: GTA V's bank spent a third of its time there. Memory the CPU can map is
// cheap to allocate and is not kept.
//
// This is the logic only: numbers instead of Vulkan handles, and the caller frees what it is given
// back. gpu_memory_budget_vk.hpp connects it to allocate_device_memory() and free_device_memory().
//
// Memory that nobody asked for in kLongestIdle goes back, so that a title does not hold the most it
// ever needed, and there are never more than kMostBlocks idle: some drivers allow only 4096 in all.
//
// What is handed out has old bytes in it. Vulkan never promised anything else.
#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace prosper::gpu {

class DeviceMemoryRecycler {
public:
    struct Stats {
        uint64_t reused = 0, reused_bytes = 0;
        uint64_t idle_bytes = 0, most_idle_bytes = 0;
    };

    using Clock = std::chrono::steady_clock;
    static constexpr std::chrono::seconds kLongestIdle{5};
    static constexpr size_t kMostBlocks = 256;

    // Keeps memory of the types in `type_mask`, at most `limit_bytes` of it idle.
    void enable(uint32_t type_mask, uint64_t limit_bytes);
    // Idle memory of this type that holds `bytes` without wasting much.
    std::optional<uint64_t> take(uint32_t type, uint64_t bytes);
    // Memory the driver has just handed out and that may be kept later.
    void allocated(uint64_t handle, uint32_t type, uint64_t bytes);
    // Nobody uses `handle` any more, the GPU included. Returns what the caller has to free now, which
    // can be `handle` itself.
    std::vector<uint64_t> release(uint64_t handle, Clock::time_point now = Clock::now());
    // What has been idle for too long; the caller frees it.
    std::vector<uint64_t> expired(Clock::time_point now = Clock::now());
    // Gives up everything idle; the caller frees it.
    std::vector<uint64_t> drain();
    uint64_t idle_bytes(uint32_t type_mask) const;
    Stats stats() const;

private:
    struct Block {
        uint64_t handle = 0, bytes = 0;
        uint32_t type = 0;
        Clock::time_point idle_since{};
    };
    void drop_oldest(std::vector<uint64_t>& to_free);
    void drop_expired(std::vector<uint64_t>& to_free, Clock::time_point now);
    bool keeps(uint32_t type) const { return type < 32 && ((type_mask_ >> type) & 1u) != 0; }

    mutable std::mutex mutex_;
    uint32_t type_mask_ = 0;
    uint64_t limit_ = 0;
    std::unordered_map<uint64_t, Block> in_use_;
    std::list<Block> idle_;   // the one freed last comes first
    Stats stats_;
};

// The process's recycler, and the device it works for: null until one asks (recycle_device_memory).
DeviceMemoryRecycler& device_memory_recycler();
void set_recycling_device(const void* device);
const void* recycling_device();

}   // namespace prosper::gpu
