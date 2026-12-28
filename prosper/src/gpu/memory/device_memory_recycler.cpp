#include "gpu/memory/device_memory_recycler.hpp"

#include <algorithm>
#include <atomic>

namespace prosper::gpu {
namespace {
// A block may be a quarter larger than what is asked for: sizes repeat, and a far larger one would
// hold memory that nobody can use meanwhile.
bool fits(uint64_t block, uint64_t bytes) {
    return block >= bytes && block - bytes <= bytes / 4u;
}
std::atomic<const void*> g_device{nullptr};
}   // namespace

void DeviceMemoryRecycler::enable(uint32_t type_mask, uint64_t limit_bytes) {
    const std::scoped_lock lock(mutex_);
    type_mask_ = type_mask;
    limit_ = limit_bytes;
}

std::optional<uint64_t> DeviceMemoryRecycler::take(uint32_t type, uint64_t bytes) {
    const std::scoped_lock lock(mutex_);
    if (!keeps(type)) return std::nullopt;
    auto best = idle_.end();
    for (auto block = idle_.begin(); block != idle_.end(); ++block)
        if (block->type == type && fits(block->bytes, bytes) &&
            (best == idle_.end() || block->bytes < best->bytes))
            best = block;
    if (best == idle_.end()) return std::nullopt;
    const Block taken = *best;
    idle_.erase(best);
    stats_.idle_bytes -= taken.bytes;
    ++stats_.reused;
    stats_.reused_bytes += bytes;
    in_use_[taken.handle] = taken;
    return taken.handle;
}

void DeviceMemoryRecycler::allocated(uint64_t handle, uint32_t type, uint64_t bytes) {
    const std::scoped_lock lock(mutex_);
    if (keeps(type)) in_use_[handle] = {.handle = handle, .bytes = bytes, .type = type};
}

void DeviceMemoryRecycler::drop_oldest(std::vector<uint64_t>& to_free) {
    to_free.push_back(idle_.back().handle);
    stats_.idle_bytes -= idle_.back().bytes;
    idle_.pop_back();
}

void DeviceMemoryRecycler::drop_expired(std::vector<uint64_t>& to_free, Clock::time_point now) {
    while (!idle_.empty() && now - idle_.back().idle_since > kLongestIdle) drop_oldest(to_free);
}

std::vector<uint64_t> DeviceMemoryRecycler::expired(Clock::time_point now) {
    const std::scoped_lock lock(mutex_);
    std::vector<uint64_t> to_free;
    drop_expired(to_free, now);
    return to_free;
}

std::vector<uint64_t> DeviceMemoryRecycler::release(uint64_t handle, Clock::time_point now) {
    const std::scoped_lock lock(mutex_);
    const auto found = in_use_.find(handle);
    if (found == in_use_.end()) return {handle};
    Block block = found->second;
    in_use_.erase(found);
    block.idle_since = now;
    if (block.bytes > limit_) return {handle};
    std::vector<uint64_t> to_free;
    drop_expired(to_free, now);
    while (stats_.idle_bytes > limit_ - block.bytes || idle_.size() >= kMostBlocks)
        drop_oldest(to_free);
    idle_.push_front(block);
    stats_.idle_bytes += block.bytes;
    stats_.most_idle_bytes = std::max(stats_.most_idle_bytes, stats_.idle_bytes);
    return to_free;
}

std::vector<uint64_t> DeviceMemoryRecycler::drain() {
    const std::scoped_lock lock(mutex_);
    std::vector<uint64_t> to_free;
    to_free.reserve(idle_.size());
    for (const Block& block : idle_) to_free.push_back(block.handle);
    idle_.clear();
    stats_.idle_bytes = 0;
    return to_free;
}

uint64_t DeviceMemoryRecycler::idle_bytes(uint32_t type_mask) const {
    const std::scoped_lock lock(mutex_);
    uint64_t bytes = 0;
    for (const Block& block : idle_)
        if ((type_mask >> block.type) & 1u) bytes += block.bytes;
    return bytes;
}

DeviceMemoryRecycler::Stats DeviceMemoryRecycler::stats() const {
    const std::scoped_lock lock(mutex_);
    return stats_;
}

DeviceMemoryRecycler& device_memory_recycler() {
    static auto* const recycler = new DeviceMemoryRecycler;   // threads may free until the very end
    return *recycler;
}
void set_recycling_device(const void* device) {
    g_device.store(device, std::memory_order_release);
}
const void* recycling_device() {
    return g_device.load(std::memory_order_acquire);
}

}   // namespace prosper::gpu
