#pragma once

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <source_location>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gpu/diagnostics/device_allocation_sites.hpp"
#include "gpu/memory/memory_pool_recency.hpp"

namespace prosper::frontend {

struct ComputeMemoryKey {
    VkDeviceSize bytes = 0;
    uint32_t memory_type = UINT32_MAX;
    bool operator==(const ComputeMemoryKey&) const = default;
};

struct ComputeMemoryKeyHash {
    size_t operator()(const ComputeMemoryKey& key) const {
        return std::hash<uint64_t>{}(static_cast<uint64_t>(key.bytes)) ^
               (std::hash<uint32_t>{}(key.memory_type) << 1);
    }
};

// Released allocations that the compute pool keeps for reuse.
//
// Memory on a discrete card and memory of the PC each have a limit of their own, and neither pushes
// the other out: how much may lie idle on the card says nothing about how much RAM may.
class IdleComputeMemory {
public:
    enum class Place : uint8_t { Host, Card };
    struct Block {
        ComputeMemoryKey key;
        VkDeviceMemory memory;
    };

    // The largest block that a request takes. Its new owner may keep the block for good, and counts what
    // it asked for: with any larger block allowed, the buffer cache of Grand Theft Auto V held 11 GB
    // under a limit of 5.5 GB.
    static constexpr VkDeviceSize largest_for(VkDeviceSize bytes) {
        return bytes + std::max<VkDeviceSize>(bytes / 4, 64u << 10);
    }

    // Vulkan permits an allocation larger than what is bound to it. Without `exact`, a size that is
    // not there gets the smallest slightly larger one of the same memory type. `where` holds the block
    // from now on, in the report of who holds the memory.
    std::optional<Block> take(Place place, const ComputeMemoryKey& wanted, bool exact,
                              const std::source_location& where = std::source_location::current()) {
        Share& share = share_of(place);
        auto found = share.available.find(wanted);
        if (found == share.available.end() && !exact)
            for (auto it = share.available.begin(); it != share.available.end(); ++it)
                if (it->first.memory_type == wanted.memory_type &&
                    it->first.bytes >= wanted.bytes &&
                    it->first.bytes <= largest_for(wanted.bytes) &&
                    (found == share.available.end() || it->first.bytes < found->first.bytes))
                    found = it;
        if (found == share.available.end()) return std::nullopt;
        const Block block{found->first, found->second.back()};
        found->second.pop_back();
        if (found->second.empty()) share.available.erase(found);
        share.bytes -= block.key.bytes;
        --count_;
        prosper::gpu::note_device_memory_taken(where, (uint64_t)block.memory, block.key.bytes);
        return block;
    }

    // Keeps `block`, and frees what this place has not used for the longest time to make room. False
    // when it does not fit; then the caller frees it.
    template <class Free>
    bool keep(Place place, const Block& block, VkDeviceSize limit, Free&& free) {
        Share& share = share_of(place);
        share.recency.touch(block.key);
        if (block.key.bytes > limit) return false;
        const auto fits = [&] {
            return count_ < kMostBlocks && share.bytes <= limit - block.key.bytes;
        };
        const auto evict = [&](const ComputeMemoryKey& old, VkDeviceMemory memory) {
            share.bytes -= old.bytes;
            --count_;
            free(memory);
        };
        if (!share.recency.make_room(share.available, block.key, fits, evict)) return false;
        share.available[block.key].push_back(block.memory);
        prosper::gpu::note_device_memory_taken(std::source_location::current(),
                                               (uint64_t)block.memory, block.key.bytes);
        share.bytes += block.key.bytes;
        ++count_;
        return true;
    }

    // Frees everything in `place`, and says how many blocks that were.
    template <class Free>
    size_t release(Place place, Free&& free) {
        Share& share = share_of(place);
        size_t released = 0;
        for (const auto& [key, blocks] : share.available)
            for (VkDeviceMemory memory : blocks) {
                free(memory);
                ++released;
            }
        share.available.clear();
        share.bytes = 0;
        count_ -= released;
        return released;
    }

    VkDeviceSize bytes(Place place) const { return shares_[static_cast<size_t>(place)].bytes; }
    size_t count() const { return count_; }

    static constexpr size_t kMostBlocks = 2048;   // both places together

private:
    struct Share {
        std::unordered_map<ComputeMemoryKey, std::vector<VkDeviceMemory>, ComputeMemoryKeyHash>
            available;
        prosper::gpu::MemoryPoolRecency<ComputeMemoryKey, ComputeMemoryKeyHash> recency;
        VkDeviceSize bytes = 0;
    };
    Share& share_of(Place place) { return shares_[static_cast<size_t>(place)]; }

    std::array<Share, 2> shares_;
    size_t count_ = 0;
};

}   // namespace prosper::frontend
