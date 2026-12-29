#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace prosper::frontend {

// Whether the results of a buffer usually repeat, so that a comparison with the previous one pays.
//
// A result that the GPU copies to guest memory costs the CPU nothing, but nobody learns whether it
// changed anything, so whoever holds a copy of those bytes makes a new one. A result that the CPU takes
// costs a wait, and tells. Dragon Quest VII stores the same bytes again in most of its dispatches, and
// Kena stores new ones.
//
// Submit thread only.
class ResultHistory {
public:
    // The next result of [addr, addr+bytes) may go unseen. Never the first one, and one in kUnseen + 1
    // is looked at again.
    bool may_go_unseen(uint64_t addr, uint64_t bytes) {
        const auto found = ranges_.find({addr, bytes});
        if (found == ranges_.end() || !found->second) return false;
        --found->second;
        return true;
    }
    void seen(uint64_t addr, uint64_t bytes, bool unchanged) {
        if (ranges_.size() >= kMostRanges) ranges_.clear();   // all are looked at once more
        ranges_[{addr, bytes}] = unchanged ? 0 : kUnseen;
    }

    static constexpr uint32_t kUnseen = 63;
    static constexpr size_t kMostRanges = 4096;

private:
    struct Range {
        uint64_t addr, bytes;
        bool operator==(const Range&) const = default;
    };
    struct Hash {
        size_t operator()(const Range& range) const {
            return static_cast<size_t>((range.addr ^ (range.bytes << 40)) * 0x9e3779b97f4a7c15ull >>
                                       7);
        }
    };
    std::unordered_map<Range, uint32_t, Hash> ranges_;   // how many results may still go unseen
};

}   // namespace prosper::frontend
