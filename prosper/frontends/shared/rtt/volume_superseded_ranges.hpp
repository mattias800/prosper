// The parts of a renderer-owned volume's guest footprint that something else wrote afterwards.
//
// A volume the renderer produced claims its guest bytes until they are published: guest memory does
// not hold them, so a reader of those bytes is refused. Games reuse one block of memory for many
// short-lived targets in a frame (Unreal's transient heap), and the bytes a LATER compute write,
// colour target or depth target covers no longer belong to the volume. Keeping the whole claim
// dropped every draw that sampled the new texture: 6,665 draws in one Sonic Racing run.
//
// Ranges are absolute guest addresses, sorted, disjoint and non-adjacent.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace prosper::frontend {

class VolumeSupersededRanges {
public:
    void add(uint64_t begin, uint64_t bytes) {
        if (!begin || !bytes) return;
        uint64_t end = end_of(begin, bytes);
        auto first = std::find_if(ranges_.begin(), ranges_.end(),
                                  [&](const Range& r) { return r.end >= begin; });
        auto last = first;
        for (; last != ranges_.end() && last->begin <= end; ++last) {
            begin = std::min(begin, last->begin);
            end = std::max(end, last->end);
        }
        ranges_.insert(ranges_.erase(first, last), Range{begin, end});
    }

    // Is every byte the query shares with [base, base + bytes) superseded? True when they share none.
    bool cover_shared(uint64_t base, uint64_t bytes, uint64_t query, uint64_t query_bytes) const {
        const uint64_t begin = std::max(base, query);
        const uint64_t end = std::min(end_of(base, bytes), end_of(query, query_bytes));
        return begin >= end || std::any_of(ranges_.begin(), ranges_.end(), [&](const Range& r) {
                   return r.begin <= begin && end <= r.end;
               });
    }

    // The parts of [base, base + bytes) nothing has taken over, as {address, bytes}.
    std::vector<std::pair<uint64_t, uint64_t>> remaining(uint64_t base, uint64_t bytes) const {
        std::vector<std::pair<uint64_t, uint64_t>> rest;
        const uint64_t end = end_of(base, bytes);
        uint64_t at = base;
        for (const Range& r : ranges_) {
            if (r.end <= at) continue;
            if (r.begin >= end) break;
            if (r.begin > at) rest.emplace_back(at, r.begin - at);
            at = r.end;
        }
        if (at < end) rest.emplace_back(at, end - at);
        return rest;
    }

    // A renderer target written later at exactly this address. Its tiled size may be unknown; a
    // reader whose view the target's own image serves needs no size.
    void add_target(uint64_t base, bool size_known) {
        if (base && !holds_target(base)) targets_.push_back(base);
        unsized_target_ |= !size_known;
    }
    // Some later target's bytes are in no range, so remaining() may name bytes it owns.
    bool has_unsized_target() const { return unsized_target_; }
    bool holds_target(uint64_t base) const {
        return std::find(targets_.begin(), targets_.end(), base) != targets_.end();
    }

    void clear() {
        ranges_.clear();
        targets_.clear();
        unsized_target_ = false;
    }
    size_t size() const { return ranges_.size(); }

    static uint64_t end_of(uint64_t begin, uint64_t bytes) {
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        return bytes > kMax - begin ? kMax : begin + bytes;
    }

private:
    struct Range {
        uint64_t begin = 0, end = 0;
    };
    std::vector<Range> ranges_;
    std::vector<uint64_t> targets_;
    bool unsized_target_ = false;
};

}   // namespace prosper::frontend
