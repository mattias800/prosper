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
    void add(uint64_t begin, uint64_t bytes) { merge(ranges_, begin, bytes); }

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
    // reader whose view the target's own image serves needs no size. `at_most` bounds an unknown one.
    void add_target(uint64_t base, bool size_known, uint64_t at_most = 0) {
        if (base && !holds_target(base)) targets_.push_back(base);
        if (size_known) return;
        unsized_target_ = true;
        if (at_most)
            merge(bounds_, base, at_most);
        else
            unbounded_target_ = true;
    }
    // Some later target's bytes are in no range, so remaining() may name bytes it owns.
    bool has_unsized_target() const { return unsized_target_; }
    // What a publication leaves alone: a target of bounded size owns all of its bound. A few bytes
    // beside it may then stay old in guest memory; refusing would lose the whole volume instead.
    VolumeSupersededRanges for_publication() const {
        VolumeSupersededRanges all = *this;
        for (const Range& r : bounds_) all.add(r.begin, r.end - r.begin);
        all.unsized_target_ = unbounded_target_;
        return all;
    }
    bool holds_target(uint64_t base) const {
        return std::find(targets_.begin(), targets_.end(), base) != targets_.end();
    }

    void clear() {
        ranges_.clear();
        targets_.clear();
        bounds_.clear();
        unsized_target_ = unbounded_target_ = false;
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
    static void merge(std::vector<Range>& ranges, uint64_t begin, uint64_t bytes) {
        if (!begin || !bytes) return;
        uint64_t end = end_of(begin, bytes);
        auto first = std::find_if(ranges.begin(), ranges.end(),
                                  [&](const Range& r) { return r.end >= begin; });
        auto last = first;
        for (; last != ranges.end() && last->begin <= end; ++last) {
            begin = std::min(begin, last->begin);
            end = std::max(end, last->end);
        }
        ranges.insert(ranges.erase(first, last), Range{begin, end});
    }
    std::vector<Range> ranges_;
    std::vector<uint64_t> targets_;
    std::vector<Range> bounds_;   // of targets whose size is not known
    bool unsized_target_ = false, unbounded_target_ = false;
};

}   // namespace prosper::frontend
