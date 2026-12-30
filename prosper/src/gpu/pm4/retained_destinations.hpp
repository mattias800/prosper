#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace prosper::gpu {

// Where the memory writes and copies that a submit has retained go, for the question that every eager
// reader asks: may one of them land in the bytes I am about to read? Addresses that differ can be the
// same memory, so each comparison has to ask the mapping table, and a submit of Super Meat Boy 3D
// retains thousands of writes and reads thousands of times: comparing every pair took 91 of its 290 ms
// per frame.
//
// The writes lie packed in a few areas. An area that is proven apart from the bytes read stands for all
// the writes in it; only the writes of an area that is not are compared one by one.
class RetainedDestinations {
public:
    struct Range {
        uint64_t begin = 0, bytes = 0;
        bool operator==(const Range&) const = default;
    };

    // Takes in what was appended to `writes` since the last call. `range_of` gives an element's
    // destination; one with no bytes has none in guest memory.
    template <typename Write, typename RangeOf>
    void follow(const std::vector<Write>& writes, const RangeOf& range_of) {
        if (writes.size() < seen_ || (seen_ && !(range_of(writes[seen_ - 1]) == last_))) clear();
        for (; seen_ < writes.size(); ++seen_) {
            last_ = range_of(writes[seen_]);
            if (last_.begin && last_.bytes) add(last_);
        }
    }
    void clear() {
        areas_.clear();
        seen_ = 0;
    }

    // Not proven apart: an unknown relation counts as an overlap.
    [[nodiscard]] bool may_overlap(uint64_t address, uint64_t bytes) const;
    [[nodiscard]] size_t areas() const { return areas_.size(); }

private:
    struct Area {
        uint64_t begin = 0, end = 0;
        std::vector<Range> writes;
    };
    void add(const Range& write);

    std::vector<Area> areas_;
    size_t seen_ = 0;
    Range last_;
};

}   // namespace prosper::gpu
