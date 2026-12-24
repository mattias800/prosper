// The place of an instruction in a decoded program, without a table of all of them.
#pragma once
#include "gpu/recompiler/rdna2_decode.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_set>
#include <vector>

namespace prosper::gpu {
// `ins` in program order, as rdna2_walk leaves it. A liveness question visits a few instructions and
// is asked hundreds of times per program: building a table for each cost more than the answer.
// The first instruction at `pc`, or ins.size().
inline size_t rdna2_index_of_pc(std::span<const Rdna2Inst> ins, uint32_t pc) {
    const auto at = std::ranges::lower_bound(ins, pc, {}, &Rdna2Inst::pc);
    if (at != ins.end() && at->pc == pc) return static_cast<size_t>(at - ins.begin());
    // A target between two instructions is rare, and so is a list in another order.
    return static_cast<size_t>(std::ranges::find(ins, pc, &Rdna2Inst::pc) - ins.begin());
}

// The (instruction, live words) pairs a worklist has been to. Nearly every instruction is reached with
// one set of live words, which needs no hashing.
class VisitedLiveWords {
public:
    explicit VisitedLiveWords(size_t instructions) : first_(instructions, 0) {}
    // False when it was there already. `live` is not zero.
    bool insert(size_t index, uint16_t live) {
        uint16_t& first = first_[index];
        if (first == live) return false;
        if (first && !more_.insert(uint64_t{index} << 16u | live).second) return false;
        if (!first) first = live;
        ++size_;
        return true;
    }
    size_t size() const { return size_; }

private:
    std::vector<uint16_t> first_;
    std::unordered_set<uint64_t> more_;
    size_t size_ = 0;
};
}   // namespace prosper::gpu
