#pragma once
// The targets that were ever one layer or level of several, with the guest memory each one covers.
// Every texture of every draw asks which of them it reads, and nearly always the answer is none: a game
// with many cubes has hundreds of such targets, so the ranges lie in a row and nothing else is looked at.
#include "shared/live/layer_bytes.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace prosper::frontend {

class LayerTargets {
public:
    void insert(uint64_t base, const LayerBytes& range) {
        if (!range.bytes) return erase(base);
        const Target target{base, range.begin, range.begin + range.bytes};
        const auto at = find(base);
        if (at != targets_.end() && at->base == base)
            *at = target;
        else
            targets_.insert(at, target);
    }
    void erase(uint64_t base) {
        const auto at = find(base);
        if (at != targets_.end() && at->base == base) targets_.erase(at);
    }
    bool empty() const { return targets_.empty(); }
    // `keep(base)` for each that has bytes of [begin, begin + bytes), by address. Where it says no, the
    // target is forgotten.
    template <typename Keep>
    void visit(uint64_t begin, uint64_t bytes, Keep&& keep) {
        const uint64_t end = begin + std::min(bytes, UINT64_MAX - begin);
        for (size_t i = 0; i < targets_.size();) {
            const Target& target = targets_[i];
            if (target.begin < end && begin < target.end && !keep(target.base))
                targets_.erase(targets_.begin() + static_cast<std::ptrdiff_t>(i));
            else
                ++i;
        }
    }

private:
    struct Target {
        uint64_t base, begin, end;
    };
    std::vector<Target>::iterator find(uint64_t base) {
        return std::ranges::lower_bound(targets_, base, {}, &Target::base);
    }
    std::vector<Target> targets_;   // by base
};

}   // namespace prosper::frontend
