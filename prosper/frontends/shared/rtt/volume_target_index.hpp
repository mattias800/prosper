// Which renderer-cache entries can hold an unpublished VOLUME footprint (#3873 plan item 2).
//
// Once any renderer-produced 3D target has existed, every sampled texture reference asks "does any
// volume target's outstanding guest footprint overlap this source?" -- and so do the compute
// unpublished-volume query and the live byte-range reader. Answering that by walking the whole RTT
// cache made the question cost O(cache size) per reference: on Grand Theft Auto V's gameplay route
// the walk alone was ~18% of the render thread (4-5 us on EVERY texture reference, hits included),
// although only a handful of entries are volumes.
//
// This index keeps the keys that MAY carry a nonzero footprint. It is a SUPERSET, and that is the
// whole contract:
//   * every site that can make an entry's footprint nonzero calls note(key) -- the renderer routes
//     all such writes through one helper, so the obligation lives in one place;
//   * a query looks each candidate up in the live cache and drops candidates that are gone or no
//     longer carry a footprint. Dropping is safe because a footprint can only reappear through a
//     site that notes it again.
// Because every candidate is re-read from the cache at query time, the answer is exactly the full
// walk's answer (the predicate is an `any`, so visit order cannot matter), never a cached verdict.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace prosper::frontend {

class VolumeTargetIndex {
public:
    // `generation` is that of the guest's mappings when the volume's memory was looked up.
    void note(uint64_t base, uint64_t bytes = 0, uint64_t generation = 0) {
        if (!base) return;
        const auto known = std::ranges::find(volumes_, base, &Volume::base);
        const Volume noted{base, bytes, generation};
        if (known == volumes_.end())
            volumes_.push_back(noted);
        else if (*known == noted)
            return;
        else
            *known = noted;
        ++changes_;
    }

    // Grows when memory that no volume had may have become one's. Until then a range that none of
    // them has any byte of stays such a range.
    uint64_t changes() const { return changes_; }

    // `visit(base, surface)` returns true to stop (an overlap was found). Only entries that exist in
    // `cache` with a nonzero `volume_guest_bytes` are visited. `lookups`, when given, counts cache
    // lookups -- the cost this index exists to bound.
    template <class Cache, class Visit>
    bool any_of(Cache& cache, Visit&& visit, size_t* lookups = nullptr) {
        for (size_t i = 0; i < volumes_.size();) {
            if (lookups) ++*lookups;
            const auto it = cache.find(volumes_[i].base);
            if (it == cache.end() || !it->second.volume_guest_bytes) {
                volumes_[i] = volumes_.back();
                volumes_.pop_back();
                continue;
            }
            if (visit(it->first, it->second)) return true;
            ++i;
        }
        return false;
    }

    bool contains(uint64_t base) const {
        return std::ranges::find(volumes_, base, &Volume::base) != volumes_.end();
    }
    size_t candidates() const { return volumes_.size(); }
    void clear() { volumes_.clear(); }

private:
    struct Volume {
        uint64_t base, bytes, generation;
        bool operator==(const Volume&) const = default;
    };
    std::vector<Volume> volumes_;
    uint64_t changes_ = 0;
};

// Ranges that were found to have no byte of any volume, which is nearly every texture of a game.
class RangesWithoutVolume {
public:
    bool has(uint64_t begin, uint64_t bytes, const VolumeTargetIndex& volumes,
             uint64_t generation) {
        if (std::exchange(changes_, volumes.changes()) != volumes.changes() ||
            generation_ != generation) {
            generation_ = generation;
            ranges_.fill({});
        }
        return ranges_[slot(begin, bytes)] == Range{begin, bytes};
    }
    // After has() said no, and the volumes were looked at since.
    void add(uint64_t begin, uint64_t bytes) { ranges_[slot(begin, bytes)] = {begin, bytes}; }

private:
    struct Range {
        uint64_t begin = 0, bytes = 0;
        bool operator==(const Range&) const = default;
    };
    static size_t slot(uint64_t begin, uint64_t bytes) {
        return static_cast<size_t>(((begin >> 8u) ^ bytes) * 0x9e3779b97f4a7c15ull >> 52u);
    }
    std::array<Range, 4096> ranges_{};
    uint64_t changes_ = 0, generation_ = 0;
};

// The reference answer the index must reproduce: the full cache walk it replaces. Kept beside it so
// the same-binary control (PROSPER_NO_VOLUME_RTT_INDEX) and the audit mode share one definition.
template <class Cache, class Visit>
bool any_volume_target_full_scan(Cache& cache, Visit&& visit, size_t* visits = nullptr) {
    for (auto& entry : cache) {
        if (visits) ++*visits;
        if (!entry.second.volume_guest_bytes) continue;
        if (visit(entry.first, entry.second)) return true;
    }
    return false;
}

}  // namespace prosper::frontend
