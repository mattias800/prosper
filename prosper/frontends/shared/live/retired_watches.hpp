#pragma once
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

#include "host/memory/guest_write_watch.hpp"

namespace prosper::frontend {

struct LayerBytes {
    uint64_t begin = 0, bytes = 0;   // what a write touches; the whole block for a tail level
    bool operator==(const LayerBytes&) const = default;
};

// Write watches whose target the renderer no longer keeps. A game that shares memory between
// targets draws the same few ranges again and again, and a watch costs a record per page to build:
// Kena's shadow cubes made about six of 3,000 pages each per frame.
class RetiredWatches {
public:
    static constexpr size_t kMost = 64;

    void keep(const LayerBytes& range, prosper::host::GuestWriteWatch watch) {
        if (!watch) return;
        prosper::host::GuestWriteWatch oldest;   // released after the lock
        const std::lock_guard lock(mutex_);
        if (watches_.size() == kMost) {
            oldest = std::move(watches_.front().second);
            watches_.erase(watches_.begin());
        }
        watches_.emplace_back(range, std::move(watch));
    }
    // Still says what was written since its old target was drawn: re-arm it before use.
    prosper::host::GuestWriteWatch take(const LayerBytes& range) {
        const std::lock_guard lock(mutex_);
        const auto found =
            std::ranges::find(watches_, range, [](const auto& kept) { return kept.first; });
        if (found == watches_.end()) return {};
        prosper::host::GuestWriteWatch watch = std::move(found->second);
        watches_.erase(found);
        return watch;
    }
    size_t size() const {
        const std::lock_guard lock(mutex_);
        return watches_.size();
    }

private:
    mutable std::mutex mutex_;
    std::vector<std::pair<LayerBytes, prosper::host::GuestWriteWatch>> watches_;
};

// Never destroyed: targets in other statics hand their watches in at exit.
inline RetiredWatches& retired_watches() {
    static RetiredWatches& watches = *new RetiredWatches;
    return watches;
}

}   // namespace prosper::frontend
