// The physical memory behind sceKernelMemoryPool*: Expand gives it, Commit maps parts of it into
// reserved addresses, and Decommit takes them back.
#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace prosper {

class MemoryPool {
public:
    using Piece = std::pair<uint64_t, uint64_t>;   // physical address, bytes

    void expand(uint64_t phys, uint64_t bytes) {
        const std::lock_guard lock(mutex_);
        insert(owned_, phys, phys + bytes);
        insert(free_, phys, phys + bytes);
    }

    // `bytes` of it, in one piece where there is one, or nothing when that much is not free.
    // `after` is tried first: where the mapping below the new one ends, so that addresses that
    // follow each other stay one physical run, which is what a GPU binding needs.
    std::vector<Piece> take(uint64_t bytes, uint64_t after) {
        const std::lock_guard lock(mutex_);
        std::vector<Piece> taken;
        if (!bytes) return taken;
        auto follows = free_.upper_bound(after);
        if (after && follows != free_.begin() && bytes <= std::prev(follows)->second &&
            after <= std::prev(follows)->second - bytes) {
            taken.emplace_back(after, bytes);
        } else {
            const auto whole = std::ranges::find_if(
                free_, [&](const auto& run) { return run.second - run.first >= bytes; });
            if (whole != free_.end()) {
                taken.emplace_back(whole->first, bytes);
            } else {
                uint64_t missing = bytes;
                for (const auto& [begin, end] : free_) {
                    const uint64_t part = std::min(missing, end - begin);
                    taken.emplace_back(begin, part);
                    if (!(missing -= part)) break;
                }
                if (missing) return {};
            }
        }
        for (const auto& [phys, part] : taken) erase(phys, phys + part);
        return taken;
    }

    // Returns whether the range is the pool's. Anything else is left alone.
    bool give_back(uint64_t phys, uint64_t bytes) {
        const std::lock_guard lock(mutex_);
        const auto after = owned_.upper_bound(phys);
        if (after == owned_.begin() || phys + bytes > std::prev(after)->second) return false;
        insert(free_, phys, phys + bytes);
        return true;
    }

private:
    using Runs = std::map<uint64_t, uint64_t>;   // begin -> end, never touching each other

    static void insert(Runs& runs, uint64_t begin, uint64_t end) {
        auto next = runs.upper_bound(begin);
        if (next != runs.begin() && std::prev(next)->second >= begin) {
            --next;
            begin = next->first;
            end = std::max(end, next->second);
            next = runs.erase(next);
        }
        while (next != runs.end() && next->first <= end) {
            end = std::max(end, next->second);
            next = runs.erase(next);
        }
        runs.emplace(begin, end);
    }
    void erase(uint64_t begin, uint64_t end) {
        const auto run = std::prev(free_.upper_bound(begin));
        const Piece old = *run;
        free_.erase(run);
        if (old.first < begin) free_.emplace(old.first, begin);
        if (end < old.second) free_.emplace(end, old.second);
    }

    std::mutex mutex_;
    Runs owned_, free_;
};

}   // namespace prosper
