// The physical memory behind sceKernelMemoryPool*: Expand gives it, and Commit maps parts of it into
// reserved addresses.
#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <map>
#include <span>
#include <vector>

namespace prosper {

// What is free is worked out when memory is wanted: what the pool owns and nothing maps. So no way to
// unmap or replace a mapping has to report here, and a page that a second mapping still shows is not
// given away. Callers hold the guest mapping lifetime mutex.
class MemoryPool {
public:
    struct Piece {
        uint64_t phys = 0, bytes = 0;
        bool used = false;   // was given out before, so it may hold old bytes
        bool operator==(const Piece&) const = default;
    };
    struct Mapped {
        uint64_t phys = 0, bytes = 0;
    };

    bool owns_any() const { return !owned_.empty(); }
    void expand(uint64_t phys, uint64_t bytes) {
        insert(owned_, phys, phys + bytes);
        erase(used_, phys, phys + bytes);
    }
    // The guest returned the range to direct memory, which may give it to somebody else.
    void release(uint64_t phys, uint64_t bytes) { erase(owned_, phys, phys + bytes); }

    // `bytes` of it, in one piece where there is one, or nothing when that much is not free.
    // `after` is tried first: where the mapping below the new one ends, so that addresses that
    // follow each other stay one physical run, which is what a GPU binding needs.
    std::vector<Piece> take(uint64_t bytes, uint64_t after, std::span<const Mapped> mapped) {
        std::vector<Piece> taken;
        if (!bytes) return taken;
        Runs free = owned_;
        for (const Mapped& view : mapped) erase(free, view.phys, view.phys + view.bytes);
        const auto follows = free.upper_bound(after);
        if (after && follows != free.begin() && bytes <= std::prev(follows)->second &&
            after <= std::prev(follows)->second - bytes) {
            taken.push_back({after, bytes});
        } else {
            const auto whole = std::ranges::find_if(
                free, [&](const auto& run) { return run.second - run.first >= bytes; });
            if (whole != free.end()) {
                taken.push_back({whole->first, bytes});
            } else {
                uint64_t missing = bytes;
                for (const auto& [begin, end] : free) {
                    const uint64_t part = std::min(missing, end - begin);
                    taken.push_back({begin, part});
                    if (!(missing -= part)) break;
                }
                if (missing) return {};
            }
        }
        for (Piece& piece : taken) {
            const uint64_t end = piece.phys + piece.bytes;
            const auto next = used_.lower_bound(end);
            piece.used = next != used_.begin() && std::prev(next)->second > piece.phys;
            insert(used_, piece.phys, end);
        }
        return taken;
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
    static void erase(Runs& runs, uint64_t begin, uint64_t end) {
        auto run = runs.upper_bound(begin);
        if (run != runs.begin() && std::prev(run)->second > begin) --run;
        while (run != runs.end() && run->first < end) {
            const auto [old_begin, old_end] = *run;
            run = runs.erase(run);
            if (old_begin < begin) runs.emplace(old_begin, begin);
            if (end < old_end) runs.emplace(end, old_end);
        }
    }

    Runs owned_, used_;
};

}   // namespace prosper
