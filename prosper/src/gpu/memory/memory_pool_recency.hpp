// Which sizes a pool of device memory has not used for the longest time.
//
// A pool of exact sizes that turns away what does not fit keeps the sizes that came first. When a
// title's scene changes, those are sizes nobody asks for again, and every size in use goes back to
// the driver on release and is allocated anew on the next request.
#pragma once
#include <cstdint>
#include <unordered_map>

namespace prosper::gpu {

template <class Key, class Hash>
class MemoryPoolRecency {
public:
    void touch(const Key& key) { last_use_[key] = ++clock_; }

    // Free idle allocations, least recently used size first, until `fits()`. `available` maps a key
    // to its idle allocations; `evict(key, allocation)` frees one and updates the pool's totals.
    // Stops at `incoming`'s own size: everything still idle is then used more recently than it.
    template <class Available, class Fits, class Evict>
    bool make_room(Available& available, const Key& incoming, Fits&& fits, Evict&& evict) {
        while (!fits()) {
            auto coldest = available.end();
            uint64_t oldest = UINT64_MAX;
            for (auto it = available.begin(); it != available.end(); ++it) {
                const auto used = last_use_.find(it->first);
                const uint64_t when = used == last_use_.end() ? 0 : used->second;
                if (it->second.empty() || when >= oldest) continue;
                coldest = it;
                oldest = when;
            }
            if (coldest == available.end() || coldest->first == incoming) return false;
            const Key key = coldest->first;
            const auto allocation = coldest->second.back();
            coldest->second.pop_back();
            if (coldest->second.empty()) {
                available.erase(coldest);
                last_use_.erase(key);
            }
            evict(key, allocation);
        }
        return true;
    }

private:
    uint64_t clock_ = 0;
    std::unordered_map<Key, uint64_t, Hash> last_use_;
};

}   // namespace prosper::gpu
