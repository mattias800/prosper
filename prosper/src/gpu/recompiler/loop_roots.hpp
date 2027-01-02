// The loop assumptions behind a word: a small sorted set of keys that is copied far more often than it
// is changed. Every mark of every register carries two, and a region join or a loop copies all marks. Copies
// therefore share their keys, and a set is written to only while nobody else holds it.
//
// The parts of std::set's interface that the marks use, with its iteration order.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

namespace prosper::gpu {
class LoopRoots {
public:
    using value_type = uint64_t;
    using const_iterator = const uint64_t*;
    using iterator = const_iterator;

    LoopRoots() = default;
    LoopRoots(std::initializer_list<uint64_t> keys) { insert(keys.begin(), keys.end()); }
    template <typename It>
    LoopRoots(It first, It last) {
        insert(first, last);
    }

    bool empty() const { return !keys_; }
    size_t size() const { return keys_ ? keys_->size() : 0; }
    const_iterator begin() const { return keys_ ? keys_->data() : nullptr; }
    const_iterator end() const { return keys_ ? keys_->data() + keys_->size() : nullptr; }
    bool contains(uint64_t key) const { return std::binary_search(begin(), end(), key); }
    size_t count(uint64_t key) const { return contains(key) ? 1 : 0; }
    void clear() { keys_.reset(); }

    // Every change moves the keys: no iterator survives one.
    std::pair<const_iterator, bool> insert(uint64_t key) {
        const auto at = std::lower_bound(begin(), end(), key);
        if (at != end() && *at == key) return {at, false};
        const auto index = at - begin();
        Keys& keys = own();
        keys.insert(keys.begin() + index, key);
        return {begin() + index, true};
    }
    void insert(const LoopRoots& more) {
        if (more.empty() || more.keys_ == keys_) return;
        if (empty()) {
            keys_ = more.keys_;
            return;
        }
        if (std::includes(begin(), end(), more.begin(), more.end())) return;
        if (std::includes(more.begin(), more.end(), begin(), end())) {
            keys_ = more.keys_;
            return;
        }
        auto both = std::make_shared<Keys>();
        both->reserve(size() + more.size());
        std::set_union(begin(), end(), more.begin(), more.end(), std::back_inserter(*both));
        keys_ = std::move(both);
    }
    template <typename It>
    void insert(It first, It last) {
        for (; first != last; ++first) insert(static_cast<uint64_t>(*first));
    }
    size_t erase(uint64_t key) {
        const auto at = std::lower_bound(begin(), end(), key);
        if (at == end() || *at != key) return 0;
        const auto index = at - begin();
        if (size() == 1) {
            clear();
            return 1;
        }
        Keys& keys = own();
        keys.erase(keys.begin() + index);
        return 1;
    }

    template <typename Predicate>
    friend size_t erase_if(LoopRoots& roots, Predicate unwanted) {
        // Asks about each key once, in order: the predicate may note what it drops.
        Keys kept;
        std::ranges::copy_if(roots, std::back_inserter(kept),
                             [&](uint64_t key) { return !unwanted(key); });
        const size_t dropped = roots.size() - kept.size();
        if (kept.empty())
            roots.clear();
        else if (dropped)
            roots.keys_ = std::make_shared<Keys>(std::move(kept));
        return dropped;
    }

    friend bool operator==(const LoopRoots& a, const LoopRoots& b) {
        return a.keys_ == b.keys_ || std::equal(a.begin(), a.end(), b.begin(), b.end());
    }
    friend bool operator<(const LoopRoots& a, const LoopRoots& b) {
        return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end());
    }

private:
    using Keys = std::vector<uint64_t>;
    // This set's keys, held by nobody else. One thread translates a program, so no copy appears meanwhile.
    Keys& own() {
        if (!keys_)
            keys_ = std::make_shared<Keys>();
        else if (keys_.use_count() != 1)
            keys_ = std::make_shared<Keys>(*keys_);
        return *keys_;
    }
    std::shared_ptr<Keys> keys_;   // null for the empty set, never an empty vector
};
}   // namespace prosper::gpu
