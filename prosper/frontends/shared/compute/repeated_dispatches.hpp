#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace prosper::frontend {

// What a buffer holds when a dispatch starts: the number of its contents, for one the cache keeps,
// or its bytes. Two equal numbers are the same bytes.
struct DispatchBufferState {
    uint64_t generation = 0;   // 0: compare the bytes
    std::span<const uint8_t> bytes;
};

// Dispatches that changed nothing, and what they started from.
//
// A shader is a function of its program, its constants and the buffers it can reach. If all of those
// are as they were in a run that left every output as it found it, another run does the same: nothing.
// Outputs are part of what is compared, so a shader that adds to its output is never one of these.
class RepeatedDispatches {
public:
    struct State {
        std::vector<uint64_t> generations;
        std::vector<uint8_t> bytes;
        size_t cost() const { return generations.size() * sizeof(uint64_t) + bytes.size(); }
    };

    // The bytes of one dispatch that are worth comparing, and of all of them with their keys.
    static constexpr size_t kDispatchBytes = 1u << 20;
    static constexpr size_t kTotalBytes = 64u << 20;
    static constexpr size_t kDispatches = 8192;

    explicit RepeatedDispatches(size_t total_bytes = kTotalBytes, size_t dispatches = kDispatches)
        : total_bytes_(total_bytes), dispatches_(dispatches) {}

    // `key` names everything but the contents. True: running it would change nothing.
    bool repeats(std::string_view key, std::span<const DispatchBufferState> buffers) {
        Entry& entry = touch(key);
        if (entry.known && matches(entry.state, buffers)) {
            entry.misses = 0;
            return true;
        }
        if (entry.misses != UINT32_MAX) ++entry.misses;
        return false;
    }

    // Whether the state it starts from should be copied, after repeats() said no. Not the first time:
    // many come once, with constants or addresses of their own. And seldom for one that never repeats.
    bool worth_copying(std::string_view key) const {
        const auto found = index_.find(key);
        if (found == index_.end()) return false;
        const uint32_t misses = found->second->misses;
        return (misses >= 2 && misses <= 5) || misses % 16 == 0;
    }

    static State copy(std::span<const DispatchBufferState> buffers) {
        State state;
        size_t bytes = 0;
        for (const auto& buffer : buffers)
            if (!buffer.generation) bytes += buffer.bytes.size();
        state.bytes.reserve(bytes);
        for (const auto& buffer : buffers) {
            state.generations.push_back(buffer.generation);
            if (!buffer.generation)
                state.bytes.insert(state.bytes.end(), buffer.bytes.begin(), buffer.bytes.end());
        }
        return state;
    }

    // It ran from `state` and left every output as it was.
    void changed_nothing(std::string_view key, State state) {
        Entry& entry = touch(key);
        bytes_ -= entry.state.cost();
        entry.state = std::move(state);
        entry.known = true;
        bytes_ += entry.state.cost();
        while (bytes_ > total_bytes_) drop_oldest();
    }

    size_t size() const { return entries_.size(); }
    size_t bytes() const { return bytes_; }

private:
    struct Entry {
        std::string key;
        State state;
        bool known = false;
        uint32_t misses = 0;
    };

    static bool matches(const State& state, std::span<const DispatchBufferState> buffers) {
        if (state.generations.size() != buffers.size()) return false;
        // The numbers first: they cost nothing.
        size_t bytes = 0;
        for (size_t i = 0; i < buffers.size(); ++i) {
            if (state.generations[i] != buffers[i].generation) return false;
            if (!buffers[i].generation) bytes += buffers[i].bytes.size();
        }
        if (bytes != state.bytes.size()) return false;
        const uint8_t* known = state.bytes.data();
        for (const auto& buffer : buffers) {
            if (buffer.generation || buffer.bytes.empty()) continue;
            if (std::memcmp(known, buffer.bytes.data(), buffer.bytes.size()) != 0) return false;
            known += buffer.bytes.size();
        }
        return true;
    }

    Entry& touch(std::string_view key) {
        if (const auto found = index_.find(key); found != index_.end()) {
            entries_.splice(entries_.begin(), entries_, found->second);
            return entries_.front();
        }
        while (!entries_.empty() && entries_.size() >= dispatches_) drop_oldest();
        entries_.push_front(Entry{std::string(key), {}, false, 0});
        index_.emplace(entries_.front().key, entries_.begin());
        bytes_ += key.size();
        while (bytes_ > total_bytes_ && entries_.size() > 1) drop_oldest();
        return entries_.front();
    }

    void drop_oldest() {
        bytes_ -= entries_.back().state.cost() + entries_.back().key.size();
        index_.erase(entries_.back().key);
        entries_.pop_back();
    }

    size_t total_bytes_, dispatches_, bytes_ = 0;
    std::list<Entry> entries_;   // the last used one first
    std::unordered_map<std::string_view, std::list<Entry>::iterator> index_;
};

}   // namespace prosper::frontend
