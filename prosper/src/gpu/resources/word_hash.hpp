#pragma once

// A fast 64-bit hash of a word stream, for finding a shader module or a buffer's earlier copy.
// Four independent lanes: one lane over single words cost 5% of Syberia's submit thread. It selects
// a candidate; whoever reuses the candidate compares the words.
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace prosper::gpu {

inline uint64_t hash_buffer_words(const uint32_t* words, size_t count) {
    if (!words || !count) return 0;
    uint64_t h0 = 1469598103934665603ull;
    uint64_t h1 = 0xcbf29ce484222325ull;
    uint64_t h2 = 0x100000001b3ull;
    uint64_t h3 = 0x9e3779b97f4a7c15ull;
    constexpr uint64_t prime = 1099511628211ull;

    const size_t qcount = count / 2;
    size_t i = 0;
    for (; i + 4 <= qcount; i += 4) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, words + (i + 0) * 2, sizeof(uint64_t));
        std::memcpy(&w1, words + (i + 1) * 2, sizeof(uint64_t));
        std::memcpy(&w2, words + (i + 2) * 2, sizeof(uint64_t));
        std::memcpy(&w3, words + (i + 3) * 2, sizeof(uint64_t));
        h0 = (h0 ^ w0) * prime;
        h1 = (h1 ^ w1) * prime;
        h2 = (h2 ^ w2) * prime;
        h3 = (h3 ^ w3) * prime;
    }
    uint64_t hash = h0 ^ (h1 * prime) ^ (h2 * 0x9e3779b97f4a7c15ull) ^ (h3 * 0x517cc1b727220a95ull);
    for (; i < qcount; ++i) {
        uint64_t w;
        std::memcpy(&w, words + i * 2, sizeof(uint64_t));
        hash = (hash ^ w) * prime;
    }
    if (count & 1) { hash = (hash ^ words[count - 1]) * prime; }
    return hash;
}

}   // namespace prosper::gpu
