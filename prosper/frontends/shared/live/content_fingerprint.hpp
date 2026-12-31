#pragma once
// 128 bits that say whether guest memory holds what it held before. A write watch reports a page that
// was written, also when the game or prosper wrote the same bytes again.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace prosper::frontend {
struct ContentFingerprint {
    uint64_t low = 0, high = 0;
    bool operator==(const ContentFingerprint&) const = default;
};

// Feed it blocks of a multiple of kStep bytes; only the last may have another size.
class ContentFingerprinter {
public:
    static constexpr size_t kStep = 32;

    void add(const uint8_t* data, size_t bytes) {
        size_t at = 0;
        for (; at + kStep <= bytes; at += kStep) step(data + at);
        if (at < bytes) {
            std::array<uint8_t, kStep> rest{};
            std::memcpy(rest.data(), data + at, bytes - at);
            step(rest.data());
        }
        total_ += bytes;
    }
    ContentFingerprint result() const {
        return {fold(a_ ^ total_, b_ ^ kKeys[0]), fold(b_ ^ kKeys[1], a_ + total_)};
    }

private:
    static constexpr std::array<uint64_t, 4> kKeys{0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full,
                                                   0x165667b19e3779f9ull, 0xd6e8feb86659fd93ull};
    __extension__ typedef unsigned __int128 Product;
    // Both halves of the 128-bit product, combined.
    static uint64_t fold(uint64_t a, uint64_t b) {
        const Product product = static_cast<Product>(a) * b;
        return static_cast<uint64_t>(product) ^ static_cast<uint64_t>(product >> 64u);
    }
    void step(const uint8_t* from) {
        std::array<uint64_t, 4> words;
        std::memcpy(words.data(), from, kStep);
        // Adding the state after the product keeps a zero factor from forgetting what came before.
        a_ = rotate(a_, 23) * kKeys[2] + fold(words[0] ^ kKeys[0], words[1] ^ kKeys[1] ^ a_);
        b_ = rotate(b_, 29) * kKeys[3] + fold(words[2] ^ kKeys[2], words[3] ^ kKeys[3] ^ b_) +
             words[0] + rotate(words[1], 32);
        a_ ^= words[2] + rotate(words[3], 32);
    }
    static uint64_t rotate(uint64_t value, unsigned by) {
        return value << by | value >> (64u - by);
    }

    uint64_t a_ = kKeys[1], b_ = kKeys[2], total_ = 0;
};
}   // namespace prosper::frontend
