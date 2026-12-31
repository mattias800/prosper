// Two contents get the same fingerprint only when they are the same.
#include "shared/live/content_fingerprint.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace {
using prosper::frontend::ContentFingerprint;
using prosper::frontend::ContentFingerprinter;

ContentFingerprint of(const std::vector<uint8_t>& bytes, size_t part = SIZE_MAX) {
    ContentFingerprinter all;
    for (size_t at = 0; at < bytes.size(); at += std::min(part, bytes.size() - at))
        all.add(bytes.data() + at, std::min(part, bytes.size() - at));
    return all.result();
}

TEST(ContentFingerprint, EveryBitCounts) {
    for (const bool zeros : {true, false}) {
        std::vector<uint8_t> bytes(200);
        // NOLINTNEXTLINE(bugprone-random-generator-seed): the same cases every time
        std::mt19937 random(7);
        if (!zeros)
            for (uint8_t& byte : bytes) byte = static_cast<uint8_t>(random());
        std::set<std::pair<uint64_t, uint64_t>> seen;
        const auto add = [&] {
            const ContentFingerprint print = of(bytes);
            return seen.insert({print.low, print.high}).second;
        };
        EXPECT_TRUE(add());
        for (size_t bit = 0; bit < bytes.size() * 8; ++bit) {
            bytes[bit / 8] ^= static_cast<uint8_t>(1u << bit % 8);
            EXPECT_TRUE(add()) << bit;
            bytes[bit / 8] ^= static_cast<uint8_t>(1u << bit % 8);
        }
    }
}

TEST(ContentFingerprint, LengthAndOrderCount) {
    std::set<std::pair<uint64_t, uint64_t>> seen;
    for (size_t bytes = 0; bytes < 300; ++bytes) {
        const ContentFingerprint print = of(std::vector<uint8_t>(bytes));
        EXPECT_TRUE(seen.insert({print.low, print.high}).second) << bytes << " zeros";
    }
    std::vector<uint8_t> two(64);
    two[0] = 1;
    std::vector<uint8_t> swapped(64);
    swapped[32] = 1;
    EXPECT_NE(of(two), of(swapped));
}

TEST(ContentFingerprint, PartsMakeNoDifference) {
    std::vector<uint8_t> bytes(1000);
    // NOLINTNEXTLINE(bugprone-random-generator-seed): the same cases every time
    std::mt19937 random(8);
    for (uint8_t& byte : bytes) byte = static_cast<uint8_t>(random());
    EXPECT_EQ(of(bytes), of(bytes, 32));
    EXPECT_EQ(of(bytes), of(bytes, 256));
}
}   // namespace
