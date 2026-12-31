// Which submitted work a CPU store has to wait for: gpu/memory/in_place_use.hpp.
#include "gpu/memory/in_place_use.hpp"
#include "host/memory/gpu_completion.hpp"

#include <array>
#include <atomic>
#include <gtest/gtest.h>
#include <optional>

namespace {
using prosper::gpu::InPlaceUse;
using Memory = prosper::host::DirectMemoryRun;

class InPlaceUseTest : public testing::Test {
protected:
    void SetUp() override { prosper::host::set_gpu_completion_word(&word); }
    void TearDown() override { prosper::host::set_gpu_completion_word(nullptr); }

    void use(uint64_t phys, uint64_t bytes) { uses.note(std::array{Memory{0, bytes, phys}}); }
    std::optional<uint64_t> newest(uint64_t phys, uint64_t bytes) {
        return uses.newest(std::array{Memory{0, bytes, phys}});
    }

    std::atomic<uint32_t> word{0};
    InPlaceUse uses;
};

TEST_F(InPlaceUseTest, MemoryNobodyUsesNeedsNoWait) {
    EXPECT_EQ(newest(0x10000, 0x1000), 0u);
    use(0x20000, 0x1000);
    uses.settle(7);
    EXPECT_EQ(newest(0x10000, 0x1000), 0u);
    EXPECT_EQ(newest(0x21000, 0x1000), 0u) << "the page behind it";
}

TEST_F(InPlaceUseTest, AUseCountsUntilItsWorkIsDone) {
    use(0x20000, 0x3000);
    uses.settle(7);
    EXPECT_EQ(newest(0x22ffc, 4), 7u);
    EXPECT_EQ(newest(0x1f000, 0x2000), 7u);
    word = 7;
    uses.settle(9);
    EXPECT_EQ(newest(0x22ffc, 4), 0u);
}

TEST_F(InPlaceUseTest, WorkThatIsNotSubmittedYetHasNoNumber) {
    use(0x20000, 0x1000);
    EXPECT_EQ(newest(0x20000, 4), std::nullopt);
    EXPECT_EQ(newest(0x30000, 4), 0u);
    uses.settle(3);
    use(0x20000, 0x1000);
    EXPECT_EQ(newest(0x20000, 4), std::nullopt) << "an earlier use is settled, this one is not";
}

TEST_F(InPlaceUseTest, TheNewestUseCounts) {
    use(0x20000, 0x1000);
    uses.settle(3);
    use(0x21000, 0x1000);
    uses.settle(5);
    use(0x40000, 0x1000);
    uses.settle(8);
    EXPECT_EQ(newest(0x20000, 0x1000), 3u);
    EXPECT_EQ(newest(0x20000, 0x2000), 5u);
    word = 3;
    uses.settle(8);
    EXPECT_EQ(newest(0x20000, 0x1000), 0u);
    EXPECT_EQ(newest(0x20000, 0x2000), 5u);
}

TEST_F(InPlaceUseTest, LargeUsesAreRanges) {
    constexpr uint64_t kGiB = 1ull << 30;
    use(kGiB, kGiB);
    uses.settle(4);
    EXPECT_EQ(newest(kGiB - 4, 4), 0u);
    EXPECT_EQ(newest(2 * kGiB - 4, 4), 4u);
    EXPECT_EQ(newest(2 * kGiB, 4), 0u);
    use(kGiB, kGiB);   // the same one again
    EXPECT_EQ(newest(kGiB, 4), std::nullopt);
}

TEST_F(InPlaceUseTest, MoreLargeUsesThanItKeepsCountForAllMemory) {
    constexpr uint64_t kBytes = 8ull << 20;
    for (uint64_t i = 0; i < 400; ++i) use(i * kBytes, kBytes);
    uses.settle(6);
    EXPECT_EQ(newest(399 * kBytes, 4), 6u);
    EXPECT_EQ(newest(5000 * kBytes, 4), 6u) << "no longer known apart";
    word = 6;
    use(0, kBytes);
    uses.settle(7);
    EXPECT_EQ(newest(5000 * kBytes, 4), 0u);
}

TEST_F(InPlaceUseTest, NothingIsForgottenWhenTheEpochsRunOut) {
    uses.set_epoch_for_test(UINT32_MAX);
    use(0x20000, 0x1000);
    EXPECT_EQ(newest(0x20000, 4), std::nullopt);
    uses.settle(11);
    EXPECT_EQ(newest(0x20000, 4), 11u);
    use(0x30000, 0x1000);
    uses.settle(12);
    EXPECT_EQ(newest(0x30000, 4), 12u);
    word = 11;
    uses.settle(12);
    EXPECT_EQ(newest(0x20000, 4), 0u);
    EXPECT_EQ(newest(0x30000, 4), 12u);
}
}   // namespace
