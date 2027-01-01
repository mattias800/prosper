// A kept image is filled again without a comparison when prosper wrote its bytes since it was valid.
#include "gpu/diagnostics/recent_guest_writes.hpp"
#include "shared/live/image_rewrites.hpp"

#include <gtest/gtest.h>

namespace {
using prosper::frontend::ImageRewrites;
using prosper::frontend::ImageValidation;
using prosper::gpu::note_recent_guest_write;

constexpr uint64_t kImage = 0x7000'0000'0000, kBytes = 0x10000;

ImageValidation valid_now() {
    note_recent_guest_write(0x1000, 4, "test", false);   // place 0 is "never"
    ImageValidation valid;
    valid = prosper::gpu::guest_gpu_write_snapshot();
    return valid;
}
void write(uint64_t address, uint64_t bytes, bool preserving = false) {
    note_recent_guest_write(address, bytes, "test", preserving);
}

TEST(ImageRewrites, OnlyAWriteSinceItWasValidCounts) {
    write(kImage, kBytes);
    ImageRewrites rewrites;
    ImageValidation valid = valid_now();
    EXPECT_FALSE(rewrites.written_again(valid, kImage, kBytes));
    write(kImage - 0x100, 0x100);
    write(kImage + kBytes, 0x100);
    write(kImage, kBytes, /*preserving=*/true);
    EXPECT_FALSE(rewrites.written_again(valid, kImage, kBytes));
    write(kImage + kBytes - 4, 4);
    EXPECT_TRUE(rewrites.written_again(valid, kImage, kBytes));
    // Nothing made the image valid in between, so it is still out of date.
    EXPECT_TRUE(rewrites.written_again(valid, kImage, kBytes));
}

TEST(ImageRewrites, AnImageNobodyKnowsToBeValidIsCompared) {
    ImageRewrites rewrites;
    ImageValidation never;
    write(kImage, kBytes);
    EXPECT_FALSE(rewrites.written_again(never, kImage, kBytes));
    EXPECT_EQ(never.serial, 0u);
}

TEST(ImageRewrites, ASecondUseBetweenTwoWritesDoesNotEndTheHabit) {
    ImageRewrites rewrites;
    ImageValidation valid = valid_now();
    write(kImage, kBytes);
    EXPECT_TRUE(rewrites.written_again(valid, kImage, kBytes));
    EXPECT_FALSE(rewrites.repeatedly());   // once: a copy is still kept
    valid = valid_now();
    EXPECT_FALSE(rewrites.written_again(valid, kImage, kBytes));
    write(kImage, kBytes);
    EXPECT_TRUE(rewrites.written_again(valid, kImage, kBytes));
    EXPECT_TRUE(rewrites.repeatedly());
    valid = valid_now();
    // Filled for another reason than a write of prosper: then a copy is worth it again.
    EXPECT_FALSE(rewrites.written_again(valid, kImage, kBytes));
    EXPECT_FALSE(rewrites.repeatedly());
}
}   // namespace
