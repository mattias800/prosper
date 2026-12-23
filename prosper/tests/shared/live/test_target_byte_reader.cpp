// The source of a GPU copy, where a renderer-owned volume once lay.
//
// Silent Hill 2 copies its distance-field streaming requests out of memory a volume used earlier.
// The copy was dropped, and the game read its own allocator's block header as a list of requests.
#include "shared/live/target_byte_reader.hpp"

#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

namespace {
using namespace prosper::frontend;
using prosper::gpu::LiveTargetByteReadResult;
using prosper::gpu::VolumePublication;

constexpr uint64_t kVolume = 0x601de50000ull, kVolumeBytes = 4ull << 20;
constexpr uint64_t kBuffer = kVolume + 0x100000;
constexpr uint32_t kBufferBytes = 0x7ffc;

class TargetByteReader : public ::testing::Test {
protected:
    void SetUp() override {
        g_ever_volume_target = true;
        RttSurf& volume = cache_[kVolume];
        volume.w = volume.h = volume.volume_depth = 64;
        volume.gpu_valid = true;
        settle_volume_guest_footprint(kVolume, volume, true, kVolumeBytes, true);
    }
    void TearDown() override {
        prosper::gpu::set_renderer_volume_publisher({});
        g_volume_targets.clear();
        g_ever_volume_target = false;
    }
    LiveTargetByteReadResult read(uint64_t address, uint32_t bytes) {
        output_.clear();
        return read_target_bytes(cache_, address, bytes, output_, [&] { ++drains_; });
    }
    // The publisher of a renderer that can write the volume back, or cannot.
    void publisher(bool writes_back) {
        prosper::gpu::set_renderer_volume_publisher([this, writes_back](uint64_t, uint64_t) {
            ++publications_;
            if (!writes_back) return VolumePublication::NoRendererImage;
            cache_.erase(kVolume);
            return VolumePublication::Published;
        });
    }
    RttCache cache_;
    std::vector<uint8_t> output_;
    int drains_ = 0, publications_ = 0;
};
}   // namespace

TEST_F(TargetByteReader, ACopyReadsWhatALaterWritePutThere) {
    publisher(false);
    invalidate_cpu_rtt_guest_write(cache_, kBuffer, kBufferBytes);
    EXPECT_EQ(read(kBuffer, kBufferBytes), LiveTargetByteReadResult::NotFound)
        << "guest memory is current there";
    EXPECT_EQ(publications_, 0) << "the volume does not own these bytes";
    EXPECT_EQ(read(kBuffer, kBufferBytes + 4), LiveTargetByteReadResult::InvalidRange)
        << "one dword more is still the volume's";
}

TEST_F(TargetByteReader, AVolumeIsWrittenBackForACopyOfItsBytes) {
    publisher(true);
    EXPECT_EQ(read(kBuffer, kBufferBytes), LiveTargetByteReadResult::NotFound);
    EXPECT_EQ(publications_, 1);
    EXPECT_EQ(drains_, 2) << "the write back is applied before the bytes are judged again";
}

TEST_F(TargetByteReader, ACopyOfBytesTheRendererCannotWriteBackIsRefused) {
    publisher(false);
    EXPECT_EQ(read(kBuffer, kBufferBytes), LiveTargetByteReadResult::InvalidRange);
    EXPECT_EQ(publications_, 1);
    prosper::gpu::set_renderer_volume_publisher({});
    EXPECT_EQ(read(kVolume, 4), LiveTargetByteReadResult::InvalidRange);
}

TEST_F(TargetByteReader, TheFirstSliceOfAVolumeIsNoGuestImage) {
    RttSurf& volume = cache_.at(kVolume);
    volume.rgba = std::make_shared<const std::vector<uint8_t>>(
        64u * 64u * prosper::test::backend_color_bytes_per_pixel(volume.format), uint8_t{0xaa});
    invalidate_cpu_rtt_guest_write(cache_, kVolume + 0x100, 0x100);
    EXPECT_EQ(read(kVolume + 0x100, 0x100), LiveTargetByteReadResult::NotFound);
    EXPECT_TRUE(output_.empty());
}

TEST_F(TargetByteReader, AColourTargetStillGivesItsPixels) {
    cache_.erase(kVolume);
    constexpr uint64_t kTarget = 0x700000000ull;
    RttSurf& target = cache_[kTarget];
    target.w = target.h = 4;
    target.format = VK_FORMAT_R8G8B8A8_UNORM;
    const uint32_t bytes = 64u;
    target.rgba = std::make_shared<const std::vector<uint8_t>>(bytes, uint8_t{0x5b});
    EXPECT_EQ(read(kTarget + 4, 8), LiveTargetByteReadResult::Success);
    EXPECT_EQ(output_, std::vector<uint8_t>(8, 0x5b));
    EXPECT_EQ(read(kTarget + 4, bytes), LiveTargetByteReadResult::InvalidRange);
}
