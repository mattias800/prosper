// The source of a GPU copy, where a renderer-owned volume once lay.
//
// Silent Hill 2 copies its distance-field streaming requests out of memory a volume used earlier.
// The copy was dropped, and the game read its own allocator's block header as a list of requests.
#include "shared/live/target_byte_reader.hpp"

#include "fixtures/deferred_result_mapping.hpp"
#include "gpu/texture/tile.hpp"
#include "hle/dispatch/dispatch.hpp"

#include <cstdint>
#include <cstring>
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
    EXPECT_EQ(drains_, 3) << "the write back is applied before the bytes are judged again";
}

TEST_F(TargetByteReader, OnlyACopyOfATargetWaitsForTheDrawing) {
    static int finished;
    finished = 0;
    prosper::gpu::set_deferred_graphics_retirer([] { ++finished; });
    publisher(true);
    (void)read(kBuffer, kBufferBytes);   // writes the volume back
    EXPECT_EQ(finished, 1) << "a volume's bytes";
    constexpr uint64_t kFlat = 0x100000000ull, kFlatBytes = 64ull * 64 * 4;
    RttSurf& flat = cache_[kFlat];
    flat.w = flat.h = 64;
    flat.format = VK_FORMAT_R8G8B8A8_UNORM;
    EXPECT_EQ(read(kFlat + kFlatBytes, 256), LiveTargetByteReadResult::NotFound);
    EXPECT_EQ(finished, 1) << "the bytes behind it";
    (void)read(kFlat + kFlatBytes - 256, 256);
    EXPECT_EQ(finished, 2) << "its last bytes";
    prosper::gpu::set_deferred_graphics_retirer(nullptr);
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

// The game's own memory with a target of 9x1 texels in it, as Khazan has one in a pool.
class DrawnTargetCopy : public ::testing::Test {
protected:
    static constexpr uint32_t kBlock = 0x10000;
    static constexpr uint32_t kBytes = 0x20000;
    static void SetUpTestSuite() { prosper::register_builtin_hle(); }
    void SetUp() override {
        const auto alloc = prosper::Hle::lookup(prosper::nid_hash("sceKernelAllocateDirectMemory"));
        const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapDirectMemory"));
        ASSERT_TRUE(alloc && map);
        ASSERT_EQ(
            alloc(0, 0x200000000ull, kBytes, kBlock, 0, reinterpret_cast<uint64_t>(&physical_)),
            0u);
        ASSERT_EQ(map(reinterpret_cast<uint64_t>(&base_), kBytes, 2, 0, physical_, kBlock), 0u);
        ASSERT_NE(base_, 0u);
        guest_ = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(base_));
        std::memset(guest_, 0x11, kBytes);
    }
    void TearDown() override {
        cache_.clear();
        if (!base_) return;
        prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap"))(base_, kBytes, 0, 0, 0, 0);
        prosper::Hle::lookup(prosper::nid_hash("sceKernelReleaseDirectMemory"))(physical_, kBytes,
                                                                                0, 0, 0, 0);
    }
    void draw(uint64_t at, uint32_t width, uint32_t height, uint8_t value, uint32_t tile = 27) {
        RttSurf& target = cache_[at];
        target.w = width;
        target.h = height;
        target.format = VK_FORMAT_R8G8B8A8_UNORM;
        target.written_as(VK_FORMAT_R8G8B8A8_UNORM);
        std::vector<uint8_t> texels(size_t{width} * height * 4);
        for (size_t i = 0; i < texels.size(); ++i)
            texels[i] = static_cast<uint8_t>(value + i / 4 % 64);
        target.rgba = std::make_shared<const std::vector<uint8_t>>(std::move(texels));
        note_target_guest_layout(at, target, {at, width, height, tile, 4});
    }
    // The copied bytes, whichever side has them.
    std::vector<uint8_t> copy(uint64_t from, uint32_t bytes) {
        std::vector<uint8_t> out;
        const auto result = read_target_bytes(cache_, from, bytes, out, [] {});
        EXPECT_NE(result, LiveTargetByteReadResult::InvalidRange);
        if (result == LiveTargetByteReadResult::NotFound) {
            const auto* first = reinterpret_cast<const uint8_t*>(from);
            out.assign(first, first + bytes);
        }
        return out;
    }
    prosper::test::GuestFaultHandler faults_;
    uint8_t* guest_ = nullptr;
    uint64_t base_ = 0, physical_ = 0;
    RttCache cache_;
};

TEST_F(DrawnTargetCopy, ACopyHasTheTargetInTheGuestsTiling) {
    draw(base_, 16, 16, 0x40);
    std::vector<uint8_t> expected(kBlock, 0x11);
    prosper::gpu::tile_surface(expected.data(), cache_.at(base_).rgba->data(), 16, 16, 27, 0, 4);
    EXPECT_EQ(copy(base_, kBlock), expected);
    expected.resize(kBytes, 0x11);
    EXPECT_EQ(copy(base_, 2 * kBlock), expected) << "a copy may reach past the target";
    EXPECT_EQ(copy(base_ + 256, 512),
              std::vector<uint8_t>(expected.begin() + 256, expected.begin() + 768));
    EXPECT_EQ(guest_[0], 0x11) << "the game's memory is not touched";
}

TEST_F(DrawnTargetCopy, ACopyStartsBeforeTheTarget) {
    draw(base_ + kBlock, 16, 16, 0x40);
    const auto bytes = copy(base_, 2 * kBlock);
    EXPECT_EQ(bytes[0], 0x11);
    EXPECT_EQ(bytes[kBlock], 0x40);
}

TEST_F(DrawnTargetCopy, MemoryTheGameWroteAfterTheDrawIsWhatItCopies) {
    draw(base_, 9, 1, 0x40);
    if (!cache_.at(base_).drawn->since_drawn) GTEST_SKIP() << "no write watches here";
    std::memset(guest_, 0x77, kBlock);
    EXPECT_EQ(copy(base_, kBlock), std::vector<uint8_t>(kBlock, 0x77));
    draw(base_, 9, 1, 0x40);
    EXPECT_EQ(copy(base_, 4), std::vector<uint8_t>(4, 0x40)) << "drawn again";
}

TEST_F(DrawnTargetCopy, TheTargetDrawnLastLiesOnTop) {
    draw(base_ + kBlock, 16, 16, 0x40);
    draw(base_, 128, 256, 0x80);   // two blocks
    EXPECT_EQ(copy(base_ + kBlock, 4), std::vector<uint8_t>(4, 0x80));
    draw(base_ + kBlock, 16, 16, 0x40);
    EXPECT_EQ(copy(base_ + kBlock, 4), std::vector<uint8_t>(4, 0x40));
}

TEST_F(DrawnTargetCopy, ALinearTargetHasPaddedRows) {
    draw(base_, 9, 2, 0x40, 0);
    const auto bytes = copy(base_, 512);
    EXPECT_EQ(bytes[0], 0x40);
    EXPECT_EQ(bytes[36], 0x11);
    EXPECT_EQ(bytes[256], 0x49);
}

TEST_F(DrawnTargetCopy, ABgraTargetIsCopiedInItsOwnOrder) {
    draw(base_, 1, 1, 0);
    RttSurf& target = cache_.at(base_);
    target.guest_format = VK_FORMAT_B8G8R8A8_UNORM;
    target.rgba = std::make_shared<const std::vector<uint8_t>>(std::vector<uint8_t>{1, 2, 3, 4});
    EXPECT_EQ(copy(base_, 4), (std::vector<uint8_t>{3, 2, 1, 4}));
    target.guest_format = VK_FORMAT_B8G8R8A8_UINT;
    EXPECT_EQ(copy(base_, 4), (std::vector<uint8_t>{3, 2, 1, 4}));
}

TEST_F(DrawnTargetCopy, LevelsOfOneTailShareTheirBlock) {
    draw(base_, 8, 8, 0x40);
    draw(base_ + 0x100, 4, 4, 0x80);
    note_target_guest_layout(base_, cache_.at(base_), {base_, 8, 8, 27, 4, 64, 0, true, true});
    note_target_guest_layout(base_ + 0x100, cache_.at(base_ + 0x100),
                             {base_, 4, 4, 27, 4, 0, 64, true, true});
    std::vector<uint8_t> expected(kBlock, 0x11);
    prosper::gpu::tile_surface_level(expected.data(), kBlock, cache_.at(base_).rgba->data(), 8, 8,
                                     27, 4, 64, 0);
    prosper::gpu::tile_surface_level(expected.data(), kBlock, cache_.at(base_ + 0x100).rgba->data(),
                                     4, 4, 27, 4, 0, 64);
    EXPECT_EQ(copy(base_, kBlock), expected);
}

TEST_F(DrawnTargetCopy, AResolveDestinationHasItsOwnRecord) {
    draw(base_, 16, 16, 0x40);
    cache_[base_ + kBlock] = cache_.at(base_);
    note_target_guest_layout(base_ + kBlock, cache_.at(base_ + kBlock),
                             {base_ + kBlock, 16, 16, 27, 4});
    if (!cache_.at(base_).drawn->since_drawn) GTEST_SKIP() << "no write watches here";
    std::memset(guest_, 0x77, kBlock);
    EXPECT_EQ(copy(base_, 4), std::vector<uint8_t>(4, 0x77)) << "the source was overwritten";
    EXPECT_EQ(copy(base_ + kBlock, 4), std::vector<uint8_t>(4, 0x40)) << "the destination was not";
}

TEST_F(DrawnTargetCopy, MemoryThatComputeWroteIsCurrent) {
    draw(base_, 16, 16, 0x40);
    cache_.at(base_).guest_memory_current = true;
    EXPECT_EQ(copy(base_, 4), std::vector<uint8_t>(4, 0x11));
}

// Without a watch nothing says whether the target is still the newest version of its bytes.
TEST_F(DrawnTargetCopy, OnlyACopyOfItsOwnBytesTakesATargetWithoutAWatch) {
    draw(base_ + 256, 9, 2, 0x40, 0);   // 512 bytes: no page of its own
    ASSERT_FALSE(cache_.at(base_ + 256).drawn->since_drawn);
    EXPECT_EQ(copy(base_ + 256, 4), std::vector<uint8_t>(4, 0x40));
    EXPECT_EQ(copy(base_, 1024), std::vector<uint8_t>(1024, 0x11));
}

TEST_F(DrawnTargetCopy, ATargetThatCannotBeReadDropsOnlyACopyOfItself) {
    draw(base_, 16, 16, 0x40);
    cache_.at(base_).w = 8;   // rendered at half size
    std::vector<uint8_t> out;
    const auto read = [&](uint64_t bytes) {
        return read_target_bytes(cache_, base_, static_cast<uint32_t>(bytes), out, [] {});
    };
    EXPECT_EQ(read(kBlock), LiveTargetByteReadResult::InvalidRange);
    EXPECT_EQ(copy(base_, kBytes), std::vector<uint8_t>(kBytes, 0x11));
    draw(base_, 16, 16, 0x40);
    cache_.at(base_).rgba.reset();   // a clear by metadata is still to be applied
    EXPECT_EQ(read(4), LiveTargetByteReadResult::InvalidRange);
}

TEST_F(DrawnTargetCopy, ANewerTargetReplacesOneThatCannotBeRead) {
    draw(base_ + kBlock, 16, 16, 0x40);
    cache_.at(base_ + kBlock).w = 8;
    draw(base_, 128, 256, 0x80);
    EXPECT_EQ(copy(base_ + kBlock, 4), std::vector<uint8_t>(4, 0x80));
}

// Silent Hill 2 draws a target where a volume was, puts a buffer behind the volume's part of it, and
// copies a list out of the rest to read it on the CPU. The volume's claim kept the dead target.
TEST_F(DrawnTargetCopy, AWriteReplacesATargetThatWasDrawnInAVolumesPlace) {
    g_ever_volume_target = true;
    RttSurf& target = cache_[base_];
    target.w = target.h = target.volume_depth = 16;
    target.gpu_valid = true;
    settle_volume_guest_footprint(base_, target, true, uint64_t{4} * kBlock, true);
    target.volume_depth = 0;
    draw(base_, 128, 256, 0x40);
    note_2d_target_over_volumes(cache_, base_, kBytes);
    EXPECT_EQ(copy(base_, 4), std::vector<uint8_t>(4, 0x40));
    invalidate_cpu_rtt_guest_write(cache_, base_ + kBytes + 0x1000, 0x1000);
    EXPECT_EQ(copy(base_, 4), std::vector<uint8_t>(4, 0x40)) << "a write beside it takes nothing";
    invalidate_cpu_rtt_guest_write(cache_, base_ + kBlock + 0x1000, 0x1000);
    ASSERT_TRUE(cache_.contains(base_)) << "its record of the volume stays";
    EXPECT_EQ(copy(base_, 4), std::vector<uint8_t>(4, 0x11));
    draw(base_, 128, 256, 0x40);
    EXPECT_EQ(copy(base_, 4), std::vector<uint8_t>(4, 0x40)) << "drawn again";
    g_volume_targets.clear();
    g_ever_volume_target = false;
}
