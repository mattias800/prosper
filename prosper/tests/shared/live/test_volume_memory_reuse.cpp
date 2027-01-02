// A renderer-owned volume whose memory the guest hands to another texture.
//
// Unreal places short-lived targets on one shared block of memory. A 64^3 lighting volume the
// renderer produced claimed its 4 MiB of guest bytes for the rest of the run, so every draw that
// sampled a depth buffer, colour target or compute result placed there later was dropped: 6,665 of
// 34,700 draws in one Sonic Racing: CrossWorlds run. The claim now ends where a later write begins.
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "shared/live/live_renderer_internal.hpp"
#include "shared/live/volume_publisher.hpp"

#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

namespace {
using namespace prosper::frontend;

constexpr uint64_t kVolume = 0x601de50000ull, kVolumeBytes = 4ull << 20;
constexpr uint64_t kReused = kVolume + 0x100000, kReusedBytes = 0x80000;

class VolumeMemoryReuse : public ::testing::Test {
protected:
    void SetUp() override {
        prosper::test::persistent_ds_cache().clear();
        g_ever_volume_target = true;
        claim();
    }
    void TearDown() override {
        prosper::test::persistent_ds_cache().clear();
        g_volume_targets.clear();
        g_ever_volume_target = false;
    }
    // The renderer writes a version of the volume.
    void claim() {
        RttSurf& volume = cache_[kVolume];
        volume.w = volume.h = volume.volume_depth = 64;
        volume.gpu_valid = true;
        settle_volume_guest_footprint(kVolume, volume, true, kVolumeBytes, true);
    }
    bool blocks(uint64_t address, uint64_t bytes, const RendererImageReader& reader = {}) {
        return unpublished_volume_blocks_read(kVolume, cache_.at(kVolume), address, bytes, reader);
    }
    // The renderer handles a volume pass at `base`: `held` says whether it now holds the result.
    void later_volume(uint64_t base, uint64_t bytes, bool held, bool proven = true) {
        RttSurf& volume = cache_[base];
        volume.w = volume.h = volume.volume_depth = 32;
        volume.gpu_valid = held;
        settle_volume_guest_footprint(base, volume, held, bytes, proven);
        note_volume_over_older_volumes(cache_, base, volume);
    }
    RttCache cache_;
};
}   // namespace

TEST_F(VolumeMemoryReuse, AVolumeKeepsReadersOffItsBytes) {
    EXPECT_TRUE(blocks(kReused, kReusedBytes));
    EXPECT_TRUE(blocks(kVolume, kVolumeBytes));
}

TEST_F(VolumeMemoryReuse, AGuestWriteTakesItsRangeAndNoMore) {
    invalidate_cpu_rtt_guest_write(cache_, kReused, kReusedBytes);
    ASSERT_TRUE(cache_.contains(kVolume));
    EXPECT_FALSE(blocks(kReused, kReusedBytes));
    EXPECT_TRUE(blocks(kReused - 1, kReusedBytes));
    EXPECT_TRUE(blocks(kReused, kReusedBytes + 1));
    EXPECT_TRUE(blocks(kVolume, kVolumeBytes)) << "the volume itself is still incomplete in memory";
}

// A game clears a volume through its compression metadata. That leaves the colour bytes as they are,
// so a texture placed on part of them can still be given them (Sonic Racing: CrossWorlds lost 4,900
// dispatches and 4,700 draws a run).
TEST_F(VolumeMemoryReuse, AMetadataWriteKeepsTheVolumesBytesForOthers) {
    std::vector<uint8_t> memory(2 * kVolumeBytes);
    const uint64_t base = (reinterpret_cast<uint64_t>(memory.data()) + 0xffff) & ~uint64_t{0xffff};
    RttSurf& volume = cache_[base];
    volume.w = volume.h = volume.volume_depth = 64;
    volume.format = volume.guest_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    volume.volume_layout = {64, 64, 64, 27, 8};
    volume.gpu_valid = true;
    settle_volume_guest_footprint(base, volume, true,
                                  prosper::gpu::tiled_volume_bytes(64, 64, 64, 27, 8), true);
    // Directly: whether heap memory aliases the volume physically is not known, and that comes first.
    invalidate_cpu_rtt_entry(cache_, cache_.find(base), LiveRttGuestWriteEffect::dcc_metadata,
                             nullptr);
    ASSERT_TRUE(cache_.contains(base));
    EXPECT_FALSE(volume.gpu_valid) << "the volume itself no longer reads as its old texels";
    EXPECT_EQ(prosper::gpu::plan_volume_publication(volume_publication_source(base, volume)),
              prosper::gpu::VolumePublication::Published);
}

TEST_F(VolumeMemoryReuse, ANewVolumeVersionTakesTheBytesBack) {
    invalidate_cpu_rtt_guest_write(cache_, kReused, kReusedBytes);
    note_2d_target_over_volumes(cache_, kReused, 0);
    claim();
    EXPECT_TRUE(blocks(kReused, kReusedBytes));
}

TEST_F(VolumeMemoryReuse, AColourTargetTakesItsFootprint) {
    note_2d_target_over_volumes(cache_, kReused, kReusedBytes);
    EXPECT_FALSE(blocks(kReused, kReusedBytes));
    EXPECT_FALSE(blocks(kReused + 0x1000, 0x1000)) << "a level or slice inside the target";
    EXPECT_TRUE(blocks(kReused + kReusedBytes, 0x1000));
}

TEST_F(VolumeMemoryReuse, AColourTargetOfUnknownSizeAnswersForAViewItsImageServes) {
    note_2d_target_over_volumes(cache_, kReused, 0);
    EXPECT_FALSE(blocks(kReused, kReusedBytes, {.color_image_serves = true}));
    EXPECT_TRUE(blocks(kReused + 0x1000, 0x1000, {.color_image_serves = true}));
    EXPECT_TRUE(blocks(kReused, kReusedBytes)) << "a reader of the bytes themselves";
}

TEST_F(VolumeMemoryReuse, ATextureLargerThanTheTargetStillNeedsTheVolumesBytes) {
    note_2d_target_over_volumes(cache_, kReused, 0x10000);
    EXPECT_FALSE(blocks(kReused, 0x10000));
    EXPECT_TRUE(blocks(kReused, 0x100000));
}

TEST_F(VolumeMemoryReuse, ALaterVolumeTakesItsFootprint) {
    later_volume(kReused, kReusedBytes, true);
    EXPECT_FALSE(blocks(kReused, kReusedBytes));
    EXPECT_FALSE(blocks(kReused + 0x1000, 0x1000));
    EXPECT_TRUE(blocks(kReused - 1, kReusedBytes))
        << "the bytes before it are still the older one's";
    EXPECT_TRUE(blocks(kReused, kReusedBytes + 1));
    const RttSurf& later = cache_.at(kReused);
    EXPECT_TRUE(unpublished_volume_blocks_read(kReused, later, kReused, kReusedBytes))
        << "its own bytes are not in guest memory either";
    claim();
    EXPECT_TRUE(blocks(kReused, kReusedBytes)) << "the older address was written again";
}

TEST_F(VolumeMemoryReuse, AVolumeTheRendererDoesNotHoldTakesNothing) {
    later_volume(kReused, kReusedBytes, false);
    EXPECT_TRUE(blocks(kReused, kReusedBytes));
    // Its image is gone but its claim is kept: a partial guest write leaves a volume like this.
    later_volume(kReused, kReusedBytes, true);
    claim();
    cache_.at(kReused).gpu_valid = false;
    note_volume_over_older_volumes(cache_, kReused, cache_.at(kReused));
    EXPECT_TRUE(blocks(kReused, kReusedBytes));
}

TEST_F(VolumeMemoryReuse, ALaterVolumeOfUnprovenSizeAnswersForAViewItsImageServes) {
    later_volume(kReused, kReusedBytes, true, /*proven=*/false);
    EXPECT_FALSE(blocks(kReused, kReusedBytes, {.color_image_serves = true}));
    EXPECT_TRUE(blocks(kReused + 0x1000, 0x1000, {.color_image_serves = true}));
    EXPECT_TRUE(blocks(kReused, kReusedBytes)) << "a reader of the bytes themselves";
}

TEST_F(VolumeMemoryReuse, LaterVolumesAndGuestWritesTogetherReleaseTheWholeVolume) {
    later_volume(kVolume, kVolumeBytes, true);
    EXPECT_TRUE(blocks(kVolume, kVolumeBytes)) << "a volume does not take its own bytes";
    later_volume(kVolume - 0x100000, 0x200000, true);
    invalidate_cpu_rtt_guest_write(cache_, kVolume + 0x100000, 0x40000);
    later_volume(kVolume + 0x140000, kVolumeBytes, true);
    ASSERT_TRUE(cache_.contains(kVolume));
    EXPECT_FALSE(blocks(kVolume, kVolumeBytes));
}

TEST_F(VolumeMemoryReuse, OnlyANewerDepthTargetAnswers) {
    prosper::test::PersistentDsKey key;
    key.dr = key.dw = kReused, key.w = 1920, key.h = 1080;
    auto& depth = prosper::test::persistent_ds_cache()[key];
    depth.depth_valid = true;
    depth.last_depth_write = ++prosper::test::persistent_ds_write_generation();
    const RendererImageReader same{.w = 1920, .h = 1080}, larger{.w = 3840, .h = 2160};
    EXPECT_FALSE(blocks(kReused, kReusedBytes, same));
    EXPECT_TRUE(blocks(kReused, kReusedBytes, larger));
    EXPECT_TRUE(blocks(kReused, kReusedBytes)) << "a reader of the bytes themselves";
    EXPECT_TRUE(blocks(kReused + 0x1000, 0x1000, same));
    claim();
    EXPECT_TRUE(blocks(kReused, kReusedBytes, same)) << "the volume was written after this depth";
    depth.last_depth_write = ++prosper::test::persistent_ds_write_generation();
    depth.depth_valid = false;
    EXPECT_TRUE(blocks(kReused, kReusedBytes, same)) << "the renderer no longer holds the depth";
}

// The drop line says what the renderer holds at the texture's address.
TEST_F(VolumeMemoryReuse, TheDropLineNamesTheRenderersImages) {
    EXPECT_EQ(describe_renderer_images_at(cache_, kReused, 5), " renderer-image=none");
    prosper::test::PersistentDsKey key{};
    key.dw = kReused;
    key.w = 32;
    key.h = 16;
    auto& depth = prosper::test::persistent_ds_cache()[key];
    depth.depth_valid = true;
    depth.last_depth_write = 6;
    EXPECT_EQ(describe_renderer_images_at(cache_, kReused, 5), " depth-target=32x16");
    EXPECT_EQ(describe_renderer_images_at(cache_, kReused, 6),
              " depth-target=32x16/older-than-volume");
    depth.depth_valid = false;
    EXPECT_EQ(describe_renderer_images_at(cache_, kReused, 5), " depth-target=32x16/stale");
    EXPECT_NE(describe_renderer_images_at(cache_, kVolume, 5).find(" color-target=64x64/format"),
              std::string::npos);
}

// Gollum takes the mapping of its fog volume away while other textures stay. The mapping table cannot
// place the volume then, and every texture of the game counted as one that may touch it.
// Silent Hill 2 draws a 2848x1600 target where a 64^3 volume was. A write past the volume's end took
// the target's image and the volume with it, and every later sample of the volume was refused.
TEST_F(VolumeMemoryReuse, AWriteBeyondTheVolumeCostsOnlyTheTargetDrawnOverIt) {
    prosper::register_builtin_hle();
    const auto call = [](const char* name) {
        return prosper::Hle::lookup(prosper::nid_hash(name));
    };
    constexpr uint64_t kMapped = 0x400000, kAlign = 0x10000;
    uint64_t physical = 0, base = 0;
    const auto address_of = [](uint64_t& word) { return reinterpret_cast<uint64_t>(&word); };
    ASSERT_EQ(call("sceKernelAllocateDirectMemory")(0, 0x200000000ull, kMapped, kAlign, 0,
                                                    address_of(physical)),
              0u);
    ASSERT_EQ(call("sceKernelMapDirectMemory")(address_of(base), kMapped, 2, 0, physical, kAlign),
              0u);
    RttSurf& surface = cache_[base];
    surface.w = surface.h = surface.volume_depth = 32;
    surface.format = surface.guest_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    surface.volume_layout = {32, 32, 32, 27, 8};
    surface.gpu_valid = true;
    const uint64_t volume_bytes = prosper::gpu::tiled_volume_bytes(32, 32, 32, 27, 8);
    settle_volume_guest_footprint(base, surface, true, volume_bytes, true);
    const auto publication = [&] {
        return prosper::gpu::plan_volume_publication(volume_publication_source(base, surface));
    };
    ASSERT_EQ(publication(), prosper::gpu::VolumePublication::Published);
    EXPECT_TRUE(published_volume_serves_address(surface));

    keep_overwritten_volume(base, surface, nullptr);
    surface.w = surface.h = 1024;
    surface.volume_depth = 0;
    surface.format = surface.guest_format = VK_FORMAT_R8G8B8A8_UNORM;
    surface.written_back = false;
    const uint64_t target_bytes = uint64_t{1024} * 1024 * 4;
    ASSERT_LT(volume_bytes, target_bytes);
    EXPECT_FALSE(published_volume_serves_address(surface))
        << "what was drawn there last is in no guest bytes";

    invalidate_cpu_rtt_guest_write(cache_, base + target_bytes - 0x10000, 0x10000);
    EXPECT_FALSE(surface.gpu_valid) << "the write is newer than the target";
    EXPECT_EQ(publication(), prosper::gpu::VolumePublication::Published)
        << "but it met none of the volume's bytes";
    EXPECT_TRUE(published_volume_serves_address(surface));
    call("sceKernelMunmap")(base, kMapped, 0, 0, 0, 0);
    call("sceKernelReleaseDirectMemory")(physical, kMapped, 0, 0, 0, 0);
}

TEST_F(VolumeMemoryReuse, AnUnmappedVolumeKeepsOnlyItsOwnMemory) {
    prosper::register_builtin_hle();
    const auto call = [](const char* name) {
        return prosper::Hle::lookup(prosper::nid_hash(name));
    };
    const auto allocate = call("sceKernelAllocateDirectMemory");
    const auto map = call("sceKernelMapDirectMemory");
    const auto unmap = call("sceKernelMunmap");
    const auto release = call("sceKernelReleaseDirectMemory");
    ASSERT_TRUE(allocate && map && unmap && release);
    uint64_t physical = 0, base = 0, alias = 0, other = 0;
    // One guest page past the last whole 64 KiB.
    constexpr uint64_t kBytes = 0x80000, kMapped = kBytes + 0x4000, kAlign = 0x10000;
    const auto address_of = [](uint64_t& word) { return reinterpret_cast<uint64_t>(&word); };
    ASSERT_EQ(allocate(0, 0x200000000ull, 3 * kBytes, kAlign, 0, address_of(physical)), 0u);
    ASSERT_EQ(map(address_of(base), kMapped, 2, 0, physical, kAlign), 0u);
    ASSERT_EQ(map(address_of(alias), kMapped, 2, 0, physical, kAlign), 0u);
    ASSERT_EQ(map(address_of(other), kBytes, 2, 0, physical + 2 * kBytes, kAlign), 0u);

    RttSurf& volume = cache_[base];
    volume.w = volume.h = volume.volume_depth = 32;
    volume.gpu_valid = true;
    // The footprint is an upper bound: it runs past what is mapped.
    settle_volume_guest_footprint(base, volume, true, kBytes + 0x8000, true);
    const auto blocked = [&](uint64_t address, uint64_t bytes) {
        return unpublished_volume_blocks_read(base, volume, address, bytes);
    };
    EXPECT_FALSE(blocked(other, kBytes));
    EXPECT_TRUE(blocked(alias, kBytes));
    ASSERT_EQ(unmap(base, kMapped, 0, 0, 0, 0), 0u);
    EXPECT_TRUE(blocked(alias + kBytes, 0x4000)) << "the last page";
    EXPECT_FALSE(blocked(other, kBytes));
    EXPECT_TRUE(blocked(alias, kBytes)) << "the same bytes at another address";

    invalidate_cpu_rtt_guest_write(cache_, other, kBytes);
    EXPECT_TRUE(volume.gpu_valid) << "a write to other memory costs the volume nothing";
    invalidate_cpu_rtt_guest_write(cache_, alias + 0x10000, 0x10000);
    EXPECT_FALSE(volume.gpu_valid);
    EXPECT_FALSE(blocked(alias + 0x10000, 0x10000)) << "the write is newer than the volume";
    EXPECT_TRUE(blocked(alias + 0x20000, 0x10000));

    unmap(alias, kMapped, 0, 0, 0, 0);
    unmap(other, kBytes, 0, 0, 0, 0);
    release(physical, 3 * kBytes, 0, 0, 0, 0);
}
