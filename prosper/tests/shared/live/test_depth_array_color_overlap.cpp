// Which colour targets still own bytes of a sampled depth array (depth_array_color_overlap.hpp).
#include "shared/live/live_renderer_internal.hpp"
#include "shared/live/submit_renderer/callback_types.hpp"
#include "shared/live/submit_renderer/depth_array_color_overlap.hpp"

#include <gtest/gtest.h>

namespace {
using prosper::frontend::RttSurf;
using namespace prosper::frontend::submit_renderer;

constexpr uint64_t kTarget = 0x10000000ull;

RttSurf target(uint32_t width, uint32_t height, uint32_t samples, uint64_t generation) {
    RttSurf surface;
    surface.w = width;
    surface.h = height;
    surface.samples = samples;
    surface.format = VK_FORMAT_R8G8B8A8_UNORM;
    surface.written_depth_generation = generation;
    return surface;
}
}   // namespace

TEST(DepthArrayColorOverlap, TheFootprintIsAnUpperBound) {
    EXPECT_EQ(color_target_guest_bytes(target(256, 256, 1, 0)), 256u * 256u * 4u);
    EXPECT_EQ(color_target_guest_bytes(target(257, 1, 1, 0)), 512u * 256u * 4u);
    EXPECT_EQ(color_target_guest_bytes(target(256, 256, 4, 0)), 256u * 256u * 16u);
    auto volume = target(16, 16, 1, 0);
    volume.volume_guest_bytes = 0x1000000;
    EXPECT_EQ(color_target_guest_bytes(volume), 0x1000000u);
}

TEST(DepthArrayColorOverlap, OnlyATargetNoOlderThanTheArrayHidesItsBytes) {
    const auto surface = target(256, 256, 1, 7);
    const uint64_t end = kTarget + 256u * 256u * 4u;
    const auto hides = [](const RttSurf& surf, uint64_t address, uint64_t newest_depth_write) {
        const SampledDepthArray array{kTarget, 0x900000, 1536, 1536, newest_depth_write};
        return color_target_hides_guest_bytes(kTarget, surf, address, 64, array);
    };
    EXPECT_TRUE(hides(surface, end - 4, 0));
    EXPECT_FALSE(hides(surface, end, 0));
    EXPECT_FALSE(hides(surface, kTarget - 64, 0));
    EXPECT_TRUE(hides(surface, kTarget, 7)) << "drawn after the array's last depth write";
    EXPECT_FALSE(hides(surface, kTarget, 8))
        << "the array was written after the target, so the memory is the array's now";
    auto volume = surface;
    volume.volume_claim_depth_generation = 9;
    EXPECT_TRUE(hides(volume, kTarget, 8));
}

// A game may clear a layer through a colour view of it and then draw depth into another layer.
TEST(DepthArrayColorOverlap, AColourViewOfALayerIsNeverADeadTenant) {
    const SampledDepthArray array{kTarget, 0x900000, 1536, 1536, 8};
    const auto view = target(1536, 1536, 1, 5);
    const uint64_t layer = kTarget + 3 * array.layer_stride;
    EXPECT_TRUE(color_target_hides_guest_bytes(layer, view, layer, 64, array));
    EXPECT_FALSE(color_target_hides_guest_bytes(layer + 0x10000, view, layer + 0x10000, 64, array));
    EXPECT_FALSE(color_target_hides_guest_bytes(layer, target(1536, 1024, 1, 5), layer, 64, array));
}

TEST(DepthArrayColorOverlap, EveryWriteToATargetRecordsWhenItHappened) {
    RttSurf surface;
    auto& now = prosper::test::persistent_ds_write_generation();
    const uint64_t before = now;
    now = 41;
    surface.written_as(VK_FORMAT_R8G8B8A8_UNORM);
    now = before;
    EXPECT_EQ(surface.written_depth_generation, 41u);
}

// Astro Bot's 144 MiB cascade was above the 128 MiB budget, so each of its forty bindings per draw made
// a copy of its own until the machine ran out of memory.
TEST(DepthArraySnapshots, TheNewestIsKeptHoweverLarge) {
    std::vector<DepthArraySnapshot> kept;
    size_t bytes = 0;
    const auto keep = [&](uint64_t base, size_t size) {
        DepthArraySnapshot snapshot{};
        snapshot.base = base;
        snapshot.bytes = size;
        keep_depth_array_snapshot(kept, bytes, std::move(snapshot));
    };
    keep(1, 1024);
    keep(2, 1024);
    EXPECT_EQ(kept.size(), 2u);
    keep(3, kDepthArraySnapshotBytes + 1);
    ASSERT_EQ(kept.size(), 1u);
    EXPECT_EQ(kept[0].base, 3u);
    keep(4, 512);
    ASSERT_EQ(kept.size(), 1u) << "the large one gives way to a newer one";
    EXPECT_EQ(kept[0].base, 4u);
    EXPECT_EQ(bytes, 512u);
}

TEST(DepthArraySnapshots, AFreeSlotAboveThePoolsBudgetIsStillReused) {
    using prosper::test::DepthArrayGpuPool;
    DepthArrayGpuPool pool;
    const auto put = [&](VkDeviceSize size) {
        pool.make_room(size);
        auto slot = std::make_unique<prosper::test::DepthArrayGpuSlot>();
        slot->add_bytes(size);
        pool.free_bytes += size;
        pool.free.push_back(std::move(slot));
    };
    const auto cascade_exceeds = [](VkDeviceSize limit) {
        return prosper::test::depth_array_gpu_copy_exceeds(limit, VK_FORMAT_R32_SFLOAT, 1536, 1536,
                                                           16);
    };
    EXPECT_FALSE(cascade_exceeds(1)) << "a single copy is always allowed";
    put(1 << 20);
    put(DepthArrayGpuPool::kMaxFreeBytes + (32u << 20));
    ASSERT_EQ(pool.free.size(), 1u);
    EXPECT_FALSE(cascade_exceeds(DepthArrayGpuPool::kCompleteBatchBytes));
    put(1800ull << 20);
    EXPECT_TRUE(cascade_exceeds(DepthArrayGpuPool::kCompleteBatchBytes));
    EXPECT_FALSE(cascade_exceeds(DepthArrayGpuPool::kMaxLiveBytes));
    pool.free.clear();
    EXPECT_FALSE(cascade_exceeds(DepthArrayGpuPool::kCompleteBatchBytes));
}

// Two cascades sampled by every draw, or one both compact and expanded, must not take turns.
TEST(DepthArraySnapshots, WhatOneDrawSamplesTogetherIsKeptTogether) {
    std::vector<DepthArraySnapshot> kept;
    size_t bytes = 0;
    for (const size_t size : {size_t{288} << 20, size_t{864} << 20}) {
        DepthArraySnapshot snapshot{};
        snapshot.bytes = size;
        keep_depth_array_snapshot(kept, bytes, std::move(snapshot));
    }
    EXPECT_EQ(kept.size(), 2u);
}
