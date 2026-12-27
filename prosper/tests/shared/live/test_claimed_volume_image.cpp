// #4652: which claimed volumes the renderer hands to compute as an image. A wrong yes makes a
// dispatch start from the wrong texels, or lets its writeback release a claim on bytes it never
// wrote, so every condition has its own refusal here.
#include "fixtures/filled_volume_image.hpp"
#include "gpu/texture/tile.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "shared/live/claimed_volume_image.hpp"
#include "shared/live/volume_publisher.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace {

using prosper::frontend::find_claimed_volume_image;
using prosper::frontend::RttCache;
using prosper::frontend::RttSurf;
using prosper::gpu::LiveTargetImageImport;
using prosper::gpu::LiveTargetImageRequest;
using Refusal = LiveTargetImageImport::Refusal;

constexpr uint64_t kBase = 0x5013af0000ull;
constexpr uint32_t kW = 64, kH = 64, kD = 8, kBpe = 8;
constexpr uint32_t kMode = static_cast<uint32_t>(prosper::gpu::TileMode::Sw64KbRX);
constexpr VkFormat kFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

class ClaimedVolumeImage : public ::testing::Test {
protected:
    void SetUp() override {
        prosper::register_builtin_hle();
        if (!image_.ok()) GTEST_SKIP() << "no render device";
        bytes_ = prosper::gpu::tiled_volume_bytes(kW, kH, kD, kMode, kBpe);
        ASSERT_NE(bytes_, 0u);
        RttSurf& surface = cache_[kBase];
        surface.w = kW;
        surface.h = kH;
        surface.volume_depth = kD;
        surface.volume_guest_bytes = bytes_;
        surface.volume_footprint_proven = true;
        surface.volume_layout = {kW, kH, kD, kMode, kBpe};
        surface.format = surface.guest_format = kFormat;
        surface.gpu_valid = true;
        auto& target = prosper::test::persistent_color_target_cache()[{kBase, kW, kH, kFormat, kD}];
        target.image = image_.image();
        target.layout = VK_IMAGE_LAYOUT_GENERAL;
        target.valid = true;
        target.valid_volume_slices.assign(kD, 1u);
        request_ = {.width = kW, .height = kH};
        request_.volume_depth = kD;
        request_.volume_tile_mode = kMode;
        request_.volume_texel_bytes = kBpe;
        request_.volume_guest_bytes = bytes_;
    }
    void TearDown() override {
        prosper::test::persistent_color_target_cache().erase({kBase, kW, kH, kFormat, kD});
    }
    Refusal refusal() {
        LiveTargetImageImport import;
        if (find_claimed_volume_image(cache_, kBase, request_, import)) return Refusal::None;
        EXPECT_NE(import.refusal, Refusal::None);
        return import.refusal;
    }

    prosper::test::FilledVolumeImage image_{kFormat, kW, kH, kD,
                                            std::vector<uint8_t>(size_t{kW} * kH * kD * kBpe)};
    RttCache cache_;
    LiveTargetImageRequest request_;
    uint64_t bytes_ = 0;
};

TEST_F(ClaimedVolumeImage, TheWholeVolumeInItsOwnLayoutIsHandedOut) {
    LiveTargetImageImport import;
    ASSERT_TRUE(find_claimed_volume_image(cache_, kBase, request_, import));
    EXPECT_TRUE(import.valid());
    EXPECT_EQ(import.image, static_cast<void*>(image_.image()));
    EXPECT_EQ(import.native_format, static_cast<uint32_t>(kFormat));
    EXPECT_TRUE(import.transfer_src);
    EXPECT_EQ(cache_[kBase].volume_guest_bytes, bytes_)
        << "the claim ends with the write, not here";
}

TEST_F(ClaimedVolumeImage, AnotherViewOfTheMemoryIsRefused) {
    const LiveTargetImageRequest exact = request_;
    request_.volume_depth = kD / 2;
    EXPECT_EQ(refusal(), Refusal::ExtentMismatch);
    request_ = exact;
    request_.volume_tile_mode = static_cast<uint32_t>(prosper::gpu::TileMode::Sw64KbS);
    EXPECT_EQ(refusal(), Refusal::ExtentMismatch);
    request_ = exact;
    request_.volume_texel_bytes = 4;
    EXPECT_EQ(refusal(), Refusal::ExtentMismatch);
    request_ = exact;
    request_.volume_guest_bytes = bytes_ + 65536;
    EXPECT_EQ(refusal(), Refusal::ExtentMismatch) << "the writeback would not cover the claim";
}

TEST_F(ClaimedVolumeImage, AVolumeTheRendererCannotProveIsRefused) {
    const RttSurf exact = cache_[kBase];
    cache_[kBase].gpu_valid = false;
    EXPECT_EQ(refusal(), Refusal::NoAuthority);
    cache_[kBase] = exact;
    cache_[kBase].volume_footprint_proven = false;
    EXPECT_EQ(refusal(), Refusal::NoAuthority);
    cache_[kBase] = exact;
    cache_[kBase].guest_format = VK_FORMAT_R16G16B16A16_UNORM;
    EXPECT_EQ(refusal(), Refusal::NoAuthority) << "the image is a conversion of the guest's texels";
    cache_[kBase] = exact;
    RttSurf& beside = cache_[kBase + 65536];
    beside.w = beside.h = 64;
    beside.format = beside.guest_format = VK_FORMAT_R8G8B8A8_UNORM;
    EXPECT_EQ(refusal(), Refusal::NoAuthority) << "another surface may hold newer texels";
    cache_.erase(kBase + 65536);
    EXPECT_EQ(refusal(), Refusal::None);
}

TEST_F(ClaimedVolumeImage, MemoryALaterTargetTookIsRefused) {
    const RttSurf exact = cache_[kBase];
    cache_[kBase].volume_superseded.add_target(kBase + 65536, /*size_known=*/false);
    EXPECT_EQ(refusal(), Refusal::NoAuthority) << "a later target of unknown size";
    cache_[kBase] = exact;

    auto& depths = prosper::test::persistent_ds_cache();
    prosper::test::PersistentDsKey key{};
    key.dr = key.dw = kBase;
    key.w = key.h = 64;
    auto& depth = depths[key];
    depth.depth_valid = true;
    depth.last_depth_write = exact.volume_claim_depth_generation;
    EXPECT_EQ(refusal(), Refusal::None) << "the volume was drawn after the depth";
    ++depth.last_depth_write;
    EXPECT_EQ(refusal(), Refusal::NoAuthority) << "the depth was drawn after the volume";
    depths.erase(key);
}

// The fixture's volume over real memory of eight 64 KiB blocks, all 0xab; its image holds zeros.
class PublishedAround : public ClaimedVolumeImage {
protected:
    static constexpr uint64_t kBlock = 65536;
    void SetUp() override {
        ClaimedVolumeImage::SetUp();
        if (IsSkipped() || HasFatalFailure()) return;
        ASSERT_EQ(bytes_, 8 * kBlock);
        memory_.assign(bytes_ + kBlock, 0xab);
        void* aligned = memory_.data();
        size_t space = memory_.size();
        ASSERT_NE(std::align(kBlock, bytes_, aligned, space), nullptr);
        guest_ = static_cast<const uint8_t*>(aligned);
        base_ = reinterpret_cast<uint64_t>(aligned);
        cache_[base_] = RttSurf{cache_[kBase]};
        cache_.erase(kBase);
        prosper::frontend::g_volume_targets.note(base_);
        prosper::frontend::g_ever_volume_target = true;
        auto& targets = prosper::test::persistent_color_target_cache();
        targets[{base_, kW, kH, kFormat, kD}] = targets[{kBase, kW, kH, kFormat, kD}];
    }
    void TearDown() override {
        prosper::test::persistent_color_target_cache().erase({base_, kW, kH, kFormat, kD});
        ClaimedVolumeImage::TearDown();
    }
    // One letter per block: '0' published, '-' left alone, '?' neither.
    std::string publish() {
        EXPECT_EQ(prosper::frontend::publish_claimed_volumes(cache_, base_, bytes_),
                  prosper::gpu::VolumePublication::Published);
        EXPECT_EQ(cache_[base_].volume_guest_bytes, 0u) << "the claim ends";
        std::string blocks;
        for (const uint8_t* at = guest_; at != guest_ + bytes_; at += kBlock) {
            const auto all = [&](uint8_t value) {
                return std::all_of(at, at + kBlock, [&](uint8_t byte) { return byte == value; });
            };
            blocks += all(0) ? '0' : all(0xab) ? '-' : '?';
        }
        return blocks;
    }

    std::vector<uint8_t> memory_;
    const uint8_t* guest_ = nullptr;
    uint64_t base_ = 0;
};

TEST_F(PublishedAround, ANewerDepthTargetKeepsItsPlaneAndItsMetadata) {
    auto& depths = prosper::test::persistent_ds_cache();
    prosper::test::PersistentDsKey key{};
    key.dr = key.dw = base_ + kBlock;
    key.w = key.h = 100;   // one block of four-byte depth
    key.htile = base_ + 3 * kBlock;
    depths[key].depth_valid = true;
    depths[key].last_depth_write = cache_[base_].volume_claim_depth_generation + 1;
    EXPECT_EQ(publish(), "0-0?0000") << "the metadata is half a block";
    EXPECT_TRUE(std::all_of(guest_ + 3 * kBlock, guest_ + 3 * kBlock + kBlock / 2,
                            [](uint8_t byte) { return byte == 0xab; }));
    depths.erase(key);
}

TEST_F(PublishedAround, ALaterColourTargetOfUnknownLayoutKeepsAllItCanCover) {
    RttSurf& later = cache_[base_ + 2 * kBlock];
    later.w = 200;   // two blocks at four bytes per texel
    later.h = 100;
    later.format = later.guest_format = VK_FORMAT_R8G8B8A8_UNORM;
    later.dcc_metadata_addr = base_ + 6 * kBlock;
    later.dcc_metadata_bytes = kBlock;
    prosper::frontend::note_2d_target_over_volumes(cache_, base_ + 2 * kBlock, 0);
    EXPECT_EQ(publish(), "00--00-0");
}

// The shadow map beside Kena's fog volume has two bytes per texel. Counted with four it reached into
// the volume, and the fog program was refused on every frame of the opening cutscene.
TEST_F(ClaimedVolumeImage, ADepthTargetThatEndsBeforeTheVolumeIsNoNeighbourInIt) {
    auto& depths = prosper::test::persistent_ds_cache();
    prosper::test::PersistentDsKey key{};
    key.w = key.h = 2048;
    key.dr = key.dw = kBase - uint64_t{2048} * 2048 * 2;
    auto& depth = depths[key];
    depth.depth_valid = true;
    depth.last_depth_write = cache_[kBase].volume_claim_depth_generation + 1;
    depth.guest_depth_texel_bytes = 2;
    EXPECT_EQ(refusal(), Refusal::None);
    depth.guest_depth_texel_bytes = 4;
    EXPECT_EQ(refusal(), Refusal::NoAuthority) << "this one does reach into it";
    depths.erase(key);
}

TEST_F(ClaimedVolumeImage, NoClaimOrNoImageIsRefused) {
    auto& target = prosper::test::persistent_color_target_cache()[{kBase, kW, kH, kFormat, kD}];
    target.valid = false;
    EXPECT_EQ(refusal(), Refusal::NoPersistentImage);
    target.valid = true;
    cache_[kBase].volume_guest_bytes = 0;
    EXPECT_EQ(refusal(), Refusal::NoRttEntry);
    cache_.erase(kBase);
    EXPECT_EQ(refusal(), Refusal::NoRttEntry);
}

}   // namespace
