// A pass that adds to a volume starts from what the volume's memory holds, unless the renderer has
// the slices itself (Stray: fog cells written by a dispatch, then drawn into).
#include "fixtures/render_runner.h"
#include "gpu/diagnostics/recent_guest_writes.hpp"
#include "gpu/texture/tile.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "shared/live/submit_renderer/volume_target_contents.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace prosper::frontend::submit_renderer {
namespace {

constexpr uint32_t kW = 64, kH = 64, kD = 8, kBpe = 8;
constexpr uint64_t kGuestBytes = 0x100000;
constexpr uint32_t kMode = static_cast<uint32_t>(prosper::gpu::TileMode::Sw64KbRX);
constexpr VkFormat kFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

class VolumeTargetContents : public ::testing::Test {
protected:
    void SetUp() override {
        prosper::register_builtin_hle();
        const uint64_t bytes = prosper::gpu::tiled_volume_bytes(kW, kH, kD, kMode, kBpe);
        ASSERT_NE(bytes, 0u);
        texels_.resize(size_t{kW} * kH * kD * kBpe);
        for (size_t i = 0; i < texels_.size(); ++i)
            texels_[i] = static_cast<uint8_t>(i * 7u + i / 251u);
        const auto alloc = prosper::Hle::lookup(prosper::nid_hash("sceKernelAllocateDirectMemory"));
        const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapDirectMemory"));
        ASSERT_TRUE(alloc && map);
        ASSERT_EQ(alloc(0, 0x200000000ull, kGuestBytes, 0x10000, 0,
                        reinterpret_cast<uint64_t>(&physical_)),
                  0u);
        ASSERT_EQ(
            map(reinterpret_cast<uint64_t>(&load_.base), kGuestBytes, 2, 0, physical_, 0x10000),
            0u);
        ASSERT_LE(bytes, kGuestBytes);
        ASSERT_TRUE(prosper::gpu::tile_volume(reinterpret_cast<uint8_t*>(load_.base), bytes,
                                              texels_.data(), kW, kH, kD, kMode, kBpe));
        load_.guest_format = kFormat;
        load_.shape.depth = kD;
        load_.shape.physical_bytes = load_.shape.guard_bytes = bytes;
        load_.shape.layout = {kW, kH, kD, kMode, kBpe};
        load_.first_slice = 2;
        load_.slice_count = 3;
    }
    void TearDown() override {
        prosper::test::persistent_color_target_cache().erase(key());
        g_volume_targets.clear();
        g_ever_volume_target = false;
        if (!load_.base) return;
        prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap"))(load_.base, kGuestBytes, 0, 0, 0,
                                                                   0);
        prosper::Hle::lookup(prosper::nid_hash("sceKernelReleaseDirectMemory"))(
            physical_, kGuestBytes, 0, 0, 0, 0);
    }

    std::vector<uint8_t> contents(const VolumeSlotLoad& load) {
        return volume_target_contents(cache_, false, load, nullptr).texels;
    }
    // A version of the volume that the renderer drew and memory has not seen.
    RttSurf& drawn() {
        g_ever_volume_target = true;
        RttSurf& volume = cache_[load_.base];
        volume.w = kW;
        volume.h = kH;
        volume.volume_depth = kD;
        volume.format = volume.guest_format = kFormat;
        volume.volume_layout = load_.shape.layout;
        volume.gpu_valid = true;
        settle_volume_guest_footprint(load_.base, volume, true, load_.shape.physical_bytes, true);
        return volume;
    }

    prosper::test::PersistentColorTargetKey key() const {
        return {load_.base, kW, kH, kFormat, kD};
    }

    std::vector<uint8_t> texels_;
    uint64_t physical_ = 0;
    VolumeSlotLoad load_;
    RttCache cache_;
};

TEST_F(VolumeTargetContents, EverySliceIsReadFromTheGuestsTiling) {
    EXPECT_EQ(contents(load_), texels_);
}

TEST_F(VolumeTargetContents, OnlyWhatTheRendererDoesNotHoldIsRead) {
    auto& target = prosper::test::persistent_color_target_cache()[key()];
    target.volume_guest_bytes = load_.shape.physical_bytes;
    target.valid_volume_slices = {0, 0, 1, 1, 1, 0, 0, 0};
    EXPECT_TRUE(contents(load_).empty());
    target.valid_volume_slices = std::vector<uint8_t>(kD, 0);   // a write reached the volume
    EXPECT_EQ(contents(load_), texels_);
    target.valid_volume_slices = std::vector<uint8_t>(kD, 1);
    target.volume_guest_bytes /= 2;      // the backend drops slices of another layout
    EXPECT_EQ(contents(load_), texels_);
}

// A dispatch that writes part of a drawn volume ends the renderer's version, and memory has only the
// dispatch's part: the rest must not come back as it was before the draws.
TEST_F(VolumeTargetContents, MemoryThatMissedTheRenderersVersionIsNotCurrent) {
    drawn();
    invalidate_cpu_rtt_guest_write(cache_, load_.base, 0x10000);
    ASSERT_TRUE(cache_.contains(load_.base));
    // There is no image here to write back.
    EXPECT_NE(
        bring_volume_memory_current(cache_, false, load_.base, load_.shape.physical_bytes, nullptr),
        nullptr);
    EXPECT_TRUE(contents(load_).empty());
    // A write of every byte leaves nothing to miss.
    invalidate_cpu_rtt_guest_write(cache_, load_.base, load_.shape.physical_bytes);
    EXPECT_EQ(contents(load_), texels_);
}

// A pass that found memory out of date cleared its own slice. The next pass must not take the other
// slices from that same memory.
TEST_F(VolumeTargetContents, TheOtherSlicesOfAPartlyHeldVolumeAreNotTakenFromMemory) {
    auto& target = prosper::test::persistent_color_target_cache()[key()];
    target.volume_guest_bytes = load_.shape.physical_bytes;
    target.valid_volume_slices = {1, 0, 0, 0, 0, 0, 0, 0};
    EXPECT_TRUE(contents(load_).empty());
}

// A clear of the compression metadata leaves the colour bytes older than the clear.
TEST_F(VolumeTargetContents, AMetadataClearIsNotReadAsOldTexels) {
    RttSurf& volume = drawn();
    invalidate_cpu_rtt_entry(cache_, cache_.find(load_.base), LiveRttGuestWriteEffect::dcc_metadata,
                             nullptr);
    EXPECT_TRUE(contents(load_).empty());
    // Still so after a write to part of the colour plane.
    invalidate_cpu_rtt_guest_write(cache_, load_.base, 0x10000);
    EXPECT_NE(std::string(bring_volume_memory_current(cache_, false, load_.base,
                                                      load_.shape.physical_bytes, nullptr))
                  .find("metadata"),
              std::string::npos);
    // 0xff says "every block uncompressed": then the bytes are the texels.
    volume.volume_guest_bytes = 0;
    volume.dcc_uniform_write_byte = 0xff;
    EXPECT_EQ(contents(load_), texels_);
}

// Kena's light volume: the first pass that ever draws to it finds garbage in its memory, and metadata
// that says it was cleared to black with alpha one.
class VolumeWithMetadata : public VolumeTargetContents {
protected:
    void SetUp() override {
        VolumeTargetContents::SetUp();
        ASSERT_FALSE(HasFatalFailure());
        load_.metadata = load_.base + kGuestBytes / 2;
        ASSERT_LE(load_.shape.physical_bytes, kGuestBytes / 2);
        codes_ = prosper::gpu::gfx10_dcc_metadata_bytes(kW, kH, kD, kMode, kBpe, true);
        ASSERT_NE(codes_, 0u);
        ASSERT_LE(codes_, kGuestBytes / 2);
        load_.first_slice = 0;
        load_.slice_count = kD;
    }
    void write_codes(int code) const {
        std::memset(reinterpret_cast<void*>(load_.metadata), code, codes_);
        prosper::gpu::note_recent_guest_write(load_.metadata, codes_, "test", false);
    }
    VolumeStart start(const VolumeSlotLoad& load) {
        return volume_target_contents(cache_, false, load, nullptr);
    }
    size_t codes_ = 0;
    static constexpr std::array<float, 4> kBlackAlphaOne{0.0f, 0.0f, 0.0f, 1.0f};
};

TEST_F(VolumeWithMetadata, ItsFirstPassStartsFromTheClearAndNotFromTheTexels) {
    write_codes(0x40);
    const VolumeStart whole = start(load_);
    ASSERT_TRUE(whole.clear.has_value());
    EXPECT_EQ(whole.clear.value_or(std::array<float, 4>{}), kBlackAlphaOne);
    EXPECT_TRUE(whole.texels.empty());
}

TEST_F(VolumeWithMetadata, APassOverSomeSlicesLeavesTheOthersClearedToo) {
    write_codes(0x40);
    VolumeSlotLoad part = load_;
    part.first_slice = 2;
    part.slice_count = 3;
    const VolumeStart some = start(part);
    EXPECT_FALSE(some.clear.has_value());
    ASSERT_EQ(some.texels.size(), texels_.size());
    const std::array<uint8_t, 8> texel{0, 0, 0, 0, 0, 0, 0x00, 0x3c};   // half floats 0, 0, 0, 1
    for (size_t at = 0; at < some.texels.size(); at += texel.size())
        ASSERT_EQ(std::memcmp(some.texels.data() + at, texel.data(), texel.size()), 0) << at;
}

TEST_F(VolumeWithMetadata, UncompressedOrMixedMetadataLeavesTheTexels) {
    write_codes(0xff);
    EXPECT_EQ(contents(load_), texels_);
    write_codes(0x40);
    reinterpret_cast<uint8_t*>(load_.metadata)[codes_ / 2] = 0xff;
    EXPECT_EQ(contents(load_), texels_);
}

// prosper writes texels and never the metadata, so a dispatch's result does not end the clear there.
TEST_F(VolumeWithMetadata, TexelsWrittenAfterTheClearAreKept) {
    write_codes(0x40);
    prosper::gpu::note_recent_guest_write(load_.base, load_.shape.physical_bytes, "test", false);
    EXPECT_EQ(contents(load_), texels_);
    write_codes(0x40);   // cleared again
    EXPECT_TRUE(start(load_).clear.has_value());
}

// Nor does a clear whose turn is not known: the bytes may be a later result.
TEST_F(VolumeWithMetadata, AClearThatIsForgottenOrTiedIsNotTrusted) {
    write_codes(0x40);
    ASSERT_TRUE(start(load_).clear.has_value());
    prosper::gpu::note_recent_guest_write(load_.base, load_.metadata - load_.base + codes_, "test",
                                          false);   // one write over both
    EXPECT_EQ(contents(load_), texels_);
    write_codes(0x40);
    for (uint32_t i = 0; i < 1u << 16; ++i)
        prosper::gpu::note_recent_guest_write(0x10, 4, "elsewhere", false);
    EXPECT_FALSE(start(load_).clear.has_value());
    EXPECT_EQ(contents(load_), texels_);
}

// An integer target has no colour that a clear code could mean here.
TEST_F(VolumeWithMetadata, AnIntegerVolumeIsNotStartedFromAClear) {
    write_codes(0xc0);
    load_.guest_format = VK_FORMAT_R16G16B16A16_UINT;
    EXPECT_FALSE(start(load_).clear.has_value());
}

TEST_F(VolumeWithMetadata, ATrackedVolumeIsClearedOnlyByItsFlags) {
    RttSurf& volume = drawn();
    volume.volume_guest_bytes = 0;
    volume.dcc_metadata_addr = load_.metadata;
    volume.dcc_metadata_bytes = codes_;
    write_codes(0x40);
    EXPECT_EQ(contents(load_), texels_);
    volume.dcc_metadata_dirty = volume.dcc_metadata_written = true;
    EXPECT_EQ(start(load_).clear.value_or(std::array<float, 4>{}), kBlackAlphaOne);
}

TEST_F(VolumeTargetContents, AnUnprovenLayoutOrFormatIsNotGuessed) {
    VolumeSlotLoad unproven = load_;
    unproven.shape.physical_bytes = 0;
    EXPECT_TRUE(contents(unproven).empty());
    VolumeSlotLoad other = load_;
    other.guest_format = VK_FORMAT_R8G8B8A8_UNORM;   // four bytes in a layout of eight
    EXPECT_TRUE(contents(other).empty());
}

}   // namespace
}   // namespace prosper::frontend::submit_renderer
