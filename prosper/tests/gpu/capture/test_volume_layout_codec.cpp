// The v83 capture tail (volume_layout_codec.hpp): the tiling of every 3D colour target survives a
// round trip, an older capture leaves it unknown, and a malformed record is refused.
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/capture/gpu_capture_internal.hpp"
#include "gpu/capture/serialize/capture_codecs.hpp"
#include "gpu/capture/serialize/volume_layout_codec.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace prosper::gpu;

namespace {

DrawItem::ColorTargetBinding grading_table() {
    DrawItem::ColorTargetBinding t;
    t.base = 0x501fda0000;
    t.width = t.height = 32;
    t.selected_mip_depth = t.slice_count = 32;
    t.programmed_slice_max = 31;
    t.tile_mode = 27;
    t.native_layout_known = true;
    return t;
}

// One draw into a 2D target and one that also writes a volume in slot 3.
GpuCaptureFile frame() {
    GpuCaptureFile c;
    c.draws.resize(2);
    c.draws[1].color_targets[0].base = 0x1000;
    c.draws[1].color_targets[0].tile_mode = 9;
    c.draws[1].color_targets[3] = grading_table();
    c.failure_diagnostics.resize(1);
    c.failure_diagnostics[0].color_targets[1] = grading_table();
    c.failure_diagnostics[0].color_targets[1].mip_level = 2;
    c.failure_diagnostics[0].color_targets[1].in_mip_tail = true;
    return c;
}

std::vector<uint8_t> encode(const GpuCaptureFile& c) {
    Writer w;
    std::string error;
    EXPECT_TRUE(write_volume_layouts(w, c, error)) << error;
    return w.data;
}

// What the earlier tails restore: the same frame without any layout.
GpuCaptureFile without_layouts() {
    GpuCaptureFile c = frame();
    for (auto* targets : {&c.draws[1].color_targets, &c.failure_diagnostics[0].color_targets})
        for (auto& t : *targets) {
            t.tile_mode = t.mip_level = 0;
            t.in_mip_tail = t.native_layout_known = false;
        }
    return c;
}

bool decode(const std::vector<uint8_t>& bytes, GpuCaptureFile& c) {
    std::string error;
    Reader r{bytes.data(), bytes.size(), &error};
    return read_volume_layouts(r, c, error) && r.left == 0;
}

TEST(VolumeLayoutCodec, OnlyAFrameWithAKnownVolumeLayoutNeedsTheVersion) {
    EXPECT_EQ(gpu_capture_version_for(frame()), 83u);
    EXPECT_LT(gpu_capture_version_for(without_layouts()), 83u);
    GpuCaptureFile only_failed = without_layouts();
    only_failed.failure_diagnostics[0].color_targets[1].native_layout_known = true;
    EXPECT_EQ(gpu_capture_version_for(only_failed), 83u);
}

// The version is all an old replay's modules and a new one's differ in.
TEST(CaptureVersion, SaysInWhichOrderAnAtomicImageIsIndexed) {
    GpuCaptureFile c = without_layouts();
    c.computes.resize(1);
    c.computes[0].resources.resources.resize(1);
    auto& image = c.computes[0].resources.resources[0].resource;
    image.cls = ResourceClass::StorageImage;
    image.format = DataFormat::Uint32;
    image.num_components = 1;
    image.img_dim = image.depth = 1;
    image.width = image.height = 64;
    EXPECT_LT(gpu_capture_version_for(c), 83u) << "rows are the same in both orders";
    image.tile_mode = 27;
    EXPECT_EQ(gpu_capture_version_for(c), 84u);
}

TEST(VolumeLayoutCodec, EveryVolumeKeepsItsTilingLevelAndTail) {
    GpuCaptureFile c = without_layouts();
    ASSERT_TRUE(decode(encode(frame()), c));
    const auto& drawn = c.draws[1].color_targets[3];
    EXPECT_TRUE(drawn.native_layout_known);
    EXPECT_EQ(drawn.tile_mode, 27u);
    EXPECT_EQ(drawn.mip_level, 0u);
    EXPECT_FALSE(drawn.in_mip_tail);
    const auto& failed = c.failure_diagnostics[0].color_targets[1];
    EXPECT_TRUE(failed.native_layout_known);
    EXPECT_EQ(failed.mip_level, 2u);
    EXPECT_TRUE(failed.in_mip_tail);
    EXPECT_FALSE(c.draws[1].color_targets[0].native_layout_known) << "a 2D target has no record";
}

TEST(VolumeLayoutCodec, AMalformedRecordIsRefused) {
    const std::vector<uint8_t> good = encode(frame());
    ASSERT_EQ(good.size(), 4u + 3u + 4u + 3u);
    for (const size_t cut : {size_t{0}, size_t{3}, size_t{6}, good.size() - 1}) {
        GpuCaptureFile c = without_layouts();
        EXPECT_FALSE(decode({good.begin(), good.begin() + static_cast<std::ptrdiff_t>(cut)}, c));
    }
    // The draw count, then flags, tile mode and level of the first volume.
    for (const auto& [at, value] : {std::pair<size_t, uint8_t>{0, 3}, {4, 4}, {5, 32}, {6, 16}}) {
        std::vector<uint8_t> bad = good;
        bad.at(at) = value;
        GpuCaptureFile c = without_layouts();
        EXPECT_FALSE(decode(bad, c)) << "byte " << at;
    }
}

}   // namespace
