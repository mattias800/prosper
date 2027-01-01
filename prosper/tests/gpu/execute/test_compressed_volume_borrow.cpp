// A draw samples the fog volume a compute pass just stored (Little Nightmares II: 480x270x64, 80 MiB
// a frame through guest memory). The volume has a compression plane; the store marks all of it
// uncompressed, and that is what lets the draw take the image instead of the guest's bytes.
#include "fixtures/deferred_result_mapping.hpp"
#include "fixtures/filled_volume_image.hpp"
#include "fixtures/render_runner.h"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/compressed_base_proof.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/submit_renderer/volume_target_contents.hpp"
#include "shared/live/live_renderer.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <vector>

using namespace prosper::gpu;
namespace live = prosper::frontend;

namespace {
constexpr uint32_t kWidth = 64, kHeight = 32, kSlices = 4;

struct Volume {
    std::vector<uint8_t> texels, plane;
    ShaderResource image{};
    Volume() {
        image.cls = ResourceClass::StorageImage;
        image.binding = 5;
        image.sgpr_base = 8;
        image.img_dim = 2;
        image.width = kWidth;
        image.height = kHeight;
        image.depth = kSlices;
        image.format = DataFormat::Float16;
        image.num_components = 4;
        image.tile_mode = static_cast<uint32_t>(TileMode::Sw64KbRX);
        for (uint32_t c = 0; c < 4; ++c) image.swizzle[c] = 4 + c;
        image.compression_enabled = image.write_compress_enabled = image.meta_pipe_aligned = true;
        image.metadata_addr = 0x1000;   // the sizes need an address, not its contents
        texels.resize(gpu_capture_resource_footprint(image));
        plane.resize(gpu_capture_dcc_metadata_footprint(image), 0x40);
        image.gpu_addr = reinterpret_cast<uint64_t>(texels.data());
        image.size = kWidth * kHeight * kSlices * 8;   // as the executor sizes a T#
        image.metadata_addr = reinterpret_cast<uint64_t>(plane.data());
        image.dcc_metadata_size = plane.size();
    }
    ShaderResource sampled() const {
        ShaderResource r = image;
        r.cls = ResourceClass::Texture;
        return r;
    }
    bool borrowed() const {
        live::LiveComputeImageImport lease;
        return live::import_live_compute_storage_image(sampled(), texels.size(), lease) &&
               lease.valid() && lease.depth == kSlices;
    }
};

// Stores 1.0 to every texel.
ComputeItem store(const Volume& volume) {
    std::vector<uint32_t> code{0x7e080300u, 0x7e0002f2u, 0x7e0202f2u, 0x7e0402f2u, 0x7e0602f2u};
    for (uint32_t z = 0; z < kSlices; ++z) {
        code.push_back(0x7e0c0280u + z);
        for (uint32_t y = 0; y < kHeight; ++y)
            code.insert(code.end(), {0x7e0a0280u + y, 0xf0200f10u, 0x00020004u});
    }
    code.push_back(0xbf810000u);
    ShaderResourceTable table;
    table.resources = {volume.image};
    ComputeShaderConfig config;
    config.user_sgprs.resize(16);
    config.local_x = kWidth;
    config.local_y = config.local_z = 1;
    config.native_storage_format_support =
        native_storage_3d_format_support_bit(DataFormat::Float16, 4);
    ComputeItem item;
    item.spirv = recompile_compute(code.data(), code.size(), &table, config);
    item.user_sgprs = config.user_sgprs;
    item.resources = std::make_shared<ShaderResourceTable>(table);
    item.code_addr = 0xf06;
    item.launch.threads_x = item.launch.local_x = kWidth;
    item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    item.dispatch_index = 1;
    item.command_order = 10;
    return item;
}
}   // namespace

TEST(CompressedVolumeProof, NeedsEverySlicesPlane) {
    Volume volume;
    ASSERT_EQ(volume.plane.size() % kSlices, 0u);
    ShaderResource r = volume.sampled();
    EXPECT_FALSE(live::compressed_base_proves_plain(r)) << "still encoded";
    std::fill(volume.plane.begin(), volume.plane.end() - 1, 0xff);
    EXPECT_FALSE(live::compressed_base_proves_plain(r)) << "the last slice's last block is encoded";
    volume.plane.back() = 0xff;
    EXPECT_TRUE(live::compressed_base_proves_plain(r));
    r.declared_mip_levels = 2;
    EXPECT_FALSE(live::compressed_base_proves_plain(r)) << "the plane's size covers one level";
    r = volume.sampled();
    r.img_dim = 5;
    EXPECT_FALSE(live::compressed_base_proves_plain(r)) << "the plane's size covers one layer";
}

TEST(CompressedVolumeProof, ADrawTakesTheVolumeComputeStored) {
    // The renderer's device first: compute shares it, and only then can a draw take its images.
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    Volume volume;
    const ComputeItem item = store(volume);
    ASSERT_FALSE(item.spirv.empty());
    const std::vector<uint8_t> plain(volume.plane.size(), 0xff);
    // Asked inside the submit, as a draw does: that is where writes to the image are followed.
    bool stored = false, taken = false, taken_when_encoded = false;
    execute_ordered_items(
        {{SubmitOperationKind::Dispatch, item.dispatch_index, item.command_order}}, {}, {item},
        [](const std::vector<DrawItem>&, uint32_t, uint32_t) { return RenderedFrame{}; },
        [&](const std::vector<ComputeItem>& batch) {
            stored = live::execute_live_compute_items(batch) && volume.plane == plain;
            taken = volume.borrowed();
            volume.plane.back() = 0x40;
            taken_when_encoded = volume.borrowed();
            return stored;
        },
        1, 1);
    EXPECT_TRUE(stored) << "the store marks every slice uncompressed";
    EXPECT_TRUE(taken);
    EXPECT_FALSE(taken_when_encoded) << "a block of the last slice is compressed again";
}

// Kena's fog: a dispatch fills the volume, then a pass adds to it.
TEST(CompressedVolumeProof, AVolumePassStartsFromTheStoredImageUntilMemoryIsWritten) {
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    Volume volume;
    const ComputeItem item = store(volume);
    ASSERT_FALSE(item.spirv.empty());
    live::submit_renderer::VolumeSlotLoad load;
    load.base = volume.image.gpu_addr;
    load.guest_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    load.shape.depth = kSlices;
    load.shape.physical_bytes = load.shape.guard_bytes = volume.texels.size();
    load.shape.layout = {kWidth, kHeight, kSlices, volume.image.tile_mode, 8};
    load.slice_count = 1;
    live::RttCache cache;
    const auto start = [&] {
        return live::submit_renderer::volume_target_contents(cache, false, load, nullptr);
    };
    bool stored = false;
    live::submit_renderer::VolumeStart lent, read;
    execute_ordered_items(
        {{SubmitOperationKind::Dispatch, item.dispatch_index, item.command_order}}, {}, {item},
        [](const std::vector<DrawItem>&, uint32_t, uint32_t) { return RenderedFrame{}; },
        [&](const std::vector<ComputeItem>& batch) {
            stored = live::execute_live_compute_items(batch);
            lent = start();
            notify_guest_gpu_write(volume.image.gpu_addr, 4);
            read = start();
            return stored;
        },
        1, 1);
    ASSERT_TRUE(stored);
    EXPECT_TRUE(lent.image.valid() && lent.texels.empty());
    EXPECT_FALSE(read.image.valid()) << "the image is older than memory";
}

// Kena's light volumes: each frame a dispatch stores one over the renderer's image of it, and a pass of
// the next submission draws into it. Nobody watches the pages of such an image until a pass asked for
// it in vain; from then on the image serves.
TEST(CompressedVolumeProof, AnImageThatALaterSubmissionAskedForIsWatchedFromThenOn) {
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    prosper::test::DeferredResultMapping memory(1u << 20);
    if (!memory.ok()) GTEST_SKIP() << "no shared memory mapping";
    Volume volume;
    std::copy(volume.texels.begin(), volume.texels.end(), memory.view(0));
    volume.image.gpu_addr = reinterpret_cast<uint64_t>(memory.view(0));
    const ComputeItem item = store(volume);
    ASSERT_FALSE(item.spirv.empty());
    const prosper::test::FilledVolumeImage drawn(
        VK_FORMAT_R16G16B16A16_SFLOAT, kWidth, kHeight, kSlices,
        std::vector<uint8_t>(size_t{kWidth} * kHeight * kSlices * 8));
    ASSERT_TRUE(drawn.ok());
    unsigned seeded = 0;
    set_live_target_image_importer(
        [&](uint64_t, const LiveTargetImageRequest& request, LiveTargetImageImport& out) {
            if (request.volume_depth != kSlices) return false;
            ++seeded;
            out.width = kWidth;
            out.height = kHeight;
            out.format = LiveTargetPixelFormat::Rgba16Float;
            out.native_format = VK_FORMAT_R16G16B16A16_SFLOAT;
            out.image = drawn.image();
            out.device = drawn.device();
            out.layout = VK_IMAGE_LAYOUT_GENERAL;
            out.transfer_src = true;
            return true;
        },
        [](uint64_t, void*) {});
    bool renderers = false;
    set_live_target_query(
        [&](uint64_t addr) { return renderers && addr == volume.image.gpu_addr; });
    std::vector<bool> taken;
    bool ran = true;
    for (uint32_t frame = 1; frame <= 3; ++frame) {
        for (const bool stores : {true, false})
            execute_ordered_items(
                {{SubmitOperationKind::Dispatch, item.dispatch_index, item.command_order}}, {},
                {item},
                [](const std::vector<DrawItem>&, uint32_t, uint32_t) { return RenderedFrame{}; },
                [&](const std::vector<ComputeItem>& batch) {
                    renderers = stores;
                    if (stores)
                        ran = live::execute_live_compute_items(batch) && ran;
                    else
                        taken.push_back(volume.borrowed());
                    return true;
                },
                1, 1);
    }
    set_live_target_query({});
    set_live_target_image_importer({}, {});
    ASSERT_TRUE(ran);
    ASSERT_EQ(seeded, 3u) << "this is not about an image the renderer drew before";
    EXPECT_EQ(taken, (std::vector<bool>{false, true, true}));
}
