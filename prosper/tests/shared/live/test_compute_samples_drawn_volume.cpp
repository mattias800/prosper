// A compute program that samples a volume draws wrote (Unreal's fog) reads the renderer's image; the
// volume does not travel through guest memory.
#include "fixtures/render_runner.h"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/texture/tile.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_renderer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <gtest/gtest.h>
#include <memory>
#include <vector>

namespace {
using namespace prosper::gpu;

constexpr uint32_t kSize = 32, kDepth = 4, kTile = 27, kOutSize = 8;
constexpr uint64_t kGuestBytes = 0x100000, kResultOffset = 0x80000;

constexpr uint32_t red_of(uint32_t slice) {
    return 40 + 50 * slice;
}

class ComputeSamplesDrawnVolume : public testing::Test {
protected:
    static void SetUpTestSuite() {
        // NOLINTBEGIN(concurrency-mt-unsafe): one thread
        setenv("PROSPER_COMPUTE_IMAGE_CACHE_MIN_KB", "0", 1);
        setenv("PROSPER_COMPUTE_STORAGE_IMAGE_CACHE_MIN_KB", "0", 1);
        // NOLINTEND(concurrency-mt-unsafe)
        prosper::register_builtin_hle();
        ASSERT_TRUE(prosper::test::render_vk_ctx().ok);
        prosper::frontend::register_live_compute();
        prosper::frontend::register_live_renderer(".", false);
    }
    void SetUp() override {
        const auto allocate =
            prosper::Hle::lookup(prosper::nid_hash("sceKernelAllocateDirectMemory"));
        const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapDirectMemory"));
        ASSERT_TRUE(allocate && map);
        ASSERT_EQ(allocate(0, 0x200000000ull, kGuestBytes, 0x10000, 0,
                           reinterpret_cast<uint64_t>(&physical)),
                  0u);
        ASSERT_EQ(map(reinterpret_cast<uint64_t>(&guest), kGuestBytes, 2, 0, physical, 0x10000),
                  0u);
        std::memset(reinterpret_cast<void*>(guest), 0xee, kGuestBytes);
        volume_bytes = tiled_volume_bytes(kSize, kSize, kDepth, kTile, 4);
        ASSERT_TRUE(volume_bytes && volume_bytes <= kResultOffset);
    }
    void TearDown() override {
        prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap"))(guest, kGuestBytes, 0, 0, 0, 0);
        prosper::Hle::lookup(prosper::nid_hash("sceKernelReleaseDirectMemory"))(
            physical, kGuestBytes, 0, 0, 0, 0);
    }

    DrawItem fill_slice(uint32_t slice) const {
        const std::array<uint32_t, 15> vs{0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u,
                                          0x7E0A02F6u, 0x7E0C02F2u, 0x10020B01u, 0x08020D01u,
                                          0x10040B02u, 0x08040D02u, 0x7E060280u, 0x7E0802F2u,
                                          0xF80008CFu, 0x04030201u, 0xBF810000u};
        const std::array<uint32_t, 8> ps{
            0x7e0002ffu, std::bit_cast<uint32_t>(static_cast<float>(red_of(slice)) / 255.0f),
            0x7e020280u, 0x7e040280u,
            0x7e0602f2u, 0xf800080fu,
            0x03020100u, 0xbf810000u};
        DrawItem draw;
        draw.vs = recompile_vertex(vs.data(), vs.size());
        draw.fs = recompile_fragment(ps.data(), ps.size());
        EXPECT_FALSE(draw.fs.empty());
        draw.vertex_count = 3;
        draw.ps.topology = 3;
        draw.ps.color_write_mask = 15;
        draw.ps.color0_format = VK_FORMAT_R8G8B8A8_UNORM;
        draw.color0_base = guest;
        draw.color0_width = draw.color0_height = kSize;
        auto& target = draw.color_targets[0];
        target.base = guest;
        target.width = target.height = kSize;
        target.selected_mip_depth = kDepth;
        target.first_slice = target.programmed_slice_max = slice;
        target.slice_count = 1;
        target.tile_mode = kTile;
        target.native_layout_known = true;
        draw.draw_index = slice;
        draw.command_order = 10 + slice;
        return draw;
    }

    // Stores the red of texel (x, y, z) of the volume, as a byte value, at (x, y) of layer z.
    ComputeItem sample() const {
        const std::array<uint32_t, 13> code{
            0x7e080300u, 0x7e0a0301u, 0x7e0c0302u,   // v4..v6 = x, y, z
            0xf0000f10u, 0x00040004u,   // image_load v0..v3, 3D, T# at s16
            0x100000ffu, 0x437f0000u,   // v0 = v0 * 255
            0x060000f0u, 0x7e000f00u,   // v0 = u32(v0 + 0.5)
            0xf0200128u, 0x00020004u,   // image_store v0, 2D array, T# at s8
            0xbf810000u, 0xbf810000u};
        ShaderResource out{};
        out.cls = ResourceClass::StorageImage;
        out.img_dim = 5;
        out.binding = 5;
        out.sgpr_base = 8;
        out.format = DataFormat::Uint16;
        out.num_components = 1;
        out.width = out.height = kOutSize;
        out.depth = kDepth;
        out.gpu_addr = guest + kResultOffset;
        out.linear_row_pitch_bytes = kOutSize * sizeof(uint16_t);
        out.layer_stride_bytes = size_t{kOutSize} * kOutSize * sizeof(uint16_t);
        out.size = out.layer_stride_bytes * kDepth;
        ShaderResource in{};
        in.cls = ResourceClass::Texture;
        in.img_dim = 2;
        in.binding = 4;
        in.sgpr_base = 16;
        in.format = DataFormat::Unorm8;
        in.num_components = 4;
        in.width = in.height = kSize;
        in.depth = kDepth;
        in.tile_mode = kTile;
        in.gpu_addr = guest;
        in.size = static_cast<uint32_t>(volume_bytes);
        ShaderResourceTable table;
        table.resources = {in, out};
        ComputeShaderConfig config;
        config.user_sgprs.resize(24);
        config.local_x = config.local_y = kOutSize;
        config.local_z = kDepth;
        config.tidig_comp_cnt = 2;
        config.native_storage_format_support =
            native_storage_format_support_bit(DataFormat::Uint16, 1);
        ComputeItem item;
        item.spirv = recompile_compute(code.data(), code.size(), &table, config);
        EXPECT_FALSE(item.spirv.empty());
        item.resources = std::make_shared<ShaderResourceTable>(table);
        item.launch.threads_x = item.launch.threads_y = kOutSize;
        item.launch.local_x = item.launch.local_y = kOutSize;
        item.launch.threads_z = item.launch.local_z = kDepth;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        item.code_addr = 0x5905a5u;
        item.dispatch_index = 1;
        item.command_order = 20;
        return item;
    }

    // Adds one to every texel of a flat image, one layer of an array view, over the volume's start.
    ComputeItem count_up_flat_image() const {
        const std::array<uint32_t, 9> code{0x7e080300u, 0x7e0a0301u,
                                           0x7e0c0280u,   // v4..v6 = x, y, 0
                                           0xf0000128u, 0x00020004u,   // image_load v0, 2D array
                                           0x4a000081u,   // v0 = 1 + v0
                                           0xf0200128u, 0x00020004u,   // image_store v0
                                           0xbf810000u};
        ShaderResource image{};
        image.cls = ResourceClass::StorageImage;
        image.img_dim = 5;
        image.binding = 5;
        image.sgpr_base = 8;
        image.format = DataFormat::Uint16;
        image.num_components = 1;
        image.width = image.height = kOutSize;
        image.depth = 1;
        image.gpu_addr = guest;
        image.linear_row_pitch_bytes = kOutSize * sizeof(uint16_t);
        image.size = image.layer_stride_bytes = size_t{kOutSize} * kOutSize * sizeof(uint16_t);
        ShaderResourceTable table;
        table.resources = {image};
        ComputeShaderConfig config;
        config.user_sgprs.resize(24);
        config.local_x = config.local_y = kOutSize;
        config.tidig_comp_cnt = 1;
        config.native_storage_format_support =
            native_storage_format_support_bit(DataFormat::Uint16, 1);
        ComputeItem item;
        item.spirv = recompile_compute(code.data(), code.size(), &table, config);
        EXPECT_FALSE(item.spirv.empty());
        item.resources = std::make_shared<ShaderResourceTable>(table);
        item.launch.threads_x = item.launch.threads_y = kOutSize;
        item.launch.local_x = item.launch.local_y = kOutSize;
        item.launch.threads_z = item.launch.local_z = 1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        item.code_addr = 0x5905a6u;
        item.dispatch_index = 2;
        item.command_order = 30;
        return item;
    }

    void run() const {
        std::vector<DrawItem> draws;
        std::vector<SubmitOperation> order;
        order.reserve(kDepth + 1);
        draws.reserve(kDepth);
        for (uint32_t slice = 0; slice < kDepth; ++slice) {
            draws.push_back(fill_slice(slice));
            order.push_back({SubmitOperationKind::Draw, slice, draws.back().command_order});
        }
        const ComputeItem compute = sample();
        order.push_back(
            {SubmitOperationKind::Dispatch, compute.dispatch_index, compute.command_order});
        const OrderedSubmitResult result = execute_ordered_items(
            order, draws, {compute},
            [](const std::vector<DrawItem>& span, uint32_t, uint32_t) {
                render_submit_items(span, kSize, kSize);
                return RenderedFrame{};
            },
            [](const std::vector<ComputeItem>& items) {
                return prosper::frontend::execute_live_compute_items(items);
            },
            kSize, kSize);
        EXPECT_TRUE(result.compute_executed);
    }

    std::vector<uint16_t> layer(uint32_t z) const {
        std::vector<uint16_t> texels(size_t{kOutSize} * kOutSize);
        const size_t bytes = texels.size() * sizeof(uint16_t);
        std::memcpy(texels.data(), reinterpret_cast<const void*>(guest + kResultOffset + z * bytes),
                    bytes);
        return texels;
    }
    bool memory_untouched() const {
        const auto* bytes = reinterpret_cast<const uint8_t*>(guest);
        return std::all_of(bytes, bytes + volume_bytes, [](uint8_t b) { return b == 0xee; });
    }

    uint64_t guest = 0, physical = 0, volume_bytes = 0;
};

TEST_F(ComputeSamplesDrawnVolume, EverySliceComesFromTheRenderersImage) {
    run();
    for (uint32_t z = 0; z < kDepth; ++z)
        EXPECT_EQ(layer(z), std::vector<uint16_t>(size_t{kOutSize} * kOutSize, red_of(z))) << z;
    EXPECT_TRUE(memory_untouched()) << "the volume went through guest memory";

    // The renderer still holds the volume for the next program.
    std::memset(reinterpret_cast<void*>(guest + kResultOffset), 0, 0x1000);
    const ComputeItem again = sample();
    EXPECT_TRUE(prosper::frontend::execute_live_compute_items({again}));
    EXPECT_EQ(layer(2), std::vector<uint16_t>(size_t{kOutSize} * kOutSize, red_of(2)));
    EXPECT_TRUE(memory_untouched());
}

// Kena's opening cutscene: a compute result was stored over the start of a volume drawn earlier, and
// the programs that then read the result at that address were refused on every frame.
TEST_F(ComputeSamplesDrawnVolume, BytesWrittenOverItsStartAreNotTheRenderersAnyMore) {
    run();
    ASSERT_TRUE(prosper::gpu::is_live_render_target(guest));
    prosper::gpu::notify_guest_gpu_write(guest, 0x1000);
    EXPECT_FALSE(prosper::gpu::is_live_render_target(guest));
    EXPECT_FALSE(prosper::gpu::overlaps_unpublished_renderer_volume(guest, 0x1000));
    EXPECT_TRUE(prosper::gpu::overlaps_unpublished_renderer_volume(guest, 0x2000))
        << "a reader of more still gets the rest from the renderer";
}

// Beast of Reincarnation puts a flat image where a volume was. The volume went to guest memory for
// it, and the dispatch was then refused because the renderer had owned the address before that.
TEST_F(ComputeSamplesDrawnVolume, AFlatImageOverTheVolumeStartsFromItsBytes) {
    run();
    ASSERT_TRUE(prosper::gpu::overlaps_unpublished_renderer_volume(guest, 1));
    EXPECT_TRUE(prosper::frontend::execute_live_compute_items({count_up_flat_image()}));
    EXPECT_FALSE(prosper::gpu::overlaps_unpublished_renderer_volume(guest, 1));
    uint16_t first = 0;
    std::memcpy(&first, reinterpret_cast<const void*>(guest), sizeof first);
    EXPECT_EQ(first, red_of(0) + 1);
}
}   // namespace
