// A depth cube a compute program filled and draws then drew faces of (Kena's lamp shadows, GTA V's
// shadow cube): a face shows its newest writer, and a cube whose faces were all drawn afterwards is
// gathered on the GPU like any drawn cube.
#include "fixtures/retained_depth_cube_gpu.h"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_renderer.hpp"

#include <array>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <gtest/gtest.h>
#include <memory>
#include <vector>

namespace {
using namespace prosper::gpu;
using namespace prosper::test;

constexpr uint32_t kSize = 8, kFaces = 6;
constexpr size_t kFaceBytes = size_t{kSize} * kSize * sizeof(uint16_t);
constexpr uint64_t kGuestBytes = 0x10000, kComputeOrder = 10, kDrawOrder = 20;

class DepthCubeAfterCompute : public testing::Test {
protected:
    static void SetUpTestSuite() {
        // NOLINTBEGIN(concurrency-mt-unsafe): one thread
        setenv("PROSPER_GPU_REPLAY_DS_SEEDS", "1", 1);
        setenv("PROSPER_COMPUTE_IMAGE_CACHE_MIN_KB", "0", 1);
        setenv("PROSPER_COMPUTE_STORAGE_IMAGE_CACHE_MIN_KB", "0", 1);
        // NOLINTEND(concurrency-mt-unsafe)
        prosper::register_builtin_hle();
        ASSERT_TRUE(render_vk_ctx().ok);
        prosper::frontend::register_live_compute();
        prosper::frontend::register_live_renderer(".", false);
    }
    void SetUp() override {
        const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapNamedFlexibleMemory"));
        ASSERT_TRUE(map);
        ASSERT_EQ(map(reinterpret_cast<uint64_t>(&guest), kGuestBytes, 2, 0,
                      reinterpret_cast<uint64_t>("cube"), 0),
                  0u);
        std::memset(reinterpret_cast<void*>(guest), 0x55, kGuestBytes);
    }
    void TearDown() override {
        prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap"))(guest, kGuestBytes, 0, 0, 0, 0);
    }

    ShaderResource cube(ResourceClass cls) const {
        ShaderResource r{};
        const bool sampled = cls == ResourceClass::Texture;
        r.cls = cls;
        r.img_dim = sampled ? 3 : 5;
        r.format = sampled ? DataFormat::Unorm16 : DataFormat::Uint16;
        r.binding = sampled ? 4 : 5;
        r.sgpr_base = 8;
        r.num_components = 1;
        r.width = r.height = kSize;
        r.depth = kFaces;
        r.gpu_addr = guest;
        r.size = static_cast<uint32_t>(kFaceBytes * kFaces);
        r.linear_row_pitch_bytes = kSize * sizeof(uint16_t);
        r.layer_stride_bytes = static_cast<uint32_t>(kFaceBytes);
        return r;
    }

    // Stores (face + 1) << 12 into every texel of each face.
    ComputeItem fill() const {
        const std::array<uint32_t, 9> code{0x7e080300u, 0x7e0a0301u,
                                           0x7e0c0302u,   // v4..v6 = x, y, face
                                           0x4a060481u,   // v3 = face + 1
                                           0x3400068cu,   // v0 = v3 << 12
                                           0xf0200128u, 0x00020004u,   // image_store x, 2D array
                                           0xbf810000u, 0xbf810000u};
        ShaderResourceTable table;
        table.resources.push_back(cube(ResourceClass::StorageImage));
        ComputeShaderConfig config;
        config.user_sgprs.resize(16);
        config.local_x = config.local_y = kSize;
        config.local_z = kFaces;
        config.tidig_comp_cnt = 2;
        config.native_storage_format_support =
            native_storage_format_support_bit(DataFormat::Uint16, 1);
        ComputeItem item;
        item.spirv = recompile_compute(code.data(), code.size(), &table, config);
        EXPECT_FALSE(item.spirv.empty());
        item.resources = std::make_shared<ShaderResourceTable>(table);
        item.launch.threads_x = item.launch.threads_y = kSize;
        item.launch.local_x = item.launch.local_y = kSize;
        item.launch.threads_z = item.launch.local_z = kFaces;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        item.code_addr = 0x5905a4u;
        item.dispatch_index = 1;
        item.command_order = kComputeOrder;
        return item;
    }

    DrawItem sample(uint32_t face) const {
        const std::array<uint32_t, 15> vs{0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u,
                                          0x7E0A02F6u, 0x7E0C02F2u, 0x10020B01u, 0x08020D01u,
                                          0x10040B02u, 0x08040D02u, 0x7E060280u, 0x7E0802F2u,
                                          0xF80008CFu, 0x04030201u, 0xBF810000u};
        const std::array<uint32_t, 11> ps{
            0x7e0002ffu, 0x3fc00000u, 0x7e0202ffu,
            0x3fc00000u, 0x7e0402ffu, std::bit_cast<uint32_t>(static_cast<float>(face)),
            0xf09c0f18u, 0x00820000u, 0xf800080fu,
            0x03020100u, 0xbf810000u};
        auto table = std::make_shared<ShaderResourceTable>();
        table->resources.push_back(cube(ResourceClass::Texture));
        DrawItem draw;
        draw.vs = recompile_vertex(vs.data(), vs.size());
        draw.vertex_count = 3;
        draw.fs = recompile_fragment(ps.data(), ps.size(), table.get());
        EXPECT_FALSE(draw.fs.empty());
        draw.prt = table;
        draw.ps.topology = 3;
        draw.ps.color_write_mask = 15;
        draw.color0_base = 0x7b000000;
        draw.color0_width = draw.color0_height = kSize;
        draw.draw_index = 2;
        draw.command_order = kDrawOrder;
        return draw;
    }

    // The faces of `mask` as a depth pass leaves them, at the command order of that pass.
    void draw_faces(uint32_t mask, uint64_t order) const {
        const BackendPersistentResourceGuard guard;
        std::vector<GpuCaptureDsSeed> seeds;
        seeds.reserve(kFaces);
        for (uint32_t face = 0; face < kFaces; ++face) {
            if (!(mask >> face & 1u)) continue;
            GpuCaptureDsSeed& seed = seeds.emplace_back();
            seed.depth_read_base = seed.depth_write_base = guest;
            seed.width = seed.height = kSize;
            seed.slice = face;
            seed.format = GpuCaptureDsFormat::D32Float;
            seed.depth_valid = true;
            seed.depth.resize(size_t{kSize} * kSize * sizeof(float));
            const float depth = static_cast<float>(face + 9) / 16.0f;
            for (size_t at = 0; at < seed.depth.size(); at += sizeof(float))
                std::memcpy(seed.depth.data() + at, &depth, sizeof(depth));
        }
        std::string error;
        ASSERT_TRUE(restore_gpu_replay_ds_seeds(seeds, error)) << error;
        for (auto& [key, image] : persistent_ds_cache())
            if (key.dr == guest && (mask >> key.slice & 1u) && image.depth_valid)
                note_persistent_ds_depth_write(image, true, true, order);
    }

    // Red of the sampled face after the compute program ran and the faces of `mask` were drawn.
    int sampled(uint32_t face, uint32_t mask, uint64_t order = kDrawOrder - 5) {
        const ComputeItem compute = fill();
        const DrawItem draw = sample(face);
        int red = -1;
        execute_ordered_items(
            {{SubmitOperationKind::Dispatch, compute.dispatch_index, compute.command_order},
             {SubmitOperationKind::Draw, draw.draw_index, draw.command_order}},
            {draw}, {compute},
            [&](const std::vector<DrawItem>& draws, uint32_t, uint32_t) {
                render_submit_items(draws, kSize, kSize);   // sees the program's writes
                draw_faces(mask, order);
                const std::vector<uint8_t> image = render_submit_items(draws, kSize, kSize);
                const size_t at = (size_t{kSize} * (kSize / 2) + kSize / 2) * 4;
                if (image.size() == size_t{kSize} * kSize * 4) red = image[at];
                return RenderedFrame{};
            },
            [](const std::vector<ComputeItem>& items) {
                return prosper::frontend::execute_live_compute_items(items);
            },
            kSize, kSize);
        return red;
    }

    static int computed(uint32_t face) {
        return static_cast<int>(std::lround(((face + 1) << 12) / 257.0));
    }
    static int drawn(uint32_t face) {
        return static_cast<int>(std::lround((face + 9) / 16.0 * 255.0));
    }

    uint64_t guest = 0;
};

TEST_F(DepthCubeAfterCompute, WithoutDrawnFacesTheComputeResultIsSampled) {
    EXPECT_NEAR(sampled(3, 0u), computed(3), 1);
}

TEST_F(DepthCubeAfterCompute, AFaceShowsItsNewestWriter) {
    EXPECT_NEAR(sampled(2, 0x04u), drawn(2), 1);
    EXPECT_NEAR(sampled(3, 0x04u), computed(3), 1);
}

TEST_F(DepthCubeAfterCompute, FacesDrawnBeforeTheProgramAreReplaced) {
    EXPECT_NEAR(sampled(2, 0x3fu, kComputeOrder - 5), computed(2), 1);
}

TEST_F(DepthCubeAfterCompute, ACubeDrawnWholeAfterwardsIsGatheredOnTheGpu) {
    const uint64_t before = depth_cube_gpu_copy_stats().copies;
    EXPECT_NEAR(sampled(4, 0x3fu), drawn(4), 1);
    EXPECT_EQ(depth_cube_gpu_copy_stats().copies, before + 1);
}
}   // namespace
