// A pixel shader that samples a cube gets the face, the texel and the level it asks for. Every read
// used to get level zero, so reflections had no roughness and Kena's sky gave no light. A compute
// shader too: Ninja Gaiden 4 lights its picture in one, from an array of six cubes.
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/cube_sampling.hpp"
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/texture/bc_decode.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_renderer.hpp"
#include "shared/live/submit_renderer/guest_cube_image.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <ostream>
#include <vector>

namespace {
using namespace prosper::gpu;

constexpr uint32_t kSize = 128, kLevels = 8, kFaces = 6, kTarget = 8;

struct Case {
    const char* name;
    DataFormat format;
    uint32_t channels, element_bytes, tile;
};
void PrintTo(const Case& c, std::ostream* out) {
    *out << c.name;
}

constexpr uint32_t red_of(uint32_t face, uint32_t cube = 0) {
    return face * 40 + 10 + cube * 12;
}
constexpr uint32_t green_of(uint32_t level) {
    return level * 30 + 5;
}

// A texel, or a block of one colour, with these two values out of 255. A half float holds 8 times
// as much, more than an eight-bit texel can.
std::array<uint8_t, 16> element(const Case& c, uint32_t red, uint32_t green) {
    std::array<uint8_t, 16> out{};
    if (c.format == DataFormat::Bc5) {
        out[0] = out[1] = static_cast<uint8_t>(red);
        out[8] = out[9] = static_cast<uint8_t>(green);
        return out;
    }
    if (c.format == DataFormat::Float16) {
        const std::array<uint16_t, 2> halves{
            float_to_half(static_cast<float>(red) * 8.0f / 255.0f),
            float_to_half(static_cast<float>(green) * 8.0f / 255.0f)};
        std::memcpy(out.data(), halves.data(), sizeof halves);
        return out;
    }
    out = {static_cast<uint8_t>(red), static_cast<uint8_t>(green), 0, 255};
    return out;
}

class DrawCubeTextures : public ::testing::TestWithParam<Case> {
protected:
    static void SetUpTestSuite() { prosper::frontend::register_live_renderer(".", false); }

    void SetUp() override {
        const Case& c = GetParam();
        const uint32_t block = bc_block_bytes(c.format) ? 4u : 1u;
        cube_.cls = ResourceClass::Texture;
        cube_.binding = 4;
        cube_.sgpr_base = 8;
        cube_.img_dim = 1;
        cube_.width = cube_.height = kSize;
        cube_.depth = 1;
        cube_.format = c.format;
        cube_.num_components = c.channels;
        cube_.tile_mode = c.tile;
        cube_.declared_mip_levels = kLevels;
        cube_.mip_chain_element_width = cube_.mip_chain_element_height = kSize / block;
        cube_.mip_chain_bytes_per_block = c.element_bytes;
        cube_.mip_chain_max_level = kLevels - 1;
        cube_.max_lod = static_cast<float>(kLevels - 1);
        cube_.mag_filter = cube_.min_filter = 0;
        for (uint32_t i = 0; i < 4; ++i) cube_.swizzle[i] = 4 + i;
        // Level zero of the small block-compressed cube shares the packed tail with the others.
        const TiledMipLevelLayout first = tiled_mip_level_layout(
            kSize / block, kSize / block, c.element_bytes, c.tile, kLevels - 1, 0);
        ASSERT_TRUE(first.supported);
        cube_.in_mip_tail = first.in_tail;
        if (first.in_tail) {
            cube_.mip_tail_bytes = static_cast<uint32_t>(first.tail_block_bytes);
            cube_.mip_tail_x = first.tail_x;
            cube_.mip_tail_y = first.tail_y;
        }
        const MipChainPlan plan = block == 4u
                                      ? shader_resource_block_mip_chain_plan(cube_, c.element_bytes)
                                      : shader_resource_mip_chain_plan(cube_);
        ASSERT_TRUE(plan.valid);
        ASSERT_EQ(plan.level_count, kLevels);
        stride_ = plan.allocation_bytes;
        cube_.layer_stride_bytes = static_cast<uint32_t>(stride_);
        cube_.layer_mip_offset_bytes = static_cast<uint32_t>(plan.levels[0].byte_offset);
        plan_ = plan;
        cube_.img_dim = 3;
        cube_.gpu_addr = 0x79000000;
        fill(1);
    }

    // An array of this many cubes.
    void fill(uint32_t cubes) {
        const Case& c = GetParam();
        const uint32_t block = bc_block_bytes(c.format) ? 4u : 1u;
        guest_.assign(stride_ * kFaces * cubes, 0xee);
        for (uint32_t layer = 0; layer < kFaces * cubes; ++layer)
            for (uint32_t level = 0; level < kLevels; ++level) {
                const MipChainLevel& at = plan_.levels[level];
                const uint32_t side = (at.width + block - 1u) / block;
                std::vector<uint8_t> texels(size_t{side} * side * c.element_bytes);
                for (uint32_t i = 0; i < side * side; ++i) {
                    // Level zero tells the quarters of the face apart, too.
                    const uint32_t quarter = (i % side * 2u / side) + (i / side * 2u / side) * 2u;
                    const auto bytes = element(c, red_of(layer % kFaces, layer / kFaces),
                                               green_of(level) + (level ? 0u : quarter * 60u));
                    std::memcpy(&texels[size_t{i} * c.element_bytes], bytes.data(),
                                c.element_bytes);
                }
                uint8_t* allocation = guest_.data() + layer * stride_ + at.byte_offset;
                if (at.in_tail)
                    tile_surface_level(allocation, at.tail_block_bytes, texels.data(), side, side,
                                       c.tile, c.element_bytes, at.tail_x, at.tail_y);
                else
                    tile_surface(allocation, texels.data(), side, side, c.tile, 0, c.element_bytes);
            }
        cube_.depth = kFaces * cubes;
        cube_.size = static_cast<uint32_t>(guest_.size());
        cube_.host_data = guest_.data();
        cube_.host_data_size = guest_.size();
    }

    static uint32_t bits(float value) { return std::bit_cast<uint32_t>(value); }

    // Red and green out of 255 of pixel (4, 4). `ps` leaves the address in v[4:7], and `after` may
    // change the result in v0 and v1.
    std::array<uint32_t, 2> sampled(std::vector<uint32_t> ps, uint32_t opcode,
                                    const std::vector<uint32_t>& after = {}) {
        const float scale = GetParam().format == DataFormat::Float16 ? 0.125f : 1.0f;
        const uint32_t rest[] = {0xf0000f18u | (opcode << 18u),
                                 0x00820004u,
                                 0xbf8c3f70u,
                                 0x100000ffu,
                                 bits(scale),
                                 0x100202ffu,
                                 bits(scale)};
        const uint32_t output[] = {0x7e040280u, 0x7e0602f2u, 0xf800180fu, 0x03020100u, 0xbf810000u};
        ps.insert(ps.end(), std::begin(rest), std::end(rest));
        ps.insert(ps.end(), after.begin(), after.end());
        ps.insert(ps.end(), std::begin(output), std::end(output));
        static const uint32_t vs[] = {
            0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u,
            0x7E0C02F2u, 0x10020B01u, 0x08020D01u, 0x10040B02u, 0x08040D02u,
            0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u,
        };
        auto table = std::make_shared<ShaderResourceTable>();
        table->resources.push_back(cube_);
        DrawItem item;
        item.vs = recompile_vertex(vs, std::size(vs));
        const PixelSystemInputMapping positions{0x300u, 0x300u};
        item.fs = recompile_fragment(ps.data(), ps.size(), table.get(), &positions);
        EXPECT_FALSE(item.fs.empty());
        item.prt = std::move(table);
        item.vertex_count = 3;
        item.ps.topology = 3;
        item.ps.color_write_mask = 15;
        item.color0_base = 0x77000000;
        item.color0_width = item.color0_height = kTarget;
        const auto pixels = render_submit_items({item}, kTarget, kTarget);
        EXPECT_EQ(pixels.size(), size_t{kTarget} * kTarget * 4u);
        constexpr size_t kPixel = size_t{4} * kTarget * 4 + 16;
        return pixels.size() <= kPixel + 1
                   ? std::array<uint32_t, 2>{}
                   : std::array<uint32_t, 2>{pixels[kPixel], pixels[kPixel + 1]};
    }

    // The same of a compute shader's one invocation.
    std::array<uint32_t, 2> computed(std::vector<uint32_t> cs, uint32_t opcode) {
        const uint32_t rest[] = {0xf0000f18u | (opcode << 18u),
                                 0x00820004u,
                                 0xbf8c3f70u,
                                 0xe0700000u,
                                 0x80010000u,   // buffer_store_dword v0, s[4:7]
                                 0xe0700004u,
                                 0x80010100u,   // v1 behind it
                                 0xbf810000u};
        cs.insert(cs.end(), std::begin(rest), std::end(rest));
        // The buffers stay where they are: a dispatch may write one after the test has moved on.
        static std::vector<std::unique_ptr<std::array<float, 64>>> results;
        results.push_back(std::make_unique<std::array<float, 64>>());
        ShaderResource out{};
        out.cls = ResourceClass::ConstantBuffer;
        out.format = DataFormat::Uint32;
        out.num_components = 1;
        out.binding = 3;
        out.sgpr_base = 4;
        out.stride = 4;
        out.size = sizeof(*results.back());
        out.gpu_addr = reinterpret_cast<uint64_t>(results.back()->data());
        ComputeShaderConfig config;
        config.wave_size = 64;
        config.user_sgprs.resize(20);
        static uint32_t dispatches = 0;
        ComputeItem item;
        item.resources = std::make_shared<ShaderResourceTable>();
        item.resources->resources = {out, cube_};
        item.code_addr = 0x4a37000000ull + ++dispatches * 0x100ull;
        item.spirv = recompile_compute(cs.data(), cs.size(), item.resources.get(), config,
                                       {RecompileDiagnosticStage::Compute, item.code_addr});
        EXPECT_FALSE(item.spirv.empty()) << last_terminal_reject_reason(item.code_addr);
        item.user_sgprs = config.user_sgprs;
        item.dispatch_index = dispatches;
        item.command_order = uint64_t{dispatches} * 10;
        item.launch.threads_x = item.launch.threads_y = item.launch.threads_z = 1;
        item.launch.local_x = item.launch.local_y = item.launch.local_z = 1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        const auto done = execute_ordered_items(
            {{SubmitOperationKind::Dispatch, item.dispatch_index, item.command_order}}, {}, {item},
            [](const std::vector<DrawItem>&, uint32_t, uint32_t) { return RenderedFrame{}; },
            [](const std::vector<ComputeItem>& batch) {
                return prosper::frontend::execute_live_compute_items(batch);
            },
            1, 1);
        EXPECT_TRUE(done.compute_executed);
        const float scale = GetParam().format == DataFormat::Float16 ? 0.125f : 1.0f;
        const auto of_255 = [&](float value) {
            return static_cast<uint32_t>(std::lround(value * scale * 255.0f));
        };
        return {of_255((*results.back())[0]), of_255((*results.back())[1])};
    }

    static std::vector<uint32_t> at(float x, float y, uint32_t face, float level) {
        return {0x7e0802ffu, bits(x),     0x7e0a02ffu,
                bits(y),     0x7e0c02ffu, bits(static_cast<float>(face)),
                0x7e0e02ffu, bits(level)};
    }

    static void expect_colour(std::array<uint32_t, 2> actual, uint32_t red, uint32_t green) {
        EXPECT_NEAR(actual[0], red, 1);
        EXPECT_NEAR(actual[1], green, 1);
    }

    static constexpr uint32_t kSample = 0x20, kSampleL = 0x24, kSampleB = 0x25, kSampleLz = 0x27;

    ShaderResource cube_{};
    MipChainPlan plan_;
    uint64_t stride_ = 0;
    std::vector<uint8_t> guest_;
};

TEST_P(DrawCubeTextures, EveryFaceAndLevelIsItsOwn) {
    for (uint32_t face = 0; face < kFaces; ++face)
        for (uint32_t level = 0; level < kLevels; ++level) {
            SCOPED_TRACE(::testing::Message() << "face " << face << " level " << level);
            expect_colour(sampled(at(1.25f, 1.25f, face, static_cast<float>(level)), kSampleL),
                          red_of(face), green_of(level));
        }
}

TEST_P(DrawCubeTextures, AFaceIsNeitherTurnedNorMirrored) {
    for (uint32_t face = 0; face < kFaces; ++face)
        for (uint32_t quarter = 0; quarter < 4; ++quarter) {
            SCOPED_TRACE(::testing::Message() << "face " << face << " quarter " << quarter);
            const float x = quarter & 1u ? 1.75f : 1.25f, y = quarter & 2u ? 1.75f : 1.25f;
            // Without a level in the instruction the fourth operand is not one.
            expect_colour(sampled(at(x, y, face, 5.0f), kSampleLz), red_of(face),
                          green_of(0) + quarter * 60u);
        }
}

// The face operand of an array is 8 * cube + face. Every read used to get face five of the first cube:
// Dragon Quest VII reflected a daylight sky at night, and the picture was white.
TEST_P(DrawCubeTextures, TheShaderPicksTheCubeOfAnArray) {
    fill(3);
    for (uint32_t cube = 0; cube < 3; ++cube)
        for (uint32_t face = 0; face < kFaces; ++face)
            for (const uint32_t level : {0u, 3u, kLevels - 1u}) {
                SCOPED_TRACE(::testing::Message()
                             << "cube " << cube << " face " << face << " level " << level);
                expect_colour(
                    sampled(at(1.25f, 1.25f, cube * 8 + face, static_cast<float>(level)), kSampleL),
                    red_of(face, cube), green_of(level));
            }
    // Beyond the last cube is the last one.
    expect_colour(sampled(at(1.25f, 1.25f, 7 * 8 + 4, 2.0f), kSampleL), red_of(4, 2), green_of(2));
}

TEST_P(DrawCubeTextures, ADispatchReadsTheFaceAndTheLevelItAsksFor) {
    for (uint32_t face = 0; face < kFaces; ++face)
        for (const uint32_t level : {0u, 1u, 3u, kLevels - 1u}) {
            SCOPED_TRACE(::testing::Message() << "face " << face << " level " << level);
            expect_colour(computed(at(1.25f, 1.25f, face, static_cast<float>(level)), kSampleL),
                          red_of(face), green_of(level));
        }
    // The lower right quarter; without a level in the instruction the fourth operand is not one.
    expect_colour(computed(at(1.75f, 1.75f, 2, 5.0f), kSampleLz), red_of(2), green_of(0) + 180u);
}

TEST_P(DrawCubeTextures, ADispatchPicksTheCubeOfAnArray) {
    fill(3);
    for (uint32_t cube = 0; cube < 3; ++cube)
        for (const uint32_t level : {0u, 3u}) {
            SCOPED_TRACE(::testing::Message() << "cube " << cube << " level " << level);
            expect_colour(
                computed(at(1.25f, 1.25f, cube * 8 + 4, static_cast<float>(level)), kSampleL),
                red_of(4, cube), green_of(level));
        }
}

// The size query and the sample have to agree on what the texture is.
TEST_P(DrawCubeTextures, AnArrayReportsItsFaces) {
    fill(3);
    std::vector<uint32_t> ps = at(1.25f, 1.25f, 8 + 2, 1.0f);
    // v_mov_b32 v9, 0; image_get_resinfo v8, v9, s[8:15] dmask:z dim:CUBE
    ps.insert(ps.end(), {0x7e120280u, 0xf0380418u, 0x00020809u});
    // v0 = float(v8) / 255
    expect_colour(sampled(ps, kSampleL, {0x7e000d08u, 0x100000ffu, bits(1.0f / 255.0f)}), 18,
                  green_of(1));
}

TEST_P(DrawCubeTextures, ACaptureHoldsEveryCubeOfAnArray) {
    cube_.size = 0;
    const uint64_t one = gpu_capture_resource_footprint(cube_);
    cube_.depth = 3 * kFaces;
    EXPECT_EQ(gpu_capture_resource_footprint(cube_), one + 2 * kFaces * stride_);
}

// One pixel covers an eighth of the face, 16 texels: level 4.
TEST_P(DrawCubeTextures, TheSizeOnScreenSelectsTheLevel) {
    const uint32_t eighth = bits(0.125f), one = bits(1.0f), face = bits(2.0f);
    // v4 = x / 8 + 1, v5 = y / 8 + 1, v6 = face
    expect_colour(sampled({0x100800ffu, eighth, 0x060808ffu, one, 0x100a02ffu, eighth, 0x060a0affu,
                           one, 0x7e0c02ffu, face},
                          kSample),
                  red_of(2), green_of(4));
    // v4 = 2 is the bias, and the address follows it
    expect_colour(sampled({0x100a00ffu, eighth, 0x060a0affu, one, 0x100c02ffu, eighth, 0x060c0cffu,
                           one, 0x7e0e02ffu, face, 0x7e0802ffu, bits(2.0f)},
                          kSampleB),
                  red_of(2), green_of(6));
}

TEST_P(DrawCubeTextures, OneLevelIsEnough) {
    cube_.declared_mip_levels = 1;
    expect_colour(sampled(at(1.25f, 1.25f, 5, 3.0f), kSampleL), red_of(5), green_of(0));
}

TEST_P(DrawCubeTextures, MetadataThatSaysClearedHidesTheTexels) {
    if (GetParam().format != DataFormat::Unorm8 || GetParam().tile != 27u)
        GTEST_SKIP() << "no metadata";
    cube_.compression_enabled = true;
    cube_.metadata_addr = 0x79800000;
    std::vector<uint8_t> metadata(static_cast<size_t>(gpu_capture_dcc_metadata_footprint(cube_)),
                                  0xc0);
    ASSERT_FALSE(metadata.empty());
    cube_.dcc_metadata_host_data = metadata.data();
    cube_.dcc_metadata_host_data_size = metadata.size();
    expect_colour(sampled(at(1.25f, 1.25f, 3, 2.0f), kSampleL), 255, 255);
    std::fill(metadata.begin(), metadata.end(), uint8_t{0xff});
    expect_colour(sampled(at(1.25f, 1.25f, 3, 2.0f), kSampleL), red_of(3), green_of(2));
}

TEST(GuestCube, ANullDescriptorIsBlack) {
    using namespace prosper::frontend::submit_renderer;
    const GuestCube cube = load_guest_cube({}, 1, +[](VkFormat) { return true; });
    EXPECT_EQ(cube.size, 1u);
    EXPECT_EQ(cube.levels, 1u);
    ASSERT_TRUE(cube.pixels);
    EXPECT_EQ(*cube.pixels, std::vector<uint8_t>(24));
}

TEST(GuestCube, AnArrayStopsAtTheLayersAnImageCanHave) {
    std::vector<uint8_t> texels(size_t{256} * 2400);
    ShaderResource cube{};
    cube.cls = ResourceClass::Texture;
    cube.img_dim = 3;
    cube.width = cube.height = 1;
    cube.format = DataFormat::Unorm8;
    cube.num_components = 4;
    cube.declared_mip_levels = 1;
    cube.layer_stride_bytes = 256;
    cube.gpu_addr = 0x79000000;
    cube.host_data = texels.data();
    cube.host_data_size = texels.size();
    const auto faces = [&](uint32_t depth) {
        cube.depth = depth;
        return prosper::frontend::submit_renderer::load_guest_cube(
                   cube, 1, +[](VkFormat) { return true; }, true)
            .faces;
    };
    EXPECT_EQ(faces(2046), 2046u);
    EXPECT_EQ(faces(2400), 2046u);
}

INSTANTIATE_TEST_SUITE_P(Formats, DrawCubeTextures,
                         ::testing::Values(Case{"Unorm8x4", DataFormat::Unorm8, 4, 4, 9},
                                           Case{"Unorm8x4RenderTiles", DataFormat::Unorm8, 4, 4,
                                                27},
                                           Case{"Float16x4", DataFormat::Float16, 4, 8, 27},
                                           Case{"Bc5", DataFormat::Bc5, 2, 16, 9}),
                         [](const auto& info) { return info.param.name; });

TEST(DrawCubeSampling, DepthCubesAndComparisonsKeepTheStackedFaces) {
    ShaderResource cube{};
    cube.cls = ResourceClass::Texture;
    cube.img_dim = 3;
    cube.width = cube.height = 64;
    cube.depth = 6;
    cube.format = DataFormat::Float16;
    cube.num_components = 4;
    EXPECT_TRUE(draw_samples_cube_image(cube));
    const auto with = [&](auto change) {
        ShaderResource other = cube;
        change(other);
        return draw_samples_cube_image(other);
    };
    EXPECT_FALSE(with([](ShaderResource& r) { r.depth_compare = true; }));
    EXPECT_FALSE(with([](ShaderResource& r) { r.format = DataFormat::Unorm16; }));
    EXPECT_FALSE(with([](ShaderResource& r) { r.format = DataFormat::Float32; }));
    EXPECT_FALSE(with([](ShaderResource& r) { r.num_components = 3; }));
    EXPECT_FALSE(with([](ShaderResource& r) { r.depth = 1; }));
    EXPECT_FALSE(with([](ShaderResource& r) { r.height = 32; }));
    EXPECT_FALSE(with([](ShaderResource& r) { r.img_dim = 5; }));
    EXPECT_FALSE(with([](ShaderResource& r) { r.cls = ResourceClass::StorageImage; }));
}

TEST(DrawCubeSampling, OnlyWholeCubesOfAnArrayCount) {
    ShaderResource cube{};
    cube.cls = ResourceClass::Texture;
    cube.img_dim = 3;
    cube.width = cube.height = 64;
    cube.format = DataFormat::Bc6;
    cube.num_components = 3;
    for (const auto& [depth, faces] : {std::pair{6u, 6u}, {11u, 6u}, {12u, 12u}, {102u, 102u}}) {
        SCOPED_TRACE(depth);
        cube.depth = depth;
        EXPECT_EQ(cube_faces(cube), faces);
        EXPECT_EQ(draw_samples_cube_array(cube), faces > 6u);
    }
}
}   // namespace
