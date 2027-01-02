// A cube rendered face by face and level by level, then read as one layered texture (#1890): a reader
// of all faces, or of a level in the packed mip tail, must see what was drawn.
#include "gpu/memory/in_place_use.hpp"
#include "gpu/memory/known_fills.hpp"
#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/renderer_volume_publication.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/present/videoout_present.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/state/render_state.hpp"
#include "gpu/texture/tile.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "host/image/exec_image.hpp"
#include "host/memory/gpu_completion.hpp"
#include "fixtures/deferred_result_mapping.hpp"
#include "fixtures/filled_volume_image.hpp"
#include "shared/live/layer_writeback.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_renderer.hpp"
#include "shared/live/small_target_writeback.hpp"
#include "shared/live/submit_renderer/guest_cube_image.hpp"
#include "shared/live/submit_renderer/sampled_metadata.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

using namespace prosper::gpu;
namespace P = prosper::agc::Pm4;

namespace {

constexpr uint32_t kSize = 128, kMaxMip = 7, kFaces = 6, kTile = 9, kTarget = 8;
constexpr uint64_t kGuestBytes = 0x200000, kScratch = 0x1c0000;

struct Colour {
    uint32_t red, green;
};
constexpr Colour colour_of(uint32_t face, uint32_t level) {
    return {face * 40 + 10, level * 30 + 5};
}

struct Shape {
    uint32_t width = kSize, height = kSize, max_mip = kMaxMip, layers = kFaces, tile = kTile;
};

class LayerWriteback : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        prosper::register_builtin_hle();
        prosper::frontend::register_live_renderer(".", false);
    }

    void SetUp() override {
        const auto alloc = prosper::Hle::lookup(prosper::nid_hash("sceKernelAllocateDirectMemory"));
        const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapDirectMemory"));
        ASSERT_TRUE(alloc && map);
        ASSERT_EQ(alloc(0, 0x200000000ull, kGuestBytes, 0x10000, 0,
                        reinterpret_cast<uint64_t>(&physical_)),
                  0u);
        ASSERT_EQ(map(reinterpret_cast<uint64_t>(&guest_), kGuestBytes, 2, 0, physical_, 0x10000),
                  0u);
        ASSERT_NE(guest_, 0u);
        fill_guest(0xee);
        stride_ = tiled_mip_chain_bytes(kSize, kSize, 4, kTile, kMaxMip);
        ASSERT_TRUE(stride_ && stride_ * kFaces <= kScratch);
    }

    void TearDown() override {
        if (!guest_) return;
        prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap"))(guest_, kGuestBytes, 0, 0, 0, 0);
        prosper::Hle::lookup(prosper::nid_hash("sceKernelReleaseDirectMemory"))(
            physical_, kGuestBytes, 0, 0, 0, 0);
    }

    void fill_guest(int byte) const {
        std::memset(reinterpret_cast<void*>(guest_), byte, kScratch);
        notify_guest_gpu_write(guest_, kScratch);
    }

    ColorTargetState face_target(uint32_t face, uint32_t level) const {
        GpuState state;
        state.cx[P::CB_COLOR0_BASE] = static_cast<uint32_t>(guest_ >> 8u);
        state.cx[P::CB_COLOR0_BASE_EXT] = static_cast<uint32_t>(guest_ >> 40u);
        state.cx[P::CB_COLOR0_INFO] = 10u << P::CB_COLOR0_INFO_FORMAT_SHIFT;   // 8_8_8_8 UNORM
        state.cx[P::CB_COLOR0_VIEW] = face | (face << P::CB_COLOR0_VIEW_SLICE_MAX_SHIFT) |
                                      (level << P::CB_COLOR0_VIEW_MIP_LEVEL_SHIFT);
        state.cx[P::CB_COLOR0_ATTRIB2] =
            (shape_.height - 1u) | ((shape_.width - 1u) << P::CB_COLOR0_ATTRIB2_MIP0_WIDTH_SHIFT) |
            (shape_.max_mip << P::CB_COLOR0_ATTRIB2_MAX_MIP_SHIFT);
        state.cx[P::CB_COLOR0_ATTRIB3] = (shape_.layers - 1u) |
                                         (shape_.tile << P::CB_COLOR0_ATTRIB3_COLOR_SW_MODE_SHIFT) |
                                         (1u << P::CB_COLOR0_ATTRIB3_RESOURCE_TYPE_SHIFT);
        return extract_render_state(state).color_targets[0];
    }

    static DrawItem draw(const std::vector<uint32_t>& ps, uint64_t target, uint32_t width,
                         uint32_t height, std::shared_ptr<ShaderResourceTable> table) {
        static const uint32_t vs[] = {
            0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u,
            0x7E0C02F2u, 0x10020B01u, 0x08020D01u, 0x10040B02u, 0x08040D02u,
            0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u,
        };
        DrawItem item;
        item.vs = recompile_vertex(vs, std::size(vs));
        const PixelSystemInputMapping positions{0x300u, 0x300u};
        item.fs = recompile_fragment(ps.data(), ps.size(), table.get(), &positions);
        EXPECT_FALSE(item.fs.empty());
        item.prt = std::move(table);
        item.vertex_count = 3;
        item.ps.topology = 3;
        item.ps.color_write_mask = 15;
        item.ps.color0_format = VK_FORMAT_R8G8B8A8_UNORM;
        item.color0_base = target;
        item.color0_width = width;
        item.color0_height = height;
        return item;
    }

    DrawItem face_draw(uint32_t face, uint32_t level, Colour colour) const {
        const auto channel = [](uint32_t value) {
            return std::bit_cast<uint32_t>(static_cast<float>(value) / 255.0f);
        };
        const ColorTargetState state = face_target(face, level);
        DrawItem item =
            draw({0x7e0002ffu, channel(colour.red), 0x7e0202ffu, channel(colour.green), 0x7e040280u,
                  0x7e0602f2u, 0xf800000fu, 0x03020100u, 0xbf810000u},
                 state.base, state.width, state.height, std::make_shared<ShaderResourceTable>());
        item.color_targets[0].base = state.base;
        item.color_targets[0].width = state.width;
        item.color_targets[0].height = state.height;
        item.color_targets[0].layer_layout = color_target_guest_layout(state);
        return item;
    }

    std::vector<DrawItem> cube_draws(uint32_t last_level) const {
        std::vector<DrawItem> draws;
        draws.reserve(size_t{kFaces} * (last_level + 1));
        for (uint32_t face = 0; face < kFaces; ++face)
            for (uint32_t level = 0; level <= last_level; ++level)
                draws.push_back(face_draw(face, level, colour_of(face, level)));
        return draws;
    }

    // The view a T# of `count` faces at one level gives.
    ShaderResource faces(uint32_t level, uint32_t first = 0, uint32_t count = kFaces) const {
        DecodedImageDescriptor d;
        d.base = guest_;
        d.width = shape_.width;
        d.height = shape_.height;
        d.depth = count;
        d.base_array = first;
        d.type = 13;
        d.format = 56;   // 8_8_8_8 UNORM
        d.tile_mode = shape_.tile;
        d.base_level = d.last_level = static_cast<uint8_t>(level);
        d.max_mip = static_cast<uint8_t>(shape_.max_mip);
        Gen5ImageFormatInfo format;
        EXPECT_TRUE(gen5_image_format(d.format, &format));
        const DecodedImageView view = image_base_level_view(d, format);
        EXPECT_TRUE(view.supported);
        ShaderResource r{};
        r.cls = ResourceClass::Texture;
        r.format = DataFormat::Unorm8;
        r.num_components = 4;
        r.binding = 4;
        r.sgpr_base = 0;
        r.img_dim = 5;
        r.gpu_addr = view.base;
        r.width = view.width;
        r.height = view.height;
        r.depth = view.depth;
        r.tile_mode = shape_.tile;
        r.size = r.width * r.height * r.depth * 4u;
        r.declared_mip_levels = 1;
        r.in_mip_tail = view.in_mip_tail;
        r.mip_tail_offset = view.in_mip_tail ? static_cast<uint32_t>(view.mip_offset) : 0;
        r.mip_tail_bytes = view.mip_tail_bytes;
        r.mip_tail_x = view.mip_tail_x;
        r.mip_tail_y = view.mip_tail_y;
        r.layer_stride_bytes = static_cast<uint32_t>(view.layer_stride);
        r.layer_mip_offset_bytes = static_cast<uint32_t>(view.layer_mip_offset);
        for (uint32_t c = 0; c < 4; ++c) r.swizzle[c] = 4 + c;
        return r;
    }

    // `count` faces are an array of cubes, in which `face` is 8 * cube + face.
    DrawItem sampling_draw(uint32_t face, uint32_t level, uint64_t target,
                           uint32_t count = kFaces) const {
        auto table = std::make_shared<ShaderResourceTable>();
        table->resources.push_back(faces(level, 0, count));
        table->resources[0].sgpr_base = 8;
        table->resources[0].img_dim = 3;   // the same bytes, as a cube
        const uint32_t middle = std::bit_cast<uint32_t>(1.5f);
        return draw({0x7e0002ffu, middle, 0x7e0202ffu, middle, 0x7e0402ffu,
                     std::bit_cast<uint32_t>(static_cast<float>(face)), 0xf0800f18u, 0x00820000u,
                     0xf800000fu, 0x03020100u, 0xbf810000u},
                    target, kTarget, kTarget, std::move(table));
    }

    // Samples the middle of one level, seen as a 2D texture of its own, into `target`.
    DrawItem level_sampling_draw(uint32_t level, uint64_t target, uint32_t size = kTarget) const {
        auto table = std::make_shared<ShaderResourceTable>();
        ShaderResource view = faces(level, 0, 1);
        view.sgpr_base = 8;
        view.img_dim = 1;
        view.layer_stride_bytes = 0;
        table->resources.push_back(view);
        const uint32_t middle = std::bit_cast<uint32_t>(0.5f);
        return draw({0x7e0002ffu, middle, 0x7e0202ffu, middle, 0xf0800f08u, 0x00820000u,
                     0xf800000fu, 0x03020100u, 0xbf810000u},
                    target, size, size, std::move(table));
    }

    // Draws level `level` from the level above it, as a game that builds a mip chain does.
    DrawItem downsampling_draw(uint32_t level) const {
        const ColorTargetState state = face_target(0, level);
        DrawItem item = level_sampling_draw(level - 1, state.base, state.width);
        item.color_targets[0].base = state.base;
        item.color_targets[0].width = state.width;
        item.color_targets[0].height = state.height;
        item.color_targets[0].layer_layout = color_target_guest_layout(state);
        return item;
    }

    // The whole cube with its levels; `level` selects one in the shader.
    DrawItem chain_sampling_draw(uint32_t face, uint32_t level, uint64_t target) const {
        auto table = std::make_shared<ShaderResourceTable>();
        ShaderResource cube = faces(0);
        cube.sgpr_base = 8;
        cube.img_dim = 3;
        cube.declared_mip_levels = kMaxMip + 1;
        cube.mip_chain_element_width = cube.mip_chain_element_height = kSize;
        cube.mip_chain_bytes_per_block = 4;
        cube.mip_chain_max_level = kMaxMip;
        cube.max_lod = static_cast<float>(kMaxMip);
        table->resources.push_back(cube);
        const uint32_t middle = std::bit_cast<uint32_t>(1.5f);
        return draw({0x7e0002ffu, middle, 0x7e0202ffu, middle, 0x7e0402ffu,
                     std::bit_cast<uint32_t>(static_cast<float>(face)), 0x7e0602ffu,
                     std::bit_cast<uint32_t>(static_cast<float>(level)), 0xf0900f18u, 0x00820000u,
                     0xf800000fu, 0x03020100u, 0xbf810000u},
                    target, kTarget, kTarget, std::move(table));
    }

    // A texture of its own that is this small, and what guest memory has at its texel (x, y).
    DrawItem small_draw(uint32_t width, uint32_t height, uint32_t tile, Colour colour) {
        shape_ = {.width = width, .height = height, .max_mip = 0, .layers = 1, .tile = tile};
        return face_draw(0, 0, colour);
    }
    Colour guest_texel(uint32_t x, uint32_t y) const {
        const auto* memory = reinterpret_cast<const uint8_t*>(guest_);
        const size_t row = size_t{shape_.width} * 4u;
        std::vector<uint8_t> texels(row * shape_.height);
        if (shape_.tile)
            detile_surface(texels.data(), memory, shape_.width, shape_.height, shape_.tile, 0, 4);
        else
            for (uint32_t line = 0; line < shape_.height; ++line)
                std::memcpy(&texels[line * row], memory + size_t{line} * 256u, row);
        return {texels[y * row + size_t{x} * 4u], texels[y * row + size_t{x} * 4u + 1u]};
    }

    // image_load of texel (x, 2) of one layer of `source`, in a compute program.
    Colour computed(uint32_t face, const ShaderResource& source, uint32_t x = 3) const {
        auto* output = reinterpret_cast<float*>(guest_ + kScratch);
        auto* zeros = reinterpret_cast<uint32_t*>(guest_ + kScratch + 0x10000);
        std::fill_n(output, 4, -1.0f);
        std::memset(zeros, 0, 256);
        auto table = std::make_shared<ShaderResourceTable>();
        for (uint32_t binding = 0; binding < 4; ++binding) {
            ShaderResource buffer{};
            buffer.cls = ResourceClass::ConstantBuffer;
            buffer.binding = binding;
            buffer.gpu_addr = reinterpret_cast<uint64_t>(zeros);
            buffer.size = 256;
            table->resources.push_back(buffer);
        }
        table->resources.push_back(source);
        ShaderResource out{};
        out.cls = ResourceClass::StorageImage;
        out.binding = 5;
        out.sgpr_base = 8;
        out.img_dim = 1;
        out.width = out.height = out.depth = 1;
        out.format = DataFormat::Float32;
        out.num_components = 4;
        out.gpu_addr = reinterpret_cast<uint64_t>(output);
        out.size = 16;
        for (uint32_t c = 0; c < 4; ++c) out.swizzle[c] = 4 + c;
        table->resources.push_back(out);
        const uint32_t code[] = {
            0x7e0802ffu, x,           0x7e0a0282u, 0x7e0c0280u + face,   // v4, v5, v6 = x, 2, face
            0xf0000f28u, 0x00000004u,   // image_load v[0:3], v[4:6], s[0:7] 2D array
            0xbf8c3f70u,   // s_waitcnt
            0x7e080280u, 0x7e0a0280u, 0xf0200f08u,
            0x00020004u,   // image_store v[0:3], v[4:5], s[8:15] 2D
            0xbf810000u,
        };
        ComputeItem item;
        item.spirv = recompile_valu(code, std::size(code), 1, 0, table.get());
        EXPECT_FALSE(item.spirv.empty());
        item.resources = table;
        item.launch.threads_x = 1;
        item.launch.local_x = item.launch.local_y = item.launch.local_z = 1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        item.code_addr = 0x1890;
        EXPECT_TRUE(prosper::frontend::execute_live_compute_items({item}));
        return {static_cast<uint32_t>(std::lround(output[0] * 255.0f)),
                static_cast<uint32_t>(std::lround(output[1] * 255.0f))};
    }

    // The renderer reads every target back until the game has a screen to show it on.
    static void give_the_game_a_screen() {
        constexpr uint32_t kWidth = 64, kHeight = 64;
        struct VideoBuffer {
            const void* data = nullptr;
            const void* metadata = nullptr;
            const void* reserved[2] = {};
        };
        static std::vector<uint8_t> pixels(size_t{kWidth} * kHeight * 4u);
        const VideoBuffer buffer{.data = pixels.data()};
        using Hle8Fn = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                    uint64_t, uint64_t);
        const auto open = prosper::Hle::lookup(prosper::nid_hash("sceVideoOutOpen"));
        const auto describe = reinterpret_cast<Hle8Fn>(prosper::Hle::lookup("PjS5uASwcV8"));
        const auto add = prosper::Hle::lookup("rKBUtgRrtbk");   // sceVideoOutRegisterBuffers2
        ASSERT_TRUE(open && describe && add);
        uint8_t attributes[0x50] = {};
        describe(reinterpret_cast<uint64_t>(attributes), 0x8000000000000000ull, 0, kWidth, kHeight,
                 0, 0, 0);
        ASSERT_EQ(add(open(0, 0, 0, 0, 0, 0), 0, 0, reinterpret_cast<uint64_t>(&buffer), 1,
                      reinterpret_cast<uint64_t>(attributes)),
                  0u);
    }

    // Without them no tail level is sampled in place.
    bool has_write_watches() const {
        return static_cast<bool>(prosper::host::GuestWriteWatch::create(guest_, 0x10000));
    }

    static void expect_colour(Colour actual, Colour wanted) {
        EXPECT_EQ(actual.red, wanted.red);
        EXPECT_EQ(actual.green, wanted.green);
    }

    prosper::test::GuestFaultHandler faults_;   // before the mapping, which the watches must know
    Shape shape_;
    uint64_t guest_ = 0, physical_ = 0, stride_ = 0;
};

TEST_F(LayerWriteback, EveryFaceAndLevelReachesItsPlaceInGuestMemory) {
    (void)render_submit_items(cube_draws(kMaxMip), kSize, kSize);
    for (uint32_t level = 0; level <= kMaxMip; ++level) write_back_renderer_layers(faces(level));
    for (uint32_t face = 0; face < kFaces; ++face)
        for (uint32_t level = 0; level <= kMaxMip; ++level) {
            const TiledMipLevelLayout place =
                tiled_mip_level_layout(kSize, kSize, 4, kTile, kMaxMip, level);
            const uint32_t size = kSize >> level;
            const auto* chain = reinterpret_cast<const uint8_t*>(guest_ + face * stride_);
            std::vector<uint8_t> texels(size_t{size} * size * 4u);
            if (place.in_tail)
                detile_surface_level(texels.data(), chain, 0x10000, size, size, kTile, 4,
                                     place.tail_x, place.tail_y);
            else
                detile_surface(texels.data(), chain + place.byte_offset, size, size, kTile, 0, 4);
            uint32_t wrong = 0;
            for (size_t i = 0; i < texels.size(); i += 4)
                wrong += texels[i] != colour_of(face, level).red ||
                         texels[i + 1] != colour_of(face, level).green;
            EXPECT_EQ(wrong, 0u) << "face " << face << " level " << level;
        }
}

TEST_F(LayerWriteback, ALaterDrawOfTheSameSubmitSamplesTheFaces) {
    for (const uint32_t level : {0u, 2u}) {   // level 2 lies in the packed tail
        SCOPED_TRACE(level);
        fill_guest(0xee);
        std::vector<DrawItem> draws = cube_draws(2);
        draws.push_back(sampling_draw(4, level, 0x77000000 + level * 0x10000));
        const auto actual = render_submit_items(draws, kSize, kSize);
        ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
        expect_colour({actual[0], actual[1]}, colour_of(4, level));
    }
}

// Dragon Quest VII builds two such chains in every frame.
TEST_F(LayerWriteback, ALevelOfTheTailIsSampledInTheRenderersOwnImage) {
    if (!has_write_watches()) GTEST_SKIP() << "no write watches on this host";
    shape_ = {.layers = 1};
    ASSERT_TRUE(face_target(0, 2).in_mip_tail);
    const auto& in_place = prosper::frontend::tail_levels_sampled_in_place();
    const uint64_t before = in_place.load();
    const auto actual = render_submit_items({face_draw(0, 2, {200, 100}), downsampling_draw(3),
                                             downsampling_draw(4), downsampling_draw(5),
                                             level_sampling_draw(5, 0x77200000)},
                                            kSize, kSize);
    ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
    expect_colour({actual[0], actual[1]}, {200, 100});
    EXPECT_EQ(in_place.load(), before + 4);
    const auto* tail = reinterpret_cast<const uint8_t*>(guest_);
    EXPECT_TRUE(std::all_of(tail, tail + 0x10000, [](uint8_t byte) { return byte == 0xee; }))
        << "nobody read guest memory";
    // A reader without an image lookup still gets the bytes.
    expect_colour(computed(0, faces(4, 0, 1), 1), {200, 100});
}

TEST_F(LayerWriteback, ATailLevelTheGpuWroteAfterTheDrawIsReadFromMemory) {
    shape_ = {.layers = 1};
    (void)render_submit_items({face_draw(0, 3, {200, 100})}, kSize, kSize);
    fill_guest(0x33);
    const auto actual = render_submit_items({level_sampling_draw(3, 0x77210000)}, kSize, kSize);
    ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
    expect_colour({actual[0], actual[1]}, {0x33, 0x33});
}

TEST_F(LayerWriteback, ATailLevelTheGameWroteAfterItWasSampledInPlaceStaysTheGames) {
    if (!has_write_watches()) GTEST_SKIP() << "no write watches on this host";
    shape_ = {.layers = 1};
    const auto& in_place = prosper::frontend::tail_levels_sampled_in_place();
    const uint64_t before = in_place.load();
    (void)render_submit_items({face_draw(0, 3, {200, 100}), level_sampling_draw(3, 0x77230000)},
                              kSize, kSize);
    ASSERT_EQ(in_place.load(), before + 1);
    std::memset(reinterpret_cast<void*>(guest_), 0x44, 0x10000);   // not announced to anyone
    const auto actual = render_submit_items({level_sampling_draw(3, 0x77240000)}, kSize, kSize);
    ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
    expect_colour({actual[0], actual[1]}, {0x44, 0x44});
    expect_colour(computed(0, faces(3, 0, 1)), {0x44, 0x44});
}

// Writing one level back is no write by the game into the levels that share its block.
TEST_F(LayerWriteback, AWriteBackOfOneTailLevelLeavesTheOthersAsTheyWere) {
    if (!has_write_watches()) GTEST_SKIP() << "no write watches on this host";
    shape_ = {.layers = 1};
    prosper::frontend::RttCache cache;
    const auto drawn = [&](uint32_t level) -> prosper::frontend::RttSurf& {
        const ColorTargetState state = face_target(0, level);
        prosper::frontend::RttSurf& surface = cache[state.base];
        surface.w = state.width;
        surface.h = state.height;
        surface.guest_format = VK_FORMAT_R8G8B8A8_UNORM;
        surface.rgba = std::make_shared<const std::vector<uint8_t>>(
            size_t{state.width} * state.height * 4u, uint8_t{0x55});
        prosper::frontend::note_target_guest_layout(state.base, surface,
                                                    color_target_guest_layout(state));
        return surface;
    };
    const auto write_back = [&](uint32_t level) {
        const uint64_t base = face_target(0, level).base;
        prosper::frontend::RttSurf& surface = cache[base];
        return prosper::frontend::write_back_layer(
            cache, base, surface, prosper::frontend::layer_guest_bytes(surface.guest_layout),
            nullptr);
    };
    const prosper::frontend::RttSurf& third = drawn(3);
    const prosper::frontend::RttSurf& fourth = drawn(4);
    ASSERT_NE(&third, &fourth);
    ASSERT_STREQ(write_back(3), nullptr);
    EXPECT_FALSE(third.drawn->overwritten_by_game());
    EXPECT_FALSE(fourth.drawn->overwritten_by_game());

    reinterpret_cast<volatile uint8_t*>(guest_)[0] = 1;   // the game
    ASSERT_TRUE(fourth.drawn->overwritten_by_game());
    (void)drawn(3);
    ASSERT_STREQ(write_back(3), nullptr);
    EXPECT_TRUE(fourth.drawn->overwritten_by_game()) << "the game's write is not forgotten";
}

TEST_F(LayerWriteback, LevelsOfATailAreWrittenBackOneAfterTheOther) {
    shape_ = {.layers = 1};
    (void)render_submit_items({face_draw(0, 3, {200, 100}), face_draw(0, 4, {60, 70})}, kSize,
                              kSize);
    write_back_renderer_layers(faces(3, 0, 1));
    expect_colour(computed(0, faces(3, 0, 1)), {200, 100});
    expect_colour(computed(0, faces(4, 0, 1)), {60, 70});
}

// The image would give a float where the program wants the bits.
TEST_F(LayerWriteback, ATailLevelReadInAnotherFormatIsReadFromMemory) {
    using prosper::frontend::live_target_is_viewed_as_drawn;
    const VkFormat rgba8 = VK_FORMAT_R8G8B8A8_UNORM;
    EXPECT_TRUE(live_target_is_viewed_as_drawn(rgba8, rgba8, DataFormat::Unorm8, 4));
    EXPECT_FALSE(live_target_is_viewed_as_drawn(rgba8, rgba8, DataFormat::Uint8, 4));
    EXPECT_FALSE(live_target_is_viewed_as_drawn(rgba8, rgba8, DataFormat::Uint32, 1));
    EXPECT_FALSE(
        live_target_is_viewed_as_drawn(VK_FORMAT_R8G8B8A8_SNORM, rgba8, DataFormat::Snorm8, 4));
    const VkFormat packed = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    EXPECT_TRUE(live_target_is_viewed_as_drawn(packed, packed, DataFormat::Float10_11_11, 3));
    EXPECT_FALSE(live_target_is_viewed_as_drawn(packed, packed, DataFormat::Unorm8, 4));

    shape_ = {.layers = 1};
    const auto& in_place = prosper::frontend::tail_levels_sampled_in_place();
    const uint64_t before = in_place.load();
    DrawItem reader = level_sampling_draw(3, 0x77250000);
    ShaderResource& view = reader.prt->resources[0];
    view.format = DataFormat::Float32;
    view.num_components = 1;
    (void)render_submit_items({face_draw(0, 3, {0, 0}), reader}, kSize, kSize);
    EXPECT_EQ(in_place.load(), before);
}

// The other levels share the block, not the bytes.
TEST_F(LayerWriteback, ATailLevelNobodyDrewIsReadFromMemory) {
    shape_ = {.layers = 1};
    const auto actual = render_submit_items(
        {face_draw(0, 3, {200, 100}), level_sampling_draw(4, 0x77220000)}, kSize, kSize);
    ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
    expect_colour({actual[0], actual[1]}, {0xee, 0xee});
}

TEST_F(LayerWriteback, AComputeProgramLoadsTheFaces) {
    (void)render_submit_items(cube_draws(2), kSize, kSize);
    for (const uint32_t level : {0u, 1u, 2u}) {
        SCOPED_TRACE(level);
        expect_colour(computed(5, faces(level)), colour_of(5, level));
    }
    // One face alone: a level of the packed tail has no image lookup.
    fill_guest(0xee);
    (void)render_submit_items(cube_draws(2), kSize, kSize);
    expect_colour(computed(0, faces(2, 3, 1)), colour_of(3, 2));
    // Drawn again: what was written back before is old.
    (void)render_submit_items({face_draw(5, 0, {200, 100})}, kSize, kSize);
    expect_colour(computed(5, faces(0)), {200, 100});
    expect_colour(computed(4, faces(0)), colour_of(4, 0));
}

TEST_F(LayerWriteback, AGuestWriteAfterTheDrawStays) {
    (void)render_submit_items(cube_draws(0), kSize, kSize);
    fill_guest(0x33);
    expect_colour(computed(3, faces(0)), {0x33, 0x33});
}

TEST_F(LayerWriteback, WhatTheGameItselfWritesAfterTheDrawStays) {
    (void)render_submit_items(cube_draws(0), kSize, kSize);
    std::memset(reinterpret_cast<void*>(guest_ + 3 * stride_), 0x44, stride_);
    expect_colour(computed(3, faces(0)), {0x44, 0x44});
    expect_colour(computed(2, faces(0)), colour_of(2, 0));
}

// The older target starts at the higher address, inside the newer one.
TEST_F(LayerWriteback, TheTargetDrawnLastOwnsTheMemory) {
    const Colour newest{99, 77};
    (void)render_submit_items(cube_draws(0), kSize, kSize);
    shape_ = {2 * kSize, kSize, 0, 2, kTile};
    (void)render_submit_items({face_draw(0, 0, newest), face_draw(1, 0, {1, 2})}, 2 * kSize, kSize);
    const ShaderResource both = faces(0, 0, 2);
    expect_colour(computed(0, both), newest);
    expect_colour(computed(0, both, kSize + 3), newest);
    // The older target is not written over it later either.
    shape_ = {};
    (void)computed(0, faces(0));
    shape_ = {2 * kSize, kSize, 0, 2, kTile};
    expect_colour(computed(0, both, kSize + 3), newest);
}

TEST_F(LayerWriteback, ATextureOfItsOwnDrawnOverAFaceCountsToo) {
    shape_.max_mip = 0;
    (void)render_submit_items({face_draw(1, 0, {1, 2})}, kSize, kSize);
    const auto bytes = [&](uint64_t at) { return *reinterpret_cast<const uint8_t*>(guest_ + at); };
    shape_ = {2 * kSize, kSize, 0, 2, kTile};
    DrawItem over = face_draw(0, 0, {3, 4});
    ASSERT_EQ(over.color_targets[0].base, guest_);
    over.color_targets[0].layer_layout.one_of_several = false;
    (void)render_submit_items({over}, 2 * kSize, kSize);
    shape_ = {.max_mip = 0};
    write_back_renderer_layers(faces(0, 0, 2));
    EXPECT_EQ(bytes(0x10000), 0xee) << "the face is dead";
}

// Face 0 then has the address and extent of the whole cube.
TEST_F(LayerWriteback, ACubeWithoutMipsIsMoreThanItsFirstFace) {
    shape_.max_mip = 0;
    std::vector<DrawItem> draws = cube_draws(0);
    draws.push_back(sampling_draw(4, 0, 0x77100000));
    const auto actual = render_submit_items(draws, kSize, kSize);
    ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
    expect_colour({actual[0], actual[1]}, colour_of(4, 0));
}

// GTA V's reflection cube: each face is a target that does not say it belongs to one.
TEST_F(LayerWriteback, FacesDrawnAsTexturesOfTheirOwnAreInTheCube) {
    shape_.max_mip = 0;
    std::vector<DrawItem> draws = cube_draws(0);
    for (DrawItem& item : draws) item.color_targets[0].layer_layout.one_of_several = false;
    for (const uint32_t face : {0u, 4u}) {
        auto with_reader = draws;
        with_reader.push_back(sampling_draw(face, 0, 0x77100000));
        const auto actual = render_submit_items(with_reader, kSize, kSize);
        ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
        expect_colour({actual[0], actual[1]}, colour_of(face, 0));
    }
}

TEST_F(LayerWriteback, AFaceOfALaterCubeDrawnAsATextureOfItsOwnIsInTheArray) {
    shape_.max_mip = 0;
    shape_.layers = 2 * kFaces;
    DrawItem drawn = face_draw(kFaces + 4, 0, {30, 40});
    drawn.color_targets[0].layer_layout.one_of_several = false;
    const auto actual =
        render_submit_items({drawn, sampling_draw(8 + 4, 0, 0x77100000, 2 * kFaces)}, kSize, kSize);
    ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
    expect_colour({actual[0], actual[1]}, {30, 40});
}

TEST_F(LayerWriteback, ATargetOfAnotherShapeIsNoFace) {
    shape_.max_mip = 0;
    ShaderResource cube = faces(0);
    cube.img_dim = 3;
    const auto bytes = [&](uint64_t at) { return *reinterpret_cast<const uint8_t*>(guest_ + at); };
    shape_ = {.width = 2 * kSize, .max_mip = 0};
    DrawItem wide = face_draw(0, 0, {3, 4});
    ASSERT_EQ(wide.color_targets[0].base, guest_);
    wide.color_targets[0].layer_layout.one_of_several = false;
    (void)render_submit_items({wide}, 2 * kSize, kSize);
    write_back_renderer_layers(cube);
    EXPECT_EQ(bytes(0), 0xee);
}

// The same target is a face of the cube, and neither of a cube in another tiling nor of an array.
TEST_F(LayerWriteback, OnlyACubeInTheTilingOfTheTargetTakesItAsItsFace) {
    shape_.max_mip = 0;
    DrawItem drawn = face_draw(0, 0, {3, 4});
    drawn.color_targets[0].layer_layout.one_of_several = false;
    (void)render_submit_items({drawn}, kSize, kSize);
    const ShaderResource array = faces(0);
    ASSERT_NE(array.img_dim, 3u);
    ShaderResource cube = array;
    cube.img_dim = 3;
    ShaderResource other_tiling = cube;
    other_tiling.tile_mode = kTile == 27u ? 24u : 27u;
    const auto* const first = reinterpret_cast<const uint8_t*>(guest_);
    write_back_renderer_layers(array);
    EXPECT_EQ(*first, 0xee);
    write_back_renderer_layers(other_tiling);
    EXPECT_EQ(*first, 0xee);
    write_back_renderer_layers(cube);
    EXPECT_NE(*first, 0xee);
}

// A target too large for a watch: the game may have loaded another cube over it since.
TEST(FacesDrawnAsPlainTargets, OneWithoutAWatchCountsOnlyWhenItWasDrawnJustNow) {
    using namespace prosper::frontend;
    ShaderResource cube;
    cube.img_dim = 3;
    cube.gpu_addr = 0x79000000;
    cube.width = cube.height = 1024;
    cube.tile_mode = kTile;
    cube.layer_stride_bytes = 1024u * 1024u * 4u;
    cube.format = DataFormat::Unorm8;
    cube.num_components = 4;
    const auto taken = [&](uint64_t frames_ago, uint32_t texel_bytes) {
        RttCache cache;
        RttSurf& surface = cache[cube.gpu_addr];
        surface.guest_layout.block = cube.gpu_addr;
        surface.guest_layout.width = surface.guest_layout.height = 1024;
        surface.guest_layout.tile_mode = kTile;
        surface.guest_layout.bytes_per_texel = texel_bytes;
        surface.drawn = std::make_shared<DrawnTarget>();
        surface.drawn->present = present_count() - frames_ago;
        take_faces_drawn_as_plain_targets(cache, cube);
        g_layer_targets.erase(cube.gpu_addr);
        return std::pair{surface.guest_layout.one_of_several, surface.drawn->was_a_face};
    };
    EXPECT_EQ(taken(1, 4), std::pair(true, true));
    EXPECT_EQ(taken(2, 4), std::pair(false, true)) << "its next draw is watched";
    EXPECT_EQ(taken(0, 8), std::pair(false, false)) << "texels of another size";
}

TEST_F(LayerWriteback, AResolveIntoAFaceCounts) {
    constexpr uint64_t kSource = 0x77200000;
    DrawItem source = face_draw(0, 0, {150, 60});
    source.color0_base = source.color_targets[0].base = kSource;
    source.color_targets[0].layer_layout = {};
    const ColorTargetState face = face_target(3, 0);
    DrawItem resolve = face_draw(0, 0, {1, 1});
    resolve.color0_base = resolve.color_targets[0].base = kSource;
    resolve.color_targets[0].layer_layout = {};
    resolve.color1_base = resolve.color_targets[1].base = face.base;
    resolve.color_targets[1].width = resolve.color_targets[1].height = kSize;
    resolve.color_targets[1].layer_layout = color_target_guest_layout(face);
    resolve.ps.cb_resolve = true;
    (void)render_submit_items({source, resolve}, kSize, kSize);
    expect_colour(computed(3, faces(0)), {150, 60});
}

// The first target at the address is twice as large as the second.
TEST_F(LayerWriteback, AWriteBesideTheTargetIsNotAWriteToIt) {
    shape_ = {2 * kSize, kSize, 0, 2, kTile};
    (void)render_submit_items({face_draw(0, 0, {1, 2})}, 2 * kSize, kSize);
    shape_.width = kSize;
    (void)render_submit_items({face_draw(0, 0, {50, 60}), face_draw(1, 0, {70, 80})}, kSize, kSize);
    std::memset(reinterpret_cast<void*>(guest_ + 0x10000), 0x44, 0x10000);
    const ShaderResource both = faces(0, 0, 2);
    expect_colour(computed(0, both), {50, 60});
    expect_colour(computed(1, both), {0x44, 0x44});
}

TEST_F(LayerWriteback, FacesDrawnAgainInOneSubmitAreSampledAgain) {
    for (const uint32_t level : {0u, 2u}) {
        SCOPED_TRACE(level);
        std::vector<DrawItem> draws = cube_draws(2);
        draws.push_back(sampling_draw(4, level, 0x77400000));
        draws.push_back(face_draw(4, level, {222, 111}));
        draws.push_back(sampling_draw(4, level, 0x77500000));
        const auto actual = render_submit_items(draws, kSize, kSize);
        ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
        expect_colour({actual[0], actual[1]}, {222, 111});
    }
}

// The clear came before the faces, and its metadata still covers all of them.
TEST_F(LayerWriteback, ClearMetadataFromBeforeTheDrawDoesNotHideTheFaces) {
    shape_.tile = 27;
    ShaderResource cube = faces(0);
    cube.img_dim = 3;
    cube.compression_enabled = true;
    cube.meta_pipe_aligned = true;
    cube.metadata_addr = guest_ + kScratch + 0x20000;
    ASSERT_NE(gpu_capture_dcc_metadata_footprint(cube), 0u);
    std::memset(reinterpret_cast<void*>(cube.metadata_addr), 0, 0x10000);
    for (const bool all : {false, true}) {   // with two faces drawn, the others are still cleared
        SCOPED_TRACE(all);
        std::vector<DrawItem> draws = cube_draws(0);
        if (!all) draws.resize(2);
        draws.push_back(sampling_draw(4, 0, 0x77300000));
        draws.back().prt->resources[0] = cube;
        draws.back().prt->resources[0].sgpr_base = 8;
        const auto actual = render_submit_items(draws, kSize, kSize);
        ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
        expect_colour({actual[0], actual[1]}, all ? colour_of(4, 0) : Colour{0, 0});
    }
}

// The cubes of an array are cleared and drawn one by one.
TEST_F(LayerWriteback, ClearMetadataCountsForEachCubeOfAnArray) {
    for (const uint32_t drawn : {0u, 1u}) {
        SCOPED_TRACE(drawn);
        fill_guest(0xee);
        shape_ = {.max_mip = 0, .layers = 2 * kFaces, .tile = 27};
        const uint64_t metadata = guest_ + kScratch + 0x20000;
        std::memset(reinterpret_cast<void*>(metadata), 0, 0x10000);
        std::vector<DrawItem> draws;
        for (uint32_t face = 0; face < kFaces; ++face)
            draws.push_back(face_draw(drawn * kFaces + face, 0, colour_of(face, 1)));
        for (const uint32_t cube : {drawn, 1u - drawn}) {
            auto with_reader = draws;
            with_reader.push_back(
                sampling_draw(cube * 8 + 4, 0, 0x77310000 + cube * 0x10000, 2 * kFaces));
            ShaderResource& array = with_reader.back().prt->resources[0];
            array.compression_enabled = true;
            array.meta_pipe_aligned = true;
            array.metadata_addr = metadata;
            const auto actual = render_submit_items(with_reader, kSize, kSize);
            ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
            expect_colour({actual[0], actual[1]}, cube == drawn ? colour_of(4, 1) : Colour{0, 0});
        }
    }
}

// Kena blurs its sky this way: each level is drawn from the one before.
TEST_F(LayerWriteback, ADrawSamplesTheLevelsDrawnBefore) {
    std::vector<DrawItem> draws = cube_draws(kMaxMip);
    draws.push_back(chain_sampling_draw(4, 3, 0x77000000));
    auto actual = render_submit_items(draws, kSize, kSize);
    ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
    expect_colour({actual[0], actual[1]}, colour_of(4, 3));
    // Drawn again, and changed by the game itself.
    actual = render_submit_items(
        {face_draw(4, 3, {200, 100}), chain_sampling_draw(4, 3, 0x77010000)}, kSize, kSize);
    ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
    expect_colour({actual[0], actual[1]}, {200, 100});
    const auto before = prosper::frontend::submit_renderer::guest_cube_cache_stats();
    (void)render_submit_items({chain_sampling_draw(4, 3, 0x77020000)}, kSize, kSize);
    const auto same = prosper::frontend::submit_renderer::guest_cube_cache_stats();
    EXPECT_EQ(same.loads, before.loads) << "nothing changed";
    EXPECT_EQ(same.reuses, before.reuses + 1);
    std::memset(reinterpret_cast<void*>(guest_ + 4 * stride_), 0x44, stride_);
    actual = render_submit_items({chain_sampling_draw(4, 3, 0x77030000)}, kSize, kSize);
    ASSERT_EQ(actual.size(), size_t{kTarget} * kTarget * 4u);
    expect_colour({actual[0], actual[1]}, {0x44, 0x44});
}

// Kena's sky light: nine texels that the game reads on the CPU.
// Kena draws its shadow cubes over the same few ranges with a new record each time.
TEST_F(LayerWriteback, ANewTargetTakesOverTheWatchOfTheLastOneThere) {
    prosper::gpu::TargetGuestLayout layout;
    layout.block = guest_;
    layout.width = layout.height = kSize;
    layout.bytes_per_texel = 4;
    layout.tile_mode = kTile;
    layout.one_of_several = true;
    const auto drawn = [&](prosper::frontend::RttSurf& surface) {
        prosper::frontend::note_target_guest_layout(guest_, surface, layout);
        return static_cast<bool>(surface.drawn->since_drawn);
    };
    const auto created = [] { return prosper::host::guest_write_watch_stats().create_attempts; };
    auto* const memory = reinterpret_cast<volatile uint8_t*>(guest_);
    {
        prosper::frontend::RttSurf first;
        if (!drawn(first)) GTEST_SKIP() << "no write watches on this host";
    }
    memory[0] = 1;   // between the two targets
    const auto before = created();
    prosper::frontend::RttSurf second;
    ASSERT_TRUE(drawn(second));
    EXPECT_EQ(created(), before) << "no watch was built";
    EXPECT_FALSE(second.drawn->overwritten_by_game()) << "that write is older than this draw";

    prosper::frontend::RttSurf beside;
    ASSERT_TRUE(drawn(beside));
    EXPECT_EQ(created(), before + 1) << "a watch in use is not shared";
    memory[0] = 2;
    EXPECT_TRUE(second.drawn->overwritten_by_game());
    EXPECT_TRUE(beside.drawn->overwritten_by_game());
}

TEST_F(LayerWriteback, ASmallTargetIsInGuestMemoryAfterItsSubmission) {
    for (const uint32_t tile : {kTile, 0u}) {
        SCOPED_TRACE(tile);
        fill_guest(0xee);
        const DrawItem small = small_draw(9, 1, tile, {77, 88});
        ASSERT_EQ(small.color_targets[0].base, guest_);
        ASSERT_FALSE(small.color_targets[0].layer_layout.one_of_several);
        (void)render_submit_items({small}, 9, 1);
        expect_colour(guest_texel(0, 0), {77, 88});
        expect_colour(guest_texel(8, 0), {77, 88});
    }
}

// The harness reads the target back, so the CPU has its texels and waits for no picture.
TEST_F(LayerWriteback, TheCpuDoesNotStoreUnderDrawingThatUsesTheMemory) {
    const DrawItem small = small_draw(9, 1, kTile, {77, 88});
    (void)render_submit_items({small}, 9, 1);   // the pipeline is there from now on
    // Whether the texels were stored while the first piece of work still ran.
    const auto stored_early = [&](bool uses_the_memory) {
        fill_guest(0xee);
        std::atomic<uint32_t> finished{1};   // stands for the GPU, which has work 2 left
        prosper::host::set_gpu_completion_word(&finished);
        prosper::host::note_gpu_work_submitted(2);
        if (uses_the_memory)
            prosper::gpu::in_place_use().note(prosper::gpu::direct_memory_behind(guest_, 0x10000));
        prosper::gpu::in_place_use().settle(2);
        bool early = false;
        std::thread gpu([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
            const auto* memory = reinterpret_cast<const std::atomic<uint32_t>*>(guest_);
            for (size_t i = 0; i < 0x4000; ++i) early |= memory[i] != 0xeeeeeeeeu;
            finished = 2;
        });
        (void)render_submit_items({small}, 9, 1);
        gpu.join();
        prosper::host::set_gpu_completion_word(nullptr);
        expect_colour(guest_texel(0, 0), {77, 88});
        return early;
    };
    EXPECT_TRUE(stored_early(false)) << "waited for work that does not use the memory";
    EXPECT_FALSE(stored_early(true));
}

TEST_F(LayerWriteback, MetadataOfAnImageIsNotStoredUnderWorkThatStillRuns) {
    constexpr size_t kBytes = 0x100;
    auto* const memory = reinterpret_cast<uint8_t*>(guest_);
    const prosper::frontend::StorageDccPlane plane{
        .data = memory, .bytes = kBytes, .in_guest_memory = true};
    ShaderResource image{};
    image.metadata_addr = guest_;
    const auto publish = [&] {
        prosper::frontend::publish_uncompressed_storage_dcc(image, plane, ComputeItem{}, 0, false);
    };
    std::atomic<uint32_t> finished{0};   // stands for the GPU
    prosper::host::set_gpu_completion_word(&finished);
    prosper::host::note_gpu_work_submitted(1);
    std::memset(memory, 0xff, kBytes);
    publish();   // nothing changes, so there is nothing to wait for
    EXPECT_FALSE(prosper::host::gpu_completion_reached(1)) << "waited until it gave up";
    std::memset(memory, 0x00, kBytes);
    bool too_early = false;
    std::thread gpu([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        too_early = *reinterpret_cast<const std::atomic<uint8_t>*>(guest_) != 0;
        finished = 1;
    });
    publish();
    gpu.join();
    prosper::host::set_gpu_completion_word(nullptr);
    EXPECT_FALSE(too_early);
    EXPECT_EQ(memory[0], 0xff);
    EXPECT_EQ(memory[kBytes - 1], 0xff);
}

// The GPU is already storing what the CPU would write, behind work that still needs the old bytes.
TEST_F(LayerWriteback, MetadataThatTheGpuIsWritingIsLeftToIt) {
    constexpr size_t kBytes = 0x100;
    auto* const memory = reinterpret_cast<uint8_t*>(guest_);
    const prosper::frontend::StorageDccPlane plane{
        .data = memory, .bytes = kBytes, .in_guest_memory = true};
    ShaderResource image{};
    image.metadata_addr = guest_;
    std::memset(memory, 0, kBytes);
    std::atomic<uint32_t> finished{0};   // stands for the GPU
    prosper::host::set_gpu_completion_word(&finished);
    prosper::host::note_gpu_work_submitted(1);
    prosper::host::add_pending_gpu_write(guest_, kBytes, 1);
    note_known_fill(guest_, kBytes, ~0u);
    for (int stores = 0; stores < 2; ++stores) {
        prosper::frontend::publish_uncompressed_storage_dcc(image, plane, ComputeItem{}, 0, false);
        EXPECT_EQ(memory[0], 0);
        EXPECT_EQ(known_fill(guest_, kBytes), ~0u) << "the next reader would wait";
    }
    finished = 1;
    prosper::host::drop_pending_gpu_writes(1);
    prosper::host::set_gpu_completion_word(nullptr);
}

// Once compute numbers its work, the GPU writes small targets, and nobody waits for that.
TEST_F(LayerWriteback, TheGpuWritesASmallTargetToGuestMemory) {
    ASSERT_NO_FATAL_FAILURE(give_the_game_a_screen());
    (void)render_submit_items(cube_draws(0), kSize, kSize);
    (void)computed(0, faces(0));   // from here on there is a compute context
    for (const uint32_t tile : {kTile, 0u}) {
        SCOPED_TRACE(tile);
        fill_guest(0xee);
        const auto before = prosper::frontend::small_targets_written_by_gpu().load();
        // The harness reads the last target back. The CPU has those texels and stores them itself.
        DrawItem last = small_draw(kSize, kSize, tile, {1, 2});
        last.color0_base = last.color_targets[0].base += 0x100000;
        last.color_targets[0].layer_layout.block += 0x100000;
        const DrawItem small = small_draw(9, 5, tile, {77, 88});
        (void)render_submit_items({small, last}, kSize, kSize);
        if (prosper::frontend::small_targets_written_by_gpu() == before) {
            // Never for another reason: this test would say nothing.
            ASSERT_FALSE(prosper::frontend::gpu_reaches_guest_memory_for_test(guest_, 0x10000));
            GTEST_SKIP() << "the GPU cannot write guest memory here";
        }
        prosper::host::wait_for_submitted_gpu_work();
        for (uint32_t y = 0; y < 5; ++y)
            for (uint32_t x = 0; x < 9; ++x) expect_colour(guest_texel(x, y), {77, 88});
        size_t changed = 0;
        const auto* memory = reinterpret_cast<const uint32_t*>(guest_);
        for (size_t i = 0; i < 0x4000; ++i) changed += memory[i] != 0xeeeeeeeeu;
        EXPECT_EQ(changed, 45u) << "nothing but the texels";
    }
}

// A volume that was drawn goes home on the GPU as the CPU would have tiled it. Later data keeps its part.
TEST_F(LayerWriteback, TheGpuWritesADrawnVolumeHome) {
    ASSERT_NO_FATAL_FAILURE(give_the_game_a_screen());
    (void)render_submit_items(cube_draws(0), kSize, kSize);
    (void)computed(0, faces(0));   // from here on there is a compute context
    const VolumeGuestLayout volume{60, 34, 16, 27, 8};
    const uint64_t bytes = tiled_volume_bytes(volume.width, volume.height, volume.depth,
                                              volume.tile_mode, volume.bytes_per_texel);
    ASSERT_TRUE(bytes && bytes <= kScratch);
    std::vector<uint8_t> texels(size_t{volume.width} * volume.height * volume.depth * 8);
    for (size_t i = 0; i < texels.size(); ++i) texels[i] = static_cast<uint8_t>(i * 31 + i / 509);
    const prosper::test::FilledVolumeImage image(VK_FORMAT_R16G16B16A16_UINT, volume.width,
                                                 volume.height, volume.depth, texels);
    ASSERT_TRUE(image.ok());
    std::vector<uint8_t> tiled(bytes);
    ASSERT_TRUE(tile_volume(tiled.data(), tiled.size(), texels.data(), volume.width, volume.height,
                            volume.depth, volume.tile_mode, volume.bytes_per_texel));
    const VolumeParts all{{guest_, bytes}},
        two{{guest_, 0x1000}, {guest_ + 0x3010, bytes - 0x3010}};
    for (const VolumeParts& parts : {all, two}) {
        SCOPED_TRACE(parts.size());
        fill_guest(0xee);
        bool read_back = false;
        VolumePublicationSource source;
        source.base = guest_;
        source.claimed_bytes = bytes;
        source.footprint_proven = source.renderer_image_valid = source.exact_representation = true;
        source.image_width = volume.width;
        source.image_height = volume.height;
        source.image_depth = volume.depth;
        source.layout = volume;
        bool stored = false;
        ASSERT_EQ(publish_volume_to_guest(
                      source, [&](std::vector<uint8_t>&) { return !(read_back = true); },
                      reinterpret_cast<uint8_t*>(guest_), &parts,
                      [&](const VolumeParts& wanted, const std::function<void()>& open_pages) {
                          return stored = prosper::frontend::store_volume_in_guest_memory(
                                     image.image(), VK_IMAGE_LAYOUT_GENERAL, volume, guest_, bytes,
                                     wanted, open_pages);
                      }) == VolumePublication::Published,
                  stored);
        if (!stored) {
            VkPhysicalDeviceMemoryProperties memory{};
            vkGetPhysicalDeviceMemoryProperties(prosper::test::render_vk_ctx().phys, &memory);
            ASSERT_FALSE(prosper::frontend::gpu_reaches_guest_memory_for_test(guest_, bytes) &&
                         prosper::frontend::retile_output_memory_type(memory, ~0u) != UINT32_MAX);
            GTEST_SKIP() << "the GPU cannot write guest memory here";
        }
        EXPECT_FALSE(read_back);
        ASSERT_TRUE(guest_readable(guest_, static_cast<uint32_t>(bytes))) << "waits for the GPU";
        std::vector<uint8_t> expected(bytes, 0xee);
        for (const auto& [address, size] : parts)
            std::copy_n(tiled.begin() + (address - guest_), size,
                        expected.begin() + (address - guest_));
        EXPECT_TRUE(std::memcmp(expected.data(), reinterpret_cast<void*>(guest_), bytes) == 0);
    }
}

TEST(SmallTargetTexels, EachCopyGoesWhereTheCpuWouldPutTheTexel) {
    for (const uint32_t bytes : {1u, 2u, 4u, 8u, 16u})
        for (const uint32_t tile : {0u, 5u, 9u, 27u}) {
            SCOPED_TRACE(::testing::Message() << bytes << " bytes, tile mode " << tile);
            TargetGuestLayout layout;
            layout.block = 0x10000;
            layout.width = 32;
            layout.height = 8;   // 256 texels: the number of the last one needs a second byte
            layout.tile_mode = tile;
            layout.bytes_per_texel = bytes;
            const uint64_t size = prosper::frontend::layer_guest_bytes(layout).bytes;
            ASSERT_GT(size, 0u);
            std::vector<uint8_t> texels(size_t{256} * bytes), wanted(size), written(size);
            for (size_t i = 0; i < texels.size(); ++i)
                texels[i] = static_cast<uint8_t>(i * 7 + (i >> 8) + 1);
            prosper::frontend::lay_out_as_guest(wanted.data(), size, texels, layout);
            const auto copies = prosper::frontend::copies_of_texels(layout, size);
            EXPECT_EQ(copies.size(), 256u);
            for (const VkBufferImageCopy& copy : copies) {
                const size_t texel = static_cast<size_t>(copy.imageOffset.y) * layout.width +
                                     static_cast<size_t>(copy.imageOffset.x);
                ASSERT_LE(copy.bufferOffset + bytes, size);
                std::memcpy(&written[copy.bufferOffset], &texels[texel * bytes], bytes);
            }
            EXPECT_EQ(written, wanted);
        }
}

TEST_F(LayerWriteback, ALargerTargetStaysWithTheRenderer) {
    (void)render_submit_items({small_draw(32, 32, kTile, {77, 88})}, 32, 32);
    expect_colour(guest_texel(0, 0), {0xee, 0xee});
}

// The game reuses the target's memory for an image with other texels, which a compute program reads.
TEST_F(LayerWriteback, AViewOfOtherTexelsReadsTheBytesOfTheTarget) {
    (void)render_submit_items({small_draw(64, 64, kTile, {77, 88})}, 64, 64);
    expect_colour(guest_texel(0, 0), {0xee, 0xee});   // the renderer alone has it
    ShaderResource halves = faces(0, 0, 1);
    halves.num_components = 2;
    halves.size /= 2;
    halves.swizzle[2] = 0;
    halves.swizzle[3] = 1;
    halves.layer_stride_bytes = 0;
    expect_colour(computed(0, halves, 2), {77, 88});
    expect_colour(computed(0, halves, 3), {0, 255});   // blue and alpha
    expect_colour(guest_texel(5, 6), {77, 88});
    // What is drawn next is read next.
    (void)render_submit_items({small_draw(64, 64, kTile, {5, 6})}, 64, 64);
    expect_colour(computed(0, halves, 2), {5, 6});
}

// Two 64 KiB blocks: the target drawn last covers the second one.
TEST_F(LayerWriteback, AViewOfOtherTexelsReadsTheTargetsInTheOrderTheyWereDrawn) {
    const DrawItem lower = small_draw(128, 256, kTile, {77, 88});
    DrawItem upper = small_draw(128, 128, kTile, {5, 6});
    upper.color0_base = upper.color_targets[0].base += 0x10000;
    upper.color_targets[0].layer_layout.block += 0x10000;
    shape_ = {.width = 128, .height = 256, .max_mip = 0, .layers = 1, .tile = kTile};
    ShaderResource halves = faces(0, 0, 1);
    halves.num_components = 2;
    halves.width = 256;
    halves.swizzle[2] = 0;
    halves.swizzle[3] = 1;
    halves.layer_stride_bytes = 0;
    const auto read = [&] {
        (void)computed(0, halves, 2);
        expect_colour(guest_texel(5, 6), {77, 88});
    };
    (void)render_submit_items({lower, upper}, 128, 256);
    read();
    expect_colour(guest_texel(5, 200), {5, 6});
    (void)render_submit_items({upper, lower}, 128, 256);
    read();
    expect_colour(guest_texel(5, 200), {77, 88});
    // The older one is drawn again and written over what memory already has of the other.
    (void)render_submit_items({lower}, 128, 256);
    (void)render_submit_items({upper}, 128, 256);
    read();
    expect_colour(guest_texel(5, 200), {5, 6});
}

TEST_F(LayerWriteback, ASmallTargetUnderALaterOneIsNotWritten) {
    const DrawItem small = small_draw(9, 1, kTile, {77, 88});
    const DrawItem over = small_draw(kSize, kSize, kTile, {1, 2});
    shape_ = {.width = 9, .height = 1, .max_mip = 0, .layers = 1, .tile = kTile};
    (void)render_submit_items({small, over}, kSize, kSize);
    expect_colour(guest_texel(0, 0), {0xee, 0xee});
}

// Two draws of a submission that sample one compressed image, and what may happen between them.
TEST_F(LayerWriteback, TheMetadataCodeOfAnImageIsReadOncePerSpan) {
    using prosper::frontend::submit_renderer::SampledMetadataCodes;
    constexpr uint64_t kPlane = 0x3000;
    ShaderResource image;
    image.metadata_addr = guest_ + 0x8000;
    uint8_t* const plane = reinterpret_cast<uint8_t*>(image.metadata_addr);
    std::memset(plane, 0xff, kPlane);
    SampledMetadataCodes codes;
    const auto ask = [&](uint64_t span, uint64_t epoch) {
        return codes.at(image, kPlane, span, epoch);
    };
    const auto in_a_submission = [&] {
        EXPECT_EQ(ask(1, 1).everywhere, 0xff);
        plane[7] = 0x40;   // nobody was told: what the draws of a span read is one and the same
        const auto again = ask(1, 1);
        EXPECT_EQ(again.everywhere, 0xff);
        EXPECT_TRUE(again.complete);
        EXPECT_EQ(again.bytes_read, 0u);
        EXPECT_EQ(codes.at(image, kPlane - 0x1000, 1, 1).bytes_read, kPlane - 0x1000) << "a part";
        EXPECT_EQ(ask(1, 1).everywhere, std::nullopt);
        EXPECT_EQ(ask(1, 1).bytes_read, 0u);

        std::memset(plane, 0, kPlane);
        notify_guest_gpu_write(image.metadata_addr + kPlane, 64);
        EXPECT_EQ(ask(1, 1).bytes_read, 0u) << "a write beside it";
        notify_guest_gpu_write(image.metadata_addr + kPlane - 4, 4);
        EXPECT_EQ(ask(1, 1).everywhere, 0x00);
        std::memset(plane, 0xc0, kPlane);
        EXPECT_EQ(ask(2, 1).everywhere, 0xc0) << "the next span";
        std::memset(plane, 0x80, kPlane);
        EXPECT_EQ(ask(2, 2).everywhere, 0x80) << "the renderer wrote to guest memory";

        std::vector<uint8_t> captured(kPlane, 0x40);
        image.dcc_metadata_host_data = captured.data();
        image.dcc_metadata_host_data_size = captured.size();
        EXPECT_EQ(ask(2, 2).everywhere, 0x40);
        image.dcc_metadata_host_data_size = kPlane - 1;
        EXPECT_FALSE(ask(2, 2).complete);
        EXPECT_EQ(ask(2, 2).everywhere, std::nullopt);
        image.dcc_metadata_host_data = nullptr;
        EXPECT_FALSE(codes.at(image, 0, 2, 2).complete) << "no metadata";
    };
    size_t submissions = 0;
    const std::vector<SubmitOperation> operations = {{SubmitOperationKind::Draw, 0, 100}};
    DrawItem item;
    const LiveRenderFn render = [&](const std::vector<DrawItem>&, uint32_t, uint32_t) {
        ++submissions;
        in_a_submission();
        return std::vector<uint8_t>(4, 0);
    };
    (void)execute_ordered_items(operations, {item}, {}, render, {}, 1, 1);
    EXPECT_EQ(submissions, 1u);

    // Outside of one nobody notes the writes.
    EXPECT_EQ(ask(2, 2).bytes_read, kPlane);
    EXPECT_EQ(ask(2, 2).bytes_read, kPlane);
}
}   // namespace
