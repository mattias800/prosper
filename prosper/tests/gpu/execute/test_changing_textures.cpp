// A sampled texture the guest rewrites between uses is untiled by the GPU, out of the guest's pages.
// test_gpu_retile.cpp compares the layouts; here a draw has to see each new picture.
#include "fixtures/render_runner.h"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/linear_row_pitch.hpp"
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/texture/tile.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "host/image/exec_image.hpp"
#include "host/memory/direct_memory_export.hpp"
#include "shared/live/live_renderer.hpp"
#include "shared/live/submit_renderer/changing_textures.hpp"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <vector>

using namespace prosper::gpu;
using prosper::frontend::submit_renderer::ChangingTextures;

namespace {
constexpr uint32_t kWidth = 1300, kHeight = 720, kX = 1017, kY = 503;

struct Kind {
    DataFormat format;
    uint32_t components, bytes, tile_mode;
};

// Direct memory from the emulated kernel: the renderer reads nothing else.
uint8_t* guest_memory(size_t bytes) {
    static const bool ready = [] {
        prosper::register_builtin_hle();
        prosper::install_trap_handler();
        return true;
    }();
    (void)ready;
    const auto allocate = prosper::Hle::lookup(prosper::nid_hash("sceKernelAllocateDirectMemory"));
    const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapDirectMemory"));
    uint64_t guest = 0, physical = 0;
    if (!allocate || !map ||
        allocate(0, 0x200000000ull, bytes, 0x10000, 0, reinterpret_cast<uint64_t>(&physical)) ||
        map(reinterpret_cast<uint64_t>(&guest), bytes, 3, 0, physical, 0x10000))
        return nullptr;
    return reinterpret_cast<uint8_t*>(guest);
}

// Asked of the device and not of the feature under test, which must not be able to skip its own tests.
bool device_reads_in_place(const uint8_t* memory) {
    return static_cast<bool>(prosper::test::draw_guest_window(
        prosper::test::render_vk_ctx(), reinterpret_cast<uint64_t>(memory), 0x10000, true));
}

class ChangingTextureDraw : public testing::TestWithParam<Kind> {
protected:
    void SetUp() override {
        if (!prosper::host::direct_memory_export_available())
            GTEST_SKIP() << "no access to /dev/udmabuf";
        ASSERT_NE(memory_, nullptr);
        prosper::frontend::register_live_renderer("", false);
        const Kind kind = GetParam();
        ShaderResource texture{};
        texture.cls = ResourceClass::Texture;
        texture.binding = 4;
        texture.sgpr_base = 8;
        texture.img_dim = 1;
        texture.width = kWidth;
        texture.height = kHeight;
        texture.depth = 1;
        texture.format = kind.format;
        texture.num_components = kind.components;
        texture.tile_mode = kind.tile_mode;
        texture.gpu_addr = reinterpret_cast<uint64_t>(memory_);
        const size_t bytes =
            kind.tile_mode ? tiled_surface_bytes(kWidth, kHeight, kind.tile_mode, 0, kind.bytes)
                           : linear_sampled_row_pitch(kWidth, kind.bytes) * kHeight;
        ASSERT_LE(bytes, kBytes);
        texture.mag_filter = texture.min_filter = 0;
        texture.size = static_cast<uint32_t>(bytes);
        for (uint32_t c = 0; c < 4; ++c) texture.swizzle[c] = 4 + c;
        ShaderResourceTable table;
        table.resources = {texture};
        // One triangle over the whole target.
        const uint32_t vertex[]{0x36020081u, 0x2c040081u, 0x7e020d01u, 0x7e040d02u, 0x7e0a02f6u,
                                0x7e0c02f2u, 0x10020b01u, 0x08020d01u, 0x10040b02u, 0x08040d02u,
                                0x7e060280u, 0x7e0802f2u, 0xf80008cfu, 0x04030201u, 0xbf810000u};
        // v0, v1 = the middle of texel (kX, kY); image_sample v[0:3], v[0:1], s[8:15]; export.
        const uint32_t fragment[]{0x7e0002ffu, std::bit_cast<uint32_t>((kX + 0.5f) / kWidth),
                                  0x7e0202ffu, std::bit_cast<uint32_t>((kY + 0.5f) / kHeight),
                                  0xf0800f08u, 0x00820000u,
                                  0xf800080fu, 0x03020100u,
                                  0xbf810000u};
        item_.vs = recompile_vertex(vertex, std::size(vertex));
        item_.fs = recompile_fragment(fragment, std::size(fragment), &table);
        ASSERT_FALSE(item_.vs.empty() || item_.fs.empty());
        item_.prt = std::make_shared<ShaderResourceTable>(table);
        item_.vertex_count = 3;
        item_.ps.topology = 3;
        item_.ps.color_write_mask = 0xf;
        item_.color0_base = 0x35071000;
    }

    // Every texel is its own; the frame number is in all of them.
    std::vector<uint8_t> picture(uint32_t frame) const {
        std::vector<uint8_t> texels(size_t{kWidth} * kHeight * GetParam().bytes);
        for (size_t i = 0; i < texels.size(); ++i)
            texels[i] = static_cast<uint8_t>(((i * 0x9e3779b1u) >> 13) + size_t{frame} * 37);
        return texels;
    }
    void put(uint32_t frame) const {
        const auto texels = picture(frame);
        const Kind kind = GetParam();
        if (kind.tile_mode) {
            tile_surface(memory_, texels.data(), kWidth, kHeight, kind.tile_mode, 0, kind.bytes);
            return;
        }
        copy_linear_rows(memory_, linear_sampled_row_pitch(kWidth, kind.bytes), texels.data(),
                         size_t{kWidth} * kind.bytes, size_t{kWidth} * kind.bytes, kHeight);
    }
    std::array<uint8_t, 4> drawn() const {
        const auto image = render_submit_items({item_}, 16, 16);
        std::array<uint8_t, 4> color{1, 2, 3, 4};
        if (image.size() == size_t{16} * 16 * 4)
            std::memcpy(color.data(), &image[(size_t{8} * 16 + 8) * 4], 4);
        return color;
    }
    std::array<uint8_t, 4> wanted(uint32_t frame) const {
        std::array<uint8_t, 4> color{0, 0, 0, 255};
        const uint32_t bytes = GetParam().bytes;
        std::memcpy(color.data(), picture(frame).data() + (size_t{kY} * kWidth + kX) * bytes,
                    bytes);
        return color;
    }
    // Linear four-byte rows are copied as they are.
    static bool stays_on_cpu() { return !GetParam().tile_mode && GetParam().bytes == 4; }
    static uint64_t on_gpu() {
        return prosper::frontend::gpu_detile_counters().changing_textures.load();
    }

    static constexpr size_t kBytes = 0x600000;
    uint8_t* memory_ = guest_memory(kBytes);   // lives as long as the test
    DrawItem item_;
};
}   // namespace

TEST_P(ChangingTextureDraw, ShowsEveryNewPicture) {
    uint64_t before = on_gpu();
    put(0);
    ASSERT_EQ(drawn(), wanted(0));
    for (uint32_t frame = 1; frame < 4; ++frame) {
        put(frame);
        ASSERT_EQ(drawn(), wanted(frame)) << frame;
    }
    if (!device_reads_in_place(memory_)) GTEST_SKIP() << "no guest memory in place here";
    if (stays_on_cpu()) return;
    ASSERT_GT(on_gpu(), before);
    before = on_gpu();
    for (uint32_t frame = 4; frame < 12; ++frame) {
        put(frame);
        ASSERT_EQ(drawn(), wanted(frame)) << frame;
    }
    EXPECT_EQ(on_gpu(), before + 8);
    // The picture stays: it is kept again soon, and later uses touch no guest memory.
    for (uint32_t use = 0; use < 20; ++use) ASSERT_EQ(drawn(), wanted(11)) << use;
    const uint64_t settled = on_gpu();
    for (uint32_t use = 0; use < 20; ++use) ASSERT_EQ(drawn(), wanted(11)) << use;
    EXPECT_EQ(on_gpu(), settled);
    put(12);
    EXPECT_EQ(drawn(), wanted(12));
}

// Thirty pictures a second drawn sixty times. The kept texels are of an older picture by then, and a
// write watch that was armed before the GPU took over says nothing changed.
TEST_P(ChangingTextureDraw, ShowsAPictureTwice) {
    const uint64_t before = on_gpu();
    for (uint32_t frame = 0; frame < 40; ++frame) {
        put(frame);
        ASSERT_EQ(drawn(), wanted(frame)) << frame;
        ASSERT_EQ(drawn(), wanted(frame)) << frame << " again";
    }
    if (!device_reads_in_place(memory_)) GTEST_SKIP() << "no guest memory in place here";
    if (!stays_on_cpu()) EXPECT_GT(on_gpu(), before);
}

INSTANTIATE_TEST_SUITE_P(
    Kinds, ChangingTextureDraw,
    testing::Values(Kind{DataFormat::Unorm8, 4, 4, 5}, Kind{DataFormat::Unorm8, 4, 4, 9},
                    Kind{DataFormat::Unorm8, 4, 4, 27}, Kind{DataFormat::Unorm8, 2, 2, 5},
                    Kind{DataFormat::Unorm8, 2, 2, 27}, Kind{DataFormat::Unorm8, 1, 1, 9},
                    Kind{DataFormat::Unorm8, 1, 1, 24},
                    Kind{DataFormat::Unorm8, 1, 1, 0},   // padded rows
                    Kind{DataFormat::Unorm8, 4, 4, 0}));

// Every level of a chain that a dispatch rewrites each frame, such as a depth pyramid. The untiling on
// the CPU says what each level holds.
struct Chain {
    DataFormat format;
    uint32_t components, bytes, tile_mode, width, height, levels;
};
class ChangingMipChain : public testing::TestWithParam<Chain> {
protected:
    void SetUp() override {
        if (!prosper::host::direct_memory_export_available())
            GTEST_SKIP() << "no access to /dev/udmabuf";
        ASSERT_NE(memory_, nullptr);
        prosper::frontend::register_live_renderer("", false);
        const Chain chain = GetParam();
        texture_.cls = ResourceClass::Texture;
        texture_.binding = 4;
        texture_.sgpr_base = 8;
        texture_.img_dim = 1;
        texture_.width = texture_.mip_chain_element_width = chain.width;
        texture_.height = texture_.mip_chain_element_height = chain.height;
        texture_.depth = 1;
        texture_.format = chain.format;
        texture_.num_components = chain.components;
        texture_.tile_mode = chain.tile_mode;
        texture_.declared_mip_levels = chain.levels;
        texture_.max_lod = 15.0f;
        texture_.mip_chain_max_level = chain.levels - 1;
        texture_.mip_chain_bytes_per_block = chain.bytes;
        for (uint32_t c = 0; c < 4; ++c) texture_.swizzle[c] = c < chain.components ? 4 + c : 0;
        texture_.mag_filter = texture_.min_filter = 0;
        texture_.gpu_addr = reinterpret_cast<uint64_t>(memory_);
        plan_ = shader_resource_mip_chain_plan(texture_);
        ASSERT_TRUE(plan_.valid);
        ASSERT_EQ(plan_.level_count, chain.levels);
        ASSERT_LE(plan_.allocation_bytes, kBytes);
        texture_.gpu_addr += plan_.levels[0].byte_offset;
        texture_.size = static_cast<uint32_t>(plan_.levels[0].byte_size);
    }
    void put(uint32_t frame) const {
        for (uint64_t i = 0; i < plan_.allocation_bytes; ++i)
            memory_[i] = static_cast<uint8_t>(((i * 0x9e3779b1u) >> 13) + uint64_t{frame} * 37);
    }
    // The middle of `level`, as the bytes of the sampled texel's channels.
    std::array<uint8_t, 4> drawn(uint32_t level) const {
        const uint32_t vertex[]{0x36020081u, 0x2c040081u, 0x7e020d01u, 0x7e040d02u, 0x7e0a02f6u,
                                0x7e0c02f2u, 0x10020b01u, 0x08020d01u, 0x10040b02u, 0x08040d02u,
                                0x7e060280u, 0x7e0802f2u, 0xf80008cfu, 0x04030201u, 0xbf810000u};
        // image_sample_l v[0:3], v[0:2], s[8:15]
        const uint32_t fragment[]{0x7e0002ffu, std::bit_cast<uint32_t>(kU),
                                  0x7e0202ffu, std::bit_cast<uint32_t>(kV),
                                  0x7e0402ffu, std::bit_cast<uint32_t>(static_cast<float>(level)),
                                  0xf0900f08u, 0x00820000u,
                                  0xf800080fu, 0x03020100u,
                                  0xbf810000u};
        ShaderResourceTable table;
        table.resources = {texture_};
        DrawItem item;
        item.vs = recompile_vertex(vertex, std::size(vertex));
        item.fs = recompile_fragment(fragment, std::size(fragment), &table);
        EXPECT_FALSE(item.vs.empty() || item.fs.empty());
        item.prt = std::make_shared<ShaderResourceTable>(table);
        item.vertex_count = 3;
        item.ps.topology = 3;
        item.ps.color_write_mask = 0xf;
        item.color0_base = 0x35071000;
        const auto image = render_submit_items({item}, 16, 16);
        std::array<uint8_t, 4> color{1, 2, 3, 4};
        if (image.size() == size_t{16} * 16 * 4)
            std::memcpy(color.data(), &image[(size_t{8} * 16 + 8) * 4], 4);
        return color;
    }
    std::array<uint8_t, 4> wanted(uint32_t level) const {
        const uint32_t bytes = GetParam().bytes;
        const MipChainLevel& at = plan_.levels[level];
        std::vector<uint8_t> texels(size_t{at.width} * at.height * bytes);
        const uint8_t* const source = memory_ + at.byte_offset;
        if (at.in_tail)
            detile_elements_level(texels.data(), source, at.tail_block_bytes, at.width, at.height,
                                  bytes, GetParam().tile_mode, at.tail_x, at.tail_y);
        else
            detile_elements(texels.data(), source, at.byte_size, at.width, at.height, bytes,
                            GetParam().tile_mode);
        const auto x = static_cast<size_t>(kU * static_cast<float>(at.width));
        const auto y = static_cast<size_t>(kV * static_cast<float>(at.height));
        std::array<uint8_t, 4> color{};
        std::memcpy(color.data(), &texels[(y * at.width + x) * bytes], bytes);
        return color;
    }

    static constexpr float kU = 0.6503f, kV = 0.3507f;
    static constexpr size_t kBytes = 0x600000;
    uint8_t* memory_ = guest_memory(kBytes);
    ShaderResource texture_{};
    MipChainPlan plan_;
};

TEST_P(ChangingMipChain, ShowsEveryLevelOfEveryNewPicture) {
    const auto on_gpu = [] {
        return prosper::frontend::gpu_detile_counters().changing_textures.load();
    };
    const uint64_t before = on_gpu();
    uint32_t frame = 0;
    for (; frame < 4; ++frame) {
        put(frame);
        ASSERT_EQ(drawn(0), wanted(0)) << frame;
    }
    if (!device_reads_in_place(memory_)) GTEST_SKIP() << "no guest memory in place here";
    ASSERT_GT(on_gpu(), before);
    const uint64_t settled = on_gpu();
    uint32_t drawn_levels = 0;
    for (uint32_t level = 0; level < GetParam().levels; ++level, ++drawn_levels) {
        put(++frame);
        EXPECT_EQ(drawn(level), wanted(level)) << "level " << level;
    }
    EXPECT_GE(on_gpu() + 1, settled + drawn_levels) << "one renewal at most";
}

INSTANTIATE_TEST_SUITE_P(Chains, ChangingMipChain,
                         testing::Values(Chain{DataFormat::Unorm8, 2, 2, 27, 1024, 512, 10},
                                         // Down to one texel, which is less than a word.
                                         Chain{DataFormat::Unorm8, 2, 2, 27, 1024, 1024, 11},
                                         Chain{DataFormat::Unorm8, 1, 1, 24, 2048, 1024, 3},
                                         // Not a power of two: odd rows further down.
                                         Chain{DataFormat::Unorm8, 2, 2, 24, 1300, 720, 8}));

TEST(ChangingTextures, TellsAMovieFromOneChange) {
    ChangingTextures textures;
    EXPECT_FALSE(textures.changed(1)) << "once is nothing yet";
    for (int i = 0; i < 5; ++i) textures.unchanged(1);
    EXPECT_FALSE(textures.changed(1)) << "the first change is forgotten";
    // Thirty pictures a second, drawn sixty times.
    bool on_gpu = false;
    for (int i = 0; i < 8 && !on_gpu; ++i) {
        on_gpu = textures.changed(2);
        if (!on_gpu) textures.unchanged(2);
    }
    EXPECT_TRUE(on_gpu);
    EXPECT_FALSE(textures.changed(3)) << "each has a history of its own";
}

TEST(ChangingTextures, NowAndThenTheKeptTexelsAreRenewed) {
    ChangingTextures textures;
    while (!textures.changed(1)) {}
    int left = 1;
    while (textures.changed(1)) ++left;
    EXPECT_EQ(left, 15);
    EXPECT_TRUE(textures.changed(1)) << "still a movie";
}
