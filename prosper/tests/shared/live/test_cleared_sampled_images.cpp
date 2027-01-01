// A DCC plane that holds one clear code everywhere IS the image; the base bytes are not texels.
// GTA V's upscaling pass samples two such images: an R16F one cleared to 65504 with code 0x10 (the
// value sits in the first texel of each 256-byte block) and an R8 one cleared to zero with code 0x00
// over stale bytes. Compute read both as plain texels, and graphics did not know code 0x10.
//
// Drives the real live compute backend and the real live renderer.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/texture/tile.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_renderer.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <span>
#include <vector>

namespace {
using namespace prosper::gpu;

constexpr uint32_t kSize = 64;
constexpr size_t kSurfaceBytes = 0x10000, kPlaneBytes = 0x1000, kBlockBytes = 256;
constexpr uint16_t kHalfMax = 0x7bff, kHalfHalf = 0x3800, kHalfOne = 0x3c00;   // 65504, 0.5, 1.0
constexpr uint8_t kStale = 0xee;

struct GuestMapping {
    uint64_t base = 0;
    size_t bytes = 0x100000;
    GuestMapping() {
        prosper::register_builtin_hle();
        if (auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapNamedFlexibleMemory")))
            map(reinterpret_cast<uint64_t>(&base), bytes, 2, 0,
                reinterpret_cast<uint64_t>("cleared-sampled-images"), 0);
    }
    GuestMapping(const GuestMapping&) = delete;
    GuestMapping& operator=(const GuestMapping&) = delete;
    ~GuestMapping() {
        if (!base) return;
        if (auto unmap = prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap")))
            unmap(base, bytes, 0, 0, 0, 0);
    }
};

class ClearedSampledImages : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_NE(guest_.base, 0u);
        set_metadata_kind_query({});
    }
    void TearDown() override { set_metadata_kind_query({}); }

    [[nodiscard]] std::span<uint8_t> surface() const {
        return {reinterpret_cast<uint8_t*>(guest_.base), kSurfaceBytes};
    }
    [[nodiscard]] std::span<uint8_t> plane() const {
        return {reinterpret_cast<uint8_t*>(guest_.base + 0x20000), kPlaneBytes};
    }
    // The base as a 0x10 clear leaves it: the value in each block's first texel, zero elsewhere.
    template <typename T, size_t N>
    void clear_from_base(const std::array<T, N>& texel) const {
        std::ranges::fill(plane(), uint8_t{0x10});
        std::ranges::fill(surface(), uint8_t{0});
        for (size_t block = 0; block < kSurfaceBytes; block += kBlockBytes)
            std::memcpy(&surface()[block], texel.data(), sizeof(texel));
    }
    void clear_with_code(uint8_t code) const {
        std::ranges::fill(plane(), code);
        std::ranges::fill(surface(), kStale);
    }

    [[nodiscard]] ShaderResource cleared(DataFormat format, uint32_t components) const {
        ShaderResource r{};
        r.cls = ResourceClass::Texture;
        r.binding = 4;
        r.sgpr_base = 0;
        r.img_dim = 1;
        r.width = r.height = kSize;
        r.depth = 1;
        r.declared_mip_levels = 1;
        r.tile_mode = static_cast<uint32_t>(TileMode::Sw64KbRX);
        r.format = format;
        r.num_components = components;
        r.gpu_addr = guest_.base;
        r.size = kSurfaceBytes;
        r.compression_enabled = true;
        r.metadata_addr = guest_.base + 0x20000;
        r.alpha_is_on_msb = true;
        // The hardware's view of a narrow format: absent colour channels 0, absent alpha 1.
        for (uint32_t c = 0; c < 4; ++c) r.swizzle[c] = c < components ? 4 + c : (c == 3 ? 1 : 0);
        return r;
    }

    // What image_load(x, 0) returns for every x of row 0, or an empty vector when they differ.
    [[nodiscard]] std::vector<float> compute_reads(const ShaderResource& source) const {
        auto* const output = reinterpret_cast<float*>(guest_.base + 0x40000);
        std::fill_n(output, size_t{kSize} * 4, -99.0f);
        ShaderResourceTable table;
        ShaderResource buffer{};
        buffer.cls = ResourceClass::ConstantBuffer;
        buffer.gpu_addr = guest_.base + 0x50000;
        buffer.size = kSize * sizeof(uint32_t);
        // Buffer 0 supplies v0, the texel to read; the shader does not use the other three.
        auto* const x = reinterpret_cast<uint32_t*>(buffer.gpu_addr);
        for (uint32_t i = 0; i < kSize; ++i) x[i] = i;
        for (buffer.binding = 0; buffer.binding < 4; ++buffer.binding)
            table.resources.push_back(buffer);
        table.resources.push_back(source);
        ShaderResource out{};
        out.cls = ResourceClass::StorageImage;
        out.binding = 5;
        out.sgpr_base = 8;
        out.img_dim = 1;
        out.width = kSize;
        out.height = out.depth = 1;
        out.format = DataFormat::Float32;
        out.num_components = 4;
        out.gpu_addr = reinterpret_cast<uint64_t>(output);
        out.size = kSize * 16;
        for (uint32_t c = 0; c < 4; ++c) out.swizzle[c] = 4 + c;
        table.resources.push_back(out);
        // v4 = x, v5 = 0; image_load v[0:3] from s[0:7]; image_store v[0:3] to s[8:15]
        constexpr uint32_t code[] = {0x7e080300u, 0x7e0a0280u, 0xf0000f08u, 0x00000004u,
                                     0xbf8c3f70u, 0xf0200f08u, 0x00020004u, 0xbf810000u};
        ComputeItem item;
        item.spirv = recompile_valu(code, std::size(code), 1, 0, &table);
        item.resources = std::make_shared<ShaderResourceTable>(table);
        item.launch.threads_x = item.launch.local_x = kSize;
        item.launch.local_y = item.launch.local_z = 1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        item.code_addr = 0x5b557e00;
        dispatched_ = !item.spirv.empty() && prosper::frontend::execute_live_compute_items({item});
        if (!dispatched_) return {};
        for (size_t i = 4; i < size_t{kSize} * 4; ++i)
            if (output[i] != output[i % 4]) return {};
        return {output, output + 4};
    }

    // The centre pixel of a full-screen draw that samples `source`.
    [[nodiscard]] static std::vector<uint8_t> graphics_reads(ShaderResource source) {
        constexpr uint32_t kTarget = 16;
        constexpr uint32_t vs[] = {0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u,
                                   0x7E0C02F2u, 0x10020B01u, 0x08020D01u, 0x10040B02u, 0x08040D02u,
                                   0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u};
        constexpr uint32_t ps[] = {0x100000ffu, std::bit_cast<uint32_t>(1.0f / kTarget),
                                   0x100202ffu, std::bit_cast<uint32_t>(1.0f / kTarget),
                                   0xf0800f08u, 0x00820000u,
                                   0xf800000fu, 0x03020100u,
                                   0xbf810000u};
        source.sgpr_base = 8;
        source.mag_filter = source.min_filter = 0;
        auto table = std::make_shared<ShaderResourceTable>();
        table->resources.push_back(source);
        const PixelSystemInputMapping positions{0x300u, 0x300u};
        DrawItem draw;
        draw.vs = recompile_vertex(vs, std::size(vs));
        draw.fs = recompile_fragment(ps, std::size(ps), table.get(), &positions);
        draw.prt = table;
        draw.vertex_count = 3;
        draw.ps.topology = 3;
        draw.ps.color_write_mask = 15;
        draw.color0_base = 0x72000000;
        draw.color0_width = draw.color0_height = kTarget;
        prosper::frontend::register_live_renderer(".", false);
        const std::vector<uint8_t> image = render_submit_items({draw}, kTarget, kTarget);
        if (image.size() != size_t{kTarget} * kTarget * 4) return {};
        const auto centre = image.begin() + std::ptrdiff_t{kTarget / 2 * kTarget + kTarget / 2} * 4;
        return {centre, centre + 4};
    }

    mutable bool dispatched_ = false;   // the last compute_reads() ran its dispatch

private:
    GuestMapping guest_;
};

using Floats = std::vector<float>;
using Bytes = std::vector<uint8_t>;

TEST_F(ClearedSampledImages, ComputeReadsTheValueStoredInTheBase) {
    clear_from_base(std::array{kHalfMax});
    EXPECT_EQ(compute_reads(cleared(DataFormat::Float16, 1)), (Floats{65504.0f, 0, 0, 1}));
    clear_from_base(std::array{kHalfHalf, kHalfMax});
    EXPECT_EQ(compute_reads(cleared(DataFormat::Float16, 2)), (Floats{0.5f, 65504.0f, 0, 1}));
    clear_from_base(std::array<uint8_t, 2>{51, 102});
    EXPECT_EQ(compute_reads(cleared(DataFormat::Unorm8, 2)), (Floats{0.2f, 0.4f, 0, 1}));
    clear_from_base(std::array{kHalfOne, uint16_t{0}, kHalfOne, uint16_t{0}});
    EXPECT_EQ(compute_reads(cleared(DataFormat::Float16, 4)), (Floats{1, 0, 1, 0}));
    clear_from_base(std::array<uint8_t, 4>{255, 0, 255, 0});
    EXPECT_EQ(compute_reads(cleared(DataFormat::Unorm8, 4)), (Floats{1, 0, 1, 0}));
}

TEST_F(ClearedSampledImages, ComputeReadsAClearOwnedByACapture) {
    clear_from_base(std::array{kHalfHalf});
    ShaderResource r = cleared(DataFormat::Float16, 1);
    std::vector<uint8_t> base(surface().begin(), surface().end());
    r.host_data = base.data();
    r.host_data_size = base.size();
    std::ranges::fill(surface(), kStale);   // only the owned bytes hold the value
    EXPECT_EQ(compute_reads(r), (Floats{0.5f, 0, 0, 1}));
    r.host_data_size = base.size() - 1;
    EXPECT_NE(compute_reads(r), (Floats{0.5f, 0, 0, 1})) << "short owned bytes are not read";
}

TEST_F(ClearedSampledImages, ComputeReadsNarrowClearCodes) {
    clear_with_code(0x00);
    EXPECT_EQ(compute_reads(cleared(DataFormat::Unorm8, 1)), (Floats{0, 0, 0, 1}));
    EXPECT_EQ(compute_reads(cleared(DataFormat::Float16, 1)), (Floats{0, 0, 0, 1}));
    clear_with_code(0xc0);
    EXPECT_EQ(compute_reads(cleared(DataFormat::Unorm8, 1)), (Floats{1, 0, 0, 1}));
    EXPECT_EQ(compute_reads(cleared(DataFormat::Unorm8, 2)), (Floats{1, 1, 0, 1}));
    EXPECT_EQ(compute_reads(cleared(DataFormat::Float16, 2)), (Floats{1, 1, 0, 1}));
}

// The clear is read again at every use: neither the metadata nor the base value may be cached.
TEST_F(ClearedSampledImages, ComputeFollowsALaterClear) {
    const ShaderResource r = cleared(DataFormat::Float16, 1);
    clear_from_base(std::array{kHalfHalf});
    EXPECT_EQ(compute_reads(r), (Floats{0.5f, 0, 0, 1}));
    clear_from_base(std::array{kHalfMax});
    EXPECT_EQ(compute_reads(r), (Floats{65504.0f, 0, 0, 1}));
    std::ranges::fill(plane(), uint8_t{0x00});
    EXPECT_EQ(compute_reads(r), (Floats{0, 0, 0, 1}));
}

TEST_F(ClearedSampledImages, APlaneThatIsNotOneClearIsNotDecodedAsOne) {
    const ShaderResource r = cleared(DataFormat::Float16, 1);
    // One block that is not cleared: the values must not be spread over it.
    clear_from_base(std::array{kHalfMax});
    plane().back() = 0xff;
    EXPECT_NE(compute_reads(r), (Floats{65504.0f, 0, 0, 1}));
    EXPECT_TRUE(dispatched_);
    clear_with_code(0x00);
    plane().back() = 0xff;
    EXPECT_NE(compute_reads(r), (Floats{0, 0, 0, 1}));
    EXPECT_TRUE(dispatched_);
    // Two blocks cleared to different values.
    clear_from_base(std::array{kHalfMax});
    std::memcpy(&surface()[kSurfaceBytes - kBlockBytes], &kHalfOne, sizeof(kHalfOne));
    EXPECT_NE(compute_reads(r), (Floats{65504.0f, 0, 0, 1}));
    EXPECT_TRUE(dispatched_);
    // A plane the renderer knows to be depth metadata holds no colour clear codes.
    clear_with_code(0x00);
    set_metadata_kind_query(
        [](const MetadataKindRequest&) { return CompressionMetadataKind::Htile; });
    EXPECT_NE(compute_reads(r), (Floats{0, 0, 0, 1}));
    EXPECT_TRUE(dispatched_);
}

TEST_F(ClearedSampledImages, GraphicsReadsTheValueStoredInTheBase) {
    const ShaderResource r = cleared(DataFormat::Float16, 1);
    clear_from_base(std::array{kHalfHalf});
    EXPECT_EQ(graphics_reads(r), (Bytes{128, 0, 0, 255}));
    clear_from_base(std::array{kHalfOne});
    EXPECT_EQ(graphics_reads(r), (Bytes{255, 0, 0, 255})) << "a second clear";
    clear_from_base(std::array<uint8_t, 4>{10, 20, 30, 40});
    EXPECT_EQ(graphics_reads(cleared(DataFormat::Unorm8, 4)), (Bytes{10, 20, 30, 40}));
    EXPECT_EQ(graphics_reads(cleared(DataFormat::Unorm8, 2)), (Bytes{10, 20, 0, 255}));
    EXPECT_EQ(graphics_reads(cleared(DataFormat::Unorm8, 1)), (Bytes{10, 0, 0, 255}));
    clear_from_base(std::array<uint32_t, 1>{0xc00ffc00u});
    EXPECT_EQ(graphics_reads(cleared(DataFormat::Unorm2_10_10_10, 4)), (Bytes{0, 255, 0, 255}));
    clear_from_base(std::array<uint32_t, 1>{0x3c0u});
    EXPECT_EQ(graphics_reads(cleared(DataFormat::Float10_11_11, 3)), (Bytes{255, 0, 0, 255}));
}

// A texture of one texel has fewer bytes than the clear colour as RGBA8.
TEST_F(ClearedSampledImages, GraphicsReadsAClearOfOneTexel) {
    constexpr std::pair<DataFormat, uint32_t> formats[] = {
        {DataFormat::Unorm8, 1}, {DataFormat::Unorm8, 2}, {DataFormat::Float16, 1}};
    for (const auto& [format, components] : formats) {
        SCOPED_TRACE(components);
        clear_with_code(0xc0);
        ShaderResource r = cleared(format, components);
        r.width = r.height = 1;
        const auto green = static_cast<uint8_t>(components > 1 ? 255 : 0);
        EXPECT_EQ(graphics_reads(r), (Bytes{255, green, 0, 255}));
        clear_with_code(0x00);
        EXPECT_EQ(graphics_reads(r)[0], 0) << "a later clear";
    }
}

TEST_F(ClearedSampledImages, GraphicsRefusesAPlaneThatIsNotOneClear) {
    clear_from_base(std::array{kHalfOne});
    plane().back() = 0xff;
    EXPECT_NE(graphics_reads(cleared(DataFormat::Float16, 1)), (Bytes{255, 0, 0, 255}));
}

TEST(ClearFromBase, RequiresTheCodeEverywhereAndOneValue) {
    std::vector<uint8_t> base(kBlockBytes * 3, 0);
    for (size_t i = 0; i < base.size(); i += kBlockBytes) base[i] = 7;
    std::vector<uint8_t> meta(3, kGfx10DccClearFromBase);
    std::array<uint8_t, 2> texel{};
    const auto read = [&](size_t bytes) {
        return gfx10_dcc_clear_from_base(texel.data(), 2, meta.data(), meta.size(), base.data(),
                                         bytes);
    };
    EXPECT_TRUE(read(base.size()));
    EXPECT_EQ(texel, (std::array<uint8_t, 2>{7, 0}));
    EXPECT_FALSE(read(base.size() - 1)) << "a partial block";
    base[kBlockBytes * 2 + 1] = 1;
    EXPECT_FALSE(read(base.size())) << "the last block holds another value";
    base[kBlockBytes * 2 + 1] = 0;
    meta[1] = 0x00;
    EXPECT_FALSE(read(base.size())) << "a block with another code";
}

// Ninja Gaiden 4 samples 4096x4096 depth maps with single-sample HTILE, whose layout prosper does
// not know. They are read as plain texels, so their pixels are kept until the base changes; each
// draw made them anew before, 300 GB in seven minutes.
TEST_F(ClearedSampledImages, AnImageWhoseMetadataNobodyReadsIsDecodedOnce) {
    ShaderResource depth = cleared(DataFormat::Float32, 1);
    depth.tile_mode = static_cast<uint32_t>(TileMode::Sw64KbZX);
    const auto fill = [&](float value) {
        for (size_t i = 0; i < kSurfaceBytes; i += sizeof value)
            std::memcpy(&surface()[i], &value, sizeof value);
    };
    const auto decodes = [] { return prosper::frontend::texture_decode_scope_stats().decodes; };
    fill(0.2f);
    std::ranges::fill(plane(), uint8_t{0xee});
    EXPECT_EQ(graphics_reads(depth), (Bytes{51, 0, 0, 255}));
    const uint64_t before = decodes();
    EXPECT_GT(before, 0u);
    EXPECT_EQ(graphics_reads(depth), (Bytes{51, 0, 0, 255}));
    EXPECT_EQ(decodes(), before) << "nothing changed";
    fill(0.4f);
    EXPECT_EQ(graphics_reads(depth), (Bytes{102, 0, 0, 255}));
    EXPECT_EQ(decodes(), before + 1);
}

}   // namespace
