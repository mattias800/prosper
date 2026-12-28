// GTA V copies its depth and stencil buffers to plain images with a compute pass that reads both
// through IMAGE_LOAD_MIP (level zero) from compressed descriptors. The renderer holds both planes in
// one Vulkan image and never writes them to guest memory, so compute must read the renderer's image,
// and must refuse a compressed source that nobody holds pixels for.
//
// Drives the real live renderer (producer and importer) and the real live compute backend.
#include "fixtures/render_runner.h"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/texture/tile.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "shared/live/bridged_image_copy.hpp"
#include "shared/live/compressed_base_proof.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_renderer.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace prosper::gpu;

constexpr uint32_t kWidth = 256, kHeight = 2;
constexpr float kDepth = 0.25f;
constexpr uint32_t kDepthBits = 0x3e800000u;   // 0.25f
constexpr uint8_t kStencil = 0x5a, kStale = 0xee;
constexpr size_t kPlaneStride = 0x40000;

struct GuestMapping {
    uint64_t base = 0;
    size_t bytes = 0x200000;
    GuestMapping() {
        prosper::register_builtin_hle();
        if (auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapNamedFlexibleMemory")))
            map(reinterpret_cast<uint64_t>(&base), bytes, 2, 0,
                reinterpret_cast<uint64_t>("depth-stencil-copy"), 0);
    }
    GuestMapping(const GuestMapping&) = delete;
    GuestMapping& operator=(const GuestMapping&) = delete;
    ~GuestMapping() {
        if (!base) return;
        if (auto unmap = prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap")))
            unmap(base, bytes, 0, 0, 0, 0);
    }
};

// Everything the dispatches touch lives in the guest mapping, as in a real submit: a write outside
// it revokes every retained depth plane.
class DepthStencilCopy : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_NE(guest_.base, 0u);
        std::memset(at(0), kStale, 6 * kPlaneStride);
        prosper::frontend::register_live_renderer(".", false);
        draw_depth_and_stencil();
    }

    static DrawItem covering_draw() {
        static constexpr uint32_t kVs[]{0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u,
                                        0x7E0A02F6u, 0x7E0C02F2u, 0x10020B01u, 0x08020D01u,
                                        0x10040B02u, 0x08040D02u, 0x7E060280u, 0x7E0802F2u,
                                        0xF80008CFu, 0x04030201u, 0xBF810000u};
        DrawItem draw;
        draw.vs = recompile_vertex(kVs, std::size(kVs));
        draw.vertex_count = 3;
        draw.ps.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        return draw;
    }
    [[nodiscard]] uint64_t depth() const { return guest_.base; }
    [[nodiscard]] uint64_t stencil() const { return guest_.base + kPlaneStride; }
    [[nodiscard]] uint64_t undrawn() const { return guest_.base + 2 * kPlaneStride; }
    [[nodiscard]] uint64_t metadata() const { return guest_.base + 3 * kPlaneStride; }
    [[nodiscard]] uint64_t output() const { return guest_.base + 4 * kPlaneStride; }
    [[nodiscard]] uint8_t* at(uint64_t offset) const {
        return reinterpret_cast<uint8_t*>(guest_.base + offset);
    }

    static ShaderResource image(uint32_t binding, DataFormat format, uint64_t address) {
        ShaderResource r{};
        r.cls = binding == 4 ? ResourceClass::Texture : ResourceClass::StorageImage;
        r.binding = binding;
        r.sgpr_base = binding == 4 ? 0 : 8;
        r.img_dim = 1;
        r.width = kWidth;
        r.height = kHeight;
        r.depth = 1;
        r.format = format;
        r.num_components = 1;
        r.gpu_addr = address;
        r.size = kWidth * kHeight * data_format_bytes(format);
        r.swizzle[0] = 4;
        r.swizzle[3] = 1;   // X001
        return r;
    }
    // A level-zero read of a compressed image, as the guest's descriptor states it.
    [[nodiscard]] ShaderResource compressed(DataFormat format, uint64_t address) const {
        ShaderResource r = image(4, format, address);
        r.compression_enabled = true;
        r.meta_pipe_aligned = true;
        r.metadata_addr = metadata();
        r.proven_zero_mip = true;
        return r;
    }

    // Stores `first(x, 0) + second(x, 0)` as a Uint32 row, both read in one dispatch. A source
    // without the level-zero proof is read with a plain image_load. False = refused.
    [[nodiscard]] bool add(ShaderResource first, ShaderResource second) const {
        const auto load = [](const ShaderResource& r) {
            return r.proven_zero_mip ? 0xf0043108u : 0xf0000108u;
        };
        const std::array<uint32_t, 15> code{0x7e080300u,  0x7e0a0280u, 0x7e0c0280u, 0x7e020280u,
                                            0x7e040280u,  0x7e060280u, load(first), 0x00000004u,
                                            load(second), 0x00000804u, 0xbf8c3f70u, 0x4a001100u,
                                            0xf0200f08u,  0x00020004u, 0xbf810000u};
        first.fetch_pc = 6;
        second.fetch_pc = 8;
        second.binding = 6;
        return run(code, {first, image(5, DataFormat::Uint32, output()), second},
                   DataFormat::Uint32);
    }
    // Copies row 0 with `v0 = image_load_mip(x, 0, mip 0); image_store(v0)`. False = refused.
    [[nodiscard]] bool copy(const ShaderResource& from) const {
        // v4 = x, v5 = v6 = 0, v1..v3 = 0
        static constexpr uint32_t kCode[] = {0x7e080300u, 0x7e0a0280u, 0x7e0c0280u, 0x7e020280u,
                                             0x7e040280u, 0x7e060280u, 0xf0043108u, 0x00000004u,
                                             0xbf8c3f70u, 0xf0200f08u, 0x00020004u, 0xbf810000u};
        return run(kCode, {from, image(5, from.format, output())}, from.format);
    }
    [[nodiscard]] bool run(std::span<const uint32_t> code, std::vector<ShaderResource> images,
                           DataFormat stored) const {
        std::memset(reinterpret_cast<void*>(output()), 0x11, size_t{kWidth} * kHeight * 4);
        ShaderResource buffer{};
        buffer.cls = ResourceClass::ConstantBuffer;
        buffer.binding = 2;
        buffer.format = DataFormat::Uint32;
        buffer.num_components = 1;
        buffer.stride = 4;
        buffer.size = 16;
        buffer.gpu_addr = guest_.base + 5 * kPlaneStride;
        ShaderResourceTable table;
        table.resources = std::move(images);
        table.resources.push_back(buffer);
        ComputeShaderConfig config;
        config.user_sgprs.resize(24);
        config.local_x = kWidth;
        config.local_y = config.local_z = 1;
        config.native_storage_format_support = native_storage_format_support_bit(stored, 1);
        ComputeItem item;
        item.spirv = recompile_compute(code.data(), code.size(), &table, config);
        EXPECT_FALSE(item.spirv.empty())
            << "the refusal belongs to the backend, not the recompiler";
        if (item.spirv.empty()) return false;
        item.resources = std::make_shared<ShaderResourceTable>(table);
        item.user_sgprs = config.user_sgprs;
        item.launch.threads_x = item.launch.local_x = kWidth;
        item.launch.threads_y = item.launch.threads_z = 1;
        item.launch.local_y = item.launch.local_z = 1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        item.code_addr = 0x4042f49a00;
        return prosper::frontend::execute_live_compute_items({item});
    }
    template <typename T>
    [[nodiscard]] bool row_is(T expected) const {
        std::vector<T> row(kWidth);
        std::memcpy(row.data(), reinterpret_cast<const void*>(output()), kWidth * sizeof(T));
        return std::all_of(row.begin(), row.end(), [&](T value) { return value == expected; });
    }

private:
    void draw_depth_and_stencil() const {
        static constexpr uint32_t kFs[]{0x7E0002F2u, 0x7E020280u, 0x7E040280u, 0x7E0602F2u,
                                        0xF800180Fu, 0x03020100u, 0xBF810000u};
        DrawItem draw = covering_draw();
        draw.fs = recompile_fragment(kFs, std::size(kFs));
        ASSERT_FALSE(draw.vs.empty() || draw.fs.empty());
        draw.ps.color_write_mask = 0;
        draw.ps.depth_test_enable = draw.ps.depth_write_enable = true;
        draw.ps.depth_compare_op = VK_COMPARE_OP_ALWAYS;
        draw.ps.depth_read_base = draw.ps.depth_write_base = depth();
        draw.ps.db_z_info = 3;   // Z_32_FLOAT
        draw.ps.stencil_enable = true;
        draw.ps.stencil_read_base = draw.ps.stencil_write_base = stencil();
        draw.ps.db_stencil_info = 1;
        for (int face = 0; face < 2; ++face) {
            draw.ps.stencil_pass_op[face] = VK_STENCIL_OP_REPLACE;
            draw.ps.stencil_ref[face] = draw.ps.stencil_op_val[face] = kStencil;
        }
        draw.ps.db_depth_size_xy = (kWidth - 1) | ((kHeight - 1) << 16);
        draw.ps.has_viewport = true;
        draw.ps.viewport_w = static_cast<float>(kWidth);
        draw.ps.viewport_h = static_cast<float>(kHeight);
        draw.ps.min_depth = draw.ps.max_depth = kDepth;
        (void)render_submit_items({draw}, kWidth, kHeight);
    }

    GuestMapping guest_;
};
}   // namespace

TEST_F(DepthStencilCopy, ReadsTheRenderersPlanesThroughCompressedDescriptors) {
    ASSERT_EQ(*at(0), kStale) << "guest memory never receives the rendered planes";
    ASSERT_EQ(*at(kPlaneStride), kStale);

    EXPECT_TRUE(copy(compressed(DataFormat::Uint32, depth())));
    EXPECT_TRUE(row_is<uint32_t>(kDepthBits));
    EXPECT_TRUE(copy(compressed(DataFormat::Uint8, stencil())));
    EXPECT_TRUE(row_is<uint8_t>(kStencil));
}

// On a discrete GPU the planes must not cross the bus. When the card is full they may.
TEST_F(DepthStencilCopy, ThePlanesStayOnTheCardWhileItHasRoom) {
    const auto both = [&] {
        EXPECT_TRUE(
            add(compressed(DataFormat::Uint32, depth()), compressed(DataFormat::Uint8, stencil())));
        EXPECT_TRUE(row_is<uint32_t>(kDepthBits + kStencil));
    };
    auto& on_card = prosper::frontend::bridged_copies_on_device();
    auto& full = prosper::frontend::gpu_retile_device_output_failure_for_test();
    const uint64_t before = on_card;
    full = true;
    both();
    full = false;
    EXPECT_EQ(on_card, before);
    both();
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(
        static_cast<VkPhysicalDevice>(prosper::frontend::live_compute_physical_device_for_test()),
        &properties);
    if (properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
        GTEST_SKIP() << "this GPU shares its memory with the host; the texels were checked";
    EXPECT_EQ(on_card, before + 2);
}

TEST_F(DepthStencilCopy, OneDispatchReadsBothPlanes) {
    const ShaderResource s = compressed(DataFormat::Uint8, stencil());
    // Float32 is how GTA V declares some depth reads: the image is bound in place, not copied.
    for (const DataFormat format : {DataFormat::Uint32, DataFormat::Float32}) {
        const ShaderResource d = compressed(format, depth());
        EXPECT_TRUE(add(d, s));
        EXPECT_TRUE(row_is<uint32_t>(kDepthBits + kStencil));
        EXPECT_TRUE(add(s, d));
        EXPECT_TRUE(row_is<uint32_t>(kDepthBits + kStencil));
    }
}

TEST_F(DepthStencilCopy, AnUnprovenReadOfTheSameImageDoesNotAdmitTheProvenOne) {
    const ShaderResource proven = compressed(DataFormat::Uint32, undrawn());
    ShaderResource unproven = proven;
    unproven.proven_zero_mip = false;
    EXPECT_TRUE(add(unproven, unproven)) << "a plain image_load is only announced";
    EXPECT_FALSE(add(unproven, proven));
    EXPECT_FALSE(add(proven, unproven));
}

TEST_F(DepthStencilCopy, AnImageCompressedAfterItsFirstReadIsStillAnnounced) {
    set_metadata_kind_query(
        [](const MetadataKindRequest&) { return CompressionMetadataKind::Dcc; });
    ShaderResource source = compressed(DataFormat::Uint32, undrawn());
    source.tile_mode = static_cast<uint32_t>(TileMode::Sw64KbRX);
    const auto announced = [&] {
        ::testing::internal::CaptureStderr();
        prosper::frontend::announce_unproven_compressed_source(source, 1);
        return ::testing::internal::GetCapturedStderr().find("unproven compressed source") !=
               std::string::npos;
    };
    std::memset(reinterpret_cast<void*>(metadata()), 0xff, kPlaneStride);
    EXPECT_FALSE(announced());
    std::memset(reinterpret_cast<void*>(metadata()), 0x33, kPlaneStride);
    EXPECT_TRUE(announced());
    EXPECT_FALSE(announced()) << "once per image";
    set_metadata_kind_query({});
}

TEST_F(DepthStencilCopy, AViewIsServedOnlyThePlaneItsAddressNames) {
    ASSERT_TRUE(copy(compressed(DataFormat::Uint8, stencil())));
    ASSERT_TRUE(row_is<uint8_t>(kStencil)) << "the renderer holds the planes";
    // Uncompressed, so the fallback is guest memory: the stale bytes prove nothing was served.
    EXPECT_TRUE(copy([&] {
        ShaderResource r = image(4, DataFormat::Uint8, depth());
        r.proven_zero_mip = true;
        return r;
    }()));
    EXPECT_TRUE(row_is<uint8_t>(kStale));
    EXPECT_TRUE(copy([&] {
        ShaderResource r = image(4, DataFormat::Uint32, stencil());
        r.proven_zero_mip = true;
        return r;
    }()));
    EXPECT_TRUE(row_is<uint32_t>(0xeeeeeeeeu));
}

TEST_F(DepthStencilCopy, ACompressedSourceNobodyHoldsIsRefused) {
    EXPECT_FALSE(copy(compressed(DataFormat::Uint32, undrawn())));
    EXPECT_TRUE(row_is<uint32_t>(0x11111111u)) << "a refused dispatch writes nothing";

    // The same image without compression is plain guest memory and runs.
    ShaderResource plain = compressed(DataFormat::Uint32, undrawn());
    plain.compression_enabled = false;
    plain.metadata_addr = 0;
    EXPECT_TRUE(copy(plain));
    EXPECT_TRUE(row_is<uint32_t>(0xeeeeeeeeu));
}

TEST_F(DepthStencilCopy, ColourMetadataThatProvesPlainTexelsAdmitsTheSource) {
    set_metadata_kind_query(
        [](const MetadataKindRequest&) { return CompressionMetadataKind::Dcc; });
    ShaderResource source = compressed(DataFormat::Uint32, undrawn());
    source.tile_mode = static_cast<uint32_t>(TileMode::Sw64KbRX);
    std::memset(reinterpret_cast<void*>(metadata()), 0xff, kPlaneStride);
    EXPECT_TRUE(copy(source));
    EXPECT_TRUE(row_is<uint32_t>(0xeeeeeeeeu));

    std::memset(reinterpret_cast<void*>(metadata()), 0x33, kPlaneStride);   // still encoded
    EXPECT_FALSE(copy(source));
    set_metadata_kind_query({});
}

// GTA V's lamps read the scene's stencil in a pass whose other draws read its depth: two views of one
// Vulkan image, here with equal samplers too.
TEST_F(DepthStencilCopy, ADrawReadsBothPlanesOfOneSurface) {
    // v2 = depth and v3 = stencil under the pixel; exports (depth, stencil / 255) twice.
    static constexpr uint32_t kFs[] = {
        0x7e000f00u, 0x7e020f01u, 0xf0001108u, 0x00000200u, 0xf0001108u, 0x00020300u, 0xbf8c3f70u,
        0x7e062303u, 0x100606ffu, 0x3b808081u, 0xf800180fu, 0x03020302u, 0xbf810000u};
    auto table = std::make_shared<ShaderResourceTable>();
    ShaderResource from_depth = image(4, DataFormat::Float32, depth());
    from_depth.fetch_pc = 2;
    ShaderResource from_stencil = image(4, DataFormat::Uint8, stencil());
    from_stencil.binding = 5;
    from_stencil.sgpr_base = 8;
    from_stencil.fetch_pc = 4;
    table->resources = {from_depth, from_stencil};
    const PixelSystemInputMapping positions{0x300u, 0x300u};
    DrawItem draw = covering_draw();
    draw.fs = recompile_fragment(kFs, std::size(kFs), table.get(), &positions);
    ASSERT_FALSE(draw.fs.empty());
    draw.prt = table;
    draw.ps.color_write_mask = 15;
    draw.color0_base = 0x72000000;
    draw.color0_width = kWidth;
    draw.color0_height = kHeight;
    const std::vector<uint8_t> image = render_submit_items({draw}, kWidth, kHeight);
    ASSERT_EQ(image.size(), size_t{kWidth} * kHeight * 4u);
    EXPECT_EQ(image[0], 64);   // 0.25
    EXPECT_EQ(image[1], kStencil);
}

TEST(CompressedLoadMip, TheGraphicsStageStillRefusesIt) {
    // v0..v2 = 0; v0 = image_load_mip(v0..v2); export v0; the graphics backend has no refusal of its
    // own for a source it cannot decode.
    static constexpr uint32_t kCode[] = {0x7e000280u, 0x7e020280u, 0x7e040280u, 0xf0043108u,
                                         0x00000000u, 0xf800180fu, 0x00000000u, 0xbf810000u};
    ShaderResourceTable table;
    ShaderResource texture{};
    texture.cls = ResourceClass::Texture;
    texture.binding = 4;
    texture.fetch_pc = 3;
    texture.img_dim = 1;
    texture.width = texture.height = 4;
    texture.depth = 1;
    texture.size = 64;
    texture.format = DataFormat::Uint32;
    texture.num_components = 1;
    texture.proven_zero_mip = true;
    table.resources.push_back(texture);
    EXPECT_FALSE(recompile_fragment(kCode, std::size(kCode), &table).empty());
    table.resources[0].compression_enabled = true;
    EXPECT_TRUE(recompile_fragment(kCode, std::size(kCode), &table).empty());
}
