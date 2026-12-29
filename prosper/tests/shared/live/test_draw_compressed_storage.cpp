// A draw that stores into a colour-compressed image writes plain texels and marks the image's
// metadata uncompressed, as a dispatch does. Refusing it lost every draw submitted with it.
#include "fixtures/render_runner.h"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/texture/tile.hpp"
#include "shared/live/live_renderer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <iterator>
#include <memory>
#include <vector>

namespace {
using namespace prosper::gpu;

constexpr uint32_t kSide = 128, kHeld = 7;
constexpr uint64_t kAddress = 0x3407a00000ull;
// A full-screen triangle, and one pixel storing 1.0's bits at texel (0,0).
constexpr uint32_t kVs[]{0x36020081u, 0x2c040081u, 0x7e020d01u, 0x7e040d02u, 0x7e0a02f6u,
                         0x7e0c02f2u, 0x10020b01u, 0x08020d01u, 0x10040b02u, 0x08040d02u,
                         0x7e060280u, 0x7e0802f2u, 0xf80008cfu, 0x04030201u, 0xbf810000u};
constexpr uint32_t kPs[]{0x7e0002f2u, 0x7e080280u, 0x7e0a0280u, 0xf0200108u,   // image_store v0, v[4:5]
                         0x00020004u, 0xf800000fu, 0x00000000u, 0xbf810000u};
constexpr uint32_t kStored = 0x3f800000u;

struct Image {
    std::vector<uint8_t> tiled, plane;
    std::vector<uint32_t> texels;
};
// Draws once over an image of kHeld whose metadata is `code` everywhere.
Image drawn_over(uint8_t code) {
    prosper::frontend::register_live_renderer("", false);
    const size_t bytes = tiled_surface_bytes(kSide, kSide, 27, 0, 4);
    std::vector<uint32_t> linear(size_t{kSide} * kSide, kHeld);
    Image image;
    image.tiled.resize(bytes);
    tile_surface(image.tiled.data(), reinterpret_cast<const uint8_t*>(linear.data()), kSide, kSide, 27,
                 0, 4);
    ShaderResource storage{};
    storage.cls = ResourceClass::StorageImage;
    storage.binding = 4;
    storage.sgpr_base = 8;
    storage.img_dim = 1;
    storage.width = storage.height = kSide;
    storage.depth = 1;
    storage.format = DataFormat::Uint32;
    storage.num_components = 1;
    storage.tile_mode = 27;
    storage.gpu_addr = kAddress;
    storage.size = static_cast<uint32_t>(bytes);
    storage.host_data = image.tiled.data();
    storage.host_data_size = bytes;
    storage.compression_enabled = true;
    storage.metadata_addr = kAddress + 0x1000000u;
    image.plane.assign(gpu_capture_dcc_metadata_footprint(storage), code);
    storage.dcc_metadata_host_data = image.plane.data();
    storage.dcc_metadata_host_data_size = image.plane.size();
    ShaderResourceTable table;
    table.resources.push_back(storage);

    DrawItem item;
    item.vs = recompile_vertex(kVs, std::size(kVs));
    item.fs = recompile_fragment(kPs, std::size(kPs), &table);
    EXPECT_FALSE(item.fs.empty());
    item.vertex_count = 3;
    item.ps.topology = 3;
    item.ps.color_write_mask = 0xf;
    item.color0_base = kAddress + 0x2000000u;
    item.prt = std::make_shared<ShaderResourceTable>(table);
    render_submit_items({item}, 1, 1);
    image.texels.resize(linear.size());
    detile_surface(reinterpret_cast<uint8_t*>(image.texels.data()), image.tiled.data(), kSide, kSide, 27,
                   0, 4);
    return image;
}
bool all(const std::vector<uint8_t>& plane, uint8_t code) {
    return !plane.empty() && std::ranges::count(plane, code) == std::ssize(plane);
}
}   // namespace

TEST(DrawCompressedStorage, TheTexelIsStoredAndTheMetadataSaysPlain) {
    const Image image = drawn_over(0xff);
    EXPECT_EQ(image.texels[0], kStored);
    EXPECT_EQ(std::ranges::count(image.texels, kHeld), std::ssize(image.texels) - 1);
    EXPECT_TRUE(all(image.plane, 0xff));
}
TEST(DrawCompressedStorage, AClearedImageHoldsZerosWhateverItsBytesSay) {
    const Image image = drawn_over(0x00);
    EXPECT_EQ(image.texels[0], kStored);
    EXPECT_EQ(std::ranges::count(image.texels, 0u), std::ssize(image.texels) - 1);
    EXPECT_TRUE(all(image.plane, 0xff));
}
// Its texels are the clear colour, which this route does not make.
TEST(DrawCompressedStorage, AnImageClearedToAColourIsLeftAlone) {
    const Image image = drawn_over(0x40);
    EXPECT_EQ(std::ranges::count(image.texels, kHeld), std::ssize(image.texels));
    EXPECT_TRUE(all(image.plane, 0x40));
}
