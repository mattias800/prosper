// #4713: compute reads an integer render target as the renderer holds it. Before, every integer
// format but R32_UINT had no snapshot, and the dispatch was skipped.
#include "fixtures/backend_color_formats.h"
#include "gpu/capture/color_target_formats.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_target_format.hpp"
#include <gtest/gtest.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace {
using namespace prosper::gpu;
namespace fe = prosper::frontend;
constexpr uint32_t kWidth = 256, kHeight = 2;

// Copies row 0 of the texture at s[0:7] to the storage image at s[8:15].
constexpr uint32_t kCopyRowZero[] = {0x7e080300u, 0x7e0a0280u, 0xf0000f08u, 0x00000004u,
                                     0xbf8c3f70u, 0xf0200f08u, 0x00020004u, 0xbf810000u};

struct Hooks {
    Hooks() = default;
    Hooks(const Hooks&) = delete;
    Hooks& operator=(const Hooks&) = delete;
    ~Hooks() {
        set_live_target_reader({});
        set_live_target_query({});
    }
};

std::vector<uint8_t> pattern(size_t bytes, uint32_t seed) {
    std::vector<uint8_t> out(bytes);
    for (size_t i = 0; i < bytes; ++i) out[i] = static_cast<uint8_t>(i * 37 + i / 256 + seed);
    return out;
}

ShaderResource image(uint32_t binding, DataFormat format, uint32_t components,
                     std::vector<uint8_t>& guest) {
    ShaderResource r{};
    r.cls = binding == 4 ? ResourceClass::Texture : ResourceClass::StorageImage;
    r.binding = binding;
    r.sgpr_base = binding == 4 ? 0 : 8;
    r.img_dim = 1;
    r.width = kWidth;
    r.height = kHeight;
    r.depth = 1;
    r.format = format;
    r.num_components = components;
    r.gpu_addr = reinterpret_cast<uint64_t>(guest.data());
    r.size = static_cast<uint32_t>(guest.size());
    for (uint32_t c = 0; c < 4; ++c) r.swizzle[c] = 4 + c;
    return r;
}

bool copy_row_zero(const ShaderResource& from, const ShaderResource& to) {
    std::vector<uint32_t> indices(kWidth), dummy(4);
    for (uint32_t i = 0; i < kWidth; ++i) indices[i] = i;
    ShaderResourceTable table;
    for (uint32_t binding = 0; binding < 4; ++binding) {
        ShaderResource buffer{};
        buffer.cls = ResourceClass::ConstantBuffer;
        buffer.binding = binding;
        buffer.gpu_addr = reinterpret_cast<uint64_t>(binding ? dummy.data() : indices.data());
        buffer.size = binding ? 16 : kWidth * sizeof(uint32_t);
        table.resources.push_back(buffer);
    }
    table.resources.push_back(from);
    table.resources.push_back(to);
    ComputeItem item;
    item.spirv = recompile_valu(kCopyRowZero, std::size(kCopyRowZero), 1, 0, &table);
    if (item.spirv.empty()) return false;
    item.resources = std::make_shared<ShaderResourceTable>(table);
    item.launch.threads_x = kWidth;
    item.launch.local_x = 64;
    item.launch.groups_x = kWidth / 64;
    item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_y = item.launch.groups_z = 1;
    item.code_addr = 0x4713;
    return fe::execute_live_compute_items({item});
}

// The renderer owns `guest` and holds `pixels` there in `format`.
void own(const std::vector<uint8_t>& guest, LiveTargetPixelFormat format,
         const std::vector<uint8_t>& pixels) {
    const uint64_t address = reinterpret_cast<uint64_t>(guest.data());
    set_live_target_query([address](uint64_t addr) { return addr == address; });
    set_live_target_reader(
        [address, format, held = std::make_shared<const std::vector<uint8_t>>(pixels)](
            uint64_t addr, LiveTargetSnapshot& snapshot) {
            if (addr != address) return false;
            snapshot.width = kWidth;
            snapshot.height = kHeight;
            snapshot.format = format;
            snapshot.pixels = held;
            return true;
        });
}
}   // namespace

TEST(IntegerLiveTargets, EveryIntegerAttachmentTheRendererKeepsHasAMapping) {
    uint32_t integers = 0;
    for (int raw = VK_FORMAT_R4G4_UNORM_PACK8; raw <= VK_FORMAT_R32G32B32A32_SFLOAT; ++raw) {
        const auto format = static_cast<VkFormat>(raw);
        if (prosper::test::backend_integer_color_format(format) != format) continue;
        if (format == VK_FORMAT_A2B10G10R10_UINT_PACK32) continue;   // no guest view reads it
        ++integers;
        LiveTargetPixelFormat live{};
        ASSERT_TRUE(fe::live_target_pixel_format_from_vk(format, live)) << "VkFormat " << raw;
        const ColorTargetFormat* row = color_target_format(live);
        ASSERT_NE(row, nullptr);
        EXPECT_TRUE(color_target_is_integer(*row)) << row->name;
        EXPECT_EQ(row->bytes, prosper::test::backend_color_bytes_per_pixel(format)) << row->name;
        EXPECT_EQ(row->bytes, data_format_bytes(row->view) * row->components) << row->name;
        EXPECT_EQ(fe::live_target_source_layout(live), fe::LiveTargetSourceLayout::Integer);
    }
    EXPECT_EQ(integers, 18u);
}

TEST(IntegerLiveTargets, ABgraIntegerTargetIsRefused) {
    LiveTargetPixelFormat format{};
    EXPECT_FALSE(
        fe::live_target_readable_format(VK_FORMAT_B8G8R8A8_UINT, VK_FORMAT_R8G8B8A8_UINT, format));
    EXPECT_FALSE(
        fe::live_target_readable_format(VK_FORMAT_B8G8R8A8_SINT, VK_FORMAT_R8G8B8A8_SINT, format));
    EXPECT_TRUE(
        fe::live_target_readable_format(VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_UINT, format));
    EXPECT_EQ(format, LiveTargetPixelFormat::Rgba8Uint);
    // The UNORM form is swapped for compute instead (#4291).
    EXPECT_TRUE(fe::live_target_readable_format(VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                                                format));
}

TEST(IntegerLiveTargets, AViewOfTheSameSizeReadsTheTexelsAndOthersDoNot) {
    const auto matches = [](LiveTargetPixelFormat f, DataFormat view, uint32_t components) {
        return fe::live_target_format_matches_declaration(f, view, components);
    };
    EXPECT_TRUE(matches(LiveTargetPixelFormat::Rg32Uint, DataFormat::Uint32, 2));
    EXPECT_TRUE(matches(LiveTargetPixelFormat::Rgba16Uint, DataFormat::Uint32, 2));
    EXPECT_TRUE(matches(LiveTargetPixelFormat::R16Sint, DataFormat::Uint16, 1));
    EXPECT_FALSE(matches(LiveTargetPixelFormat::Rg32Uint, DataFormat::Uint32, 1));
    EXPECT_FALSE(matches(LiveTargetPixelFormat::R32Uint, DataFormat::Float10_11_11, 3));
    EXPECT_FALSE(matches(LiveTargetPixelFormat::Rgba16Float, DataFormat::Uint32, 2));

    EXPECT_TRUE(fe::direct_sampled_rtt_compatible(DataFormat::Uint32, 2,
                                                  LiveTargetPixelFormat::Rg32Uint, false));
    // Bound in place the image has its own type, so another view of the same bytes is no match.
    EXPECT_FALSE(fe::direct_sampled_rtt_compatible(DataFormat::Uint32, 2,
                                                   LiveTargetPixelFormat::Rgba16Uint, false));
    EXPECT_FALSE(fe::direct_sampled_rtt_compatible(DataFormat::Sint32, 2,
                                                   LiveTargetPixelFormat::Rg32Sint, false));
}

TEST(IntegerLiveTargets, ComputeSamplesTheRenderersTexels) {
    const Hooks hooks;
    for (const ColorTargetFormat& row : kColorTargetFormats) {
        if (!color_target_is_integer(row)) continue;
        // A signed target is read through the unsigned view of the same size.
        const DataFormat view = row.view == DataFormat::Sint8    ? DataFormat::Uint8
                                : row.view == DataFormat::Sint16 ? DataFormat::Uint16
                                : row.view == DataFormat::Sint32 ? DataFormat::Uint32
                                                                 : row.view;
        const size_t bytes = size_t{kWidth} * kHeight * row.bytes;
        std::vector<uint8_t> stale(bytes, 0), output(bytes, 0xee);
        const auto held = pattern(bytes, row.bytes);
        own(stale, row.live, held);
        ASSERT_TRUE(copy_row_zero(image(4, view, row.components, stale),
                                  image(5, view, row.components, output)))
            << row.name;
        const size_t line = bytes / kHeight;
        EXPECT_TRUE(std::equal(held.begin(), held.begin() + line, output.begin())) << row.name;
        EXPECT_EQ(std::vector<uint8_t>(output.begin() + line, output.end()),
                  std::vector<uint8_t>(line, 0xee))
            << row.name;
    }
}

TEST(IntegerLiveTargets, APartialWriteKeepsTheRenderersOtherTexels) {
    const Hooks hooks;
    // GTA V: a 640x360 two-channel 32-bit storage image over an integer render target.
    for (const LiveTargetPixelFormat format :
         {LiveTargetPixelFormat::Rg32Uint, LiveTargetPixelFormat::Rgba16Uint}) {
        const size_t bytes = size_t{kWidth} * kHeight * 8, line = bytes / kHeight;
        std::vector<uint8_t> source = pattern(bytes, 5), target(bytes, 0);
        const auto held = pattern(bytes, 91);
        own(target, format, held);
        ASSERT_TRUE(copy_row_zero(image(4, DataFormat::Uint32, 2, source),
                                  image(5, DataFormat::Uint32, 2, target)));
        EXPECT_TRUE(std::equal(source.begin(), source.begin() + line, target.begin()));
        EXPECT_TRUE(std::equal(held.begin() + line, held.end(), target.begin() + line))
            << "the row the shader did not write comes from the renderer, not from guest memory";
    }
}
