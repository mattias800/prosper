// #4713: compute reads an integer render target as the renderer holds it. Before, every integer
// format but R32_UINT had no snapshot, and the dispatch was skipped.
#include "fixtures/backend_color_formats.h"
#include "fixtures/compute_row_copy.hpp"
#include "gpu/capture/color_target_formats.hpp"
#include "gpu/execute/renderer_volume_publication.hpp"
#include "shared/live/live_target_format.hpp"
#include "shared/rtt/rtt_scale.hpp"
#include <limits>
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace prosper::gpu;
namespace fe = prosper::frontend;
using namespace prosper::test::row_copy;

struct Hooks {
    Hooks() = default;
    Hooks(const Hooks&) = delete;
    Hooks& operator=(const Hooks&) = delete;
    ~Hooks() {
        set_live_target_image_destination_borrower({}, {});
        set_live_target_image_written_notifier({});
        set_live_target_reader({});
        set_live_target_query({});
    }
};

constexpr VkFormat kRedLow = VK_FORMAT_A2B10G10R10_UNORM_PACK32;

struct Extent {
    uint32_t width = kWidth, height = kHeight;
};

bool pixels_handed_over = false;

// The renderer owns `guest` and holds `pixels` there in `format`.
void own(const std::vector<uint8_t>& guest, LiveTargetPixelFormat format,
         const std::vector<uint8_t>& pixels, VkFormat guest_format = VK_FORMAT_UNDEFINED,
         Extent extent = {}, bool guest_memory_current = false) {
    const uint64_t address = reinterpret_cast<uint64_t>(guest.data());
    set_live_target_query([address](uint64_t addr) { return addr == address; });
    set_live_target_reader(
        [address, format, guest_format, extent, guest_memory_current,
         held = std::make_shared<const std::vector<uint8_t>>(pixels)](
            uint64_t addr, LiveTargetSnapshot& snapshot, const LiveTargetWanted& wanted) {
            if (addr != address) return false;
            snapshot.width = extent.width;
            snapshot.height = extent.height;
            snapshot.guest_memory_current = guest_memory_current;
            snapshot.format = format;
            snapshot.guest_format = static_cast<uint32_t>(guest_format);
        // As the renderer does it: no readback of an image of another extent.
            if (!wanted.width ||
                prosper::frontend::rtt_extent_serves(wanted.width, wanted.height, extent.width,
                                                     extent.height, wanted.render_scale))
                snapshot.pixels = held;
            pixels_handed_over = snapshot.pixels != nullptr;
            return true;
        });
}

// The refusal line is printed once per image address, so each case below needs an address no other
// test in this process has used: these are allocated before the first test and never freed.
// NOLINTBEGIN(bugprone-throwing-static-initialization): test memory, a throw fails the run
std::array<std::vector<uint8_t>, 3> refused_targets{
    std::vector<uint8_t>(size_t{kWidth} * kHeight * 4),
    std::vector<uint8_t>(size_t{kWidth} * kHeight * 4),
    std::vector<uint8_t>(size_t{kWidth} * kHeight * 4)};
std::array<std::vector<uint8_t>, 2> folded_targets{
    std::vector<uint8_t>(size_t{kWidth} * kHeight * 4),
    std::vector<uint8_t>(size_t{kWidth} * kHeight * 8)};
std::vector<uint8_t> store_target(size_t{kWidth} * kHeight * 4, 0x5a);
// NOLINTEND(bugprone-throwing-static-initialization)
}   // namespace

TEST(IntegerLiveTargets, EveryIntegerAttachmentTheRendererKeepsHasAMapping) {
    uint32_t integers = 0;
    for (int raw = VK_FORMAT_R4G4_UNORM_PACK8; raw <= VK_FORMAT_R32G32B32A32_SFLOAT; ++raw) {
        const auto format = static_cast<VkFormat>(raw);
        if (prosper::test::backend_integer_color_format(format) != format) continue;
        ++integers;
        LiveTargetPixelFormat live{};
        ASSERT_TRUE(fe::live_target_pixel_format_from_vk(format, live)) << "VkFormat " << raw;
        const ColorTargetFormat* row = color_target_format(live);
        ASSERT_NE(row, nullptr);
        EXPECT_TRUE(color_target_is_integer(*row)) << row->name;
        EXPECT_EQ(row->bytes, prosper::test::backend_color_bytes_per_pixel(format)) << row->name;
        EXPECT_EQ(row->bytes, fe::guest_view_texel_bytes(row->view, row->components)) << row->name;
        EXPECT_EQ(fe::live_target_source_layout(live), fe::LiveTargetSourceLayout::Integer);
    }
    EXPECT_EQ(integers, 19u);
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
    EXPECT_FALSE(fe::live_target_readable_format(VK_FORMAT_A2R10G10B10_UINT_PACK32,
                                                 VK_FORMAT_A2B10G10R10_UINT_PACK32, format));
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
    EXPECT_TRUE(matches(LiveTargetPixelFormat::R32Uint, DataFormat::Float10_11_11, 3));
    EXPECT_TRUE(matches(LiveTargetPixelFormat::R32Uint, DataFormat::Uint2_10_10_10, 4));
    EXPECT_FALSE(matches(LiveTargetPixelFormat::R16Uint, DataFormat::Uint2_10_10_10, 4));
    EXPECT_FALSE(matches(LiveTargetPixelFormat::Rg32Uint, DataFormat::Unorm2_10_10_10, 4));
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

TEST(IntegerLiveTargets, APartialWriteThroughAPackedViewKeepsTheOtherTexels) {
    const Hooks hooks;
    const size_t bytes = size_t{kWidth} * kHeight * 4, line = bytes / kHeight;
    for (const auto& [view, components] :
         {std::pair{DataFormat::Uint2_10_10_10, 4u}, std::pair{DataFormat::Unorm2_10_10_10, 4u},
          std::pair{DataFormat::Float10_11_11, 3u}}) {
        for (const LiveTargetPixelFormat format :
             {LiveTargetPixelFormat::R32Uint, LiveTargetPixelFormat::Rg16Uint}) {
            SCOPED_TRACE(static_cast<int>(view));
            // Small fields: every bit pattern of the source is a finite number in each format.
            std::vector<uint8_t> source(bytes, 0x21), target(bytes, 0);
            const auto held = pattern(bytes, 91);
            own(target, format, held);
            ASSERT_TRUE(copy_row_zero(image(4, view, components, source),
                                      image(5, view, components, target)));
            EXPECT_TRUE(std::equal(source.begin(), source.begin() + line, target.begin()));
            EXPECT_TRUE(std::equal(held.begin() + line, held.end(), target.begin() + line));
        }
    }
}

TEST(IntegerLiveTargets, AnIntegerTargetIsNeverMirroredIntoAnImageOfTheViewsFormat) {
    const Hooks hooks;
    // The same RGBA8 UNORM storage view over a UNORM target and over an integer one.
    for (const LiveTargetPixelFormat format :
         {LiveTargetPixelFormat::Rgba8Unorm, LiveTargetPixelFormat::Rgba8Uint}) {
        const size_t bytes = size_t{kWidth} * kHeight * 4;
        std::vector<uint8_t> source = pattern(bytes, 5), target(bytes, 0);
        own(target, format, pattern(bytes, 91));
        uint32_t asked = 0;
        set_live_target_image_destination_borrower(
            [&asked](uint64_t, const LiveTargetImageDestinationRequest&, LiveTargetImageImport&) {
                ++asked;
                return false;
            },
            {});
        ASSERT_TRUE(copy_row_zero(image(4, DataFormat::Unorm8, 4, source),
                                  image(5, DataFormat::Unorm8, 4, target)));
        EXPECT_EQ(asked, format == LiveTargetPixelFormat::Rgba8Unorm ? 1u : 0u);
    }
}

TEST(IntegerLiveTargets, APackedTenBitViewReadsAWordAndNothingElse) {
    const Hooks hooks;
    const size_t texels = size_t{kWidth} * kHeight;
    const auto sampled = [&](LiveTargetPixelFormat format, const std::vector<uint8_t>& held,
                             std::vector<float>& output) {
        std::vector<uint8_t> stale(texels * 4, 0), bytes(texels * 16, 0);
        own(stale, format, held);
        const bool ran = copy_row_zero(image(4, DataFormat::Unorm2_10_10_10, 4, stale),
                                       image(5, DataFormat::Float32, 4, bytes));
        output.resize(texels * 4);
        std::memcpy(output.data(), bytes.data(), bytes.size());
        return ran;
    };
    std::vector<uint8_t> words(texels * 4);
    for (uint32_t i = 0; i < texels; ++i) {
        const uint32_t word = (i * 4) | ((1023 - i) << 10) | (512u << 20) | (3u << 30);
        std::memcpy(words.data() + i * size_t{4}, &word, 4);
    }
    EXPECT_TRUE(fe::sampled_rtt_snapshot_byte_compatible(DataFormat::Unorm2_10_10_10, 4,
                                                         LiveTargetPixelFormat::Rgba8Sint));
    EXPECT_FALSE(fe::sampled_rtt_snapshot_byte_compatible(DataFormat::Unorm2_10_10_10, 4,
                                                          LiveTargetPixelFormat::Rgba16Uint));
    std::vector<float> output;
    ASSERT_TRUE(sampled(LiveTargetPixelFormat::Rg16Uint, words, output));
    // Texel 200, four channels each.
    EXPECT_NEAR(output[800], 800.0f / 1023.0f, 1e-5f);
    EXPECT_NEAR(output[801], 823.0f / 1023.0f, 1e-5f);
    EXPECT_EQ(output[803], 1.0f);
    // Fewer or more bytes per texel hold no such word: the view reads guest memory, which is zero.
    for (const auto& [format, bytes] : {std::pair{LiveTargetPixelFormat::R8Uint, 1u},
                                        std::pair{LiveTargetPixelFormat::Rg32Uint, 8u},
                                        std::pair{LiveTargetPixelFormat::R16Float, 2u}}) {
        ASSERT_TRUE(sampled(format, pattern(texels * bytes, 1), output));
        EXPECT_TRUE(std::all_of(output.begin(), output.end(), [](float v) { return v == 0.0f; }));
    }
}

TEST(IntegerLiveTargets, AnUnsignedViewOfAFloatTargetReadsItsBits) {
    const Hooks hooks;
    // The Pathless reads a 128x128 two-channel float target as R16G16_UINT.
    struct Case {
        LiveTargetPixelFormat held;
        DataFormat view;
        uint32_t components;
    };
    for (const Case& c : {Case{LiveTargetPixelFormat::Rg16Float, DataFormat::Uint16, 2},
                          Case{LiveTargetPixelFormat::R32Float, DataFormat::Uint16, 2},
                          Case{LiveTargetPixelFormat::Rg16Float, DataFormat::Uint32, 1},
                          Case{LiveTargetPixelFormat::Rg16Float, DataFormat::Uint8, 4},
                          Case{LiveTargetPixelFormat::R16Float, DataFormat::Uint16, 1},
                          Case{LiveTargetPixelFormat::R16Float, DataFormat::Uint8, 2},
                          Case{LiveTargetPixelFormat::Rgba32Float, DataFormat::Uint32, 4},
                          Case{LiveTargetPixelFormat::Rg16Float, DataFormat::Uint2_10_10_10, 4},
                          Case{LiveTargetPixelFormat::R32Uint, DataFormat::Uint2_10_10_10, 4}}) {
        const ColorTargetFormat* row = color_target_format(c.held);
        ASSERT_NE(row, nullptr);
        const std::string what = std::string(row->name) + " as " +
                                 std::to_string(static_cast<int>(c.view)) + "x" +
                                 std::to_string(c.components);
        const size_t bytes = size_t{kWidth} * kHeight * row->bytes, line = bytes / kHeight;
        // Every byte value, so the float bits include NaNs, infinities and negative numbers.
        const auto held = pattern(bytes, 3);
        std::vector<uint8_t> stale(bytes, 0), output(bytes, 0xee);
        EXPECT_TRUE(fe::sampled_rtt_snapshot_byte_compatible(c.view, c.components, c.held)) << what;
        own(stale, c.held, held);
        ASSERT_TRUE(copy_row_zero(image(4, c.view, c.components, stale),
                                  image(5, c.view, c.components, output)))
            << what;
        EXPECT_TRUE(std::equal(held.begin(), held.begin() + line, output.begin())) << what;
    }
    const auto compatible = [](DataFormat view, uint32_t components, LiveTargetPixelFormat held) {
        return fe::sampled_rtt_snapshot_byte_compatible(view, components, held);
    };
    // Another texel size is another allocation, and a normalized view needs a conversion.
    EXPECT_FALSE(compatible(DataFormat::Uint16, 2, LiveTargetPixelFormat::R16Float));
    EXPECT_FALSE(compatible(DataFormat::Uint16, 1, LiveTargetPixelFormat::Rg16Float));
    EXPECT_FALSE(compatible(DataFormat::Unorm16, 2, LiveTargetPixelFormat::Rg16Float));
    // The renderer folds other guest formats into RGBA8, so those bytes are not the guest's.
    EXPECT_FALSE(compatible(DataFormat::Uint16, 2, LiveTargetPixelFormat::Rgba8Unorm));
    EXPECT_TRUE(compatible(DataFormat::Uint2_10_10_10, 4, LiveTargetPixelFormat::Rgba8Unorm));
    EXPECT_FALSE(compatible(DataFormat::Uint2_10_10_10, 4, LiveTargetPixelFormat::R11G11B10Float));
}

// The renderer folded the guest's texel into RGBA8 UNORM. Each of these views used to copy the RGBA8
// bytes as if they were the guest's.
TEST(IntegerLiveTargets, AnUnsignedViewOfAFoldedTargetReadsTheGuestsTexels) {
    const Hooks hooks;
    const size_t texels = size_t{kWidth} * kHeight;
    std::vector<uint8_t> held(texels * 4);
    for (size_t i = 0; i < texels; ++i) {
        const auto v = static_cast<uint8_t>(i);
        const std::array<uint8_t, 4> rgba{v, static_cast<uint8_t>(255 - v), 51,
                                          static_cast<uint8_t>((i % 4) * 85)};
        std::copy(rgba.begin(), rgba.end(), held.begin() + i * 4);
    }
    const auto ten = [](uint32_t v) { return (v * 1023 + 127) / 255; };
    const auto red_low = [&](const uint8_t* c) {
        return ten(c[0]) | (ten(c[1]) << 10) | (ten(c[2]) << 20) | (uint32_t{c[3]} / 85 << 30);
    };
    const auto blue_low = [&](const uint8_t* c) {
        return ten(c[2]) | (ten(c[1]) << 10) | (ten(c[0]) << 20) | (uint32_t{c[3]} / 85 << 30);
    };
    const auto rg16 = [](const uint8_t* c) { return (c[0] * 257u) | (c[1] * 257u << 16); };
    struct Case {
        VkFormat guest;
        DataFormat view;
        uint32_t components;
        std::function<uint32_t(const uint8_t*)> word;
    };
    for (const Case& c :
         {Case{VK_FORMAT_R16G16_UNORM, DataFormat::Uint16, 2, rg16},
          Case{VK_FORMAT_R16G16_UNORM, DataFormat::Uint8, 4, rg16},
          Case{VK_FORMAT_R16G16_UNORM, DataFormat::Uint2_10_10_10, 4, rg16},
          Case{VK_FORMAT_A2B10G10R10_UNORM_PACK32, DataFormat::Uint32, 1, red_low},
          Case{VK_FORMAT_A2B10G10R10_UNORM_PACK32, DataFormat::Uint2_10_10_10, 4, red_low},
          Case{VK_FORMAT_A2R10G10B10_UNORM_PACK32, DataFormat::Uint32, 1, blue_low}}) {
        std::vector<uint8_t> stale(texels * 4, 0), output(texels * 4, 0xee);
        own(stale, LiveTargetPixelFormat::Rgba8Unorm, held, c.guest);
        ASSERT_TRUE(copy_row_zero(image(4, c.view, c.components, stale),
                                  image(5, c.view, c.components, output)));
        for (size_t i = 0; i < kWidth; ++i) {
            uint32_t got = 0;
            std::memcpy(&got, &output[i * 4], sizeof(got));
            ASSERT_EQ(got, c.word(&held[i * 4])) << "guest VkFormat " << c.guest << " texel " << i;
        }
    }
}

TEST(IntegerLiveTargets, AFoldedTargetOfAnotherTexelSizeIsRebuiltToo) {
    const Hooks hooks;
    const size_t texels = size_t{kWidth} * kHeight;
    const auto held = pattern(texels * 4, 7);
    for (const auto& [guest, components] :
         {std::pair{VK_FORMAT_R16_UNORM, 1u}, std::pair{VK_FORMAT_R16G16B16A16_UNORM, 4u}}) {
        SCOPED_TRACE(guest);
        std::vector<uint8_t> stale(texels * components * 2, 0), output(stale.size(), 0xee);
        own(stale, LiveTargetPixelFormat::Rgba8Unorm, held, guest);
        ASSERT_TRUE(copy_row_zero(image(4, DataFormat::Uint16, components, stale),
                                  image(5, DataFormat::Uint16, components, output)));
        for (size_t i = 0; i < kWidth; ++i)
            for (size_t c = 0; c < components; ++c) {
                uint16_t got = 0;
                std::memcpy(&got, &output[(i * components + c) * 2], sizeof(got));
                ASSERT_EQ(got, held[i * 4 + c] * 257u) << "texel " << i;
            }
    }
}

// A 16-bit UNORM target is held as the guest's own texels: every view of the same size reads them.
TEST(IntegerLiveTargets, AViewOfA16BitUnormTargetReadsTheGuestsTexels) {
    const Hooks hooks;
    using F = LiveTargetPixelFormat;
    struct Case {
        F held;
        VkFormat guest;
        DataFormat view;
        uint32_t components, bytes;
    };
    for (const Case& c :
         {Case{F::R16Unorm, VK_FORMAT_R16_UNORM, DataFormat::Uint16, 1, 2},
          Case{F::R16Unorm, VK_FORMAT_R16_UNORM, DataFormat::Unorm16, 1, 2},
          Case{F::Rg16Unorm, VK_FORMAT_R16G16_UNORM, DataFormat::Unorm16, 2, 4},
          Case{F::Rg16Unorm, VK_FORMAT_R16G16_UNORM, DataFormat::Uint16, 2, 4},
          Case{F::Rg16Unorm, VK_FORMAT_R16G16_UNORM, DataFormat::Uint32, 1, 4},
          Case{F::Rg16Unorm, VK_FORMAT_R16G16_UNORM, DataFormat::Uint2_10_10_10, 4, 4},
          Case{F::Rgba16Unorm, VK_FORMAT_R16G16B16A16_UNORM, DataFormat::Unorm16, 4, 8},
          Case{F::Rgba16Unorm, VK_FORMAT_R16G16B16A16_UNORM, DataFormat::Uint32, 2, 8},
          Case{F::Rgb10a2Unorm, kRedLow, DataFormat::Unorm2_10_10_10, 4, 4},
          Case{F::Rgb10a2Unorm, kRedLow, DataFormat::Uint2_10_10_10, 4, 4},
          Case{F::Rgb10a2Unorm, kRedLow, DataFormat::Uint32, 1, 4},
          Case{F::Rgb10a2Unorm, kRedLow, DataFormat::Unorm8, 4, 4}}) {
        SCOPED_TRACE(testing::Message() << "target " << c.guest << " view "
                                        << static_cast<int>(c.view) << " x" << c.components);
        const size_t bytes = size_t{kWidth} * kHeight * c.bytes, row = size_t{kWidth} * c.bytes;
        const auto held = pattern(bytes, 13);
        std::vector<uint8_t> stale(bytes, 0), output(bytes, 0xee);
        own(stale, c.held, held, c.guest);
        EXPECT_TRUE(copy_row_zero(image(4, c.view, c.components, stale),
                                  image(5, c.view, c.components, output)));
        EXPECT_TRUE(std::equal(output.begin(), output.begin() + row, held.begin()));
    }
}

// A flat image that starts where a volume of the renderer starts reuses its memory. The renderer has
// no flat snapshot there: the volume's bytes go to guest memory first and the program reads those.
TEST(IntegerLiveTargets, AFlatImageOnAVolumesMemoryReadsThePublishedBytes) {
    const Hooks hooks;
    const size_t bytes = size_t{kWidth} * kHeight * 4, row = size_t{kWidth} * 4;
    std::vector<uint8_t> guest(bytes, 0), output(bytes, 0xee);
    std::vector<uint8_t> held(bytes);
    for (size_t i = 0; i < bytes; ++i) held[i] = static_cast<uint8_t>(i * 7 + 3);
    const uint64_t address = reinterpret_cast<uint64_t>(guest.data());
    bool claimed = true;
    set_live_target_query([&](uint64_t addr) { return claimed && addr == address; });
    set_live_target_reader(
        [](uint64_t, LiveTargetSnapshot&, const LiveTargetWanted&) { return false; });
    prosper::gpu::set_unpublished_volume_query([&](uint64_t addr, uint64_t size) {
        return claimed && addr < address + bytes && address < addr + size;
    });
    prosper::gpu::set_renderer_volume_publisher([&](uint64_t, uint64_t) {
        std::copy(held.begin(), held.end(), guest.begin());
        claimed = false;
        return prosper::gpu::VolumePublication::Published;
    });
    EXPECT_TRUE(copy_row_zero(image(4, DataFormat::Uint32, 1, guest),
                              image(5, DataFormat::Uint32, 1, output)));
    EXPECT_FALSE(claimed);
    EXPECT_TRUE(std::equal(output.begin(), output.begin() + row, held.begin()));
    prosper::gpu::set_unpublished_volume_query({});
    prosper::gpu::set_renderer_volume_publisher({});
}

// Unity's exposure is a 1x1 target of two 32-bit floats. Kept as RGBA8 it was clamped to 0..1, and a
// compute program that read it was dropped (The House of the Dead 2, three dispatches a frame).
TEST(IntegerLiveTargets, ATwoChannelFloatTargetKeepsItsValues) {
    const Hooks hooks;
    EXPECT_EQ(prosper::test::backend_color_format(VK_FORMAT_R32G32_SFLOAT),
              VK_FORMAT_R32G32_SFLOAT);
    const size_t bytes = size_t{kWidth} * kHeight * 8, row = size_t{kWidth} * 8;
    std::vector<float> values(bytes / 4);
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i) * 0.75f - 100.0f;
    std::vector<uint8_t> held(bytes);
    std::memcpy(held.data(), values.data(), bytes);
    for (const DataFormat view : {DataFormat::Float32, DataFormat::Uint32}) {
        SCOPED_TRACE(static_cast<int>(view));
        std::vector<uint8_t> stale(bytes, 0), output(bytes, 0xee);
        own(stale, LiveTargetPixelFormat::Rg32Float, held, VK_FORMAT_R32G32_SFLOAT);
        EXPECT_TRUE(copy_row_zero(image(4, view, 2, stale), image(5, view, 2, output)));
        EXPECT_TRUE(std::equal(output.begin(), output.begin() + row, held.begin()));
    }
}

// A 16-bit UNORM storage image has its own Vulkan format. The GPU's conversion of a stored float must
// give the same guest bytes as the conversion on the CPU that the raw path uses.
TEST(IntegerLiveTargets, ATypedStoreOf16BitUnormConvertsLikeTheRawOne) {
    const Hooks hooks;
    for (const uint32_t components : {1u, 2u, 4u}) {
        SCOPED_TRACE(components);
        std::vector<float> values(size_t{kWidth} * kHeight * components);
        for (size_t i = 0; i < values.size(); ++i)   // on, beside and between the 65,536 steps
            values[i] = static_cast<float>(
                (static_cast<double>(i * 6007 % 65536) + static_cast<double>(i % 5) * 0.249) /
                65535.0);
        const std::array special{-1.0f,
                                 -0.0f,
                                 1.0f,
                                 1.5f,
                                 std::numeric_limits<float>::infinity(),
                                 -std::numeric_limits<float>::infinity(),
                                 std::numeric_limits<float>::quiet_NaN(),
                                 std::numeric_limits<float>::denorm_min()};
        std::ranges::copy(special, values.begin());
        std::vector<uint8_t> source(values.size() * 4);
        std::memcpy(source.data(), values.data(), source.size());
        std::vector<std::vector<uint8_t>> stored;
        for (const bool typed : {true, false}) {
            std::vector<uint8_t> target(values.size() * 2, 0xee);
            const ComputeItem item =
                row_item(kCopyRowZero, image(4, DataFormat::Float32, components, source),
                         image(5, DataFormat::Unorm16, components, target), typed);
            ASSERT_FALSE(item.spirv.empty());
            const auto report = validate_spirv_descriptor_interface(item.spirv, nullptr, 0,
                                                                    SpirvShaderStage::Compute);
            for (const auto& d : report.descriptors)
                if (d.binding == 5)
                    EXPECT_EQ(d.image_numeric_class == SpirvImageNumericClass::Float, typed);
            ASSERT_TRUE(prosper::frontend::execute_live_compute_items({item}));
            stored.push_back(target);
        }
        for (size_t i = 0; i < size_t{kWidth} * components; ++i) {
            uint16_t gpu = 0, cpu = 0;
            std::memcpy(&gpu, &stored[0][i * 2], 2);
            std::memcpy(&cpu, &stored[1][i * 2], 2);
            EXPECT_EQ(gpu, cpu) << "value " << static_cast<double>(values[i]) * 65535.0;
        }
        EXPECT_NE(stored[0][0], 0xee) << "row 0 was stored";
        EXPECT_EQ(stored[0].back(), 0xee) << "row 1 was not";
    }
}

TEST(IntegerLiveTargets, APartialStoreOverA16BitUnormTargetKeepsTheOtherTexels) {
    const Hooks hooks;
    using F = LiveTargetPixelFormat;
    struct Case {
        F held;
        VkFormat guest;
        DataFormat view;
        uint32_t components, bytes;
    };
    for (const Case& c :
         {Case{F::R16Unorm, VK_FORMAT_R16_UNORM, DataFormat::Unorm16, 1, 2},
          Case{F::Rg16Unorm, VK_FORMAT_R16G16_UNORM, DataFormat::Unorm16, 2, 4},
          Case{F::Rg16Unorm, VK_FORMAT_R16G16_UNORM, DataFormat::Uint16, 2, 4},
          Case{F::Rg16Unorm, VK_FORMAT_R16G16_UNORM, DataFormat::Uint32, 1, 4},
          Case{F::Rgba16Unorm, VK_FORMAT_R16G16B16A16_UNORM, DataFormat::Unorm16, 4, 8},
          Case{F::Rgb10a2Unorm, kRedLow, DataFormat::Unorm2_10_10_10, 4, 4},
          Case{F::Rgb10a2Unorm, kRedLow, DataFormat::Uint32, 1, 4}}) {
        SCOPED_TRACE(testing::Message() << "target " << c.guest << " view "
                                        << static_cast<int>(c.view) << " x" << c.components);
        const size_t bytes = size_t{kWidth} * kHeight * c.bytes, row = size_t{kWidth} * c.bytes;
        std::vector<uint8_t> source(bytes, 0x21), target(bytes, 0);
        auto expected = pattern(bytes, 91);
        own(target, c.held, expected, c.guest);
        EXPECT_TRUE(copy_row_zero(image(4, c.view, c.components, source),
                                  image(5, c.view, c.components, target)));
        std::fill_n(expected.begin(), row, uint8_t{0x21});
        EXPECT_EQ(target, expected);
    }
}

// A float view of one channel reads bits, not numbers.
TEST(IntegerLiveTargets, AFloatViewOfAFoldedTargetReadsTheGuestsWord) {
    const Hooks hooks;
    const size_t bytes = size_t{kWidth} * kHeight * 4;
    std::vector<uint8_t> held(bytes, 0), stale(bytes, 0), output(bytes, 0xee);
    for (size_t i = 0; i < bytes; i += 4) held[i + 2] = 0x33;   // blue: exponent bits of the word
    own(stale, LiveTargetPixelFormat::Rgba8Unorm, held, VK_FORMAT_A2B10G10R10_UNORM_PACK32);
    ASSERT_TRUE(copy_row_zero(image(4, DataFormat::Float32, 1, stale),
                              image(5, DataFormat::Float32, 1, output)));
    uint32_t got = 0;
    std::memcpy(&got, output.data(), sizeof(got));
    EXPECT_EQ(got, 205u << 20);
}

// Memory reused for a view of another extent: the old target says nothing about this one.
TEST(IntegerLiveTargets, AFoldedTargetOfAnotherExtentReadsGuestMemory) {
    const Hooks hooks;
    const size_t texels = size_t{kWidth} * kHeight;
    struct Case {
        VkFormat guest;
        DataFormat view;
        uint32_t components, bytes;
    };
    // The first can be rebuilt, the others cannot.
    for (const Case& c : {Case{VK_FORMAT_R16G16_UNORM, DataFormat::Uint32, 1, 4},
                          Case{VK_FORMAT_R16G16_SNORM, DataFormat::Uint32, 1, 4},
                          Case{VK_FORMAT_R16G16B16A16_SNORM, DataFormat::Uint16, 4, 8},
                          Case{VK_FORMAT_R32G32_SFLOAT, DataFormat::Uint32, 2, 8}}) {
        SCOPED_TRACE(c.guest);
        std::vector<uint8_t> guest = pattern(texels * c.bytes, 5);
        std::vector<uint8_t> output(guest.size(), 0xee);
        own(guest, LiveTargetPixelFormat::Rgba8Unorm, pattern(size_t{64} * 64 * 4, 9), c.guest,
            {64, 64});
        ASSERT_TRUE(copy_row_zero(image(4, c.view, c.components, guest),
                                  image(5, c.view, c.components, output)));
        EXPECT_FALSE(pixels_handed_over) << "the whole image came back from the GPU for nothing";
        const size_t row = size_t{kWidth} * c.bytes;
        EXPECT_EQ(std::vector<uint8_t>(output.begin(), output.begin() + row),
                  std::vector<uint8_t>(guest.begin(), guest.begin() + row));
    }
}

// The renderer keeps the target as the guest's words and must get words back: narrowed to eight
// bits, the row the store did not write would lose its low bits for every later unsigned view.
TEST(IntegerLiveTargets, APartialUnorm10StoreLeavesAnIntegerTargetInItsOwnFormat) {
    const Hooks hooks;
    const size_t bytes = size_t{kWidth} * kHeight * 4;
    std::vector<uint8_t> source(bytes, 0x21), target(bytes, 0);
    auto expected = pattern(bytes, 91);
    own(target, LiveTargetPixelFormat::R32Uint, expected, VK_FORMAT_R32_UINT);
    std::vector<LiveTargetImageWrite> writes;
    set_live_target_image_written_notifier(
        [&](const LiveTargetImageWrite& write) { writes.push_back(write); });
    ASSERT_TRUE(copy_row_zero(image(4, DataFormat::Unorm2_10_10_10, 4, source),
                              image(5, DataFormat::Unorm2_10_10_10, 4, target)));
    std::fill_n(expected.begin(), bytes / 2, uint8_t{0x21});
    EXPECT_EQ(target, expected);
    ASSERT_EQ(writes.size(), 1u);
    EXPECT_EQ(writes[0].format, LiveTargetPixelFormat::R32Uint);
    ASSERT_TRUE(writes[0].linear_pixels);
    EXPECT_EQ(*writes[0].linear_pixels, expected);
}

// A store of bits over a folded target keeps the other texels in guest memory. The renderer is not
// handed integers: the guest's target is a UNORM one, and it re-reads it from guest memory.
// A view with a renderer format of its own is read back in that format. An integer view has none: the
// target keeps the bytes for the next pass that draws into it, and says that memory has them too.
TEST(IntegerLiveTargets, AStoreOverA16BitUnormTargetIsPublishedForItsNextReader) {
    const Hooks hooks;
    using F = LiveTargetPixelFormat;
    const size_t bytes = size_t{kWidth} * kHeight * 4;
    const auto published = [&](DataFormat view, uint32_t components) {
        std::vector<uint8_t> source(bytes, 0x21), target(bytes, 0);
        own(target, F::Rg16Unorm, pattern(bytes, 91), VK_FORMAT_R16G16_UNORM);
        std::vector<std::pair<F, bool>> writes;
        set_live_target_image_written_notifier([&](const LiveTargetImageWrite& write) {
            writes.emplace_back(write.format, write.guest_memory_current);
        });
        EXPECT_TRUE(
            copy_row_zero(image(4, view, components, source), image(5, view, components, target)));
        return writes;
    };
    using Writes = std::vector<std::pair<F, bool>>;
    EXPECT_EQ(published(DataFormat::Unorm16, 2), (Writes{{F::Rg16Unorm, true}}));
    EXPECT_EQ(published(DataFormat::Uint32, 1), (Writes{{F::Rg16Unorm, true}}));
    EXPECT_EQ(published(DataFormat::Unorm8, 4), (Writes{{F::Rgba8Unorm, false}}));
}

TEST(IntegerLiveTargets, AViewOfA16BitUnormTargetReadsItsTexelsOrGuestMemory) {
    const Hooks hooks;
    using F = LiveTargetPixelFormat;
    struct Case {
        F held;
        DataFormat view;
        uint32_t components, bytes;
        bool same_texel;
    };
    for (const Case& c : {Case{F::Rg16Unorm, DataFormat::Unorm8, 4, 4, true},
                          Case{F::Rg16Unorm, DataFormat::Float16, 2, 4, true},
                          Case{F::Rg16Unorm, DataFormat::Float10_11_11, 3, 4, true},
                          Case{F::Rg16Unorm, DataFormat::Unorm2_10_10_10, 4, 4, true},
                          Case{F::R16Unorm, DataFormat::Unorm8, 2, 2, true},
                          Case{F::R16Unorm, DataFormat::Float16, 1, 2, true},
                          Case{F::R16Unorm, DataFormat::Unorm8, 4, 4, false},
                          Case{F::R16Unorm, DataFormat::Unorm16, 2, 4, false},
                          Case{F::Rg16Unorm, DataFormat::Unorm16, 1, 2, false},
                          Case{F::Rgba16Unorm, DataFormat::Unorm8, 4, 4, false}}) {
        const auto* row = color_target_format(c.held);
        ASSERT_NE(row, nullptr);
        SCOPED_TRACE(testing::Message()
                     << row->name << " as " << static_cast<int>(c.view) << " x" << c.components);
        const size_t texels = size_t{kWidth} * kHeight, line = size_t{kWidth} * c.bytes;
        // Finite, normal numbers in every one of these float formats.
        const auto fill = [](size_t bytes, uint8_t first) {
            std::vector<uint8_t> out(bytes);
            for (size_t i = 0; i < bytes; ++i) out[i] = static_cast<uint8_t>(first + i % 5);
            return out;
        };
        const auto held = fill(texels * row->bytes, 0x35);
        const auto memory = fill(texels * c.bytes, 0x32);
        std::vector<uint8_t> guest = memory, output(texels * c.bytes, 0xee);
        own(guest, c.held, held);
        ASSERT_TRUE(copy_row_zero(image(4, c.view, c.components, guest),
                                  image(5, c.view, c.components, output)));
        EXPECT_TRUE(std::equal(output.begin(), output.begin() + static_cast<ptrdiff_t>(line),
                               (c.same_texel ? held : memory).begin()));
    }
}

TEST(IntegerLiveTargets, APartialStoreOverAFoldedTargetKeepsTheOtherTexels) {
    const Hooks hooks;
    const size_t bytes = size_t{kWidth} * kHeight * 4;
    std::vector<uint8_t> source(bytes, 0x21), target(bytes, 0);
    const auto held = pattern(bytes, 91);
    own(target, LiveTargetPixelFormat::Rgba8Unorm, held, VK_FORMAT_R16G16_UNORM);
    size_t writes = 0;
    set_live_target_image_written_notifier([&](const LiveTargetImageWrite&) { ++writes; });
    ASSERT_TRUE(copy_row_zero(image(4, DataFormat::Uint16, 2, source),
                              image(5, DataFormat::Uint16, 2, target)));
    std::vector<uint8_t> expected(bytes, 0x21);
    for (size_t i = bytes / 2; i < bytes; ++i) expected[i] = held[i / 4 * 4 + i % 4 / 2];
    EXPECT_EQ(target, expected);
    EXPECT_EQ(writes, 0u);
}

// The same through the target's own format, which is the usual way to write to it.
TEST(IntegerLiveTargets, APartialStoreInTheTargetsOwnFormatKeepsTheDrawnTexels) {
    const Hooks hooks;
    const size_t texels = size_t{kWidth} * kHeight;
    auto held = pattern(texels * 4, 91);
    for (size_t i = 3; i < held.size(); i += 4) held[i] = static_cast<uint8_t>(held[i] / 64 * 85);
    struct Case {
        VkFormat guest;
        DataFormat view;
        uint32_t components, bytes;
    };
    for (const Case& c :
         {Case{VK_FORMAT_A2B10G10R10_UNORM_PACK32, DataFormat::Unorm2_10_10_10, 4, 4},
          Case{VK_FORMAT_R16G16_UNORM, DataFormat::Unorm16, 2, 4},
          Case{VK_FORMAT_R16G16B16A16_UNORM, DataFormat::Unorm16, 4, 8}}) {
        SCOPED_TRACE(c.guest);
        std::vector<uint8_t> source(texels * c.bytes, 0x21), target(source.size(), 0);
        own(target, LiveTargetPixelFormat::Rgba8Unorm, held, c.guest);
        std::vector<LiveTargetImageWrite> writes;
        set_live_target_image_written_notifier(
            [&](const LiveTargetImageWrite& write) { writes.push_back(write); });
        ASSERT_TRUE(copy_row_zero(image(4, c.view, c.components, source),
                                  image(5, c.view, c.components, target)));
        std::vector<uint8_t> expected(target.size(), 0x21);
        for (size_t t = kWidth; t < texels; ++t) {
            const uint8_t* rgba = &held[t * 4];
            if (c.view == DataFormat::Unorm16) {
                for (uint32_t b = 0; b < c.bytes; ++b) expected[t * c.bytes + b] = rgba[b / 2];
                continue;
            }
            uint32_t word = rgba[3] / 85u << 30;
            for (uint32_t channel = 0; channel < 3; ++channel)
                word |= static_cast<uint32_t>(std::lround(rgba[channel] * 1023.0 / 255.0))
                        << (10 * channel);
            std::memcpy(&expected[t * 4], &word, sizeof(word));
        }
        EXPECT_EQ(target, expected);
        if (c.view != DataFormat::Unorm2_10_10_10) continue;
        ASSERT_EQ(writes.size(), 1u);
        ASSERT_TRUE(writes[0].linear_pixels);
        EXPECT_EQ(writes[0].format, LiveTargetPixelFormat::Rgb10a2Unorm);
        EXPECT_EQ(*writes[0].linear_pixels, expected);
    }
}

// The guest keeps blue in the low bits and the renderer red. Compute reads and writes the guest's words.
TEST(IntegerLiveTargets, ASwappedTenBitTargetIsReadAndWrittenInTheGuestsOrder) {
    const Hooks hooks;
    const size_t bytes = size_t{kWidth} * kHeight * 4, row = size_t{kWidth} * 4;
    const auto held = pattern(bytes, 91);
    auto guest_words = held;
    for (size_t i = 0; i < bytes; i += 4) {
        uint32_t w = 0;
        std::memcpy(&w, &held[i], sizeof(w));
        w = (w & 0xc0000000u) | (w >> 20 & 0x3ffu) | (w & 0xffc00u) | (w & 0x3ffu) << 20;
        std::memcpy(&guest_words[i], &w, sizeof(w));
    }
    std::vector<uint8_t> source(bytes, 0x21), target(bytes, 0), output(bytes, 0xee);
    const auto address = reinterpret_cast<uint64_t>(target.data());
    set_live_target_query([address](uint64_t addr) { return addr == address; });
    set_live_target_reader([&](uint64_t addr, LiveTargetSnapshot& snapshot,
                               const LiveTargetWanted&) {
        if (addr != address) return false;
        snapshot.width = kWidth;
        snapshot.height = kHeight;
        snapshot.format = LiveTargetPixelFormat::Rgb10a2Unorm;
        snapshot.guest_format = VK_FORMAT_A2R10G10B10_UNORM_PACK32;
        snapshot.component_order_bgra = fe::live_target_component_order_bgra(
            VK_FORMAT_A2R10G10B10_UNORM_PACK32, fe::live_target_pixel_format_vk(snapshot.format));
        snapshot.pixels = std::make_shared<const std::vector<uint8_t>>(held);
        return true;
    });
    for (const auto& [view, components] :
         {std::pair{DataFormat::Unorm2_10_10_10, 4u}, std::pair{DataFormat::Uint32, 1u}}) {
        SCOPED_TRACE(static_cast<int>(view));
        ASSERT_TRUE(
            copy_row_zero(image(4, view, components, target), image(5, view, components, output)));
        EXPECT_TRUE(std::equal(output.begin(), output.begin() + static_cast<ptrdiff_t>(row),
                               guest_words.begin()));
    }
    ASSERT_TRUE(copy_row_zero(image(4, DataFormat::Unorm2_10_10_10, 4, source),
                              image(5, DataFormat::Unorm2_10_10_10, 4, target)));
    auto expected = guest_words;
    std::fill_n(expected.begin(), row, uint8_t{0x21});
    EXPECT_EQ(target, expected);
}

// After a store by compute the guest's memory is exact, and the renderer's copy says so.
TEST(IntegerLiveTargets, AfterAComputeStoreGuestMemoryIsTheSourceOfTheBits) {
    const Hooks hooks;
    const size_t bytes = size_t{kWidth} * kHeight * 4;
    const auto first = pattern(bytes, 33);
    std::vector<uint8_t> source = first, target = pattern(bytes, 91), output(bytes, 0);
    auto expected = target;
    set_live_target_image_written_notifier([&](const LiveTargetImageWrite& write) {
        ASSERT_TRUE(write.linear_pixels);
        own(target, write.format, *write.linear_pixels, VK_FORMAT_UNDEFINED, {},
            write.guest_memory_current);
    });
    ASSERT_TRUE(copy_row_zero(image(4, DataFormat::Unorm2_10_10_10, 4, source),
                              image(5, DataFormat::Unorm2_10_10_10, 4, target)));
    std::copy_n(first.begin(), bytes / 2, expected.begin());
    ASSERT_EQ(target, expected);
    ASSERT_TRUE(is_live_render_target(reinterpret_cast<uint64_t>(target.data())));

    ASSERT_TRUE(copy_row_zero(image(4, DataFormat::Uint32, 1, target),
                              image(5, DataFormat::Uint32, 1, output)));
    EXPECT_TRUE(std::equal(first.begin(), first.begin() + bytes / 2, output.begin()));

    std::vector<uint8_t> second(bytes, 0x43);
    ASSERT_TRUE(copy_row_zero(image(4, DataFormat::Uint32, 1, second),
                              image(5, DataFormat::Uint32, 1, target)));
    std::fill_n(expected.begin(), bytes / 2, uint8_t{0x43});
    EXPECT_EQ(target, expected);
}

// A store may replace every texel, so lost bits do not stop it; the log says what it risks.
TEST(IntegerLiveTargets, AStoreOverATargetWhoseBitsAreGoneRunsAndIsReported) {
    const Hooks hooks;
    std::vector<uint8_t>& target = store_target;
    std::vector<uint8_t> source(target.size(), 0x21);
    own(target, LiveTargetPixelFormat::Rgba8Unorm, pattern(target.size(), 3),
        VK_FORMAT_R16G16_SNORM);
    testing::internal::CaptureStderr();
    const bool ran = copy_row_zero(image(4, DataFormat::Uint16, 2, source),
                                   image(5, DataFormat::Uint16, 2, target));
    const std::string log = testing::internal::GetCapturedStderr();
    EXPECT_TRUE(ran);
    EXPECT_NE(log.find("over a render target whose bits are gone"), std::string::npos) << log;
    std::vector<uint8_t> expected(target.size(), 0x5a);
    std::fill_n(expected.begin(), expected.size() / 2, uint8_t{0x21});
    EXPECT_EQ(target, expected);
}

TEST(IntegerLiveTargets, AFoldedTargetWhoseBitsAreGoneIsRefusedByName) {
    const Hooks hooks;
    const size_t texels = size_t{kWidth} * kHeight;
    // A signed value below zero is held as zero, and a float is held as its clamped eight bits.
    struct Case {
        VkFormat guest;
        DataFormat view;
        uint32_t components, bytes;
    };
    size_t next = 0;
    for (const Case& c : {Case{VK_FORMAT_R16G16_SNORM, DataFormat::Uint32, 1, 4},
                          Case{VK_FORMAT_R32G32_SFLOAT, DataFormat::Uint32, 2, 8}}) {
        std::vector<uint8_t>& stale = folded_targets[next++];
        std::vector<uint8_t> output(texels * c.bytes, 0xee);
        own(stale, LiveTargetPixelFormat::Rgba8Unorm, pattern(texels * 4, 3), c.guest);
        testing::internal::CaptureStderr();
        const bool ran = copy_row_zero(image(4, c.view, c.components, stale),
                                       image(5, c.view, c.components, output));
        const std::string log = testing::internal::GetCapturedStderr();
        EXPECT_FALSE(ran) << c.guest;
        EXPECT_NE(log.find("(guest VkFormat " + std::to_string(c.guest) + " held as rgba8"),
                  std::string::npos)
            << log;
        EXPECT_EQ(output, std::vector<uint8_t>(texels * c.bytes, 0xee));
    }
}

TEST(IntegerLiveTargets, AViewReadsTheRenderersBytesOnlyWhereTheyAreTheGuests) {
    const Hooks hooks;
    const size_t bytes = size_t{kWidth} * kHeight * 4, line = bytes / kHeight;
    const auto held = pattern(bytes, 3), guest = pattern(bytes, 5);
    const auto first_line = [&](VkFormat written, DataFormat view, uint32_t components) {
        std::vector<uint8_t> memory = guest, output(bytes, 0xee);
        own(memory, LiveTargetPixelFormat::Rgba8Unorm, held, written);
        EXPECT_TRUE(
            copy_row_zero(image(4, view, components, memory), image(5, view, components, output)))
            << written;
        output.resize(line);
        return output;
    };
    const std::vector<uint8_t> renderer(held.begin(), held.begin() + line);
    const std::vector<uint8_t> memory(guest.begin(), guest.begin() + line);
    // Not folded.
    EXPECT_EQ(first_line(VK_FORMAT_UNDEFINED, DataFormat::Uint32, 1), renderer);
    EXPECT_EQ(first_line(VK_FORMAT_R8G8B8A8_UNORM, DataFormat::Uint32, 1), renderer);
    EXPECT_EQ(first_line(VK_FORMAT_R8G8B8A8_SRGB, DataFormat::Uint8, 4), renderer);
    EXPECT_EQ(first_line(VK_FORMAT_R8G8B8A8_UNORM, DataFormat::Uint2_10_10_10, 4), renderer);
    // A view of numbers takes the values.
    EXPECT_EQ(first_line(VK_FORMAT_R16G16_UNORM, DataFormat::Unorm8, 4), renderer);
    // The guest's texel had two bytes: the four-byte view is of another image in reused memory.
    EXPECT_EQ(first_line(VK_FORMAT_R16_UNORM, DataFormat::Uint32, 1), memory);
    EXPECT_EQ(first_line(VK_FORMAT_R16_UNORM, DataFormat::Uint2_10_10_10, 4), memory);
}

TEST(IntegerLiveTargets, APackedIntegerTargetServesViewsOfItsWord) {
    const Hooks hooks;
    const size_t texels = size_t{kWidth} * kHeight, line = size_t{kWidth} * 4;
    for (const auto& [view, components] :
         {std::pair{DataFormat::Uint2_10_10_10, 4u}, std::pair{DataFormat::Uint32, 1u}}) {
        const auto held = pattern(texels * 4, 7);
        std::vector<uint8_t> stale(texels * 4, 0), output(texels * 4, 0xee);
        own(stale, LiveTargetPixelFormat::Rgb10a2Uint, held);
        ASSERT_TRUE(
            copy_row_zero(image(4, view, components, stale), image(5, view, components, output)));
        EXPECT_TRUE(std::equal(held.begin(), held.begin() + line, output.begin()));
    }
}

// Another texel size is another image in reused memory, whichever unsigned format the view has.
TEST(IntegerLiveTargets, AnUnsignedViewOfAnotherTexelSizeReadsGuestMemory) {
    const Hooks hooks;
    const size_t texels = size_t{kWidth} * kHeight, line = size_t{kWidth} * 4;
    for (const LiveTargetPixelFormat format :
         {LiveTargetPixelFormat::Rgba16Float, LiveTargetPixelFormat::Rg32Uint}) {
        for (const auto& [view, components] :
             {std::pair{DataFormat::Uint2_10_10_10, 4u}, std::pair{DataFormat::Uint16, 2u},
              std::pair{DataFormat::Uint32, 1u}}) {
            const auto guest = pattern(texels * 4, 5);
            std::vector<uint8_t> memory = guest, output(texels * 4, 0xee);
            own(memory, format, pattern(texels * 8, 7));
            ASSERT_TRUE(copy_row_zero(image(4, view, components, memory),
                                      image(5, view, components, output)));
            EXPECT_TRUE(std::equal(guest.begin(), guest.begin() + line, output.begin()));
        }
    }
}

TEST(IntegerLiveTargets, ARefusedViewNamesWhatTheTargetHolds) {
    const Hooks hooks;
    const size_t texels = size_t{kWidth} * kHeight;
    struct Case {
        LiveTargetPixelFormat held;
        DataFormat view;
        const char* name;
    };
    size_t next = 0;
    for (const Case& c : {Case{LiveTargetPixelFormat::Rg16Float, DataFormat::Unorm8, "rg16f"},
                          Case{LiveTargetPixelFormat::Rg32Uint, DataFormat::Unorm8, "rg32ui"},
                          Case{LiveTargetPixelFormat::R32Float, DataFormat::Unorm8, "r32f"}}) {
        std::vector<uint8_t>& stale = refused_targets[next++];
        std::vector<uint8_t> output(texels * 4, 0xee);
        own(stale, c.held, pattern(texels * color_target_format(c.held)->bytes, 3));
        testing::internal::CaptureStderr();
        const bool ran = copy_row_zero(image(4, c.view, 4, stale), image(5, c.view, 4, output));
        const std::string log = testing::internal::GetCapturedStderr();
        EXPECT_FALSE(ran) << c.name;
        EXPECT_NE(log.find(std::string("(target held as ") + c.name + " 256x2)"), std::string::npos)
            << log;
    }
}

TEST(IntegerLiveTargets, OnlyFourChannelTexelsArePackedAsR11G11B10) {
    for (const ColorTargetFormat& row : kColorTargetFormats) {
        LiveTargetSnapshot snapshot;
        snapshot.width = 4;
        snapshot.height = 1;
        snapshot.format = row.live;
        snapshot.pixels = std::make_shared<const std::vector<uint8_t>>(size_t{4} * row.bytes);
        std::vector<uint8_t> packed(16);
        const bool converts = row.live == LiveTargetPixelFormat::Rgba8Unorm ||
                              row.live == LiveTargetPixelFormat::Rgba16Float ||
                              row.live == LiveTargetPixelFormat::R11G11B10Float;
        EXPECT_EQ(fe::pack_live_target_r11g11b10(snapshot, packed.data(), packed.size()), converts)
            << row.name;
    }
}
