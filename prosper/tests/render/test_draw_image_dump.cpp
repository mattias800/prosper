// test_draw_image_dump -- PROSPER_DUMP_DRAW_IMAGES writes the images one draw samples, as the GPU has them.
// The switch is set by ctest (CMakeLists.txt): it is read once, so a test that set it itself could come
// too late.
#include "fixtures/render_runner.h"
#include "fixtures/spirv_triangle.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using prosper::test::BackendDraw;
using prosper::test::DrawImageDump;
using prosper::test::FrameResource;
using prosper::test::parse_draw_image_dump;

namespace {

FrameResource image_at(uint32_t binding, const std::vector<uint8_t>& texels, uint32_t side) {
    FrameResource out;
    out.binding = binding;
    out.set = 1;
    out.tex_rgba = texels.data();
    out.tw = out.th = side;
    return out;
}

BackendDraw draw_with(std::vector<FrameResource> resources) {
    BackendDraw draw;
    draw.vs.assign(std::begin(kTriVertSpv), std::end(kTriVertSpv));
    draw.fs.assign(std::begin(kTriFragSpv), std::end(kTriFragSpv));
    draw.vcount = 3;
    draw.R = std::move(resources);
    return draw;
}

std::vector<uint8_t> contents(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), {}};
}

}   // namespace

TEST(DrawImageDump, TheSwitchNamesAnExtentAndATime) {
    const auto good = parse_draw_image_dump("32x16x4:240000");
    ASSERT_TRUE(good.has_value());
    EXPECT_EQ(good.value_or(prosper::test::DrawImageDumpSelector{}).depth, 4u);
    EXPECT_EQ(good.value_or(prosper::test::DrawImageDumpSelector{}).from_ms, 240000u);
    for (const char* bad : {"", "32x16:1", "0x16x4:1", "32x16x4", "32x16x4:1s"})
        EXPECT_FALSE(parse_draw_image_dump(bad).has_value()) << bad;
}

TEST(DrawImageDump, WritesEveryImageOfTheFirstDrawThatSamplesTheExtent) {
    std::vector<uint8_t> other(256, 0x11), chosen(16), beside(64);
    for (size_t i = 0; i < chosen.size(); ++i) chosen[i] = static_cast<uint8_t>(i + 1);
    for (size_t i = 0; i < beside.size(); ++i) beside[i] = static_cast<uint8_t>(200 - i);
    const std::vector<BackendDraw> draws{
        draw_with({image_at(4, other, 8)}),
        draw_with({image_at(4, chosen, 2), image_at(5, beside, 4)})};
    const auto picture = prosper::test::render_draws_rgba(draws, 32, 32);
    ASSERT_EQ(picture.size(), 32u * 32u * 4u) << "the pass itself still renders";

    // NOLINTNEXTLINE(concurrency-mt-unsafe): nothing writes the environment here
    const std::string dir = std::getenv("PROSPER_FRAME_DIR");
    EXPECT_EQ(contents(dir + "/draw0_d1_s1_b4_2x2x1_f37.raw"), chosen);
    EXPECT_EQ(contents(dir + "/draw0_d1_s1_b5_4x4x1_f37.raw"), beside);
    EXPECT_TRUE(contents(dir + "/draw0_d0_s1_b4_8x8x1_f37.raw").empty()) << "another draw's image";
}
