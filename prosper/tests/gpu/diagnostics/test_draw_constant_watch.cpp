#include "gpu/diagnostics/draw_constant_watch.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <array>
#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

namespace {
using namespace prosper::gpu;

TEST(DrawConstantWatch, OnlyWholeWordsInsideTheBufferAreWatched) {
    const auto selector = DrawConstantWatch::parse("736:0x290:4");
    if (!selector.has_value()) GTEST_FAIL() << "the documented form is refused";
    EXPECT_EQ(selector->buffer_bytes, 736u);
    EXPECT_EQ(selector->offset, 656u);
    EXPECT_EQ(selector->words, 4u);
    for (const char* text : {"", "736", "736:0", "736:0:0", "736:2:1", "736:732:2", "736:0:17",
                             "736:0:4:1", "-1:0:1", "736: 0:1", "736:0:4x"})
        EXPECT_FALSE(DrawConstantWatch::parse(text)) << text;
    EXPECT_FALSE(DrawConstantWatch::parse(nullptr));
}

TEST(DrawConstantWatch, ValuesAreReportedWhenTheyChange) {
    std::array<uint32_t, 8> constants{1, 2, 3, 4, 5, 6, 7, 8};
    ShaderResourceTable table;
    ShaderResource buffer;
    buffer.size = sizeof constants;
    buffer.host_data = reinterpret_cast<uint8_t*>(constants.data());
    buffer.host_data_size = sizeof constants;
    ShaderResource other = buffer;
    other.size = 16;
    table.resources = {other, buffer};
    DrawConstantWatch watch({.buffer_bytes = 32, .offset = 8, .words = 2});
    EXPECT_EQ(watch.changed(table), (std::vector<uint32_t>{3, 4}));
    EXPECT_TRUE(watch.changed(table).empty());
    constants[0] = 9;
    EXPECT_TRUE(watch.changed(table).empty()) << "not one of the watched words";
    constants[3] = 0;
    EXPECT_EQ(watch.changed(table), (std::vector<uint32_t>{3, 0}));
    DrawConstantWatch absent({.buffer_bytes = 64, .offset = 0, .words = 1});
    EXPECT_TRUE(absent.changed(table).empty());
}
}   // namespace
