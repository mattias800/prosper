// #5519: BaryCoordKHR and the generated geometry stage must give a pixel program the same I and J.
// The geometry stage is the reference: it hands the guest's second and third vertex (1,0) and (0,1).
// A strip is the interesting case, because the vertex order of its odd triangles is the driver's.
#include "gpu/recompiler/fragment_barycentrics.hpp"
#include "fixtures/pixel_barycentrics.hpp"
#include "fixtures/render_runner.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace {
using namespace prosper::gpu;
using namespace prosper::test::pixel_barycentrics;
constexpr uint32_t kSize = 64, kTriangleList = 3, kTriangleStrip = 4;
using Pixels = std::vector<uint8_t>;

// Vertex n at the corner (n & 1, n >> 1) of the viewport, with clip w = 1 + n so that PERSP and
// LINEAR differ, and PARAM0.
Words corner_vertices() {
    return {0x7e140d00u,   // v_cvt_f32_u32 v10, v0
            0x36020081u, 0x2c040081u,   // v1 = v0 & 1, v2 = v0 >> 1
            0x7e020d01u, 0x7e040d02u,   // to float
            0x100202f4u, 0x100404f4u,   // times 2.0
            0x060202f3u, 0x060404f3u,   // minus 1.0
            0x060814f2u,   // v4 = 1.0 + v10
            0x10020901u, 0x10040902u,   // x, y times w
            0x7e060280u,   // v3 = 0
            0xf80008cfu, 0x04030201u,   // exp pos0
            0xf800020fu, 0x0403030au,   // exp param0
            0xbf810000u};
}

struct Route {
    std::vector<uint32_t> fs, gs;
};
Route native_route(const Words& code, uint32_t field) {
    const auto inputs = mapping(field, PixelBarycentrics::PerPixelAndSample);
    return {recompile_fragment(code.data(), code.size(), nullptr, &inputs), {}};
}
// An explicit P10 read asks for the generated geometry stage; its result is not used.
Route geometry_route(Words code, uint32_t field) {
    code.insert(code.begin(), 0xc8320000u);   // v_interp_mov_f32 v12, p10, attr0.x
    const auto inputs = mapping(field, PixelBarycentrics::Unavailable);
    const auto layout = fragment_interpolation_layout(code.data(), code.size(), &inputs);
    EXPECT_TRUE(layout.requires_geometry && layout.valid);
    return {recompile_fragment(code.data(), code.size(), nullptr, &inputs, UINT32_MAX, &layout),
            recompile_interpolation_geometry(layout)};
}
Pixels render(const Route& route, uint32_t topology) {
    const auto vertices = corner_vertices();
    ResolvedPipelineState state;
    state.topology = topology;
    prosper::test::BackendDraw draw;
    draw.vs = recompile_vertex(vertices.data(), vertices.size());
    draw.gs = route.gs;
    draw.fs = route.fs;
    draw.ps = &state;
    draw.vcount = topology == kTriangleStrip ? 4 : 3;
    if (draw.vs.empty() || draw.fs.empty()) return {};
    std::vector<prosper::test::BackendDraw> draws;
    draws.push_back(std::move(draw));
    return prosper::test::render_draws_rgba(draws, kSize, kSize);
}

bool device_has_barycentrics() {
    static_cast<void>(prosper::test::render_vk_ctx());
    return published_pixel_barycentrics() == PixelBarycentrics::PerPixelAndSample;
}

// The weights at a pixel centre for the triangle of corners `order`, solved from the vertices.
std::array<double, 2> expected(uint32_t x, uint32_t y, const std::array<uint32_t, 3>& order,
                               bool perspective) {
    const auto corner = [](uint32_t n) {
        return std::array<double, 2>{double(n & 1u) * kSize, double(n >> 1u) * kSize};
    };
    const auto a = corner(order[0]), b = corner(order[1]), c = corner(order[2]);
    const double px = x + 0.5, py = y + 0.5;
    const double area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    double i = ((px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1])) / area;
    double j = ((b[0] - a[0]) * (py - a[1]) - (px - a[0]) * (b[1] - a[1])) / area;
    if (perspective) {
        const double wa = (1 - i - j) / (1 + order[0]), wb = i / (1 + order[1]),
                     wc = j / (1 + order[2]);
        i = wb / (wa + wb + wc);
        j = wc / (wa + wb + wc);
    }
    return {i, j};
}

class PixelBarycentricRender : public ::testing::TestWithParam<std::pair<uint32_t, bool>> {
protected:
    void SetUp() override {
        if (!device_has_barycentrics()) GTEST_SKIP() << "no VK_KHR_fragment_shader_barycentric";
    }
};
}   // namespace

TEST_P(PixelBarycentricRender, BothRoutesGiveTheSameWeights) {
    const auto [field, perspective] = GetParam();
    const Words code = exported({}, 0, 1);   // red = I, green = J
    for (const uint32_t topology : {kTriangleList, kTriangleStrip}) {
        const auto native = render(native_route(code, field), topology);
        const auto reference = render(geometry_route(code, field), topology);
        ASSERT_EQ(native.size(), size_t{kSize} * kSize * 4);
        ASSERT_EQ(reference.size(), native.size());
        int worst = 0, worst_expected = 0;
        for (uint32_t y = 1; y < kSize - 1; ++y)
            for (uint32_t x = 1; x < kSize - 1; ++x) {
                const uint8_t* n = &native[(size_t{y} * kSize + x) * 4];
                const uint8_t* r = &reference[(size_t{y} * kSize + x) * 4];
                worst = std::max({worst, std::abs(n[0] - r[0]), std::abs(n[1] - r[1])});
                const bool second = x + y + 1 > kSize;
                if (x + y + 1 == kSize || (second && topology == kTriangleList)) continue;
                // Vulkan's order for the odd strip triangle keeps the winding: 1, 3, 2.
                const auto e = expected(x, y,
                                        second ? std::array<uint32_t, 3>{1, 3, 2}
                                               : std::array<uint32_t, 3>{0, 1, 2},
                                        perspective);
                for (int k = 0; k < 2; ++k)
                    worst_expected = std::max(
                        worst_expected, std::abs(n[k] - static_cast<int>(std::lround(e[k] * 255))));
            }
        EXPECT_LE(worst, 1) << "topology " << topology;
        EXPECT_LE(worst_expected, 2) << "topology " << topology;
    }
}
INSTANTIATE_TEST_SUITE_P(Fields, PixelBarycentricRender,
                         ::testing::Values(std::pair{kPerspCenter, true},
                                           std::pair{kPerspCentroid, true},
                                           std::pair{kPerspSample, true},
                                           std::pair{kLinearCenter, false},
                                           std::pair{kLinearSample, false}));

using PixelBarycentricExec = PixelBarycentricRender;
TEST_P(PixelBarycentricExec, LanesOutsideExecKeepTheLaunchWord) {
    const auto pixels = render(native_route(kept_outside_exec(), GetParam().first), kTriangleList);
    ASSERT_EQ(pixels.size(), size_t{kSize} * kSize * 4);
    uint32_t kept = 0, cleared = 0;
    for (uint32_t y = 1; y < kSize - 1; ++y)
        for (uint32_t x = 1; x + y + 2 < kSize; ++x) {
            const double i = expected(x, y, {0, 1, 2}, GetParam().second)[0];
            const int red = pixels[(size_t{y} * kSize + x) * 4];
            if (std::abs(i - 0.5) < 0.01) continue;
            ++(i > 0.5 ? cleared : kept);
            ASSERT_NEAR(red, i > 0.5 ? 0.0 : i * 255, 2.0) << x << "," << y;
        }
    EXPECT_GT(kept, 100u);
    EXPECT_GT(cleared, 100u);
}
INSTANTIATE_TEST_SUITE_P(Fields, PixelBarycentricExec,
                         ::testing::Values(std::pair{kPerspCenter, true},
                                           std::pair{kLinearCenter, false}));
