// Dynamic IMAGE_LOAD_MIP must clamp each lane's unsigned selector to the materialized image,
// preserving inactive VDST. A wrong clamp can request undefined SPIR-V Lod values or a wrong mip.
#include "gpu/recompiler/ir/image_mip_clamp_cases.hpp"
#include "gpu/recompiler/ir/vector_compare_harness.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/texture/tile.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::test::ir;
namespace cases = prosper::test::ir::image_mip_clamp;
namespace {

struct Allocation {
    std::vector<uint32_t> buffer;
    std::vector<uint8_t> image;
};

std::vector<uint32_t> run(bool nsa, uint32_t levels, uint32_t wave, const LaneInputs& in,
                          const cases::Geometry& g = cases::kAllTail64R32) {
    static std::vector<std::unique_ptr<Allocation>> allocations;
    auto allocation = std::make_unique<Allocation>();
    auto& buffer = allocation->buffer;
    for (const auto* array : {&in.s0, &in.s1, &in.old_d})
        buffer.insert(buffer.end(), array->begin(), array->end());
    for (bool active : in.active) buffer.push_back(active ? 1u : 0u);
    buffer.insert(buffer.end(), in.s2.begin(), in.s2.end());
    allocation->image = cases::image_bytes(g);
    const LaneProgram p =
        cases::program(nsa, levels, wave, reinterpret_cast<uint64_t>(buffer.data()),
                       reinterpret_cast<uint64_t>(allocation->image.data()), g);
    const uint64_t address = lane_harness_address();
    ComputeItem item;
    item.spirv = recompile_compute(p.code.data(), p.code.size(), &p.table, p.config,
                                   {RecompileDiagnosticStage::Compute, address});
    if (item.spirv.empty()) {
        ADD_FAILURE() << last_terminal_reject_reason(address);
        return {};
    }
    item.user_sgprs = p.config.user_sgprs;
    item.resources = std::make_shared<ShaderResourceTable>(p.table);
    item.code_addr = address;
    item.dispatch_index = static_cast<uint32_t>(allocations.size() + 1);
    item.command_order = uint64_t{item.dispatch_index} * 10;
    item.launch.threads_x = item.launch.local_x = cases::kLanes;
    item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    if (!prosper::frontend::execute_live_compute_items({item})) {
        ADD_FAILURE() << "dynamic mip dispatch failed";
        return {};
    }
    std::vector<uint32_t> result(buffer.begin(), buffer.begin() + cases::kLanes);
    allocations.push_back(std::move(allocation));
    return result;
}

TEST(IrImageMipClampExecution, PerLaneUnsignedSelectorsAndPartialExec) {
    const LaneInputs in = cases::inputs();
    for (uint32_t wave : {64u, 32u})
        for (uint32_t levels : {3u, 7u})
            for (bool nsa : {false, true}) {
                SCOPED_TRACE(testing::Message()
                             << "wave " << wave << " levels " << levels << " nsa " << nsa);
                const auto out = run(nsa, levels, wave, in);
                ASSERT_EQ(out.size(), cases::kLanes);
                for (uint32_t lane = 0; lane < cases::kLanes; ++lane)
                    EXPECT_EQ(out[lane], cases::expected(in, lane, levels)) << "lane " << lane;
            }
}

// Explicit-level sampling in compute. Every texel of the 64x64 Float32 chain names its own place, so
// a result says which level and which texel it read. Seven levels, 64 texels wide down to one.
struct LevelSample {
    float u, v, lod;
};
constexpr LevelSample kLevelSamples[] = {
    {0.5f, 0.5f, 0.0f},  {0.3f, 0.7f, 1.0f},  {0.3f, 0.7f, 1.4f},   {0.3f, 0.7f, 1.6f},
    {0.0f, 1.0f, 2.0f},  {1.0f, 0.0f, 3.0f},  {0.9f, 0.1f, 4.0f},   {0.5f, 0.5f, 6.0f},
    {0.5f, 0.5f, 40.0f}, {0.5f, 0.5f, -3.0f}, {0.26f, 0.76f, 5.0f}, {1.3f, -0.2f, 2.0f},
};
cases::Geometry level_geometry(uint32_t opcode, uint32_t result) {
    cases::Geometry g = cases::kAllTail64R32;
    g.format = DataFormat::Float32;
    g.coordinates = true;
    // v[1..] = op [v2, v3, v5], T# s[16:23], S# s[24:27], DMASK=R; then v1 = v[1 + result].
    g.op = {0xf000010au | opcode << 18, 0x00c40102u, 0x00000503u, vop1(1u, 1u, 257u + result)};
    return g;
}
LaneInputs level_inputs() {
    LaneInputs in = lane_inputs(0x1a730001u);
    in.s2.resize(cases::kLanes);
    for (uint32_t lane = 0; lane < cases::kLanes; ++lane) {
        const LevelSample& s = kLevelSamples[lane % std::size(kLevelSamples)];
        in.s0[lane] = std::bit_cast<uint32_t>(s.u);
        in.s1[lane] = std::bit_cast<uint32_t>(s.v);
        in.s2[lane] = std::bit_cast<uint32_t>(s.lod);
        in.active[lane] = true;
    }
    return in;
}
// The hardware's rule, worked on the host: the nearest level after bias and clamp, then the 2x2
// footprint around the coordinate, each texel put through the address mode on its own.
float gathered(const LevelSample& s, const cases::Geometry& g, uint32_t result) {
    const float lod = std::min(std::max(s.lod + g.lod_bias, g.min_lod), g.max_lod);
    const int level = static_cast<int>(std::min(std::floor(lod + 0.5f), 6.0f));
    const int width = 64 >> level;
    constexpr int dx[] = {0, 1, 1, 0}, dy[] = {1, 1, 0, 0};
    const auto place = [&](float at, int step) {
        const int texel =
            static_cast<int>(std::floor(at * static_cast<float>(width) - 0.5f)) + step;
        return g.address_mode == 0 ? ((texel % width) + width) % width
                                   : std::clamp(texel, 0, width - 1);
    };
    return static_cast<float>(place(s.u, dx[result]) + 64 * place(s.v, dy[result]) + 4096 * level);
}

TEST(IrImageMipClampExecution, GatherAtALevelReadsThatLevelsFourTexels) {
    const LaneInputs in = level_inputs();
    for (uint32_t variant = 0; variant < 4; ++variant)
        for (uint32_t result = 0; result < 4; ++result) {
            SCOPED_TRACE(testing::Message() << "variant " << variant << " result " << result);
            cases::Geometry g = level_geometry(0x44, result);
            if (variant == 1) g.address_mode = 0;
            if (variant == 2) g.lod_bias = 1.0f;
            if (variant == 3) g.min_lod = 1.0f, g.max_lod = 3.0f;
            const auto out = run(true, 7, 64, in, g);
            ASSERT_EQ(out.size(), cases::kLanes);
            for (uint32_t lane = 0; lane < std::size(kLevelSamples); ++lane)
                EXPECT_EQ(std::bit_cast<float>(out[lane]), gathered(kLevelSamples[lane], g, result))
                    << "sample " << lane;
        }
}

// The array form has the layer before the level (Dawnwalker's shadow-map pyramids).
TEST(IrImageMipClampExecution, GatherAtALevelOfAnArrayReadsTheNamedLayer) {
    const LaneInputs in = level_inputs();
    for (uint32_t layer = 0; layer < 3; ++layer)
        for (uint32_t result = 0; result < 4; ++result) {
            SCOPED_TRACE(testing::Message() << "layer " << layer << " result " << result);
            cases::Geometry g = level_geometry(0x44, result);
            g.layers = 3;
            constexpr uint32_t kReal[] = {128u, 242u, 244u};   // 0.0, 1.0, 2.0
            g.op = {vop1(1u, 4u, kReal[layer]), 0xf000012au | 0x44u << 18, 0x00c40102u, 0x00050403u,
                    vop1(1u, 1u, 257u + result)};
            const auto out = run(true, 7, 64, in, g);
            ASSERT_EQ(out.size(), cases::kLanes);
            for (uint32_t lane = 0; lane < std::size(kLevelSamples); ++lane)
                EXPECT_EQ(std::bit_cast<float>(out[lane]),
                          gathered(kLevelSamples[lane], g, result) +
                              cases::kLayerStep * static_cast<float>(layer))
                    << "sample " << lane;
        }
}

// IMAGE_SAMPLE_L_O counts its offset in texels of the level it reads, not of the first one.
TEST(IrImageMipClampExecution, SampleAtALevelMovesByThatLevelsTexels) {
    constexpr int kRight = 3, kUp = -2;
    const LaneInputs in = level_inputs();
    for (uint32_t variant = 0; variant < 3; ++variant) {
        SCOPED_TRACE(testing::Message() << "variant " << variant);
        cases::Geometry g = level_geometry(0x34, 0);
        // v6 = the packed offset; v1 = op [v6, v2, v3, v5].
        g.op = {vop1(1u, 6u, 255u), 0x3e03u, 0xf0d0010au, 0x00c40106u, 0x00050302u};
        if (variant == 1) g.lod_bias = 1.0f;
        if (variant == 2) g.min_lod = 1.0f, g.max_lod = 3.0f;
        const auto out = run(true, 7, 64, in, g);
        ASSERT_EQ(out.size(), cases::kLanes);
        for (uint32_t lane = 0; lane < std::size(kLevelSamples); ++lane) {
            const LevelSample& s = kLevelSamples[lane];
            const float lod = std::min(std::max(s.lod + g.lod_bias, g.min_lod), g.max_lod);
            const int level = static_cast<int>(std::min(std::floor(lod + 0.5f), 6.0f));
            const int width = 64 >> level;
            // Linear filtering: the two texels around the point, moved and then clamped one by one.
            const auto place = [&](float at, int moved) {
                const float point = at * static_cast<float>(width) - 0.5f;
                const int first = static_cast<int>(std::floor(point)) + moved;
                const float share = point - std::floor(point);
                const auto texel = [&](int t) {
                    return static_cast<float>(std::clamp(t, 0, width - 1));
                };
                return (1.0f - share) * texel(first) + share * texel(first + 1);
            };
            EXPECT_NEAR(std::bit_cast<float>(out[lane]),
                        place(s.u, kRight) + 64.0f * place(s.v, kUp) +
                            4096.0f * static_cast<float>(level),
                        0.3f)   // the sampler weighs with 8 bits
                << "sample " << lane;
        }
    }
}

// With a linear mip filter the sampler clamps the chosen level again: a limit between two levels
// would blend them, so that gather is refused. A limit on a whole level, or above the last declared
// one (UE's MAX_LOD 15.996), cannot blend.
TEST(IrImageMipClampExecution, GatherNeverBlendsTwoLevels) {
    const LaneInputs in = level_inputs();
    for (const auto& [min_lod, max_lod] : {std::pair{0.0f, 15.99609375f}, {1.0f, 3.0f}}) {
        SCOPED_TRACE(testing::Message() << min_lod << ".." << max_lod);
        cases::Geometry g = level_geometry(0x44, 0);
        g.mip_linear = true, g.min_lod = min_lod, g.max_lod = max_lod;
        const auto out = run(true, 7, 64, in, g);
        ASSERT_EQ(out.size(), cases::kLanes);
        for (uint32_t lane = 0; lane < std::size(kLevelSamples); ++lane)
            EXPECT_EQ(std::bit_cast<float>(out[lane]), gathered(kLevelSamples[lane], g, 0))
                << "sample " << lane;
    }
    for (const auto& [min_lod, max_lod] : {std::pair{0.0f, 2.6015625f}, {0.30078125f, 15.0f}}) {
        SCOPED_TRACE(testing::Message() << min_lod << ".." << max_lod);
        cases::Geometry g = level_geometry(0x44, 0);
        g.mip_linear = true, g.min_lod = min_lod, g.max_lod = max_lod;
        const LaneProgram p = cases::program(true, 7, 64, 0x10000, 0x20000, g);
        const uint64_t address = lane_harness_address();
        EXPECT_TRUE(recompile_compute(p.code.data(), p.code.size(), &p.table, p.config,
                                      {RecompileDiagnosticStage::Compute, address})
                        .empty());
        EXPECT_NE(last_terminal_reject_reason(address).find("gather-level-between-sampler-limits"),
                  std::string::npos)
            << last_terminal_reject_reason(address);
    }
}

// IMAGE_SAMPLE_LZ asks for level zero, and the sampler still adds its bias and applies its minimum.
// Measured 2026-12-23 on a Radeon 8060S (RDNA 3.5): RADV compiles this module to image_sample_lz
// itself, so the values below are what that instruction returns. No RDNA 2 card has been asked.
TEST(IrImageMipClampExecution, SampleAtLevelZeroKeepsTheSamplersBiasAndMinimum) {
    LaneInputs in = level_inputs();
    std::ranges::fill(in.s0, std::bit_cast<uint32_t>(0.0f));
    std::ranges::fill(in.s1, std::bit_cast<uint32_t>(0.0f));
    for (const auto& [bias, min_lod, level] :
         {std::tuple{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 1.0f}, {0.0f, 2.0f, 2.0f}}) {
        cases::Geometry g = level_geometry(0x27, 0);
        g.lod_bias = bias, g.min_lod = min_lod;
        const auto out = run(true, 7, 64, in, g);
        ASSERT_EQ(out.size(), cases::kLanes);
        EXPECT_EQ(std::bit_cast<float>(out[0]), 4096.0f * level) << bias << ' ' << min_lod;
    }
}

// IMAGE_SAMPLE_L reached the same view with a sampler whose LOD clamp was left at zero, so every
// level read the base one.
TEST(IrImageMipClampExecution, SampleAtALevelReadsThatLevel) {
    LaneInputs in = level_inputs();
    for (uint32_t lane = 0; lane < cases::kLanes; ++lane) {
        in.s0[lane] = in.s1[lane] = std::bit_cast<uint32_t>(0.0f);   // texel (0,0) of every level
        in.s2[lane] = std::bit_cast<uint32_t>(static_cast<float>(lane % 8));
    }
    const auto out = run(true, 7, 64, in, level_geometry(0x24, 0));
    ASSERT_EQ(out.size(), cases::kLanes);
    for (uint32_t lane = 0; lane < cases::kLanes; ++lane)
        EXPECT_EQ(std::bit_cast<float>(out[lane]),
                  static_cast<float>(4096 * std::min(lane % 8, 6u)))
            << "lane " << lane;
}

// Independent geometry control: the same selectors, bytes per texel and expectations, with a
// 256x256 level zero that is outside the shared tail.
TEST(IrImageMipClampExecution, NonTailBaseControl) {
    const LaneInputs in = cases::inputs();
    for (uint32_t wave : {64u, 32u})
        for (uint32_t levels : {3u, 7u})
            for (bool nsa : {false, true}) {
                SCOPED_TRACE(testing::Message()
                             << "wave " << wave << " levels " << levels << " nsa " << nsa);
                const auto out = run(nsa, levels, wave, in, cases::kNonTail256R32);
                ASSERT_EQ(out.size(), cases::kLanes);
                for (uint32_t lane = 0; lane < cases::kLanes; ++lane)
                    EXPECT_EQ(out[lane], cases::expected(in, lane, levels)) << "lane " << lane;
            }
}

// #5429: two more all-tail chains, so the tail path is not proven on one element size and one
// extent. A 64x64 R16 chain (two-byte elements, a different in-tail origin for every level) and a
// 32x32 R32 chain that stops at level 5 (six declared levels, so the last level differs too).
TEST(IrImageMipClampExecution, AllTailChainsAcrossElementSizeAndExtent) {
    const LaneInputs in = cases::inputs();
    const struct {
        const char* name;
        cases::Geometry g;
        uint32_t levels[2];
    } shapes[] = {{"64x64 r16", cases::kAllTail64R16, {3u, 7u}},
                  {"32x32 r32", cases::kAllTail32R32, {3u, 6u}}};
    for (const auto& shape : shapes)
        for (uint32_t wave : {64u, 32u})
            for (uint32_t levels : shape.levels)
                for (bool nsa : {false, true}) {
                    SCOPED_TRACE(testing::Message() << shape.name << " wave " << wave << " levels "
                                                    << levels << " nsa " << nsa);
                    const auto out = run(nsa, levels, wave, in, shape.g);
                    ASSERT_EQ(out.size(), cases::kLanes);
                    for (uint32_t lane = 0; lane < cases::kLanes; ++lane)
                        EXPECT_EQ(out[lane], cases::expected(in, lane, levels)) << "lane " << lane;
                }
}

// #5429's root cause, pinned without a GPU: a tail-packed selected level keeps `gpu_addr` at the
// allocation base and carries its in-block byte origin separately. The origin is hand-derived:
// level zero is the FIRST tail level of a 64 KiB chain, i.e. tail slot m = 16 - 4 - 1 = 11, whose
// byte origin is 16 << 11 = 0x8000 for every element size. A fixture that added that origin to
// the base had the backend apply it twice and read foreign texels.
TEST(IrImageMipClampCases, TailBasePlacementFollowsTheDescriptorContract) {
    constexpr uint64_t kBase = 0x4000000000ull;
    for (const cases::Geometry& g :
         {cases::kAllTail64R32, cases::kAllTail64R16, cases::kAllTail32R32}) {
        SCOPED_TRACE(testing::Message() << g.width << "x" << g.width << " bpe " << g.texel_bytes);
        const ShaderResource t = cases::texture(g.max_mip + 1u, kBase, g);
        EXPECT_TRUE(t.in_mip_tail);
        EXPECT_EQ(t.gpu_addr, kBase);
        EXPECT_EQ(t.mip_tail_offset, 0x8000u);
        EXPECT_EQ(t.mip_tail_bytes, 0x10000u);
    }
    // The non-tail control is shifted onto its own disjoint level-zero range instead.
    const ShaderResource control = cases::texture(7u, kBase, cases::kNonTail256R32);
    EXPECT_FALSE(control.in_mip_tail);
    EXPECT_EQ(control.gpu_addr,
              kBase +
                  tiled_mip_level_layout(256, 256, 4, cases::kTile, cases::kMaxMip, 0).byte_offset);
    EXPECT_GT(control.gpu_addr, kBase);
}

TEST(IrImageMipClampExecution, EmptyExecPreservesEveryOldWord) {
    const LaneInputs in = cases::inputs(true);
    for (uint32_t wave : {64u, 32u})
        for (bool nsa : {false, true}) EXPECT_EQ(run(nsa, 7u, wave, in), in.old_d);
}

TEST(IrImageMipClampAdmission, MissingMaterializationStillRefuses) {
    for (uint32_t wave : {64u, 32u})
        for (bool nsa : {false, true}) {
            auto p = cases::program(nsa, 7u, wave);
            EXPECT_EQ(shader_resource_compute_mip_chain_levels(p.table.resources[1]), 7u);
            ASSERT_FALSE(
                recompile_compute(p.code.data(), p.code.size(), &p.table, p.config).empty());
            p.table.resources[1].mip_chain_bytes_per_block = 0;
            // The planner falls back to one materialized base level, never zero.
            EXPECT_EQ(shader_resource_compute_mip_chain_levels(p.table.resources[1]), 1u);
            EXPECT_TRUE(
                recompile_compute(p.code.data(), p.code.size(), &p.table, p.config).empty());
        }
}

TEST(IrImageMipClampCases, TiledLevelsContainIndependentExpectedTexels) {
    for (const cases::Geometry& g : {cases::kAllTail64R32, cases::kAllTail64R16,
                                     cases::kAllTail32R32, cases::kNonTail256R32}) {
        const auto bytes = cases::image_bytes(g);
        const uint32_t bpe = g.texel_bytes;
        for (uint32_t level = 0; level <= g.max_mip; ++level) {
            const auto layout =
                tiled_mip_level_layout(g.width, g.width, bpe, cases::kTile, g.max_mip, level);
            ASSERT_TRUE(layout.supported);
            // Every geometry but the control is tail-packed from level zero.
            if (g.width != 256u)
                EXPECT_TRUE(layout.in_tail) << "level " << level;
            else if (level == 0u)
                EXPECT_FALSE(layout.in_tail);
            const uint32_t width = g.width >> level;
            const size_t texels = size_t{width} * width;
            std::vector<uint8_t> linear(texels * bpe, 0);
            if (layout.in_tail)
                detile_surface_level(linear.data(), bytes.data(), bytes.size(), width, width,
                                     cases::kTile, bpe, layout.tail_x, layout.tail_y);
            else
                detile_surface(linear.data(), bytes.data() + layout.byte_offset, width, width,
                               cases::kTile, 0, bpe);
            for (size_t t = 0; t < texels; ++t) {
                uint32_t value = 0;
                std::memcpy(&value, linear.data() + t * bpe, bpe);
                ASSERT_EQ(value, 0x7100u + level)
                    << g.width << "x" << g.width << " bpe " << bpe << " level " << level
                    << " texel " << t << " tail " << layout.in_tail;
            }
        }
    }
}

TEST(IrImageMipClampWitness, ExportsReplayablePrograms) {
    namespace fs = std::filesystem;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): this process never mutates its launch environment.
    const bool configured = std::getenv("PROSPER_IR_WITNESS_DIR") != nullptr;
    const fs::path root = compare_witness_root("ir_image_mip_clamp_witness");
    if (!configured) fs::remove_all(root);
    ASSERT_FALSE(fs::exists(root));
    const fs::path dump = compare_witness_dump("ir_image_mip_clamp_witness");
    ASSERT_TRUE(fs::create_directories(dump));
    size_t count = 0;
    for (uint32_t wave : {64u, 32u})
        for (uint32_t levels : {3u, 7u})
            for (bool nsa : {false, true}) {
                write_compare_witness_program(dump, 0x1a73000000ull + count * 0x100u, count,
                                              cases::program(nsa, levels, wave));
                ++count;
            }
    EXPECT_EQ(count, 8u);
}
}   // namespace
