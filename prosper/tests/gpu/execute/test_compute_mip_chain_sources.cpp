// Compute reads every level of a half-float mip chain, wherever the level lives: in guest memory or
// in a render target. Before, R16F, RG16F and RGBA16F uploaded only the base level, so every depth
// pyramid and bloom chain read the wrong level without an error.
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/recompiler/ir/image_mip_clamp_cases.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "shared/live/live_compute.hpp"

#include <vulkan/vulkan.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::test::ir;
namespace cases = prosper::test::ir::image_mip_clamp;

namespace {
constexpr uint32_t kLevels = 7;
// Signed, and above one: the RGBA8 conversion would clamp nearly all of them.
constexpr float kLevelValues[kLevels] = {-2.5f, 3.0f, -0.75f, 40.0f, 0.5f, -16.0f, 7.0f};
constexpr float kHeldValue = 11.0f;   // in a render target
// The value of channel `c`, so that a wrong channel is seen as well.
constexpr float channel(float value, uint32_t c) {
    return value * static_cast<float>(1u << c);
}

uint16_t half(float value) {   // exact for the values above
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const int exponent = static_cast<int>((bits >> 23) & 0xff) - 127 + 15;
    return static_cast<uint16_t>(((bits >> 16) & 0x8000u) | static_cast<uint32_t>(exponent) << 10 |
                                 ((bits >> 13) & 0x3ff));
}

std::vector<uint8_t> texel(float value, uint32_t components) {
    std::vector<uint8_t> bytes(size_t{components} * 2);
    for (uint32_t c = 0; c < components; ++c) {
        const uint16_t word = half(channel(value, c));
        std::memcpy(bytes.data() + size_t{c} * 2, &word, 2);
    }
    return bytes;
}

enum class Read : uint8_t { Fetch, Sample, Gather, FetchBase, SampleZero };

cases::Geometry geometry(uint32_t components, uint32_t width, Read read, uint32_t c) {
    cases::Geometry g;
    g.width = width;
    g.texel_bytes = components * 2;
    g.format = DataFormat::Float16;
    g.components = components;
    for (const float value : kLevelValues) g.level_texels.push_back(texel(value, components));
    const uint32_t dmask = 1u << (8 + c);
    // v1 = op [v2, v3, v5] on T# s[16:23], S# s[24:27].
    const auto with_sampler = [&](uint32_t opcode) {
        return std::vector<uint32_t>{0xf000000au | dmask | opcode << 18, 0x00c40102u, 0x00000503u};
    };
    switch (read) {
        case Read::Fetch: g.op = {0xf004000au | dmask, 0x00040102u, 0x00000503u}; break;
        case Read::Sample: g.op = with_sampler(0x24); break;
        case Read::Gather: g.op = with_sampler(0x44); break;
        case Read::FetchBase: g.op = {0xf0000008u | dmask, 0x00040102u}; break;   // image_load
        case Read::SampleZero: g.op = {0xf0000008u | dmask | 0x27u << 18, 0x00c40102u}; break;
    }
    return g;
}

// Lane n names level n % 8; the chain ends at level 6.
LaneInputs level_inputs(Read read) {
    LaneInputs in = lane_inputs(0x1a730001u);
    in.s2.resize(cases::kLanes);
    for (uint32_t lane = 0; lane < cases::kLanes; ++lane) {
        in.s0[lane] = in.s1[lane] = 0;   // the first texel, as an integer and as a float
        in.s2[lane] =
            read == Read::Fetch ? lane % 8 : std::bit_cast<uint32_t>(static_cast<float>(lane % 8));
        in.active[lane] = true;
    }
    return in;
}

// A guest chain that stays at its address, so that one test can dispatch over it again.
struct Chain {
    cases::Geometry g;
    std::vector<uint8_t> image;
    explicit Chain(cases::Geometry geometry)
        : g(std::move(geometry)), image(cases::image_bytes(g)) {}

    uint64_t base() const { return reinterpret_cast<uint64_t>(image.data()); }
    ShaderResource texture() const { return cases::texture(kLevels, base(), g); }
    uint64_t level_address(uint32_t level) const {
        return base() + shader_resource_mip_chain_plan(texture()).levels[level].byte_offset;
    }
};

// The lanes' operands, followed by the levels; results replace the start of it.
std::vector<uint32_t>& chain_lanes(const LaneInputs& in) {
    static std::vector<std::unique_ptr<std::vector<uint32_t>>> buffers;
    auto buffer = std::make_unique<std::vector<uint32_t>>();
    for (const auto* array : {&in.s0, &in.s1, &in.old_d})
        buffer->insert(buffer->end(), array->begin(), array->end());
    buffer->insert(buffer->end(), cases::kLanes, 1u);
    buffer->insert(buffer->end(), in.s2.begin(), in.s2.end());
    buffers.push_back(std::move(buffer));
    return *buffers.back();
}

// Empty when the dispatch was refused.
std::vector<float> run(const LaneProgram& p, const std::vector<uint32_t>& buffer) {
    static uint32_t dispatches = 0;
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
    item.dispatch_index = ++dispatches;
    item.command_order = uint64_t{item.dispatch_index} * 10;
    item.launch.threads_x = item.launch.local_x = cases::kLanes;
    item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    if (!prosper::frontend::execute_live_compute_items({item})) return {};
    std::vector<float> result(cases::kLanes);
    std::memcpy(result.data(), buffer.data(), result.size() * sizeof(float));
    return result;
}

std::vector<float> read_levels(const Chain& chain, Read read) {
    const auto& buffer = chain_lanes(level_inputs(read));
    return run(cases::program(true, kLevels, 64, reinterpret_cast<uint64_t>(buffer.data()),
                              chain.base(), chain.g),
               buffer);
}

// The same T# at s[16:23] and s[24:31]: an image_load through one, an image_load_mip through the
// other. Returns what the second reads.
std::vector<float> read_levels_beside_a_base_load(const Chain& chain, bool base_first) {
    const auto& buffer = chain_lanes(level_inputs(Read::Fetch));
    const uint32_t base = base_first ? 4u : 6u;
    cases::Geometry g = chain.g;
    g.op = {0xf0000108u, 0x00000602u | base << 16,   // v6 = load [v2, v3]
            0xf004010au, 0x00000102u | (10u - base) << 16, 0x00000503u,   // v1 = load_mip
            0xbf8c3f70u,   // s_waitcnt vmcnt(0)
            0x100c0c80u,   // v6 = 0 * v6
            0x06020d01u};   // v1 = v1 + v6
    LaneProgram p = cases::program(true, kLevels, 64, reinterpret_cast<uint64_t>(buffer.data()),
                                   chain.base(), g);
    ShaderResource again = p.table.resources.back();
    again.binding = 6;
    again.sgpr_base = 24;
    p.table.resources.push_back(again);
    return run(p, buffer);
}

// The renderer's targets, by address.
struct Held {
    uint32_t width = 0;
    LiveTargetPixelFormat format{};
    std::shared_ptr<const std::vector<uint8_t>> pixels;
    VkFormat guest_format = VK_FORMAT_UNDEFINED;
};
struct Renderer {
    std::map<uint64_t, Held> targets;
    uint32_t imports = 0;   // times compute asked for the image itself
    uint32_t reads = 0;

    Renderer() {
        set_live_target_query([this](uint64_t address) { return targets.contains(address); });
        set_live_target_reader([this](uint64_t address, LiveTargetSnapshot& snapshot) {
            const auto it = targets.find(address);
            if (it == targets.end()) return false;
            ++reads;
            snapshot.width = snapshot.height = it->second.width;
            snapshot.format = it->second.format;
            snapshot.pixels = it->second.pixels;
            snapshot.guest_format = static_cast<uint32_t>(it->second.guest_format);
            return true;
        });
        set_live_target_image_importer(
            [this](uint64_t, const LiveTargetImageRequest&, LiveTargetImageImport&) {
                ++imports;
                return false;
            },
            [](const auto&...) {});
    }
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;
    ~Renderer() {
        set_live_target_image_importer({}, {});
        set_live_target_reader({});
        set_live_target_query({});
    }

    void hold(uint64_t address, uint32_t width, LiveTargetPixelFormat format,
              const std::vector<uint8_t>& one, VkFormat guest_format = VK_FORMAT_UNDEFINED) {
        auto pixels = std::make_shared<std::vector<uint8_t>>();
        pixels->reserve(size_t{width} * width * one.size());
        for (size_t t = 0; t < size_t{width} * width; ++t)
            pixels->insert(pixels->end(), one.begin(), one.end());
        targets[address] = {width, format, std::move(pixels), guest_format};
    }
};

LiveTargetPixelFormat native(uint32_t components) {
    return components == 1   ? LiveTargetPixelFormat::R16Float
           : components == 2 ? LiveTargetPixelFormat::Rg16Float
                             : LiveTargetPixelFormat::Rgba16Float;
}

void expect_levels(const std::vector<float>& out, const std::vector<float>& levels, uint32_t c) {
    ASSERT_EQ(out.size(), cases::kLanes) << "the dispatch was refused";
    for (uint32_t lane = 0; lane < 8; ++lane)
        EXPECT_EQ(out[lane], channel(levels[std::min(lane, kLevels - 1)], c)) << "level " << lane;
}
std::vector<float> guest_levels() {
    return {std::begin(kLevelValues), std::end(kLevelValues)};
}

class HalfFloatChain : public testing::TestWithParam<uint32_t> {};
INSTANTIATE_TEST_SUITE_P(Components, HalfFloatChain, testing::Values(1u, 2u, 4u));
}   // namespace

TEST_P(HalfFloatChain, EveryLevelIsReadFromGuestMemory) {
    for (const uint32_t width :
         {64u, 256u})   // the whole chain in the packed tail, or only its end
        for (const Read read : {Read::Fetch, Read::Sample, Read::Gather})
            for (uint32_t c = 0; c < GetParam(); ++c) {
                SCOPED_TRACE(testing::Message() << "width " << width << " read "
                                                << static_cast<int>(read) << " channel " << c);
                const Chain chain(geometry(GetParam(), width, read, c));
                expect_levels(read_levels(chain, read), guest_levels(), c);
            }
}

TEST_P(HalfFloatChain, LevelZeroComesFromTheRendererAndTheRestFromGuestMemory) {
    Renderer renderer;
    const uint32_t c = GetParam() - 1;
    const Chain chain(geometry(GetParam(), 256, Read::Fetch, c));
    renderer.hold(chain.level_address(0), 256, native(GetParam()), texel(kHeldValue, GetParam()));
    auto levels = guest_levels();
    levels[0] = kHeldValue;
    expect_levels(read_levels(chain, Read::Fetch), levels, c);
    EXPECT_EQ(renderer.imports, 0u) << "the renderer's image has one level";
}

TEST_P(HalfFloatChain, ALowerLevelComesFromTheRendererEveryTime) {
    Renderer renderer;
    const Chain chain(geometry(GetParam(), 256, Read::Fetch, 0));
    for (const float value : {kHeldValue, 2.0f * kHeldValue}) {
        // Guest memory does not change between the two dispatches, only the renderer's pixels do.
        renderer.hold(chain.level_address(1), 128, native(GetParam()), texel(value, GetParam()));
        auto levels = guest_levels();
        levels[1] = value;
        expect_levels(read_levels(chain, Read::Fetch), levels, 0);
    }
}

TEST(ComputeMipChainSources, ATargetOfAnotherExtentIsNotTheLevel) {
    Renderer renderer;
    const Chain chain(geometry(2, 256, Read::Fetch, 0));
    renderer.hold(chain.level_address(1), 96, native(2), texel(kHeldValue, 2));
    expect_levels(read_levels(chain, Read::Fetch), guest_levels(), 0);
}

TEST(ComputeMipChainSources, AFetchedLevelInAnotherFormatIsRefusedAndASampledOneReported) {
    Renderer renderer;
    const Chain chain(geometry(2, 256, Read::Fetch, 0));
    renderer.hold(chain.level_address(1), 128, LiveTargetPixelFormat::Rgba8Unorm, {1, 2, 3, 4});
    testing::internal::CaptureStderr();
    EXPECT_TRUE(read_levels(chain, Read::Fetch).empty());
    EXPECT_NE(testing::internal::GetCapturedStderr().find(
                  "a level of the mip chain is a render target of another format"),
              std::string::npos);

    const Chain sampled(geometry(2, 256, Read::Sample, 0));
    renderer.hold(sampled.level_address(1), 128, LiveTargetPixelFormat::Rgba8Unorm, {1, 2, 3, 4});
    testing::internal::CaptureStderr();
    expect_levels(read_levels(sampled, Read::Sample), guest_levels(), 0);
    EXPECT_NE(
        testing::internal::GetCapturedStderr().find("it is a render target this view cannot read"),
        std::string::npos);
}

// Most programs that bind a chain never name a level. They must keep the renderer's own image.
TEST(ComputeMipChainSources, AModuleThatReadsOnlyTheBaseLevelKeepsTheRenderersImage) {
    for (const uint32_t components : {1u, 2u, 4u}) {
        Renderer renderer;
        const Chain chain(geometry(components, 256, Read::FetchBase, 0));
        renderer.hold(chain.level_address(0), 256, native(components),
                      texel(kHeldValue, components));
        // A level it cannot read does not matter either.
        renderer.hold(chain.level_address(1), 128, LiveTargetPixelFormat::Rgba32Float,
                      std::vector<uint8_t>(16));
        testing::internal::CaptureStderr();
        const auto out = read_levels(chain, Read::FetchBase);
        const std::string log = testing::internal::GetCapturedStderr();
        expect_levels(out, std::vector<float>(kLevels, kHeldValue), 0);
        EXPECT_EQ(renderer.imports, 1u);
        EXPECT_EQ(log.find("[compute-mip-chain]"), std::string::npos) << log;
    }
}

TEST(ComputeMipChainSources, ASampledLevelOfTheRenderersImageIsReported) {
    for (const Read read : {Read::Sample, Read::Gather}) {
        Renderer renderer;
        const Chain chain(geometry(1, 256, read, 0));
        renderer.hold(chain.level_address(0), 256, native(1), texel(kHeldValue, 1));
        testing::internal::CaptureStderr();
        const auto out = read_levels(chain, read);
        const std::string log = testing::internal::GetCapturedStderr();
        expect_levels(out, std::vector<float>(kLevels, kHeldValue), 0);
        EXPECT_NE(log.find("[compute-mip-chain] base level only: program=0x"), std::string::npos)
            << log;
    }
}

// Two bindings of one T# share an image, whichever comes first.
TEST(ComputeMipChainSources, ABaseLoadBesideALevelFetchDoesNotShortenTheChain) {
    for (const bool base_first : {true, false})
        for (const int held : {-1, 0, 1}) {
            SCOPED_TRACE(testing::Message() << "base first " << base_first << " held " << held);
            Renderer renderer;
            const Chain chain(geometry(1, 256, Read::Fetch, 0));
            auto levels = guest_levels();
            if (held >= 0) {
                const auto level = static_cast<uint32_t>(held);
                renderer.hold(chain.level_address(level), 256u >> level, native(1),
                              texel(kHeldValue, 1));
                levels[level] = kHeldValue;
            }
            expect_levels(read_levels_beside_a_base_load(chain, base_first), levels, 0);
        }
}

TEST(ComputeMipChainSources, AFetchedChainIsRefusedWhenItsLevelZeroHasAnotherFormat) {
    Renderer renderer;
    const Chain chain(geometry(1, 256, Read::Fetch, 0));
    renderer.hold(chain.level_address(0), 256, LiveTargetPixelFormat::Rgba8Unorm, {1, 2, 3, 4});
    EXPECT_TRUE(read_levels(chain, Read::Fetch).empty());
}

TEST(ComputeMipChainSources, ABaseLoadOfAGuestChainBuildsNoOtherLevel) {
    Renderer renderer;
    const Chain chain(geometry(1, 256, Read::FetchBase, 0));
    renderer.hold(chain.level_address(1), 128, LiveTargetPixelFormat::Rgba32Float,
                  std::vector<uint8_t>(16));
    expect_levels(read_levels(chain, Read::FetchBase), std::vector<float>(kLevels, kLevelValues[0]),
                  0);
    EXPECT_EQ(renderer.reads, 0u);
}

// The sampler raises an explicit level zero too.
TEST(ComputeMipChainSources, ALevelZeroSampleReadsTheLowestLevelTheSamplerAllows) {
    for (const bool bias : {false, true}) {
        SCOPED_TRACE(bias);
        cases::Geometry g = geometry(1, 256, Read::SampleZero, 0);
        (bias ? g.lod_bias : g.min_lod) = 2.0f;
        expect_levels(read_levels(Chain(g), Read::SampleZero),
                      std::vector<float>(kLevels, kLevelValues[2]), 0);
    }
}

// The levels of the packed tail have one address, so the renderer keeps only the last one drawn.
TEST(ComputeMipChainSources, ARenderedLevelOfTheTailMakesTheOthersSuspect) {
    Renderer renderer;
    const Chain chain(geometry(1, 64, Read::Fetch, 0));
    ASSERT_EQ(chain.level_address(1), chain.level_address(2));
    renderer.hold(chain.level_address(2), 16, native(1), texel(kHeldValue, 1));
    testing::internal::CaptureStderr();
    const auto out = read_levels(chain, Read::Fetch);
    const std::string log = testing::internal::GetCapturedStderr();
    auto levels = guest_levels();
    levels[2] = kHeldValue;
    expect_levels(out, levels, 0);
    EXPECT_NE(log.find("the renderer holds another level of the packed tail"), std::string::npos)
        << log;
}

// Formats and layouts whose chain is not built at all.
TEST(ComputeMipChainSources, ASampledLevelOfAChainThatIsNotBuiltIsReported) {
    cases::Geometry g = geometry(1, 256, Read::Sample, 0);
    g.format = DataFormat::Unorm8;
    g.texel_bytes = 1;
    g.level_texels.clear();
    for (uint32_t level = 0; level < kLevels; ++level)
        g.level_texels.push_back({static_cast<uint8_t>(51 * level)});
    testing::internal::CaptureStderr();
    EXPECT_FALSE(read_levels(Chain(g), Read::Sample).empty());
    const std::string log = testing::internal::GetCapturedStderr();
    EXPECT_NE(log.find("[compute-mip-chain] base level only: program=0x"), std::string::npos)
        << log;
}

// A replay reads the levels from the renderer as well, so the capture has to hold them.
TEST(ComputeMipChainSources, ACaptureHoldsTheRenderedLevelsOfAChain) {
    const Chain chain(geometry(1, 256, Read::Fetch, 0));
    ComputeItem item;
    ShaderResourceTable table;
    table.resources.push_back(chain.texture());
    item.resources = std::make_shared<ShaderResourceTable>(table);
    GpuCaptureFile file;
    std::string error;
    const uint64_t rendered = chain.level_address(1);
    ASSERT_TRUE(capture_submit_items(
        {}, {item}, {}, GpuCaptureMetadata{},
        [](uint64_t address, uint8_t* out, size_t bytes) {
            // NOLINTNEXTLINE(performance-no-int-to-ptr): guest addresses are host addresses.
            std::memcpy(out, reinterpret_cast<const void*>(static_cast<uintptr_t>(address)), bytes);
            return bytes;
        },
        file, error,
        [&](uint64_t address, GpuCaptureRttSeed& seed) {
            if (address != rendered) return false;
            seed.guest_addr = address;
            seed.width = seed.height = 128;
            seed.format = GpuCaptureColorFormat::R16Float;
            seed.rgba.assign(size_t{128} * 128 * 2, 0x3a);
            return true;
        }))
        << error;
    ASSERT_EQ(file.rtt_seeds.size(), 1u);
    EXPECT_EQ(file.rtt_seeds[0].guest_addr, rendered);
}

// The one-word formats are uploaded as the guest's own texels too, so they have the same chain.
namespace {
struct PackedChain {
    const char* name;
    DataFormat format;
    uint32_t components;
    uint32_t (*word)(uint32_t level);   // red alone, in the low bits of all three formats
    float (*red)(uint32_t level);
};
const PackedChain kPackedChains[] = {
    // Five exponent bits above six of mantissa: 0.25, 0.5, 1, 2, ...
    {"R11G11B10F", DataFormat::Float10_11_11, 3, [](uint32_t level) { return (13 + level) << 6; },
     [](uint32_t level) { return 0.25f * static_cast<float>(1u << level); }},
    {"RGB10A2", DataFormat::Unorm2_10_10_10, 4, [](uint32_t level) { return 100 * (level + 1); },
     [](uint32_t level) { return static_cast<float>(100 * (level + 1)) / 1023.0f; }},
    {"RGB10A2 UINT", DataFormat::Uint2_10_10_10, 4,
     [](uint32_t level) { return 100 * (level + 1); },
     [](uint32_t level) { return std::bit_cast<float>(100 * (level + 1)); }},
};

cases::Geometry packed_geometry(const PackedChain& packed, Read read) {
    cases::Geometry g = geometry(packed.components, 256, read, 0);
    g.format = packed.format;
    g.texel_bytes = 4;
    g.level_texels.clear();
    for (uint32_t level = 0; level < kLevels; ++level) {
        const uint32_t word = packed.word(level);
        g.level_texels.emplace_back(4);
        std::memcpy(g.level_texels.back().data(), &word, 4);
    }
    return g;
}
}   // namespace

TEST(ComputeMipChainSources, EveryLevelOfAPackedChainIsRead) {
    for (const PackedChain& packed : kPackedChains)
        for (const Read read : {Read::Fetch, Read::Sample}) {
            if (read == Read::Sample && packed.format == DataFormat::Uint2_10_10_10) continue;
            SCOPED_TRACE(testing::Message() << packed.name << " read " << static_cast<int>(read));
            const auto out = read_levels(Chain(packed_geometry(packed, read)), read);
            ASSERT_EQ(out.size(), cases::kLanes);
            for (uint32_t lane = 0; lane < 8; ++lane)
                EXPECT_EQ(std::bit_cast<uint32_t>(out[lane]),
                          std::bit_cast<uint32_t>(packed.red(std::min(lane, kLevels - 1))))
                    << "level " << lane;
        }
}

TEST(ComputeMipChainSources, APackedLevelIsConvertedFromWhatTheRendererHolds) {
    Renderer renderer;
    const Chain color(packed_geometry(kPackedChains[0], Read::Fetch));
    renderer.hold(color.level_address(0), 256, LiveTargetPixelFormat::R11G11B10Float,
                  {0x00, 0x04, 0, 0});   // 16 << 6: two
    renderer.hold(color.level_address(1), 128, LiveTargetPixelFormat::Rgba16Float,
                  texel(kHeldValue, 4));
    auto out = read_levels(color, Read::Fetch);
    ASSERT_EQ(out.size(), cases::kLanes);
    EXPECT_EQ(out[0], 2.0f);
    EXPECT_EQ(out[1], kHeldValue);
    EXPECT_EQ(out[2], 1.0f);

    // The renderer keeps 2_10_10_10 UNORM as RGBA8: 51/255 is 205/1023 to ten bits.
    const Chain normal(packed_geometry(kPackedChains[1], Read::Fetch));
    renderer.hold(normal.level_address(1), 128, LiveTargetPixelFormat::Rgba8Unorm,
                  {51, 102, 153, 255}, VK_FORMAT_A2B10G10R10_UNORM_PACK32);
    out = read_levels(normal, Read::Fetch);
    ASSERT_EQ(out.size(), cases::kLanes);
    EXPECT_EQ(out[0], 100.0f / 1023.0f);
    EXPECT_EQ(out[1], 205.0f / 1023.0f);
    EXPECT_EQ(out[2], 300.0f / 1023.0f);
}
