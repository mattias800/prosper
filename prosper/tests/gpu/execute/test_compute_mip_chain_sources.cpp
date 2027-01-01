// Compute reads every level of a half-float mip chain, wherever the level lives: in guest memory or
// in a render target. Before, R16F, RG16F and RGBA16F uploaded only the base level, so every depth
// pyramid and bloom chain read the wrong level without an error.
#include "fixtures/deferred_result_mapping.hpp"
#include "fixtures/render_runner.h"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/recompiler/ir/image_mip_clamp_cases.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/mip_chain_plan.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "shared/live/live_compute.hpp"

#include <vulkan/vulkan.h>

#include <gtest/gtest.h>
#include <cmath>
#include <array>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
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
        const auto& where = shader_resource_mip_chain_plan(texture()).levels[level];
        return base() + where.byte_offset + where.tail_byte_offset;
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

// Stores `value` in one level of the chain.
ComputeItem store_level(const Chain& chain, uint32_t level, float value) {
    const uint32_t extent = chain.g.width >> level;
    ShaderResource r = cases::texture(level + 1, chain.base(), chain.g, level);
    r.cls = ResourceClass::StorageImage;
    r.sgpr_base = 8;
    std::vector<uint32_t> code{0x7e080300u};   // v4 = x
    for (uint32_t c = 0; c < 4; ++c)
        code.insert(code.end(),
                    {0x7e0002ffu + (c << 17), std::bit_cast<uint32_t>(channel(value, c))});
    // image_store v[0:3] at v[4:5], s[8:15], a row at a time
    for (uint32_t row = 0; row < extent; ++row)
        code.insert(code.end(), {0x7e0a02ffu, row, 0xf0200f08u, 0x00020004u});
    code.push_back(0xbf810000u);
    ComputeShaderConfig config;
    config.user_sgprs.resize(16);
    config.local_x = extent;
    config.local_y = config.local_z = 1;
    config.native_storage_format_support =
        native_storage_format_support_bit(r.format, r.num_components);
    ShaderResourceTable table;
    table.resources = {r};
    ComputeItem item;
    item.spirv = recompile_compute(code.data(), code.size(), &table, config);
    EXPECT_FALSE(item.spirv.empty());
    item.user_sgprs = config.user_sgprs;
    item.resources = std::make_shared<ShaderResourceTable>(table);
    item.code_addr = 0x30580000u;
    item.dispatch_index = 1000;
    item.command_order = 1;
    item.launch.threads_x = item.launch.local_x = extent;
    item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    return item;
}

// Empty when a dispatch was refused. `before` runs first, in the same submit.
std::vector<float> run(const LaneProgram& p, const std::vector<uint32_t>& buffer,
                       const std::optional<ComputeItem>& before = {}) {
    prosper::test::render_vk_ctx();   // as in the emulator, compute adopts the renderer's device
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
    std::vector<ComputeItem> items;
    if (before) items.push_back(*before);
    items.push_back(std::move(item));
    std::vector<SubmitOperation> operations;
    operations.reserve(items.size());
    for (const auto& each : items)
        operations.push_back(
            {SubmitOperationKind::Dispatch, each.dispatch_index, each.command_order});
    const auto done = execute_ordered_items(
        operations, {}, items,
        [](const std::vector<DrawItem>&, uint32_t, uint32_t) { return RenderedFrame{}; },
        [](const std::vector<ComputeItem>& batch) {
            return prosper::frontend::execute_live_compute_items(batch);
        },
        1, 1);
    if (!done.compute_executed) return {};
    std::vector<float> result(cases::kLanes);
    std::memcpy(result.data(), buffer.data(), result.size() * sizeof(float));
    return result;
}

std::vector<float> read_levels(const Chain& chain, Read read,
                               const std::optional<ComputeItem>& before = {}) {
    const auto& buffer = chain_lanes(level_inputs(read));
    return run(cases::program(true, kLevels, 64, reinterpret_cast<uint64_t>(buffer.data()),
                              chain.base(), chain.g),
               buffer, before);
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
        set_live_target_reader(
            [this](uint64_t address, LiveTargetSnapshot& snapshot, const LiveTargetWanted&) {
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

// One colour in an image on the device that compute shares with the renderer.
struct GpuTarget {
    const prosper::test::RenderVkCtx& ctx = prosper::test::render_vk_ctx();
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    uint32_t width;
    uint32_t pins = 0, imports = 0;
    LiveTargetPixelFormat format;
    VkFormat guest_format = VK_FORMAT_UNDEFINED;

    GpuTarget(uint32_t extent, uint32_t components) : width(extent), format(native(components)) {
        VkImageCreateInfo info{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                               .samples = VK_SAMPLE_COUNT_1_BIT};
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = components == 1   ? VK_FORMAT_R16_SFLOAT
                      : components == 2 ? VK_FORMAT_R16G16_SFLOAT
                                        : VK_FORMAT_R16G16B16A16_SFLOAT;
        info.extent = {width, width, 1};
        info.mipLevels = info.arrayLayers = 1;
        info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT;
        EXPECT_EQ(vkCreateImage(ctx.dev, &info, nullptr, &image), VK_SUCCESS);
        VkMemoryRequirements need{};
        vkGetImageMemoryRequirements(ctx.dev, image, &need);
        VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocate.allocationSize = need.size;
        allocate.memoryTypeIndex = static_cast<uint32_t>(std::countr_zero(need.memoryTypeBits));
        EXPECT_EQ(vkAllocateMemory(ctx.dev, &allocate, nullptr, &memory), VK_SUCCESS);
        EXPECT_EQ(vkBindImageMemory(ctx.dev, image, memory, 0), VK_SUCCESS);
        VkCommandPoolCreateInfo commands{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        commands.queueFamilyIndex = ctx.qfi;
        EXPECT_EQ(vkCreateCommandPool(ctx.dev, &commands, nullptr, &pool), VK_SUCCESS);
    }
    GpuTarget(const GpuTarget&) = delete;
    GpuTarget& operator=(const GpuTarget&) = delete;
    ~GpuTarget() {
        vkDeviceWaitIdle(ctx.dev);
        vkDestroyCommandPool(ctx.dev, pool, nullptr);
        vkDestroyImage(ctx.dev, image, nullptr);
        vkFreeMemory(ctx.dev, memory, nullptr);
    }

    // Leaves the image as a rendered one: readable by shaders.
    void fill(float value) {
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.commandPool = pool;
        allocate.commandBufferCount = 1;
        VkCommandBuffer command = VK_NULL_HANDLE;
        ASSERT_EQ(vkAllocateCommandBuffers(ctx.dev, &allocate, &command), VK_SUCCESS);
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(command, &begin);
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        const auto record = [&] {
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1,
                                 &barrier);
        };
        record();
        VkClearColorValue color{};
        for (uint32_t c = 0; c < 4; ++c) color.float32[c] = channel(value, c);
        vkCmdClearColorImage(command, image, barrier.newLayout, &color, 1,
                             &barrier.subresourceRange);
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.oldLayout = barrier.newLayout;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        record();
        vkEndCommandBuffer(command);
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        ASSERT_EQ(vkQueueSubmit(ctx.queue, 1, &submit, VK_NULL_HANDLE), VK_SUCCESS);
        vkQueueWaitIdle(ctx.queue);
    }

    // After `renderer`, whose own importer has nothing to give.
    void lend(uint64_t address) {
        set_live_target_image_importer(
            [this, address](uint64_t asked, const LiveTargetImageRequest&,
                            LiveTargetImageImport& result) {
                if (asked != address) return false;
                ++imports;
                ++pins;
                result.width = result.height = width;
                result.format = format;
                result.image = image;
                result.device = ctx.dev;
                result.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                result.transfer_src = true;
                result.guest_format = static_cast<uint32_t>(guest_format);
                return true;
            },
            [this, address](uint64_t released, void*) {
                EXPECT_EQ(released, address);
                --pins;
            });
    }
};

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
    EXPECT_EQ(renderer.reads, 1u) << "the renderer gave no image, so its pixels are read";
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

// The renderer's image goes into the chain without passing through the processor, in whichever level
// it is, and what the renderer or the guest changes afterwards arrives as well.
TEST_P(HalfFloatChain, ALevelIsCopiedFromTheRenderersImage) {
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    const prosper::test::GuestFaultHandler write_faults;
    for (const uint32_t level : {0u, 2u}) {
        for (const Read read : {Read::Fetch, Read::Sample}) {
            Renderer renderer;
            GpuTarget target(256 >> level, GetParam());
            Chain chain(geometry(GetParam(), 256, read, 0));
            // The pixels a reader would get are wrong on purpose.
            renderer.hold(chain.level_address(level), 256 >> level, native(GetParam()),
                          texel(-kHeldValue, GetParam()));
            target.lend(chain.level_address(level));
            auto levels = guest_levels();
            for (const float value : {kHeldValue, 2.0f * kHeldValue}) {
                target.fill(value);
                levels[level] = value;
                expect_levels(read_levels(chain, read), levels, 0);
            }
            cases::Geometry changed = chain.g;
            levels[1] = 5.0f;
            changed.level_texels[1] = texel(levels[1], GetParam());
            const auto bytes = cases::image_bytes(changed);
            std::copy(bytes.begin(), bytes.end(), chain.image.begin());
            expect_levels(read_levels(chain, read), levels, 0);
            EXPECT_GE(target.imports, 3u);
            EXPECT_EQ(target.pins, 0u) << "every image is given back";
            EXPECT_EQ(renderer.reads, 0u);
        }
    }
}

// A level that a dispatch stored is copied from the image it stored into.
TEST_P(HalfFloatChain, ALevelIsCopiedFromTheImageThatStoredIt) {
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    const prosper::test::GuestFaultHandler write_faults;
    const Chain chain(geometry(GetParam(), 1024, Read::Fetch, 0));
    auto levels = guest_levels();
    for (const float value : {kHeldValue, 2.0f * kHeldValue}) {
        testing::internal::CaptureStderr();
        const auto out = read_levels(chain, Read::Fetch, store_level(chain, 2, value));
        const std::string log = testing::internal::GetCapturedStderr();
        levels[2] = value;
        expect_levels(out, levels, 0);
        if (value == kHeldValue)   // reported once for an address
            EXPECT_NE(log.find("level by level: memory memory result memory"), std::string::npos)
                << log;
    }
}

// An image whose bits are not the guest's cannot be copied: its pixels are converted.
TEST_P(HalfFloatChain, AnImageThatHoldsOtherBitsIsNotCopied) {
    if (!prosper::test::render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
    Renderer renderer;
    GpuTarget target(256, GetParam());
    const Chain chain(geometry(GetParam(), 256, Read::Fetch, 0));
    renderer.hold(chain.level_address(0), 256, native(GetParam()), texel(kHeldValue, GetParam()));
    target.fill(2.0f * kHeldValue);
    target.format = LiveTargetPixelFormat::Rgba32Float;
    target.lend(chain.level_address(0));
    auto levels = guest_levels();
    levels[0] = kHeldValue;
    expect_levels(read_levels(chain, Read::Fetch), levels, 0);
    EXPECT_EQ(target.pins, 0u);
    EXPECT_EQ(renderer.reads, 1u);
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

// The levels of the packed tail share a block, but each is a render target of its own.
TEST(ComputeMipChainSources, LevelsOfThePackedTailAreRenderedApart) {
    Renderer renderer;
    const Chain chain(geometry(1, 64, Read::Fetch, 0));
    ASSERT_NE(chain.level_address(1), chain.level_address(2));
    renderer.hold(chain.level_address(1), 32, native(1), texel(kHeldValue, 1));
    renderer.hold(chain.level_address(2), 16, native(1), texel(kHeldValue + 1.0f, 1));
    auto levels = guest_levels();
    levels[1] = kHeldValue;
    levels[2] = kHeldValue + 1.0f;
    expect_levels(read_levels(chain, Read::Fetch), levels, 0);
}

// Formats and layouts whose chain is not built at all.
TEST(ComputeMipChainSources, ASampledLevelOfAChainThatIsNotBuiltIsReported) {
    cases::Geometry g = geometry(1, 256, Read::Sample, 0);
    g.format = DataFormat::Unorm8;
    g.texel_bytes = 1;
    g.level_texels.clear();
    for (uint32_t level = 0; level < kLevels; ++level)
        g.level_texels.push_back({static_cast<uint8_t>(200 - 40 * level)});
    g.srgb = true;   // one sRGB byte is converted to four, so it has no chain
    testing::internal::CaptureStderr();
    const std::vector<float> read = read_levels(Chain(g), Read::Sample);
    ASSERT_FALSE(read.empty());
    EXPECT_NEAR(read[0], 0.5776f, 0.005f) << "byte 200, decoded to linear light";
    const std::string log = testing::internal::GetCapturedStderr();
    EXPECT_NE(log.find("[compute-mip-chain] base level only: program=0x"), std::string::npos)
        << log;
}

TEST(ComputeMipChainSources, TwoSrgbBytesAreRead) {
    for (const uint32_t channel : {0u, 1u}) {
        cases::Geometry g = geometry(2, 256, Read::Sample, channel);
        g.format = DataFormat::Unorm8;
        g.texel_bytes = 2;
        g.level_texels.assign(kLevels, {200, 100});
        g.srgb = true;
        const std::vector<float> read = read_levels(Chain(g), Read::Sample);
        ASSERT_FALSE(read.empty());
        EXPECT_NEAR(read[0], channel ? 0.1274f : 0.5776f, 0.005f);
    }
}

// Dawnwalker's compute reads a 64x64 table of signed 16-bit values; its dispatch was skipped.
TEST(ComputeMipChainSources, SignedNormalizedValuesAreRead) {
    const auto first = [](const cases::Geometry& g) {
        const std::vector<float> read = read_levels(Chain(g), Read::Sample);
        return read.empty() ? std::nanf("") : read[0];
    };
    const std::array<float, 4> wide{-0.5f, 1.0f, -1.0f, 0.25f};
    for (uint32_t channel = 0; channel < 4; ++channel) {
        cases::Geometry g = geometry(4, 256, Read::Sample, channel);
        g.format = DataFormat::Snorm16;
        // -16384, 32767, -32768 and 8192: the smallest value reads as -1 too.
        g.level_texels.assign(kLevels, {0x00, 0xc0, 0xff, 0x7f, 0x00, 0x80, 0x00, 0x20});
        EXPECT_NEAR(first(g), wide[channel], 1e-4f) << "channel " << channel;
    }
    for (const uint32_t components : {1u, 2u}) {
        cases::Geometry g = geometry(components, 256, Read::Sample, components - 1);
        g.format = DataFormat::Snorm8;
        g.texel_bytes = components;
        g.level_texels.assign(kLevels, std::vector<uint8_t>(components, 0xc1));   // -63
        EXPECT_NEAR(first(g), -63.0f / 127.0f, 1e-4f) << components << " components";
    }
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

// The one-word formats and single bytes are uploaded as the guest's own texels too, so they have the
// same chain.
namespace {
struct PackedChain {
    const char* name;
    DataFormat format;
    uint32_t components;
    uint32_t (*word)(uint32_t level);   // red alone, in the low bits of every format
    float (*red)(uint32_t level);
    uint32_t bytes = 4;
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
    {"R8", DataFormat::Unorm8, 1, [](uint32_t level) { return 40 * level; },
     [](uint32_t level) { return static_cast<float>(40 * level) / 255.0f; }, 1},
};

cases::Geometry packed_geometry(const PackedChain& packed, Read read) {
    cases::Geometry g = geometry(packed.components, 256, read, 0);
    g.format = packed.format;
    g.texel_bytes = packed.bytes;
    g.level_texels.clear();
    for (uint32_t level = 0; level < kLevels; ++level) {
        const uint32_t word = packed.word(level);
        g.level_texels.emplace_back(packed.bytes);
        std::memcpy(g.level_texels.back().data(), &word, packed.bytes);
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

namespace {
constexpr uint32_t kArrayLayers = 5;

// `layers` chains, one after the other as a guest 2D array holds them.
struct ArrayOfChains {
    cases::Geometry g;
    size_t stride = 0;
    std::vector<uint8_t> bytes;

    explicit ArrayOfChains(cases::Geometry geometry) : g(std::move(geometry)) {
        g.coordinates = true;
        g.format = DataFormat::Float32;
        for (uint32_t layer = 0; layer < kArrayLayers; ++layer) {
            g.place_base = static_cast<float>(layer * 32768);
            const std::vector<uint8_t> one = cases::image_bytes(g);
            stride = one.size();
            bytes.insert(bytes.end(), one.begin(), one.end());
        }
        // v1 = image_load_mip [v2, v2, v3, v5], a 2D array
        g.op = {0xf004012au, 0x00040102u, 0x00050302u};
    }

    ShaderResource texture(uint32_t levels) const {
        const auto base = reinterpret_cast<uint64_t>(bytes.data());
        ShaderResource r = cases::texture(levels, base, g);
        r.layer_mip_offset_bytes = static_cast<uint32_t>(r.gpu_addr - base);
        r.gpu_addr = base;
        r.img_dim = 5;
        r.depth = kArrayLayers;
        r.layer_stride_bytes = static_cast<uint32_t>(stride);
        return r;
    }
};

// Lane n reads texel (n, n) of level n % 8 in layer n % 5, within the level's extent.
void expect_array_levels(const ArrayOfChains& array) {
    const uint32_t held = array.g.max_mip + 1;
    LaneInputs in = lane_inputs(0x1a730001u);
    in.s2.resize(cases::kLanes);
    for (uint32_t lane = 0; lane < cases::kLanes; ++lane) {
        in.s2[lane] = lane % 8;
        in.s0[lane] = lane % (array.g.width >> std::min(lane % 8, held - 1));
        in.s1[lane] = lane % kArrayLayers;
        in.active[lane] = true;
    }
    const auto& buffer = chain_lanes(in);
    const auto image = reinterpret_cast<uint64_t>(array.bytes.data());
    LaneProgram p = cases::program(true, array.g.max_mip + 1, 64,
                                   reinterpret_cast<uint64_t>(buffer.data()), image, array.g);
    p.table.resources.back() = array.texture(held);
    ASSERT_EQ(shader_resource_compute_mip_chain_levels(p.table.resources.back()), held);
    const auto out = run(p, buffer);
    ASSERT_EQ(out.size(), cases::kLanes);
    for (uint32_t lane = 0; lane < cases::kLanes; ++lane) {
        const uint32_t level = std::min(lane % 8, held - 1);
        const uint32_t place = lane % (array.g.width >> level);
        EXPECT_EQ(out[lane],
                  static_cast<float>(place * 65 + level * 4096 + (lane % kArrayLayers) * 32768))
            << "lane " << lane;
    }
}
}   // namespace

TEST(ComputeMipChainSources, EveryLevelOfEveryLayerIsRead) {
    for (const cases::Geometry& g :
         {cases::kAllTail64R32, cases::kAllTail32R32, cases::kNonTail256R32}) {
        SCOPED_TRACE(g.width);
        expect_array_levels(ArrayOfChains(g));
    }
}

TEST(ComputeMipChainSources, AnArrayWhoseLayersCannotHoldTheirChainsReadsOneLevel) {
    const ArrayOfChains array(cases::kNonTail256R32);
    ShaderResource r = array.texture(7);
    EXPECT_EQ(shader_resource_compute_mip_chain_levels(r), 7u);
    EXPECT_EQ(shader_resource_compute_mip_chain_plan(r).allocation_bytes, array.bytes.size());
    r.layer_stride_bytes /= 2;
    EXPECT_EQ(shader_resource_compute_mip_chain_levels(r), 1u);
    r = array.texture(7);
    r.layer_mip_offset_bytes += 256;
    EXPECT_EQ(shader_resource_compute_mip_chain_levels(r), 1u);
}
