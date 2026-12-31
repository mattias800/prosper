// A draw or a dispatch that picks its texture from a heap of T#s with a number only the GPU knows
// (gpu/resources/texture_heap.hpp): what it reads, and what it reads after the game changed the heap or
// a texture of it.
#include "fixtures/render_runner.h"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/texture_heap_use.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "host/image/exec_image.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/submit_renderer/texture_heap_binding.hpp"
#include "shared/live/submit_renderer/texture_heap_contents.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::test;
using prosper::frontend::submit_renderer::TextureHeapContents;

namespace {
constexpr uint32_t kSide = 8, kRecords = 100, kStride = 48, kInRecord = 16, kBinding = 4;
constexpr uint32_t kWidth = 64, kHeight = 64;
constexpr size_t kTextureBytes =
    size_t{kWidth} * kHeight * 4;   // rows of 256 bytes, as linear ones are
constexpr uint64_t kOutput = 0x8000;   // of a dispatch, behind the heap
constexpr uint64_t kTextures = 0x10000;

using Descriptor = std::array<uint32_t, 8>;
using Colour = std::array<uint8_t, 4>;
constexpr Colour kNothing{0, 0, 0, 0}, kRed{255, 0, 0, 255}, kGreen{0, 255, 0, 255},
    kBlue{0, 0, 255, 255}, kWhite{255, 255, 255, 255};

// The instruction's dimension, the T#'s type and the images of the texture.
struct Kind {
    uint32_t sample;
    uint32_t type;
    uint32_t layers;
};
// image_sample_c_lz v[0:3], v[0:2], s[16:23], s[8:11]: the reference, then the coordinates
constexpr Kind kCompare{0xf0bc0f08u, 9, 1};
constexpr Kind kLoadMip{0xf0041f08u, 9, 1};   // image_load_mip v[0:3], v[0:2], s[16:23]
constexpr Kind kPlane{0xf09c0f08u, 9, 1}, kPlanes{0xf09c0f28u, 13, 3}, kCube{0xf09c0f18u, 11, 6};

// NOLINTBEGIN(cppcoreguidelines-pro-type-reinterpret-cast): guest addresses are host addresses.
// Direct memory from the emulated kernel: the renderer reads nothing else.
uint8_t* guest_memory(size_t bytes) {
    static const bool ready = [] {
        prosper::register_builtin_hle();
        prosper::install_trap_handler();
        return true;
    }();
    (void)ready;
    const auto allocate = prosper::Hle::lookup(prosper::nid_hash("sceKernelAllocateDirectMemory"));
    const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapDirectMemory"));
    uint64_t guest = 0, physical = 0;
    if (!allocate || !map ||
        allocate(0, 0x200000000ull, bytes, 0x10000, 0, reinterpret_cast<uint64_t>(&physical)) ||
        map(reinterpret_cast<uint64_t>(&guest), bytes, 3, 0, physical, 0x10000))
        return nullptr;
    return reinterpret_cast<uint8_t*>(guest);
}
// NOLINTEND(cppcoreguidelines-pro-type-reinterpret-cast)

class TextureHeapDraws : public testing::Test {
protected:
    void SetUp() override {
        ASSERT_NE(memory_, nullptr);
        if (!render_vk_ctx().texture_heap) GTEST_SKIP() << "this device cannot index the images";
        contents_ = std::make_unique<TextureHeapContents>(*render_vk_ctx().texture_heap,
                                                          &backend_native_bc_sampled_supported);
        state_.topology = 3;
    }
    uint8_t* at(uint64_t offset) const { return memory_ + offset; }
    uint64_t address(uint64_t offset) const { return reinterpret_cast<uint64_t>(at(offset)); }

    // Texture `index`, every texel of layer `layer` in one colour.
    void paint(uint32_t index, Colour colour, uint32_t layer = 0) const {
        uint8_t* texels = at(kTextures + (uint64_t{index} * 8 + layer) * kTextureBytes);
        for (size_t texel = 0; texel < kTextureBytes; texel += 4)
            std::ranges::copy(colour, texels + texel);
    }
    Descriptor texture(uint32_t index, const Kind& kind, uint32_t format = 56) const {
        const uint64_t base = address(kTextures + uint64_t{index} * 8 * kTextureBytes) >> 8u;
        return {static_cast<uint32_t>(base),
                static_cast<uint32_t>(base >> 32u) | format << 20u | ((kWidth - 1u) & 3u) << 30u,
                (kWidth - 1u) >> 2u | (kHeight - 1u) << 14u,
                4u | 5u << 3u | 6u << 6u | 7u << 9u | kind.type << 28u,
                kind.layers - 1u,
                0u,
                0u,
                0u};
    }
    void put(uint32_t element, const Descriptor& words) const {
        std::memcpy(at(uint64_t{element} * kStride + kInRecord), words.data(), sizeof words);
    }

    // s14 = readfirstlane(element) * 48; s[16:23] = heap[s14 + 16]; v[0:3] = image_sample_lz(
    // (0.5, 0.5, layer), s[16:23], s[8:11]). The guest counts across a cube's face from 1.
    static std::vector<uint32_t> program(uint32_t element, const Kind& kind, float layer) {
        const auto across = kind.sample == kLoadMip.sample
                                ? 5u
                                : std::bit_cast<uint32_t>(kind.type == kCube.type ? 1.5f : 0.5f);
        return {0x7e0802ffu, element,
                0x7e1c0504u, 0x930eb00eu,
                0xf42c0400u, 0x1c000010u,
                0x7e0002ffu, across,
                0x7e0202ffu, across,
                0x7e0402ffu, std::bit_cast<uint32_t>(layer),
                kind.sample, kind.sample == kLoadMip.sample ? 0x00040000u : 0x00440000u};
    }
    // The heap that `code` reads, and the buffer of its T# load: the front end describes both.
    ShaderResourceTable heap_table(const std::vector<uint32_t>& code) const {
        const uint64_t heap = address(0);
        const std::array<uint32_t, 16> user{static_cast<uint32_t>(heap),
                                            static_cast<uint32_t>(heap >> 32u) | kStride << 16u,
                                            records_,
                                            0x00004facu,
                                            0u,
                                            0u,
                                            0u,
                                            0u,
                                            sampler_[0],
                                            0u,
                                            sampler_[1],
                                            0u};
        std::vector<SrtUse> uses;
        (void)resolve_dynamic_fetch(code.data(), code.size(), user.data(), user.size(), 0, &uses);
        ShaderResourceTable table;
        add_texture_heaps(table, uses);
        if (table.resources.size() != 1) {
            ADD_FAILURE() << table.resources.size() << " heaps";
            return {};
        }
        table.resources[0].binding = kBinding;
        ShaderResource buffer;
        buffer.cls = ResourceClass::ConstantBuffer;
        buffer.format = DataFormat::Uint32;
        buffer.num_components = 1;
        buffer.gpu_addr = heap;
        buffer.size = kRecords * kStride;
        buffer.stride = kStride;
        buffer.sgpr_base = 0;
        buffer.binding = kBinding + 1;
        table.resources.push_back(buffer);
        return table;
    }
    // Draws with the texture of `element`; `layer` is the third coordinate, or the level of a load.
    Colour draw(uint32_t element, const Kind& kind = kPlane, float layer = 0) {
        std::vector<uint32_t> code = program(element, kind, layer);
        code.insert(code.end(), {0xf800180fu, 0x03020100u, 0xbf810000u});   // mrt0 = v[0:3]
        const ShaderResourceTable table = heap_table(code);
        if (table.resources.empty()) return {};
        BackendDraw draw;
        draw.vs = quad_vs();
        draw.fs = recompile_fragment(code.data(), code.size(), &table);
        EXPECT_FALSE(draw.fs.empty()) << last_terminal_reject_reason(0);
        if (draw.vs.empty() || draw.fs.empty()) return {};
        draw.ps = &state_;
        draw.vcount = 4;
        draw.indices = {0, 1, 2, 2, 3, 0};
        contents_->refresh(table.resources[0].heap_region, ++span_, true);
        static constexpr std::array<uint8_t, 4> kTexel{9, 9, 9, 9};
        FrameResource stand_in;
        stand_in.set = 1;
        stand_in.binding = kBinding;
        stand_in.tex_rgba = kTexel.data();
        stand_in.tw = stand_in.th = 1;
        stand_in.texture_heap = true;
        draw.R.push_back(stand_in);
        FrameResource words;
        words.set = 1;
        words.binding = kBinding + 1;
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): guest memory as words.
        words.dwords_view = reinterpret_cast<const uint32_t*>(at(0));
        words.dwords_view_count = size_t{kRecords} * kStride / 4;
        draw.R.push_back(words);
        const float clear[4]{0.5f, 0.5f, 0.5f, 0.5f};
        const auto image = render_draws_rgba({draw}, kSide, kSide, nullptr, clear);
        Colour middle{};
        if (image.size() < size_t{kSide} * kSide * 4) return {1, 2, 3, 4};
        std::copy_n(image.begin() + ptrdiff_t{kSide / 2 * (kSide + 1)} * 4, 4, middle.begin());
        return middle;
    }

    // The same instruction in a dispatch, whose lanes all store what they read.
    Colour dispatch(uint32_t element, const Kind& kind = kPlane, float layer = 0) {
        std::vector<uint32_t> code = program(element, kind, layer);
        // buffer_store_dwordx4 v[0:3], s[4:7], 0; s_endpgm
        code.insert(code.end(), {0xe0780000u, 0x80010000u, 0xbf810000u});
        ShaderResourceTable table = heap_table(code);
        if (table.resources.empty()) return {1, 2, 3, 4};
        ShaderResource output = table.resources[1];
        output.gpu_addr = address(kOutput);
        output.size = 16;
        output.stride = 0;
        output.sgpr_base = 4;
        output.binding = kBinding + 2;
        table.resources.push_back(output);
        ComputeShaderConfig config;
        config.user_sgprs.resize(16);
        config.local_x = 64;
        config.local_y = config.local_z = 1;
        ComputeItem item;
        item.spirv = recompile_compute(code.data(), code.size(), &table, config);
        EXPECT_FALSE(item.spirv.empty()) << last_terminal_reject_reason(0);
        if (item.spirv.empty()) return {1, 2, 3, 4};
        item.user_sgprs = config.user_sgprs;
        item.resources = std::make_shared<ShaderResourceTable>(table);
        item.code_addr = 0x30590000u;
        item.dispatch_index = item.command_order = ++span_;
        item.launch.threads_x = item.launch.local_x = 64;
        item.launch.threads_y = item.launch.threads_z = 1;
        item.launch.local_y = item.launch.local_z = 1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        std::array<float, 4> texel{-1, -1, -1, -1};
        std::memcpy(at(kOutput), texel.data(), sizeof texel);
        EXPECT_TRUE(prosper::frontend::execute_live_compute_items({item}));
        std::memcpy(texel.data(), at(kOutput), sizeof texel);
        Colour colour{};
        std::ranges::transform(texel, colour.begin(), [](float value) {
            return value < 0 ? uint8_t{99} : static_cast<uint8_t>(value * 255.0f);
        });
        return colour;
    }

    // Covers the target: x = index & 2 ? 1 : -1, y = (index + 1) & 2 ? 1 : -1.
    static std::vector<uint32_t> quad_vs() {
        const uint32_t code[]{0x36020082u, 0x4a040081u, 0x36040482u, 0x7e020b01u,
                              0x7e040b02u, 0x060202f3u, 0x060404f3u, 0x7e060280u,
                              0x7e0802f2u, 0xf80008cfu, 0x04030201u, 0xbf810000u};
        return recompile_vertex(code, std::size(code));
    }

    uint8_t* memory_ = guest_memory(0x100000);
    std::unique_ptr<TextureHeapContents> contents_;
    ResolvedPipelineState state_;
    uint64_t span_ = 0;
    uint32_t records_ = kRecords;   // of the table that the program reads
    std::array<uint32_t, 2> sampler_{};   // words 0 and 2 of the S#
};
}   // namespace

TEST_F(TextureHeapDraws, ReadTheElementTheyPick) {
    paint(0, kRed);
    paint(1, kGreen);
    put(3, texture(0, kPlane));
    put(kRecords - 1, texture(1, kPlane));
    EXPECT_EQ(draw(3), kRed);
    EXPECT_EQ(draw(kRecords - 1), kGreen);
    EXPECT_EQ(draw(4), kNothing) << "an empty element";
    EXPECT_EQ(draw(kRecords), kNothing) << "behind the heap";
    EXPECT_EQ(contents_->stats().textures, 2u);
    EXPECT_EQ(contents_->stats().uploads, 2u);
    EXPECT_EQ(contents_->stats().tables_read, 1u);
}

TEST_F(TextureHeapDraws, FollowTheElementsOfTheHeap) {
    paint(0, kRed);
    paint(1, kGreen);
    put(3, texture(0, kPlane));
    put(5, texture(0, kPlane));
    ASSERT_EQ(draw(3), kRed);
    put(3, texture(1, kPlane));
    EXPECT_EQ(draw(3), kGreen);
    EXPECT_EQ(draw(5), kRed) << "another element still has the first texture";
    EXPECT_EQ(contents_->stats().uploads, 2u);
    put(5, {});
    EXPECT_EQ(draw(5), kNothing);
    EXPECT_EQ(contents_->stats().textures, 1u);
}

TEST_F(TextureHeapDraws, FollowTheTexelsOfATexture) {
    paint(0, kRed);
    put(3, texture(0, kPlane));
    ASSERT_EQ(draw(3), kRed);
    ASSERT_EQ(draw(3), kRed);
    EXPECT_EQ(contents_->stats().uploads, 1u);
    paint(0, kBlue);
    EXPECT_EQ(draw(3), kBlue);
}

// A write watch also reports the same bytes written again.
TEST_F(TextureHeapDraws, DoNotUploadTheSameBytesAgain) {
    paint(0, kRed);
    put(3, texture(0, kPlane));
    ASSERT_EQ(draw(3), kRed);
    paint(0, kBlue);
    ASSERT_EQ(draw(3), kBlue);
    ASSERT_EQ(contents_->stats().uploads, 2u);
    for (int again = 0; again < 3; ++again) {
        paint(0, kBlue);
        EXPECT_EQ(draw(3), kBlue);
    }
    EXPECT_EQ(contents_->stats().uploads, 2u);
    *at(kTextures + kTextureBytes - 1) = 0;   // one byte, at the very end
    (void)draw(3);
    EXPECT_EQ(contents_->stats().uploads, 3u);
    paint(0, kGreen);
    EXPECT_EQ(draw(3), kGreen);
}

TEST_F(TextureHeapDraws, ReadTheLayersOfAnArray) {
    paint(0, kRed, 0);
    paint(0, kGreen, 1);
    paint(0, kBlue, 2);
    put(3, texture(0, kPlanes));
    EXPECT_EQ(draw(3, kPlanes, 0.0f), kRed);
    EXPECT_EQ(draw(3, kPlanes, 2.0f), kBlue);
    EXPECT_EQ(draw(3), kRed) << "a 2D instruction reads the first layer";
    put(4, texture(0, kPlane));
    EXPECT_EQ(draw(4, kPlanes, 2.0f), kRed) << "a 2D texture has one layer";
}

// Onimusha's materials name more arrays than a store of 1024 holds: the rest read as zero.
TEST_F(TextureHeapDraws, AStoreHoldsThousandsOfArrays) {
    TextureHeapStore& store = *render_vk_ctx().texture_heap;
    const std::array<uint8_t, 4> texel{9, 9, 9, 9};
    TextureHeapImage image;
    image.texels = texel.data();
    image.bytes = texel.size();
    std::vector<uint32_t> slots(3000);
    for (uint32_t& slot : slots) slot = store.add(TextureHeapShape::Planes, image);
    EXPECT_EQ(std::ranges::count(slots, 0u), 0);
    for (const uint32_t slot : slots) store.remove(TextureHeapShape::Planes, slot);
    EXPECT_TRUE(store.flush());
}

TEST_F(TextureHeapDraws, ReadTheFacesOfACube) {
    const std::array<Colour, 6> faces{kRed, kGreen, kBlue, kWhite, kRed, kGreen};
    for (uint32_t face = 0; face < faces.size(); ++face) paint(0, faces[face], face);
    put(3, texture(0, kCube));
    EXPECT_EQ(draw(3, kCube, 0.0f), kRed);
    EXPECT_EQ(draw(3, kCube, 3.0f), kWhite);
    EXPECT_EQ(draw(3), kNothing) << "a 2D instruction reads nothing of a cube";
}

TEST_F(TextureHeapDraws, LoadATexelOfALevel) {
    paint(0, kGreen);
    put(3, texture(0, kPlane));
    EXPECT_EQ(draw(3, kLoadMip), kGreen);
}

TEST_F(TextureHeapDraws, ReadZeroWhereAnElementHasAnUnknownFormat) {
    put(3, texture(0, kPlane, 511));
    EXPECT_EQ(draw(3), kNothing);
}

TEST_F(TextureHeapDraws, ADispatchReadsTheElementItPicks) {
    paint(0, kRed);
    paint(1, kGreen);
    put(3, texture(0, kPlane));
    put(kRecords - 1, texture(1, kPlane));
    EXPECT_EQ(dispatch(3), kRed);
    EXPECT_EQ(dispatch(kRecords - 1), kGreen);
    EXPECT_EQ(dispatch(4), kNothing) << "an empty element";
    EXPECT_EQ(dispatch(kRecords), kNothing) << "behind the heap";
    EXPECT_EQ(dispatch(3, kLoadMip), kRed);
}

// Grand Theft Auto V picks a light's shadow map from its texture table: 0.5 < what the map holds.
TEST_F(TextureHeapDraws, AShadowLookupComparesTheElementItPicks) {
    paint(0, kRed);
    paint(1, kGreen);
    put(3, texture(0, kPlane));
    put(4, texture(1, kPlane));
    constexpr Colour kLit{255, 255, 255, 255}, kShadowed{0, 0, 0, 0};
    for (const uint32_t linear : {0u, 1u << 20u}) {
        sampler_ = {1u << 12u, linear};   // less
        EXPECT_EQ(dispatch(3, kCompare, 0.5f), kLit);
        EXPECT_EQ(dispatch(4, kCompare, 0.5f), kShadowed);
        EXPECT_EQ(draw(3, kCompare, 0.5f), kLit);
        EXPECT_EQ(draw(4, kCompare, 0.5f), kShadowed);
    }
}

// 0.5 > 0, but a T# of zeros is no texture and answers zero.
TEST_F(TextureHeapDraws, AShadowLookupWithoutATextureIsZero) {
    paint(1, kGreen);
    put(4, texture(1, kPlane));
    sampler_ = {4u << 12u, 0u};   // greater
    EXPECT_EQ(dispatch(4, kCompare, 0.5f), (Colour{255, 255, 255, 255}));
    EXPECT_EQ(dispatch(5, kCompare, 0.5f), (Colour{0, 0, 0, 0})) << "an empty element";
    EXPECT_EQ(draw(5, kCompare, 0.5f), (Colour{0, 0, 0, 0}));
    EXPECT_EQ(dispatch(kRecords, kCompare, 0.5f), (Colour{0, 0, 0, 0})) << "behind the heap";
}

// Neither a cube's faces nor a level that the hardware would choose: no resource, so no wrong one.
TEST_F(TextureHeapDraws, SomeShadowLookupsStayRefused) {
    const auto compiles = [&](uint32_t instruction) {
        std::vector<uint32_t> code = program(3, Kind{instruction, 9, 1}, 0.5f);
        code.insert(code.end(), {0xe0780000u, 0x80010000u, 0xbf810000u});
        const std::array<uint32_t, 16> user{
            static_cast<uint32_t>(address(0)),
            static_cast<uint32_t>(address(0) >> 32u) | kStride << 16u, records_, 0x00004facu};
        std::vector<SrtUse> uses;
        (void)resolve_dynamic_fetch(code.data(), code.size(), user.data(), user.size(), 0, &uses);
        ShaderResourceTable table;
        add_texture_heaps(table, uses);
        for (ShaderResource& heap : table.resources) heap.binding = kBinding;
        ShaderResource buffer;
        buffer.cls = ResourceClass::ConstantBuffer;
        buffer.format = DataFormat::Uint32;
        buffer.num_components = 1;
        buffer.gpu_addr = address(0);
        buffer.size = kRecords * kStride;
        buffer.stride = kStride;
        buffer.sgpr_base = 0;
        buffer.binding = kBinding + 1;
        table.resources.push_back(buffer);
        buffer.sgpr_base = 4;
        buffer.binding = kBinding + 2;
        table.resources.push_back(buffer);
        ComputeShaderConfig config;
        config.user_sgprs.resize(16);
        config.local_x = 64;
        config.local_y = config.local_z = 1;
        return !recompile_compute(code.data(), code.size(), &table, config).empty();
    };
    EXPECT_TRUE(compiles(kCompare.sample));
    EXPECT_FALSE(compiles(0xf0bc0f18u)) << "image_sample_c_lz of a cube";
    EXPECT_FALSE(compiles(0xf0a00f08u)) << "image_sample_c";
}

TEST_F(TextureHeapDraws, ADispatchFollowsTheHeapAndItsTextures) {
    paint(0, kRed);
    paint(1, kGreen);
    put(3, texture(0, kPlane));
    ASSERT_EQ(dispatch(3), kRed);
    paint(0, kBlue);
    EXPECT_EQ(dispatch(3), kBlue);
    put(3, texture(1, kPlane));
    EXPECT_EQ(dispatch(3), kGreen);
}

// A table lists the targets of a frame too, which change all the time and which no program reads.
TEST_F(TextureHeapDraws, TexturesThatNobodyReadsRest) {
    const auto step = [&](int number) {
        const Colour colour = number & 1 ? kGreen : kBlue;
        paint(0, colour);
        paint(1, colour);
        return colour;
    };
    put(3, texture(0, kPlane));
    put(5, texture(1, kPlane));
    for (int number = 0; number < 100; ++number) {
        const Colour now = step(number);
        ASSERT_EQ(dispatch(3), now) << "what a program reads is followed, change " << number;
    }
    paint(1, kRed);
    EXPECT_NE(dispatch(5), kRed) << "it had been at rest";
    (void)dispatch(3);   // says what the one before read
    EXPECT_EQ(dispatch(5), kRed);
    for (int number = 0; number < 5; ++number) {
        const Colour now = step(number);
        EXPECT_EQ(dispatch(5), now) << "awake, change " << number;
    }
    // Asking whether somebody reads it does not hide the read from the texture.
    for (int number = 0; number < 100; ++number) {
        step(number);
        (void)dispatch(3);
    }
    paint(1, kRed);
    EXPECT_NE(dispatch(5), kRed) << "at rest again";
    EXPECT_TRUE(prosper::frontend::submit_renderer::heap_texture_is_read(
        address(kTextures + uint64_t{8} * kTextureBytes)));
    (void)dispatch(3);
    EXPECT_EQ(dispatch(5), kRed);
}

// A draw does not say what it reads.
TEST_F(TextureHeapDraws, TexturesOfDrawsAreAlwaysFollowed) {
    put(3, texture(0, kPlane));
    put(5, texture(1, kPlane));
    for (int number = 0; number < 70; ++number) {
        paint(1, number & 1 ? kGreen : kBlue);
        (void)draw(3);
    }
    paint(1, kRed);
    EXPECT_EQ(draw(5), kRed);
}

TEST_F(TextureHeapDraws, ADispatchReadsLayersAndFaces) {
    for (uint32_t index : {0u, 1u})
        for (uint32_t face = 0; face < 6; ++face) paint(index, face == 2 ? kBlue : kWhite, face);
    put(3, texture(0, kPlanes));
    put(4, texture(1, kCube));
    EXPECT_EQ(dispatch(3, kPlanes, 2.0f), kBlue);
    EXPECT_EQ(dispatch(3, kPlanes, 0.0f), kWhite);
    EXPECT_EQ(dispatch(4, kCube, 2.0f), kBlue);
    EXPECT_EQ(dispatch(4, kCube, 3.0f), kWhite);
}
