// Draws read large guest buffers where they are (fixtures/draw_guest_memory.h): what the GPU sees
// then, and which passes still work on a copy.
#include "fixtures/deferred_result_mapping.hpp"
#include "fixtures/render_runner.h"
#include "gpu/memory/guest_memory_table.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/texture/tile.hpp"
#include "host/memory/direct_memory_export.hpp"
#include "shared/compute/host_buffer_census.hpp"
#include "shared/live/submit_renderer/plain_storage_image.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::test;
namespace host = prosper::host;

namespace {
constexpr uint32_t kSide = 16;
constexpr size_t kBytes = 8192;   // over 4 KiB: smaller ones are hashed, which reads them too
constexpr uint64_t kVertices = 0x10040;   // not page-aligned
constexpr uint64_t kStored = 0x30000;
constexpr uint64_t kLarge = 0x40000;   // a buffer larger than what a draw copies of one
constexpr size_t kLargeBytes = kLargestCopiedDrawBuffer + 0x40000;

using Quad = std::array<float, 8>;
constexpr Quad kCovers{-1, -1, -1, 1, 1, 1, 1, -1}, kOutside{9, 9, 9, 11, 11, 11, 11, 9};

class InPlaceDrawBuffers : public testing::Test {
protected:
    void SetUp() override {
        if (!host::direct_memory_export_available()) GTEST_SKIP() << "no access to /dev/udmabuf";
        ASSERT_TRUE(memory_.ok());
        // Vertex: v3 = 0, v4 = 1.0; buffer_load_format_xy v[1:2] by vertex index; export position.
        const uint32_t vertex[]{0x7e060280u, 0x7e0802f2u, 0xe0042000u, 0x80020100u,
                                0xf80008cfu, 0x04030201u, 0xbf810000u};
        // Green; the second one also stores a 0 through s[8:11].
        const uint32_t fragment[]{0x7e000280u, 0x7e0202f2u, 0x7e040280u, 0x7e0602f2u,
                                  0xf800180fu, 0x03020100u, 0xbf810000u};
        const uint32_t storing[]{0x7e000280u, 0x7e0202f2u, 0x7e040280u, 0x7e0602f2u, 0xe0700000u,
                                 0x80020000u, 0xf800180fu, 0x03020100u, 0xbf810000u};
        ShaderResourceTable table;
        ShaderResource buffer{};
        buffer.cls = ResourceClass::VertexBuffer;
        buffer.format = DataFormat::Float32;
        buffer.num_components = 2;
        buffer.binding = 3;
        buffer.stride = 8;
        buffer.sgpr_base = 8;
        table.resources = {buffer};
        vs_ = recompile_vertex(vertex, std::size(vertex), &table);
        fs_ = recompile_fragment(fragment, std::size(fragment));
        buffer.cls = ResourceClass::ConstantBuffer;
        buffer.format = DataFormat::Uint32;
        buffer.num_components = 1;
        buffer.binding = 4;
        buffer.stride = 4;
        table.resources = {buffer};
        storing_fs_ = recompile_fragment(storing, std::size(storing), &table);
        ASSERT_FALSE(vs_.empty() || fs_.empty() || storing_fs_.empty());
        ASSERT_FALSE(module_only_reads_guest_buffers(storing_fs_));
        state_.topology = 3;
        put(kCovers);
        const uint64_t before = in_place();
        ASSERT_TRUE(green());
        if (in_place() == before) GTEST_SKIP() << "this device does not bind guest memory in place";
    }
    uint8_t* at(uint64_t offset) const { return memory_.view(0) + offset; }
    void put(const Quad& quad) const { std::memcpy(at(kVertices), quad.data(), sizeof quad); }
    static uint64_t in_place() { return prosper::frontend::host_buffer_census().in_place.load(); }

    static FrameResource whole(uint32_t set, uint32_t binding, const uint8_t* guest,
                               size_t bytes = kBytes) {
        FrameResource r;
        r.set = set;
        r.binding = binding;
        r.dwords_view = reinterpret_cast<const uint32_t*>(guest);
        r.dwords_view_count = bytes / 4;
        r.buffer_identity = r.direct_guest_buffer_addr = reinterpret_cast<uint64_t>(guest);
        return r;
    }
    // A pass of its own. Is the target green?
    bool green(bool stores = false, uint32_t first_vertex = 0,
               const uint8_t* stored = nullptr) const {
        BackendDraw draw;
        draw.vs = vs_;
        draw.fs = stores ? storing_fs_ : fs_;
        draw.ps = &state_;
        draw.vcount = 4;
        draw.indices = {0, 1, 2, 2, 3, 0};
        if (first_vertex) {
            for (uint32_t& index : draw.indices) index += first_vertex;
            draw.vcount += first_vertex;
        }
        draw.R.push_back(first_vertex ? whole(0, 3, at(kLarge), kLargeBytes)
                                      : whole(0, 3, at(kVertices)));
        if (stores) draw.R.push_back(whole(1, 4, stored ? stored : at(kStored)));
        const float blue[4]{0, 0, 1, 1};
        const auto image = render_draws_rgba({draw}, kSide, kSide, nullptr, blue);
        EXPECT_EQ(image.size(), size_t{kSide} * kSide * 4);
        return !image.empty() && image[1] > 247 && image[2] < 8;
    }

    // `data` is what a dispatch made for guest `offset`, in 16 pages of its own that the GPU can copy.
    void keep_with_gpu(uint64_t offset, const void* data, size_t size) const {
        const RenderVkCtx& ctx = render_vk_ctx();
        constexpr VkDeviceSize kResult = VkDeviceSize{16} * 4096;
        const auto block = std::make_shared<MappedStagingBlock>(acquire_mapped_staging(
            ctx.dev, kResult, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, [&](uint32_t bits) {
                VkPhysicalDeviceMemoryProperties memory{};
                vkGetPhysicalDeviceMemoryProperties(ctx.phys, &memory);
                constexpr VkMemoryPropertyFlags kWanted =
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                for (uint32_t type = 0; type < memory.memoryTypeCount; ++type)
                    if ((bits & (1u << type)) &&
                        (memory.memoryTypes[type].propertyFlags & kWanted) == kWanted)
                        return type;
                return UINT32_MAX;
            }));
        ASSERT_NE(block->mapped, nullptr);
        auto* const bytes = static_cast<uint8_t*>(block->mapped);
        std::memset(bytes, 0, kResult);
        std::memcpy(bytes + offset % 4096, data, size);
        const uint64_t page = reinterpret_cast<uint64_t>(at(offset)) & ~uint64_t{4095};
        ASSERT_NE(host::defer_guest_result({page, kResult, bytes, block, kResult,
                                            reinterpret_cast<uint64_t>(block->buffer)}),
                  0u);
    }

    DeferredResultMapping memory_{kLarge + kLargeBytes};
    std::vector<uint32_t> vs_, fs_, storing_fs_;
    ResolvedPipelineState state_;
};
}   // namespace

TEST_F(InPlaceDrawBuffers, EachPassSeesWhatTheGuestHasWritten) {
    const uint64_t before = in_place();
    put(kOutside);
    EXPECT_FALSE(green());
    put(kCovers);
    EXPECT_TRUE(green()) << "the window was freed with the pass before, or shows old bytes";
    EXPECT_EQ(in_place(), before + 2);
}

// A compute result kept with the GPU is not in the pages yet. The shader has to see it anyway.
TEST_F(InPlaceDrawBuffers, ADrawReadsAResultThatIsStillKept) {
    put(kOutside);
    EXPECT_FALSE(green());   // the window is known from here on
    auto kept = std::make_shared<std::vector<uint8_t>>(16 * 4096);
    std::memcpy(kept->data() + kVertices % 4096, kCovers.data(), sizeof kCovers);
    const uint64_t page = reinterpret_cast<uint64_t>(at(kVertices)) & ~uint64_t{4095};
    ASSERT_NE(host::defer_guest_result({page, kept->size(), kept->data(), kept, kept->size()}), 0u);
    EXPECT_TRUE(green());
}

// Nobody waits for a numbered batch, and nobody copies for it either: the GPU takes the result to the
// guest's pages ahead of the draws.
TEST_F(InPlaceDrawBuffers, ANumberedBatchBringsAKeptResultHomeItself) {
    static uint32_t number;
    number = 0;
    backend_completion_numbers() = {+[](VkCommandBuffer) { return ++number; }, +[](uint32_t) {}};
    put(kOutside);
    EXPECT_FALSE(green());
    keep_with_gpu(kVertices, kCovers.data(), sizeof kCovers);
    const auto before = host::deferred_guest_result_stats();

    BackendDraw draw;
    draw.vs = vs_;
    draw.fs = fs_;
    draw.ps = &state_;
    draw.vcount = 4;
    draw.indices = {0, 1, 2, 2, 3, 0};
    draw.R.push_back(whole(0, 3, at(kVertices)));
    const BackendColorTarget target{77, false, false};
    auto batch = std::make_unique<BackendSubmissionBatch>();
    (void)render_draws_rgba({draw}, kSide, kSide, nullptr, nullptr, false, &target, nullptr,
                            nullptr, nullptr, batch.get(), false);
    EXPECT_FALSE(draw_guest_homes().empty());
    ASSERT_TRUE(defer_backend_submission_batch(std::move(batch)));
    EXPECT_TRUE(draw_guest_homes().empty());
    std::vector<uint8_t> pixels;
    std::string error;
    EXPECT_TRUE(
        readback_persistent_color_target(77, kSide, kSide, VK_FORMAT_R8G8B8A8_UNORM, pixels, error))
        << error;
    retire_deferred_backend_submission();
    invalidate_persistent_color_target(77);
    backend_completion_numbers() = {};
    ASSERT_GE(pixels.size(), 4u);
    EXPECT_GT(pixels[1], 247) << "the draw read the pages before the result was there";
    const auto after = host::deferred_guest_result_stats();
    EXPECT_GT(after.home_by_gpu_bytes, before.home_by_gpu_bytes);
    EXPECT_EQ(after.home_bytes, before.home_bytes) << "the CPU copied it";
    auto home = kCovers;
    home.fill(0);
    std::memcpy(home.data(), at(kVertices), sizeof home);
    EXPECT_EQ(home, kCovers);
}

TEST_F(InPlaceDrawBuffers, AMovedMappingIsLookedUpAgain) {
    ASSERT_TRUE(green());
    // The guest maps other memory at the same address: here only the record of it, which is what
    // the lookup asks. The new place holds zeros.
    const auto page = reinterpret_cast<uint64_t>(at(kVertices)) & ~uint64_t{4095};
    const uint64_t offset = page - reinterpret_cast<uint64_t>(memory_.view(0));
    const auto map_to = [&](uint64_t phys) {
        host::deferred_guest_results_unmap(page, 0x3000);
        host::deferred_guest_results_map(page, 0x3000, phys, 3);
    };
    map_to(DeferredResultMapping::kPhys + 0x30000);
    EXPECT_FALSE(green());
    map_to(DeferredResultMapping::kPhys + offset);
    EXPECT_TRUE(green());
}

TEST_F(InPlaceDrawBuffers, TheGuestGetsWhatAPassStores) {
    const uint32_t old = 0x12345678u;
    std::memcpy(at(kStored), &old, sizeof old);
    static uint64_t announced = 0;
    announced = 0;
    set_guest_gpu_write_observer(
        [](uint64_t address, uint64_t, const char*) { announced = address; });
    // As the live renderer registers it. The query takes the lock that a pass already holds.
    set_retained_depth_metadata_query(prosper::test::retained_depth_metadata_in);
    const uint64_t before = in_place();
    EXPECT_TRUE(green(true));
    set_retained_depth_metadata_query(nullptr);
    set_guest_gpu_write_observer(nullptr);
    EXPECT_GT(in_place(), before);
    uint32_t now = old;
    std::memcpy(&now, at(kStored), sizeof now);
    EXPECT_EQ(now, 0u);
    EXPECT_EQ(announced, reinterpret_cast<uint64_t>(at(kStored)));
}

// 007 First Light averages its voxel colours so: every pixel tries to replace a texel of a volume.
TEST_F(InPlaceDrawBuffers, APixelProgramComparesAndSwapsInAVolume) {
    constexpr uint32_t kSlices = 3;
    // v_cvt_u32_f32 v0, v0; v1, v1; v_mov_b32 v2, 1 (the slice); v3, v0 (new); v4, 1000 (expected);
    // image_atomic_cmpswap v[3:4], v[0:2], s[8:15] dmask:0x3 3D
    const uint32_t code[]{0x7e000f00u, 0x7e020f01u, 0x7e040281u, 0x7e060300u, 0x7e0802ffu,
                          1000u,       0xf0400310u, 0x00020300u, 0xbf810000u};
    ShaderResource image{};
    image.cls = ResourceClass::StorageImage;
    image.binding = 4;
    image.sgpr_base = 8;
    image.img_dim = 2;
    image.format = DataFormat::Uint32;
    image.num_components = 1;
    image.width = image.height = kSide;
    image.depth = kSlices;
    image.declared_mip_levels = 1;
    for (uint32_t c = 0; c < 4; ++c) image.swizzle[c] = 4u + c;
    ShaderResourceTable table;
    table.resources = {image};
    const PixelSystemInputMapping position{0x300u, 0x300u};
    BackendDraw draw;
    draw.vs = vs_;
    draw.fs = recompile_fragment(code, std::size(code), &table, &position);
    ASSERT_FALSE(draw.fs.empty());
    std::vector<uint32_t> texels(size_t{kSide} * kSide * kSlices), home;
    for (size_t i = 0; i < texels.size(); ++i) texels[i] = i % 3 ? 1000u : 5u;
    std::vector<uint32_t> expected = texels;
    for (size_t i = size_t{kSide} * kSide; i < size_t{2} * kSide * kSide; ++i)
        if (i % 3) expected[i] = i % kSide;
    FrameResource volume;
    volume.set = 1;
    volume.binding = 4;
    volume.tex_rgba = reinterpret_cast<const uint8_t*>(texels.data());
    volume.tw = volume.th = kSide;
    volume.td = kSlices;
    volume.img_dim = 2;
    volume.texture_format = VK_FORMAT_R32_UINT;
    volume.is_storage_image = true;
    volume.storage_image_numeric_class = SpirvImageNumericClass::Uint;
    volume.storage_image_writeback = [&](const uint8_t* bytes, size_t size) {
        home.resize(size / 4);
        std::memcpy(home.data(), bytes, size);
    };
    draw.ps = &state_;
    draw.vcount = 4;
    draw.indices = {0, 1, 2, 2, 3, 0};
    draw.R = {whole(0, 3, at(kVertices)), volume};
    ASSERT_FALSE(render_draws_rgba({draw}, kSide, kSide).empty());
    EXPECT_EQ(home, expected);
}

// Unreal's Nanite draws its large triangles so: no export, one atomic maximum per pixel on a tiled
// image of 64-bit texels, which no image format of the renderer has. The low word is 7, the high x.
TEST_F(InPlaceDrawBuffers, APixelProgramsImageAtomicsWorkInTheGuestsTiles) {
    constexpr uint32_t kMode = 27;
    for (const uint32_t words : {1u, 2u}) {
        SCOPED_TRACE(words);
        // v_cvt_u32_f32 v0, v0; v1, v1; v_mov_b32 v2, 7; v3, v0;
        // image_atomic_umax v3 or v[2:3], v[0:1], s[8:15] 2D
        const uint32_t code[]{0x7e000f00u,
                              0x7e020f01u,
                              0x7e040287u,
                              0x7e060300u,
                              0xf05c0008u | ((1u << words) - 1u) << 8u,
                              words == 1 ? 0x00020300u : 0x00020200u,
                              0xbf810000u};
        ShaderResource image{};
        image.cls = ResourceClass::StorageImage;
        image.binding = 4;
        image.sgpr_base = 8;
        image.img_dim = 1;
        image.format = DataFormat::Uint32;
        image.num_components = words;
        image.width = image.height = kSide;
        image.depth = image.declared_mip_levels = 1;
        image.tile_mode = kMode;
        image.gpu_addr = reinterpret_cast<uint64_t>(at(kStored));
        const uint32_t texel = words * 4;
        const size_t bytes = tiled_surface_bytes(kSide, kSide, kMode, 0, texel);
        ASSERT_LE(bytes, kLarge - kStored);
        image.size = static_cast<uint32_t>(bytes);
        for (uint32_t c = 0; c < 4; ++c) image.swizzle[c] = 4u + c;
        ShaderResourceTable table;
        table.resources = {image};
        const PixelSystemInputMapping position{0x300u, 0x300u};
        const auto compiled = [&](uint32_t support) {
            return recompile_fragment(code, std::size(code), &table, &position, UINT32_MAX, nullptr,
                                      true, {RecompileDiagnosticStage::Fragment, 0}, {}, {}, {}, {},
                                      {}, support);
        };
        if (words == 1) {
            // The renderer's R32 image holds it, and brings it home where nothing is bound in place.
            EXPECT_EQ(compiled(kDrawImageAtomicsInGuestMemory), compiled(0));
            continue;
        }
        EXPECT_TRUE(compiled(0).empty()) << "no image of the renderer holds it";
        BackendDraw draw;
        draw.vs = vs_;
        draw.fs = compiled(kDrawImageAtomicsInGuestMemory);
        ASSERT_FALSE(draw.fs.empty());
        const auto interface = validate_spirv_descriptor_interface(
            draw.fs, &table, 1, SpirvShaderStage::Fragment, false);
        EXPECT_TRUE(interface.issues.empty());
        const auto* declared = find_spirv_descriptor_binding(interface, 1, 4);
        ASSERT_NE(declared, nullptr);
        ShaderResource buffer;
        ASSERT_TRUE(
            prosper::frontend::submit_renderer::tiled_image_as_buffer(image, *declared, buffer));
        EXPECT_EQ(buffer.size, bytes);

        // Half of the texels hold more than the program brings, and half less.
        std::vector<uint32_t> texels(size_t{kSide} * kSide * words, 0), expected;
        for (size_t i = 0; i < texels.size() / words; ++i)
            if (i % 2) texels[i * words + words - 1] = 1000;
        expected = texels;
        for (size_t i = 0; i < texels.size() / words; ++i) {
            if (i % 2) continue;
            expected[i * words + words - 1] = i % kSide;
            if (words == 2) expected[i * words] = 7;
        }
        tile_surface(at(kStored), reinterpret_cast<const uint8_t*>(texels.data()), kSide, kSide,
                     kMode, 0, texel);
        draw.ps = &state_;
        draw.vcount = 4;
        draw.indices = {0, 1, 2, 2, 3, 0};
        draw.R = {whole(0, 3, at(kVertices)),
                  whole(1, 4, reinterpret_cast<const uint8_t*>(buffer.gpu_addr), buffer.size)};
        const uint64_t before = in_place();
        ASSERT_FALSE(render_draws_rgba({draw}, kSide, kSide).empty());
        EXPECT_GE(in_place(), before + 2) << "the vertices and the image";
        std::vector<uint32_t> result(texels.size());
        detile_surface(reinterpret_cast<uint8_t*>(result.data()), at(kStored), kSide, kSide, kMode,
                       0, texel);
        EXPECT_EQ(result, expected);
    }
}

// What such a pass stores may overlap what it reads: when one buffer that it writes has to be copied,
// all of them are.
TEST_F(InPlaceDrawBuffers, APassThatStoresIntoACopyWorksOnCopies) {
    std::vector<uint32_t> elsewhere(kBytes / 4, 7u);   // no memory of the emulated kernel
    const uint64_t before = in_place();
    EXPECT_TRUE(green(true, 0, reinterpret_cast<const uint8_t*>(elsewhere.data())));
    EXPECT_EQ(in_place(), before);
    EXPECT_EQ(elsewhere[0], 7u);
}

// Silent Hill 2 draws from a 576 MiB geometry pool, Syberia from one of 122 MiB. A draw copies 64 MiB
// of a buffer at most; bound in place, it has all of it.
TEST_F(InPlaceDrawBuffers, ALargeBufferHasNoCeiling) {
    constexpr uint64_t kPastTheCopy = kLargestCopiedDrawBuffer + 0x1000;
    std::memcpy(at(kLarge + kPastTheCopy), kCovers.data(), sizeof kCovers);
    const uint64_t before = in_place();
    EXPECT_TRUE(green(false, kPastTheCopy / sizeof(float[2])));
    EXPECT_GT(in_place(), before);
    // A pass that works on copies says that it cut this one.
    std::vector<uint32_t> elsewhere(kBytes / 4);
    EXPECT_FALSE(green(true, kPastTheCopy / sizeof(float[2]),
                       reinterpret_cast<const uint8_t*>(elsewhere.data())));
}

// The colour's address is data: the pixel program loads it from a buffer (ADR 0042).
TEST_F(InPlaceDrawBuffers, APixelProgramLoadsFromAnAddressItReads) {
    constexpr uint64_t kColour = 0x40010, kPointer = 0x24000;
    // v_mov_b32 v5, 0; buffer_load_dwordx2 v[6:7], v5, s[8:11], 0 idxen;
    // global_load_dwordx4 v[0:3], v[6:7]; exp mrt0 v0, v1, v2, v3
    const uint32_t code[]{0x7e0a0280u, 0xe0342000u, 0x80020605u, 0xbf8c3f70u, 0xdc388000u,
                          0x007d0006u, 0xbf8c3f70u, 0xf800180fu, 0x03020100u, 0xbf810000u};
    ShaderResourceTable table;
    ShaderResource pointer{};
    pointer.cls = ResourceClass::ConstantBuffer;
    pointer.format = DataFormat::Uint32;
    pointer.num_components = 1;
    pointer.stride = 8;
    pointer.size = 8;
    pointer.sgpr_base = 8;
    table.resources = {pointer};
    const auto all = current_guest_memory_table();
    ASSERT_TRUE(all);
    add_guest_memory_table(table, *all, /*to_dispatch*/ false);
    for (uint32_t i = 0; i < table.resources.size(); ++i) table.resources[i].binding = 4 + i;

    BackendDraw draw;
    draw.vs = vs_;
    draw.fs = recompile_fragment(code, std::size(code), &table);
    ASSERT_FALSE(draw.fs.empty());
    EXPECT_TRUE(module_only_reads_guest_buffers(draw.fs));
    draw.ps = &state_;
    draw.vcount = 4;
    draw.indices = {0, 1, 2, 2, 3, 0};
    draw.R = {whole(0, 3, at(kVertices)), whole(1, 4, at(kPointer), 8)};
    FrameResource directory;
    directory.set = 1;
    directory.binding = 5;
    directory.dwords_view = reinterpret_cast<const uint32_t*>(all->directory->data());
    directory.dwords_view_count = all->directory->size() / 4;
    // As the live renderer hands it over: every draw binds the one upload.
    directory.kept_words = guest_table_directory_owner(table.resources[1]);
    EXPECT_EQ(directory.kept_words, all->directory);
    EXPECT_FALSE(guest_table_directory_owner(table.resources[2]));
    const uint64_t uploads = kept_uploads().uploads();
    draw.R.push_back(directory);
    FrameResource memory;
    memory.set = 1;
    memory.binding = 6;
    for (const auto& entry : table.resources[2].table_entries) {
        ShaderResource element = table.resources[2];
        element.gpu_addr = entry.gpu_addr;
        const auto phys = guest_table_element(element);
        if (!phys) FAIL();
        memory.guest_blocks.push_back({*phys, entry.size});
    }
    draw.R.push_back(memory);

    const auto address = reinterpret_cast<uint64_t>(at(kColour));
    std::memcpy(at(kPointer), &address, sizeof address);
    for (const auto& colour :
         {std::array{0.0f, 1.0f, 0.0f, 1.0f}, std::array{1.0f, 0.0f, 1.0f, 1.0f}}) {
        std::memcpy(at(kColour), colour.data(), sizeof colour);
        const float blue[4]{0, 0, 1, 1};
        const auto image = render_draws_rgba({draw}, kSide, kSide, nullptr, blue);
        ASSERT_EQ(image.size(), size_t{kSide} * kSide * 4);
        for (size_t c = 0; c < 4; ++c) EXPECT_EQ(image[c], colour.at(c) * 255.0f) << c;
    }
    EXPECT_EQ(kept_uploads().uploads(), uploads + 1);

    // The colour comes from a dispatch whose result is still kept: the GPU takes it home, for a draw
    // that could have read any of guest memory.
    static uint32_t number;
    number = 0;
    backend_completion_numbers() = {+[](VkCommandBuffer) { return ++number; }, +[](uint32_t) {}};
    const float yellow[4]{1, 1, 0, 1};
    keep_with_gpu(kColour, yellow, sizeof yellow);
    const auto before = host::deferred_guest_result_stats();
    const BackendColorTarget target{78, false, false};
    auto batch = std::make_unique<BackendSubmissionBatch>();
    (void)render_draws_rgba({draw}, kSide, kSide, nullptr, nullptr, false, &target, nullptr,
                            nullptr, nullptr, batch.get(), false);
    EXPECT_EQ(host::deferred_guest_result_stats().home_bytes, before.home_bytes);
    ASSERT_TRUE(defer_backend_submission_batch(std::move(batch)));
    std::vector<uint8_t> pixels;
    std::string error;
    EXPECT_TRUE(
        readback_persistent_color_target(78, kSide, kSide, VK_FORMAT_R8G8B8A8_UNORM, pixels, error))
        << error;
    retire_deferred_backend_submission();
    invalidate_persistent_color_target(78);
    backend_completion_numbers() = {};
    ASSERT_GE(pixels.size(), 4u);
    EXPECT_EQ((std::array{pixels[0], pixels[1], pixels[2]}), (std::array<uint8_t, 3>{255, 255, 0}));
    EXPECT_EQ(host::deferred_guest_result_stats().home_bytes, before.home_bytes)
        << "the CPU copied it";

    // The windows are kept for the next draw, and each call counts as a use of the memory.
    GuestMemoryImport& import = draw_guest_memory(render_vk_ctx());
    const auto windows = import.block_windows(memory.guest_blocks);
    ASSERT_EQ(windows.size(), memory.guest_blocks.size());
    const std::vector<VkDescriptorBufferInfo> first(windows.begin(), windows.end());
    for (size_t i = 0; i < first.size(); ++i) {
        const auto& block = memory.guest_blocks[i];
        const auto one = import.physical_window(block.phys, block.bytes);
        EXPECT_TRUE(first[i].buffer == one.buffer && first[i].offset == one.offset &&
                    first[i].range == block.bytes)
            << i;
    }
    const host::DirectMemoryRun used{
        .addr = 0, .bytes = memory.guest_blocks[0].bytes, .phys = memory.guest_blocks[0].phys};
    in_place_use().settle(1);
    EXPECT_TRUE(in_place_use().newest(std::span(&used, 1)));
    EXPECT_EQ(import.block_windows(memory.guest_blocks).data(), windows.data());
    EXPECT_FALSE(in_place_use().newest(std::span(&used, 1))) << "an open use has no number yet";
    in_place_use().settle(1);
    auto half = memory.guest_blocks;
    for (auto& block : half) block.bytes /= 2;
    const auto halves = import.block_windows(half);
    EXPECT_TRUE(!halves.empty() && halves[0].range == half[0].bytes);

    // Not beside a draw that stores into a copy, which this draw would not look at. A draw that
    // stores into guest memory is no obstacle.
    std::vector<uint32_t> elsewhere(kBytes / 4);
    BackendDraw storing;
    storing.vs = vs_;
    storing.fs = storing_fs_;
    storing.ps = &state_;
    storing.vcount = 4;
    storing.indices = draw.indices;
    const float blue[4]{0, 0, 1, 1};
    for (const bool copied : {true, false}) {
        const auto* target =
            copied ? reinterpret_cast<const uint8_t*>(elsewhere.data()) : at(kStored);
        storing.R = {whole(0, 3, at(kVertices)), whole(1, 4, target)};
        const auto image = render_draws_rgba({storing, draw}, kSide, kSide, nullptr, blue);
        // The last colour of the loop is magenta; what the storing draw paints is green.
        EXPECT_EQ(!image.empty() && image[0] == 255, !copied);
    }
}
