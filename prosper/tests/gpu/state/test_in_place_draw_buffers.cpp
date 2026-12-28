// Draws read large guest buffers where they are (fixtures/draw_guest_memory.h): what the GPU sees
// then, and which passes still work on a copy.
#include "fixtures/deferred_result_mapping.hpp"
#include "fixtures/render_runner.h"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "host/memory/direct_memory_export.hpp"
#include "shared/compute/host_buffer_census.hpp"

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
namespace host = prosper::host;

namespace {
constexpr uint32_t kSide = 16;
constexpr size_t kBytes = 8192;   // over 4 KiB: smaller ones are hashed, which reads them too
constexpr uint64_t kVertices = 0x10040;   // not page-aligned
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
    bool green(bool stores = false, uint32_t first_vertex = 0) const {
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
        if (stores) draw.R.push_back(whole(1, 4, at(0x30000)));
        const float blue[4]{0, 0, 1, 1};
        const auto image = render_draws_rgba({draw}, kSide, kSide, nullptr, blue);
        EXPECT_EQ(image.size(), size_t{kSide} * kSide * 4);
        return !image.empty() && image[1] > 247 && image[2] < 8;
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

// What such a pass stores may overlap what it reads, so all of it works on copies.
TEST_F(InPlaceDrawBuffers, APassThatStoresWorksOnCopies) {
    const uint64_t before = in_place();
    EXPECT_TRUE(green(true));
    EXPECT_EQ(in_place(), before);
}

// Silent Hill 2 draws from a 576 MiB geometry pool, Syberia from one of 122 MiB. A draw copies 64 MiB
// of a buffer at most; bound in place, it has all of it.
TEST_F(InPlaceDrawBuffers, ALargeBufferHasNoCeiling) {
    constexpr uint64_t kPastTheCopy = kLargestCopiedDrawBuffer + 0x1000;
    std::memcpy(at(kLarge + kPastTheCopy), kCovers.data(), sizeof kCovers);
    const uint64_t before = in_place();
    EXPECT_TRUE(green(false, kPastTheCopy / sizeof(float[2])));
    EXPECT_GT(in_place(), before);
    // A pass that stores works on copies, and says that it cut this one.
    EXPECT_FALSE(green(true, kPastTheCopy / sizeof(float[2])));
}
