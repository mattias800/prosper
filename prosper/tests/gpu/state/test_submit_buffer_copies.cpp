// One copy of a large guest buffer serves every pass of a submit (fixtures/submit_buffer_copies.h):
// real draws read their vertices from it, and the ways it can go out of date are tried. The scan of
// a depth array's guest layers (fixtures/depth_array_guest_scan.h) is kept by the same journal.
#include "fixtures/render_runner.h"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "hle/dispatch/dispatch.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::test;

namespace {
constexpr uint32_t kSide = 16;
constexpr size_t kWords = SubmitBufferCopies::kMinBytes / 4;

class SubmitBufferCopiesTest : public testing::Test {
protected:
    void SetUp() override {
        // Vertex: v3 = 0, v4 = 1.0; buffer_load_format_xy v[1:2] by vertex index; export position.
        const uint32_t vertex[]{0x7e060280u, 0x7e0802f2u, 0xe0042000u, 0x80020100u,
                                0xf80008cfu, 0x04030201u, 0xbf810000u};
        const uint32_t fragment[]{0x7e000280u, 0x7e0202f2u, 0x7e040280u, 0x7e0602f2u,   // green
                                  0xf800180fu, 0x03020100u, 0xbf810000u};
        ShaderResourceTable table;
        ShaderResource buffer{};
        buffer.cls = ResourceClass::VertexBuffer;
        buffer.format = DataFormat::Float32;
        buffer.num_components = 2;
        buffer.binding = 3;
        buffer.stride = 8;
        buffer.sgpr_base = 8;
        table.resources.push_back(buffer);
        vs_ = recompile_vertex(vertex, std::size(vertex), &table);
        fs_ = recompile_fragment(fragment, std::size(fragment));
        state_.topology = 3;
        ASSERT_FALSE(vs_.empty() || fs_.empty());
        show(true);
        before_ = submit_buffer_copies().stats();
    }

    // The quad covers the target, or lies far outside it.
    void show(bool visible, size_t first_word = 0) {
        const float bias = visible ? 0.f : 10.f;
        const float at[]{-1, -1, -1, 1, 1, 1, 1, -1};
        for (size_t i = 0; i < 8; ++i)
            guest_[first_word + i] = std::bit_cast<uint32_t>(at[i] + bias);
    }

    // One pass of its own that reads `words` words from `first_word`: is the target green?
    bool green(size_t first_word = 0, size_t words = kWords) {
        BackendDraw draw;
        draw.vs = vs_;
        draw.fs = fs_;
        draw.ps = &state_;
        draw.vcount = 4;
        draw.indices = {0, 1, 2, 2, 3, 0};
        FrameResource r;
        r.binding = 3;
        r.set = 0;
        r.dwords_view = guest_.data() + first_word;
        r.dwords_view_count = words;
        r.buffer_identity = r.direct_guest_buffer_addr =
            reinterpret_cast<uint64_t>(guest_.data() + first_word);
        draw.R.push_back(std::move(r));
        draw.R.insert(draw.R.end(), fragment_resources_.begin(), fragment_resources_.end());
        const float blue[4]{0, 0, 1, 1};
        std::vector<BackendDraw> draws{draw};
        if (second_window_) {   // the same pass also reads an overlapping window
            auto& other = draws.emplace_back(draw).R[0];
            other.dwords_view = guest_.data() + second_window_;
            other.buffer_identity = other.direct_guest_buffer_addr =
                reinterpret_cast<uint64_t>(other.dwords_view);
        }
        const auto image = render_draws_rgba(draws, kSide, kSide, nullptr, blue);
        EXPECT_EQ(image.size(), size_t{kSide} * kSide * 4);
        return !image.empty() && image[1] > 247 && image[2] < 8;
    }

    static void submit(const std::function<void()>& passes) {
        GpuState::Draw at;
        at.command_order = 1;
        GpuState state;
        state.draws = {at};
        execute_ordered_items(
            plan_submit_operations(state), {DrawItem{}}, {},
            [&](const std::vector<DrawItem>&, uint32_t, uint32_t) {
                passes();
                return std::vector<uint8_t>(4);
            },
            [](const std::vector<ComputeItem>&) { return true; }, 1, 1);
    }
    uint64_t copied() const { return submit_buffer_copies().stats().copied - before_.copied; }
    uint64_t reused() const { return submit_buffer_copies().stats().reused - before_.reused; }

    std::vector<uint32_t> guest_ = std::vector<uint32_t>(kWords * 2);
    std::vector<uint32_t> vs_, fs_;
    std::vector<FrameResource> fragment_resources_;
    size_t second_window_ = 0;
    ResolvedPipelineState state_;
    SubmitBufferCopies::Stats before_;
};
}   // namespace

TEST_F(SubmitBufferCopiesTest, LaterPassesOfASubmitUseTheSameCopy) {
    submit([&] {
        for (int pass = 0; pass < 4; ++pass) EXPECT_TRUE(green());
    });
    EXPECT_EQ(copied(), 1u);
    EXPECT_EQ(reused(), 3u);
}

TEST_F(SubmitBufferCopiesTest, AWriteOfTheSubmitMakesANewCopy) {
    submit([&] {
        EXPECT_TRUE(green());
        show(false);
        notify_guest_gpu_write(reinterpret_cast<uint64_t>(guest_.data()) + 8, 4);
        EXPECT_FALSE(green()) << "drawn with the vertices from before the write";
        // A write beside the buffer does not count.
        notify_guest_gpu_write(reinterpret_cast<uint64_t>(guest_.data() + kWords), 64);
        EXPECT_FALSE(green());
    });
    EXPECT_EQ(copied(), 2u);
    EXPECT_EQ(reused(), 1u);
}

// The guest writes the buffer between two submits and tells nobody.
TEST_F(SubmitBufferCopiesTest, TheNextSubmitCopiesAgain) {
    submit([&] { EXPECT_TRUE(green()); });
    show(false);
    submit([&] { EXPECT_FALSE(green()) << "drawn with the previous submit's vertices"; });
    EXPECT_EQ(copied(), 2u);
    EXPECT_EQ(reused(), 0u);
}

TEST_F(SubmitBufferCopiesTest, APartOfACopiedBufferIsReadAtItsOwnPlace) {
    submit([&] {
        EXPECT_TRUE(green(0, kWords * 2));
        show(false, 1024);
        notify_guest_gpu_write(reinterpret_cast<uint64_t>(guest_.data() + 1024), 32);
        EXPECT_TRUE(green(0, kWords * 2));
        EXPECT_FALSE(green(1024)) << "read from the start of the larger buffer";
        EXPECT_TRUE(green(0));
    });
    EXPECT_EQ(copied(), 2u);
    EXPECT_EQ(reused(), 2u);
}

TEST_F(SubmitBufferCopiesTest, OutsideASubmitNothingIsReused) {
    EXPECT_TRUE(green());
    show(false);
    EXPECT_FALSE(green());
    EXPECT_EQ(copied() + reused(), 0u);
}

TEST_F(SubmitBufferCopiesTest, AScannedDepthLayerIsReadAgainOnlyAfterAWrite) {
    constexpr uint32_t kLayerSide = 64;
    constexpr size_t kLayerWords = size_t{kLayerSide} * kLayerSide;
    std::ranges::fill(guest_, 0x3f800000u);
    DepthArrayGuestScanMemo memo;
    const auto scan = [&](uint32_t expected) {
        memo.drop_changed();   // what the renderer does at the start of a callback
        DepthArrayGuestSource source;
        source.layer_stride = kLayerWords * 4;
        source.memo = &memo;
        std::vector<DepthArrayGuestLayer> layers;
        std::string error;
        const BackendPersistentResourceGuard guard;
        ASSERT_TRUE(collect_depth_array_guest_layers(reinterpret_cast<uint64_t>(guest_.data()),
                                                     kLayerSide, kLayerSide, 0, 2, source, layers,
                                                     error))
            << error;
        ASSERT_EQ(layers.size(), 2u);
        EXPECT_TRUE(layers[1].uniform);
        EXPECT_EQ(layers[1].word, expected);
    };
    submit([&] {
        scan(0x3f800000u);
        scan(0x3f800000u);
        EXPECT_EQ(memo.scans, 2u) << "two layers, each once";
        std::fill_n(guest_.begin() + ptrdiff_t{kLayerWords}, kLayerWords, 0u);
        notify_guest_gpu_write(reinterpret_cast<uint64_t>(guest_.data() + kLayerWords), 16);
        scan(0u);
        EXPECT_EQ(memo.scans, 3u) << "only the written layer";
    });
    std::ranges::fill(guest_, 0x3f000000u);
    submit([&] { scan(0x3f000000u); });
    EXPECT_EQ(memo.scans, 5u);
}

// A pass that reads overlapping windows of an arena copies their union; the next pass takes it too.
TEST_F(SubmitBufferCopiesTest, OverlappingWindowsOfOnePassAreOneCopy) {
    second_window_ = kWords / 2;
    show(false, 0);
    show(true, second_window_);
    submit([&] {
        EXPECT_TRUE(green()) << "the second window has the visible quad";
        EXPECT_EQ(copied(), 1u);
        EXPECT_TRUE(green());
        EXPECT_EQ(copied(), 1u);
        EXPECT_EQ(reused(), 1u);
        show(false, second_window_);
        notify_guest_gpu_write(reinterpret_cast<uint64_t>(guest_.data() + second_window_), 64);
        EXPECT_FALSE(green());
        EXPECT_EQ(copied(), 2u);
    });
}

// The pass that writes a buffer gets copies of its own: its store must not land in the copy the other
// passes of the submit read.
TEST_F(SubmitBufferCopiesTest, APassThatWritesABufferKeepsItsOwnCopy) {
    // v0 = 0, v1 = 10.0; buffer_store_dword v1, v0, s[8:11] idxen; then green.
    const uint32_t code[]{0x7e000280u, 0x7e0202ffu, 0x41200000u, 0xe0702000u,
                          0x80020100u, 0x7e000280u, 0x7e0202f2u, 0x7e040280u,
                          0x7e0602f2u, 0xf800180fu, 0x03020100u, 0xbf810000u};
    ShaderResourceTable table;
    ShaderResource out{};
    out.cls = ResourceClass::ConstantBuffer;
    out.format = DataFormat::Uint32;
    out.num_components = 1;
    out.binding = 4;
    out.stride = 4;
    out.sgpr_base = 8;
    table.resources.push_back(out);
    const auto writer = recompile_fragment(code, std::size(code), &table);
    ASSERT_FALSE(writer.empty());
    EXPECT_FALSE(module_only_reads_guest_buffers(writer));
    EXPECT_TRUE(module_only_reads_guest_buffers(vs_));
    EXPECT_TRUE(module_only_reads_guest_buffers(fs_));
    submit([&] {
        EXPECT_TRUE(green());
        EXPECT_EQ(copied(), 1u);
        const auto reader = std::exchange(fs_, writer);
        FrameResource r;
        r.binding = 4;
        r.set = 1;   // the pixel stage
        r.dwords_view = guest_.data();
        r.dwords_view_count = kWords;
        r.buffer_identity = r.direct_guest_buffer_addr = reinterpret_cast<uint64_t>(guest_.data());
        fragment_resources_ = {r};
        EXPECT_TRUE(green());
        EXPECT_EQ(copied() + reused(), 1u) << "the writing pass took part";
        fs_ = reader;
        fragment_resources_.clear();
        EXPECT_TRUE(green());
        EXPECT_EQ(reused(), 1u);
    });
}

// The guest may map one physical range at two addresses, and write through the other one.
TEST_F(SubmitBufferCopiesTest, AWriteThroughAnotherMappingMakesANewCopy) {
    prosper::register_builtin_hle();
    const auto call = [](const char* name, auto... args) {
        const auto fn = prosper::Hle::lookup(prosper::nid_hash(name));
        const std::array<uint64_t, 6> a{static_cast<uint64_t>(args)...};
        return fn ? fn(a[0], a[1], a[2], a[3], a[4], a[5]) : ~uint64_t{0};
    };
    constexpr uint64_t kBytes = 0x10000;
    uint64_t physical = 0;
    std::array<uint64_t, 3> view{};
    ASSERT_EQ(call("sceKernelAllocateDirectMemory", 0, 0x200000000ull, kBytes * 2, kBytes, 0,
                   reinterpret_cast<uintptr_t>(&physical)),
              0u);
    for (size_t i = 0; i < view.size(); ++i)
        ASSERT_EQ(call("sceKernelMapDirectMemory", reinterpret_cast<uintptr_t>(&view.at(i)), kBytes,
                       2, 0, physical + (i == 2 ? kBytes : 0), kBytes),
                  0u);
    GuestGpuWriteQuery other{}, alias{}, numeric{};
    submit([&] {
        auto at = guest_gpu_write_snapshot();
        const auto start = at;
        notify_guest_gpu_write(view[2], 64);
        other = guest_gpu_memory_writes_since(at, view[0], kBytes);
        notify_guest_gpu_write(view[1] + 0x100, 64);
        alias = guest_gpu_memory_writes_since(at, view[0], kBytes);
        numeric = guest_gpu_writes_since(start, view[0], kBytes);
    });
    EXPECT_EQ(other, GuestGpuWriteQuery::Unchanged);
    EXPECT_EQ(numeric, GuestGpuWriteQuery::Unchanged) << "the addresses alone do not show it";
    EXPECT_EQ(alias, GuestGpuWriteQuery::Overlap);
    for (const uint64_t address : view) call("sceKernelMunmap", address, kBytes);
    call("sceKernelReleaseDirectMemory", physical, kBytes * 2);
}
