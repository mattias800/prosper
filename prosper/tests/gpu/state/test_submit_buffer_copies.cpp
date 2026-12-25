// One copy of a large guest buffer serves every pass of a submit (fixtures/submit_buffer_copies.h):
// real draws read their vertices from it, and every way it can go out of date is tried.
#include "fixtures/render_runner.h"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <functional>
#include <iterator>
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
        const float blue[4]{0, 0, 1, 1};
        const auto image = render_draws_rgba({draw}, kSide, kSide, nullptr, blue);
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
