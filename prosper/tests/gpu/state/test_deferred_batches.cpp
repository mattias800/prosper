// Drawing that nobody waited for (#3948): several numbered batches run at once, and what they use is
// neither thrown out nor written over before they are finished. The target cache holds four entries
// here (PROSPER_BACKEND_TARGET_CACHE_COUNT, set by the ctest entry).
#include "fixtures/render_runner.h"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

using namespace prosper::test;

namespace {
constexpr uint32_t kSide = 16;
constexpr VkFormat kFormat = VK_FORMAT_R8G8B8A8_UNORM;
uint32_t next_number;

class DeferredBatches : public testing::Test {
protected:
    void SetUp() override {
        if (!render_vk_ctx().ok) GTEST_SKIP() << "no Vulkan device";
        ASSERT_EQ(persistent_color_target_count_limit(), 4u);
        // One triangle over the whole target, from the vertex number.
        const uint32_t vertex[] = {
            0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u,
            0x7E0C02F2u, 0x10020B01u, 0x08020D01u, 0x10040B02u, 0x08040D02u,
            0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u,
        };
        vs_ = prosper::gpu::recompile_vertex(vertex, std::size(vertex));
        ASSERT_FALSE(vs_.empty());
        state_.topology = 3;
        next_number = 0;
    }
    void TearDown() override {
        retire_deferred_backend_submission();
        backend_completion_numbers() = {};
        for (uint64_t id = 1; id <= 8; ++id) invalidate_persistent_color_target(id);
    }

    static void number_batches() {
        backend_completion_numbers() = {+[](VkCommandBuffer) { return ++next_number; },
                                        +[](uint32_t) {}};
    }

    // A batch of its own that fills target `id` with a red of `red`/255.
    bool fill(uint64_t id, uint32_t red) {
        const uint32_t code[] = {
            0x7e0002ffu, std::bit_cast<uint32_t>(static_cast<float>(red) / 255.0f),
            0x7e020280u, 0x7e040280u,
            0x7e0602f2u, 0xf800000fu,
            0x03020100u, 0xbf810000u};
        BackendDraw draw;
        draw.vs = vs_;
        draw.fs = prosper::gpu::recompile_fragment(code, std::size(code));
        draw.ps = &state_;
        draw.vcount = 3;
        const BackendColorTarget target{id, false, false};
        auto batch = std::make_unique<BackendSubmissionBatch>();
        (void)render_draws_rgba({draw}, kSide, kSide, nullptr, nullptr, false, &target, nullptr,
                                nullptr, nullptr, batch.get(), false);
        batch->add_cleanup([this, id] { finished_.push_back(id); });
        return defer_backend_submission_batch(std::move(batch));
    }

    static int red_of(uint64_t id) {
        std::vector<uint8_t> pixels;
        std::string error;
        return readback_persistent_color_target(id, kSide, kSide, kFormat, pixels, error)
                   ? pixels[0]
                   : (ADD_FAILURE() << id << ": " << error, -1);
    }
    static size_t running() { return deferred_backend_submissions().count.load(); }

    std::vector<uint32_t> vs_;
    prosper::gpu::ResolvedPipelineState state_;
    std::vector<uint64_t> finished_;   // in this order
};

TEST_F(DeferredBatches, NumberedOnesRunBesideEachOtherAndFinishInOrder) {
    number_batches();
    for (uint64_t id = 1; id <= 4; ++id) {
        ASSERT_TRUE(fill(id, 10 * static_cast<uint32_t>(id)));
        EXPECT_LE(running(), kMaxDeferredBackendSubmissions);
        EXPECT_EQ(running() + finished_.size(), id) << "each runs or is finished";
    }
    ASSERT_TRUE(fill(1, 99));   // over the picture of the first
    EXPECT_LE(running(), kMaxDeferredBackendSubmissions);
    EXPECT_EQ(red_of(1), 99);
    for (uint64_t id = 2; id <= 4; ++id) EXPECT_EQ(red_of(id), 10 * static_cast<int>(id));
    EXPECT_TRUE(retire_deferred_backend_submission() || finished_.size() == 5);
    EXPECT_EQ(finished_, (std::vector<uint64_t>{1, 2, 3, 4, 1}));
    EXPECT_FALSE(backend_submission_deferred());
}

TEST_F(DeferredBatches, OneWithoutANumberIsAlone) {
    ASSERT_TRUE(fill(1, 10));
    ASSERT_TRUE(fill(2, 20));
    EXPECT_EQ(running(), 1u);
    retire_unnumbered_backend_submission();
    EXPECT_EQ(running(), 0u);
    number_batches();
    ASSERT_TRUE(fill(3, 30));
    retire_unnumbered_backend_submission();
    EXPECT_EQ(running(), 1u) << "a numbered one stays";
}

TEST_F(DeferredBatches, AFullTargetCacheFinishesThemBeforeItThrowsOneOut) {
    number_batches();
    for (uint64_t id = 1; id <= 7; ++id) ASSERT_TRUE(fill(id, 10 * static_cast<uint32_t>(id)));
    EXPECT_LE(persistent_color_target_cache().size(), 4u) << "older ones went";
    for (uint64_t id = 4; id <= 7; ++id) EXPECT_EQ(red_of(id), 10 * static_cast<int>(id));
    retire_deferred_backend_submission();
    EXPECT_EQ(finished_, (std::vector<uint64_t>{1, 2, 3, 4, 5, 6, 7}));
}

TEST_F(DeferredBatches, AComputeResultFinishesThemOnlyWhenItNeedsANewImage) {
    number_batches();
    ASSERT_TRUE(fill(1, 10));
    const size_t before = running();
    EXPECT_NE(ensure_persistent_color_target_for_compute_overwrite(1, kSide, kSide, kFormat),
              nullptr);
    EXPECT_EQ(running(), before) << "the image is there";
    EXPECT_NE(ensure_persistent_color_target_for_compute_overwrite(8, kSide, kSide, kFormat),
              nullptr);
    EXPECT_EQ(running(), 0u);
}
}   // namespace
