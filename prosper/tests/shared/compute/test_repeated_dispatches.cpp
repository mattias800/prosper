// Dispatches that would change nothing are not run again (shared/compute/repeated_dispatches.hpp,
// shared/live/dispatch_repeats.hpp): what counts as the same dispatch, and on a real GPU that the
// guest finds the same bytes as if every one had run.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "shared/compute/repeated_dispatches.hpp"
#include "shared/live/dispatch_repeats.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace prosper::frontend;
using Buffers = std::vector<DispatchBufferState>;

TEST(RepeatedDispatches, TheSameStartRepeatsAndAnyOtherDoesNot) {
    RepeatedDispatches known;
    std::vector<uint8_t> small{1, 2, 3, 4}, other{1, 2, 3, 5};
    const Buffers start{{7, {}}, {0, small}};
    EXPECT_FALSE(known.repeats("a", start));
    known.changed_nothing("a", RepeatedDispatches::copy(start));
    EXPECT_TRUE(known.repeats("a", start));
    EXPECT_FALSE(known.repeats("b", start)) << "another program, address or constant";
    EXPECT_FALSE(known.repeats("a", Buffers{{8, {}}, {0, small}}));
    EXPECT_FALSE(known.repeats("a", Buffers{{7, {}}, {0, other}}));
    EXPECT_FALSE(known.repeats("a", Buffers{{0, small}, {7, {}}}));
    EXPECT_FALSE(known.repeats("a", Buffers{{7, {}}}));
    EXPECT_TRUE(known.repeats("a", start)) << "a look changes nothing";
}

TEST(RepeatedDispatches, TheOldestIsForgottenFirst) {
    const std::vector<uint8_t> bytes(100);
    const Buffers buffers{{0, bytes}};
    RepeatedDispatches known(250);
    for (const char* key : {"a", "b"})
        known.changed_nothing(key, RepeatedDispatches::copy(buffers));
    EXPECT_TRUE(known.repeats("a", buffers));
    known.changed_nothing("c", RepeatedDispatches::copy(buffers));
    EXPECT_LE(known.bytes(), 250u);
    EXPECT_FALSE(known.repeats("b", buffers));
    EXPECT_TRUE(known.repeats("a", buffers));
    EXPECT_TRUE(known.repeats("c", buffers));

    RepeatedDispatches few(1000, 2);
    for (const char* key : {"a", "b", "c"}) EXPECT_FALSE(few.repeats(key, buffers));
    EXPECT_EQ(few.size(), 2u);
}

TEST(RepeatedDispatches, OneThatNeverRepeatsIsSeldomCopied) {
    RepeatedDispatches known;
    int copies = 0;
    for (uint8_t i = 0; i < 100; ++i) {
        const std::vector<uint8_t> bytes{i};
        const Buffers buffers{{0, bytes}};
        EXPECT_FALSE(known.repeats("a", buffers));
        if (!known.worth_copying("a")) continue;
        ++copies;
        known.changed_nothing("a", RepeatedDispatches::copy(buffers));
    }
    EXPECT_GE(copies, 5);
    EXPECT_LE(copies, 12);

    EXPECT_FALSE(known.repeats("b", Buffers{}));
    EXPECT_FALSE(known.worth_copying("b")) << "it may never come again";
    EXPECT_FALSE(known.repeats("b", Buffers{}));
    EXPECT_TRUE(known.worth_copying("b"));
}

TEST(RepeatedDispatches, ManyThatComeOnceTakeBoundedMemory) {
    RepeatedDispatches known(1000);
    for (int i = 0; i < 1000; ++i) known.repeats(std::string(50, 'k') + std::to_string(i), {});
    EXPECT_LE(known.bytes(), 1000u);
    EXPECT_GT(known.size(), 10u);
}

// out[0] += in[0], on four words.
constexpr uint32_t kAccumulate[] = {0x7e080280u, 0xe00c2000u, 0x80000004u, 0xe00c2000u, 0x80010504u,
                                    0xbf8c0000u, 0x4a000b00u, 0x4a020d01u, 0x4a040f02u, 0x4a061103u,
                                    0xe01c2000u, 0x80010004u, 0xbf810000u};

// Buffers whose bytes are compared, and buffers that the cache keeps and numbers.
class RepeatedOnTheGpu : public testing::TestWithParam<uint32_t> {
protected:
    void SetUp() override {
        execute_live_compute_items({});
        if (!live_compute_storage_image_device().initialized) GTEST_SKIP() << "no Vulkan device";
        in_.assign(GetParam() / 4, 0);
        out_.resize(GetParam() / 4);
        std::iota(out_.begin(), out_.end(), 100u);
        expected_ = out_;
    }
    static uint64_t skipped() { return DispatchRepeatCensus::get().skipped.load(); }

    // The dispatch, and whether it was skipped. What the guest finds has to be right either way.
    bool run() { return run(in_); }
    bool run(const std::vector<uint32_t>& in) {
        using namespace prosper::gpu;
        ShaderResourceTable table;
        for (uint32_t binding = 0; binding < 2; ++binding) {
            ShaderResource r{};
            r.cls = ResourceClass::ConstantBuffer;
            r.format = DataFormat::Uint32;
            r.num_components = 4;
            r.binding = binding;
            r.sgpr_base = static_cast<int>(binding * 4);
            r.stride = 16;
            r.gpu_addr = reinterpret_cast<uint64_t>((binding ? out_ : in).data());
            r.size = GetParam();
            table.resources.push_back(r);
        }
        ComputeShaderConfig config;
        config.local_x = 1;
        config.user_sgprs.resize(16);
        config.user_sgprs[15] = constant_;
        ComputeItem item;
        item.spirv = recompile_compute(kAccumulate, std::size(kAccumulate), &table, config);
        item.user_sgprs = config.user_sgprs;
        item.code_addr = 0x4ea7;
        item.resources = std::make_shared<ShaderResourceTable>(table);
        item.launch.threads_x = item.launch.threads_y = item.launch.threads_z = 1;
        item.launch.local_x = item.launch.local_y = item.launch.local_z = 1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        EXPECT_FALSE(item.spirv.empty());
        const uint64_t before = skipped();
        EXPECT_TRUE(execute_live_compute_items({item}));
        for (size_t i = 0; i < 4; ++i) expected_[i] += in[i];
        // Not EXPECT_EQ, which would print megabytes.
        const auto wrong = std::mismatch(out_.begin(), out_.end(), expected_.begin());
        EXPECT_TRUE(wrong.first == out_.end()) << "word " << wrong.first - out_.begin();
        return skipped() != before;
    }
    bool settles() {   // it is skipped, once enough runs have shown that it changes nothing
        for (int i = 0; i < 12; ++i)
            if (run()) return true;
        return false;
    }

    uint32_t constant_ = 0;
    std::vector<uint32_t> in_, out_, expected_;
};

TEST_P(RepeatedOnTheGpu, OneThatChangesNothingIsRunNoMore) {
    EXPECT_FALSE(run());
    ASSERT_TRUE(settles());
    EXPECT_TRUE(run());
}

TEST_P(RepeatedOnTheGpu, OneThatChangesItsOutputAlwaysRuns) {
    in_[2] = 3;
    for (int i = 0; i < 12; ++i) EXPECT_FALSE(run()) << i;
}

TEST_P(RepeatedOnTheGpu, ItRunsAgainAfterAnInputChanged) {
    ASSERT_TRUE(settles());
    in_[1] = 5;
    EXPECT_FALSE(run());
    in_[1] = 0;
    EXPECT_FALSE(run()) << "its output is another one now";
    EXPECT_TRUE(settles());
}

TEST_P(RepeatedOnTheGpu, ItRunsAgainAfterItsOutputWasOverwritten) {
    ASSERT_TRUE(settles());
    out_[0] = expected_[0] = 77;
    EXPECT_FALSE(run());
    out_.back() = expected_.back() = 78;
    EXPECT_FALSE(run());
    EXPECT_TRUE(settles());
}

// Only the GPU writes the output here, so nothing but the number of its contents tells of it.
TEST_P(RepeatedOnTheGpu, ItRunsAgainAfterAnotherDispatchWroteItsOutput) {
    ASSERT_TRUE(settles());
    std::vector<uint32_t> other(in_.size(), 0);
    for (int i = 0; i < 6; ++i) run(other);
    EXPECT_TRUE(run()) << "the other one changed nothing";
    other[3] = 9;
    EXPECT_FALSE(run(other));
    EXPECT_FALSE(run());
    EXPECT_TRUE(settles());
}

TEST_P(RepeatedOnTheGpu, AnotherConstantIsAnotherDispatch) {
    ASSERT_TRUE(settles());
    constant_ = 1;
    EXPECT_FALSE(run());
}

INSTANTIATE_TEST_SUITE_P(SmallAndCached, RepeatedOnTheGpu,
                         testing::Values(256u, 256u * 1024, 8u << 20));

}   // namespace
