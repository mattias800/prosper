// Which images a dispatch leaves to the next one, and what the executor does when that one cannot take
// them (gpu/execute/result_handover.hpp, #5775). The compute backend here is a stand-in that records
// what it is given; the real one is covered by test_live_compute_deferred_result.
#include "gpu/execute/result_handover.hpp"

#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "host/memory/guest_memory_topology.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace prosper::gpu;
namespace P = prosper::agc::Pm4;

constexpr uint64_t kImage = 0x10000000u, kOther = 0x20000000u;
constexpr uint32_t kSide = 512;   // of 4-byte texels: the smallest image that is handed over

ShaderResource image(uint64_t address) {
    ShaderResource r{};
    r.cls = ResourceClass::StorageImage;
    r.binding = 5;
    r.format = DataFormat::Uint32;
    r.num_components = 1;
    r.width = r.height = kSide;
    r.size = kSide * kSide * 4;
    r.gpu_addr = address;
    return r;
}

ShaderResource buffer(uint64_t address, uint32_t bytes) {
    ShaderResource r{};
    r.cls = ResourceClass::ConstantBuffer;
    r.binding = 2;
    r.size = bytes;
    r.gpu_addr = address;
    return r;
}

ComputeItem item(std::vector<ShaderResource> resources) {
    ComputeItem made;
    made.spirv = {1, 2, 3};
    made.code_addr = 0x7000u;
    ShaderResourceTable table;
    table.resources = std::move(resources);
    made.resources = std::make_shared<ShaderResourceTable>(std::move(table));
    return made;
}

class ImagesTakenOver : public ::testing::Test {
protected:
    // No mapping table here: the addresses are all there is to compare.
    void SetUp() override { prosper::guest_addresses_name_memory() = true; }
    void TearDown() override { prosper::guest_addresses_name_memory() = false; }
    const std::vector<uint64_t> taken_{kImage};
    const std::vector<uint64_t> none_;
};

TEST_F(ImagesTakenOver, TheSameImageThroughTheSameProgram) {
    const auto first = item({image(kImage), buffer(kOther, 64)});
    EXPECT_TRUE(may_leave_images(first));
    EXPECT_EQ(images_taken_over(first, item({image(kImage), buffer(kOther + 64, 64)}), {}), taken_);
}

TEST_F(ImagesTakenOver, NotWhenTheNextOneWritesElsewhereOrSeesItDifferently) {
    const auto first = item({image(kImage)});
    EXPECT_EQ(images_taken_over(first, item({image(kOther)}), {}), none_);
    auto other_view = image(kImage);
    other_view.tile_mode = 27;
    EXPECT_EQ(images_taken_over(first, item({other_view}), {}), none_);
    auto other_order = image(kImage);
    std::swap(other_order.swizzle[0], other_order.swizzle[2]);
    EXPECT_EQ(images_taken_over(first, item({other_order}), {}), none_);
    auto other_program = item({image(kImage)});
    other_program.code_addr = 0x8000u;
    EXPECT_EQ(images_taken_over(first, other_program, {}), none_);
    auto other_module = item({image(kImage)});
    other_module.spirv = {1, 2, 3, 4};
    EXPECT_EQ(images_taken_over(first, other_module, {}), none_);
}

TEST_F(ImagesTakenOver, NotWhenAnotherResourceReadsThoseBytes) {
    const uint64_t last_texel = kImage + uint64_t{kSide} * kSide * 4 - 4;
    const auto first = item({image(kImage)});
    EXPECT_EQ(images_taken_over(first, item({image(kImage), buffer(last_texel, 4)}), {}), none_)
        << "the next dispatch would read an old texel from guest memory";
    EXPECT_EQ(
        images_taken_over(item({image(kImage), buffer(last_texel, 4)}), item({image(kImage)}), {}),
        none_)
        << "two writers of one range";
}

TEST_F(ImagesTakenOver, NotWhenThePreparationReadWhatTheFirstOneWrites) {
    const auto first = item({image(kImage), buffer(kOther, 64)});
    const auto next = item({image(kImage), buffer(kOther + 0x1000, 64)});
    EXPECT_EQ(images_taken_over(first, next, {{0x5000u, 64}}), taken_);
    EXPECT_EQ(images_taken_over(first, next, {{kOther + 32, 4}}), none_)
        << "a descriptor or constant that the first dispatch may replace";
}

TEST_F(ImagesTakenOver, ACompressedImageWhoseControlBytesNobodyElseUses) {
    constexpr uint64_t kPlane = 0x30000000u;
    auto compressed = image(kImage);
    compressed.compression_enabled = true;
    compressed.metadata_addr = kPlane;
    compressed.img_dim = 1;
    compressed.depth = 1;
    compressed.tile_mode = 27;
    const auto first = item({compressed});
    EXPECT_EQ(images_taken_over(first, item({compressed}), {}), taken_);
    EXPECT_EQ(images_taken_over(first, item({image(kImage)}), {}), none_) << "another description";
    EXPECT_EQ(images_taken_over(first, item({compressed}), {{kPlane + 1, 1}}), none_);
    EXPECT_EQ(images_taken_over(first, item({compressed, buffer(kPlane + 1, 4)}), {}), none_);
    EXPECT_EQ(images_taken_over(item({compressed, buffer(kPlane + 1, 4)}), item({compressed}), {}),
              none_);
}

TEST_F(ImagesTakenOver, NotWhenMemoryIsReachedThatTheTableDoesNotName) {
    auto everything = buffer(0, 64);
    everything.guest_table = 1;
    EXPECT_EQ(images_taken_over(item({image(kImage)}), item({image(kImage), everything}), {}),
              none_);
    auto table = buffer(0x40000000u, 64);
    table.table_entries.push_back({});
    EXPECT_EQ(images_taken_over(item({image(kImage)}), item({image(kImage), table}), {}), none_)
        << "its records were copied before the first dispatch ran";
    auto compressed_somewhere = image(kImage);
    compressed_somewhere.metadata_addr = 0x30000000u;   // and not said to be compressed
    EXPECT_FALSE(may_leave_images(item({compressed_somewhere})));
    auto small = image(kImage);
    small.height = kSide / 2;
    small.size /= 2;
    EXPECT_FALSE(may_leave_images(item({small})));
}

// The executor, with a program that stores into the image whose descriptor is in s[0:7].
class HandoverInASubmit : public ::testing::Test {
protected:
    struct Call {
        uint64_t image = 0;
        uint32_t groups = 0;
        bool gives = false, takes = false;
        bool operator==(const Call&) const = default;
    };
    void SetUp() override {
        prosper::register_agc_hle();
        const auto create = prosper::Hle::lookup("f3dg2CSgRKY");
        ASSERT_TRUE(create);
        header_ = {};
        header_.file_header = 0x34333231u;
        header_.version = 0x18;
        header_.sh_registers = registers_;
        header_.shader_size = sizeof(kCode);
        header_.num_sh_registers = 2;
        void* registered = nullptr;
        ASSERT_EQ(create(reinterpret_cast<uint64_t>(&registered),
                         reinterpret_cast<uint64_t>(&header_), reinterpret_cast<uint64_t>(kCode), 0,
                         0, 0),
                  0u);
        one_ = aligned(0);
        two_ = aligned(1);
    }
    void TearDown() override { set_submit_compute({}); }

    uint64_t aligned(size_t which) const {
        const auto start = reinterpret_cast<uint64_t>(memory_.data());
        return ((start + 0xffffu) & ~uint64_t{0xffff}) + which * kImageBytes;
    }
    void dispatch(uint64_t image) {
        GpuState state;
        for (const auto& reg : registers_) state.sh[reg.offset] = reg.value;
        state.sh[P::COMPUTE_NUM_THREAD_X] = 1;
        state.sh[P::COMPUTE_NUM_THREAD_Y] = state.sh[P::COMPUTE_NUM_THREAD_Z] = 1;
        state.sh[P::COMPUTE_PGM_RSRC2] = 8u << P::COMPUTE_PGM_RSRC2_USER_SGPR_SHIFT;
        const uint64_t base = image >> 8;
        const uint32_t words[8] = {static_cast<uint32_t>(base),
                                   static_cast<uint32_t>(base >> 32) | 56u << 20 |
                                       ((kSide - 1) & 3) << 30,
                                   (kSide - 1) >> 2 | (kSide - 1) << 14, 0xfacu | 9u << 28};
        for (uint32_t i = 0; i < 8; ++i) state.sh[P::COMPUTE_USER_DATA_0 + i] = words[i];
        GpuState::Dispatch d;
        d.threads_x = d.threads_y = d.threads_z = 1;
        d.command_order = 10 * (submit_.dispatches.size() + 1);
        d.state = std::make_shared<GpuState>(state);
        submit_.sh = state.sh;
        submit_.dispatches.push_back(std::move(d));
    }
    // `backend` says whether the dispatch runs; it is told how many calls came before.
    std::vector<Call> run(const std::function<bool(size_t, const ComputeItem&)>& backend) {
        std::vector<Call> calls;
        set_submit_compute([&](const std::vector<ComputeItem>& items) {
            const ComputeItem& i = items.at(0);
            EXPECT_EQ(i.resources->resources.size(), 1u);
            calls.push_back({i.resources->resources.at(0).gpu_addr, i.launch.groups_x,
                             i.gives != nullptr, i.takes && i.takes->outstanding()});
            return backend(calls.size() - 1, i);
        });
        execute_nonrender_submit_work(submit_, 5775);
        return calls;
    }
    static bool runs(const ComputeItem& i) {
        if (i.takes && i.takes->left) i.takes->taken = true;
        if (i.gives) i.gives->left = true;
        return true;
    }

    // v4 = v5 = 0; image_store v0 at (v4, v5), s[0:7]
    alignas(256) static constexpr uint32_t kCode[] = {0x7e080280u, 0x7e0a0280u, 0xf0200f08u,
                                                      0x00000004u, 0xbf810000u};
    static constexpr size_t kImageBytes = size_t{kSide} * kSide * 4;
    ShaderReg registers_[2] = {{P::COMPUTE_PGM_LO, 0}, {P::COMPUTE_PGM_HI, 0}};
    AgcShaderHeader header_{};
    std::vector<uint8_t> memory_ = std::vector<uint8_t>(3 * kImageBytes);
    uint64_t one_ = 0, two_ = 0;
    GpuState submit_;
};

TEST_F(HandoverInASubmit, OnlyTheLastOfARunKeepsItsWriteBack) {
    for (int i = 0; i < 3; ++i) dispatch(one_);
    dispatch(two_);
    const auto calls = run([](size_t, const ComputeItem& i) { return runs(i); });
    EXPECT_EQ(calls, (std::vector<Call>{{one_, 1, true, false},
                                        {one_, 1, true, true},
                                        {one_, 1, false, true},
                                        {two_, 1, false, false}}));
}

TEST_F(HandoverInASubmit, AFailedTakerFindsTheImageInGuestMemoryAndRunsAgain) {
    dispatch(one_);
    dispatch(one_);
    const auto calls = run([](size_t n, const ComputeItem& i) { return n == 1 ? false : runs(i); });
    EXPECT_EQ(calls, (std::vector<Call>{{one_, 1, true, false},
                                        {one_, 1, false, true},
                                        {one_, 0, false, true},   // the write-back alone
                                        {one_, 1, false, false}}));
}

TEST_F(HandoverInASubmit, NothingIsTakenFromADispatchThatFailed) {
    dispatch(one_);
    dispatch(one_);
    const auto calls = run([](size_t n, const ComputeItem& i) { return n == 0 ? false : runs(i); });
    EXPECT_EQ(calls, (std::vector<Call>{{one_, 1, true, false}, {one_, 1, false, false}}));
}

TEST_F(HandoverInASubmit, ABackendThatWritesEverythingAtOnceNeedsNothingMore) {
    dispatch(one_);
    dispatch(one_);
    const auto calls = run([](size_t, const ComputeItem&) { return true; });
    EXPECT_EQ(calls, (std::vector<Call>{{one_, 1, true, false}, {one_, 1, false, false}}));
}
}   // namespace
