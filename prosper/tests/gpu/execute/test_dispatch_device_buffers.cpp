// The device copies that compute shaders work on instead of host buffers
// (shared/live/dispatch_device_buffers.hpp): which buffers get one, when it is filled again, and on
// a real GPU that a dispatch reads and leaves exactly the bytes it would without them.
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "shared/live/dispatch_device_buffers.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <vector>

namespace {

using namespace prosper::frontend;
constexpr VkDeviceSize kMiB = VkDeviceSize{1} << 20;

VkBuffer fake(uintptr_t id) {
    return reinterpret_cast<VkBuffer>(id);
}

// A device that has no memory left. Copies that exist already stay usable.
struct NoMemory {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memory{};
    DeviceMemoryBackoff device_memory_backoff{.skip = 1000};
    static VkDeviceMemory allocate_memory(VkDeviceSize, uint32_t) { return VK_NULL_HANDLE; }
    static void release_memory(VkDeviceMemory) {}
    static void retire_chained(bool) {}
    bool completion_unproven = false;
};

class DeviceBufferPlan : public ::testing::Test {
protected:
    static CachedDeviceCopy existing(VkDeviceSize bytes, bool current) {
        return {.storage = {.buffer = fake(0x20), .bytes = bytes}, .current = current};
    }
    static DispatchDeviceBinding whole(VkDeviceSize bytes, CachedDeviceCopy* copy, bool writable) {
        return {.host = fake(0x10),
                .bytes = bytes,
                .host_bytes = bytes,
                .cached = copy,
                .writable = writable};
    }
    VkBuffer planned(DispatchDeviceBinding binding) {
        std::vector<DispatchDeviceBinding> bindings{binding};
        plan_ = {};
        EXPECT_TRUE(plan_.plan(gpu_, shared_, 256, bindings));
        return bindings[0].shader_buffer;
    }
    NoMemory gpu_;
    DeviceBuffer shared_;
    DispatchDeviceBuffers plan_;
};

TEST_F(DeviceBufferPlan, ACopyIsTrustedOnlyAfterTheDispatchCompleted) {
    CachedDeviceCopy copy = existing(kMiB, true);
    EXPECT_EQ(planned(whole(kMiB, &copy, true)), fake(0x20));
    EXPECT_FALSE(copy.current) << "the dispatch may fail and leave anything behind";
    plan_.completed();
    EXPECT_TRUE(copy.current);
}

TEST_F(DeviceBufferPlan, ALargeInputIsCopiedWhenItIsUsedAgainUnchanged) {
    CachedDeviceCopy copy = existing(8 * kMiB, false);
    DispatchDeviceBinding input = whole(8 * kMiB, &copy, false);
    EXPECT_EQ(planned(input), fake(0x10));
    EXPECT_FALSE(copy.current);
    input.unchanged = true;
    EXPECT_EQ(planned(input), fake(0x20));
    plan_.completed();
    input.unchanged = false;
    EXPECT_EQ(planned(input), fake(0x20)) << "the copy still matches, whatever the caller knows";
}

TEST_F(DeviceBufferPlan, AVeryLargeOutputStaysInHostMemoryAndEndsTheCopy) {
    const VkDeviceSize bytes = DispatchDeviceBuffers::kWritableBytes + 16;
    CachedDeviceCopy copy = existing(bytes, true);
    EXPECT_EQ(planned(whole(bytes, &copy, true)), fake(0x10));
    plan_.completed();
    EXPECT_FALSE(copy.current) << "the shader wrote the host buffer only";
}

TEST_F(DeviceBufferPlan, EveryWindowOfAWrittenBufferIsInTheSamePlace) {
    for (const bool large : {true, false}) {
        SCOPED_TRACE(large);
        const VkDeviceSize bytes = large ? DispatchDeviceBuffers::kWritableBytes + 16 : 8 * kMiB;
        // The reader comes first. On its own it would use a current copy, or wait for its second use.
        CachedDeviceCopy copy = existing(bytes, large);
        std::vector<DispatchDeviceBinding> bindings{whole(bytes, &copy, false),
                                                    whole(bytes, &copy, true)};
        DispatchDeviceBuffers plan;
        EXPECT_TRUE(plan.plan(gpu_, shared_, 256, bindings));
        EXPECT_EQ(bindings[0].shader_buffer, fake(large ? 0x10 : 0x20));
        EXPECT_EQ(bindings[1].shader_buffer, bindings[0].shader_buffer);
        plan.completed();
        EXPECT_EQ(copy.current, !large);
    }
}

TEST_F(DeviceBufferPlan, WithoutDeviceMemoryTheWindowInHostMemoryIsBound) {
    CachedDeviceCopy none;
    EXPECT_EQ(planned(whole(4096, &none, true)), fake(0x10));
    std::vector<DispatchDeviceBinding> bindings{whole(4096, nullptr, true)};
    bindings[0].offset = 512;
    DispatchDeviceBuffers plan;
    EXPECT_TRUE(plan.plan(gpu_, shared_, 256, bindings));
    EXPECT_EQ(bindings[0].shader_buffer, fake(0x10));
    EXPECT_EQ(bindings[0].shader_offset, 512u);
}

TEST_F(DeviceBufferPlan, ABlockTheGpuMayStillUseIsNeitherGrownNorDestroyed) {
    shared_.buffer = fake(0x30);
    shared_.bytes = kMiB;
    EXPECT_EQ(planned(whole(kMiB, nullptr, false)), fake(0x30));
    gpu_.completion_unproven = true;
    EXPECT_EQ(planned(whole(2 * kMiB, nullptr, false)), fake(0x10));
    EXPECT_EQ(shared_.buffer, fake(0x30));
}

// No shader can be given memory in several pieces, so it gets its place before the others do, and the
// dispatch cannot run without one.
TEST_F(DeviceBufferPlan, MemoryInPiecesAlwaysWorksOnACopy) {
    const prosper::gpu::GuestMemoryWindow window{
        fake(0x40), VK_NULL_HANDLE, 64, {{fake(0x40), 64, 0, kMiB}, {fake(0x41), 0, kMiB, kMiB}}};
    const auto planned_with = [&](VkDeviceSize room) {
        shared_.buffer = room ? fake(0x30) : VK_NULL_HANDLE;
        shared_.bytes = room;
        std::vector<DispatchDeviceBinding> bindings{
            whole(DispatchDeviceBuffers::kSharedBytes - kMiB, nullptr, false),
            {.host = fake(0x40),
             .guest = true,
             .scattered = &window,
             .offset = 64,
             .bytes = 2 * kMiB,
             .host_bytes = 2 * kMiB,
             .writable = true}};
        DispatchDeviceBuffers plan;
        const bool ok = plan.plan(gpu_, shared_, 256, bindings);
        if (ok) {
            EXPECT_EQ(bindings[1].shader_buffer, fake(0x30));
            EXPECT_EQ(bindings[0].shader_buffer, fake(0x10)) << "both do not fit";
            EXPECT_FALSE(plan.has_results()) << "the CPU copies nothing home";
        }
        return ok;
    };
    EXPECT_TRUE(planned_with(DispatchDeviceBuffers::kSharedBytes));
    EXPECT_FALSE(planned_with(0));
}

TEST_F(DeviceBufferPlan, OnlyACopyOfTheWholeResultCanBeLeftToTheComparison) {
    CachedDeviceCopy copy = existing(8 * kMiB, true);
    EXPECT_EQ(planned(whole(8 * kMiB, &copy, true)), fake(0x20));
    EXPECT_FALSE(plan_.leave_to_comparison(fake(0x10), 4 * kMiB)) << "part of it would be lost";
    EXPECT_FALSE(plan_.leave_to_comparison(fake(0x11), 8 * kMiB)) << "nothing is copied there";
    EXPECT_TRUE(plan_.leave_to_comparison(fake(0x10), 8 * kMiB));
    EXPECT_FALSE(plan_.leave_to_comparison(fake(0x10), 8 * kMiB)) << "no copy is left";
    plan_.completed();

    EXPECT_EQ(planned(whole(8 * kMiB, &copy, false)), fake(0x20));
    EXPECT_FALSE(plan_.leave_to_comparison(fake(0x10), 8 * kMiB)) << "an input is not a result";
}

// out[0] += in[0], on four words. Everything else in the buffers has to stay as it is.
constexpr uint32_t kAccumulate[] = {0x7e080280u,   // v4 = 0
                                    0xe00c2000u, 0x80000004u,   // v0..3 = in[0]
                                    0xe00c2000u, 0x80010504u,   // v5..8 = out[0]
                                    0xbf8c0000u,   // wait for the loads
                                    0x4a000b00u, 0x4a020d01u,
                                    0x4a040f02u, 0x4a061103u,   // v0..3 += v5..8
                                    0xe01c2000u, 0x80010004u,   // out[0] = v0..3
                                    0xbf810000u};

class DeviceBufferDispatch : public ::testing::TestWithParam<uint32_t> {
protected:
    void SetUp() override {
        const uint32_t words = GetParam() / 4;
        in_.resize(words);
        out_.resize(words);
        for (uint32_t i = 0; i < words; ++i) {
            in_[i] = i * 7 + 1;
            out_[i] = i ^ 0x5a5a5a5au;
        }
        expected_ = out_;
    }
    void TearDown() override { gpu_retile_device_output_failure_for_test() = false; }

    void dispatch() { add(in_, out_, expected_); }
    // to[0] += from[0]
    void add(std::vector<uint32_t>& from, std::vector<uint32_t>& to,
             std::vector<uint32_t>& expected) {
        using namespace prosper::gpu;
        auto table = std::make_shared<ShaderResourceTable>();
        for (uint32_t binding = 0; binding < 2; ++binding) {
            auto& guest = binding ? to : from;
            ShaderResource r{};
            r.cls = ResourceClass::ConstantBuffer;
            r.format = DataFormat::Uint32;
            r.num_components = 4;
            r.binding = binding;
            r.sgpr_base = binding * 4;
            r.stride = 16;
            r.gpu_addr = reinterpret_cast<uint64_t>(guest.data());
            r.size = static_cast<uint32_t>(guest.size() * 4);
            table->resources.push_back(r);
        }
        ComputeShaderConfig config;
        config.local_x = 1;
        config.user_sgprs.resize(8);
        ComputeItem item;
        item.spirv = recompile_compute(kAccumulate, std::size(kAccumulate), table.get(), config);
        ASSERT_FALSE(item.spirv.empty());
        item.resources = table;
        item.user_sgprs = config.user_sgprs;
        item.code_addr = 0x5641300;
        item.launch.threads_x = item.launch.threads_y = item.launch.threads_z = 1;
        item.launch.local_x = item.launch.local_y = item.launch.local_z = 1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        item.submit_no = item.dispatch_index = ++count_;
        for (int i = 0; i < 4; ++i) expected[i] += from[i];
        ASSERT_TRUE(execute_live_compute_items({item}));
        // Not EXPECT_EQ, which would print megabytes.
        const auto wrong = std::mismatch(to.begin(), to.end(), expected.begin());
        EXPECT_TRUE(wrong.first == to.end())
            << "dispatch " << count_ << ", word " << wrong.first - to.begin();
    }
    void guest_writes(std::vector<uint32_t>& buffer, size_t word, uint32_t value) {
        buffer[word] = value;
        if (&buffer == &out_) expected_[word] = value;
    }

    std::vector<uint32_t> in_, out_, expected_;
    uint64_t count_ = 0;
};

TEST_P(DeviceBufferDispatch, SeesEveryGuestWriteAndPublishesEveryResult) {
    const uint64_t before = dispatch_device_buffer_stats().dispatches;
    for (int i = 0; i < 3; ++i) dispatch();
    guest_writes(in_, 1, 1000);
    dispatch();
    guest_writes(out_, 2, 5);
    guest_writes(out_, out_.size() - 1, 6);
    dispatch();
    dispatch();
    guest_writes(in_, 0, 77);
    guest_writes(out_, 0, 78);
    dispatch();
    // Read off the device itself, not off the production rule.
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(
        static_cast<VkPhysicalDevice>(live_compute_physical_device_for_test()), &properties);
    if (properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
        GTEST_SKIP() << "this GPU shares its memory with the host; the bytes were checked";
    EXPECT_EQ(dispatch_device_buffer_stats().dispatches - before, count_);
}

// Adding zero repeats the result, so after a while no copy of it is made. Every change after that has
// to arrive all the same, whoever makes it.
TEST_P(DeviceBufferDispatch, PublishesAChangeAfterResultsThatStayedTheSame) {
    const auto add_each_time = [&](uint32_t value) {
        for (size_t word = 0; word < 4; ++word) guest_writes(in_, word, value);
    };
    const auto uncopied = [] { return dispatch_device_buffer_stats().uncopied_bytes.load(); };
    const uint64_t before = uncopied();
    add_each_time(0);
    for (int i = 0; i < 4; ++i) dispatch();
    const uint64_t repeated = uncopied() - before;
    add_each_time(3);
    dispatch();   // changed, though the last one was not
    dispatch();   // changed again
    add_each_time(0);
    for (int i = 0; i < 3; ++i) dispatch();
    guest_writes(out_, out_.size() - 1, 6);   // the guest changes what the comparison goes by
    dispatch();
    add_each_time(1);
    dispatch();

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(
        static_cast<VkPhysicalDevice>(live_compute_physical_device_for_test()), &properties);
    if (properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU || GetParam() < kMiB)
        GTEST_SKIP() << "every result was copied here; the bytes were checked";
    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(
        static_cast<VkPhysicalDevice>(live_compute_physical_device_for_test()), &memory);
    if (compared_buffer_minimum_mib(true, memory) > 1)
        GTEST_SKIP()
            << "the host reaches too little of this card's memory to compare results there";
    EXPECT_GE(repeated, GetParam()) << "a repeated result was copied every time";
}

// The next result is the previous one again, but the guest changed the buffer in between, and a
// dispatch that only read it has already brought the change to the GPU.
TEST_P(DeviceBufferDispatch, ARepeatedResultReplacesWhatTheGuestWroteInBetween) {
    for (const bool other_words_differ : {false, true}) {
        SCOPED_TRACE(other_words_differ);
        for (size_t word = 0; word < 4; ++word) guest_writes(in_, word, 0);
        for (int i = 0; i < 4; ++i) dispatch();
        guest_writes(out_, 0, out_[0] - 5);
        if (other_words_differ) guest_writes(out_, out_.size() - 1, out_.back() + 1);
        std::vector<uint32_t> reader(out_.size(), 1), expected(reader);
        add(out_, reader, expected);
        guest_writes(in_, 0, 5);
        dispatch();
        dispatch();
    }
}

TEST_P(DeviceBufferDispatch, MayMoveFromHostToDeviceMemoryAtAnyDispatch) {
    gpu_retile_device_output_failure_for_test() = true;
    dispatch();
    guest_writes(in_, 3, 9);
    dispatch();
    gpu_retile_device_output_failure_for_test() = false;
    dispatch();
    guest_writes(out_, 3, 4);
    dispatch();
}

INSTANTIATE_TEST_SUITE_P(Sizes, DeviceBufferDispatch,
                         ::testing::Values(256u, 256u << 10, 2u << 20, 6u << 20));

}   // namespace
