// Compute buffers bound over the guest's own pages (gpu/memory/guest_memory_import_vk.hpp): what the
// guest wrote is what the shader reads, what the shader writes is what the guest reads through every
// view, and nobody who holds a copy of those bytes is left believing it.
#include "fixtures/deferred_result_mapping.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "host/memory/deferred_guest_result.hpp"
#include "host/memory/direct_memory_export.hpp"
#include "shared/compute/in_place_windows.hpp"
#include "shared/live/discrete_compute_memory.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#if defined(__linux__) || defined(_WIN32)
#include <array>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace prosper::gpu;
namespace host = prosper::host;
namespace live = prosper::frontend;

namespace {
constexpr uint32_t kBytes = 4096;
constexpr uint64_t kSource = 0x10040, kTarget = 0x20080;   // not page-aligned
constexpr uint64_t kMapped = 16 * prosper::test::DeferredResultMapping::kGuestPage;

// v4 = 0; buffer_load_format_xyzw v[0:3] from s[0:3]; buffer_store_format_xyzw to s[8:11].
constexpr uint32_t kCopyFourWords[] = {0x7e080280u, 0xe00c2000u, 0x80000004u, 0xbf8c3f70u,
                                       0xe01c2000u, 0x80020004u, 0xbf810000u};

ShaderResource buffer(uint32_t binding, uint32_t sgpr, const uint8_t* guest) {
    ShaderResource r{};
    r.cls = ResourceClass::ConstantBuffer;
    r.format = DataFormat::Uint32;
    r.num_components = 4;
    r.binding = binding;
    r.sgpr_base = static_cast<int>(sgpr);
    r.stride = 16;
    r.gpu_addr = reinterpret_cast<uint64_t>(guest);
    r.size = kBytes;
    return r;
}

ComputeItem copy_item(const uint8_t* from, const uint8_t* to) {
    ShaderResourceTable table;
    table.resources = {buffer(0, 0, from), buffer(1, 8, to)};
    ComputeShaderConfig config;
    config.local_x = 1;
    config.user_sgprs.resize(16);
    ComputeItem item;
    item.spirv = recompile_compute(kCopyFourWords, std::size(kCopyFourWords), &table, config);
    item.user_sgprs = config.user_sgprs;
    item.code_addr = 0x1a11;
    item.resources = std::make_shared<ShaderResourceTable>(table);
    item.launch.threads_x = item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.local_x = item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    return item;
}

using Words = std::array<uint32_t, 4>;
Words words_at(const uint8_t* bytes) {
    Words words{};
    std::memcpy(words.data(), bytes, sizeof words);
    return words;
}

const GuestMemoryWindow kSomeWindow{reinterpret_cast<VkBuffer>(uint64_t{1}), VK_NULL_HANDLE, 0};

class InPlaceGuestBuffers : public testing::Test {
protected:
    void SetUp() override {
        if (!host::direct_memory_export_available()) GTEST_SKIP() << "no access to /dev/udmabuf";
        ASSERT_TRUE(memory.ok());
        live::execute_live_compute_items({});
        ASSERT_TRUE(live::live_compute_storage_image_device().initialized);
        // The first window of a run decides whether this device can import at all. Across a bus the
        // first result, and then one in 64, goes through the CPU, which looks whether it changed.
        for (uint32_t i = 0; i < 3 && !per_dispatch; ++i) {
            put(kSource, {11 + i % 2, 22, 33, 44});
            const uint64_t before = live::live_compute_in_place_buffers();
            ASSERT_TRUE(dispatch());
            per_dispatch = live::live_compute_in_place_buffers() - before;
        }
        put(kSource, {11, 22, 33, 44});
        ASSERT_TRUE(dispatch());
        if (!per_dispatch) GTEST_SKIP() << "this device does not import guest memory";
        // Across a bus the GPU copies: the output, but no input that nobody is writing.
        EXPECT_LE(per_dispatch, 2u);
    }
    uint8_t* at(uint64_t offset, int view = 0) const { return memory.view(view) + offset; }
    void put(uint64_t offset, const Words& words) const {
        std::memcpy(at(offset), words.data(), sizeof words);
    }
    bool dispatch() const {
        const ComputeItem item = copy_item(at(kSource), at(kTarget));
        return !item.spirv.empty() && live::execute_live_compute_items({item});
    }
    prosper::test::DeferredResultMapping memory{kMapped};
    uint64_t per_dispatch = 0;   // buffers that are windows of guest memory
};
}   // namespace

// A copied output puts its whole range back afterwards, over whatever was stored in place there.
TEST(InPlaceWindows, AnOutputUnderACopiedOneIsCopiedToo) {
    const GuestMemoryWindow window = kSomeWindow;
    const auto kept = [&](std::vector<live::InPlaceBinding> bindings) {
        live::drop_overwritten_windows(bindings);
        std::string text;
        for (const auto& binding : bindings) text += binding.window ? 'w' : '-';
        return text;
    };
    constexpr uint64_t a = 0x10000000, k = 0x1000;
    EXPECT_EQ(kept({{a, 4 * k, true, {}}, {a + 2 * k, k, true, window}}), "--");
    EXPECT_EQ(kept({{a + 2 * k, k, true, window}, {a, 4 * k, true, {}}}), "--");
    // Giving one up can leave another one under a copy.
    EXPECT_EQ(
        kept(
            {{a + 3 * k, 4 * k, true, window}, {a, 4 * k, true, {}}, {a + 6 * k, k, true, window}}),
        "---");
    // Side by side, a copied input, and an input in place do no harm.
    EXPECT_EQ(kept({{a, 4 * k, true, {}}, {a + 4 * k, k, true, window}}), "-w");
    EXPECT_EQ(kept({{a, 4 * k, false, {}}, {a + 2 * k, k, true, window}}), "-w");
    EXPECT_EQ(kept({{a, 4 * k, true, {}}, {a + 2 * k, k, false, window}}), "-w");
    // An input and an output of one range share one buffer.
    EXPECT_EQ(
        kept({{a, 4 * k, true, {}}, {a + 2 * k, k, false, window}, {a + 2 * k, k, true, window}}),
        "---");
}

// Loads by address need every output where the guest has it, except one whose bytes they cannot use.
TEST(InPlaceWindows, OnlyACompressedImageMayBeACopyBesideLoadsByAddress) {
    prosper::gpu::GuestMemoryImport none;
    prosper::gpu::SpirvDescriptorBinding stored;
    stored.kind = prosper::gpu::SpirvDescriptorKind::StorageBuffer;
    stored.readable = stored.writable = stored.atomic_access = true;
    prosper::gpu::ShaderResource image;
    image.cls = prosper::gpu::ResourceClass::StorageImage;
    image.format = prosper::gpu::DataFormat::Uint32;
    image.num_components = 1;
    image.img_dim = 1;
    image.width = image.height = 256;
    image.depth = 1;
    image.gpu_addr = 0x10000000;
    image.size = 256 * 256 * 4;
    image.tile_mode = 27;
    image.compression_enabled = true;
    image.metadata_addr = 0x20000000;
    ASSERT_TRUE(prosper::gpu::shader_resource_supports_atomic_image_buffer(image));
    const auto missed = [&](const prosper::gpu::ShaderResource& output) {
        const std::vector bindings{live::in_place_binding(none, stored, output, true)};
        return live::output_loads_would_miss(bindings, {output}) != nullptr;
    };
    EXPECT_FALSE(missed(image));
    image.compression_enabled = false;
    EXPECT_TRUE(missed(image)) << "no window can be had here";
    // The array of all memory is not an output that works on a copy, also where a part has no window.
    const std::array<prosper::host::DirectMemoryRun, 1> run = {
        {{0x4000'0000, prosper::host::kDirectMemoryExportStep, 0}}};
    prosper::gpu::ShaderResourceTable table;
    prosper::gpu::add_guest_memory_table(
        table, *prosper::gpu::build_guest_memory_table(run, run[0].bytes));
    prosper::gpu::ShaderResource element =
        *prosper::gpu::guest_table_resource(table, prosper::gpu::GuestTableResource::Memory);
    element.gpu_addr = element.table_entries[0].gpu_addr;
    element.size = element.table_entries[0].size;
    ASSERT_TRUE(prosper::gpu::guest_table_element(element));
    EXPECT_FALSE(missed(element));
}

// Across a bus a window saves something for an output and for an input that is still being written.
// The driver is asked for no other.
TEST(InPlaceWindows, OnlyRangesWorthACopyGetAWindow) {
    constexpr uint64_t a = 0x10000000, k = 0x1000, m = 0x100000;
    const auto range = [](uint64_t addr, uint64_t bytes, bool writable, bool possible = true) {
        return live::InPlaceBinding{addr, bytes, writable, {}, "", possible};
    };
    uint64_t refused = 0;   // what the driver does not import
    const auto taken = [&](std::vector<live::InPlaceBinding> bindings) {
        live::ResultHistory history;
        for (const auto& binding : bindings) history.seen(binding.addr, binding.bytes, false);
        size_t asked = 0, got = 0;
        live::take_windows_worth_copying(
            bindings, history,
            [&](uint64_t addr, uint64_t bytes) { return addr <= a && a < addr + bytes; },
            [&](uint64_t addr, uint64_t) {
                ++asked;
                const bool refuse = addr == refused;
                got += !refuse;
                return refuse ? GuestMemoryWindow{} : kSomeWindow;
            });
        std::string text;
        for (const auto& binding : bindings) text += binding.window ? 'w' : '-';
        EXPECT_EQ(asked, got + (refused ? 1 : 0)) << text;
        EXPECT_LE(got, static_cast<size_t>(std::ranges::count(text, 'w'))) << text;
        return text;
    };
    EXPECT_EQ(taken({range(a, k, false), range(a + k, k, false), range(a + 2 * k, k, true)}),
              "w-w");
    EXPECT_EQ(taken({range(a, k, true, false)}), "-") << "not plain guest bytes";
    EXPECT_EQ(taken({range(a, 32 * m, true), range(a + 64 * m, 33 * m, true)}), "w-");
    // Together they have to fit into one block.
    EXPECT_EQ(taken({range(a, 32 * m, true), range(a + 32 * m, 17 * m, true),
                     range(a + 64 * m, 16 * m, true)}),
              "w-w");
    // Two outputs that overlap would bring back stale bytes of each other; one range does not.
    EXPECT_EQ(taken({range(a + 8 * k, 4 * k, true), range(a + 10 * k, 4 * k, true)}), "--");
    EXPECT_EQ(taken({range(a + 8 * k, 4 * k, true), range(a + 8 * k, 4 * k, true)}), "ww");
    EXPECT_EQ(taken({range(a + 8 * k, 4 * k, true), range(a + 10 * k, 4 * k, true, false)}), "--");
    // One of the two bindings of a range has to be compared, so both keep to a copy.
    EXPECT_EQ(taken({range(a, k, true), range(a, k, true, false)}), "--");
    EXPECT_EQ(taken({range(a, k, true, false), range(a, k, true)}), "--");
    refused = a + 4 * k;
    EXPECT_EQ(taken({range(a + 4 * k, k, true), range(a + 5 * k, k, true)}), "-w");
}

// Only what was measured is on without a switch: shaders on unified memory with a dma-buf, copies on a
// card with an address.
TEST(InPlaceWindows, WhatGuestMemoryIsUsedFor) {
    using enum host::DirectMemoryExportKind;
    using prosper::gpu::guest_memory_use;
    using Use = prosper::gpu::GuestMemoryUse;
    VkPhysicalDeviceProperties card{}, unified{};
    card.deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    unified.deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    EXPECT_EQ(guest_memory_use(unified, DmaBuf), Use::Shaders);
    EXPECT_EQ(guest_memory_use(unified, Address), Use::None);
    EXPECT_EQ(guest_memory_use(unified, None), Use::None);
    EXPECT_EQ(guest_memory_use(card, Address), Use::Copies);
    EXPECT_EQ(guest_memory_use(card, DmaBuf), Use::None);
    EXPECT_EQ(guest_memory_use(card, None), Use::None);
}

// An import is not counted as memory that prosper took.
TEST(InPlaceWindows, AnImportTakesNoNewMemory) {
    using prosper::gpu::imports_memory;
    VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    EXPECT_FALSE(imports_memory(info));
    VkImportMemoryHostPointerInfoEXT address{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    info.pNext = &dedicated;
    EXPECT_FALSE(imports_memory(info));
    dedicated.pNext = &address;
    EXPECT_TRUE(imports_memory(info));
}

// The CPU looks at a result until it sees one that changed something, and then at one in 64.
TEST(InPlaceWindows, AResultThatRepeatsIsStillCompared) {
    live::ResultHistory history;
    EXPECT_FALSE(history.may_go_unseen(0x1000, 64)) << "nothing is known";
    history.seen(0x1000, 64, true);
    EXPECT_FALSE(history.may_go_unseen(0x1000, 64));
    history.seen(0x1000, 64, false);
    EXPECT_FALSE(history.may_go_unseen(0x1000, 128)) << "another range";
    for (uint32_t i = 0; i < live::ResultHistory::kUnseen; ++i)
        ASSERT_TRUE(history.may_go_unseen(0x1000, 64)) << i;
    EXPECT_FALSE(history.may_go_unseen(0x1000, 64));

    // An input and an output of one range get one answer, and count once.
    history.seen(0x1000, 64, false);
    for (uint32_t i = 0; i <= live::ResultHistory::kUnseen; ++i) {
        std::vector<live::InPlaceBinding> both(2, {0x1000, 64, true, {}, "", true});
        live::take_windows_worth_copying(
            both, history, [](uint64_t, uint64_t) { return false; },
            [](uint64_t, uint64_t) { return kSomeWindow; });
        EXPECT_EQ(static_cast<bool>(both[0].window), i < live::ResultHistory::kUnseen) << i;
        EXPECT_EQ(static_cast<bool>(both[0].window), static_cast<bool>(both[1].window)) << i;
    }
}

// What the guest keeps beside the words that a shader stores is still there, in every link.
TEST_F(InPlaceGuestBuffers, NeighboursOfAStoredWordSurvive) {
    put(kTarget + 16, {71, 72, 73, 74});
    put(kTarget - 16, {61, 62, 63, 64});
    put(kTarget + kBytes, {81, 82, 83, 84});
    put(kSource, {1, 1, 2, 3});
    ASSERT_TRUE(dispatch());
    EXPECT_EQ(words_at(at(kTarget)), (Words{1, 1, 2, 3}));
    EXPECT_EQ(words_at(at(kTarget + 16)), (Words{71, 72, 73, 74}));
    EXPECT_EQ(words_at(at(kTarget - 16)), (Words{61, 62, 63, 64}));
    EXPECT_EQ(words_at(at(kTarget + kBytes)), (Words{81, 82, 83, 84}));
}

// The shader has stored by the time a later step fails. Whoever holds a copy must still hear of it.
TEST_F(InPlaceGuestBuffers, AFailureAfterTheDispatchStillTells) {
    const auto snapshot = guest_gpu_write_snapshot();
    put(kSource, {9, 9, 9, 9});
    live::live_compute_fail_next_buffer_readback_for_test();
    EXPECT_FALSE(dispatch());
    EXPECT_EQ(words_at(at(kTarget)), (Words{9, 9, 9, 9}));
    EXPECT_NE(guest_gpu_writes_since(snapshot, reinterpret_cast<uint64_t>(at(kTarget)), kBytes),
              GuestGpuWriteQuery::Unchanged);
}

// Dispatches that run back to back: each reads what the one before it wrote, and nobody waited.
TEST_F(InPlaceGuestBuffers, AChainOfDispatchesPassesItsResultOn) {
    live::set_live_compute_chain_on_own_device_for_test(true);
    put(kSource, {21, 22, 23, 24});
    const uint64_t before = live::live_compute_chained_dispatches();
    constexpr uint64_t kStep = 0x2000;
    constexpr int kLinks = 40;   // more than may be outstanding
    const uint64_t looked_at = per_dispatch == 2 ? 0 : 3;   // the first of a target, and one in 64
    for (int i = 0; i < kLinks; ++i) {
        const uint64_t from = i ? kTarget + (i % 2) * kStep : kSource;
        ComputeItem item = copy_item(at(from), at(kTarget + ((i + 1) % 2) * kStep));
        item.may_be_chained = true;
        ASSERT_TRUE(live::execute_live_compute_items({item}));
    }
    live::set_live_compute_chain_on_own_device_for_test(false);
    EXPECT_GE(live::live_compute_chained_dispatches(), before + kLinks - looked_at);
    ASSERT_TRUE(guest_readable(reinterpret_cast<uint64_t>(at(kTarget)), 16)) << "waits";
    EXPECT_EQ(words_at(at(kTarget)), (Words{21, 22, 23, 24}));
    live::retire_chained_live_compute();
    EXPECT_EQ(host::g_pending_gpu_writes.load(), 0u);
}

// The guest names one piece of memory by two addresses. The second dispatch must not read it through the
// other one before the first, which nobody waits for, has stored there.
TEST_F(InPlaceGuestBuffers, AChainMayReadThroughAnotherView) {
    struct Chaining {
        Chaining() { live::set_live_compute_chain_on_own_device_for_test(true); }
        ~Chaining() {
            live::set_live_compute_chain_on_own_device_for_test(false);
            live::retire_chained_live_compute();
        }
    } const chaining;
    constexpr uint64_t kLast = kTarget + 0x4000;
    for (uint32_t i = 1; i <= 50; ++i) {
        put(kSource, {i, i, i, i});
        ComputeItem first = copy_item(at(kSource), at(kTarget));
        ComputeItem second = copy_item(at(kTarget, 1), at(kLast));
        first.may_be_chained = second.may_be_chained = true;
        ASSERT_TRUE(live::execute_live_compute_items({first, second}));
        ASSERT_TRUE(guest_readable(reinterpret_cast<uint64_t>(at(kLast, 1)), 16)) << "waits";
        ASSERT_EQ(words_at(at(kLast, 1)), (Words{i, i, i, i}));
    }
}

// The caller did not say that it can go on, so the result is there on return.
TEST_F(InPlaceGuestBuffers, WithoutPermissionNothingIsChained) {
    live::set_live_compute_chain_on_own_device_for_test(true);
    const uint64_t before = live::live_compute_chained_dispatches();
    EXPECT_TRUE(dispatch());
    live::set_live_compute_chain_on_own_device_for_test(false);
    EXPECT_EQ(live::live_compute_chained_dispatches(), before);
}

TEST_F(InPlaceGuestBuffers, WritesReachEveryView) {
    EXPECT_EQ(words_at(at(kTarget)), (Words{11, 22, 33, 44}));
    EXPECT_EQ(words_at(at(kTarget, 1)), (Words{11, 22, 33, 44}));
    EXPECT_EQ(words_at(at(kTarget + 16)), Words{}) << "a word the shader did not store";
    put(kSource, {5, 6, 7, 8});   // no notice of any kind: the guest just stores
    ASSERT_TRUE(dispatch());
    EXPECT_EQ(words_at(at(kTarget, 1)), (Words{5, 6, 7, 8}));
}

// A result kept with the GPU is not in the pages yet. The shader has to see it anyway.
TEST_F(InPlaceGuestBuffers, AShaderReadsAResultThatIsStillKept) {
    auto kept = std::make_shared<std::vector<uint8_t>>(16 * 4096);
    const Words words{101, 102, 103, 104};
    std::memcpy(kept->data() + kSource % 4096, words.data(), sizeof words);
    const uint64_t page = reinterpret_cast<uint64_t>(at(kSource)) & ~uint64_t{4095};
    ASSERT_NE(host::defer_guest_result({page, kept->size(), kept->data(), kept, kept->size()}), 0u);
    ASSERT_TRUE(dispatch());
    EXPECT_EQ(words_at(at(kTarget)), words);
}

TEST_F(InPlaceGuestBuffers, AnyoneWatchingTheOutputHearsOfIt) {
    auto watch = host::GuestWriteWatch::create(reinterpret_cast<uint64_t>(at(kTarget)), kBytes);
    ASSERT_TRUE(watch);
    const auto snapshot = guest_gpu_write_snapshot();
    put(kSource, {1, 2, 3, 4});
    ASSERT_TRUE(dispatch());
    EXPECT_NE(watch.query(), host::GuestWriteWatchQuery::Unchanged);
    EXPECT_NE(guest_gpu_writes_since(snapshot, reinterpret_cast<uint64_t>(at(kTarget)), kBytes),
              GuestGpuWriteQuery::Unchanged);
    EXPECT_EQ(words_at(at(kTarget)), (Words{1, 2, 3, 4}));
}

// The renderer keeps a depth image through a pass that stores the metadata it already had, and only
// a copy shows that nothing changed. GTA V's lit scene is lost otherwise.
TEST_F(InPlaceGuestBuffers, AnOutputOverDepthMetadataIsComparedWithWhatWasThere) {
    const auto target = reinterpret_cast<uint64_t>(at(kTarget));
    std::vector<std::string> told;
    set_guest_gpu_write_observer([&](uint64_t addr, uint64_t, const char* origin) {
        if (addr == target) told.emplace_back(origin);
    });
    set_retained_depth_metadata_query([&](uint64_t addr, uint64_t bytes) {
        return addr < target + kBytes && target < addr + bytes;
    });
    const uint64_t before = live::live_compute_in_place_buffers();
    const bool same = dispatch();
    const auto told_same = std::exchange(told, {});
    put(kSource, {3, 1, 4, 1});
    const bool other = dispatch();
    set_retained_depth_metadata_query({});
    set_guest_gpu_write_observer({});

    ASSERT_TRUE(same && other);
    EXPECT_EQ(live::live_compute_in_place_buffers(), before + 2 * (per_dispatch - 1))
        << "the inputs only";
    ASSERT_EQ(told_same.size(), 1u);
    EXPECT_EQ(told_same[0], "gpu-preserving");
    ASSERT_FALSE(told.empty());
    EXPECT_NE(told.back(), "gpu-preserving");
    EXPECT_EQ(words_at(at(kTarget)), (Words{3, 1, 4, 1}));
}

// Released memory reads zero for its next tenant, and the GPU still works on the tenant's pages.
TEST_F(InPlaceGuestBuffers, ReleasedMemoryStaysTheSamePages) {
    uint64_t phys = 0;
    ASSERT_TRUE(
        host::guest_range_in_direct_memory(reinterpret_cast<uint64_t>(at(0)), kMapped, phys));
    EXPECT_EQ(phys, prosper::test::DeferredResultMapping::kPhys);
#if defined(_WIN32)
    ASSERT_TRUE(memory.overwrite_backing(0, kMapped, 0));   // as the kernel library does it there
#else
    host::zero_direct_memory(host::direct_memory_backing().fd, phys, kMapped);
#endif
    EXPECT_EQ(words_at(at(kTarget)), Words{});
    ASSERT_TRUE(dispatch());
    EXPECT_EQ(words_at(at(kTarget)), Words{});
    put(kSource, {9, 8, 7, 6});
    ASSERT_TRUE(dispatch());
    EXPECT_EQ(words_at(at(kTarget)), (Words{9, 8, 7, 6}));
}

// The guest mapped its array in pieces, and both buffers lie across a seam. A shader is given a sparse
// buffer, and the GPU copies piece by piece. A device that can do neither leaves it to the CPU; the
// result is the same.
TEST_F(InPlaceGuestBuffers, MemoryMappedInPiecesIsBoundAsTheGuestSeesIt) {
    constexpr uint64_t kPage = prosper::test::DeferredResultMapping::kGuestPage;
    uint8_t* shuffled = memory.map([](uint64_t page) { return page ^ 3u; });
    ASSERT_NE(shuffled, nullptr);
    uint8_t *const from = shuffled + 2 * kPage - 8, *const to = shuffled + 6 * kPage - 4;
    const auto run = [&](const Words& words) {
        std::memcpy(from, words.data(), sizeof words);
        std::memset(to + sizeof words, 0x5a, sizeof words);   // which the shader does not store
        const ComputeItem item = copy_item(from, to);
        const uint64_t before = live::live_compute_in_place_buffers();
        EXPECT_FALSE(item.spirv.empty());
        EXPECT_TRUE(live::execute_live_compute_items({item}));
        EXPECT_EQ(words_at(to), words);
        EXPECT_EQ(words_at(to + sizeof words)[3], 0x5a5a5a5au);
        return live::live_compute_in_place_buffers() - before;
    };
    run({13, 14, 15, 16});   // across a bus the CPU looks at the first result
    const bool copies_only =
        live::gpu_copies_guest_memory_for_test(reinterpret_cast<uint64_t>(to), sizeof(Words));
    // Without room on the card nothing is bound in pieces, and the dispatch still runs. Only the first
    // time in a process: the room stays.
    static bool has_room = false;
    live::gpu_retile_device_output_failure_for_test().store(true);
    const uint64_t without_room = run({21, 22, 23, 24});
    if (copies_only && !std::exchange(has_room, true)) EXPECT_EQ(without_room, 0u);
    live::gpu_retile_device_output_failure_for_test().store(false);
    const uint64_t bound = run({1, 2, 3, 4});
    EXPECT_EQ(run({5, 6, 7, 8}), bound);
    // Shuffled page 5 is page 6, and 6 is 5: each word went to the page the guest has there.
    EXPECT_EQ(words_at(at(6 * kPage + kPage - 4))[0], 5u);
    EXPECT_EQ(words_at(at(5 * kPage))[0], 6u);

    // Other memory at the same addresses: the views that were bound before show the old pages.
    ASSERT_TRUE(memory.remap(shuffled + 6 * kPage, 9));
    EXPECT_EQ(run({9, 10, 11, 12}), bound);
    EXPECT_EQ(words_at(at(9 * kPage))[0], 10u);
    EXPECT_EQ(words_at(at(5 * kPage))[0], 6u) << "the page that is gone from there keeps its words";

    // Nobody waits for such a dispatch either, and a reader still gets the result.
    if (bound) {
        live::set_live_compute_chain_on_own_device_for_test(true);
        const uint64_t before = live::live_compute_chained_dispatches();
        put(kSource, {17, 18, 19, 20});
        ComputeItem item = copy_item(at(kSource), to);
        item.may_be_chained = true;
        EXPECT_TRUE(live::execute_live_compute_items({item}));
        EXPECT_EQ(live::live_compute_chained_dispatches(), before + 1);
        live::set_live_compute_chain_on_own_device_for_test(false);
        EXPECT_TRUE(guest_readable(reinterpret_cast<uint64_t>(to), 16)) << "waits";
        EXPECT_EQ(words_at(to), (Words{17, 18, 19, 20}));
        live::retire_chained_live_compute();
    }
    memory.unmap_pages(shuffled);
    if (!bound && !copies_only) GTEST_SKIP() << "this device binds no sparse buffers";
    EXPECT_EQ(bound, per_dispatch);
}

// Two pages of the array are one page of memory: only the CPU copies them back in a known order.
TEST_F(InPlaceGuestBuffers, APageThatTheGuestSeesTwiceIsLeftToTheCpu) {
    constexpr uint64_t kPage = prosper::test::DeferredResultMapping::kGuestPage;
    uint8_t* doubled = memory.map([](uint64_t page) { return page == 9 ? 11 : page ^ 3; });
    ASSERT_NE(doubled, nullptr);
    prosper::gpu::GuestMemoryImport none;
    EXPECT_FALSE(none.copy_window(reinterpret_cast<uint64_t>(doubled), kPage));
    const auto page = [&](uint64_t n) { return reinterpret_cast<uint64_t>(doubled) + n * kPage; };
    EXPECT_FALSE(live::gpu_copies_guest_memory_for_test(page(8), kPage + 64))
        << "8 and 9 are the same";
    if (live::gpu_copies_guest_memory_for_test(reinterpret_cast<uint64_t>(at(0)), 128)) {
        // A CPU store into a page waits for the work that uses it (in_place_use.hpp).
        auto& uses = prosper::gpu::in_place_use();
        const auto newest = [&](uint64_t n) {
            return uses.newest(prosper::gpu::direct_memory_behind(page(n), 64));
        };
        EXPECT_EQ(
            uses.newest(prosper::gpu::direct_memory_behind(reinterpret_cast<uint64_t>(at(0)), 128)),
            std::nullopt);
        uses.settle(0);
        EXPECT_NE(newest(9), std::nullopt);
        EXPECT_TRUE(live::gpu_copies_guest_memory_for_test(page(9), kPage + 64))
            << "9 and 10 differ, and lie apart";
        EXPECT_EQ(newest(9), std::nullopt);
        EXPECT_EQ(newest(10), std::nullopt);
        EXPECT_NE(newest(4), std::nullopt) << "nobody asked for that one";
    }
    memory.unmap_pages(doubled);
}

// A copy that begins and ends inside pieces.
TEST(InPlaceWindows, ACopyIsSplitWhereTheMemoryIs) {
    const auto name = [](uintptr_t id) { return reinterpret_cast<VkBuffer>(id); };
    const auto runs = [](const GuestMemoryWindow& window, VkDeviceSize begin, VkDeviceSize size) {
        std::vector<std::array<uint64_t, 4>> found;
        for_window_runs(
            window, begin, size,
            [&](VkBuffer buffer, VkDeviceSize offset, VkDeviceSize at, VkDeviceSize bytes) {
                found.push_back({reinterpret_cast<uint64_t>(buffer), offset, at, bytes});
            });
        return found;
    };
    using Runs = std::vector<std::array<uint64_t, 4>>;
    EXPECT_EQ(runs({name(1), VK_NULL_HANDLE, 100}, 8, 16), (Runs{{1, 108, 8, 16}}));
    const GuestMemoryWindow window{
        name(1),
        VK_NULL_HANDLE,
        500,
        {{name(1), 500, 0, 10}, {name(2), 0, 10, 20}, {name(1), 80, 30, 5}}};
    EXPECT_EQ(runs(window, 0, 35), (Runs{{1, 500, 0, 10}, {2, 0, 10, 20}, {1, 80, 30, 5}}));
    EXPECT_EQ(runs(window, 4, 27), (Runs{{1, 504, 4, 6}, {2, 0, 10, 20}, {1, 80, 30, 1}}));
    EXPECT_EQ(runs(window, 12, 4), (Runs{{2, 2, 12, 4}}));
}

TEST_F(InPlaceGuestBuffers, OnlyOneRunOfDirectMemoryCounts) {
    uint64_t phys = 0;
    const auto view = reinterpret_cast<uint64_t>(at(0));
    EXPECT_FALSE(host::guest_range_in_direct_memory(view + kMapped - 16, 32, phys));
    std::vector<uint8_t> ordinary(64);
    EXPECT_FALSE(
        host::guest_range_in_direct_memory(reinterpret_cast<uint64_t>(ordinary.data()), 64, phys));
}
#else
TEST(InPlaceGuestBuffers, NotOnThisPlatform) {
    GTEST_SKIP();
}
#endif
