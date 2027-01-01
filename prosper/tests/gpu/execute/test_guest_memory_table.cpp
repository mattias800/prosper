// The guest memory table (ADR 0042): its directory names the right page of the right element, and a
// shader that finds an address in a buffer reads what the guest has there, or is reported.
#include "gpu/recompiler/rdna2_address_loads.hpp"
#include "gpu/memory/guest_memory_table.hpp"
#include "fixtures/deferred_result_mapping.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "host/memory/direct_memory_export.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace gpu = prosper::gpu;
namespace host = prosper::host;

namespace {
using Layout = gpu::GuestMemoryTableLayout;
constexpr uint64_t kPage = 1ull << Layout::kPageShift;

// What the shader does with an address, in C++.
std::optional<uint64_t> physical(const gpu::GuestMemoryTable& table, uint64_t address) {
    const auto word = [&](uint64_t index) {
        uint32_t value = 0;
        std::memcpy(&value, table.directory->data() + index * 4, 4);
        return value;
    };
    const uint64_t region = address >> Layout::kRegionShift, first = word(0), count = word(1);
    if (region < first || region - first >= count) return std::nullopt;
    const uint64_t page = (address >> Layout::kPageShift) % Layout::kPagesPerRegion;
    const uint32_t entry = word(word(Layout::kHeaderDwords + region - first) + page);
    if (entry < Layout::kPresent) return std::nullopt;
    return table.elements.at((entry - Layout::kPresent) >> Layout::kElementShift) +
           (entry % (1u << Layout::kElementShift)) * kPage + address % kPage;
}
}   // namespace

TEST(GuestMemoryTable, FindsEveryPageAndNothingElse) {
    constexpr uint64_t kStep = Layout::kElementBytes;
    const std::vector<host::DirectMemoryRun> runs = {
        {0x41'0000'4000, 3 * kPage, 5 * kPage},
        {0x41'0002'0000, 2 * kStep + kPage, kStep - 2 * kPage},   // in three blocks
        {0x7f'ffff'0000, kPage, 0},
        {0x7fff'ffff'0000, kPage, 3 * kPage},
    };
    const auto table = gpu::build_guest_memory_table(runs, 3 * kStep);
    ASSERT_TRUE(table);
    EXPECT_EQ(table->elements.size(), 3u);
    for (const auto& run : runs) {
        for (uint64_t at = 0; at < run.bytes; at += kPage) {
            EXPECT_EQ(physical(*table, run.addr + at), run.phys + at);
            EXPECT_EQ(physical(*table, run.addr + at + kPage - 1), run.phys + at + kPage - 1);
        }
        EXPECT_FALSE(physical(*table, run.addr + run.bytes));
    }
    for (const uint64_t nowhere : {0ull, 0x41'0000'3fffull, 0x60'0000'0000ull, ~0ull})
        EXPECT_FALSE(physical(*table, nowhere));
}

// Little Nightmares III has 5,000 mappings, far more than a shader can bind buffers.
TEST(GuestMemoryTable, ScatteredPagesShareAnElement) {
    std::vector<host::DirectMemoryRun> scattered(8000);
    for (uint64_t i = 0; i < scattered.size(); ++i)
        scattered[i] = {0x4000'0000 + i * kPage, kPage, (i * 7 % 8192) * kPage};
    const auto table = gpu::build_guest_memory_table(scattered, 3 * Layout::kElementBytes);
    ASSERT_TRUE(table);
    EXPECT_EQ(table->elements.size(), 2u);
    for (const auto& run : scattered) EXPECT_EQ(physical(*table, run.addr + 20), run.phys + 20);
}

TEST(GuestMemoryTable, RefusesWhatItCannotName) {
    const auto refused = [](const host::DirectMemoryRun& run) {
        return !gpu::build_guest_memory_table(std::span(&run, 1), 64 * kPage);
    };
    EXPECT_FALSE(gpu::build_guest_memory_table({}, 64 * kPage));
    EXPECT_FALSE(refused({0x4000'0000, kPage, 63 * kPage}));
    EXPECT_TRUE(refused({0x4000'1000, kPage, 0}));
    EXPECT_TRUE(refused({0x4000'0000, kPage, 0x1000}));
    EXPECT_TRUE(refused({0x4000'0000, 2 * kPage, 63 * kPage}));   // past the end of memory
    const std::array<host::DirectMemoryRun, 1> huge = {
        {{0x4000'0000, (Layout::kMostElements + 1) * Layout::kElementBytes, 0}}};
    EXPECT_FALSE(gpu::build_guest_memory_table(huge, huge[0].bytes));
}

// The length of the array is part of the module, so a little more memory must not change it.
TEST(GuestMemoryTable, ALittleMoreMemoryKeepsTheModule) {
    const auto offered = [](uint64_t blocks) {
        const std::array<host::DirectMemoryRun, 1> run = {
            {{0x4000'0000, blocks * Layout::kElementBytes - kPage, 0}}};
        gpu::ShaderResourceTable resources;
        gpu::add_guest_memory_table(resources, *gpu::build_guest_memory_table(run, run[0].bytes));
        const auto* memory = gpu::guest_table_resource(resources, gpu::GuestTableResource::Memory);
        EXPECT_TRUE(gpu::valid_shader_buffer_table_contract(*memory));
        EXPECT_EQ(memory->table_entries[blocks - 1].size, Layout::kElementBytes - kPage);
        return memory->table_index_count;
    };
    EXPECT_EQ(offered(1), 256u);
    EXPECT_EQ(offered(256), 256u);
    EXPECT_EQ(offered(257), 512u);
}

#if defined(__linux__)
namespace {
// Lane i takes an address from s[0:3][i] and stores four words to s[8:11][i]:
//   buffer_load_dwordx2 v[2:3], v0, s[0:3], 0 idxen
//   global_load_dwordx2 v[4:5], v[2:3], off offset:-4
//   global_load_ushort v6, v[2:3], off offset:3
//   global_load_sbyte v7, v[2:3], off offset:1
//   buffer_store_dwordx4 v[4:7], v0, s[8:11], 0 idxen
constexpr uint32_t kFollowPointers[] = {
    0xe0342000u, 0x80000200u, 0xbf8c3f70u, 0xdc348ffcu, 0x047d0002u, 0xdc288003u, 0x067d0002u,
    0xdc248001u, 0x077d0002u, 0xbf8c3f70u, 0xe0782000u, 0x80020400u, 0xbf810000u};
constexpr uint32_t kLanes = 64;

gpu::ShaderResource buffer(uint32_t sgpr, const uint8_t* guest, uint32_t stride) {
    gpu::ShaderResource r;
    r.cls = gpu::ResourceClass::ConstantBuffer;
    r.format = gpu::DataFormat::Uint32;
    r.num_components = 1;
    r.sgpr_base = sgpr;
    r.stride = stride;
    r.gpu_addr = reinterpret_cast<uint64_t>(guest);
    r.size = kLanes * stride;
    return r;
}

struct GuestMemoryLoads : testing::Test {
    void SetUp() override {
        if (!host::direct_memory_export_available()) GTEST_SKIP() << "no access to /dev/udmabuf";
        ASSERT_TRUE(memory.ok());
        prosper::frontend::execute_live_compute_items({});   // makes the device
        for (uint32_t i = 0; i < kSize / 4; ++i) {
            const uint32_t value = i * 0x01030507u;
            std::memcpy(memory.view(0) + i * 4ull, &value, 4);
        }
    }
    [[nodiscard]] uint64_t address(uint64_t offset, int view = 0) const {
        return reinterpret_cast<uint64_t>(memory.view(view)) + offset;
    }
    // One wave of 64 lanes, offered all of direct memory besides `table`.
    uint32_t shared_bytes = 0;   // that the launch reserves
    void run(std::span<const uint32_t> code, gpu::ShaderResourceTable table,
             const std::vector<uint32_t>& user_sgprs) {
        std::vector<gpu::Rdna2Inst> program;
        gpu::rdna2_walk(code.data(), code.size(), program);
        EXPECT_TRUE(gpu::has_unresolved_address_load(gpu::address_loads(program), table));
        const auto all = gpu::current_guest_memory_table();
        EXPECT_TRUE(all);
        if (!all) return;
        gpu::add_guest_memory_table(table, *all);
        for (uint32_t i = 0; i < table.resources.size(); ++i) table.resources[i].binding = i;
        gpu::ComputeShaderConfig config;
        config.local_x = kLanes;
        config.user_sgprs = user_sgprs;
        config.lds_bytes = shared_bytes;
        gpu::ComputeItem item;
        item.spirv = gpu::recompile_compute(code.data(), code.size(), &table, config);
        EXPECT_FALSE(item.spirv.empty());
        if (item.spirv.empty()) return;
        item.user_sgprs = config.user_sgprs;
        item.code_addr = 0x4242;
        item.resources = std::make_shared<gpu::ShaderResourceTable>(table);
        item.launch.threads_x = item.launch.local_x = kLanes;
        item.launch.threads_y = item.launch.threads_z = 1;
        item.launch.local_y = item.launch.local_z = 1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        const uint64_t before = prosper::frontend::live_compute_in_place_buffers();
        const bool ran = prosper::frontend::execute_live_compute_items({item});
        imported = prosper::frontend::live_compute_in_place_buffers() != before;
        EXPECT_EQ(ran, runs && imported);
    }
    // The four words of each lane.
    std::vector<std::array<uint32_t, 4>> follow(const std::vector<uint64_t>& addresses) {
        std::memcpy(memory.view(0) + kPointers, addresses.data(), addresses.size() * 8);
        gpu::ShaderResourceTable table;
        table.resources = {buffer(0, memory.view(0) + kPointers, 8),
                           buffer(8, memory.view(0) + kResults, 16)};
        run(kFollowPointers, table, std::vector<uint32_t>(16));
        std::vector<std::array<uint32_t, 4>> results(addresses.size());
        std::memcpy(results.data(), memory.view(1) + kResults, results.size() * 16);
        return results;
    }
    // What the shaders so far noted. The renderer looks at the note when a later dispatch that loads by
    // address comes, and takes it at the second look.
    gpu::GuestTableMiss noted() {
        // They leave the memory of the test as it is.
        constexpr size_t kPointerBytes = size_t{kLanes} * 8, kResultBytes = size_t{kLanes} * 16;
        std::vector<uint8_t> before(kPointerBytes + kResultBytes);
        std::memcpy(before.data(), memory.view(0) + kPointers, kPointerBytes);
        std::memcpy(before.data() + kPointerBytes, memory.view(0) + kResults, kResultBytes);
        for (int look = 0; look < 2; ++look)
            (void)follow(std::vector<uint64_t>(kLanes, address(0x100)));
        std::memcpy(memory.view(0) + kPointers, before.data(), kPointerBytes);
        std::memcpy(memory.view(0) + kResults, before.data() + kPointerBytes, kResultBytes);
        return gpu::take_guest_table_miss();
    }
    [[nodiscard]] std::array<uint32_t, 4> expected(uint64_t offset) const {
        std::array<uint32_t, 4> words{};
        std::memcpy(words.data(), memory.view(0) + offset - 4, 8);
        uint16_t half = 0;
        std::memcpy(&half, memory.view(0) + offset + 3, 2);
        words[2] = half;
        words[3] = static_cast<uint32_t>(
            static_cast<int32_t>(static_cast<int8_t>(memory.view(0)[offset + 1])));
        return words;
    }
    static constexpr uint64_t kSize = 0x40000, kPointers = 0x20000, kResults = 0x21000;
    bool runs = true;   // what the dispatch should do on a device that can
    bool imported = false;   // the device bound guest memory in place
    prosper::test::DeferredResultMapping memory{kSize};
};
}   // namespace

TEST_F(GuestMemoryLoads, ReadThroughAnyViewAndOverPageBoundaries) {
    (void)noted();
    std::vector<uint64_t> offsets(kLanes), addresses(kLanes);
    for (uint32_t i = 0; i < kLanes; ++i) {
        // Dwords around a page boundary of the guest, then all over the first pages.
        offsets[i] = i < 8 ? kPage - 16 + i * 4ull : 4 + i * 0x7f4ull;
        addresses[i] = address(offsets[i], static_cast<int>(i % 2));
    }
    const auto results = follow(addresses);
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    ASSERT_EQ(results.size(), kLanes);
    for (uint32_t i = 0; i < kLanes; ++i) EXPECT_EQ(results[i], expected(offsets[i])) << i;
    EXPECT_EQ(noted().what, gpu::GuestTableNote::Nothing);
}

TEST_F(GuestMemoryLoads, AMissReadsZeroAndIsReported) {
    std::vector<uint64_t> addresses(kLanes, address(0x100));
    addresses[7] = 0x12'3456'7890;
    const auto results = follow(addresses);
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    ASSERT_EQ(results.size(), kLanes);
    EXPECT_EQ(results[7], (std::array<uint32_t, 4>{}));
    EXPECT_EQ(results[8], expected(0x100));
    const auto miss = noted();
    EXPECT_EQ(miss.what, gpu::GuestTableNote::NoMemory);
    EXPECT_LE(miss.address - 0x12'3456'788c, 0x10u);
    EXPECT_EQ(noted().what, gpu::GuestTableNote::Nothing);
}

// Lane i's ray at s[0:3][i] meets the same node twice, and s[8:11][i] gets both answers:
//   buffer_load_dwordx4 v[4:7], v[8:11], v[12:15] and buffer_load_dword v16, v0, s[0:3], 0 idxen
//   image_bvh64_intersect_ray v[20:23], v[4:15], s[4:7]          found by address
//   image_bvh_intersect_ray v[24:27], [v16, v6 .. v15], s[12:15]  the bound buffer
constexpr uint32_t kTestRays[] = {0xe0382000u, 0x80000400u, 0xe0382010u, 0x80000800u, 0xe0382020u,
                                  0x80000c00u, 0xe0302030u, 0x80001000u, 0xbf8c3f70u, 0xf19c9f01u,
                                  0x00011404u, 0xf1989f07u, 0x00031810u, 0x09080706u, 0x0d0c0b0au,
                                  0x00000f0eu, 0xbf8c3f70u, 0xe0782000u, 0x80021400u, 0xe0782010u,
                                  0x80021800u, 0xbf810000u};
constexpr uint32_t kBoundRayTest = 11;   // pc of the second one

TEST_F(GuestMemoryLoads, RaysMeetTheNodesThatTheirPointersName) {
    // NOLINTNEXTLINE(bugprone-random-generator-seed): the same cases every time
    std::mt19937 random(7);
    const auto between = [&](float low, float high) {
        return std::uniform_real_distribution<float>(low, high)(random);
    };
    constexpr uint64_t kNodes = 0x8100;   // 128 bytes each: a wide box, or a triangle pair
    constexpr uint32_t kNodeCount = 32;
    for (uint32_t n = 0; n < kNodeCount; ++n) {
        std::array<uint32_t, 32> node{};
        const auto put = [&](size_t word, float value) {
            node.at(word) = std::bit_cast<uint32_t>(value);
        };
        if (n % 2 == 0) {
            for (uint32_t child = 0; child < 4; ++child) {
                node.at(child) = 0x100 * (child + 1);
                for (uint32_t axis = 0; axis < 3; ++axis) {
                    put(4 + child * 6 + axis, between(-3, 0));
                    put(7 + child * 6 + axis, between(0, 3));
                }
            }
        } else {
            for (uint32_t word = 0; word < 12; ++word) put(word, between(-3, 3));
            node[15] = 0x09090909;
        }
        std::memcpy(memory.view(0) + kNodes + n * 128ull, node.data(), sizeof node);
    }
    for (const bool from_base : {false, true}) {
        constexpr uint32_t kGrow = 6;
        const uint64_t base = address(kNodes);
        for (uint32_t i = 0; i < kLanes; ++i) {
            const uint32_t n = i % kNodeCount, type = n % 2 ? i / kNodeCount : 5;
            const uint32_t from_nodes = n * 16 + type;
            const uint64_t pointer = (from_base ? 0 : base >> 3) + from_nodes;
            std::array<uint32_t, 16> ray{static_cast<uint32_t>(pointer),
                                         static_cast<uint32_t>(pointer >> 32),
                                         std::bit_cast<uint32_t>(100.0f)};
            for (uint32_t axis = 0; axis < 3; ++axis) {
                const float direction = between(-1, 1);
                ray.at(3 + axis) = std::bit_cast<uint32_t>(between(-1, 1) - 5 * direction);
                ray.at(6 + axis) = std::bit_cast<uint32_t>(direction);
                ray.at(9 + axis) = std::bit_cast<uint32_t>(1 / direction);
            }
            ray[12] = from_nodes;
            std::memcpy(memory.view(0) + kPointers + i * 64ull, ray.data(), sizeof ray);
        }
        gpu::ShaderResourceTable table;
        table.resources = {buffer(0, memory.view(0) + kPointers, 64),
                           buffer(8, memory.view(0) + kResults, 32)};
        gpu::ShaderResource nodes = buffer(0, memory.view(0) + kNodes, 0);
        nodes.sgpr_base = UINT32_MAX;
        nodes.fetch_pc = kBoundRayTest;
        nodes.size = kNodeCount * 128;
        nodes.bvh_box_grow = kGrow;
        nodes.bvh_sort_enabled = true;
        table.resources.push_back(nodes);
        std::vector<uint32_t> sgprs(16);
        const uint64_t base256 = from_base ? base >> 8 : 0;
        sgprs[4] = static_cast<uint32_t>(base256);
        sgprs[5] = static_cast<uint32_t>(base256 >> 32) | kGrow << 23 | 1u << 31;
        sgprs[6] = ~0u;
        sgprs[7] = 0x810003ffu;
        run(kTestRays, table, sgprs);
        if (!imported) GTEST_SKIP() << "this device does not import guest memory";
        std::vector<std::array<uint32_t, 4>> results(kLanes * 2ull);
        std::memcpy(results.data(), memory.view(1) + kResults, results.size() * 16);
        size_t hits = 0;
        for (uint32_t i = 0; i < kLanes; ++i) {
            EXPECT_EQ(results[2ull * i], results[2ull * i + 1])
                << "lane " << i << " base " << from_base;
            hits += results[2ull * i][0] != ~0u && results[2ull * i][0] != 0x7f800000u;
        }
        EXPECT_GT(hits, kLanes / 4);
        EXPECT_LT(hits, kLanes);
    }
    EXPECT_EQ(noted().what, gpu::GuestTableNote::Nothing);
}

// Pages that follow each other for the guest lie apart in memory.
TEST_F(GuestMemoryLoads, GoOnInTheNextPageOfTheGuest) {
    const auto odd_and_even = [](uint64_t page) { return page ^ 1u; };
    uint8_t* const shuffled = memory.map(odd_and_even);
    ASSERT_NE(shuffled, nullptr);
    // Its first dword ends page 0 of the view, its second begins page 1; a halfword goes across too.
    std::vector<uint64_t> addresses(kLanes, reinterpret_cast<uint64_t>(shuffled) + kPage);
    addresses[1] = reinterpret_cast<uint64_t>(shuffled) + kPage - 4;
    const auto results = follow(addresses);
    const auto word = [&](uint64_t offset) {
        uint32_t value = 0;
        std::memcpy(&value, shuffled + offset, 4);
        return value;
    };
    const uint32_t last = word(kPage - 4), next = word(kPage);
    memory.unmap(shuffled);
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    EXPECT_NE(next, last + 0x01030507u);
    EXPECT_EQ(results[0][0], last);
    EXPECT_EQ(results[0][1], next);
    EXPECT_EQ(results[1][1], last);
    EXPECT_EQ(results[1][2], last >> 24 | (next & 0xffu) << 8);
}

// Lane i loads four words from s[12:13] - 8 + its offset at s[0:3][i], unless the word behind says not to:
//   v_cmpx_ne_u32 0, v8 ; global_load_dwordx4 v[4:7], v1, s[12:13] offset:-8 glc
constexpr uint32_t kFromScalarBase[] = {
    0xe0302000u, 0x80000100u, 0xe0302004u, 0x80000800u, 0xbf8c3f70u, 0x7e0802ffu, 0x00000077u,
    0x7e0a02ffu, 0x00000077u, 0x7e0c02ffu, 0x00000077u, 0x7e0e02ffu, 0x00000077u, 0x7daa1080u,
    0xdc398ff8u, 0x040c0001u, 0xbefe04c1u, 0xbf8c3f70u, 0xe0782000u, 0x80020400u, 0xbf810000u};

TEST_F(GuestMemoryLoads, AddAScalarBaseAndLeaveInactiveLanesAlone) {
    const uint64_t base = address(0x3000);
    for (uint32_t i = 0; i < kLanes; ++i) {
        // An inactive lane holds any offset at all, and nothing is there.
        const std::array<uint32_t, 2> lane{i % 3 ? i * 0x140u : 0xfffffff0u, i % 3};
        std::memcpy(memory.view(0) + kPointers + i * 8ull, lane.data(), sizeof lane);
    }
    gpu::ShaderResourceTable table;
    table.resources = {buffer(0, memory.view(0) + kPointers, 8),
                       buffer(8, memory.view(0) + kResults, 16)};
    std::vector<uint32_t> sgprs(16);
    sgprs[12] = static_cast<uint32_t>(base);
    sgprs[13] = static_cast<uint32_t>(base >> 32);
    run(kFromScalarBase, table, sgprs);
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    for (uint32_t i = 0; i < kLanes; ++i) {
        std::array<uint32_t, 4> got{}, want{0x77, 0x77, 0x77, 0x77};
        std::memcpy(got.data(), memory.view(1) + kResults + i * 16ull, sizeof got);
        if (i % 3)
            std::memcpy(want.data(), memory.view(0) + 0x3000 - 8 + i * 0x140ull, sizeof want);
        EXPECT_EQ(got, want) << i;
    }
    EXPECT_EQ(noted().what, gpu::GuestTableNote::Nothing);
}

// Onimusha keeps its descriptors in one buffer and works out which to load. The front end cannot name
// the memory of such a read, so the shader takes the address from the descriptor.
//   s_buffer_load_dword s24, s[0:3], 0
//   s_mul_i32 s24, s24, 48
//   s_buffer_load_dwordx8 s[16:23], s[0:3], s24 offset:16
//   buffer_load_dword v4, v0, s[20:23], 0 idxen offset:4
//   buffer_load_dwordx2 v[5:6], v0, s[20:23], 0 idxen
//   s_buffer_load_dword s25, s[20:23], 0x14
//   v_mov_b32_e32 v7, s25
//   buffer_store_dwordx4 v[4:7], v0, s[8:11], 0 idxen
TEST_F(GuestMemoryLoads, ReadThroughADescriptorThatTheShaderChose) {
    constexpr uint32_t kCode[] = {0xf4200600u, 0xfa000000u, 0xbf8c0000u, 0x9318b018u, 0xf42c0400u,
                                  0x30000010u, 0xbf8c0000u, 0xe0302004u, 0x80050400u, 0xe0342000u,
                                  0x80050500u, 0xf420064au, 0xfa000014u, 0xbf8c0000u, 0x7e0e0219u,
                                  0xe0782000u, 0x80020400u, 0xbf810000u};
    constexpr uint32_t kChosen = 2, kRecords = 40, kSwizzle = 1u << 31, kAddThreadId = 1u << 23;
    const uint64_t base = address(0x3000);
    std::array<uint32_t, 4> descriptor{static_cast<uint32_t>(base),
                                       static_cast<uint32_t>(base >> 32) | 8u << 16, kRecords, 0};
    std::memcpy(memory.view(0) + kPointers, &kChosen, sizeof kChosen);
    std::memcpy(memory.view(0) + kPointers + uint64_t{kChosen} * 48 + 32, descriptor.data(),
                sizeof descriptor);
    gpu::ShaderResourceTable table;
    table.resources = {buffer(0, memory.view(0) + kPointers, 8),
                       buffer(8, memory.view(0) + kResults, 16)};
    run(kCode, table, std::vector<uint32_t>(16));
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    const auto word = [&](uint64_t offset) {
        uint32_t value = 0;
        std::memcpy(&value, memory.view(1) + offset, sizeof value);
        return value;
    };
    for (uint32_t i = 0; i < kLanes; ++i) {
        const uint64_t record = 0x3000 + i * 8ull, result = kResults + i * 16ull;
        const bool inside = i < kRecords;   // a read past the last record gives zero
        EXPECT_EQ(word(result), inside ? word(record + 4) : 0) << i;
        EXPECT_EQ(word(result + 4), inside ? word(record) : 0) << i;
        EXPECT_EQ(word(result + 8), inside ? word(record + 4) : 0) << i;
        EXPECT_EQ(word(result + 12), word(0x3014)) << i;
    }
    EXPECT_EQ(noted().what, gpu::GuestTableNote::Nothing);
    // Records of another layout are not translated, and the shader says so.
    for (const bool swizzles : {true, false}) {
        auto other = descriptor;
        other[swizzles ? 1 : 3] |= swizzles ? kSwizzle : kAddThreadId;
        std::memcpy(memory.view(0) + kPointers + uint64_t{kChosen} * 48 + 32, other.data(),
                    sizeof other);
        run(kCode, table, std::vector<uint32_t>(16));
        EXPECT_EQ(word(kResults), 0u);
        EXPECT_EQ(word(kResults + 12), word(0x3014));   // a scalar load ignores both
        EXPECT_EQ(noted().what, gpu::GuestTableNote::SwizzledBuffer);
    }
}

// Grand Theft Auto V picks typed buffers the same way, so the shader decodes FORMAT and DST_SEL:
//   buffer_load_format_xyzw v[4:7], v0, s[20:23], 0 idxen
struct TypedCase {
    const char* name;
    uint32_t format, stride;
    enum Kind : uint8_t { Uint, Sint, Unorm, Snorm, Float } kind;
    std::vector<uint32_t> widths;   // of the components, from bit 0 on
    std::array<uint32_t, 4> select{4, 5, 6, 7};
};
class TypedLoadedBuffer : public GuestMemoryLoads, public testing::WithParamInterface<TypedCase> {
public:
    static uint32_t expected(const TypedCase& c, const uint8_t* element, uint32_t select) {
        const bool integer = c.kind == TypedCase::Uint || c.kind == TypedCase::Sint;
        const uint32_t one = integer ? 1u : std::bit_cast<uint32_t>(1.0f);
        if (select < 4) return select == 1 ? one : 0;
        const uint32_t component = select - 4;
        if (component >= c.widths.size()) return component == 3 ? one : 0;
        uint32_t first = 0;
        for (uint32_t i = 0; i < component; ++i) first += c.widths[i];
        const uint32_t width = c.widths[component];
        uint64_t raw = 0;
        for (uint32_t bit = 0; bit < width; ++bit)
            raw |= uint64_t{element[(first + bit) / 8] >> ((first + bit) % 8) & 1u} << bit;
        const int64_t number = raw >> (width - 1) & 1 ? static_cast<int64_t>(raw) - (1ll << width)
                                                      : static_cast<int64_t>(raw);
        const double top = std::ldexp(1.0, static_cast<int>(width)) - 1;
        const double half = std::ldexp(1.0, static_cast<int>(width) - 1) - 1;
        const auto bits = [](double value) {
            return std::bit_cast<uint32_t>(static_cast<float>(value));
        };
        switch (c.kind) {
            case TypedCase::Uint: return static_cast<uint32_t>(raw);
            case TypedCase::Sint: return static_cast<uint32_t>(number);
            case TypedCase::Unorm: return bits(static_cast<double>(raw) / top);
            case TypedCase::Snorm: return bits(std::max(-1.0, static_cast<double>(number) / half));
            default: break;
        }
        if (width == 32) return static_cast<uint32_t>(raw);
        // Five bits of exponent below the sign, which the 10 and 11 bit floats do not have.
        const uint32_t mantissa_bits = width == 16 ? 10 : width - 5;
        const uint32_t exponent = static_cast<uint32_t>(raw >> mantissa_bits) & 31;
        const double mantissa = std::ldexp(static_cast<double>(raw & ((1ull << mantissa_bits) - 1)),
                                           -static_cast<int>(mantissa_bits));
        const double size = exponent ? std::ldexp(1 + mantissa, static_cast<int>(exponent) - 15)
                                     : std::ldexp(mantissa, -14);
        return bits(width == 16 && raw >> 15 ? -size : size);
    }
};

TEST_P(TypedLoadedBuffer, IsDecodedByTheFormatOfItsDescriptor) {
    constexpr uint32_t kCode[] = {0xf4200600u, 0xfa000000u, 0xbf8c0000u, 0x9318b018u, 0xf42c0400u,
                                  0x30000010u, 0xbf8c0000u, 0xe00c2000u, 0x80050400u, 0xbf8c0000u,
                                  0xe0782000u, 0x80020400u, 0xbf810000u};
    const TypedCase& c = GetParam();
    constexpr uint32_t kChosen = 2, kRecords = 40;
    const uint64_t base = address(0x3000);
    uint32_t word3 = c.format << 12;
    for (uint32_t k = 0; k < 4; ++k) word3 |= c.select.at(k) << (3 * k);
    const std::array<uint32_t, 4> descriptor{static_cast<uint32_t>(base),
                                             static_cast<uint32_t>(base >> 32) | c.stride << 16,
                                             kRecords, word3};
    std::memcpy(memory.view(0) + kPointers, &kChosen, sizeof kChosen);
    std::memcpy(memory.view(0) + kPointers + uint64_t{kChosen} * 48 + 32, descriptor.data(),
                sizeof descriptor);
    // No infinities and no NaNs among the small floats: every byte's exponent bits stay mixed.
    uint8_t* data = memory.view(0) + 0x3000;
    for (uint32_t i = 0; i < kRecords * c.stride; ++i)
        data[i] = static_cast<uint8_t>((i * 37 + 11) & (c.kind == TypedCase::Float ? 0xbb : 0xff));
    gpu::ShaderResourceTable table;
    table.resources = {buffer(0, memory.view(0) + kPointers, 8),
                       buffer(8, memory.view(0) + kResults, 16)};
    run(kCode, table, std::vector<uint32_t>(16));
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    for (uint32_t i = 0; i < kLanes; ++i)
        for (uint32_t k = 0; k < 4; ++k) {
            uint32_t got = 0;
            std::memcpy(&got, memory.view(1) + kResults + i * 16ull + k * 4ull, sizeof got);
            std::array<uint8_t, 16> element{};   // a read past the last record gives zeros
            if (i < kRecords) std::memcpy(element.data(), data + size_t{i} * c.stride, c.stride);
            const uint32_t want = expected(c, element.data(), c.select.at(k));
            if (c.kind == TypedCase::Unorm || c.kind == TypedCase::Snorm)
                EXPECT_FLOAT_EQ(std::bit_cast<float>(got), std::bit_cast<float>(want))
                    << i << " " << k;
            else
                EXPECT_EQ(got, want) << i << " " << k;
        }
    EXPECT_EQ(noted().what, gpu::GuestTableNote::Nothing);
}

using enum TypedCase::Kind;
INSTANTIATE_TEST_SUITE_P(
    Formats, TypedLoadedBuffer,
    testing::Values(TypedCase{"R8Uint", 5, 1, Uint, {8}}, TypedCase{"RG8Sint", 19, 2, Sint, {8, 8}},
                    TypedCase{"RGBA8Unorm", 56, 4, Unorm, {8, 8, 8, 8}, {6, 5, 4, 7}},
                    TypedCase{"RGBA8Snorm", 57, 4, Snorm, {8, 8, 8, 8}},
                    TypedCase{"R16Uint", 11, 2, Uint, {16}, {4, 0, 0, 1}},
                    TypedCase{"RG16Float", 29, 4, Float, {16, 16}},
                    TypedCase{"RGBA16Snorm", 66, 8, Snorm, {16, 16, 16, 16}},
                    TypedCase{"RGBA16Unorm", 65, 8, Unorm, {16, 16, 16, 16}},
                    TypedCase{"R32Uint", 20, 4, Uint, {32}, {4, 1, 0, 1}},
                    TypedCase{"R32Float", 22, 4, Float, {32}},
                    TypedCase{"RGB32Float", 74, 12, Float, {32, 32, 32}},
                    TypedCase{"RGBA32Sint", 76, 16, Sint, {32, 32, 32, 32}, {7, 6, 5, 4}},
                    TypedCase{"RG11B10Float", 36, 4, Float, {11, 11, 10}},
                    TypedCase{"RGB10A2Unorm", 50, 4, Unorm, {10, 10, 10, 2}},
                    TypedCase{"RGB10A2Sint", 55, 4, Sint, {10, 10, 10, 2}}),
    [](const auto& test) { return std::string(test.param.name); });

// The same choice, read by the byte and the halfword (Onimusha's hair):
//   buffer_load_ubyte v4, v0, s[20:23], 0 idxen offset:5
//   buffer_load_sshort v5, v0, s[20:23], 0 idxen offset:3
//   buffer_load_ushort v6, v0, s[20:23], 0 idxen offset:7   (one byte past the record)
//   buffer_load_sbyte v7, v0, s[20:23], 0 idxen offset:2
// and then, with a descriptor that counts bytes:
//   buffer_load_ubyte v4, v0, s[20:23], 0 offen
//   buffer_load_ushort v5, v0, s[20:23], 0 offen
TEST_F(GuestMemoryLoads, ReadNarrowWordsThroughADescriptorThatTheShaderChose) {
    constexpr uint32_t kRecordCode[] = {
        0xf4200600u, 0xfa000000u, 0xbf8c0000u, 0x9318b018u, 0xf42c0400u, 0x30000010u, 0xbf8c0000u,
        0xe0202005u, 0x80050400u, 0xe02c2003u, 0x80050500u, 0xe0282007u, 0x80050600u, 0xe0242002u,
        0x80050700u, 0xbf8c0000u, 0xe0782000u, 0x80020400u, 0xbf810000u};
    constexpr uint32_t kByteCode[] = {0xf4200600u, 0xfa000000u, 0xbf8c0000u, 0x9318b018u,
                                      0xf42c0400u, 0x30000010u, 0xbf8c0000u, 0xe0201000u,
                                      0x80050400u, 0xe0281000u, 0x80050500u, 0xbf8c0000u,
                                      0xe0782000u, 0x80020400u, 0xbf810000u};
    constexpr uint32_t kChosen = 2, kRecords = 41;
    const uint64_t base = address(0x3000);
    std::memcpy(memory.view(0) + kPointers, &kChosen, sizeof kChosen);
    gpu::ShaderResourceTable table;
    table.resources = {buffer(0, memory.view(0) + kPointers, 8),
                       buffer(8, memory.view(0) + kResults, 16)};
    const auto run_with = [&](std::span<const uint32_t> code, uint32_t stride) {
        const std::array<uint32_t, 4> descriptor{static_cast<uint32_t>(base),
                                                 static_cast<uint32_t>(base >> 32) | stride << 16,
                                                 kRecords, 0};
        std::memcpy(memory.view(0) + kPointers + uint64_t{kChosen} * 48 + 32, descriptor.data(),
                    sizeof descriptor);
        run(code, table, std::vector<uint32_t>(16));
    };
    const auto byte = [&](uint64_t offset) { return uint32_t{memory.view(0)[offset]}; };
    const auto half = [&](uint64_t offset) { return byte(offset) | byte(offset + 1) << 8; };
    const auto word = [&](uint64_t offset) {
        uint32_t value = 0;
        std::memcpy(&value, memory.view(1) + offset, sizeof value);
        return value;
    };
    run_with(kRecordCode, 8);
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    for (uint32_t i = 0; i < kLanes; ++i) {
        const uint64_t record = 0x3000 + i * 8ull, result = kResults + i * 16ull;
        const bool inside = i < kRecords;
        const auto extended = [](uint32_t value, uint32_t bits) {
            return static_cast<uint32_t>(static_cast<int32_t>(value << (32 - bits)) >> (32 - bits));
        };
        EXPECT_EQ(word(result), inside ? byte(record + 5) : 0) << i;
        EXPECT_EQ(word(result + 4), inside ? extended(half(record + 3), 16) : 0) << i;
        EXPECT_EQ(word(result + 8), 0u) << i << " reaches past its record";
        EXPECT_EQ(word(result + 12), inside ? extended(byte(record + 2), 8) : 0) << i;
    }
    run_with(kByteCode, 0);   // 41 bytes: the last dword is not whole
    for (uint32_t i = 0; i < kLanes; ++i) {
        const uint64_t result = kResults + i * 16ull;
        EXPECT_EQ(word(result), i < kRecords ? byte(0x3000 + i) : 0) << i;
        EXPECT_EQ(word(result + 4), i + 1 < kRecords ? half(0x3000 + i) : 0) << i;
    }
    EXPECT_EQ(noted().what, gpu::GuestTableNote::Nothing);
}

// The program follows two pointers from its user registers, moves the last one and builds a buffer
// descriptor from it:
//   s_load_dwordx2 s[12:13], s[4:5], 0x10
//   s_load_dwordx2 s[14:15], s[12:13], 0x8
//   s_add_u32 s14, s14, s6
//   s_addc_u32 s15, s15, 0
//   s_load_dwordx8 s[16:23], s[14:15], -0x10
//   s_or_b32 s25, s15, 0x40000   (stride 4)
//   s_mov_b32 s24, s14
//   s_mov_b32 s26, 48   (records)
//   s_mov_b32 s27, 0
//   s_load_dword s28, s[14:15], s7 offset:0x4
//   v_mov_b32_e32 v4, s16
//   v_mov_b32_e32 v5, s23
//   buffer_load_dword v6, v0, s[24:27], 0 idxen
//   v_mov_b32_e32 v7, s28
//   buffer_store_dwordx4 v[4:7], v0, s[8:11], 0 idxen
TEST_F(GuestMemoryLoads, FollowPointersThatTheProgramComputes) {
    constexpr uint32_t kCode[] = {
        0xf4040302u, 0xfa000010u, 0xbf8c0000u, 0xf4040386u, 0xfa000008u, 0xbf8c0000u, 0x800e060eu,
        0x820f800fu, 0xf40c0407u, 0xfa1ffff0u, 0x8819ff0fu, 0x00040000u, 0xbe98030eu, 0xbe9a03b0u,
        0xbe9b0380u, 0xf4000707u, 0x0e000004u, 0xbf8c0000u, 0x7e080210u, 0x7e0a0217u, 0xe0302000u,
        0x80060600u, 0x7e0e021cu, 0xbf8c0000u, 0xe0782000u, 0x80020400u, 0xbf810000u};
    // The eight words lie around a page boundary of the guest. The other view has other pages.
    constexpr uint64_t kFirst = 0x1000, kSecond = 0x2000, kMove = 0x40, kOffset = 0x100;
    const uint64_t second = address(kSecond), target = address(kPage, 1) - kMove;
    std::memcpy(memory.view(0) + kFirst + 0x10, &second, sizeof second);
    std::memcpy(memory.view(0) + kSecond + 8, &target, sizeof target);
    gpu::ShaderResourceTable table;
    table.resources = {buffer(8, memory.view(0) + kResults, 16)};
    std::vector<uint32_t> user(16);
    user[4] = static_cast<uint32_t>(address(kFirst));
    user[5] = static_cast<uint32_t>(address(kFirst) >> 32);
    user[6] = kMove;
    user[7] = kOffset;
    run(kCode, table, user);
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    const auto word = [&](uint64_t offset) {
        uint32_t value = 0;
        std::memcpy(&value, memory.view(1) + offset, sizeof value);
        return value;
    };
    for (uint32_t i = 0; i < kLanes; ++i) {
        const uint64_t result = kResults + i * 16ull;
        EXPECT_EQ(word(result), word(kPage - 0x10)) << i;
        EXPECT_EQ(word(result + 4), word(kPage + 0xc)) << i;
        EXPECT_EQ(word(result + 8), i < 48 ? word(kPage + i * 4ull) : 0) << i;
        EXPECT_EQ(word(result + 12), word(kPage + kOffset + 4)) << i;
    }
    EXPECT_EQ(noted().what, gpu::GuestTableNote::Nothing);
}

// The shader might load what it stored, and a copy would not show it.
// The words of the program that writes Little Nightmares III's ray-tracing trees: the size of the
// descriptor is a number that the program loads and changes.
TEST_F(GuestMemoryLoads, StoreThroughADescriptorThatTheProgramBuilt) {
    constexpr uint32_t kProgram[] = {
        0xe0300000u, 0x80000400u,   // buffer_load_dword v4, off, s[0:3], 0
        0xbf8c3f70u,   // s_waitcnt vmcnt(0)
        0x4a080881u,   // v_add_nc_u32 v4, 1, v4
        0xbe880404u,   // s_mov_b64 s[8:9], s[4:5]
        0x7e140504u,   // v_readfirstlane_b32 s10, v4
        0xbe8b0307u,   // s_mov_b32 s11, s7
        0x7e0a0300u,   // v_mov_b32 v5, v0
        0x7e0c02ffu, 0x5a5a5a5au,   // v_mov_b32 v6, 0x5a5a5a5a
        0xe0742000u, 0x80020500u,   // buffer_store_dwordx2 v[5:6], v0, s[8:11], 0 idxen
        0xbf810000u,
    };
    // Eight-byte records over a page boundary, 40 of them: the other lanes store nothing.
    constexpr uint64_t kTo = kPage * 3 - 64;
    constexpr uint32_t kRecords = 40;
    const uint32_t count = kRecords - 1;
    std::memcpy(memory.view(0) + kPointers, &count, sizeof count);
    std::vector<uint8_t> before(memory.view(0), memory.view(0) + kSize);
    gpu::ShaderResourceTable table;
    table.resources = {buffer(0, memory.view(0) + kPointers, 4)};
    const uint64_t to = address(kTo);
    std::vector<uint32_t> user(16);
    user[4] = static_cast<uint32_t>(to);
    user[5] = static_cast<uint32_t>(to >> 32u) | 8u << 16u;
    user[7] = 0x16204u;
    std::set<uint64_t> announced;   // blocks of 4 KiB
    gpu::set_guest_gpu_write_observer([&](uint64_t addr, uint64_t bytes, const char*) {
        for (uint64_t at = addr; at < addr + bytes; at += 0x1000) announced.insert(at);
    });
    run(kProgram, table, user);
    gpu::set_guest_gpu_write_observer({});
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    for (uint32_t lane = 0; lane < kRecords; ++lane) {
        const std::array<uint32_t, 2> record{lane, 0x5a5a5a5au};
        std::memcpy(before.data() + kTo + lane * 8ull, record.data(), 8);
    }
    EXPECT_EQ(std::memcmp(memory.view(1), before.data(), kSize), 0);
    // Both views of the two blocks of 4 KiB are announced, and nothing else.
    std::set<uint64_t> expected;
    for (int view : {0, 1})
        for (const uint64_t at : {kPage * 3 - 0x1000, kPage * 3})
            expected.insert(address(at, view));
    EXPECT_EQ(announced, expected);
}

// Ninja Gaiden 4 lets the first to come animate a vertex: it swaps a mark in such a buffer.
TEST_F(GuestMemoryLoads, ChangeMemoryAtomicallyThroughADescriptorThatTheProgramBuilt) {
    constexpr uint32_t kProgram[] = {
        0xe0300000u, 0x80000400u,   // buffer_load_dword v4, off, s[0:3], 0
        0xbf8c3f70u,   // s_waitcnt vmcnt(0)
        0x4a080881u,   // v_add_nc_u32 v4, 1, v4
        0xbe880404u,   // s_mov_b64 s[8:9], s[4:5]
        0x7e140504u,   // v_readfirstlane_b32 s10, v4
        0xbe8b0307u,   // s_mov_b32 s11, s7
        0x7e0a0300u,   // v_mov_b32 v5, v0
        0xe0c86000u, 0x80020500u,   // buffer_atomic_add v5, v0, s[8:11], 0 idxen glc
        0xbf8c3f70u,   // s_waitcnt vmcnt(0)
        0xe0702004u, 0x80020500u,   // buffer_store_dword v5, v0, s[8:11], 0 idxen offset:4
        0x7e0c02ffu, 0x00000077u,   // v_mov_b32 v6, 0x77
        0x360e00c2u,   // v_and_b32 v7, -2, v0
        0x4a0e0effu, 0x00000064u,   // v_add_nc_u32 v7, 100, v7
        0xe0c42000u, 0x80020600u,   // buffer_atomic_cmpswap v[6:7], v0, s[8:11], 0 idxen
        0xe0702008u, 0x80020600u,   // buffer_store_dword v6, v0, s[8:11], 0 idxen offset:8
        0xbf810000u,
    };
    constexpr uint64_t kTo = kPage * 3 - 64;
    constexpr uint32_t kRecords = 40;
    const uint32_t count = kRecords - 1;
    std::memcpy(memory.view(0) + kPointers, &count, sizeof count);
    for (uint32_t lane = 0; lane < 64; ++lane) {
        const std::array<uint32_t, 3> record{100, 0, 0};
        std::memcpy(memory.view(0) + kTo + lane * 12ull, record.data(), 12);
    }
    std::vector<uint8_t> before(memory.view(0), memory.view(0) + kSize);
    gpu::ShaderResourceTable table;
    table.resources = {buffer(0, memory.view(0) + kPointers, 4)};
    const uint64_t to = address(kTo);
    std::vector<uint32_t> user(16);
    user[4] = static_cast<uint32_t>(to);
    user[5] = static_cast<uint32_t>(to >> 32u) | 12u << 16u;
    user[7] = 0x16204u;
    run(kProgram, table, user);
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    for (uint32_t lane = 0; lane < kRecords; ++lane) {
        // Only an even lane compares with what it finds.
        const std::array<uint32_t, 3> record{lane % 2 ? 100 + lane : 0x77, 100, 0x77};
        std::memcpy(before.data() + kTo + lane * 12ull, record.data(), 12);
    }
    EXPECT_EQ(std::memcmp(memory.view(1), before.data(), kSize), 0);
}

TEST_F(GuestMemoryLoads, StoreWhereTheirPointersPoint) {
    constexpr uint32_t kProgram[] = {
        0xe0342000u, 0x80000200u,   // buffer_load_dwordx2 v[2:3], v0, s[0:3], 0 idxen
        0xbf8c3f70u,   // s_waitcnt vmcnt(0)
        0x7e080300u,   // v_mov_b32 v4, v0
        0x7e0a02ffu, 0x5a5a5a5au,   // v_mov_b32 v5, 0x5a5a5a5a
        0x7da80090u,   // v_cmpx_gt_u32 16, v0
        0xdc748000u, 0x007d0402u,   // global_store_dwordx2 v[4:5], v[2:3], off
        0xbf810000u,
    };
    (void)noted();
    std::vector<uint64_t> addresses(kLanes);
    // Lane 0 stores over a page boundary, lane 7 nowhere, and lanes 16 and up do not run.
    for (uint32_t i = 0; i < kLanes; ++i)
        addresses[i] = i == 7 ? 0x123456789000ull : address(i * 0x808ull + kPage - 4, i % 2);
    std::memcpy(memory.view(0) + kPointers, addresses.data(), addresses.size() * 8);
    std::vector<uint8_t> expected(memory.view(0), memory.view(0) + kSize);
    gpu::ShaderResourceTable table;
    table.resources = {buffer(0, memory.view(0) + kPointers, 8)};
    run(kProgram, table, std::vector<uint32_t>(16));
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    for (uint32_t lane = 0; lane < 16; ++lane) {
        const std::array<uint32_t, 2> pair{lane, 0x5a5a5a5au};
        if (lane != 7) std::memcpy(expected.data() + lane * 0x808ull + kPage - 4, pair.data(), 8);
    }
    EXPECT_EQ(std::memcmp(memory.view(1), expected.data(), kSize), 0);
    const auto miss = noted();
    EXPECT_EQ(miss.what, gpu::GuestTableNote::NoMemory);
    EXPECT_EQ(miss.address, 0x123456789000ull);
}

// A ray traversal keeps its stack in shared memory and, where that is full, in scratch. It pushes with
// one flat store to an address in either window, and pops with ds_read_b32 or scratch_load_dword.
// Zeroes a dword of scratch and of shared memory, stores lane + 100 where the lane's pointer says, and
// reads back all three.
constexpr uint32_t kWindowProgram[] = {
    0xe0342000u, 0x80000200u,   // buffer_load_dwordx2 v[2:3], v0, s[0:3], 0 idxen
    0xbf8c3f70u,   // s_waitcnt vmcnt(0)
    0x340c0082u,   // v_lshlrev_b32 v6, 2, v0
    0x7e0e0280u,   // v_mov_b32 v7, 0
    0xd8340000u, 0x00000706u,   // ds_write_b32 v6, v7
    0xdc704000u, 0x007d0706u,   // scratch_store_dword v6, v7, off
    0x4a0800ffu, 0x00000064u,   // v_add_nc_u32 v4, 0x64, v0
    0xdc700000u, 0x007d0402u,   // flat_store_dword v[2:3], v4
    0xbf8c0000u,   // s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
    0xd8d80000u, 0x08000006u,   // ds_read_b32 v8, v6
    0xdc304000u, 0x097d0006u,   // scratch_load_dword v9, v6, off
    0xdc300000u, 0x0a7d0002u,   // flat_load_dword v10, v[2:3]
    0x7e160303u,   // v_mov_b32 v11, v3
    0xbf8c0000u,   // s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
    0xe0782000u, 0x80020800u,   // buffer_store_dwordx4 v[8:11], v0, s[8:11], 0 idxen
    0xbf810000u,
};

TEST_F(GuestMemoryLoads, FlatAddressesReachScratchAndSharedMemory) {
    std::vector<uint64_t> addresses(kLanes);
    const auto window = [](uint32_t lane) { return lane % 3; };   // scratch, shared, guest memory
    for (uint32_t i = 0; i < kLanes; ++i)
        addresses[i] = window(i) == 0   ? 0x70000000'00000000ull + i * 4ull
                       : window(i) == 1 ? 0x80000000'00000000ull + i * 4ull
                                        : address(i * 0x100ull);
    std::memcpy(memory.view(0) + kPointers, addresses.data(), addresses.size() * 8);
    (void)noted();
    gpu::ShaderResourceTable table;
    table.resources = {buffer(0, memory.view(0) + kPointers, 8),
                       buffer(8, memory.view(0) + kResults, 16)};
    run(kWindowProgram, table, std::vector<uint32_t>(16));
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    std::vector<std::array<uint32_t, 4>> results(kLanes);
    std::memcpy(results.data(), memory.view(1) + kResults, results.size() * 16);
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
        SCOPED_TRACE(lane);
        const uint32_t pushed = lane + 100;
        EXPECT_EQ(results[lane][0], window(lane) == 1 ? pushed : 0u) << "shared memory";
        EXPECT_EQ(results[lane][1], window(lane) == 0 ? pushed : 0u) << "scratch";
        EXPECT_EQ(results[lane][2], pushed) << "read back through the same address";
        uint32_t guest = 0;
        std::memcpy(&guest, memory.view(1) + lane * 0x100ull, 4);
        EXPECT_EQ(guest, window(lane) == 2 ? pushed : lane * 0x40u * 0x01030507u);
    }
    EXPECT_EQ(noted().what, gpu::GuestTableNote::Nothing)
        << "an address in a window is not one without memory";
}

// The pushes of a traversal stand before the first instruction that names shared memory.
TEST_F(GuestMemoryLoads, APushReachesSharedMemoryThatIsNamedLater) {
    constexpr uint32_t kProgram[] = {
        0x34040082u,   // v_lshlrev_b32 v2, 2, v0
        0x7e0602ffu, 0x80000000u,   // v_mov_b32 v3, 0x80000000
        0xdc700000u, 0x007d0002u,   // flat_store_dword v[2:3], v0
        0xbf8c0000u,   // s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
        0xd8d80000u, 0x08000002u,   // ds_read_b32 v8, v2
        0xbf8c0000u,   // s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
        0xe0702000u, 0x80020800u,   // buffer_store_dword v8, v0, s[8:11], 0 idxen
        0xbf810000u,
    };
    gpu::ShaderResourceTable table;
    table.resources = {buffer(8, memory.view(0) + kResults, 4)};
    shared_bytes = 4 * kLanes;
    run(kProgram, table, std::vector<uint32_t>(16));
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    std::vector<uint32_t> results(kLanes);
    std::memcpy(results.data(), memory.view(1) + kResults, results.size() * 4);
    for (uint32_t lane = 0; lane < kLanes; ++lane) EXPECT_EQ(results[lane], lane);
}

TEST_F(GuestMemoryLoads, TheRegistersThatNameTheWindows) {
    constexpr uint32_t kProgram[] = {
        0xbe9404ebu,   // s_mov_b64 s[20:21], src_shared_base
        0xbe9604edu,   // s_mov_b64 s[22:23], src_private_base
        0x34040082u,   // v_lshlrev_b32 v2, 2, v0
        0x7e060217u,   // v_mov_b32 v3, s23
        0xdc700000u, 0x007d0002u,   // flat_store_dword v[2:3], v0
        0x7e100214u, 0x7e120215u, 0x7e140216u,   // v[8:10] = s[20:22]
        0xbf8c0000u,   // s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
        0xdc304000u, 0x0b7f0002u,   // scratch_load_dword v11, v2, off (as gfx10.1 spells it)
        0xbf8c0000u,   // s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
        0xe0782000u, 0x80020800u,   // buffer_store_dwordx4 v[8:11], v0, s[8:11], 0 idxen
        0xbf810000u,
    };
    gpu::ShaderResourceTable table;
    table.resources = {buffer(8, memory.view(0) + kResults, 16)};
    run(kProgram, table, std::vector<uint32_t>(16));
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    std::vector<std::array<uint32_t, 4>> results(kLanes);
    std::memcpy(results.data(), memory.view(1) + kResults, results.size() * 16);
    for (uint32_t lane = 0; lane < kLanes; ++lane)
        EXPECT_EQ(results[lane], (std::array<uint32_t, 4>{0, 0x80000000u, 0, lane}));
}

// Both windows end. What lies beyond has no storage here: a store is dropped, a load reads zero.
TEST_F(GuestMemoryLoads, TheWindowsOfScratchAndSharedMemoryEnd) {
    for (const uint64_t high : {0x70000000ull, 0x80000000ull}) {
        SCOPED_TRACE(high);
        std::vector<uint64_t> addresses(kLanes);
        for (uint32_t i = 0; i < kLanes; ++i)
            addresses[i] = high << 32 | ((i % 2 ? 0xfffff000ull : 0x10000ull) + i * 4ull);
        std::memcpy(memory.view(0) + kPointers, addresses.data(), addresses.size() * 8);
        (void)noted();
        gpu::ShaderResourceTable table;
        table.resources = {buffer(0, memory.view(0) + kPointers, 8),
                           buffer(8, memory.view(0) + kResults, 16)};
        run(kWindowProgram, table, std::vector<uint32_t>(16));
        if (!imported) GTEST_SKIP() << "this device does not import guest memory";
        std::vector<std::array<uint32_t, 4>> results(kLanes);
        std::memcpy(results.data(), memory.view(1) + kResults, results.size() * 16);
        for (uint32_t lane = 0; lane < kLanes; ++lane)
            EXPECT_EQ(results[lane],
                      (std::array<uint32_t, 4>{0, 0, 0, static_cast<uint32_t>(high)}))
                << "lane " << lane;
        EXPECT_EQ(noted().what, high == 0x70000000ull ? gpu::GuestTableNote::BeyondScratch
                                                      : gpu::GuestTableNote::Nothing);
    }
}

TEST_F(GuestMemoryLoads, ADispatchThatStoresIntoACopyIsDeclined) {
    alignas(64) static std::array<uint8_t, size_t{kLanes} * 16> outside{};   // not of direct memory
    std::memcpy(memory.view(0) + kPointers, std::vector<uint64_t>(kLanes, address(0x100)).data(),
                kLanes * 8ull);
    gpu::ShaderResourceTable table;
    table.resources = {buffer(0, memory.view(0) + kPointers, 8), buffer(8, outside.data(), 16)};
    runs = false;
    run(kFollowPointers, table, std::vector<uint32_t>(16));
}

// Other programs work on a copy where a depth image's metadata may be, to see whether they changed it.
// One that could load the bytes again stores them in place.
TEST_F(GuestMemoryLoads, StoreInPlaceOverDepthMetadata) {
    gpu::set_retained_depth_metadata_query([&](uint64_t addr, uint64_t bytes) {
        return addr < address(kResults) + 1 && address(kResults) < addr + bytes;
    });
    const auto results = follow(std::vector<uint64_t>(kLanes, address(0x100)));
    gpu::set_retained_depth_metadata_query({});
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    uint32_t want = 0;
    std::memcpy(&want, memory.view(0) + 0x100, sizeof want);
    EXPECT_EQ(results[7][1], want);
}

// The note of a miss is an output to Vulkan and nothing to the guest: whoever keeps images of guest
// memory would have to drop them for a write at an address that it cannot place.
TEST_F(GuestMemoryLoads, OnlyTheGuestsOwnOutputsAreAnnounced) {
    std::vector<uint64_t> announced;
    gpu::set_guest_gpu_write_observer(
        [&](uint64_t addr, uint64_t, const char*) { announced.push_back(addr); });
    (void)follow(std::vector<uint64_t>(kLanes, 0x123456789000ull));
    (void)follow(std::vector<uint64_t>(kLanes, address(0x100)));
    gpu::set_guest_gpu_write_observer({});
    (void)noted();
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    EXPECT_FALSE(announced.empty());
    for (const uint64_t addr : announced) {
        EXPECT_GE(addr, address(0));
        EXPECT_LT(addr, address(0) + kSize);
    }
}

// The trace prints what each binding holds, and the table's blocks have no address on this side.
TEST_F(GuestMemoryLoads, ATracedDispatchRunsLikeAnyOther) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one thread
    ASSERT_EQ(setenv("PROSPER_COMPUTELOG_CODE", "0x4242", 1), 0);
    const auto results = follow(std::vector<uint64_t>(kLanes, address(0x100)));
    // NOLINTNEXTLINE(concurrency-mt-unsafe): one thread
    unsetenv("PROSPER_COMPUTELOG_CODE");
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    uint32_t want = 0;
    std::memcpy(&want, memory.view(0) + 0x100, sizeof want);
    EXPECT_EQ(results[7][1], want);
}

// A result kept with the GPU is not in the pages yet.
TEST_F(GuestMemoryLoads, SeeAResultThatIsStillKept) {
    auto kept = std::make_shared<std::vector<uint8_t>>(16 * 4096, uint8_t{0x5a});
    const uint64_t at = address(0x8000);
    ASSERT_NE(host::defer_guest_result({at, kept->size(), kept->data(), kept, kept->size()}), 0u);
    const auto results = follow(std::vector<uint64_t>(kLanes, address(0x9000, 1)));
    if (!imported) GTEST_SKIP() << "this device does not import guest memory";
    ASSERT_EQ(results.size(), kLanes);
    EXPECT_EQ(results[0], (std::array<uint32_t, 4>{0x5a5a5a5au, 0x5a5a5a5au, 0x5a5au, 0x5au}));
}
#endif
