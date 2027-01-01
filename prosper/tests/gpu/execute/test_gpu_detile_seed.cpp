// An image the guest keeps tiled is read on the GPU from where its bytes are: the guest's own pages,
// or the buffer of an earlier result that never went back to them. test_gpu_retile.cpp compares the
// layouts, from copies of the bytes.
#include "fixtures/deferred_result_mapping.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/texture/tile.hpp"
#include "host/memory/direct_memory_export.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "shared/live/gpu_detile_seed.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/tail_store_in_place.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <tuple>
#include <vector>

using namespace prosper::gpu;
namespace live = prosper::frontend;

namespace {
constexpr uint32_t kSize = 256, kLanes = 64, kMode = 27;
constexpr uint64_t kSlot = 0x100000;

ShaderResource image(uint32_t binding, const uint8_t* guest) {
    ShaderResource r{};
    r.cls = ResourceClass::StorageImage;
    r.binding = binding;
    r.sgpr_base = binding == 4 ? 0 : 8;
    r.img_dim = 1;
    r.width = r.height = kSize;
    r.depth = 1;
    r.format = DataFormat::Uint32;
    r.num_components = 1;
    r.tile_mode = kMode;
    r.gpu_addr = reinterpret_cast<uint64_t>(guest);
    r.size = static_cast<uint32_t>(tiled_surface_bytes(kSize, kSize, kMode, 0, 4));
    for (uint32_t c = 0; c < 4; ++c) r.swizzle[c] = 4 + c;
    return r;
}

bool chained = false;   // the caller goes on without waiting for any dispatch
bool run(const uint32_t* code, size_t words, std::vector<ShaderResource> resources) {
    ShaderResourceTable table;
    table.resources = std::move(resources);
    ComputeShaderConfig config;
    config.user_sgprs.resize(16);
    config.local_x = kLanes;
    config.local_y = config.local_z = 1;
    config.native_storage_format_support =
        native_storage_format_support_bit(DataFormat::Uint32, 1) |
        native_storage_format_support_bit(DataFormat::Uint16, 1) |
        native_storage_format_support_bit(DataFormat::Uint32, 4) |
        native_storage_format_support_bit(DataFormat::Uint16, 4);
    ComputeItem item;
    item.spirv = recompile_compute(code, words, &table, config);
    item.user_sgprs = config.user_sgprs;
    item.resources = std::make_shared<ShaderResourceTable>(table);
    item.code_addr = 0x1de711e;
    item.launch.threads_x = item.launch.local_x = kLanes;
    item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    item.may_be_chained = chained;
    return !item.spirv.empty() && live::execute_live_compute_items({item});
}

// Copies the first texels of one row.
bool copy_row(const ShaderResource& from, const ShaderResource& to, uint32_t row) {
    const uint32_t code[] = {0x7e080300u,   // v4 = x
                             0x7e0a02ffu, row,   // v5 = row
                             0xf0000f08u, 0x00000004u,   // image_load v[0:3], v[4:5], s[0:7]
                             0xbf8c3f70u,   // s_waitcnt
                             0xf0200f08u, 0x00020004u,   // image_store v[0:3], v[4:5], s[8:15]
                             0xbf810000u};
    return run(code, std::size(code), {from, to});
}
bool copy_row(const uint8_t* from, const uint8_t* to, uint32_t row) {
    return copy_row(image(4, from), image(5, to), row);
}

std::vector<uint32_t> texels(uint32_t salt) {
    std::vector<uint32_t> values(size_t{kSize} * kSize);
    for (uint32_t i = 0; i < values.size(); ++i) values[i] = (i + salt) * 0x9e3779b9u;
    return values;
}
void tile(uint8_t* guest, const std::vector<uint32_t>& values) {
    tile_surface(guest, reinterpret_cast<const uint8_t*>(values.data()), kSize, kSize, kMode, 0, 4);
}
std::vector<uint32_t> detile(const uint8_t* guest) {
    std::vector<uint32_t> values(size_t{kSize} * kSize);
    detile_surface(reinterpret_cast<uint8_t*>(values.data()), guest, kSize, kSize, kMode, 0, 4);
    return values;
}
// Puts one row of a sampled image into a buffer.
std::vector<uint32_t> sampled_row(const uint8_t* from, uint32_t row) {
    // image_load v[0:3], v[4:5], s[8:15]; buffer_store_dword v0, v4 idxen, s[0:3]
    const uint32_t code[] = {0x7e080300u, 0x7e0a02ffu, row,         0xf0000f08u, 0x00020004u,
                             0xbf8c3f70u, 0xe0702000u, 0x80000004u, 0xbf810000u};
    std::vector<uint32_t> read(kLanes, 0xdeadbeefu);
    ShaderResource source = image(5, from);
    source.cls = ResourceClass::Texture;
    ShaderResource output{};
    output.cls = ResourceClass::ConstantBuffer;
    output.binding = 2;
    output.sgpr_base = 0;
    output.format = DataFormat::Uint32;
    output.num_components = 1;
    output.stride = 4;
    output.gpu_addr = reinterpret_cast<uint64_t>(read.data());
    output.size = kLanes * 4;
    EXPECT_TRUE(run(code, std::size(code), {output, source}));
    return read;
}
// Inverts the first words of a surface as the guest stores it.
bool invert_words(const uint8_t* at) {
    // buffer_load_dword v0, v4 idxen, s[0:3]; v_not_b32 v0, v0; buffer_store_dword the same way
    const uint32_t code[] = {0x7e080300u, 0xe0302000u, 0x80000004u, 0xbf8c3f70u,
                             0x7e006f00u, 0xe0702000u, 0x80000004u, 0xbf810000u};
    ShaderResource words = image(4, at);
    words.cls = ResourceClass::ConstantBuffer;
    words.width = words.height = words.tile_mode = 0;
    words.stride = 4;
    return run(code, std::size(code), {words});
}
void take_row(std::vector<uint32_t>& to, const std::vector<uint32_t>& from, uint32_t row) {
    std::memcpy(&to[size_t{row} * kSize], &from[size_t{row} * kSize], size_t{kLanes} * 4);
}
struct KeptAside {
    KeptAside() { live::results_stored_in_place() = false; }
    ~KeptAside() { live::results_stored_in_place() = true; }
};
}   // namespace

TEST(GpuDetileSeed, ReadsTheGuestsPagesAndKeptResults) {
    const KeptAside kept_aside;
    if (!prosper::host::direct_memory_export_available())
        GTEST_SKIP() << "no access to /dev/udmabuf";
    prosper::test::DeferredResultMapping memory(3 * kSlot);
    ASSERT_TRUE(memory.ok());
    live::execute_live_compute_items({});
    ASSERT_TRUE(live::live_compute_storage_image_device().initialized);
    uint8_t *const a = memory.view(0), *const b = a + kSlot, *const c = b + kSlot;
    const auto first = texels(1);
    auto second = texels(2), third = texels(3);
    tile(a, first);
    tile(b, second);
    tile(c, third);

    const auto& counters = live::gpu_detile_counters();
    ASSERT_TRUE(copy_row(a, b, 3));
    if (!counters.in_place) GTEST_SKIP() << "this device does not bind guest memory in place";
    EXPECT_EQ(counters.in_place, 2u);
    take_row(second, first, 3);

    // `b` is still with the GPU. Row 3 is what the dispatch wrote, row 200 what the guest had.
    ASSERT_TRUE(copy_row(b, c, 3));
    ASSERT_TRUE(copy_row(b, c, 200));
    EXPECT_EQ(counters.kept, 3u) << "b twice, and c the second time";
    EXPECT_EQ(counters.in_place, 3u);
    EXPECT_EQ(counters.copied, 0u);
    take_row(third, second, 3);
    take_row(third, second, 200);
    EXPECT_EQ(detile(c), third);
    EXPECT_EQ(detile(b), second);

    // Looking at one byte brings home 64 KiB. Row 209 is in a later block, still hidden.
    ASSERT_TRUE(copy_row(a, b, 209));
    take_row(second, first, 209);
    const uint8_t seen = *static_cast<volatile uint8_t*>(b);
    ASSERT_EQ(seen, static_cast<uint8_t>(second[0]));
    std::vector<uint32_t> expected(second.begin() + ptrdiff_t{209} * kSize,
                                   second.begin() + ptrdiff_t{209} * kSize + kLanes);
    EXPECT_EQ(sampled_row(b, 209), expected) << "a sampled image, partly home";
    EXPECT_EQ(counters.total(), 9u) << "every load so far left guest tiling on the GPU";
    EXPECT_EQ(detile(b), second);

    // The guest opened both by looking. One page of `b` changes: its bytes come from memory again.
    second[size_t{77} * kSize] = 0xabcdef01u;
    tile(b, second);
    ASSERT_TRUE(copy_row(b, c, 77));
    take_row(third, second, 77);
    EXPECT_EQ(detile(c), third);
}

// Ninja Gaiden 4 keeps its full-screen images linear, and the CPU carried each of them into every
// dispatch. The second width leaves 64 bytes unused after each row.
TEST(GpuDetileSeed, LinearImagesAreCopiedByTheGpu) {
    if (!prosper::host::direct_memory_export_available())
        GTEST_SKIP() << "no access to /dev/udmabuf";
    prosper::test::DeferredResultMapping memory(2 * kSlot);
    ASSERT_TRUE(memory.ok());
    live::execute_live_compute_items({});
    ASSERT_TRUE(live::live_compute_storage_image_device().initialized);
    uint8_t *const a = memory.view(0), *const b = a + kSlot;
    const auto& counters = live::gpu_detile_counters();
    const uint64_t fewest = live::gpu_detile_fewest_bytes().exchange(0);
    uint32_t salt = 10;
    for (const uint32_t width : {kSize, kSize - 16}) {
        SCOPED_TRACE(width);
        const auto linear = [&](uint32_t binding, const uint8_t* guest) {
            ShaderResource r = image(binding, guest);
            r.tile_mode = 0;
            r.width = width;
            r.size = width * kSize * 4;
            return r;
        };
        const auto first = texels(salt++);
        auto second = texels(salt++);
        const size_t bytes = first.size() * 4;
        std::memcpy(a, first.data(), bytes);
        std::memcpy(b, second.data(), bytes);
        const uint64_t before = counters.linear;
        ASSERT_TRUE(copy_row(linear(4, a), linear(5, b), 3));
        if (counters.linear == before && width == kSize)
            GTEST_SKIP() << "this device does not bind guest memory in place";
        EXPECT_EQ(counters.linear, before + 2);
        take_row(second, first, 3);
        ASSERT_TRUE(copy_row(linear(4, a), linear(5, b), 200));
        take_row(second, first, 200);
        // The guest changes one texel, and the next dispatch has it and keeps the rest.
        second[5] = 0xabcdef01u;
        std::memcpy(b + 20, &second[5], 4);
        ASSERT_TRUE(copy_row(linear(4, a), linear(5, b), 77));
        take_row(second, first, 77);
        EXPECT_EQ(std::memcmp(b, second.data(), bytes), 0);
    }
    live::gpu_detile_fewest_bytes() = fewest;
}

// The second dispatch works on the very pages whose bytes the first one still holds, and the third
// reads the image again. The GPU carries the bytes over; the CPU neither copies nor waits.
TEST(GpuDetileSeed, AKeptResultReachesThePagesWithoutTheCpu) {
    const KeptAside kept_aside;
    if (!prosper::host::direct_memory_export_available())
        GTEST_SKIP() << "no access to /dev/udmabuf";
    prosper::test::DeferredResultMapping memory(3 * kSlot);
    ASSERT_TRUE(memory.ok());
    live::execute_live_compute_items({});
    uint8_t *const a = memory.view(0), *const b = a + kSlot, *const c = b + kSlot;
    const auto first = texels(1);
    auto second = texels(2), third = texels(3);
    tile(a, first);
    tile(b, second);
    tile(c, third);
    const uint64_t in_place = live::gpu_detile_counters().in_place;
    ASSERT_TRUE(copy_row(a, c, 9));
    take_row(third, first, 9);
    if (live::gpu_detile_counters().in_place == in_place)
        GTEST_SKIP() << "this device does not bind guest memory in place";

    const uint64_t before = live::live_compute_chained_dispatches();
    const uint64_t home = prosper::host::guest_result_bytes_copied_home();
    live::set_live_compute_chain_on_own_device_for_test(true);
    chained = true;
    const bool ran = copy_row(a, b, 3) && invert_words(b) && copy_row(b, c, 0);
    chained = false;
    live::set_live_compute_chain_on_own_device_for_test(false);
    ASSERT_TRUE(ran);
    EXPECT_EQ(live::live_compute_chained_dispatches(), before + 3);
    EXPECT_EQ(prosper::host::guest_result_bytes_copied_home(), home);

    take_row(second, first, 3);
    std::vector<uint32_t> guest(tiled_surface_bytes(kSize, kSize, kMode, 0, 4) / 4);
    tile(reinterpret_cast<uint8_t*>(guest.data()), second);
    for (uint32_t i = 0; i < kLanes; ++i) guest[i] = ~guest[i];
    second = detile(reinterpret_cast<const uint8_t*>(guest.data()));
    take_row(third, second, 0);
    EXPECT_EQ(detile(c), third);
    EXPECT_EQ(detile(b), second);
    live::retire_chained_live_compute();
}

// X, then Y by a dispatch nobody waits for, then X again: the last one is no repetition of the first.
// The size is one that only the CPU can compare (not a multiple of 16 bytes).
TEST(GpuDetileSeed, AResultNobodyLookedAtEndsTheRepetition) {
    if (!prosper::host::direct_memory_export_available())
        GTEST_SKIP() << "no access to /dev/udmabuf";
    constexpr uint32_t kOdd = 257;
    prosper::test::DeferredResultMapping memory(2 * kSlot);
    ASSERT_TRUE(memory.ok());
    live::execute_live_compute_items({});
    uint8_t *const from = memory.view(0), *const to = from + kSlot;
    const auto fill = [&](uint32_t salt) {
        std::vector<uint32_t> values(size_t{kOdd} * kOdd);
        for (uint32_t i = 0; i < values.size(); ++i) values[i] = (i + salt) * 0x9e3779b9u;
        tile_surface(from, reinterpret_cast<const uint8_t*>(values.data()), kOdd, kOdd, kMode, 0,
                     4);
        prosper::host::guest_write_watch_notify_host_write_done(reinterpret_cast<uint64_t>(from),
                                                                kSlot);
        return std::vector<uint32_t>(values.begin(), values.begin() + kLanes);
    };
    const auto copy = [&](bool wait) {
        const uint32_t code[] = {0x7e080300u, 0x7e0a0280u,   // v4 = x, v5 = 0
                                 0xf0000f08u, 0x00000004u, 0xbf8c3f70u,   // load, wait
                                 0xf0200f08u, 0x00020004u, 0xbf810000u};
        ShaderResource source = image(4, from), target = image(5, to);
        for (ShaderResource* r : {&source, &target}) {
            r->width = r->height = kOdd;
            r->size = static_cast<uint32_t>(tiled_surface_bytes(kOdd, kOdd, kMode, 0, 4));
        }
        chained = !wait;
        const bool ran = run(code, std::size(code), {source, target});
        chained = false;
        return ran;
    };
    live::set_live_compute_chain_on_own_device_for_test(true);
    const uint64_t before = live::live_compute_chained_dispatches();
    std::vector<uint32_t> x;
    for (int i = 0; i < 3; ++i) {   // until the image is kept and its result is remembered
        x = fill(1);
        ASSERT_TRUE(copy(true));
    }
    fill(2);
    ASSERT_TRUE(copy(false));
    EXPECT_EQ(live::live_compute_chained_dispatches(), before + 1);
    live::retire_chained_live_compute();   // it reads the image that is filled next
    fill(1);
    ASSERT_TRUE(copy(true));
    live::set_live_compute_chain_on_own_device_for_test(false);

    std::vector<uint32_t> stored(size_t{kOdd} * kOdd);
    detile_surface(reinterpret_cast<uint8_t*>(stored.data()), to, kOdd, kOdd, kMode, 0, 4);
    stored.resize(kLanes);
    EXPECT_EQ(stored, x);
    live::retire_chained_live_compute();
}

// The pages were promised to the GPU, and then the driver refused the submit.
TEST(GpuDetileSeed, AKeptResultSurvivesAFailedSubmit) {
    if (!prosper::host::direct_memory_export_available())
        GTEST_SKIP() << "no access to /dev/udmabuf";
    prosper::test::DeferredResultMapping memory(2 * kSlot);
    ASSERT_TRUE(memory.ok());
    live::execute_live_compute_items({});
    uint8_t *const a = memory.view(0), *const b = a + kSlot;
    const auto first = texels(1);
    auto second = texels(2);
    tile(a, first);
    tile(b, second);
    const uint64_t before = live::live_compute_chained_dispatches();
    live::set_live_compute_chain_on_own_device_for_test(true);
    chained = true;
    ASSERT_TRUE(copy_row(a, b, 3));
    if (live::live_compute_chained_dispatches() == before)
        GTEST_SKIP() << "this device does not bind guest memory in place";
    live::live_compute_force_next_queue_submit_result_for_test(VK_ERROR_OUT_OF_HOST_MEMORY);
    EXPECT_FALSE(invert_words(b));
    chained = false;
    live::set_live_compute_chain_on_own_device_for_test(false);
    take_row(second, first, 3);
    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(detile(b), second) << "the first dispatch ran, the second did not";
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(5))
        << "nobody has to give up waiting";
}

struct TailLevel {
    uint32_t width, height, x, y;
};
struct TailTexel {
    DataFormat format;
    uint32_t components;
};
constexpr uint32_t kBlock = 0x10000;
ShaderResource tail_image(uint32_t binding, const uint8_t* at, TailTexel texel, TailLevel level) {
    ShaderResource r = image(binding, at);
    r.format = texel.format;
    r.num_components = texel.components;
    r.width = level.width;
    r.height = level.height;
    r.in_mip_tail = true;
    r.mip_tail_bytes = r.size = kBlock;
    r.mip_tail_x = level.x;
    r.mip_tail_y = level.y;
    return r;
}
// `at`'s block with some bytes in one row of one level replaced.
void put_in_tail(std::vector<uint8_t>& block, uint32_t bytes, TailLevel level, uint32_t row,
                 const uint8_t* values, size_t count) {
    std::vector<uint8_t> rows(size_t{level.width} * bytes * level.height);
    detile_surface_level(rows.data(), block.data(), kBlock, level.width, level.height, kMode, bytes,
                         level.x, level.y);
    std::memcpy(&rows[size_t{level.width} * bytes * row], values, count);
    tile_surface_level(block.data(), kBlock, rows.data(), level.width, level.height, kMode, bytes,
                       level.x, level.y);
}
class GpuDetileTail : public testing::TestWithParam<std::tuple<TailTexel, TailLevel>> {};

// One level of a mip tail is read from its block and stored into another one. The GPU does both,
// nobody waits, and the other levels in the block keep every byte.
TEST_P(GpuDetileTail, OneLevelIsReadAndStoredWhereItIs) {
    if (!prosper::host::direct_memory_export_available())
        GTEST_SKIP() << "no access to /dev/udmabuf";
    const auto [texel, level] = GetParam();
    const uint32_t bytes = data_format_bytes(texel.format) * texel.components;
    prosper::test::DeferredResultMapping memory(2 * kSlot);
    ASSERT_TRUE(memory.ok());
    live::execute_live_compute_items({});
    uint8_t *const from = memory.view(0), *const to = from + kSlot;
    for (uint32_t i = 0; i < kBlock; ++i) {
        from[i] = static_cast<uint8_t>((i * 37u) ^ (i >> 7));
        to[i] = static_cast<uint8_t>((i * 11u) ^ (i >> 5));
    }
    // The first lanes copy row 1; those past the level's edge read and store nothing.
    const std::vector<uint8_t> source_block(from, from + kBlock);
    std::vector<uint8_t> expected(to, to + kBlock);
    const size_t row = size_t{level.width} * bytes;
    std::vector<uint8_t> source(row * level.height);
    detile_surface_level(source.data(), source_block.data(), kBlock, level.width, level.height,
                         kMode, bytes, level.x, level.y);
    put_in_tail(expected, bytes, level, 1, &source[row],
                size_t{std::min(level.width, kLanes)} * bytes);

    const uint32_t code[] = {0x7e080300u, 0x7e0a02ffu, 1u,          0xf0000f08u, 0x00000004u,
                             0xbf8c3f70u, 0xf0200f08u, 0x00020004u, 0xbf810000u};
    const uint64_t before = live::live_compute_chained_dispatches();
    const uint64_t in_place = live::gpu_detile_counters().in_place;
    live::set_live_compute_chain_on_own_device_for_test(true);
    chained = true;
    const std::vector<ShaderResource> images{tail_image(4, from, texel, level),
                                             tail_image(5, to, texel, level)};
    const uint64_t fewest = live::gpu_detile_fewest_bytes().exchange(0);   // small ones too
    const bool ran = run(code, std::size(code), images) && run(code, std::size(code), images);
    chained = false;
    live::gpu_detile_fewest_bytes() = fewest;
    live::set_live_compute_chain_on_own_device_for_test(false);
    ASSERT_TRUE(ran);
    EXPECT_EQ(live::live_compute_chained_dispatches(), before + 2);
    EXPECT_EQ(live::gpu_detile_counters().in_place, in_place + 4) << "two images, twice";
    EXPECT_TRUE(guest_readable(reinterpret_cast<uint64_t>(to), kBlock));
    EXPECT_EQ(std::memcmp(to, expected.data(), kBlock), 0);
    live::retire_chained_live_compute();
}

INSTANTIATE_TEST_SUITE_P(
    Words, GpuDetileTail,
    testing::Combine(testing::Values(TailTexel{DataFormat::Uint32, 1},
                                     TailTexel{DataFormat::Uint16, 1}),
                     testing::Values(TailLevel{64, 64, 64, 0}, TailLevel{32, 8, 0, 64},
                                     TailLevel{16, 16, 16, 96}, TailLevel{2, 2, 40, 100})));
INSTANTIATE_TEST_SUITE_P(WideTexels, GpuDetileTail,
                         testing::Combine(testing::Values(TailTexel{DataFormat::Uint32, 4},
                                                          TailTexel{DataFormat::Uint16, 4}),
                                          testing::Values(TailLevel{32, 32, 32, 0},
                                                          TailLevel{16, 4, 0, 32},
                                                          TailLevel{1, 2, 9, 51})));

// Both are written by one dispatch: levels that share no texel do not have to wait for each other.
TEST(GpuDetileSeed, TwoLevelsOfOneTailAreStoredTogether) {
    if (!prosper::host::direct_memory_export_available())
        GTEST_SKIP() << "no access to /dev/udmabuf";
    prosper::test::DeferredResultMapping memory(kSlot);
    ASSERT_TRUE(memory.ok());
    live::execute_live_compute_items({});
    uint8_t* const block = memory.view(0);
    for (uint32_t i = 0; i < kBlock; ++i) block[i] = static_cast<uint8_t>((i * 11u) ^ (i >> 5));
    constexpr TailTexel kTexel{DataFormat::Uint32, 1};
    constexpr TailLevel kLarge{64, 64, 64, 0}, kSmall{32, 32, 0, 64};
    std::vector<uint32_t> lanes(kLanes);
    for (uint32_t i = 0; i < kLanes; ++i) lanes[i] = i;
    std::vector<uint8_t> expected(block, block + kBlock);
    const auto* const values = reinterpret_cast<const uint8_t*>(lanes.data());
    put_in_tail(expected, 4, kLarge, 1, values, size_t{64} * 4);
    put_in_tail(expected, 4, kSmall, 1, values, size_t{32} * 4);

    // v4 = x, v5 = 1; image_store v0, which is x, to s[0:7] and to s[8:15]
    const uint32_t code[] = {0x7e080300u, 0x7e0a0281u, 0xf0200f08u, 0x00000004u,
                             0xf0200f08u, 0x00020004u, 0xbf810000u};
    const uint64_t before = live::live_compute_chained_dispatches();
    live::set_live_compute_chain_on_own_device_for_test(true);
    chained = true;
    const bool ran =
        run(code, std::size(code),
            {tail_image(4, block, kTexel, kLarge), tail_image(5, block, kTexel, kSmall)});
    chained = false;
    live::set_live_compute_chain_on_own_device_for_test(false);
    ASSERT_TRUE(ran);
    EXPECT_EQ(live::live_compute_chained_dispatches(), before + 1);
    EXPECT_TRUE(guest_readable(reinterpret_cast<uint64_t>(block), kBlock));
    EXPECT_EQ(std::memcmp(block, expected.data(), kBlock), 0);
    live::retire_chained_live_compute();
}
