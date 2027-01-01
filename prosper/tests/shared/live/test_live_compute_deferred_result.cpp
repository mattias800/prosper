// A tiled compute result that is not copied to guest memory until somebody reads it. Runs real
// dispatches through the live compute backend on direct memory with real page faults, and checks
// every reader against bytes tiled on the CPU.
#include "fixtures/deferred_result_mapping.hpp"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/capture/gpu_capture_bundle.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/result_handover.hpp"
#include "gpu/memory/guest_memory_table.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/tile.hpp"
#include "host/memory/guest_memory_copy.hpp"
#include "shared/live/guest_source_read.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/tail_store_in_place.hpp"

#include <vulkan/vulkan.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <iterator>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

namespace {

using namespace prosper::gpu;
using namespace prosper::host;

// 128x128 32-bit texels in 64 KiB blocks: exactly one block, 16 pages.
constexpr uint32_t kSide = 128, kLocalY = 8;
constexpr size_t kBytes = size_t{kSide} * kSide * 4;

ShaderResource image(uint8_t* at, uint32_t binding, uint32_t sgpr) {
    ShaderResource r{};
    r.cls = ResourceClass::StorageImage;
    r.binding = binding;
    r.sgpr_base = sgpr;
    r.img_dim = 1;
    r.format = DataFormat::Uint32;
    r.num_components = 1;
    r.width = r.height = kSide;
    r.depth = 1;
    r.size = kBytes;
    r.tile_mode = static_cast<uint32_t>(TileMode::Sw64KbRX);
    r.gpu_addr = reinterpret_cast<uint64_t>(at);
    for (unsigned c = 0; c < 4; ++c) r.swizzle[c] = 4 + c;
    return r;
}

ComputeItem dispatch(const std::vector<uint32_t>& code, std::vector<ShaderResource> images,
                     uint64_t code_addr, bool typed = true) {
    ShaderResourceTable table;
    table.resources = std::move(images);
    ComputeShaderConfig config;
    config.user_sgprs.resize(24);
    config.local_x = kSide;
    config.local_y = kLocalY;
    config.local_z = 1;
    config.tidig_comp_cnt = 1;
    if (typed)
        config.native_storage_format_support =
            native_storage_format_support_bit(DataFormat::Uint32, 1) |
            native_storage_format_support_bit(DataFormat::Uint8, 1);
    ComputeItem item;
    item.spirv = recompile_compute(code.data(), code.size(), &table, config);
    item.user_sgprs = config.user_sgprs;
    item.resources = std::make_shared<ShaderResourceTable>(table);
    item.code_addr = code_addr;
    item.launch.threads_x = item.launch.local_x = kSide;
    item.launch.threads_y = item.launch.local_y = kLocalY;
    item.launch.threads_z = item.launch.local_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    return item;
}

// v4 = x, and per row block v5 = y.
void for_rows(std::vector<uint32_t>& code, const std::vector<uint32_t>& body) {
    code.push_back(0x7e080300u);   // v_mov_b32 v4, v0
    for (uint32_t y = 0; y < kSide; y += kLocalY) {
        code.insert(code.end(), {0x4a0a02ffu, y});   // v_add_nc_u32 v5, y, v1
        code.insert(code.end(), body.begin(), body.end());
    }
    code.push_back(0xbf810000u);   // s_endpgm
}

uint32_t texel(uint32_t x, uint32_t y, uint32_t key) {
    return (x | y << 8) ^ key;
}

// Texel (x, y) = (x | y << 8) ^ key.
ComputeItem writer(uint8_t* to, uint32_t key) {
    std::vector<uint32_t> code;
    for_rows(code, {0x34040a88u,         // v_lshlrev_b32 v2, 8, v5
                    0x38040902u,         // v_or_b32 v2, v2, v4
                    0x3a0404ffu, key,    // v_xor_b32 v2, key, v2
                    0xf0200108u, 0x00020204u});   // image_store v2 at (v4, v5), s[8:15]
    return dispatch(code, {image(to, 5, 8)}, 0x5eed0001u + key);
}

// Texel (x, y) = (x | y << 8) ^ key in the first `kLocalY` rows; the others stay as they are.
ComputeItem top_writer(uint8_t* to, uint32_t key) {
    const std::vector<uint32_t> code{0x7e080300u, 0x7e0a0301u,   // v4 = x, v5 = y
                                     0x34040a88u, 0x38040902u, 0x3a0404ffu, key,
                                     0xf0200108u, 0x00020204u, 0xbf810000u};
    return dispatch(code, {image(to, 5, 8)}, 0x5eed4001u + key);
}

// The same rows further down: 64 to 64 + kLocalY.
ComputeItem lower_writer(uint8_t* to, uint32_t key) {
    const std::vector<uint32_t> code{0x7e080300u, 0x4a0a02c0u,   // v4 = x, v5 = y + 64
                                     0x34040a88u, 0x38040902u, 0x3a0404ffu, key,
                                     0xf0200108u, 0x00020204u, 0xbf810000u};
    return dispatch(code, {image(to, 5, 8)}, 0x5eed6001u + key);
}

ComputeItem copier(uint8_t* from, uint8_t* to) {
    std::vector<uint32_t> code;
    for_rows(code, {0xf0000108u, 0x00020804u, 0xbf8c3f70u,   // image_load v8, s[8:15]; s_waitcnt
                    0xf0200108u, 0x00040804u});   // image_store v8, s[16:23]
    return dispatch(code, {image(from, 5, 8), image(to, 6, 16)}, 0x5eed1001u);
}

// The same with key = the first word of `one` ^ the first word of `two`, both guest buffers.
ComputeItem writer_by_buffers(uint8_t* to, const std::vector<uint32_t>& one,
                              const std::vector<uint32_t>& two) {
    std::vector<uint32_t> code;
    for_rows(code, {0x34040a88u, 0x38040902u,   // v2 = x | y << 8
                    0x7e1a0280u,   // v_mov_b32 v13, 0
                    0xe00c2000u, 0x8000090du,   // v9..12 = the first four words of s[0:3]
                    0xe00c2000u, 0x80040e0du,   // v14..17 = those of s[16:19]
                    0xbf8c0000u,   // wait for them
                    0x3a040509u, 0x3a04050eu,   // v2 ^= v9, v2 ^= v14
                    0xf0200108u, 0x00020204u});
    const auto buffer = [](const std::vector<uint32_t>& words, uint32_t binding, uint32_t sgpr) {
        ShaderResource r{};
        r.cls = ResourceClass::ConstantBuffer;
        r.binding = binding;
        r.sgpr_base = sgpr;
        r.format = DataFormat::Uint32;
        r.num_components = 4;
        r.stride = 16;
        r.size = static_cast<uint32_t>(words.size() * 4);
        r.gpu_addr = reinterpret_cast<uint64_t>(words.data());
        return r;
    };
    return dispatch(code, {image(to, 5, 8), buffer(one, 2, 0), buffer(two, 3, 16)}, 0x5eed3001u);
}

std::vector<uint8_t> tiled(uint32_t key) {
    std::vector<uint32_t> linear(size_t{kSide} * kSide);
    for (uint32_t y = 0; y < kSide; ++y)
        for (uint32_t x = 0; x < kSide; ++x) linear[y * kSide + x] = texel(x, y, key);
    std::vector<uint8_t> out(kBytes);
    tile_surface(out.data(), reinterpret_cast<const uint8_t*>(linear.data()), kSide, kSide,
                 static_cast<uint32_t>(TileMode::Sw64KbRX), 0, 4);
    return out;
}

void run(const ComputeItem& item) {
    ASSERT_FALSE(item.spirv.empty());
    ASSERT_TRUE(prosper::frontend::execute_live_compute_items({item}));
}

// Results wait beside guest memory, as on a discrete GPU.
struct KeptAside {
    bool before = std::exchange(prosper::frontend::results_stored_in_place(), false);
    KeptAside() = default;
    KeptAside(const KeptAside&) = delete;
    KeptAside& operator=(const KeptAside&) = delete;
    ~KeptAside() { prosper::frontend::results_stored_in_place() = before; }
};

class LiveComputeDeferredResult : public ::testing::Test {
protected:
    explicit LiveComputeDeferredResult(size_t images = 4) : mapping_(kBytes * images) {}
    void SetUp() override {
        ASSERT_TRUE(mapping_.ok());
        before_ = deferred_guest_result_stats();
    }
    struct Since : DeferredGuestResultStats {
        uint64_t home() const {   // whoever asked for them
            return std::accumulate(home_bytes.begin(), home_bytes.end(), uint64_t{0});
        }
    };
    Since since() const {
        Since now{deferred_guest_result_stats()};
        for (size_t i = 0; i < now.home_bytes.size(); ++i)
            now.home_bytes[i] -= before_.home_bytes[i];
        now.deferred_results -= before_.deferred_results;
        now.unread_bytes -= before_.unread_bytes;
        now.eager_results -= before_.eager_results;
        return now;
    }
    prosper::test::DeferredResultMapping mapping_;
    DeferredGuestResultStats before_;
};

TEST_F(LiveComputeDeferredResult, TheGuestReadsTheTiledResultThroughEveryView) {
    const KeptAside kept_aside;
    std::memset(mapping_.view(0), 0xee, kBytes);
    run(writer(mapping_.view(0), 0x11110000u));
    ASSERT_EQ(since().deferred_results, 1u) << "the result was written back at once";
    EXPECT_EQ(mapping_.backing(0x3000), 0xee) << "nothing asked for these bytes yet";
    const auto expected = tiled(0x11110000u);
    EXPECT_EQ(std::memcmp(mapping_.view(1), expected.data(), kBytes), 0);
    EXPECT_EQ(std::memcmp(mapping_.view(0), expected.data(), kBytes), 0);
}

// The same for an image without tiling, which may start in the middle of a page.
TEST_F(LiveComputeDeferredResult, ALinearResultWaitsForItsReaderToo) {
    const KeptAside kept_aside;
    constexpr size_t kStart = 0x1000, kRow = size_t{kSide} * 4;
    std::memset(mapping_.view(0), 0xee, kBytes * 4);
    const auto linear = [](ComputeItem item) {
        for (auto& r : item.resources->resources) {
            r.tile_mode = 0;
            r.height += kLocalY;   // rows that no thread stores
            r.size += kLocalY * kRow;
        }
        return item;
    };
    std::vector<uint32_t> expected;
    for (uint32_t y = 0; y < kSide; ++y)
        for (uint32_t x = 0; x < kSide; ++x) expected.push_back(texel(x, y, 0x33330000u));
    expected.resize(expected.size() + size_t{kLocalY} * kSide, 0xeeeeeeeeu);
    const size_t bytes = expected.size() * 4;
    ASSERT_EQ(bytes % 0x1000, 0u) << "an image that shares a page is stored in place instead";
    run(linear(writer(mapping_.view(0) + kStart, 0x33330000u)));
    ASSERT_EQ(since().deferred_results, 1u) << "the result was written back at once";
    EXPECT_EQ(mapping_.backing(0x3000), 0xee) << "nothing asked for these bytes yet";
    run(linear(copier(mapping_.view(0) + kStart, mapping_.view(0) + kBytes * 2)));
    EXPECT_EQ(std::memcmp(mapping_.view(1) + kBytes * 2, expected.data(), bytes), 0);
    EXPECT_EQ(std::memcmp(mapping_.view(1) + kStart, expected.data(), bytes), 0);
    EXPECT_EQ(mapping_.view(0)[kStart - 1], 0xee) << "the bytes before the image";
}

// Metadata that is zero everywhere says the game cleared the image: the texels in guest memory are
// what was there before. A program that stores 8 of the 128 rows leaves zero in the others.
TEST_F(LiveComputeDeferredResult, AnImageClearedToZeroStartsAtZero) {
    for (const bool typed : {true, false}) {
        for (const uint8_t code : {uint8_t{0x00}, uint8_t{0xff}}) {
            SCOPED_TRACE(::testing::Message() << "typed " << typed << " code " << int{code});
            uint8_t* const at = mapping_.view(0);
            std::memset(at, 0xc7, kBytes);
            ShaderResource target = image(at, 5, 8);
            target.compression_enabled = target.write_compress_enabled = true;
            target.meta_pipe_aligned = true;
            target.metadata_addr = target.gpu_addr;   // the footprint only needs an address
            std::vector<uint8_t> metadata(gpu_capture_dcc_metadata_footprint(target), code);
            ASSERT_FALSE(metadata.empty());
            target.metadata_addr = reinterpret_cast<uint64_t>(metadata.data());
            target.dcc_metadata_size = metadata.size();
            const ComputeItem item = dispatch({0x7e080300u, 0x7e0a0301u,   // v4 = x, v5 = y
                                               0x7e0402ffu, 0x12345678u,   // v2
                                               0xf0200108u, 0x00020204u,   // image_store v2
                                               0xbf810000u},
                                              {target}, 0x5eed2001u + typed, typed);
            run(item);
            std::vector<uint8_t> linear(kBytes);
            detile_surface(linear.data(), mapping_.view(1), kSide, kSide, target.tile_mode, 0, 4);
            uint32_t stored = 0, untouched = 0;
            std::memcpy(&stored, linear.data() + (size_t{kLocalY} * kSide - 1) * 4, 4);
            std::memcpy(&untouched, linear.data() + size_t{kLocalY} * kSide * 4, 4);
            EXPECT_EQ(stored, 0x12345678u);
            EXPECT_EQ(untouched, code ? 0xc7c7c7c7u : 0u);
            EXPECT_TRUE(std::ranges::all_of(metadata, [](uint8_t m) { return m == 0xff; }));
        }
    }
}

// Texel (x, y) = the low byte of x ^ (y << 1) ^ key, in an image with compression metadata.
ComputeItem small_texel_writer(uint8_t* to, uint32_t key, std::vector<uint8_t>& metadata,
                               uint8_t code) {
    ShaderResource target = image(to, 5, 8);
    target.format = DataFormat::Uint8;   // 128x128 of them also take one 64 KiB block
    target.compression_enabled = target.write_compress_enabled = true;
    target.meta_pipe_aligned = true;
    target.metadata_addr = target.gpu_addr;   // the footprint only needs an address
    metadata.assign(gpu_capture_dcc_metadata_footprint(target), code);
    target.metadata_addr = reinterpret_cast<uint64_t>(metadata.data());
    target.dcc_metadata_size = metadata.size();
    std::vector<uint32_t> program;
    for_rows(program, {0x34040a81u,         // v_lshlrev_b32 v2, 1, v5
                       0x3a040902u,         // v_xor_b32 v2, v2, v4
                       0x3a0404ffu, key,    // v_xor_b32 v2, key, v2
                       0xf0200108u, 0x00020204u});
    return dispatch(program, {target}, 0x5eed4001u + key);
}

void expect_small_texels(const uint8_t* at, uint32_t key) {
    std::vector<uint8_t> linear(size_t{kSide} * kSide);
    detile_surface(linear.data(), at, kSide, kSide, static_cast<uint32_t>(TileMode::Sw64KbRX), 0,
                   1);
    size_t wrong = 0;
    for (uint32_t y = 0; y < kSide; ++y)
        for (uint32_t x = 0; x < kSide; ++x)
            wrong += linear[y * kSide + x] != static_cast<uint8_t>(x ^ y << 1 ^ key);
    EXPECT_EQ(wrong, 0u) << "key " << key;
}

bool says_uncompressed(const std::vector<uint8_t>& metadata) {
    return !metadata.empty() &&
           std::ranges::all_of(metadata, [](uint8_t code) { return code == 0xff; });
}

// Compression metadata does not send a small-texel result to guest memory at once.
TEST_F(LiveComputeDeferredResult, ASmallTexelResultWithMetadataWaitsForItsReader) {
    const KeptAside kept_aside;
    uint32_t key = 0x21;
    for (const uint8_t code : {uint8_t{0x00}, uint8_t{0xff}}) {
        SCOPED_TRACE(int{code});
        std::memset(mapping_.view(0), 0xee, kBytes);
        const uint64_t kept = since().deferred_results;
        std::vector<uint8_t> metadata;
        run(small_texel_writer(mapping_.view(0), ++key, metadata, code));
        ASSERT_EQ(since().deferred_results, kept + 1) << "the result was written back at once";
        EXPECT_EQ(mapping_.backing(0x3000), 0xee) << "nothing asked for these bytes yet";
        EXPECT_TRUE(says_uncompressed(metadata));
        expect_small_texels(mapping_.view(1), key);
    }
}

TEST_F(LiveComputeDeferredResult, AReplacedResultIsNeverCopied) {
    const KeptAside kept_aside;
    for (uint32_t frame = 1; frame <= 6; ++frame) run(writer(mapping_.view(0), frame << 16));
    EXPECT_EQ(since().unread_bytes, 5u * kBytes);
    const auto expected = tiled(6u << 16);
    EXPECT_EQ(std::memcmp(mapping_.view(0), expected.data(), kBytes), 0);
}

TEST_F(LiveComputeDeferredResult, ALaterDispatchReadsTheResult) {
    const KeptAside kept_aside;
    for (uint32_t frame = 1; frame <= 4; ++frame) {
        run(writer(mapping_.view(0), frame << 20));
        const uint64_t before = since().home();
        run(copier(mapping_.view(0), mapping_.view(0) + kBytes));
        const auto expected = tiled(frame << 20);
        // The dispatch read the first result where it lies: nothing of it came home.
        EXPECT_EQ(since().home(), before);
        EXPECT_NE(mapping_.backing(0x5000), expected[0x5000]);
        ASSERT_EQ(std::memcmp(mapping_.view(1) + kBytes, expected.data(), kBytes), 0)
            << "frame " << frame;
    }
}

// Where the GPU writes guest memory, it stores a whole result there: nothing is kept and no page hidden.
TEST_F(LiveComputeDeferredResult, TheGpuStoresATiledResultInPlace) {
    if (!prosper::frontend::results_stored_in_place()) GTEST_SKIP() << "switched off";
    std::memset(mapping_.view(0), 0xee, kBytes * 2);
    for (uint32_t frame = 1; frame <= 3; ++frame) {
        run(writer(mapping_.view(0), frame << 16));
        if (since().deferred_results) GTEST_SKIP() << "this device does not import guest memory";
        const auto expected = tiled(frame << 16);
        EXPECT_EQ(std::memcmp(mapping_.view(1), expected.data(), kBytes), 0);
        EXPECT_EQ(std::memcmp(mapping_.view(0), expected.data(), kBytes), 0);
        EXPECT_EQ(mapping_.view(0)[kBytes], 0xee) << "the bytes after the image";
        run(copier(mapping_.view(0), mapping_.view(0) + kBytes * 2));
        EXPECT_EQ(std::memcmp(mapping_.view(1) + kBytes * 2, expected.data(), kBytes), 0);
    }
    EXPECT_EQ(since().home(), 0u);
    EXPECT_EQ(since().eager_results, 0u) << "the CPU wrote a result";
}

// A run of dispatches that write one image, as the executor hands it from one to the next (#5775).
class LiveComputeHandover : public LiveComputeDeferredResult {
protected:
    // Runs `item`, which takes what the one before left and may leave its own result.
    void step(ComputeItem item, bool leaves) {
        item.takes = std::exchange(handover_, nullptr);
        if (leaves) {
            handover_ = std::make_shared<ResultHandover>();
            handover_->images = {item.resources->resources[0].gpu_addr};
            item.gives = handover_;
        }
        const auto taken = item.takes;
        run(item);
        if (leaves) EXPECT_TRUE(handover_->left) << "the image was written back all the same";
        if (taken) EXPECT_TRUE(taken->taken);
    }
    // `whole` everywhere but in the first rows, which are `top`.
    static std::vector<uint8_t> mixed(uint32_t top, uint32_t whole) {
        std::vector<uint32_t> linear(size_t{kSide} * kSide);
        for (uint32_t y = 0; y < kSide; ++y)
            for (uint32_t x = 0; x < kSide; ++x)
                linear[y * kSide + x] = texel(x, y, y < kLocalY ? top : whole);
        std::vector<uint8_t> out(kBytes);
        tile_surface(out.data(), reinterpret_cast<const uint8_t*>(linear.data()), kSide, kSide,
                     static_cast<uint32_t>(TileMode::Sw64KbRX), 0, 4);
        return out;
    }
    void expect_guest(const std::vector<uint8_t>& bytes, const char* when) const {
        EXPECT_EQ(std::memcmp(mapping_.view(1), bytes.data(), kBytes), 0) << when;
    }
    std::shared_ptr<ResultHandover> handover_;
};

TEST_F(LiveComputeHandover, TheLastDispatchWritesWhatAllOfThemStored) {
    run(writer(mapping_.view(0), 0x100000u));
    const uint64_t results = since().deferred_results;
    step(writer(mapping_.view(0), 0x200000u), true);
    step(top_writer(mapping_.view(0), 0x300000u), true);
    step(top_writer(mapping_.view(0), 0x400000u), true);
    EXPECT_EQ(since().deferred_results, results) << "only the last result goes to guest memory";
    step(top_writer(mapping_.view(0), 0x500000u), false);
    expect_guest(mixed(0x500000u, 0x200000u), "after the run");
}

TEST_F(LiveComputeHandover, ARunStartsFromWhatTheGuestStored) {
    run(writer(mapping_.view(0), 0x100000u));
    const auto stored = tiled(0x700000u);
    std::memcpy(mapping_.view(0), stored.data(), kBytes);
    step(top_writer(mapping_.view(0), 0x300000u), true);
    step(top_writer(mapping_.view(0), 0x400000u), false);
    expect_guest(mixed(0x400000u, 0x700000u), "after the run");
}

TEST_F(LiveComputeHandover, AResultThatNobodyTakesIsWrittenOnItsOwn) {
    run(writer(mapping_.view(0), 0x100000u));
    const ComputeItem giver = writer(mapping_.view(0), 0x200000u);
    step(giver, true);
    ComputeItem only = write_back_only(giver);
    only.takes = handover_;
    run(only);
    EXPECT_FALSE(handover_->outstanding());
    expect_guest(tiled(0x200000u), "after the write-back alone");
}

TEST_F(LiveComputeHandover, ADispatchThatCannotTakeTheImageDoesNotRunBeforeIt) {
    run(writer(mapping_.view(0), 0x100000u));
    const ComputeItem giver = writer(mapping_.view(0), 0x200000u);
    step(giver, true);
    ComputeItem reader = copier(mapping_.view(0), mapping_.view(0) + kBytes);
    reader.takes = handover_;
    EXPECT_FALSE(prosper::frontend::execute_live_compute_items({reader}))
        << "it does not write the image, so guest memory would never get the result";
    EXPECT_TRUE(handover_->outstanding());
    ComputeItem only = write_back_only(giver);
    only.takes = handover_;
    run(only);
    reader.takes = nullptr;
    run(reader);
    const auto expected = tiled(0x200000u);
    EXPECT_EQ(std::memcmp(mapping_.view(1) + kBytes, expected.data(), kBytes), 0);
}

// The executor gave up on the image. Only that result may be lost.
TEST_F(LiveComputeHandover, AnImageThatNobodyWritesBackDoesNotStopLaterDispatches) {
    run(writer(mapping_.view(0), 0x100000u));
    step(writer(mapping_.view(0), 0x200000u), true);
    run(writer(mapping_.view(0) + kBytes, 0x300000u));
    run(top_writer(mapping_.view(0), 0x400000u));
    expect_guest(mixed(0x400000u, 0x100000u), "from what guest memory holds");
}

// Kena's volume is described as compressed, and its control bytes all say that it is not.
TEST_F(LiveComputeHandover, ACompressedImageIsLeftOnlyWhileItsControlBytesSayUncompressed) {
    std::vector<uint8_t> plane(0x10000 + 0x1000, 0xff);
    const uint64_t at = (reinterpret_cast<uint64_t>(plane.data()) + 0xfff) & ~uint64_t{0xfff};
    const auto compressed = [&](ComputeItem item) {
        ShaderResourceTable table = *item.resources;
        table.resources[0].compression_enabled = true;
        table.resources[0].metadata_addr = at;
        item.resources = std::make_shared<ShaderResourceTable>(std::move(table));
        return item;
    };
    run(compressed(writer(mapping_.view(0), 0x100000u)));
    step(compressed(writer(mapping_.view(0), 0x200000u)), true);
    step(compressed(top_writer(mapping_.view(0), 0x300000u)), false);
    expect_guest(mixed(0x300000u, 0x200000u), "after the run");

    *reinterpret_cast<uint8_t*>(at) = 0x40;
    ComputeItem item = compressed(writer(mapping_.view(0), 0x500000u));
    item.gives = std::make_shared<ResultHandover>();
    item.gives->images = {item.resources->resources[0].gpu_addr};
    run(item);
    EXPECT_FALSE(item.gives->left);
    expect_guest(tiled(0x500000u), "written at once");
    EXPECT_EQ(*reinterpret_cast<uint8_t*>(at), 0xff);
}

// Results are compared with the last one that went to guest memory. A run must not confuse that.
TEST_F(LiveComputeHandover, ARepeatedResultIsStillRecognizedCorrectly) {
    const uint32_t a = 0x100000u, b = 0x200000u, c = 0x300000u;
    for (int round = 0; round < 2; ++round) {
        run(writer(mapping_.view(0), a));
        run(writer(mapping_.view(0), a));
        step(writer(mapping_.view(0), b), true);
        step(writer(mapping_.view(0), a), false);
        expect_guest(tiled(a), "the run ended where it began");
        step(writer(mapping_.view(0), b), true);
        step(writer(mapping_.view(0), c), false);
        expect_guest(tiled(c), "the run ended elsewhere");
        run(writer(mapping_.view(0), a));
        expect_guest(tiled(a), "a dispatch after the run");
    }
}

class LiveComputeUnwaited : public LiveComputeDeferredResult {
protected:
    LiveComputeUnwaited() : LiveComputeDeferredResult(16) {}
    void SetUp() override {
        LiveComputeDeferredResult::SetUp();
        prosper::frontend::set_live_compute_chain_on_own_device_for_test(true);
    }
    void TearDown() override {
        prosper::frontend::set_live_compute_chain_on_own_device_for_test(false);
        prosper::frontend::retire_chained_live_compute();
    }
    // Every image has its own place, so none is compared with an earlier one, which is waited for.
    void write_image(const std::vector<uint32_t>& one, const std::vector<uint32_t>& two) {
        ComputeItem item = writer_by_buffers(mapping_.view(0) + keys_.size() * kBytes, one, two);
        item.may_be_chained = true;
        const uint64_t before = prosper::frontend::live_compute_chained_dispatches();
        run(item);
        EXPECT_EQ(prosper::frontend::live_compute_chained_dispatches(), before + 1)
            << "image " << keys_.size() << " was waited for";
        keys_.push_back(one[0] ^ two[0]);
    }
    static void store(std::vector<uint32_t>& words, uint32_t value) {
        words[0] = value;
        guest_write_watch_notify_host_write_done(reinterpret_cast<uint64_t>(words.data()), 4);
    }
    void check_images() const {
        prosper::frontend::retire_chained_live_compute();   // the guest would wait for a label
        for (size_t i = 0; i < keys_.size(); ++i)
            EXPECT_EQ(std::memcmp(mapping_.view(1) + i * kBytes, tiled(keys_[i]).data(), kBytes), 0)
                << "image " << i;
    }
    std::vector<uint32_t> keys_;
};

// The guest changes the inputs while earlier dispatches may still read them. On a discrete GPU all of
// them go through one block of card memory, which has to grow for the larger ones.
TEST_F(LiveComputeUnwaited, EachDispatchReadsItsOwnInputs) {
    std::vector<uint32_t> small(16), tiny(16), one(200'000), two(200'000);
    for (uint32_t i = 1; i <= 5; ++i) {
        store(small, i << 24);
        store(tiny, i << 18);
        write_image(small, tiny);
        store(small, i << 24 | 0x5a0000u);
        store(one, i << 20);
        write_image(small, one);
    }
    for (uint32_t i = 1; i <= 5; ++i) {
        store(one, i << 24);
        store(two, i << 20);
        write_image(one, two);
    }
    check_images();
}

// Three results that are kept, and a program that takes its addresses from memory: each lane loads a word
// of one of them through the second mapping, returns it, and stores its number right behind.
class LiveComputeByAddress : public LiveComputeUnwaited {
protected:
    static constexpr uint32_t kLanes = 64, kImages = 3;
    static uint64_t offset(uint32_t lane) { return lane % kImages * kBytes + lane * 0x200ull; }
    uint8_t* results() const { return mapping_.view(0) + 15 * kBytes; }
    // Empty when guest memory cannot be exported here.
    ComputeItem reader() {
        constexpr uint32_t kProgram[] = {
            0xe0342000u, 0x80000200u,   // buffer_load_dwordx2 v[2:3], v0, s[0:3], 0 idxen
            0xbf8c3f70u,   // s_waitcnt vmcnt(0)
            0xdc308000u, 0x047d0002u,   // global_load_dword v4, v[2:3], off
            0xbf8c3f70u,   // s_waitcnt vmcnt(0)
            0xe0702000u, 0x80020400u,   // buffer_store_dword v4, v0, s[8:11], 0 idxen
            0xdc708004u, 0x007d0002u,   // global_store_dword v[2:3], v0, off offset:4
            0xbf810000u,
        };
        std::vector<uint32_t> one(16), two(16);
        for (uint32_t i = 0; i < kImages; ++i) {
            store(one, (i + 1) << 24);
            write_image(one, two);
        }
        uint8_t* const pointers = mapping_.view(0) + 14 * kBytes;
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
            const uint64_t at = reinterpret_cast<uint64_t>(mapping_.view(1)) + offset(lane);
            std::memcpy(pointers + size_t{lane} * 8, &at, 8);
        }
        const auto buffer = [](uint8_t* at, uint32_t sgpr, uint32_t stride) {
            ShaderResource r{};
            r.cls = ResourceClass::ConstantBuffer;
            r.sgpr_base = sgpr;
            r.format = DataFormat::Uint32;
            r.num_components = 1;
            r.stride = stride;
            r.size = kLanes * stride;
            r.gpu_addr = reinterpret_cast<uint64_t>(at);
            return r;
        };
        ShaderResourceTable table;
        table.resources = {buffer(pointers, 0, 8), buffer(results(), 8, 4)};
        ComputeItem item;
        const auto memory = current_guest_memory_table();
        if (!memory) return item;
        add_guest_memory_table(table, *memory);
        for (uint32_t i = 0; i < table.resources.size(); ++i) table.resources[i].binding = i;
        ComputeShaderConfig config;
        config.local_x = kLanes;
        config.user_sgprs.assign(16, 0);
        item.spirv = recompile_compute(kProgram, std::size(kProgram), &table, config);
        EXPECT_FALSE(item.spirv.empty());
        EXPECT_TRUE(stores_by_address(item.spirv, table));
        item.user_sgprs = config.user_sgprs;
        item.code_addr = 0x4243;
        item.resources = std::make_shared<ShaderResourceTable>(table);
        item.launch.threads_x = item.launch.local_x = kLanes;
        item.launch.threads_y = item.launch.threads_z = 1;
        item.launch.local_y = item.launch.local_z = 1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        item.may_be_chained = true;
        return item;
    }
};

// Such a program may read any result that is kept. It is waited for, and yet the GPU copies them home
// ahead of it: Metal Gear Solid Delta spent 40 % of its time on copies by the CPU. What the program
// stores lands in pages that are still closed.
TEST_F(LiveComputeByAddress, FindsEveryKeptResult) {
    const KeptAside kept_aside;
    const ComputeItem item = reader();
    if (item.spirv.empty()) GTEST_SKIP() << "guest memory cannot be exported here";
    const auto before = deferred_guest_result_stats();
    const uint64_t bound = prosper::frontend::live_compute_in_place_buffers();
    const bool ran = prosper::frontend::execute_live_compute_items({item});
    if (prosper::frontend::live_compute_in_place_buffers() == bound)
        GTEST_SKIP() << "this device does not import guest memory";
    ASSERT_TRUE(ran);
    const auto after = deferred_guest_result_stats();
    EXPECT_GE(after.home_by_gpu_bytes - before.home_by_gpu_bytes, kImages * kBytes);
    EXPECT_EQ(after.home_bytes, before.home_bytes) << "the CPU copied a result";
    for (uint32_t i = 0; i < kImages; ++i) {
        GuestResultView kept;
        EXPECT_FALSE(find_deferred_guest_result(
            reinterpret_cast<uint64_t>(mapping_.view(0)) + i * kBytes, kBytes, kept))
            << "image " << i << " would be read without what the program stored";
    }

    std::vector<std::vector<uint8_t>> expected(kImages);
    for (uint32_t i = 0; i < kImages; ++i) expected[i] = tiled(keys_[i]);
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
        const uint32_t image = lane % kImages;
        uint8_t* const word = expected[image].data() + size_t{lane} * 0x200;
        EXPECT_EQ(std::memcmp(results() + size_t{lane} * 4, word, 4), 0) << "lane " << lane;
        std::memcpy(word + 4, &lane, 4);
    }
    for (uint32_t i = 0; i < kImages; ++i)
        EXPECT_EQ(std::memcmp(mapping_.view(0) + i * kBytes, expected[i].data(), kBytes), 0)
            << "image " << i << " with what the program stored";
}

// The copies were promised to whoever touches the pages. When their submit fails, the CPU has to do them,
// and nobody may wait for a number that no GPU will write.
TEST_F(LiveComputeByAddress, AFailedSubmitStillBringsTheResultsHome) {
    const KeptAside kept_aside;
    const ComputeItem item = reader();
    if (item.spirv.empty()) GTEST_SKIP() << "guest memory cannot be exported here";
    prosper::frontend::live_compute_force_next_queue_submit_result_for_test(
        VK_ERROR_OUT_OF_HOST_MEMORY);
    EXPECT_FALSE(prosper::frontend::execute_live_compute_items({item}));
    prosper::frontend::live_compute_force_next_queue_submit_result_for_test(VK_SUCCESS);
    EXPECT_GE(last_gpu_completion(), submitted_gpu_work()) << "a number is outstanding for good";
    check_images();
}

// The metadata says "uncompressed" before the GPU is done, and whoever reads the texels then waits.
TEST_F(LiveComputeUnwaited, SmallTexelsWithMetadataAreRightForTheirReader) {
    std::vector<std::vector<uint8_t>> metadata(8);
    for (uint32_t i = 0; i < metadata.size(); ++i) {
        ComputeItem item = small_texel_writer(mapping_.view(0) + i * kBytes, i * 29 + 1,
                                              metadata[i], i % 2 ? 0xff : 0x00);
        item.may_be_chained = true;
        const uint64_t before = prosper::frontend::live_compute_chained_dispatches();
        run(item);
        EXPECT_EQ(prosper::frontend::live_compute_chained_dispatches(), before + 1)
            << "image " << i << " was waited for";
        EXPECT_TRUE(says_uncompressed(metadata[i]));
    }
    prosper::frontend::retire_chained_live_compute();
    for (uint32_t i = 0; i < metadata.size(); ++i)
        expect_small_texels(mapping_.view(1) + i * kBytes, i * 29 + 1);
}

TEST_F(LiveComputeUnwaited, ARunOverOneImageIsNotWaitedFor) {
    run(writer(mapping_.view(0), 0x100000u));
    const uint64_t before = prosper::frontend::live_compute_chained_dispatches();
    std::shared_ptr<ResultHandover> handover;
    for (uint32_t i = 1; i <= 20; ++i) {
        ComputeItem item =
            i == 1 ? writer(mapping_.view(0), 1u << 20) : top_writer(mapping_.view(0), i << 20);
        item.may_be_chained = true;
        item.takes = std::exchange(handover, nullptr);
        if (i < 20) {
            handover = std::make_shared<ResultHandover>();
            handover->images = {reinterpret_cast<uint64_t>(mapping_.view(0))};
            item.gives = handover;
        }
        run(item);
        if (item.gives) EXPECT_TRUE(item.gives->left) << i;
    }
    EXPECT_GE(prosper::frontend::live_compute_chained_dispatches(), before + 19)
        << "only the last one may be compared with what guest memory holds (a discrete GPU)";
    // A later dispatch and the guest see the same.
    run(copier(mapping_.view(0), mapping_.view(0) + kBytes));
    prosper::frontend::retire_chained_live_compute();
    EXPECT_EQ(std::memcmp(mapping_.view(1) + kBytes, mapping_.view(1), kBytes), 0);
    std::vector<uint32_t> linear(size_t{kSide} * kSide);
    detile_surface(reinterpret_cast<uint8_t*>(linear.data()), mapping_.view(1), kSide, kSide,
                   static_cast<uint32_t>(TileMode::Sw64KbRX), 0, 4);
    EXPECT_EQ(linear[5], texel(5, 0, 20u << 20)) << "the last dispatch's row";
    EXPECT_EQ(linear[kSide * 100 + 5], texel(5, 100, 1u << 20)) << "the first dispatch's row";
}

// The guest brings back the bytes from before a dispatch that stored a part of the image: what the
// dispatch left in the image is not what these bytes show.
TEST_F(LiveComputeUnwaited, OldBytesAreNotTakenForTheResultThatReplacedThem) {
    const auto old = tiled(7u << 20);
    for (uint32_t i = 1; i <= 6; ++i) {
        std::memcpy(mapping_.view(0), old.data(), kBytes);
        guest_write_watch_notify_host_write_done(reinterpret_cast<uint64_t>(mapping_.view(0)),
                                                 kBytes);
        for (uint32_t n = 2; n < 14;
             ++n) {   // keeps the GPU busy while the next one is finished here
            ComputeItem ahead = writer(mapping_.view(0) + n * kBytes, n << 16);
            ahead.may_be_chained = true;
            run(ahead);
        }
        ComputeItem item = top_writer(mapping_.view(0), i << 16);
        item.may_be_chained = true;
        run(item);
        prosper::frontend::retire_chained_live_compute();
        std::memcpy(mapping_.view(0), old.data(), kBytes);
        guest_write_watch_notify_host_write_done(reinterpret_cast<uint64_t>(mapping_.view(0)),
                                                 kBytes);
        run(lower_writer(mapping_.view(0), i << 24));
        std::vector<uint32_t> linear(size_t{kSide} * kSide);
        detile_surface(reinterpret_cast<uint8_t*>(linear.data()), mapping_.view(1), kSide, kSide,
                       static_cast<uint32_t>(TileMode::Sw64KbRX), 0, 4);
        ASSERT_EQ(linear[5], texel(5, 0, 7u << 20)) << "the first dispatch's row came back, " << i;
        ASSERT_EQ(linear[kSide * 64 + 5], texel(5, 64, i << 24)) << i;
    }
}

// An input that is used again unchanged gets a lasting copy on a discrete GPU. It changes while
// dispatches that read the copy may still be running.
TEST_F(LiveComputeUnwaited, ACopyThatStaysFollowsTheGuest) {
    std::vector<uint32_t> small(16), large(600'000);
    for (uint32_t i = 0; i < 15; ++i) {
        if (i % 5 == 0) store(large, (i + 1) << 24);
        store(small, i << 16);
        write_image(large, small);
    }
    check_images();
}

// The writer uses one guest address of the memory and the reader another, so the reader has an image
// of its own that nobody refreshes for it: only the result's name tells that it is an old picture.
TEST_F(LiveComputeDeferredResult, AReaderThroughAnotherAddressNeverSeesAnOldResult) {
    for (uint32_t frame = 1; frame <= 4; ++frame) {
        run(writer(mapping_.view(1), frame << 20));
        const uint64_t before = since().home();
        run(copier(mapping_.view(0), mapping_.view(0) + kBytes));
        const auto expected = tiled(frame << 20);
        EXPECT_EQ(since().home(), before);
        ASSERT_EQ(std::memcmp(mapping_.view(1) + kBytes, expected.data(), kBytes), 0)
            << "frame " << frame;
    }
}

// Two readers of one result: the second finds the first one's image by the result's name.
TEST_F(LiveComputeDeferredResult, ASecondReaderOfTheSameResultUploadsNothing) {
    run(writer(mapping_.view(0), 7u << 20));
    run(copier(mapping_.view(0), mapping_.view(0) + kBytes));
    const uint64_t seeded = prosper::frontend::live_compute_direct_storage_detile_bytes();
    run(copier(mapping_.view(0), mapping_.view(0) + 2 * kBytes));
    EXPECT_EQ(prosper::frontend::live_compute_direct_storage_detile_bytes() - seeded, kBytes)
        << "only the new destination may be filled from guest memory";
    EXPECT_EQ(std::memcmp(mapping_.view(0) + 2 * kBytes, tiled(7u << 20).data(), kBytes), 0);
}

// Two passes take turns on the same memory, and the reader always runs after the first of them. The
// result has a new name every time but the same bytes, which the reader's image already holds.
TEST_F(LiveComputeDeferredResult, TheSameBytesUnderANewNameUploadNothing) {
    uint8_t* const shared = mapping_.view(0);
    uint8_t* const destination = shared + kBytes;
    const auto frame = [&](uint32_t key) {
        run(writer(mapping_.view(1), 1u << 20));   // through an alias: no image of `shared` changes
        run(writer(mapping_.view(1), key));
        const uint64_t before = prosper::frontend::live_compute_direct_storage_detile_bytes();
        run(copier(shared, destination));
        const uint64_t filled =
            prosper::frontend::live_compute_direct_storage_detile_bytes() - before;
        EXPECT_EQ(std::memcmp(destination, tiled(key).data(), kBytes), 0) << key;
        return filled;
    };
    frame(5u << 20);
    frame(5u << 20);   // `destination` was opened by the comparison above; its image settles here
    const uint64_t repeated = frame(5u << 20);
    const uint64_t changed = frame(6u << 20);
    EXPECT_EQ(changed, repeated + kBytes) << "only different bytes may fill the reader's image";
    EXPECT_EQ(changed - frame(6u << 20), kBytes);
}

// An image is filled with X, a dispatch writes Y into it, and guest memory then holds X once more:
// what the image was filled from says nothing about it any longer.
TEST_F(LiveComputeDeferredResult, AWrittenImageIsNotTakenForItsOldInput) {
    uint8_t* const shared = mapping_.view(0);
    const uint32_t x = 5u << 20, y = 6u << 20;
    for (int frame = 0; frame < 3; ++frame) {
        run(writer(mapping_.view(1), x));
        run(copier(shared, shared + kBytes));
        run(writer(shared, y));
        run(writer(mapping_.view(1), x));
        run(copier(shared, shared + kBytes));
        ASSERT_EQ(std::memcmp(shared + kBytes, tiled(x).data(), kBytes), 0) << "frame " << frame;
    }
}

// The dispatch must see a guest store that lands between producer and consumer.
TEST_F(LiveComputeDeferredResult, AGuestStoreBetweenTwoDispatchesWins) {
    for (uint32_t frame = 1; frame <= 3; ++frame) {
        run(writer(mapping_.view(0), frame << 20));
        auto expected = tiled(frame << 20);
        const uint32_t patch = 0xabcd0000u | frame;
        std::memcpy(mapping_.view(1) + 0x5010, &patch, sizeof patch);
        std::memcpy(expected.data() + 0x5010, &patch, sizeof patch);
        run(copier(mapping_.view(0), mapping_.view(0) + kBytes));
        ASSERT_EQ(std::memcmp(mapping_.view(0) + kBytes, expected.data(), kBytes), 0)
            << "frame " << frame;
    }
}

// The texture path's guest reads (guest_source_read.hpp) take a kept result where it lies.
TEST_F(LiveComputeDeferredResult, ATextureReadCopiesNothingHome) {
    const KeptAside kept_aside;
    run(writer(mapping_.view(0), 9u << 20));
    const auto expected = tiled(9u << 20);
    const auto address = reinterpret_cast<uint64_t>(mapping_.view(1));
    const auto unmapped = [](uint64_t, uint32_t) { return false; };
    std::vector<uint8_t> copied(kBytes);
    EXPECT_EQ(prosper::frontend::copy_guest_source(copied.data(), address, kBytes, unmapped),
              kBytes);
    EXPECT_EQ(copied, expected);
    size_t compared = 0;
    EXPECT_TRUE(prosper::frontend::equal_guest_source_prefix(expected.data(), address, kBytes,
                                                             compared, unmapped));
    EXPECT_EQ(compared, kBytes);
    copied[kBytes - 1] ^= 1;
    EXPECT_FALSE(prosper::frontend::equal_guest_source_prefix(copied.data(), address, kBytes,
                                                              compared, unmapped));
    EXPECT_NE(mapping_.backing(0x5000), expected[0x5000]);
    EXPECT_EQ(deferred_guest_result_stats().faults, before_.faults);
}

// A frame bundle (F9) stores what guest memory holds, also while that is a kept result.
TEST_F(LiveComputeDeferredResult, AFrameBundleHoldsTheKeptBytes) {
    const KeptAside kept_aside;
    run(writer(mapping_.view(0), 4u << 20));
    ASSERT_EQ(since().deferred_results, 1u);
    std::vector<ComputeItem> items{copier(mapping_.view(1), mapping_.view(1) + kBytes)};
    items[0].command_order = 1;
    GpuCaptureMetadata metadata;
    metadata.width = metadata.height = 1;
    GpuCaptureFile capture, stored;
    GpuCaptureBundle bundle;
    std::string error;
    ASSERT_TRUE(capture_submit_items({}, items, {{SubmitOperationKind::Dispatch, 0, 1}}, metadata,
                                     guest_read_prefix, capture, error))
        << error;
    ASSERT_TRUE(append_gpu_capture_bundle(bundle, capture, error)) << error;
    ASSERT_TRUE(materialize_gpu_capture_bundle_submit(bundle, 0, stored, error)) << error;
    const auto source = reinterpret_cast<uint64_t>(mapping_.view(1));
    const auto expected = tiled(4u << 20);
    bool found = false;
    for (const auto& blob : stored.blobs) {
        if (source < blob.guest_addr || source + kBytes > blob.guest_addr + blob.bytes.size())
            continue;
        found = true;
        EXPECT_EQ(
            std::memcmp(blob.bytes.data() + (source - blob.guest_addr), expected.data(), kBytes),
            0);
    }
    EXPECT_TRUE(found) << "the bundle does not hold the dispatch's input";
}

// The failing dispatch has its own buffer, so the older result is what the guest still sees.
TEST_F(LiveComputeDeferredResult, AFailedDispatchLeavesTheOlderResult) {
    const KeptAside kept_aside;
    run(writer(mapping_.view(0), 1u << 20));
    ASSERT_EQ(since().deferred_results, 1u);
    prosper::frontend::live_compute_fail_next_storage_readback_for_test();
    const ComputeItem failing = writer(mapping_.view(0), 2u << 20);
    ASSERT_FALSE(prosper::frontend::execute_live_compute_items({failing}));
    EXPECT_EQ(since().deferred_results, 1u);
    const auto expected = tiled(1u << 20);
    EXPECT_EQ(std::memcmp(mapping_.view(1), expected.data(), kBytes), 0);
    run(writer(mapping_.view(0), 3u << 20));
    EXPECT_EQ(std::memcmp(mapping_.view(1), tiled(3u << 20).data(), kBytes), 0);
}

TEST_F(LiveComputeDeferredResult, MemoryWithoutADirectBackingIsWrittenAtOnce) {
    std::vector<uint8_t> heap(kBytes, 0xee);
    run(writer(heap.data(), 0x22220000u));
    EXPECT_EQ(since().deferred_results, 0u);
    EXPECT_EQ(since().eager_results, 1u);
    EXPECT_EQ(heap, tiled(0x22220000u));
}

}   // namespace
