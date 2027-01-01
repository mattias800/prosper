// test_volume_chain_upload -- the all-in-tail volume chain uploader's contract.
//
// Levels 1..N-1 of a thick-3D tail chain upload through their own in-block origins
// (upload_volume_chain_levels); level zero travels the single-level path. These arms
// pin, against hand-built allocations rather than any live title: the staging math (exact
// offsets, alignment, totals), native byte-identity per level, the R8 1-to-4 broadcast per
// level, and every fail-visible refusal (unmodelled conversion, overrun, non-volume plan).
// A wrong per-level origin binds silent wrong texels, so each level's bytes are asserted,
// not just the return code.
#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/resources/volume_chain_upload.hpp"
#include "gpu/texture/tile.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace prosper::gpu;

namespace {

// A 16^3 R8 four-level pyramid (SW_64KB_S), tiled level by level into one 64 KiB block
// through the proven tail origins, so each level's expected linear bytes are known
// independently of the uploader: detile the same block through the same origin.
constexpr uint32_t kW = 16, kH = 16, kD = 16, kBpe = 1, kTile = 9, kMaxMip = 3;

MipChainPlan make_chain() {
    MipChainPlan plan;
    plan.valid = true;
    plan.level_count = kMaxMip + 1;
    plan.allocation_bytes = 65536;
    plan.levels.resize(plan.level_count);
    for (uint32_t level = 0; level < plan.level_count; ++level) {
        const TiledVolumeTailLayout layout =
            tiled_volume_tail_layout(kW, kH, kD, kBpe, kTile, kMaxMip, level);
        MipChainLevel& out = plan.levels[level];
        out.width = std::max(kW >> level, 1u);
        out.height = std::max(kH >> level, 1u);
        out.depth = std::max(kD >> level, 1u);
        out.in_tail = true;
        out.byte_offset = 0;
        out.byte_size = 65536;
        out.tail_x = layout.tail_x;
        out.tail_y = layout.tail_y;
        out.tail_block_bytes = 65536;
    }
    return plan;
}

} // namespace

TEST(VolumeChainUpload, StagingLayoutIsExact) {
    const MipChainPlan plan = make_chain();
    ASSERT_TRUE(mip_chain_plan_is_volume(plan)) << "fixture really is a volume chain";
    // Backend width 1, alignment 4: L0 4096, L1 512 @4096, L2 64 @4608, L3 8 @4672.
    const VolumeChainStaging staging = volume_chain_staging_layout(plan, 1, 4);
    ASSERT_EQ(staging.offsets.size(), 4u) << "one offset per level";
    EXPECT_EQ(staging.offsets[0], 0u) << "level zero opens the upload";
    EXPECT_EQ(staging.offsets[1], 4096u) << "L1 follows the 4096-byte L0";
    EXPECT_EQ(staging.offsets[2], 4608u) << "L2 follows the 512-byte L1";
    EXPECT_EQ(staging.offsets[3], 4672u) << "L3 follows the 64-byte L2";
    EXPECT_EQ(staging.total_bytes, 4680u) << "total is the exact packed span";
    // Backend width 4 (R8 broadcast): L0 16384, L1 2048 @16384, L2 256 @18432,
    // L3 32 @18688, total 18720.
    const VolumeChainStaging wide = volume_chain_staging_layout(plan, 4, 4);
    EXPECT_EQ(wide.offsets[1], 16384u) << "wide L1 follows the 16384-byte L0";
    EXPECT_EQ(wide.offsets[2], 18432u) << "wide L2 follows the 2048-byte L1";
    EXPECT_EQ(wide.offsets[3], 18688u) << "wide L3 follows the 256-byte L2";
    EXPECT_EQ(wide.total_bytes, 18720u) << "wide total is exact";
    // Refusals, not guesses.
    EXPECT_TRUE(volume_chain_staging_layout(plan, 1, 0).offsets.empty())
        << "zero alignment refuses";
    EXPECT_TRUE(volume_chain_staging_layout(plan, 0, 4).offsets.empty())
        << "zero texel width refuses";
    MipChainPlan invalid;
    EXPECT_TRUE(volume_chain_staging_layout(invalid, 1, 4).offsets.empty())
        << "invalid plan refuses";
    EXPECT_FALSE(mip_chain_plan_is_volume(invalid)) << "invalid plan is not volume";
    MipChainPlan flat = plan;
    flat.levels[2].depth = 0;
    EXPECT_FALSE(mip_chain_plan_is_volume(flat)) << "a depthless level is not a volume chain";
}

TEST(VolumeChainUpload, NativeLevelsAreByteIdentical) {
    const MipChainPlan plan = make_chain();
    // Fill the block with a function of the TILED byte index, then require the
    // uploader's per-level output to equal a direct detile of the same block through the
    // same origin. The direct detile is the independent path (mechanism identity proven
    // in VolumeTailDetileMechanism*); this arm proves the uploader routes each level to
    // its own origin and staging offset.
    std::vector<uint8_t> block(65536);
    for (size_t i = 0; i < block.size(); ++i) block[i] = static_cast<uint8_t>(i * 13u + 5u);
    const VolumeChainStaging staging = volume_chain_staging_layout(plan, 1, 4);
    ASSERT_EQ(staging.total_bytes, 4680u) << "staging math agreed above";
    std::vector<uint8_t> upload(staging.total_bytes, 0xA5);
    ASSERT_TRUE(upload_volume_chain_levels(plan, block.data(), block.size(), kTile, kBpe, 1, false,
                                           upload.data(), upload.size(), staging.offsets.data(),
                                           staging.offsets.size()))
        << "native upload of levels 1..3 succeeds";
    for (uint32_t level = 1; level < plan.level_count; ++level) {
        const MipChainLevel& source = plan.levels[level];
        std::vector<uint8_t> expect(size_t(source.width) * source.height * source.depth);
        ASSERT_TRUE(detile_volume_tail_level(expect.data(), block.data(), block.size(),
                                             source.width, source.height, source.depth, kTile, kBpe,
                                             source.tail_x, source.tail_y))
            << "direct detile admits level " << level;
        EXPECT_EQ(std::memcmp(upload.data() + staging.offsets[level], expect.data(), expect.size()),
                  0)
            << "level " << level << " bytes equal the direct detile";
    }
}

TEST(VolumeChainUpload, R8BroadcastRepeatsPerLevel) {
    const MipChainPlan plan = make_chain();
    std::vector<uint8_t> block(65536);
    for (size_t i = 0; i < block.size(); ++i) block[i] = static_cast<uint8_t>(i * 13u + 5u);
    const VolumeChainStaging staging = volume_chain_staging_layout(plan, 4, 4);
    ASSERT_EQ(staging.total_bytes, 18720u) << "wide staging math agreed above";
    std::vector<uint8_t> upload(staging.total_bytes, 0xA5);
    ASSERT_TRUE(upload_volume_chain_levels(plan, block.data(), block.size(), kTile, 1, 4, true,
                                           upload.data(), upload.size(), staging.offsets.data(),
                                           staging.offsets.size()))
        << "R8 broadcast upload succeeds";
    for (uint32_t level = 1; level < plan.level_count; ++level) {
        const MipChainLevel& source = plan.levels[level];
        std::vector<uint8_t> linear(size_t(source.width) * source.height * source.depth);
        ASSERT_TRUE(detile_volume_tail_level(linear.data(), block.data(), block.size(),
                                             source.width, source.height, source.depth, kTile, 1,
                                             source.tail_x, source.tail_y))
            << "direct detile admits level " << level;
        const uint8_t* out = upload.data() + staging.offsets[level];
        bool replicated = true;
        for (size_t t = 0; t < linear.size(); ++t) {
            if (!(out[t * 4u + 0] == linear[t] && out[t * 4u + 1] == linear[t] &&
                  out[t * 4u + 2] == linear[t] && out[t * 4u + 3] == linear[t])) {
                replicated = false;
                break;
            }
        }
        EXPECT_TRUE(replicated) << "level " << level << " broadcasts every texel 1-to-4";
    }
}

TEST(VolumeChainUpload, RefusalsAreFailVisible) {
    const MipChainPlan plan = make_chain();
    const VolumeChainStaging staging = volume_chain_staging_layout(plan, 1, 4);
    std::vector<uint8_t> block(65536, 0x11);
    std::vector<uint8_t> upload(staging.total_bytes, 0xA5);
    // An unmodelled conversion (2-byte guest to 4-byte backend without broadcast proof).
    EXPECT_FALSE(upload_volume_chain_levels(plan, block.data(), block.size(), kTile, 2, 4, false,
                                            upload.data(), upload.size(), staging.offsets.data(),
                                            staging.offsets.size()))
        << "unmodelled width conversion refuses";
    // A short offset vector cannot name every level.
    const std::vector<uint64_t> short_offsets{0, 4096};
    EXPECT_FALSE(upload_volume_chain_levels(plan, block.data(), block.size(), kTile, 1, 1, false,
                                            upload.data(), upload.size(), short_offsets.data(),
                                            short_offsets.size()))
        << "truncated offsets refuse";
    // A non-volume plan takes the 2D uploader, never this one.
    MipChainPlan flat = plan;
    for (auto& level : flat.levels) level.depth = 0;
    EXPECT_FALSE(upload_volume_chain_levels(flat, block.data(), block.size(), kTile, 1, 1, false,
                                            upload.data(), upload.size(), staging.offsets.data(),
                                            staging.offsets.size()))
        << "depthless plan refuses";
    // The wrong tile mode detiles nothing.
    EXPECT_FALSE(upload_volume_chain_levels(plan, block.data(), block.size(), 5, 1, 1, false,
                                            upload.data(), upload.size(), staging.offsets.data(),
                                            staging.offsets.size()))
        << "non-S3 tile mode refuses";
    EXPECT_EQ(upload[staging.offsets[1]], 0xA5)
        << "no refusal arm leaves partial level bytes behind";
}

// The backend-width agreement the image-creation guard calls: identity, or exactly the
// proven R8 broadcast. The admitted Black Flag shape is Unorm8 x1 guest bytes against a
// 4-byte backend under broadcast; the old 2D rule (equality, always) refuses it, which is
// what stranded every R8 chain before staging.
TEST(VolumeChainBackendAdmission, WidthAgrees) {
    const MipChainPlan plan = make_chain();
    ASSERT_TRUE(mip_chain_plan_is_volume(plan)) << "fixture is a volume chain";
    // The real R8 shape: 1 guest byte, 4 backend bytes, broadcast proven.
    EXPECT_TRUE(volume_chain_backend_width_agrees(plan, 1, 4, true))
        << "R8 volume chain backend width admits";
    EXPECT_TRUE(volume_chain_r8_broadcast_shape(DataFormat::Unorm8, 1))
        << "Unorm8 x1 is the broadcast shape";
    EXPECT_FALSE(volume_chain_r8_broadcast_shape(DataFormat::Unorm8, 2))
        << "Unorm8 x2 is not the broadcast shape";
    EXPECT_FALSE(volume_chain_r8_broadcast_shape(DataFormat::Float16, 1))
        << "Float16 is not the broadcast shape";
    // Native controls: identity at every width the whitelist serves.
    EXPECT_TRUE(volume_chain_backend_width_agrees(plan, 1, 1, false)) << "1-to-1 admits";
    EXPECT_TRUE(volume_chain_backend_width_agrees(plan, 4, 4, false)) << "4-to-4 admits";
    EXPECT_TRUE(volume_chain_backend_width_agrees(plan, 8, 8, false)) << "8-to-8 admits";
    // Negatives: a widening without broadcast proof is staging residue, not texels.
    EXPECT_FALSE(volume_chain_backend_width_agrees(plan, 1, 4, false))
        << "1-to-4 without broadcast refuses (the old equality's R8 hole, inverted)";
    EXPECT_FALSE(volume_chain_backend_width_agrees(plan, 2, 4, true))
        << "broadcast with 2-byte guests refuses (shape mismatch)";
    EXPECT_FALSE(volume_chain_backend_width_agrees(plan, 1, 8, true))
        << "broadcast to 8-byte backends refuses (unproven width)";
    EXPECT_FALSE(volume_chain_backend_width_agrees(plan, 0, 4, true)) << "zero guest width refuses";
    EXPECT_FALSE(volume_chain_backend_width_agrees(plan, 1, 0, false))
        << "zero backend width refuses";
    // A 2D R8 chain takes the thin-2D uploader, never this agreement: depthless plans
    // refuse even at identity widths.
    MipChainPlan flat = plan;
    for (auto& level : flat.levels) level.depth = 0;
    EXPECT_FALSE(volume_chain_backend_width_agrees(flat, 1, 1, false))
        << "2D plan refuses at any width";
    EXPECT_FALSE(volume_chain_backend_width_agrees(flat, 1, 4, true))
        << "2D plan refuses the broadcast too";
    MipChainPlan invalid;
    EXPECT_FALSE(volume_chain_backend_width_agrees(invalid, 1, 1, false)) << "invalid plan refuses";
}

// The destination contract: levels fit the capacity, never overlap (each other or level
// zero), the source covers the whole span, and the level vector matches the count.
// Production passes the mapped staging size, generated offsets and the probed span;
// these arms prove each hand-built violation refuses.
TEST(VolumeChainUpload, BoundsContract) {
    const MipChainPlan plan = make_chain();
    const VolumeChainStaging staging = volume_chain_staging_layout(plan, 1, 4);
    std::vector<uint8_t> block(65536, 0x11);
    std::vector<uint8_t> upload(staging.total_bytes, 0xA5);
    // One byte short of destination capacity refuses, writing nothing.
    EXPECT_FALSE(upload_volume_chain_levels(plan, block.data(), block.size(), kTile, 1, 1, false,
                                            upload.data(), staging.total_bytes - 1,
                                            staging.offsets.data(), staging.offsets.size()))
        << "short destination capacity refuses";
    // A source one byte short of the span refuses BEFORE any detile: the detiler
    // zero-fills short reads and reports success, which would bake zeros in as texels.
    EXPECT_FALSE(upload_volume_chain_levels(plan, block.data(), plan.allocation_bytes - 1, kTile, 1,
                                            1, false, upload.data(), upload.size(),
                                            staging.offsets.data(), staging.offsets.size()))
        << "truncated source refuses before detile";
    // A level vector longer than the count refuses (stray entries name no level).
    MipChainPlan miscount = plan;
    miscount.level_count = 3;
    EXPECT_FALSE(upload_volume_chain_levels(miscount, block.data(), block.size(), kTile, 1, 1,
                                            false, upload.data(), upload.size(),
                                            staging.offsets.data(), staging.offsets.size()))
        << "level count disagreeing with the vector refuses";
    // Overlapping offsets refuse: L2 aimed inside L1's bytes.
    std::vector<uint64_t> overlap = staging.offsets;
    overlap[2] = overlap[1] + 1;
    EXPECT_FALSE(upload_volume_chain_levels(plan, block.data(), block.size(), kTile, 1, 1, false,
                                            upload.data(), upload.size(), overlap.data(),
                                            overlap.size()))
        << "overlapping level offsets refuse";
    // An offset inside level zero's own bytes refuses: L1 aimed at byte 8 of 4096.
    std::vector<uint64_t> into_zero = staging.offsets;
    into_zero[1] = 8;
    EXPECT_FALSE(upload_volume_chain_levels(plan, block.data(), block.size(), kTile, 1, 1, false,
                                            upload.data(), upload.size(), into_zero.data(),
                                            into_zero.size()))
        << "offsets overlapping level zero refuse";
    // Arithmetic overflow refuses: a level no allocation can hold.
    MipChainPlan huge = plan;
    huge.levels[1].width = UINT32_MAX;
    huge.levels[1].height = UINT32_MAX;
    huge.levels[1].depth = UINT32_MAX;
    EXPECT_FALSE(upload_volume_chain_levels(huge, block.data(), block.size(), kTile, 1, 1, false,
                                            upload.data(), upload.size(), staging.offsets.data(),
                                            staging.offsets.size()))
        << "overflowing level extents refuse";
    EXPECT_EQ(upload[staging.offsets[1]], 0xA5)
        << "no bounds arm leaves partial level bytes behind";
}

// --- Chains interleaved per slab (#5561) ---------------------------------------------------------
//
// GTA V's 64x64x32 RGBA8 volume, SW_4KB_S, three levels. A block is 8x16x8 texels and 4096 bytes, so
// one eight-slice slab holds level 2 (2 blocks), level 1 (8) and level 0 (32), in that order. The
// numbers below come from that count and from the guest's own bytes, which repeat every 42 blocks.
namespace {
constexpr uint32_t kGtaTile = 5, kGtaBpe = 4, kGtaMaxMip = 2;
constexpr uint64_t kGtaSlab = 42ull * 4096u;

TiledVolumeMipLayout gta_level(uint32_t level) {
    return tiled_volume_mip_layout(64, 64, 32, kGtaBpe, kGtaTile, kGtaMaxMip, level);
}

// Every texel word holds its own index, so a detiled texel says where it was read from.
std::vector<uint8_t> self_addressed(uint64_t bytes) {
    std::vector<uint8_t> out(static_cast<size_t>(bytes));
    for (uint32_t i = 0; i < bytes / 4u; ++i) std::memcpy(out.data() + size_t{i} * 4u, &i, 4u);
    return out;
}

uint64_t address_of(const std::vector<uint8_t>& linear, uint32_t w, uint32_t h, uint32_t x,
                    uint32_t y, uint32_t z) {
    uint32_t word = 0;
    std::memcpy(&word, linear.data() + ((static_cast<size_t>(z) * h + y) * w + x) * 4u, 4u);
    return static_cast<uint64_t>(word) * 4u;
}
}   // namespace

TEST(VolumeMipLayout, GtaChainIsInterleavedPerSlab) {
    const uint64_t offsets[] = {10ull * 4096u, 2ull * 4096u, 0u};
    for (uint32_t level = 0; level <= kGtaMaxMip; ++level) {
        SCOPED_TRACE(level);
        const TiledVolumeMipLayout layout = gta_level(level);
        ASSERT_TRUE(layout.supported);
        EXPECT_FALSE(layout.in_tail) << "16x16 is larger than the 8x8 tail";
        EXPECT_EQ(layout.slab_bytes, kGtaSlab);
        EXPECT_EQ(layout.allocation_bytes, 4u * kGtaSlab);
        EXPECT_EQ(layout.level_offset, offsets[level]);
        EXPECT_EQ(layout.pitch_blocks, 8u >> level);
    }
}

TEST(VolumeMipLayout, TexelsComeFromTheirOwnSlab) {
    const std::vector<uint8_t> source = self_addressed(4u * kGtaSlab);
    std::vector<uint8_t> level0(size_t{64} * 64u * 32u * 4u);
    ASSERT_TRUE(detile_volume_mip_level(level0.data(), source.data(), source.size(), 64, 64, 32,
                                        kGtaTile, kGtaBpe, gta_level(0)));
    const uint64_t base = 10ull * 4096u;
    EXPECT_EQ(address_of(level0, 64, 64, 0, 0, 0), base);
    EXPECT_EQ(address_of(level0, 64, 64, 1, 0, 0), base + 4u) << "x bit 0 is address bit 2";
    EXPECT_EQ(address_of(level0, 64, 64, 0, 1, 0), base + 8u) << "y bit 0 is address bit 3";
    EXPECT_EQ(address_of(level0, 64, 64, 0, 0, 1), base + 16u) << "z bit 0 is address bit 4";
    EXPECT_EQ(address_of(level0, 64, 64, 8, 0, 0), base + 4096u) << "next block across";
    EXPECT_EQ(address_of(level0, 64, 64, 0, 16, 0), base + 8ull * 4096u) << "next block row";
    EXPECT_EQ(address_of(level0, 64, 64, 0, 0, 8), base + kGtaSlab) << "slice 8 is one slab on";
    EXPECT_EQ(address_of(level0, 64, 64, 63, 63, 31), 4u * kGtaSlab - 4u) << "last texel";

    std::vector<uint8_t> level1(size_t{32} * 32u * 16u * 4u);
    ASSERT_TRUE(detile_volume_mip_level(level1.data(), source.data(), source.size(), 32, 32, 16,
                                        kGtaTile, kGtaBpe, gta_level(1)));
    EXPECT_EQ(address_of(level1, 32, 32, 0, 0, 0), 2ull * 4096u);
    EXPECT_EQ(address_of(level1, 32, 32, 0, 0, 8), 2ull * 4096u + kGtaSlab);
}

// 20x20x20 R8, 4 KiB blocks of 16x16x16. The levels' padded extents round up: 20, 10, 5, 3, 2.
// Level 1 is 10 texels high, over the tail's 8, so the tail starts at level 2 (5x5).
TEST(VolumeMipLayout, TailIsSharedByEverySlab) {
    const TiledVolumeMipLayout level0 = tiled_volume_mip_layout(20, 20, 20, 1, 5, 4, 0);
    ASSERT_TRUE(level0.supported);
    EXPECT_EQ(level0.slab_bytes, 6ull * 4096u)
        << "one tail block, one for level 1, four for level 0";
    EXPECT_EQ(level0.allocation_bytes, 12ull * 4096u) << "20 slices need two slabs";
    EXPECT_EQ(level0.level_offset, 2ull * 4096u);
    EXPECT_FALSE(tiled_volume_mip_layout(20, 20, 20, 1, 5, 4, 1).in_tail);
    // The first tail level sits highest: origin 4 * 256, whose lowest set bit (10) is y bit 1.
    const TiledVolumeMipLayout level2 = tiled_volume_mip_layout(20, 20, 20, 1, 5, 4, 2);
    EXPECT_TRUE(level2.in_tail);
    EXPECT_EQ(level2.level_offset, 0u);
    EXPECT_EQ(level2.tail_x, 0u);
    EXPECT_EQ(level2.tail_y, 8u);
}

// 9 texels across at level 0, 5 stored (4 sampled) at level 1 with 4-texel blocks: the stored pitch
// is two blocks although the sampled level fits in one.
TEST(VolumeMipLayout, PitchUsesTheRoundedUpExtent) {
    const TiledVolumeMipLayout level1 = tiled_volume_mip_layout(9, 32, 8, 16, 5, 1, 1);
    ASSERT_TRUE(level1.supported);
    EXPECT_FALSE(level1.in_tail);
    EXPECT_EQ(level1.pitch_blocks, 2u);
}

TEST(VolumeMipLayout, SingleLevelVolumeHasNoTail) {
    const TiledVolumeMipLayout small = tiled_volume_mip_layout(8, 8, 8, 4, 5, 0, 0);
    ASSERT_TRUE(small.supported);
    EXPECT_FALSE(small.in_tail) << "it starts at the allocation, not at a tail origin";
    EXPECT_EQ(small.level_offset, 0u);
    EXPECT_EQ(small.allocation_bytes, tiled_volume_bytes(8, 8, 8, 5, 4));
}

TEST(VolumeMipLayout, Refusals) {
    EXPECT_FALSE(tiled_volume_mip_layout(64, 64, 32, 4, 24, 2, 0).supported) << "depth swizzle";
    EXPECT_FALSE(tiled_volume_mip_layout(64, 64, 32, 4, 0, 2, 0).supported) << "linear";
    EXPECT_FALSE(tiled_volume_mip_layout(64, 64, 32, 3, 5, 2, 0).supported) << "3-byte texel";
    EXPECT_FALSE(tiled_volume_mip_layout(64, 64, 32, 4, 5, 2, 3).supported) << "level past the end";
    EXPECT_FALSE(tiled_volume_mip_layout(64, 0, 32, 4, 5, 2, 0).supported) << "empty extent";
    const std::vector<uint8_t> source = self_addressed(4u * kGtaSlab);
    std::vector<uint8_t> out(size_t{64} * 64u * 32u * 4u);
    EXPECT_FALSE(detile_volume_mip_level(out.data(), source.data(), source.size() - 1u, 64, 64, 32,
                                         kGtaTile, kGtaBpe, gta_level(0)))
        << "a short allocation is refused, not zero-filled";
    EXPECT_FALSE(detile_volume_mip_level(out.data(), source.data(), source.size(), 64, 64, 32,
                                         kGtaTile, kGtaBpe, TiledVolumeMipLayout{}));
    EXPECT_FALSE(detile_volume_mip_level(out.data(), source.data(), source.size(), 64, 64, 32,
                                         kGtaTile, kGtaBpe, gta_level(1)))
        << "an extent wider than the layout's pitch";
}

namespace {
ShaderResource gta_resource() {
    ShaderResource r{};
    r.cls = ResourceClass::Texture;
    r.format = DataFormat::Unorm8;
    r.num_components = 4;
    r.img_dim = 2;
    r.width = r.height = 64;
    r.depth = 32;
    r.tile_mode = kGtaTile;
    r.declared_mip_levels = 3;
    r.mip_chain_element_width = r.mip_chain_element_height = 64;
    r.mip_chain_bytes_per_block = 4;
    r.mip_chain_max_level = kGtaMaxMip;
    return r;
}
}   // namespace

// A 200x90x5 volume of 4-byte texels with 4 levels in SW_64KB_R_X.
namespace {
constexpr uint32_t kRx = 27, kRxW = 200, kRxH = 90, kRxD = 5, kRxMax = 3;
TiledVolumeMipLayout rx_level(uint32_t level) {
    return tiled_volume_mip_layout(kRxW, kRxH, kRxD, 4, kRx, kRxMax, level);
}
}   // namespace

// The slice on its own is a 2D chain: slice 0, whose z adds nothing, must read as that chain does.
TEST(SlicedVolumeMipLayout, SliceZeroIsTheTwoDimensionalChain) {
    const uint64_t bytes = rx_level(0).allocation_bytes;
    const std::vector<uint8_t> source = self_addressed(bytes);
    for (uint32_t level = 0; level <= kRxMax; ++level) {
        SCOPED_TRACE(level);
        const uint32_t w = kRxW >> level, h = kRxH >> level;
        const TiledVolumeMipLayout layout = rx_level(level);
        ASSERT_TRUE(layout.supported);
        EXPECT_EQ(layout.allocation_bytes, layout.slab_bytes * kRxD);
        const TiledMipLevelLayout plane = tiled_mip_level_layout(kRxW, kRxH, 4, kRx, kRxMax, level);
        ASSERT_TRUE(plane.supported);
        std::vector<uint8_t> volume(size_t{w} * h * 4u), flat(volume.size());
        ASSERT_TRUE(detile_volume_mip_level(volume.data(), source.data(), source.size(), w, h, 1,
                                            kRx, 4, layout));
        const uint8_t* const from = source.data() + (plane.in_tail ? 0 : plane.byte_offset);
        detile_surface_level(flat.data(), from, layout.slab_bytes, w, h, kRx, 4, plane.tail_x,
                             plane.tail_y);
        EXPECT_EQ(volume, flat);
    }
}

// With one level the slices are those of the plain volume, z bits included.
TEST(SlicedVolumeMipLayout, OneLevelIsThePlainVolume) {
    const auto layout = tiled_volume_mip_layout(kRxW, kRxH, 18, 4, kRx, 0, 0);
    ASSERT_TRUE(layout.supported);
    ASSERT_EQ(layout.allocation_bytes, tiled_volume_bytes(kRxW, kRxH, 18, kRx, 4));
    const std::vector<uint8_t> source = self_addressed(layout.allocation_bytes);
    std::vector<uint8_t> chain(size_t{kRxW} * kRxH * 18u * 4u), plain(chain.size());
    ASSERT_TRUE(detile_volume_mip_level(chain.data(), source.data(), source.size(), kRxW, kRxH, 18,
                                        kRx, 4, layout));
    ASSERT_TRUE(detile_volume(plain.data(), source.data(), source.size(), kRxW, kRxH, 18, kRx, 4));
    EXPECT_EQ(chain, plain);
}

// Every level written in turn: none disturbs another, and each comes back.
TEST(SlicedVolumeMipLayout, WritingALevelLeavesTheOthers) {
    for (const uint32_t tile : {kRx, kGtaTile}) {
        SCOPED_TRACE(tile);
        const uint32_t size = 64, depth = 32, max_mip = 2;
        const auto layout = [&](uint32_t level) {
            return tiled_volume_mip_layout(size, size, depth, 4, tile, max_mip, level);
        };
        ASSERT_TRUE(layout(0).supported);
        std::vector<uint8_t> guest(layout(0).allocation_bytes, 0xee);
        const auto texels = [&](uint32_t level) {
            std::vector<uint8_t> out((size_t{size} * size * depth * 4u) >> (3u * level));
            for (size_t i = 0; i < out.size(); ++i)
                out[i] = static_cast<uint8_t>(i * 7u + (i >> 8u) * 13u + size_t{level} * 50u);
            return out;
        };
        size_t written = 0;
        for (uint32_t level = 0; level <= max_mip; ++level) {
            const auto from = texels(level);
            written += from.size();
            ASSERT_TRUE(tile_volume_mip_level(guest.data(), guest.size(), from.data(),
                                              size >> level, size >> level, depth >> level, tile, 4,
                                              layout(level)));
        }
        for (uint32_t level = 0; level <= max_mip; ++level) {
            std::vector<uint8_t> back(texels(level).size());
            ASSERT_TRUE(detile_volume_mip_level(back.data(), guest.data(), guest.size(),
                                                size >> level, size >> level, depth >> level, tile,
                                                4, layout(level)));
            EXPECT_EQ(back, texels(level)) << "level " << level;
        }
        EXPECT_GE(static_cast<size_t>(std::count(guest.begin(), guest.end(), 0xee)),
                  guest.size() - written)
            << "padding is not written";
    }
}

// Gollum's 64x64x64 R32_UINT volume with six levels: one view of level 1, one of them all.
TEST(SlicedVolumeMipLayout, ViewsOfOneLevelKeepTheAllocationBase) {
    const uint32_t words[8] = {0x508a0900u, 0xc1400000u, 0x000fc00fu, 0xa1b11204u,
                               0x0000003fu, 0x00700050u, 0x002b0000u, 0x0050a6d9u};
    DecodedImageDescriptor d = decode_image_descriptor(words);
    ASSERT_TRUE(d.type == 10u && d.tile_mode == kRx && d.max_mip == 5u && d.base_level == 1u &&
                d.last_level == 1u);
    Gen5ImageFormatInfo format;
    ASSERT_TRUE(gen5_image_format(d.format, &format));
    const DecodedImageView one = image_base_level_view(d, format);
    EXPECT_TRUE(one.supported && one.volume_chain && !one.in_mip_tail);
    EXPECT_EQ(one.base, d.base);
    EXPECT_EQ(one.mip_offset, 0u);
    EXPECT_EQ(one.width, 32u);
    EXPECT_EQ(one.height, 32u);
    EXPECT_EQ(one.depth, 32u);
    EXPECT_EQ(one.chain_base_level, 1u);
    EXPECT_EQ(one.chain_element_width, 64u);
    d.base_level = 0;
    d.last_level = 5;
    const DecodedImageView all = image_base_level_view(d, format);
    EXPECT_TRUE(all.supported && all.volume_chain);
    EXPECT_EQ(all.width, 64u);
    EXPECT_EQ(all.chain_base_level, 0u);
}

// The same volume as a texture: even its level zero is in the tail block of every slice.
TEST(SlicedVolumeMipLayout, AChainThatIsWhollyInTheTailIsPlanned) {
    ShaderResource r = gta_resource();
    r.format = DataFormat::Uint32;
    r.num_components = 1;
    r.width = r.height = r.depth = r.mip_chain_element_width = r.mip_chain_element_height = 64;
    r.tile_mode = kRx;
    r.declared_mip_levels = 6;
    r.mip_chain_max_level = 5;
    const MipChainPlan plan = shader_resource_mip_chain_plan(r);
    ASSERT_TRUE(plan.valid);
    EXPECT_EQ(shader_resource_compute_mip_chain_levels(r), 6u);
    EXPECT_EQ(plan.allocation_bytes, 64u << 16u);
    std::vector<uint8_t> guest(plan.allocation_bytes);
    const auto texel = [](uint32_t level, size_t i) {
        return static_cast<uint32_t>(level << 24u | i);
    };
    const VolumeChainStaging staging = volume_chain_staging_layout(plan, 4, 4);
    ASSERT_EQ(staging.offsets.size(), 6u);
    for (uint32_t level = 0; level < 6; ++level) {
        const uint32_t side = 64u >> level;
        std::vector<uint32_t> texels(size_t{side} * side * side);
        for (size_t i = 0; i < texels.size(); ++i) texels[i] = texel(level, i);
        ASSERT_TRUE(tile_volume_mip_level(guest.data(), guest.size(),
                                          reinterpret_cast<const uint8_t*>(texels.data()), side,
                                          side, side, kRx, 4, plan.levels[level].volume));
    }
    std::vector<uint8_t> upload(staging.total_bytes);
    ASSERT_TRUE(upload_volume_chain_levels(plan, guest.data(), guest.size(), kRx, 4, 4, false,
                                           upload.data(), upload.size(), staging.offsets.data(),
                                           staging.offsets.size()));
    for (uint32_t level = 1; level < 6; ++level)
        for (size_t i = 0; i < size_t{64u >> level} * (64u >> level) * (64u >> level); ++i) {
            uint32_t value = 0;
            std::memcpy(&value, upload.data() + staging.offsets[level] + i * 4u, 4u);
            ASSERT_EQ(value, texel(level, i)) << "level " << level;
        }
}

TEST(VolumeChainUpload, InterleavedPlanUploadsEveryLevel) {
    const ShaderResource r = gta_resource();
    const MipChainPlan plan = shader_resource_mip_chain_plan(r);
    ASSERT_TRUE(plan.valid);
    EXPECT_TRUE(mip_chain_plan_is_volume(plan));
    EXPECT_EQ(plan.level_count, 3u);
    EXPECT_EQ(plan.allocation_bytes, 4u * kGtaSlab);
    const VolumeChainStaging staging = volume_chain_staging_layout(plan, 4, 4);
    ASSERT_EQ(staging.offsets.size(), 3u);
    EXPECT_EQ(staging.offsets[1], 524288u);
    EXPECT_EQ(staging.offsets[2], 589824u);
    EXPECT_EQ(staging.total_bytes, 598016u);
    const std::vector<uint8_t> source = self_addressed(plan.allocation_bytes);
    std::vector<uint8_t> upload(static_cast<size_t>(staging.total_bytes), 0xcd);
    ASSERT_TRUE(upload_volume_chain_levels(plan, source.data(), source.size(), kGtaTile, 4, 4,
                                           false, upload.data(), upload.size(),
                                           staging.offsets.data(), staging.offsets.size()));
    const auto word = [&](uint64_t offset) {
        uint32_t value = 0;
        std::memcpy(&value, upload.data() + offset, 4u);
        return static_cast<uint64_t>(value) * 4u;
    };
    EXPECT_EQ(word(524288u), 2ull * 4096u) << "level 1 starts after level 2's two blocks";
    EXPECT_EQ(word(524288u + 8ull * 32u * 32u * 4u), 2ull * 4096u + kGtaSlab) << "its slice 8";
    EXPECT_EQ(word(589824u), 0u) << "level 2 opens the slab";
    EXPECT_EQ(upload[0], 0xcd) << "level zero is the caller's";
}

TEST(VolumeChainUpload, SourceFollowsTheResourceLayout) {
    ShaderResource r = gta_resource();
    EXPECT_EQ(volume_source_bytes(r, 4), 4u * kGtaSlab);
    const std::vector<uint8_t> source = self_addressed(4u * kGtaSlab);
    std::vector<uint8_t> out(size_t{64} * 64u * 32u * 4u);
    ASSERT_TRUE(detile_volume_source(out.data(), source.data(), source.size(), r, 4));
    EXPECT_EQ(address_of(out, 64, 64, 0, 0, 8), 10ull * 4096u + kGtaSlab);
    // Control: a volume without a chain keeps the plain layout.
    r.declared_mip_levels = 1;
    r.mip_chain_max_level = 0;
    EXPECT_EQ(volume_source_bytes(r, 4), 128ull * 4096u);
    ASSERT_TRUE(detile_volume_source(out.data(), source.data(), source.size(), r, 4));
    EXPECT_EQ(address_of(out, 64, 64, 0, 0, 0), 0u);
    EXPECT_EQ(address_of(out, 64, 64, 0, 0, 8), 32ull * 4096u);
}

TEST(VolumeChainUpload, DepthOneChainIsStillAVolume) {
    ShaderResource r = gta_resource();
    r.depth = 1;
    EXPECT_TRUE(volume_layout_applies(r, 4)) << "level zero sits behind the smaller levels";
    EXPECT_EQ(volume_source_bytes(r, 4), kGtaSlab);
    r.mip_chain_max_level = 0;
    r.declared_mip_levels = 1;
    EXPECT_FALSE(volume_layout_applies(r, 4)) << "a plain one-slice volume keeps the 2D reader";
    r.depth = 2;
    EXPECT_TRUE(volume_layout_applies(r, 4));
    r.img_dim = 5;
    EXPECT_FALSE(volume_layout_applies(r, 4)) << "an array is not a volume";
}

// Silent Hill 2's 64x64x64 BC1 volume with seven levels: 16x16 blocks fit the tail of a 64 KiB block,
// which is sixteen slices deep, so the allocation is four blocks with a whole tail each.
TEST(VolumeChainUpload, ADeepVolumeWhoseLevelZeroIsInTheTailHasATailPerSlab) {
    const uint32_t words[8] = {0x62a97d00u, 0xca900000u, 0x000fc00fu, 0xa0960facu,
                               0x0000003fu, 0x00700060u, 0u,          0u};
    const DecodedImageDescriptor d = decode_image_descriptor(words);
    ASSERT_TRUE(d.width == 64u && d.height == 64u && d.depth == 64u && d.last_level == 6u);
    Gen5ImageFormatInfo format;
    ASSERT_TRUE(gen5_image_format(d.format, &format));
    const DecodedImageView view = image_base_level_view(d, format);
    ASSERT_TRUE(view.supported);
    EXPECT_TRUE(view.volume_chain);
    EXPECT_FALSE(view.in_mip_tail);

    ShaderResource r{};
    r.cls = ResourceClass::Texture;
    r.format = format.format;
    r.img_dim = 2;
    r.width = r.height = r.depth = 64;
    r.tile_mode = d.tile_mode;
    r.declared_mip_levels = 7;
    r.mip_chain_element_width = view.chain_element_width;
    r.mip_chain_element_height = view.chain_element_height;
    r.mip_chain_bytes_per_block = view.chain_bytes_per_block;
    r.mip_chain_max_level = view.chain_max_mip;
    const MipChainPlan plan = shader_resource_block_mip_chain_plan(r, 8);
    ASSERT_TRUE(plan.valid && mip_chain_plan_is_volume(plan));
    EXPECT_EQ(plan.level_count, 7u);
    EXPECT_EQ(plan.allocation_bytes, 4u * 65536u);

    // Each slab in a colour of its own (equal BC1 endpoints): slice z of a level is that of slab z/16.
    std::vector<uint8_t> guest(4u * 65536u);
    for (size_t at = 0; at < guest.size(); at += 8) guest[at] = guest[at + 2] = at / 65536u + 1u;
    for (uint32_t level = 0; level < 3; ++level) {
        const size_t extent = size_t{64} >> level, slice = extent * extent * 4u;
        std::vector<uint8_t> rgba(slice * extent);
        ASSERT_TRUE(decode_volume_chain_level(rgba.data(), rgba.size(), plan, level, guest.data(),
                                              guest.size(), r.tile_mode, r.format));
        for (size_t z = 0; z < extent; ++z) {
            const auto blue =
                static_cast<uint32_t>(rgba[slice * z]) + static_cast<uint32_t>(rgba[slice * z + 2]);
            EXPECT_EQ((blue * 31u + 127u) / 255u, z / 16u + 1u) << "level " << level << " z " << z;
        }
    }
}

// Kena's 256x256x256 BC1 cloud noise with nine levels: its layout is counted in blocks.
TEST(VolumeChainUpload, ABlockCompressedChainIsPlacedInBlocks) {
    const uint32_t words[8] = {0x502d7e00u, 0xca900000u, 0x003fc03fu, 0xa0980facu,
                               0x000000ffu, 0x00700080u, 0u,          0u};
    const DecodedImageDescriptor d = decode_image_descriptor(words);
    ASSERT_TRUE(d.width == 256u && d.height == 256u && d.depth == 256u && d.last_level == 8u);
    Gen5ImageFormatInfo format;
    ASSERT_TRUE(gen5_image_format(d.format, &format));
    ASSERT_EQ(format.format, DataFormat::Bc1);
    const DecodedImageView view = image_base_level_view(d, format);
    EXPECT_TRUE(view.supported && view.volume_chain);
    EXPECT_EQ(view.chain_element_width, 64u);
    EXPECT_EQ(view.chain_element_height, 64u);
    EXPECT_EQ(view.width, 256u);

    ShaderResource r{};
    r.cls = ResourceClass::Texture;
    r.format = format.format;
    r.img_dim = 2;
    r.width = r.height = r.depth = 256;
    r.tile_mode = d.tile_mode;
    r.declared_mip_levels = 9;
    r.mip_chain_element_width = view.chain_element_width;
    r.mip_chain_element_height = view.chain_element_height;
    r.mip_chain_bytes_per_block = view.chain_bytes_per_block;
    r.mip_chain_max_level = view.chain_max_mip;
    const MipChainPlan plan = shader_resource_block_mip_chain_plan(r, 8);
    ASSERT_TRUE(plan.valid);
    EXPECT_EQ(plan.level_count, 9u);
    EXPECT_EQ(plan.allocation_bytes, volume_source_bytes(blocks_as_texels(r), 8));

    // Without the powers of two, blocks and texels shrink differently.
    DecodedImageDescriptor odd = d;
    odd.width = 200;
    EXPECT_FALSE(image_base_level_view(odd, format).supported);
}
