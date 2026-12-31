// A DCC fast clear reaches the pass that RENDERS to the cleared target (#4556).
//
// A compute span that rewrites a retained colour target's DCC metadata clears it: a uniform clear
// code is the whole surface. That clear used to be materialized only for a span that SAMPLES the
// target, because the decode took its inputs from the sampling descriptor. A span that renders to
// it loads it too -- a blend reads the destination, and what the draws do not cover stays as
// cleared -- and that span started from the draw's own clear colour instead.
//
// MOUSE: P.I. For Hire's decal buffer is that case. Each frame a compute dispatch fills its
// metadata with 0x40, the code for (0,0,0,1); the decal draws then blend with the destination
// alpha as the running transmittance; and the G-buffer pass samples the result. The decal pass
// was starting from alpha 0.
//
// Each case goes through the production functions on both sides: note_rtt_dcc_descriptor, which
// is what registers a sampling descriptor's view of the metadata, invalidate_cpu_rtt_entry, which
// is what a metadata write does to the entry, and materialize_dirty_dcc_clears itself. What these
// cases cannot see is the renderer ceasing to call the first of them when it registers a
// descriptor; that line is covered by the title, not by this file.
#include "gpu/diagnostics/recent_guest_writes.hpp"
#include "gpu/state/render_state.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "shared/live/live_renderer_internal.hpp"
#include "shared/live/submit_renderer/callback_prelude.hpp"
#include "shared/live/submit_renderer/metadata_clear.hpp"
#include "shared/rtt/mrt_binding.hpp"
#include "shared/rtt/retained_color_clear.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace {
using prosper::frontend::LiveRttGuestWriteEffect;
using prosper::frontend::RttCache;
using prosper::frontend::RttSurf;

constexpr uint64_t kTarget = 0x4045c10000ull;
constexpr uint32_t kWidth = 64, kHeight = 64;
constexpr uint8_t kClear0000 = 0x00, kClear0001 = 0x40, kClear1111 = 0xc0;

class DccClearRenderTarget : public ::testing::Test {
protected:
    static constexpr uint64_t kMetadataBytes = 0x1000;
    static constexpr uint64_t kMappedBytes = 0x10000;

    // The target, retained with content, after a span that sampled it through a DCC-enabled
    // four-component descriptor with alpha in the top byte. Its metadata plane is tracked guest
    // memory, which is the only kind the renderer reads through an address.
    void SetUp() override {
        prosper::register_builtin_hle();
        const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapNamedFlexibleMemory"));
        unmap_ = prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap"));
        ASSERT_TRUE(map && unmap_);
        ASSERT_EQ(map(reinterpret_cast<uint64_t>(&mapped_), kMappedBytes, 3, 0,
                      reinterpret_cast<uint64_t>("dcc-clear-render-target"), 0),
                  0u);
        ASSERT_NE(mapped_, 0u);
        metadata_ = {reinterpret_cast<uint8_t*>(mapped_), kMetadataBytes};
        std::fill(metadata_.begin(), metadata_.end(), uint8_t{0xff});
        RttSurf& surface = cache_[kTarget];
        surface.w = kWidth;
        surface.h = kHeight;
        surface.format = VK_FORMAT_R8G8B8A8_UNORM;
        surface.gpu_valid = true;
        prosper::frontend::note_rtt_dcc_descriptor(surface, descriptor(), metadata_.size());
    }
    // The descriptor that sampled the target: its metadata plane, its guest extent, and how it
    // reads a clear code.
    prosper::gpu::ShaderResource descriptor(uint32_t components = 4,
                                            bool alpha_is_on_msb = true) const {
        prosper::gpu::ShaderResource sampled;
        sampled.metadata_addr = reinterpret_cast<uint64_t>(metadata_.data());
        sampled.num_components = components;
        sampled.alpha_is_on_msb = alpha_is_on_msb;
        sampled.width = kWidth;
        sampled.height = kHeight;
        return sampled;
    }
    void TearDown() override {
        if (mapped_) unmap_(mapped_, kMappedBytes, 0, 0, 0, 0);
    }

    // A compute span rewrites the whole metadata plane with `code`.
    void fast_clear(uint8_t code) {
        std::fill(metadata_.begin(), metadata_.end(), code);
        prosper::frontend::invalidate_cpu_rtt_entry(cache_, cache_.find(kTarget),
                                                    LiveRttGuestWriteEffect::dcc_metadata, nullptr);
    }

    // One draw with `target` in colour slot 0 at the retained extent, writing `write_mask`.
    static prosper::gpu::DrawItem draw_to(uint64_t target, uint32_t write_mask,
                                          uint32_t width = kWidth) {
        prosper::gpu::DrawItem draw;
        draw.color0_base = target;
        draw.color0_width = width;
        draw.color0_height = kHeight;
        draw.ps.color_write_mask = write_mask;
        return draw;
    }

    // The graphics span that follows, made of `draw` alone, in a renderer configured with
    // `render_scale`. Returns how many targets it cleared.
    uint64_t span(const prosper::gpu::DrawItem& draw, uint32_t render_scale = 1) {
        const std::vector<prosper::gpu::DrawItem> items{draw};
        prosper::frontend::submit_renderer::RenderTiming timing;
        const bool timing_enabled = true;
        prosper::frontend::submit_renderer::DccClearContext context{.g_rtt = cache_,
                                                                    .items = items,
                                                                    .pending_timing = timing,
                                                                    .timing_enabled =
                                                                        timing_enabled,
                                                                    .render_scale = render_scale};
        prosper::frontend::submit_renderer::materialize_dirty_dcc_clears(context);
        return timing.dcc_materialize_surfaces;
    }

    const RttSurf& surface() const { return cache_.at(kTarget); }

    uint64_t mapped_ = 0;
    prosper::HleFn unmap_ = nullptr;
    std::span<uint8_t> metadata_;
    RttCache cache_;
};

TEST_F(DccClearRenderTarget, APassThatRendersToAClearedTargetStartsFromItsClearColour) {
    fast_clear(kClear0001);
    ASSERT_TRUE(surface().dcc_metadata_dirty);
    ASSERT_FALSE(surface().has_uniform_color);
    EXPECT_EQ(span(draw_to(kTarget, 0xf)), 1u);
    EXPECT_TRUE(surface().has_uniform_color);
    EXPECT_EQ(surface().uniform_color, (std::array<float, 4>{0.0f, 0.0f, 0.0f, 1.0f}));
    EXPECT_FALSE(surface().dcc_metadata_dirty);
}

TEST_F(DccClearRenderTarget, AQueuedColorWriteErasesTheEntryWithoutDanglingCopiedClearValues) {
    fast_clear(kClear0001);
    ASSERT_EQ(span(draw_to(kTarget, 0xf)), 1u);
    const auto expected = surface().uniform_color;
    std::array<float, 4> storage{};
    const float* clear = prosper::frontend::retained_color_slot_clear(
        &surface(), true, kWidth, kHeight, surface().format, 0, storage);
    ASSERT_EQ(clear, storage.data());   // borrowing mutation fails before any freed-memory read
    {
        auto& pending = prosper::frontend::pending_guest_gpu_writes();
        std::lock_guard<std::mutex> lock(pending.mutex);
        pending.ranges.push_back({kTarget, 4, "gpu"});
    }
    prosper::frontend::drain_guest_gpu_writes(cache_, false);
    ASSERT_TRUE(cache_.empty());
    EXPECT_EQ(storage, expected);
    EXPECT_EQ(prosper::frontend::retained_color_slot_clear(static_cast<const RttSurf*>(nullptr),
                                                           true, kWidth, kHeight,
                                                           VK_FORMAT_R8G8B8A8_UNORM, 0, storage),
              nullptr);   // the next selection cannot reuse that now-invalidated clear
}

TEST_F(DccClearRenderTarget, AQueuedColorWriteErasesTheEntryButKeepsAnOwnedCpuSeedAlive) {
    constexpr std::size_t bytes = static_cast<std::size_t>(kWidth) * kHeight * 4;
    auto& target = cache_.at(kTarget);
    target.rgba = std::make_shared<const std::vector<uint8_t>>(bytes, 0x5a);
    target.gpu_valid = false;
    const std::weak_ptr<const std::vector<uint8_t>> observed = target.rgba;
    auto seed = prosper::frontend::retained_color_slot_seed(&target, true, kWidth, kHeight,
                                                            target.format, 0, bytes);
    ASSERT_NE(seed, nullptr);
    {
        auto& pending = prosper::frontend::pending_guest_gpu_writes();
        std::lock_guard<std::mutex> lock(pending.mutex);
        pending.ranges.push_back({kTarget, 4, "gpu"});
    }
    prosper::frontend::drain_guest_gpu_writes(cache_, false);
    ASSERT_TRUE(cache_.empty());
    ASSERT_FALSE(observed.expired());   // non-owning mutation fails before the dereference
    EXPECT_EQ(*seed, std::vector<uint8_t>(bytes, 0x5a));
    EXPECT_EQ(prosper::frontend::retained_color_slot_seed(static_cast<const RttSurf*>(nullptr),
                                                          true, kWidth, kHeight,
                                                          VK_FORMAT_R8G8B8A8_UNORM, 0, bytes),
              nullptr);
    seed.reset();
    EXPECT_TRUE(observed.expired());
}

TEST_F(DccClearRenderTarget, TheColourIsTheOneTheCodeNames) {
    fast_clear(kClear0000);
    EXPECT_EQ(span(draw_to(kTarget, 0xf)), 1u);
    EXPECT_EQ(surface().uniform_color, (std::array<float, 4>{0.0f, 0.0f, 0.0f, 0.0f}));
    fast_clear(kClear1111);
    EXPECT_EQ(span(draw_to(kTarget, 0xf)), 1u);
    EXPECT_EQ(surface().uniform_color, (std::array<float, 4>{1.0f, 1.0f, 1.0f, 1.0f}));
}

// Every format the renderer keeps takes the clear, and a CPU reader gets the same colour's texels.
TEST_F(DccClearRenderTarget, EveryKeptFormatTakesTheClearAndHoldsItsTexels) {
    struct Case {
        VkFormat format;
        std::vector<uint8_t> clear, white;   // the texel after 0001 and after 1111
    };
    const std::vector<uint8_t> f1{0, 0, 0x80, 0x3f};
    const auto times = [](const std::vector<uint8_t>& channel, size_t count) {
        std::vector<uint8_t> texel;
        for (size_t c = 0; c < count; ++c)
            texel.insert(texel.end(), channel.begin(), channel.end());
        return texel;
    };
    const auto opaque = [&](const std::vector<uint8_t>& channel) {
        std::vector<uint8_t> texel(channel.size() * 3, 0);
        texel.insert(texel.end(), channel.begin(), channel.end());
        return texel;
    };
    const std::vector<uint8_t> u8{0xff}, u16{0xff, 0xff}, half{0x00, 0x3c};
    for (const Case& c :
         {Case{VK_FORMAT_R8_UNORM, {0}, u8}, Case{VK_FORMAT_R8G8_UNORM, {0, 0}, times(u8, 2)},
          Case{VK_FORMAT_R8G8B8A8_UNORM, opaque(u8), times(u8, 4)},
          Case{VK_FORMAT_R16_UNORM, {0, 0}, u16},
          Case{VK_FORMAT_R16G16_UNORM, {0, 0, 0, 0}, times(u16, 2)},
          Case{VK_FORMAT_R16G16B16A16_UNORM, opaque(u16), times(u16, 4)},
          Case{VK_FORMAT_R16_SFLOAT, {0, 0}, half},
          Case{VK_FORMAT_R16G16_SFLOAT, {0, 0, 0, 0}, times(half, 2)},
          Case{VK_FORMAT_R16G16B16A16_SFLOAT, opaque(half), times(half, 4)},
          Case{VK_FORMAT_R32_SFLOAT, {0, 0, 0, 0}, f1},
          Case{VK_FORMAT_R32G32B32A32_SFLOAT, opaque(f1), times(f1, 4)},
          Case{VK_FORMAT_B10G11R11_UFLOAT_PACK32, {0, 0, 0, 0}, {0xc0, 0x03, 0x1e, 0x78}}}) {
        SCOPED_TRACE(c.format);
        cache_.at(kTarget).format = c.format;
        for (const auto& [code, texel] :
             {std::pair{kClear0001, c.clear}, std::pair{kClear1111, c.white}}) {
            fast_clear(code);
            cache_.at(kTarget).written_depth_generation = UINT64_MAX;
            ASSERT_EQ(span(draw_to(kTarget, 0xf)), 1u);
            EXPECT_TRUE(surface().has_uniform_color);
            EXPECT_EQ(surface().written_depth_generation,
                      prosper::frontend::depth_write_generation())
                << "a clear by metadata is a write";
            RttSurf read = surface();
            ASSERT_TRUE(prosper::frontend::materialize_uniform_rtt(read));
            EXPECT_EQ(*read.rgba, times(texel, size_t{kWidth} * kHeight));
        }
    }
}

// A clear code names a normalized or float colour, so an integer target is left to its own path.
TEST_F(DccClearRenderTarget, AnIntegerTargetDoesNotTakeAClearColour) {
    cache_.at(kTarget).format = VK_FORMAT_R8G8B8A8_UINT;
    fast_clear(kClear1111);
    EXPECT_EQ(span(draw_to(kTarget, 0xf)), 0u);
    EXPECT_FALSE(surface().has_uniform_color);
}

// The case that already worked, through the same decode: a span that samples the target.
TEST_F(DccClearRenderTarget, ASpanThatSamplesAClearedTargetStillStartsFromItsClearColour) {
    fast_clear(kClear0001);
    prosper::gpu::ShaderResource sampled;
    sampled.cls = prosper::gpu::ResourceClass::Texture;
    sampled.gpu_addr = kTarget;
    sampled.format = prosper::gpu::DataFormat::Unorm8;
    sampled.num_components = 4;
    sampled.alpha_is_on_msb = true;
    sampled.width = kWidth;
    sampled.height = kHeight;
    sampled.tile_mode = static_cast<uint32_t>(prosper::gpu::TileMode::Sw64KbRX);
    sampled.compression_enabled = true;
    sampled.metadata_addr = reinterpret_cast<uint64_t>(metadata_.data());
    ASSERT_EQ(prosper::gpu::gpu_capture_dcc_metadata_footprint(sampled), kMetadataBytes);
    prosper::gpu::DrawItem draw;
    draw.prt = std::make_shared<prosper::gpu::ShaderResourceTable>();
    draw.prt->resources.push_back(sampled);
    EXPECT_EQ(span(draw), 1u);
    EXPECT_EQ(surface().uniform_color, (std::array<float, 4>{0.0f, 0.0f, 0.0f, 1.0f}));
    EXPECT_FALSE(surface().dcc_metadata_dirty);
}

// What the span does not load, it does not clear.
TEST_F(DccClearRenderTarget, ASpanThatDoesNotWriteTheTargetLeavesItPending) {
    fast_clear(kClear0001);
    EXPECT_EQ(span(draw_to(kTarget, 0)), 0u);   // bound, every channel masked
    EXPECT_EQ(span(draw_to(kTarget + 0x10000, 0xf)), 0u);   // another target
    EXPECT_EQ(span(draw_to(kTarget, 0xf, kWidth * 2)), 0u);   // another extent at this address
    EXPECT_FALSE(surface().has_uniform_color);
    EXPECT_TRUE(surface().dcc_metadata_dirty);
}

// Metadata that is not one clear code throughout is rendered content, not a clear.
TEST_F(DccClearRenderTarget, MetadataThatIsNotOneClearCodeIsNotAClear) {
    fast_clear(kClear0001);
    metadata_.back() = 0xff;
    EXPECT_EQ(span(draw_to(kTarget, 0xf)), 0u);
    fast_clear(0x20);   // the clear-register code, which this decode does not resolve
    EXPECT_EQ(span(draw_to(kTarget, 0xf)), 0u);
    EXPECT_FALSE(surface().has_uniform_color);
    EXPECT_TRUE(surface().dcc_metadata_dirty);
}

// The decode reads the code as the registered descriptor does: a three-component view has no
// alpha to clear, and one with alpha in the low byte puts it first.
TEST_F(DccClearRenderTarget, TheRegisteredDescriptorDecidesWhereAlphaIs) {
    prosper::frontend::note_rtt_dcc_descriptor(cache_[kTarget], descriptor(4, false),
                                               metadata_.size());
    fast_clear(kClear0001);
    EXPECT_EQ(span(draw_to(kTarget, 0xf)), 1u);
    EXPECT_EQ(surface().uniform_color, (std::array<float, 4>{1.0f, 0.0f, 0.0f, 0.0f}));

    prosper::frontend::note_rtt_dcc_descriptor(cache_[kTarget], descriptor(3, false),
                                               metadata_.size());
    fast_clear(kClear0001);
    EXPECT_EQ(span(draw_to(kTarget, 0xf)), 1u);
    EXPECT_EQ(surface().uniform_color, (std::array<float, 4>{0.0f, 0.0f, 0.0f, 1.0f}));
}

// Under PROSPER_RENDER_SCALE the retained target is smaller than the guest's, and the draw still
// names the guest extent. That reduction, and no other mismatch, is the same surface.
TEST_F(DccClearRenderTarget, ATargetRetainedAtTheRenderScaleIsTheSameSurface) {
    cache_[kTarget].w = kWidth / 4;
    cache_[kTarget].h = kHeight / 4;
    fast_clear(kClear0001);
    EXPECT_EQ(span(draw_to(kTarget, 0xf), 1), 0u);
    EXPECT_EQ(span(draw_to(kTarget, 0xf), 2), 0u);
    EXPECT_TRUE(surface().dcc_metadata_dirty);
    EXPECT_EQ(span(draw_to(kTarget, 0xf), 4), 1u);
    EXPECT_EQ(surface().uniform_color, (std::array<float, 4>{0.0f, 0.0f, 0.0f, 1.0f}));
}

// The recorded facts belong to the surface the descriptor described. A narrower target that now
// lives at the address, and was never sampled, is not cleared from them.
TEST_F(DccClearRenderTarget, FactsFromAnotherSurfaceAtTheAddressAreNotApplied) {
    cache_[kTarget].w = kWidth / 2;
    fast_clear(kClear0001);
    EXPECT_EQ(span(draw_to(kTarget, 0xf, kWidth / 2)), 0u);
    EXPECT_FALSE(surface().has_uniform_color);
    EXPECT_TRUE(surface().dcc_metadata_dirty);
}

// The clear is taken in whichever colour slot the pass binds the target. A G-buffer's attachments
// sit above slot 1, and those were once left alone because no pass could start them from a
// retained colour (#4624).
TEST_F(DccClearRenderTarget, TheClearIsTakenInEveryColourSlot) {
    for (uint32_t slot = 0; slot < prosper::gpu::kColorTargetCount; ++slot) {
        SCOPED_TRACE(slot);
        cache_[kTarget].has_uniform_color = false;
        fast_clear(slot % 2 ? kClear1111 : kClear0001);
        prosper::gpu::DrawItem draw;
        draw.color_targets[slot].base = kTarget;
        draw.color_targets[slot].width = kWidth;
        draw.color_targets[slot].height = kHeight;
        draw.ps.color_targets[slot].write_mask = 0xf;
        draw.ps.color_targets[slot].format = static_cast<uint32_t>(VK_FORMAT_R8G8B8A8_UNORM);
        ASSERT_EQ(prosper::frontend::mrt_write_mask(draw, slot), 0xfu);
        EXPECT_EQ(span(draw), 1u);
        EXPECT_FALSE(surface().dcc_metadata_dirty);
        ASSERT_TRUE(surface().has_uniform_color);
        EXPECT_EQ(surface().uniform_color, slot % 2
                                               ? (std::array<float, 4>{1.0f, 1.0f, 1.0f, 1.0f})
                                               : (std::array<float, 4>{0.0f, 0.0f, 0.0f, 1.0f}));
    }

    // The named slot-1 fields are a second way to say "slot 1" and must reach the same place.
    cache_[kTarget].has_uniform_color = false;
    fast_clear(kClear0001);
    prosper::gpu::DrawItem second;
    second.color1_base = kTarget;
    second.color1_width = kWidth;
    second.color1_height = kHeight;
    second.ps.color1_write_mask = 0xf;
    EXPECT_EQ(span(second), 1u);
    EXPECT_EQ(surface().uniform_color, (std::array<float, 4>{0.0f, 0.0f, 0.0f, 1.0f}));

    // A slot the pass binds but does not write (mask 0) takes nothing.
    cache_[kTarget].has_uniform_color = false;
    fast_clear(kClear0001);
    prosper::gpu::DrawItem masked;
    masked.color_targets[5].base = kTarget;
    masked.color_targets[5].width = kWidth;
    masked.color_targets[5].height = kHeight;
    masked.ps.color_targets[5].write_mask = 0;
    EXPECT_EQ(span(masked), 0u);
    EXPECT_TRUE(surface().dcc_metadata_dirty);
}

// On a volume target the same flag also marks a partial colour-plane write, which is not a clear.
TEST_F(DccClearRenderTarget, AVolumeTargetIsLeftAlone) {
    fast_clear(kClear0001);
    cache_[kTarget].volume_depth = 4;
    EXPECT_EQ(span(draw_to(kTarget, 0xf)), 0u);
    cache_[kTarget].volume_depth = 0;
    cache_[kTarget].volume_guest_bytes = 4096;
    EXPECT_EQ(span(draw_to(kTarget, 0xf)), 0u);
    EXPECT_FALSE(surface().has_uniform_color);
}

// A target no descriptor has sampled has no metadata range on record, so there is nothing to read.
TEST_F(DccClearRenderTarget, ATargetWithNoRegisteredMetadataIsLeftAlone) {
    RttSurf& fresh = cache_[kTarget + 0x10000];
    fresh.w = kWidth;
    fresh.h = kHeight;
    fresh.format = VK_FORMAT_R8G8B8A8_UNORM;
    fresh.dcc_metadata_dirty = true;
    EXPECT_EQ(span(draw_to(kTarget + 0x10000, 0xf)), 0u);
    EXPECT_FALSE(fresh.has_uniform_color);
}

// The colour registers bind the metadata address with the target, so a clear is found without any
// descriptor. 64x64 texels of four bytes in 64 KiB blocks have one metadata block of 4 KiB.
class BoundMetadata : public DccClearRenderTarget {
protected:
    static constexpr uint64_t kTexels = 0x10000;

    // A draw to the target whose binding names its metadata, tiled as the metadata's layout asks.
    [[nodiscard]] prosper::gpu::DrawItem bound_draw(uint32_t width = kWidth) const {
        auto draw = draw_to(kTarget, 0xf, width);
        auto& binding = draw.color_targets[0];
        binding.base = kTarget;
        binding.width = width;
        binding.height = kHeight;
        binding.tile_mode = 27;
        binding.raw_snapshot_footprint_bytes = kTexels;
        binding.dcc_base = plane();
        draw.ps.color_targets[0].write_mask = 0xf;
        return draw;
    }
    [[nodiscard]] uint64_t plane() const { return reinterpret_cast<uint64_t>(metadata_.data()); }
    // A compute span fills the metadata, and nobody has told the renderer whose it is.
    void clear_unseen(uint8_t code) {
        std::fill(metadata_.begin(), metadata_.end(), code);
        prosper::gpu::note_recent_guest_write(plane(), kMetadataBytes, "test", false);
    }
    [[nodiscard]] std::optional<std::array<float, 4>>
    start(const prosper::gpu::DrawItem& draw, uint32_t samples = 1,
          VkFormat format = VK_FORMAT_R8G8B8A8_UNORM) const {
        return prosper::frontend::submit_renderer::unheld_target_clear(
            cache_, draw.color_targets[0], samples, format);
    }
    void adopt(const prosper::gpu::DrawItem& draw) {
        prosper::frontend::submit_renderer::adopt_bound_dcc_planes(cache_, {draw}, 1);
    }
    // The target was drawn to, and no descriptor has sampled it yet.
    RttSurf& drawn() {
        RttSurf& surface = cache_[kTarget];
        surface = {};
        surface.w = kWidth;
        surface.h = kHeight;
        surface.format = VK_FORMAT_R8G8B8A8_UNORM;
        surface.written_as(VK_FORMAT_R8G8B8A8_UNORM);
        surface.gpu_valid = true;
        return surface;
    }
    static constexpr std::array<float, 4> kWhite{1.0f, 1.0f, 1.0f, 1.0f};
};

TEST_F(BoundMetadata, ATargetNotHeldStartsFromItsClear) {
    cache_.clear();
    EXPECT_FALSE(start(bound_draw()));   // 0xff, and nobody wrote it
    clear_unseen(kClear1111);
    EXPECT_EQ(start(bound_draw()), kWhite);
    clear_unseen(kClear0001);
    EXPECT_EQ(start(bound_draw()), (std::array<float, 4>{0.0f, 0.0f, 0.0f, 1.0f}));
    EXPECT_FALSE(start(bound_draw(), 4));   // several samples: another layout
    EXPECT_FALSE(start(bound_draw(), 1, VK_FORMAT_R16G16B16A16_UINT));
    metadata_.back() = 0xff;   // one block is not clear
    EXPECT_FALSE(start(bound_draw()));
}

TEST_F(BoundMetadata, ALaterWriteToTheTexelsEndsTheClear) {
    cache_.clear();
    clear_unseen(kClear1111);
    prosper::gpu::note_recent_guest_write(kTarget + kTexels - 4, 4, "test", false);
    EXPECT_FALSE(start(bound_draw()));
    clear_unseen(kClear1111);
    EXPECT_EQ(start(bound_draw()), kWhite);
}

TEST_F(BoundMetadata, AnotherTargetThatWasThereBeforeDoesNotKeepTheClearAway) {
    clear_unseen(kClear1111);
    RttSurf& before = drawn();
    before.w = 2 * kWidth;   // drawn after that clear
    EXPECT_FALSE(start(bound_draw()));
    clear_unseen(kClear1111);
    EXPECT_EQ(start(bound_draw()), kWhite);
}

TEST_F(BoundMetadata, AHeldTargetLearnsItsMetadataFromTheDraw) {
    clear_unseen(kClear1111);
    drawn();
    adopt(bound_draw());   // the clear is older than the pixels
    EXPECT_FALSE(surface().dcc_metadata_dirty);
    EXPECT_EQ(surface().dcc_metadata_addr, plane());
    EXPECT_EQ(surface().dcc_metadata_bytes, kMetadataBytes);
    fast_clear(kClear1111);   // seen from here on
    EXPECT_EQ(span(bound_draw()), 1u);
    EXPECT_EQ(surface().uniform_color, kWhite);
}

TEST_F(BoundMetadata, AClearBeforeTheMetadataWasKnownIsAppliedWhenItIs) {
    drawn();
    clear_unseen(kClear1111);
    adopt(bound_draw(2 * kWidth));   // not this target
    EXPECT_EQ(surface().dcc_metadata_addr, 0u);
    adopt(bound_draw());
    EXPECT_TRUE(surface().dcc_metadata_dirty);
    EXPECT_FALSE(surface().gpu_valid);
    EXPECT_EQ(span(bound_draw()), 1u);
    EXPECT_EQ(surface().uniform_color, kWhite);
}

TEST_F(BoundMetadata, AWriteThatIsNoClearLeavesThePictureDrawnBeforeIt) {
    drawn();
    clear_unseen(0xff);   // the texels are plain
    adopt(bound_draw());
    EXPECT_EQ(surface().dcc_metadata_addr, plane());
    EXPECT_FALSE(surface().dcc_metadata_dirty);
    EXPECT_TRUE(surface().gpu_valid);
}

}   // namespace
