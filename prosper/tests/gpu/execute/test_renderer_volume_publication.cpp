// #4625: a compute dispatch that binds a renderer-claimed volume publishes that volume to guest
// memory first and then runs on the published bytes, instead of being skipped. The CPU cases pin the
// publication plan and its tiling; the Vulkan case runs a real 3D storage dispatch through the live
// compute backend (Kena's translucency-lighting clear binds four claimed 64^3 volumes this way).
#include "gpu/execute/renderer_volume_publication.hpp"
#include "fixtures/filled_volume_image.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/texture/tile.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "fixtures/deferred_result_mapping.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "shared/rtt/volume_publication_source.hpp"
#include "shared/rtt/volume_superseded_ranges.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#if defined(__linux__)
#include <csignal>
#include <sys/ucontext.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <memory>
#include <utility>
#include <span>
#include <vector>

using namespace prosper::gpu;

namespace {

constexpr uint32_t kW = 64, kH = 8, kD = 8, kBpe = 8;
constexpr uint32_t kMode = static_cast<uint32_t>(TileMode::Sw64KbRX);   // Kena's volume mode (27)

size_t tiled_bytes() {
    return tiled_volume_bytes(kW, kH, kD, kMode, kBpe);
}
size_t linear_bytes() {
    return static_cast<size_t>(kW) * kH * kD * kBpe;
}

std::vector<uint8_t> pattern(size_t bytes, uint32_t mul, uint32_t add) {
    std::vector<uint8_t> out(bytes);
    for (size_t i = 0; i < bytes / 2; ++i) {
        const uint16_t v = static_cast<uint16_t>((i * mul + add) & 0xffffu);
        std::memcpy(out.data() + i * 2, &v, 2);
    }
    return out;
}

VolumePublicationSource claimed(const std::vector<uint8_t>& guest) {
    VolumePublicationSource source;
    source.base = reinterpret_cast<uint64_t>(guest.data());
    source.claimed_bytes = guest.size();
    source.footprint_proven = true;
    source.renderer_image_valid = true;
    source.image_width = kW;
    source.image_height = kH;
    source.image_depth = kD;
    source.layout = {kW, kH, kD, kMode, kBpe};
    source.exact_representation = true;
    return source;
}

// Finite, normal halves: a conversion on the way would be free to change anything else.
std::vector<uint8_t> half_pattern(uint32_t salt) {
    std::vector<uint8_t> out(linear_bytes());
    for (size_t i = 0; i < out.size() / 2; ++i) {
        const auto v = static_cast<uint16_t>(0x3c00u | ((i * 37u + size_t{salt} * 211u) & 0x3ffu));
        std::memcpy(out.data() + i * 2, &v, 2);
    }
    return out;
}

// A dispatch that copies texels (0..63, 0, 0) from one RGBA16F volume to another and writes no other.
ComputeItem copy_first_row(std::vector<uint8_t>& from, std::vector<uint8_t>& to) {
    static uint32_t constants[4]{};
    ShaderResourceTable table;
    for (uint32_t binding = 0; binding < 4; ++binding) {
        ShaderResource buffer{};
        buffer.cls = ResourceClass::ConstantBuffer;
        buffer.binding = binding;
        buffer.gpu_addr = reinterpret_cast<uint64_t>(constants);
        buffer.size = sizeof constants;
        table.resources.push_back(buffer);
    }
    for (uint32_t binding : {4u, 5u}) {
        ShaderResource image{};
        image.cls = ResourceClass::StorageImage;
        image.img_dim = 2;
        image.binding = binding;
        image.sgpr_base = binding == 4 ? 0 : 8;
        image.format = DataFormat::Float16;
        image.num_components = 4;
        image.width = kW;
        image.height = kH;
        image.depth = kD;
        image.tile_mode = kMode;
        image.gpu_addr = reinterpret_cast<uint64_t>(binding == 4 ? from.data() : to.data());
        image.size = static_cast<uint32_t>(from.size());
        table.resources.push_back(image);
    }
    static const uint32_t code[] = {
        0x7E080300u,   // v_mov_b32 v4, v0
        0x7E0A0280u, 0x7E0C0280u,   // v5 = v6 = 0
        0xF0000F10u, 0x00000004u, 0xBF8C3F70u,   // image_load v[0:3], v[4:6], s[0:7]
        0xF0200F10u, 0x00020004u, 0xBF810000u};   // image_store v[0:3], v[4:6], s[8:15]
    ComputeShaderConfig config;
    config.user_sgprs.resize(16);
    config.local_x = 64;
    config.local_y = config.local_z = 1;
    config.native_storage_format_support =
        native_storage_3d_format_support_bit(DataFormat::Float16, 4);
    ComputeItem item;
    item.resources = std::make_shared<ShaderResourceTable>(table);
    item.spirv = recompile_compute(code, std::size(code), item.resources.get(), config);
    item.user_sgprs = config.user_sgprs;
    item.launch.threads_x = item.launch.local_x = 64;
    item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    item.code_addr = 0x4652000000ull;
    return item;
}

struct HookReset {
    ~HookReset() {
        set_unpublished_volume_query({});
        set_renderer_volume_publisher({});
        set_live_target_query({});
        set_live_target_image_importer({}, {});
    }
};

}   // namespace

TEST(RendererVolumePublication, PlanNamesEveryRefusal) {
    std::vector<uint8_t> guest(tiled_bytes());
    const auto base = claimed(guest);
    ASSERT_EQ(plan_volume_publication(base), VolumePublication::Published);

    auto source = base;
    source.claimed_bytes = 0;
    EXPECT_EQ(plan_volume_publication(source), VolumePublication::NothingToPublish);
    source = base;
    source.renderer_image_valid = false;
    EXPECT_EQ(plan_volume_publication(source), VolumePublication::NoRendererImage);
    source = base;
    source.image_depth = 0;   // a 2D alias replaced the retained volume
    EXPECT_EQ(plan_volume_publication(source), VolumePublication::NoRendererImage);
    source = base;
    source.footprint_proven = false;
    EXPECT_EQ(plan_volume_publication(source), VolumePublication::UnprovenFootprint);
    source = base;
    source.layout = {};
    EXPECT_EQ(plan_volume_publication(source), VolumePublication::UnknownLayout);
    source = base;
    source.layout.tile_mode = static_cast<uint32_t>(TileMode::Sw64KbZX);
    ASSERT_FALSE(tile_mode_supports_volume(source.layout.tile_mode));
    EXPECT_EQ(plan_volume_publication(source), VolumePublication::UnknownLayout);
    source = base;
    source.image_width = kW * 2;   // a scaled image tiles to the wrong addresses
    EXPECT_EQ(plan_volume_publication(source), VolumePublication::ExtentMismatch);
    source = base;
    source.claimed_bytes = guest.size() + 1;
    EXPECT_EQ(plan_volume_publication(source), VolumePublication::ExtentMismatch);
    source = base;
    source.exact_representation = false;
    EXPECT_EQ(plan_volume_publication(source), VolumePublication::FormatConversion);
    source = base;
    source.overlapping_alias = true;
    EXPECT_EQ(plan_volume_publication(source), VolumePublication::OverlappingAlias);
}

TEST(RendererVolumePublication, PublishTilesTheRetainedImageIntoTheNativeLayout) {
    const auto rendered = pattern(linear_bytes(), 313u, 7u);
    std::vector<uint8_t> guest(tiled_bytes(), 0x5a), expected(tiled_bytes(), 0);
    ASSERT_TRUE(
        tile_volume(expected.data(), expected.size(), rendered.data(), kW, kH, kD, kMode, kBpe));
    // The renderer's own aliases and every guest-memory cache learn of the write through the
    // guest-GPU write notification, which is what retires the retained image afterwards.
    std::vector<std::pair<uint64_t, uint64_t>> notified;
    set_guest_gpu_write_observer(
        [&](uint64_t addr, uint64_t size, const char*) { notified.emplace_back(addr, size); });
    const auto result = publish_volume_to_guest(
        claimed(guest),
        [&](std::vector<uint8_t>& linear) {
            linear = rendered;
            return true;
        },
        guest.data());
    ASSERT_EQ(result, VolumePublication::Published);
    EXPECT_EQ(guest, expected);
    EXPECT_EQ(notified, (std::vector<std::pair<uint64_t, uint64_t>>{
                            {reinterpret_cast<uint64_t>(guest.data()), guest.size()}}));
    notified.clear();

    // A refusal writes nothing.
    std::vector<uint8_t> untouched(tiled_bytes(), 0x5a);
    auto short_read = claimed(untouched);
    EXPECT_EQ(publish_volume_to_guest(
                  short_read,
                  [&](std::vector<uint8_t>& linear) {
                      linear.assign(rendered.begin(), rendered.end() - 1);
                      return true;
                  },
                  untouched.data()),
              VolumePublication::ReadbackFailed);
    EXPECT_EQ(publish_volume_to_guest(
                  short_read, [](std::vector<uint8_t>&) { return false; }, untouched.data()),
              VolumePublication::ReadbackFailed);
    short_read.exact_representation = false;
    bool read = false;
    EXPECT_EQ(publish_volume_to_guest(
                  short_read,
                  [&](std::vector<uint8_t>&) {
                      read = true;
                      return true;
                  },
                  untouched.data()),
              VolumePublication::FormatConversion);
    EXPECT_FALSE(read) << "a planned refusal must not pay for the readback";
    EXPECT_EQ(untouched, std::vector<uint8_t>(tiled_bytes(), 0x5a));
    EXPECT_TRUE(notified.empty()) << "a refusal notifies no write";
    set_guest_gpu_write_observer({});
}

// Unreal draws a volume into its transient heap and gives part of the memory to something else.
TEST(RendererVolumePublication, OnlyThePartsNobodyWroteSinceArePublished) {
    std::vector<uint8_t> guest(tiled_bytes(), 0xcd), expected(tiled_bytes(), 0xcd);
    ASSERT_GT(guest.size(), 0x6000u);
    const std::vector<uint8_t> linear = pattern(linear_bytes(), 31, 7);
    const auto source = claimed(guest);
    std::vector<uint8_t> whole(tiled_bytes());
    ASSERT_TRUE(tile_volume(whole.data(), whole.size(), linear.data(), kW, kH, kD, kMode, kBpe));
    prosper::frontend::VolumeSupersededRanges later;
    later.add(source.base + 0x1000, 0x2000);
    const VolumeParts parts = later.remaining(source.base, source.claimed_bytes);
    for (const auto& [address, bytes] : parts)
        std::copy_n(whole.begin() + static_cast<ptrdiff_t>(address - source.base), bytes,
                    expected.begin() + static_cast<ptrdiff_t>(address - source.base));
    ASSERT_NE(expected, whole);
    const auto readback = [&](std::vector<uint8_t>& out) {
        out = linear;
        return true;
    };
    EXPECT_EQ(publish_volume_to_guest(source, readback, guest.data(), &parts),
              VolumePublication::Published);
    EXPECT_TRUE(guest == expected);
    // Nothing is left of it: that is no failure, and nothing needs reading back.
    const VolumeParts none;
    EXPECT_EQ(publish_volume_to_guest(
                  source, [](std::vector<uint8_t>&) { return false; }, guest.data(), &none),
              VolumePublication::Published);
    EXPECT_TRUE(guest == expected);
    const VolumeParts outside{{source.base + 0x1000, source.claimed_bytes}};
    EXPECT_NE(publish_volume_to_guest(source, readback, guest.data(), &outside),
              VolumePublication::Published);
}

// No drain sees a store by the guest's CPU (#4653), so the bytes themselves are asked.
TEST(RendererVolumePublication, APageTheGuestWroteSinceIsLeftOut) {
    std::vector<uint8_t> guest(0x5000, 0x11);
    const auto base = reinterpret_cast<uint64_t>(guest.data());
    const auto samples = sample_volume_pages(base, guest.size());
    ASSERT_TRUE(samples);
    const VolumeParts all{{base, guest.size()}};
    EXPECT_EQ(unchanged_volume_parts(*samples, all), all);
    std::memset(guest.data() + 0x2000, 0x22, 0x1000);
    EXPECT_EQ(unchanged_volume_parts(*samples, all),
              (VolumeParts{{base, 0x2000}, {base + 0x3000, 0x2000}}));
    // The write that owns the other half of the page explains the change.
    const VolumeParts half{{base + 0x2800, 0x2800}};
    EXPECT_EQ(unchanged_volume_parts(*samples, half), half);
    EXPECT_EQ(sample_volume_pages(0x10, 0x1000), nullptr) << "not mapped";
}

// Where no watch can answer, the pages between two that changed are taken for written as well.
TEST(RendererVolumePublication, WithoutAWatchTheWholeRunBetweenChangesIsTheGames) {
    std::vector<uint8_t> guest(0x6000, 0);
    const auto base = reinterpret_cast<uint64_t>(guest.data());
    const VolumeParts all{{base, guest.size()}};
    VolumeGuestPages pages(base, guest.size());
    EXPECT_EQ(pages.still_the_volumes(all), all) << "nothing is known yet";
    pages.volume_is_newest(true);
    EXPECT_EQ(pages.still_the_volumes(all), all);
    std::memset(guest.data() + 0x1000, 0x22, 0x1000);
    std::memset(guest.data() + 0x3000, 0x22, 0x1000);
    EXPECT_EQ(pages.still_the_volumes(all), (VolumeParts{{base, 0x1000}, {base + 0x4000, 0x2000}}));
    std::memset(guest.data(), 0x22, guest.size());
    EXPECT_TRUE(pages.still_the_volumes(all).empty());
}

TEST(RendererVolumePublication, ComputeGateAsksThePublisherAndRechecksTheClaim) {
    HookReset reset;
    bool claimed_volume = true;
    int asked = 0;
    VolumePublication answer = VolumePublication::Published;
    bool release = true;
    set_unpublished_volume_query([&](uint64_t, uint64_t) { return claimed_volume; });
    set_renderer_volume_publisher([&](uint64_t, uint64_t) {
        ++asked;
        if (answer == VolumePublication::Published && release) claimed_volume = false;
        return answer;
    });
    EXPECT_EQ(compute_renderer_volume_refusal(0x1000, 64, false), nullptr)
        << "a 2D binding the renderer serves directly needs no publication";
    EXPECT_EQ(asked, 0);
    EXPECT_EQ(compute_renderer_volume_refusal(0x1000, 64, true), nullptr);
    EXPECT_EQ(asked, 1);
    EXPECT_EQ(compute_renderer_volume_refusal(0x1000, 64, true), nullptr)
        << "a released claim no longer asks";
    EXPECT_EQ(asked, 1);

    claimed_volume = true;
    release = false;
    const char* why = compute_renderer_volume_refusal(0x1000, 64, true);
    ASSERT_NE(why, nullptr) << "a publisher that reports success but keeps the claim is refused";
    EXPECT_NE(std::strstr(why, "claim not released"), nullptr) << why;

    answer = VolumePublication::FormatConversion;
    why = compute_renderer_volume_refusal(0x1000, 64, true);
    ASSERT_NE(why, nullptr);
    EXPECT_NE(std::strstr(why, "format conversion"), nullptr) << why;

    set_renderer_volume_publisher({});
    why = compute_renderer_volume_refusal(0x1000, 64, true);
    ASSERT_NE(why, nullptr);
    EXPECT_NE(std::strstr(why, "no publisher"), nullptr) << why;
}

// The renderer's own claim, alias and release rules (live_renderer.cpp drives these with RttSurf).
struct FakeSurface {
    uint32_t w = 0, h = 0, volume_depth = 0;
    uint64_t volume_guest_bytes = 0;
    bool volume_footprint_proven = false;
    VolumeGuestLayout volume_layout;
    int format = 0, guest_format = 0;
    bool gpu_valid = false;
    prosper::frontend::VolumeSupersededRanges volume_superseded;
    prosper::frontend::OverwrittenVolumeImage overwritten_volume;
    std::shared_ptr<prosper::gpu::VolumeGuestPages> volume_guest_pages;
};

TEST(RendererVolumePublication, RendererClaimBecomesThePublicationSource) {
    FakeSurface claim{kW, kH, kD, 4096, true, {kW, kH, kD, kMode, kBpe}, 97, 97, true};
    auto source = prosper::frontend::volume_publication_source(0x5013f30000ull, claim);
    EXPECT_EQ(source.base, 0x5013f30000ull);
    EXPECT_EQ(source.claimed_bytes, 4096u);
    EXPECT_TRUE(source.footprint_proven && source.renderer_image_valid &&
                source.exact_representation);
    EXPECT_EQ(source.layout, claim.volume_layout);
    EXPECT_EQ(source.image_depth, kD);

    auto two_d_over_claim = claim;   // a later 2D pass at the base keeps the claim, not the volume
    two_d_over_claim.volume_depth = 0;
    EXPECT_FALSE(
        prosper::frontend::volume_publication_source(1, two_d_over_claim).renderer_image_valid);
    auto tombstone = claim;
    tombstone.gpu_valid = false;
    EXPECT_FALSE(prosper::frontend::volume_publication_source(1, tombstone).renderer_image_valid);
    auto canonicalised = claim;   // e.g. BGRA guest bytes in an RGBA renderer image
    canonicalised.guest_format = 44;
    EXPECT_FALSE(
        prosper::frontend::volume_publication_source(1, canonicalised).exact_representation);

    prosper::frontend::release_volume_claim(claim);
    EXPECT_EQ(claim.volume_guest_bytes, 0u);
    EXPECT_FALSE(claim.volume_footprint_proven);
    EXPECT_EQ(claim.volume_layout, VolumeGuestLayout{});
}

TEST(RendererVolumePublication, AWriteIntoTheFootprintKeepsTheImageForTheRest) {
    using prosper::frontend::keep_overwritten_volume;
    using prosper::frontend::volume_publication_source;
    std::vector<uint8_t> guest(tiled_bytes());
    const auto base = reinterpret_cast<uint64_t>(guest.data());
    const FakeSurface drawn{kW, kH, kD,  guest.size(), true, {kW, kH, kD, kMode, kBpe},
                            97, 97, true};
    const auto after = [&](bool known_range, FakeSurface surface) {
        keep_overwritten_volume(base, surface, known_range ? nullptr : "test");
        surface.gpu_valid = false;
        surface.w = 256;   // a 2D pass at the same address
        surface.volume_depth = 0;
        return surface;
    };
    auto kept = after(true, drawn);
    EXPECT_EQ(plan_volume_publication(volume_publication_source(base, kept)),
              VolumePublication::Published);
    keep_overwritten_volume(base, kept,
                            nullptr);   // the next write finds no image and changes nothing
    EXPECT_EQ(kept.overwritten_volume.depth, kD);
    keep_overwritten_volume(base, kept, "test");
    EXPECT_EQ(kept.overwritten_volume.depth, 0u);

    EXPECT_EQ(after(false, drawn).overwritten_volume.depth, 0u)
        << "who owns which byte is not known";
    auto incomplete = drawn;
    incomplete.volume_footprint_proven = false;
    EXPECT_EQ(after(true, incomplete).overwritten_volume.depth, 0u);
}

// The tracker answers for the time since the volume was drawn, so the pages are not read once more.
TEST(RendererVolumePublication, AClaimWithATrackerNeedsNoSecondSetOfPageSamples) {
    std::vector<uint8_t> guest(tiled_bytes());
    const auto base = reinterpret_cast<uint64_t>(guest.data());
    FakeSurface surface{kW, kH, kD, guest.size(), true, {kW, kH, kD, kMode, kBpe}, 97, 97, true};
    surface.volume_guest_pages = prosper::gpu::VolumeGuestPages::of(base, guest.size());
    surface.volume_guest_pages->volume_is_newest(true);
    ASSERT_TRUE(surface.volume_guest_pages->knows());
    auto tracked = surface;
    prosper::frontend::keep_overwritten_volume(base, tracked, nullptr);
    EXPECT_EQ(tracked.overwritten_volume.depth, kD);
    EXPECT_FALSE(tracked.overwritten_volume.pages);
    auto untracked = surface;
    untracked.volume_guest_pages.reset();
    prosper::frontend::keep_overwritten_volume(base, untracked, nullptr);
    EXPECT_TRUE(untracked.overwritten_volume.pages);
}

TEST(RendererVolumePublication, AliasRuleIsTheGuestWriteDrains) {
    constexpr uint64_t base = 0x5013f30000ull, claim = 4u << 20;
    std::map<uint64_t, FakeSurface> cache;
    cache[base] = FakeSurface{64, 64, 64, claim, true};
    // Kena's case: an unrelated 3200x1800 RGBA8 target, disjoint by address, whose physical
    // topology is unproven ("may overlap" for every pair). It must not block the publication.
    cache[0x5002dc0000ull] = FakeSurface{3200, 1800};
    const auto bytes = [](const FakeSurface& s) {
        return std::max<uint64_t>(uint64_t{s.w} * s.h * 4u, s.volume_guest_bytes);
    };
    int topology_asks = 0;
    const auto unproven_topology = [&](uint64_t, uint64_t, uint64_t, uint64_t) {
        ++topology_asks;
        return true;
    };
    auto alias =
        prosper::frontend::volume_publication_alias(cache, base, claim, bytes, unproven_topology);
    EXPECT_EQ(alias.first, 0u) << "a 2D surface is an alias by address only";
    EXPECT_EQ(topology_asks, 0);

    cache[base + 0x100000] = FakeSurface{256, 256};   // a 2D surface inside the footprint
    alias =
        prosper::frontend::volume_publication_alias(cache, base, claim, bytes, unproven_topology);
    EXPECT_EQ(alias.first, base + 0x100000);
    EXPECT_EQ(alias.second, 256u * 256u * 4u);
    cache.erase(base + 0x100000);

    cache[0x7000000000ull] = FakeSurface{64, 64, 64, claim, true};   // another claim, far by VA
    alias =
        prosper::frontend::volume_publication_alias(cache, base, claim, bytes, unproven_topology);
    EXPECT_EQ(alias.first, 0x7000000000ull) << "another claim is an alias by physical topology too";
    const auto disjoint = [](uint64_t, uint64_t, uint64_t, uint64_t) { return false; };
    EXPECT_EQ(
        prosper::frontend::volume_publication_alias(cache, base, claim, bytes, disjoint).first, 0u);

    // A surface wholly inside what later writes took over is newer, and is not touched.
    prosper::frontend::VolumeSupersededRanges later;
    later.add(base + 0x100000, uint64_t{256} * 256 * 4);
    cache[base + 0x100000] = FakeSurface{256, 256};
    const auto newer_left_out = [&] {
        return prosper::frontend::volume_publication_alias(cache, base, claim, bytes, disjoint,
                                                           &later);
    };
    EXPECT_EQ(newer_left_out().first, 0u);
    cache[base + 0x100000] = FakeSurface{256, 257};
    EXPECT_EQ(newer_left_out().first, 0u) << "older: the volume was drawn over it";
    later.add_target(base + 0x100000, true);
    EXPECT_EQ(newer_left_out().first, base + 0x100000) << "newer, and not wholly accounted for";
    cache.erase(base + 0x100000);
    cache[base - 0x10000] = FakeSurface{256, 257};
    EXPECT_EQ(newer_left_out().first, 0u) << "older, reaching in from below";
    later.add_target(base - 0x10000, false);
    EXPECT_EQ(newer_left_out().first, base - 0x10000) << "newer, and of unknown size";
}

#if defined(__linux__)
namespace {
volatile sig_atomic_t g_watch_faults = 0;
void watch_fault(int signal, siginfo_t* info, void* context) {
    const bool write =
        context && (static_cast<ucontext_t*>(context)->uc_mcontext.gregs[REG_ERR] & 2);
    if (signal == SIGSEGV && write && info && info->si_addr &&
        prosper::host::guest_write_watch_handle_fault(reinterpret_cast<uint64_t>(info->si_addr))) {
        g_watch_faults = g_watch_faults + 1;
        return;
    }
    _exit(86);
}
}   // namespace

// Found in review: a bound that covers more than the volume held another result.
TEST(RendererVolumePublication, AKeptResultIsForgottenOnlyWhereEveryByteIsTheVolumes) {
    using namespace prosper::host;
    constexpr uint64_t kBytes = 0x10000;
    prosper::test::DeferredResultMapping memory(kBytes);
    ASSERT_TRUE(memory.ok());
    if (!deferred_guest_results_enabled()) GTEST_SKIP() << "results are written back at once here";
    const uint64_t address = reinterpret_cast<uint64_t>(memory.view(0));
    VolumeGuestPages pages(address, kBytes);
    for (const bool every_byte_is_its : {true, false}) {
        std::memset(memory.view(0), 0x11, kBytes);
        const auto old = std::make_shared<std::vector<uint8_t>>(kBytes, uint8_t{0x5a});
        ASSERT_NE(defer_guest_result({address, old->size(), old->data(), old, old->size()}), 0u);
        pages.volume_is_newest(every_byte_is_its);
        EXPECT_EQ(memory.view(0)[0x4000], every_byte_is_its ? 0x11 : 0x5a);
    }
}

// Kena clears a volume in compute and draws into it next. The clear's result stays with the GPU; the
// publication replaces all of it, so copying it to guest memory first would be wasted work, and the
// old bytes must not come back afterwards.
TEST(RendererVolumePublication, PublicationForgetsAnOlderKeptResult) {
    using namespace prosper::host;
    prosper::test::DeferredResultMapping memory((tiled_bytes() + 0xffffu) & ~uint64_t{0xffff});
    ASSERT_TRUE(memory.ok());
    if (!deferred_guest_results_enabled()) GTEST_SKIP() << "results are written back at once here";
    const uint64_t address = reinterpret_cast<uint64_t>(memory.view(0));
    const auto old = std::make_shared<std::vector<uint8_t>>(tiled_bytes(), uint8_t{0x5a});
    ASSERT_NE(defer_guest_result({address, old->size(), old->data(), old, old->size()}), 0u);
    const auto rendered = pattern(linear_bytes(), 313u, 7u);
    VolumePublicationSource source;
    source.base = address;
    source.claimed_bytes = tiled_bytes();
    source.footprint_proven = source.renderer_image_valid = source.exact_representation = true;
    source.image_width = kW;
    source.image_height = kH;
    source.image_depth = kD;
    source.layout = {kW, kH, kD, kMode, kBpe};
    const auto read_volume = [&](std::vector<uint8_t>& linear) {
        linear = rendered;
        return true;
    };
    const auto before = deferred_guest_result_stats().home_bytes;
    ASSERT_EQ(publish_volume_to_guest(source, read_volume, memory.view(0)),
              VolumePublication::Published);
    EXPECT_EQ(deferred_guest_result_stats().home_bytes, before);
    std::vector<uint8_t> expected(tiled_bytes());
    ASSERT_TRUE(
        tile_volume(expected.data(), expected.size(), rendered.data(), kW, kH, kD, kMode, kBpe));
    EXPECT_EQ(std::memcmp(memory.view(1), expected.data(), expected.size()), 0);
}

namespace {
// Direct memory of the guest, with the fault handler that write watches need.
struct WatchedGuest {
    stack_t old_stack{};
    struct sigaction old_action{};
    prosper::HleFn map = nullptr, unmap = nullptr, release = nullptr;
    uint64_t physical = 0, guest = 0, bytes = 0;
    bool handling = false, allocated = false;

    void set_up() {
        static uint8_t alt_stack[256 * 1024];
        stack_t stack{};
        stack.ss_sp = alt_stack;
        stack.ss_size = sizeof(alt_stack);
        struct sigaction action{};
        action.sa_sigaction = watch_fault;
        action.sa_flags = SA_SIGINFO | SA_ONSTACK;
        sigemptyset(&action.sa_mask);
        ASSERT_EQ(sigaltstack(&stack, &old_stack), 0);
        ASSERT_EQ(sigaction(SIGSEGV, &action, &old_action), 0);
        handling = true;
        prosper::host::guest_write_watch_set_fault_onstack(true);
        prosper::register_builtin_hle();
        const auto allocate =
            prosper::Hle::lookup(prosper::nid_hash("sceKernelAllocateDirectMemory"));
        map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapDirectMemory"));
        unmap = prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap"));
        release = prosper::Hle::lookup(prosper::nid_hash("sceKernelReleaseDirectMemory"));
        ASSERT_TRUE(allocate && map && unmap && release);
        bytes = (tiled_bytes() + 0xffffu) & ~uint64_t{0xffff};
        ASSERT_EQ(
            allocate(0, 0x200000000ull, bytes, 0x10000, 0, reinterpret_cast<uint64_t>(&physical)),
            0);
        allocated = true;
        ASSERT_EQ(map(reinterpret_cast<uint64_t>(&guest), bytes, 2, 0, physical, 0x10000), 0);
    }
    ~WatchedGuest() {
        if (guest) unmap(guest, bytes, 0, 0, 0, 0);
        if (allocated) release(physical, bytes, 0, 0, 0, 0);
        if (!handling) return;
        prosper::host::guest_write_watch_set_fault_onstack(false);
        sigaction(SIGSEGV, &old_action, nullptr);
        sigaltstack(&old_stack, nullptr);
    }
};
}   // namespace

// Little Nightmares III frees a volume it drew and loads its title logo there: the volume must not come
// back over the logo. The watch counts every page written, even with the bytes it already had.
TEST(RendererVolumePublication, APageTheGameWroteIsNoLongerTheVolumes) {
    WatchedGuest memory;
    memory.set_up();
    if (HasFatalFailure()) return;
    ASSERT_GE(tiled_bytes(), 0x4000u);
    const uint64_t base = memory.guest;
    const VolumeParts all{{base, tiled_bytes()}};
    if (!prosper::host::GuestWriteWatch::create(base, tiled_bytes()))
        GTEST_SKIP() << "page-protection write watches are unavailable here";
    VolumeGuestPages pages(base, tiled_bytes());
    pages.volume_is_newest(true);
    EXPECT_EQ(pages.still_the_volumes(all), all);
    auto* bytes = reinterpret_cast<volatile uint8_t*>(base);
    bytes[0x1004] = bytes[0x1004];
    bytes[0x2ffc] = 1;
    EXPECT_EQ(pages.still_the_volumes(all),
              (VolumeParts{{base, 0x1000}, {base + 0x3000, tiled_bytes() - 0x3000}}));
    // Drawn again, the volume is the newest version of all its bytes.
    pages.volume_is_newest(true);
    EXPECT_EQ(pages.still_the_volumes(all), all);
    bytes[0] = 3;
    EXPECT_EQ(pages.still_the_volumes(all), (VolumeParts{{base + 0x1000, tiled_bytes() - 0x1000}}));
}

// Found in review: the watch counts all pages as changed then, and the volume would have been lost.
TEST(RendererVolumePublication, UnmappingAnotherViewWritesNothing) {
    WatchedGuest memory;
    memory.set_up();
    if (HasFatalFailure()) return;
    uint64_t other = 0;
    ASSERT_EQ(memory.map(reinterpret_cast<uint64_t>(&other), memory.bytes, 2, 0, memory.physical,
                         0x10000),
              0);
    const VolumeParts all{{memory.guest, tiled_bytes()}};
    VolumeGuestPages pages(memory.guest, tiled_bytes());
    pages.volume_is_newest(true);
    ASSERT_EQ(memory.unmap(other, memory.bytes, 0, 0, 0, 0), 0);
    EXPECT_EQ(pages.still_the_volumes(all), all);
    pages.volume_is_newest(true);
    reinterpret_cast<volatile uint8_t*>(memory.guest)[0] = 3;
    EXPECT_EQ(pages.still_the_volumes(all),
              (VolumeParts{{memory.guest + 0x1000, tiled_bytes() - 0x1000}}));
}

// A publication is a host store into guest memory: it must open write-watched pages before it
// writes (no page fault per page), and the watch must still read Dirty afterwards.
// Found in review: the comparison read the pages of memory the game had unmapped.
TEST(RendererVolumePublication, UnmappedMemoryIsNotCompared) {
    WatchedGuest memory;
    memory.set_up();
    if (testing::Test::HasFatalFailure()) return;
    const VolumeParts all{{memory.guest, memory.bytes}};
    VolumeGuestPages pages(memory.guest, memory.bytes);
    pages.volume_is_newest(true);
    const auto samples = sample_volume_pages(memory.guest, memory.bytes);
    ASSERT_TRUE(samples);
    ASSERT_EQ(memory.unmap(memory.guest, memory.bytes, 0, 0, 0, 0), 0);
    EXPECT_EQ(pages.still_the_volumes(all), all);
    EXPECT_EQ(unchanged_volume_parts(*samples, all), all);
}

TEST(RendererVolumePublication, PublicationAnnouncesItsHostWriteToTheWriteWatch) {
    WatchedGuest memory;
    memory.set_up();
    if (HasFatalFailure()) return;
    const uint64_t guest_address = memory.guest;
    auto watch = prosper::host::GuestWriteWatch::create(guest_address, tiled_bytes());
    if (!watch) GTEST_SKIP() << "page-protection write watches are unavailable here";
    ASSERT_EQ(watch.query(), prosper::host::GuestWriteWatchQuery::Unchanged);
    const auto rendered = pattern(linear_bytes(), 313u, 7u);
    VolumePublicationSource source;
    source.base = guest_address;
    source.claimed_bytes = tiled_bytes();
    source.footprint_proven = source.renderer_image_valid = source.exact_representation = true;
    source.image_width = kW;
    source.image_height = kH;
    source.image_depth = kD;
    source.layout = {kW, kH, kD, kMode, kBpe};
    // A publication that fails on the GPU and on the CPU leaves the pages the volume's.
    EXPECT_EQ(publish_volume_to_guest(
                  source, [](std::vector<uint8_t>&) { return false; },
                  reinterpret_cast<uint8_t*>(guest_address), nullptr,
                  [](const VolumeParts&, const std::function<void()>&) { return false; }),
              VolumePublication::ReadbackFailed);
    EXPECT_EQ(watch.query(), prosper::host::GuestWriteWatchQuery::Unchanged);
    const auto faults_before = g_watch_faults;
    ASSERT_EQ(publish_volume_to_guest(
                  source,
                  [&](std::vector<uint8_t>& linear) {
                      linear = rendered;
                      return true;
                  },
                  reinterpret_cast<uint8_t*>(guest_address)),
              VolumePublication::Published);
    EXPECT_EQ(g_watch_faults, faults_before) << "the host write must open armed pages first";
    EXPECT_EQ(watch.query(), prosper::host::GuestWriteWatchQuery::Dirty);
    std::vector<uint8_t> expected(tiled_bytes());
    ASSERT_TRUE(
        tile_volume(expected.data(), expected.size(), rendered.data(), kW, kH, kD, kMode, kBpe));
    EXPECT_EQ(
        std::memcmp(reinterpret_cast<const void*>(guest_address), expected.data(), expected.size()),
        0);
}
#endif

// The executed case. The guest bytes under the source volume are stale ("before the renderer drew
// it"); the renderer holds the current volume. The copy kernel moves row (x, 0, 0) of the source
// into the destination, so the destination row says which of the two the dispatch actually read.
TEST(RendererVolumePublication, ClaimedVolumeIsPublishedThenTheDispatchReadsIt) {
    HookReset reset;
    // v4 = x, v5 = y = 0, v6 = z = 0; image_load DIM=3D s[0:7] -> v[0:3]; image_store DIM=3D s[8:15].
    static const uint32_t image_copy_3d[] = {
        0x7E080300u, 0x7E0A0280u, 0x7E0C0280u, 0xF0000F10u, 0x00000004u,
        0xBF8C3F70u, 0xF0200F10u, 0x00020004u, 0xBF810000u,
    };
    std::vector<uint32_t> lane_index(kW);
    for (uint32_t i = 0; i < kW; ++i) lane_index[i] = i;
    std::vector<uint32_t> dummy(4, 0);
    const auto rendered = pattern(linear_bytes(), 313u, 7u);
    const auto stale = pattern(linear_bytes(), 101u, 3u);
    const auto dst_initial = pattern(linear_bytes(), 197u, 17u);
    std::vector<uint8_t> src(tiled_bytes()), dst(tiled_bytes());
    ASSERT_TRUE(tile_volume(src.data(), src.size(), stale.data(), kW, kH, kD, kMode, kBpe));
    ASSERT_TRUE(tile_volume(dst.data(), dst.size(), dst_initial.data(), kW, kH, kD, kMode, kBpe));

    ShaderResourceTable table;
    auto add_buffer = [&](uint32_t binding, void* data, uint32_t size) {
        ShaderResource b{};
        b.cls = ResourceClass::ConstantBuffer;
        b.binding = binding;
        b.gpu_addr = reinterpret_cast<uint64_t>(data);
        b.size = size;
        table.resources.push_back(b);
    };
    add_buffer(0, lane_index.data(), kW * sizeof(uint32_t));
    for (uint32_t binding = 1; binding <= 3; ++binding) add_buffer(binding, dummy.data(), 16);
    auto add_volume = [&](uint32_t binding, uint32_t sgpr, std::vector<uint8_t>& data) {
        ShaderResource im{};
        im.cls = ResourceClass::StorageImage;
        im.img_dim = 2;
        im.binding = binding;
        im.sgpr_base = sgpr;
        im.format = DataFormat::Unorm16;
        im.num_components = 4;
        im.width = kW;
        im.height = kH;
        im.depth = kD;
        im.tile_mode = kMode;
        im.gpu_addr = reinterpret_cast<uint64_t>(data.data());
        im.size = static_cast<uint32_t>(data.size());
        table.resources.push_back(im);
    };
    add_volume(4, 0, src);
    add_volume(5, 8, dst);
    const auto spirv = recompile_valu(image_copy_3d, std::size(image_copy_3d), 1, 0, &table);
    ASSERT_FALSE(spirv.empty());
    ComputeItem item;
    item.spirv = spirv;
    item.resources = std::make_shared<ShaderResourceTable>(table);
    item.launch.threads_x = kW;
    item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.local_x = 64;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    item.launch.local_y = item.launch.local_z = 1;
    item.code_addr = 0x4625000000ull;

    // Positive control first: unclaimed, the dispatch reads the guest bytes it is given. This arm
    // does not depend on the publication's write notification (mutation M3 leaves it green: the
    // backend re-uploads this small source); PublishTiles... pins the notification instead.
    if (!prosper::frontend::execute_live_compute_items({item}))
        GTEST_SKIP() << "no live compute device";
    std::vector<uint8_t> result(linear_bytes());
    ASSERT_TRUE(detile_volume(result.data(), dst.data(), dst.size(), kW, kH, kD, kMode, kBpe));
    const size_t row = static_cast<size_t>(kW) * kBpe;
    ASSERT_TRUE(std::equal(result.begin(), result.begin() + row, stale.begin()));
    ASSERT_TRUE(tile_volume(dst.data(), dst.size(), dst_initial.data(), kW, kH, kD, kMode, kBpe));
    prosper::gpu::notify_guest_gpu_write(reinterpret_cast<uint64_t>(dst.data()), dst.size());

    const uint64_t src_base = reinterpret_cast<uint64_t>(src.data());
    bool src_claimed = true;
    VolumePublicationSource renderer = claimed(src);
    int publications = 0;
    set_unpublished_volume_query([&](uint64_t addr, uint64_t bytes) {
        return src_claimed && addr < src_base + src.size() && src_base < addr + bytes;
    });
    set_renderer_volume_publisher([&](uint64_t, uint64_t) {
        ++publications;
        const auto result = publish_volume_to_guest(
            renderer,
            [&](std::vector<uint8_t>& linear) {
                linear = rendered;
                return true;
            },
            src.data());
        if (result == VolumePublication::Published) src_claimed = false;
        return result;
    });

    // Control: a publication the renderer must refuse keeps the dispatch skipped and both
    // volumes untouched -- guest bytes never stand in for the claimed volume.
    renderer.exact_representation = false;
    const auto src_before = src, dst_before = dst;
    EXPECT_FALSE(prosper::frontend::execute_live_compute_items({item}));
    EXPECT_EQ(publications, 1);
    EXPECT_EQ(src, src_before);
    EXPECT_EQ(dst, dst_before) << "a refused publication must skip the dispatch";

    renderer.exact_representation = true;
    ASSERT_TRUE(prosper::frontend::execute_live_compute_items({item}))
        << "the dispatch runs once its volume is published";
    EXPECT_EQ(publications, 2);
    EXPECT_FALSE(src_claimed);
    ASSERT_TRUE(detile_volume(result.data(), dst.data(), dst.size(), kW, kH, kD, kMode, kBpe));
    auto expected = dst_initial;
    std::copy_n(rendered.begin(), row, expected.begin());
    EXPECT_TRUE(std::equal(result.begin(), result.begin() + row, rendered.begin()))
        << "the row must come from the renderer's volume, not the stale guest bytes";
    EXPECT_FALSE(std::equal(result.begin(), result.begin() + row, stale.begin()));
    EXPECT_EQ(result, expected) << "every voxel outside the copied row is preserved";
}

// The game clears a volume through its metadata and a program then reads it. The colour bytes in guest
// memory are those from before the clear, also after the renderer published them.
TEST(RendererVolumePublication, AVolumeClearedByItsMetadataReadsAsCleared) {
    HookReset reset;
    // As above: one row of the first volume goes to the second.
    static const uint32_t image_copy_3d[] = {
        0x7E080300u, 0x7E0A0280u, 0x7E0C0280u, 0xF0000F10u, 0x00000004u,
        0xBF8C3F70u, 0xF0200F10u, 0x00020004u, 0xBF810000u,
    };
    std::vector<uint32_t> lane_index(kW);
    for (uint32_t i = 0; i < kW; ++i) lane_index[i] = i;
    std::vector<uint32_t> dummy(4, 0);
    const auto old_texels = pattern(linear_bytes(), 101u, 3u);
    std::vector<uint8_t> src(tiled_bytes()), dst(tiled_bytes());
    ASSERT_TRUE(tile_volume(src.data(), src.size(), old_texels.data(), kW, kH, kD, kMode, kBpe));
    ShaderResourceTable table;
    const auto add_buffer = [&](uint32_t binding, void* data, uint32_t size) {
        ShaderResource b{};
        b.cls = ResourceClass::ConstantBuffer;
        b.binding = binding;
        b.gpu_addr = reinterpret_cast<uint64_t>(data);
        b.size = size;
        table.resources.push_back(b);
    };
    add_buffer(0, lane_index.data(), kW * sizeof(uint32_t));
    for (uint32_t binding = 1; binding <= 3; ++binding) add_buffer(binding, dummy.data(), 16);
    const auto add_volume = [&](uint32_t binding, uint32_t sgpr, std::vector<uint8_t>& data) {
        ShaderResource im{};
        im.cls = ResourceClass::StorageImage;
        im.img_dim = 2;
        im.binding = binding;
        im.sgpr_base = sgpr;
        im.format = DataFormat::Unorm16;
        im.num_components = 4;
        im.width = kW, im.height = kH, im.depth = kD;
        im.declared_mip_levels = 1;
        im.tile_mode = kMode;
        im.gpu_addr = reinterpret_cast<uint64_t>(data.data());
        im.size = static_cast<uint32_t>(data.size());
        table.resources.push_back(im);
    };
    add_volume(4, 0, src);
    add_volume(5, 8, dst);
    ShaderResource& cleared = table.resources[4];
    cleared.compression_enabled = true;
    cleared.metadata_addr = 1;
    std::vector<uint8_t> metadata(
        static_cast<size_t>(prosper::gpu::gpu_capture_dcc_metadata_footprint(cleared)));
    ASSERT_FALSE(metadata.empty());
    cleared.metadata_addr = reinterpret_cast<uint64_t>(metadata.data());
    ComputeItem item;
    item.spirv = recompile_valu(image_copy_3d, std::size(image_copy_3d), 1, 0, &table);
    ASSERT_FALSE(item.spirv.empty());
    item.resources = std::make_shared<ShaderResourceTable>(table);
    item.launch.threads_x = kW;
    item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.local_x = 64;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    item.launch.local_y = item.launch.local_z = 1;
    item.code_addr = 0x4625000100ull;
    std::vector<uint8_t> result(linear_bytes());
    const size_t row = static_cast<size_t>(kW) * kBpe;
    const auto copied_row = [&](uint8_t code) {
        std::ranges::fill(metadata, code);
        std::ranges::fill(dst, uint8_t{0x5a});
        prosper::gpu::notify_guest_gpu_write(cleared.metadata_addr, metadata.size());
        prosper::gpu::notify_guest_gpu_write(reinterpret_cast<uint64_t>(dst.data()), dst.size());
        if (!prosper::frontend::execute_live_compute_items({item})) return std::vector<uint8_t>{};
        EXPECT_TRUE(detile_volume(result.data(), dst.data(), dst.size(), kW, kH, kD, kMode, kBpe));
        return std::vector<uint8_t>(result.begin(), result.begin() + row);
    };
    const auto uncompressed = copied_row(0xff);
    if (uncompressed.empty()) GTEST_SKIP() << "no live compute device";
    EXPECT_TRUE(std::ranges::equal(uncompressed, std::span(old_texels).first(row)));
    EXPECT_EQ(copied_row(0x00), std::vector<uint8_t>(row, 0));
}

// A volume clear binds a volume whose guest bytes are out of date and that the renderer cannot
// publish. It overwrites every texel, so it runs, and its write is announced, which ends the claim.
// With one group column fewer some old bytes would stay, so that dispatch is still refused.
TEST(RendererVolumePublication, AFullOverwriteOfAnUnpublishableVolumeRuns) {
    HookReset reset;
    // v[4:6] = group id * 4 + local id; v[0:3] = 0; image_store DIM=3D v[0:3], v[4:6], s[0:7].
    static const uint32_t clear_3d[] = {
        0xd7460004u, 0x0401040au, 0xd7460005u, 0x0405040bu, 0xd7460006u, 0x0409040cu, 0x7e000280u,
        0x7e020280u, 0x7e040280u, 0x7e060280u, 0xf0200f10u, 0x00000004u, 0xbf810000u,
    };
    const auto initial = pattern(linear_bytes(), 197u, 17u);
    std::vector<uint8_t> volume(tiled_bytes());
    ASSERT_TRUE(tile_volume(volume.data(), volume.size(), initial.data(), kW, kH, kD, kMode, kBpe));
    ShaderResourceTable table;
    ShaderResource image{};
    image.cls = ResourceClass::StorageImage;
    image.img_dim = 2;
    image.binding = 4;
    image.sgpr_base = 0;
    image.format = DataFormat::Unorm16;
    image.num_components = 4;
    image.width = kW, image.height = kH, image.depth = kD;
    image.tile_mode = kMode;
    image.gpu_addr = reinterpret_cast<uint64_t>(volume.data());
    image.size = static_cast<uint32_t>(volume.size());
    table.resources.push_back(image);

    const auto dispatch = [&](uint32_t groups_x) {
        ComputeShaderConfig config;
        config.user_sgprs.assign(10, 0);
        config.local_x = config.local_y = config.local_z = 4;
        config.threads_x = groups_x * 4, config.threads_y = kH, config.threads_z = kD;
        config.tidig_comp_cnt = 2;
        config.tgid_x_en = config.tgid_y_en = config.tgid_z_en = true;
        config.dispatch_launch.known = ComputeDispatchLaunchState::kAll;
        config.dispatch_launch.initiator = 1;
        config.dispatch_launch.num_thread = {4, 4, 4};
        config.dispatch_launch.dimensions = {groups_x, kH / 4, kD / 4};
        ComputeItem item;
        item.spirv = recompile_compute(clear_3d, std::size(clear_3d), &table, config);
        item.user_sgprs = config.user_sgprs;
        item.resources = std::make_shared<ShaderResourceTable>(table);
        item.launch = {config.threads_x,
                       config.threads_y,
                       config.threads_z,
                       4,
                       4,
                       4,
                       groups_x,
                       kH / 4,
                       kD / 4};
        item.code_addr = reinterpret_cast<uint64_t>(clear_3d);
        item.code_dwords = static_cast<uint32_t>(std::size(clear_3d));
        item.recompile_config = config;
        item.recompile_config_available = true;
        return item;
    };
    ASSERT_FALSE(dispatch(kW / 4).spirv.empty());
    ASSERT_EQ(compute_item_full_image_store_gap(dispatch(kW / 4), 4), nullptr);
    ComputeItem unrecorded = dispatch(kW / 4);
    unrecorded.indirect_args_addr = 0x1000;
    EXPECT_STREQ(compute_item_full_image_store_gap(unrecorded, 4),
                 "the group counts come from guest memory");
    unrecorded.recompile_config_available = false;
    EXPECT_STREQ(compute_item_full_image_store_gap(unrecorded, 4),
                 "the dispatch's program was not recorded");

    if (!prosper::frontend::execute_live_compute_items({dispatch(kW / 4)}))
        GTEST_SKIP() << "no live compute device";
    ASSERT_TRUE(tile_volume(volume.data(), volume.size(), initial.data(), kW, kH, kD, kMode, kBpe));
    notify_guest_gpu_write(image.gpu_addr, volume.size());

    set_unpublished_volume_query([&](uint64_t addr, uint64_t bytes) {
        return addr < image.gpu_addr + volume.size() && image.gpu_addr < addr + bytes;
    });
    unsigned asked = 0;
    set_renderer_volume_publisher([&](uint64_t, uint64_t) {
        ++asked;
        return VolumePublication::NoRendererImage;
    });
    uint64_t announced = 0;
    set_guest_gpu_write_observer([&](uint64_t addr, uint64_t bytes, const char*) {
        if (addr == image.gpu_addr) announced = std::max(announced, bytes);
    });
    const auto before = volume;
    EXPECT_FALSE(prosper::frontend::execute_live_compute_items({dispatch(kW / 4 - 1)}));
    EXPECT_EQ(volume, before) << "a clear that leaves a column must stay refused";
    EXPECT_EQ(announced, 0u);

    EXPECT_EQ(asked, 1u);
    EXPECT_TRUE(prosper::frontend::execute_live_compute_items({dispatch(kW / 4)}));
    EXPECT_EQ(asked, 1u) << "bytes that are all replaced were brought home first";
    set_guest_gpu_write_observer({});
    std::vector<uint8_t> result(linear_bytes());
    ASSERT_TRUE(
        detile_volume(result.data(), volume.data(), volume.size(), kW, kH, kD, kMode, kBpe));
    EXPECT_EQ(result, std::vector<uint8_t>(linear_bytes(), 0));
    EXPECT_EQ(announced, volume.size()) << "the write that ends the renderer's claim";
}

// #4652: the dispatch writes one row of a volume that only the renderer holds, so every other texel
// has to come from the renderer's image. The backend copies that image on the GPU. Nothing is read
// back, tiled into guest memory or uploaded, and the dispatch's own writeback covers the footprint.
TEST(RendererVolumePublication, WriterOfAClaimedVolumeStartsFromTheRenderersImage) {
    prosper::register_builtin_hle();
    HookReset reset;
    const auto rendered = half_pattern(3);
    const auto source_texels = half_pattern(5);
    const prosper::test::FilledVolumeImage image(VK_FORMAT_R16G16B16A16_SFLOAT, kW, kH, kD,
                                                 rendered);
    if (!image.ok()) GTEST_SKIP() << "no shared render device";
    const std::vector<uint8_t> stale(tiled_bytes(), 0x11);
    std::vector<uint8_t> src(tiled_bytes()), volume = stale;
    ASSERT_TRUE(tile_volume(src.data(), src.size(), source_texels.data(), kW, kH, kD, kMode, kBpe));
    const uint64_t base = reinterpret_cast<uint64_t>(volume.data());
    const ComputeItem item = copy_first_row(src, volume);
    ASSERT_FALSE(item.spirv.empty());

    bool claimed_now = true, same_device = true;
    int imports = 0, releases = 0, publications = 0;
    set_live_target_query([&](uint64_t addr) { return claimed_now && addr == base; });
    set_unpublished_volume_query([&](uint64_t addr, uint64_t bytes) {
        return claimed_now && addr < base + volume.size() && base < addr + bytes;
    });
    set_renderer_volume_publisher([&](uint64_t, uint64_t) {
        ++publications;
        claimed_now = false;
        EXPECT_TRUE(
            tile_volume(volume.data(), volume.size(), rendered.data(), kW, kH, kD, kMode, kBpe));
        notify_guest_gpu_write(base, volume.size());
        return VolumePublication::Published;
    });
    set_live_target_image_importer(
        [&](uint64_t addr, const LiveTargetImageRequest& request, LiveTargetImageImport& out) {
            if (addr != base || request.volume_depth != kD || request.volume_tile_mode != kMode ||
                request.volume_texel_bytes != kBpe || request.volume_guest_bytes != volume.size())
                return false;
            ++imports;
            out.width = kW;
            out.height = kH;
            out.format = LiveTargetPixelFormat::Rgba16Float;
            out.native_format = VK_FORMAT_R16G16B16A16_SFLOAT;
            out.image = image.image();
            out.device = same_device ? static_cast<void*>(image.device()) : &releases;
            out.layout = VK_IMAGE_LAYOUT_GENERAL;
            out.transfer_src = true;
            return true;
        },
        [&](uint64_t addr, void*) { releases += addr == base; });
    auto expected = rendered;
    std::copy_n(source_texels.begin(), size_t{kW} * kBpe, expected.begin());
    const auto written = [&] {
        std::vector<uint8_t> linear(linear_bytes());
        EXPECT_TRUE(
            detile_volume(linear.data(), volume.data(), volume.size(), kW, kH, kD, kMode, kBpe));
        return linear;
    };

    // The renderer draws the volume again before each dispatch, so its guest bytes are stale again.
    for (int round = 0; round < 2; ++round) {
        volume = stale;
        ASSERT_EQ(reinterpret_cast<uint64_t>(volume.data()), base);
        if (!prosper::frontend::execute_live_compute_items({item}))
            GTEST_SKIP() << "no live compute device";
        EXPECT_EQ(written(), expected) << "texels outside the row must be the renderer's";
        EXPECT_EQ(publications, 0) << "no CPU round trip";
        EXPECT_EQ(imports, round + 1);
        EXPECT_EQ(releases, imports) << "the renderer's image must not stay pinned";
    }

    // An image on another device cannot be copied: the publication stays the way in.
    same_device = false;
    volume = stale;
    ASSERT_TRUE(prosper::frontend::execute_live_compute_items({item}));
    EXPECT_EQ(publications, 1);
    EXPECT_EQ(releases, imports);
    EXPECT_EQ(written(), expected);
}
