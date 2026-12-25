// Raw dispatch controls are part of physical entry-mask provenance. Normalized extents lose the
// independent partial-TG flag and register halves, so they cannot grant original guest EXEC words.
#include "fixtures/portable_entry_exec.hpp"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/execute/compute_dispatch_launch.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/shader_cache_internal.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/pm4/command_processor.hpp"
#include "gpu/recompiler/compute_dispatch_launch.hpp"
#include "hle/dispatch/dispatch.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <vector>

using namespace prosper::gpu;
namespace fixture = prosper::test::portable_entry_exec;
namespace {
GpuState::Dispatch packet(bool indirect = false) {
    auto state = std::make_shared<GpuState>();
    state->sh[prosper::agc::Pm4::COMPUTE_NUM_THREAD_X] = 31u << 16u | 64u;
    state->sh[prosper::agc::Pm4::COMPUTE_NUM_THREAD_Y] = 1;
    state->sh[prosper::agc::Pm4::COMPUTE_NUM_THREAD_Z] = 1;
    GpuState::Dispatch d;
    d.modifier = 1;
    d.threads_x = 4;
    d.threads_y = d.threads_z = 1;
    d.state = state;
    d.indirect = indirect;
    d.indirect_args_addr = indirect ? 0x1000u : 0u;
    return d;
}

struct ComputeShaderBlob {
    AgcShaderHeader header;
    ShaderReg registers[2];
    AgcShaderSpecials specials;
};

bool register_compute(const uint32_t* words, size_t dwords, ComputeShaderBlob& blob) {
    prosper::register_agc_hle();
    const auto create = prosper::Hle::lookup("f3dg2CSgRKY");
    if (!create) return false;
    blob.registers[0] = {prosper::agc::Pm4::COMPUTE_PGM_LO, 0};
    blob.registers[1] = {prosper::agc::Pm4::COMPUTE_PGM_HI, 0};
    blob.header = {};
    blob.header.file_header = 0x34333231u;
    blob.header.version = 0x18;
    blob.header.sh_registers =
        reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(blob.registers) -
                                      reinterpret_cast<uintptr_t>(&blob.header.sh_registers));
    blob.header.shader_size = static_cast<uint32_t>(dwords * sizeof(uint32_t));
    blob.header.num_sh_registers = 2;
    void* registered = nullptr;
    return create(reinterpret_cast<uint64_t>(&registered), reinterpret_cast<uint64_t>(&blob.header),
                  reinterpret_cast<uint64_t>(words), 0, 0, 0) == 0 &&
           registered == &blob.header;
}
}   // namespace

TEST(ComputeDispatchLaunch, DirectPacketRetainsPackedWordsAndDimensions) {
    const auto launch = compute_dispatch_launch_state(packet());
    EXPECT_EQ(launch.known, ComputeDispatchLaunchState::kAll);
    EXPECT_EQ(launch.initiator, 1u);
    EXPECT_EQ(launch.num_thread, (std::array<uint32_t, 3>{31u << 16u | 64u, 1u, 1u}));
    EXPECT_EQ(launch.dimensions, (std::array<uint32_t, 3>{4u, 1u, 1u}));
}
TEST(ComputeDispatchLaunch, MissingSnapshotCannotAcquireRegisterPresence) {
    auto d = packet();
    d.state.reset();
    const auto launch = compute_dispatch_launch_state(d);
    EXPECT_EQ(launch.known,
              ComputeDispatchLaunchState::kInitiator | ComputeDispatchLaunchState::kDimX |
                  ComputeDispatchLaunchState::kDimY | ComputeDispatchLaunchState::kDimZ);
    EXPECT_EQ(launch.num_thread, (std::array<uint32_t, 3>{}));
}
TEST(ComputeDispatchLaunch, MissingRegisterIsUnknownEvenWhenResolverDefaultsOne) {
    auto d = packet();
    auto missing = std::make_shared<GpuState>(*d.state);
    missing->sh.erase(prosper::agc::Pm4::COMPUTE_NUM_THREAD_Y);
    d.state = missing;
    const auto launch = compute_dispatch_launch_state(d);
    EXPECT_EQ(launch.known,
              ComputeDispatchLaunchState::kAll & ~ComputeDispatchLaunchState::kNumThreadY);
    EXPECT_EQ(launch.num_thread[1], 0u);
}
TEST(ComputeDispatchLaunch, ActualExecutorRetainsProducingWordsAndIndependentAbsence) {
    // This no-resource program needs no entry-word specialization. The real executor must retain
    // its launch observations even when normalization defaults an absent register to one.
    alignas(256) static const uint32_t code[] = {0x7e000280u, 0xbf810000u};
    static ComputeShaderBlob blob;
    ASSERT_TRUE(register_compute(code, std::size(code), blob));
    clear_shader_recompile_cache();
    for (uint32_t variant = 0; variant < 3; ++variant) {
        auto d = packet();
        auto producing = std::make_shared<GpuState>(*d.state);
        for (const auto& reg : blob.registers) producing->sh[reg.offset] = reg.value;
        if (variant == 1) producing->sh.erase(prosper::agc::Pm4::COMPUTE_NUM_THREAD_Y);
        if (variant == 2) d.modifier |= 2;
        d.state = producing;
        GpuState state;
        state.dispatches.push_back(d);
        std::vector<OperationRealizationFailure> failures;
        const auto items = realize_compute_dispatches(state, 4930, &failures);
        ASSERT_TRUE(failures.empty()) << variant;
        ASSERT_EQ(items.size(), 1u) << variant;
        ASSERT_TRUE(items[0].recompile_config_available) << variant;
        const auto& config = items[0].recompile_config;
        EXPECT_EQ(config.dispatch_launch, compute_dispatch_launch_state(d)) << variant;
        EXPECT_EQ(config.local_y, 1u) << variant;
        EXPECT_EQ(compute_dispatch_has_complete_groups(config), variant == 0) << variant;
    }
    clear_shader_recompile_cache();
}
// The Blood of Dawnwalker's compute programs: the header's range is [4,14) and the guest sets s0..s3
// apart from it. The program still reads its table pointer from s[12:13] and its output from s[4:7].
TEST(ComputeDispatchLaunch, AUserDataRangeThatStartsAboveZeroDoesNotMoveTheRegisters) {
    alignas(256) static const uint32_t code[] = {
        0xf4080406u, 0xfa000000u,   // s_load_dwordx4 s[16:19], s[12:13], 0
        0xf4200508u, 0xfa000000u,   // s_buffer_load_dword s20, s[16:19], 0
        0x7e000214u,   // v_mov_b32 v0, s20
        0xe0700000u, 0x80010000u,   // buffer_store_dword v0, off, s[4:7], 0
        0xbf810000u,
    };
    static uint32_t input[16], output[16];
    const auto descriptor = [](const uint32_t* words) {
        const auto base = reinterpret_cast<uint64_t>(words);
        return std::array<uint32_t, 4>{static_cast<uint32_t>(base),
                                       static_cast<uint32_t>(base >> 32u) | 4u << 16u, 16u,
                                       0x00014facu};
    };
    static std::array<uint32_t, 4> table;
    table = descriptor(input);
    static ComputeShaderBlob blob;
    blob.specials = {};
    blob.specials.user_data_range_start = 4;
    blob.specials.user_data_range_end = 14;
    ASSERT_TRUE(register_compute(code, std::size(code), blob));
    blob.header.specials = &blob.specials;

    namespace P = prosper::agc::Pm4;
    auto d = packet();
    auto producing = std::make_shared<GpuState>(*d.state);
    for (const auto& reg : blob.registers) producing->sh[reg.offset] = reg.value;
    producing->sh[P::COMPUTE_PGM_RSRC2] = 14u << P::COMPUTE_PGM_RSRC2_USER_SGPR_SHIFT;
    const auto stored = descriptor(output);
    for (uint32_t word = 0; word < 4; ++word)
        producing->sh[P::COMPUTE_USER_DATA_0 + 4 + word] = stored[word];
    const auto pointer = reinterpret_cast<uint64_t>(table.data());
    producing->sh[P::COMPUTE_USER_DATA_0 + 12] = static_cast<uint32_t>(pointer);
    producing->sh[P::COMPUTE_USER_DATA_0 + 13] = static_cast<uint32_t>(pointer >> 32u);
    d.state = producing;
    GpuState state;
    state.dispatches.push_back(d);
    std::vector<OperationRealizationFailure> failures;
    const auto items = realize_compute_dispatches(state, 1, &failures);
    EXPECT_TRUE(failures.empty());
    ASSERT_EQ(items.size(), 1u);
    ASSERT_TRUE(items[0].resources);
    std::vector<uint64_t> addresses;
    for (const auto& resource : items[0].resources->resources)
        addresses.push_back(resource.gpu_addr);
    EXPECT_NE(std::ranges::find(addresses, reinterpret_cast<uint64_t>(input)), addresses.end());
    EXPECT_NE(std::ranges::find(addresses, reinterpret_cast<uint64_t>(output)), addresses.end());
}
// A Wave32 waterfall that ends on the SCC of its lane mask, two waves to a group. The portable lowering
// has no vote of one wave; on a device with exact subgroups the program runs all the same.
TEST(ComputeDispatchLaunch, AProgramThePortableLoweringRefusesGetsExactSubgroups) {
    alignas(256) static const uint32_t code[] = {
        0x7e0c0280u, 0xbe94037eu, 0xbe95037eu,   // v6 = 0; s20 = s21 = exec_lo
        0x7e2c0500u, 0x7da40016u, 0x4a0c0c16u,   // lanes with the first lane's v0: v6 += v0
        0x8a157e15u, 0xbefe0315u, 0xbf85fffau,   // s21 &= ~exec_lo; exec_lo = s21; again if any
        0xbefe0314u, 0xe0702000u, 0x80010600u, 0xbf810000u};   // store v6
    static uint32_t output[64];
    static ComputeShaderBlob blob;
    ASSERT_TRUE(register_compute(code, std::size(code), blob));

    namespace P = prosper::agc::Pm4;
    auto d = packet();
    d.modifier |= 1u << P::COMPUTE_DISPATCH_INITIATOR_CS_W32_EN_SHIFT;
    d.threads_x = 1;
    auto producing = std::make_shared<GpuState>(*d.state);
    for (const auto& reg : blob.registers) producing->sh[reg.offset] = reg.value;
    producing->sh[P::COMPUTE_NUM_THREAD_X] = 64;
    producing->sh[P::COMPUTE_PGM_RSRC2] = 8u << P::COMPUTE_PGM_RSRC2_USER_SGPR_SHIFT;
    const auto base = reinterpret_cast<uint64_t>(output);
    const std::array<uint32_t, 4> stored = {static_cast<uint32_t>(base),
                                            static_cast<uint32_t>(base >> 32u) | 4u << 16u, 64u,
                                            0x00014facu};
    for (uint32_t word = 0; word < 4; ++word)
        producing->sh[P::COMPUTE_USER_DATA_0 + 4 + word] = stored[word];
    d.state = producing;
    GpuState state;
    state.dispatches.push_back(d);

    // Only the selection reads it: nothing is executed.
    static int handle;
    SharedVulkanContext device;
    device.instance = device.physical = device.device = device.queue = &handle;
    device.queue_family = 0;
    device.compute_queue_supported = true;
    device.storage_image_read_without_format = device.storage_image_write_without_format = true;
    device.compute_full_subgroups = device.compute_subgroup_vote = true;
    device.compute_subgroup_arithmetic = true;
    device.min_compute_subgroup_size = 32;
    device.max_compute_subgroup_size = 64;
    device.max_compute_workgroup_subgroups = 32;
    device.max_compute_workgroup_size_x = device.max_compute_workgroup_invocations = 1024;
    const SharedVulkanContext before = shared_vulkan_context();
    for (const bool exact : {false, true}) {
        device.compute_subgroup_size_control = exact;
        set_shared_vulkan_context(device);
        clear_shader_recompile_cache();
        const auto items = realize_compute_dispatches(state, 1);
        const bool compiled = !items.empty() && !items[0].spirv.empty();
        EXPECT_EQ(compiled, exact);
        if (compiled) {
            EXPECT_EQ(items[0].required_subgroup_size, 32u);
            EXPECT_EQ(items[0].recompile_config.native_subgroup_size, 32u);
        }
    }
    set_shared_vulkan_context(before);
    clear_shader_recompile_cache();
}

TEST(ComputeDispatchLaunch, UnresolvedAndResolvedIndirectArgumentsRemainUntrusted) {
    auto d = packet(true);
    for (bool resolved : {false, true}) {
        d.indirect = !resolved;
        const auto launch = compute_dispatch_launch_state(d);
        EXPECT_EQ(launch.known, ComputeDispatchLaunchState::kInitiator |
                                    ComputeDispatchLaunchState::kNumThreadX |
                                    ComputeDispatchLaunchState::kNumThreadY |
                                    ComputeDispatchLaunchState::kNumThreadZ);
        EXPECT_EQ(launch.dimensions, (std::array<uint32_t, 3>{}));
    }
}
TEST(ComputeDispatchLaunch, CompleteLocalGroupDoesNotImplyCompleteGuestWave) {
    const auto c = fixture::config(65);
    EXPECT_TRUE(compute_dispatch_has_complete_groups(c));
    EXPECT_TRUE(fixture::compile(fixture::program(65), c).empty());
}
TEST(ComputeDispatchLaunch, IndependentPartialFlagInvalidatesOtherwiseIdenticalGeometry) {
    auto c = fixture::config(64);
    c.dispatch_launch.num_thread[0] |= 31u << 16u;
    ASSERT_TRUE(compute_dispatch_has_complete_groups(c));
    c.dispatch_launch.initiator |= 2;
    EXPECT_FALSE(compute_dispatch_has_complete_groups(c));
}
TEST(ComputeDispatchLaunch, Wave32HasCompleteGroupsButCannotGrantWave64Words) {
    auto c = fixture::config(64);
    c.wave_size = 32;
    c.dispatch_launch.initiator |= 1u << 15u;
    EXPECT_TRUE(compute_dispatch_has_complete_groups(c));
    c.wave_size = 64;
    EXPECT_FALSE(compute_dispatch_has_complete_groups(c));
}
// ADR 0006: the request's switch-type choices change the emitted module, so they are part of the key;
// otherwise a module compiled under one request would be served for another.
TEST(ComputeDispatchLaunch, CacheSeparatesRequestChoices) {
    auto config = fixture::config();
    ShaderCompileKey unset;
    unset.has_compute_config = true;
    populate_compute_shader_key(unset, config);
    config.choices.set(CompilerChoice::MimgSoft, 1);
    ShaderCompileKey soft;
    soft.has_compute_config = true;
    populate_compute_shader_key(soft, config);
    config.choices.set(CompilerChoice::MimgSoft, 0);
    ShaderCompileKey hard;
    hard.has_compute_config = true;
    populate_compute_shader_key(hard, config);
    EXPECT_FALSE(unset == soft);
    EXPECT_FALSE(soft == hard) << "set to 1 and set to 0 are different requests";
    EXPECT_FALSE(unset == hard) << "an unset entry (live read) is not the same request as 0";
    EXPECT_NE(ShaderCompileKeyHash::compute(soft), ShaderCompileKeyHash::compute(hard));
    EXPECT_NE(ShaderCompileKeyHash::compute(unset), ShaderCompileKeyHash::compute(soft));
    auto same = soft;
    EXPECT_TRUE(same == soft);
    EXPECT_EQ(ShaderCompileKeyHash::compute(same), ShaderCompileKeyHash::compute(soft));
}
TEST(ComputeDispatchLaunch, CacheSeparatesAllRawWordsAndPresenceBits) {
    ShaderCompileKey a;
    a.has_compute_config = true;
    populate_compute_shader_key(a, fixture::config());
    const auto hash = ShaderCompileKeyHash::compute(a);
    for (uint32_t field = 0; field < 8; ++field) {
        auto b = a;
        if (field == 0) b.compute_dispatch_launch.known ^= 1;
        if (field == 1) b.compute_dispatch_launch.initiator ^= 2;
        if (field >= 2 && field < 5) ++b.compute_dispatch_launch.num_thread[field - 2];
        if (field >= 5) ++b.compute_dispatch_launch.dimensions[field - 5];
        EXPECT_FALSE(a == b) << field;
        EXPECT_NE(hash, ShaderCompileKeyHash::compute(b)) << field;
    }
    auto b = a;
    b.compute_dispatch_launch.initiator |= uint64_t{1} << 32u;
    EXPECT_FALSE(a == b);
    EXPECT_NE(hash, ShaderCompileKeyHash::compute(b));
}
ShaderCompileKey key_of(const ComputeShaderConfig& config,
                        const ShaderResourceTable* resources = nullptr) {
    ShaderCompileKey key;
    key.has_compute_config = true;
    populate_compute_shader_key(key, config, resources);
    return key;
}
ComputeShaderConfig with_groups(ComputeShaderConfig config, uint32_t groups) {
    config.dispatch_launch.dimensions[0] = groups;
    config.threads_x = groups * config.local_x;
    return config;
}
// How many complete groups a dispatch has decides nothing in a module.
TEST(ComputeDispatchLaunch, CompleteGroupsOfAnyNumberShareAModule) {
    const auto few = with_groups(fixture::config(64), 3), many = with_groups(few, 70);
    ASSERT_TRUE(compute_dispatch_has_complete_groups(few));
    ASSERT_TRUE(compute_dispatch_has_complete_groups(many));
    EXPECT_TRUE(key_of(few) == key_of(many));
    EXPECT_EQ(ShaderCompileKeyHash::compute(key_of(few)),
              ShaderCompileKeyHash::compute(key_of(many)));
    ShaderResourceTable proof = fixture::table(64);
    EXPECT_TRUE(key_of(few, &proof) == key_of(many, &proof));
    proof.resources[0].selected_sbuffer_soffset = 0;   // proved for these threads
    EXPECT_FALSE(key_of(few, &proof) == key_of(many, &proof));
    auto one = few;
    forget_group_counts(one);
    EXPECT_TRUE(compute_dispatch_has_complete_groups(one)) << "still the same fact";
    EXPECT_EQ(one.threads_x, 64u);
    auto other_local = many;
    other_local.local_x = 32;
    EXPECT_FALSE(key_of(few) == key_of(other_local));

    clear_shader_recompile_cache();
    const auto p = fixture::program(64);
    const auto resources = fixture::table(64);
    const auto first = recompile_compute_shader_cached(p.data(), p.size(), &resources, few);
    ASSERT_FALSE(first.empty());
    EXPECT_EQ(first, recompile_compute_shader_cached(p.data(), p.size(), &resources, many));
    EXPECT_EQ(shader_recompile_cache_stats().misses, 1u);
    clear_shader_recompile_cache();
}
// A partial last group, or a launch nobody proved whole, is compiled for its own size.
TEST(ComputeDispatchLaunch, EveryOtherLaunchKeepsItsSize) {
    const auto whole = with_groups(fixture::config(64), 3);
    const auto kept = [](const ComputeShaderConfig& config) {
        const auto launch = compute_dispatch_launch_profile(config);
        return without_group_counts(launch) == launch;
    };
    EXPECT_FALSE(kept(whole));
    auto exact = whole;
    exact.exact_thread_extent = true;
    EXPECT_TRUE(kept(exact));
    auto short_of_a_thread = whole;
    --short_of_a_thread.threads_x;
    EXPECT_TRUE(kept(short_of_a_thread));
    auto unknown = whole;
    unknown.dispatch_launch.known = 0;
    EXPECT_TRUE(kept(unknown));
    auto partial_enabled = whole;
    partial_enabled.dispatch_launch.initiator |= 2;
    EXPECT_TRUE(kept(partial_enabled));
}
TEST(ComputeDispatchLaunch, AnIndirectLaunchForgetsTheArgumentsItRead) {
    auto indirect = fixture::config(64);
    using Launch = ComputeDispatchLaunchState;
    indirect.dispatch_launch.known =
        Launch::kInitiator | Launch::kNumThreadX | Launch::kNumThreadY | Launch::kNumThreadZ;
    indirect.dispatch_launch.dimensions = {};
    auto counted = indirect;
    indirect.threads_x = indirect.threads_y = indirect.threads_z = 0;
    counted.threads_x = 5 * counted.local_x;
    ASSERT_TRUE(compute_launch_has_complete_local_groups(compute_dispatch_launch_profile(counted)));
    EXPECT_TRUE(key_of(indirect) == key_of(counted));
    ++counted.threads_x;
    EXPECT_FALSE(key_of(indirect) == key_of(counted));
}
TEST(ComputeDispatchLaunch, WarmCacheCannotReuseFullMaskForChangedRawControl) {
    clear_shader_recompile_cache();
    const auto p = fixture::program(64);
    const auto resources = fixture::table(64);
    auto c = fixture::config(64);
    const auto first = recompile_compute_shader_cached(p.data(), p.size(), &resources, c);
    ASSERT_FALSE(first.empty());
    const auto warm = recompile_compute_shader_cached(p.data(), p.size(), &resources, c);
    EXPECT_EQ(first, warm);
    auto stats = shader_recompile_cache_stats();
    EXPECT_EQ(stats.misses, 1u);
    EXPECT_EQ(stats.hits, 1u);
    c.dispatch_launch.initiator |= 2;
    EXPECT_TRUE(recompile_compute_shader_cached(p.data(), p.size(), &resources, c).empty());
    c.dispatch_launch = {};
    EXPECT_TRUE(recompile_compute_shader_cached(p.data(), p.size(), &resources, c).empty());
    stats = shader_recompile_cache_stats();
    EXPECT_EQ(stats.misses, 3u);
    EXPECT_EQ(stats.hits, 1u);
    clear_shader_recompile_cache();
}

// The producer helper must remain wired at the real register-file realization boundary.
TEST(ComputeDispatchLaunch, ActualExecutorRetainsIndependentFp16OverflowKnownness) {
    alignas(256) static const uint32_t code[] = {0x7e000280u, 0xbf810000u};
    static ComputeShaderBlob blob;
    ASSERT_TRUE(register_compute(code, std::size(code), blob));
    clear_shader_recompile_cache();
    for (const auto expected :
         {Fp16OverflowMode{}, Fp16OverflowMode{true, false}, Fp16OverflowMode{true, true}}) {
        auto dispatch = packet();
        auto producing = std::make_shared<GpuState>(*dispatch.state);
        for (const auto& reg : blob.registers) producing->sh.set(reg.offset, reg.value);
        if (expected.available)
            producing->sh.set(prosper::agc::Pm4::COMPUTE_PGM_RSRC1,
                              expected.saturate ? 1u << 26 : 0u);
        dispatch.state = producing;
        GpuState state;
        state.dispatches.push_back(dispatch);
        std::vector<OperationRealizationFailure> failures;
        const auto items = realize_compute_dispatches(state, 4096, &failures);
        ASSERT_TRUE(failures.empty());
        ASSERT_EQ(items.size(), 1u);
        ASSERT_TRUE(items[0].recompile_config_available);
        EXPECT_EQ(items[0].recompile_config.fp16_overflow, expected);
        EXPECT_EQ(items[0].recompile_config.compute_pgm_rsrc1, expected.saturate ? 1u << 26 : 0u);
        auto captured_items = items;
        captured_items[0].command_order = 1;
        captured_items[0].dispatch_index = 0;
        GpuCaptureMetadata metadata;
        metadata.width = metadata.height = 1;
        GpuCaptureFile capture, decoded;
        std::string error;
        const auto reader = [&](uint64_t address, uint8_t* out, size_t count) {
            const uint64_t base = reinterpret_cast<uint64_t>(code);
            if (address < base || address - base >= sizeof(code)) return size_t{0};
            const size_t offset = size_t(address - base);
            const size_t size = std::min(count, sizeof(code) - offset);
            std::memcpy(out, reinterpret_cast<const uint8_t*>(code) + offset, size);
            return size;
        };
        ASSERT_TRUE(capture_submit_items({}, captured_items,
                                         {{SubmitOperationKind::Dispatch, 0, 1}}, metadata, reader,
                                         capture, error))
            << error;
        std::vector<uint8_t> bytes;
        ASSERT_TRUE(serialize_gpu_capture(capture, bytes, error)) << error;
        ASSERT_TRUE(deserialize_gpu_capture(bytes, decoded, error)) << error;
        ASSERT_EQ(decoded.computes.size(), 1u);
        EXPECT_EQ(decoded.computes[0].recompile_config.fp16_overflow, expected);
        GpuReplayFrame replay;
        ASSERT_TRUE(materialize_gpu_replay(decoded, replay, error)) << error;
        ASSERT_EQ(replay.computes.size(), 1u);
        EXPECT_EQ(replay.computes[0].recompile_config.fp16_overflow, expected);
        if (expected.available) {
            ASSERT_EQ(decoded.format_version, 78u);
            // v78: empty graphics counts, one compute fact, then empty failure count.
            bytes.resize(bytes.size() - 18);
            for (unsigned i = 0; i < 4; ++i) bytes.at(8 + i) = uint8_t(77u >> (8 * i));
            ASSERT_TRUE(deserialize_gpu_capture(bytes, decoded, error)) << error;
            EXPECT_EQ(decoded.computes[0].recompile_config.fp16_overflow, Fp16OverflowMode{});
            EXPECT_EQ(decoded.computes[0].recompile_config.compute_pgm_rsrc1,
                      expected.saturate ? 1u << 26 : 0u);
        }
    }
    clear_shader_recompile_cache();
}
