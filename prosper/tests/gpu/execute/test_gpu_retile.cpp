// Execute guest storage writes through the production backend, then compare every
// tiled byte (including padding and untouched texels) to the established CPU walk.
#include "shared/live/discrete_compute_memory.hpp"
#include "shared/live/gpu_detile_seed.hpp"
#include "shared/live/gpu_retile.hpp"
#include "shared/live/live_compute.hpp"
#include "shared/live/live_target_format.hpp"
#include "shared/perf/performance_capture.hpp"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <cstring>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::frontend;
static int failures = 0;
static void check(bool ok, const char* message) {
    std::printf("[%s] %s\n", ok ? "ok" : "FAIL", message);
    failures += !ok;
}
static bool equation_covers_block(uint32_t mode, uint32_t bpe, uint32_t bx,
                                 uint32_t by, bool broken = false) {
    std::array<uint32_t, 16> equation{};
    uint32_t bw = 0, bh = 0;
    if (!(bpe < 4 ? tile64_packed_equation(mode, bpe, equation, bw, bh)
                   : tile64_word_equation(mode, bpe, equation, bw, bh))) return false;
    if (broken) equation[15] = 0; // deliberately collapse one address bit
    std::vector<bool> seen(65536 / 4);
    size_t written = 0;
    for (uint32_t y = by * bh; y < (by + 1) * bh; ++y)
    for (uint32_t x = bx * bw; x < (bx + 1) * bw; x += bpe < 4 ? 4 / bpe : 1)
    for (uint32_t component = 0; component < std::max(1u, bpe / 4); ++component) {
        uint32_t offset = component * 4;
        for (uint32_t bit = 2; bit < 16; ++bit) {
            const uint32_t parity = std::popcount(
                (x & (equation[bit] & 65535)) ^ (y & (equation[bit] >> 16))) & 1u;
            offset |= parity << bit;
        }
        if (offset >= 65536 || (offset & 3) || seen[offset / 4]) return false;
        seen[offset / 4] = true; ++written;
    }
    return written == seen.size();
}
static bool volume_equation_covers_block(uint32_t mode, uint32_t bpe, bool collapse = false) {
    std::array<uint32_t, 16> equation{};
    uint32_t bw = 0, bh = 0, bd = 0, bits = 0;
    if (!(bpe < 4 ? tile_volume_packed_equation(mode, bpe, equation, bw, bh, bd, bits)
                  : tile_volume_word_equation(mode, bpe, equation, bw, bh, bd, bits)))
        return false;
    if (collapse) equation[bits - 1] = 0;
    std::vector<bool> seen(size_t{1} << (bits - 2));
    size_t written = 0;
    for (uint32_t z = 0; z < bd; ++z) for (uint32_t y = 0; y < bh; ++y)
            for (uint32_t x = 0; x < bw; x += bpe < 4 ? 4 / bpe : 1)
                for (uint32_t component = 0; component < std::max(1u, bpe / 4); ++component) {
                    uint32_t offset = component * 4;
                    for (uint32_t bit = 2; bit < bits; ++bit) {
                        const auto e = equation[bit];
                        offset |= uint32_t(std::popcount((x & (e & 255)) ^ (y & ((e >> 8) & 255)) ^
                                                         (z & (e >> 16))) &
                                           1)
                                  << bit;
                    }
                    if ((offset & 3) || offset / 4 >= seen.size() || seen[offset / 4]) return false;
                    seen[offset / 4] = true;
                    ++written;
                }
    return written == seen.size();
}

int run_case(int argc, char** argv) {
    const bool direct = argc == 2 && std::strstr(argv[1], "direct");
    const auto fused_before = gpu_retile_compare_recordings().load();
    const auto retiles_at_start = gpu_retile_recordings().load();
    const auto device_copies_at_start = gpu_retile_device_output_copies().load();
    const auto row_major_at_start = row_major_results_left_on_device().load();
    const bool compare_fallback = direct && std::strstr(argv[1], "compare-fallback");
    const bool compare_transfer = direct && std::strstr(argv[1], "compare-transfer");
    const bool device_oom = argc == 2 && std::strstr(argv[1], "device-oom");
    gpu_retile_device_output_failure_for_test().store(device_oom);
    const bool compare_loss = direct && std::strstr(argv[1], "compare-loss");
    bool compare_fault_exercised = false;
    uint32_t renderer_results = 0, unread_results = 0;
    const bool host_baseline = direct && std::strstr(argv[1], "host");
    const bool failed_readback = direct && std::strstr(argv[1], "readback");
    const bool mixed = argc == 2 && std::strstr(argv[1], "mixed");
    const bool volume = argc == 2 && std::strstr(argv[1], "volume");
    const bool subword = argc == 2 && std::strstr(argv[1], "subword");
    const bool array16 = argc == 2 && std::strstr(argv[1], "array16");
    // The destination has compression metadata, and a plane is "cleared to zero" at first.
    const bool compressed = argc == 2 && std::strstr(argv[1], "compressed");
    uint32_t compressed_results = 0;
    const bool shape_refusal = array16 && std::strstr(argv[1], "shape-refusal");
    const bool cpu = argc == 2 && std::strstr(argv[1], "cpu");
    const bool clean = argc == 2 && std::strstr(argv[1], "clean");
    const bool mapping = argc == 2 && std::strstr(argv[1], "map-");
    const bool allocation = argc == 2 && std::strstr(argv[1], "alloc-");
    const bool fault_mode = mapping || allocation;
    const bool loss = fault_mode && std::strstr(argv[1], "loss");
    // A real buffer-only GPU dispatch before and after images grows the F8 pool from six
    // queries, then uses a smaller prefix of that retained pool. Both outputs are checked.
    auto buffer_dispatch = [] {
        std::array<float, 64> input{}, output{};
        input.fill(3.0f);
        ComputeItem item;
        item.spirv = build_compute_scale_bias(2.0f, 1.0f);
        auto resources = std::make_shared<ShaderResourceTable>();
        for (uint32_t binding = 0; binding < 2; ++binding) {
            ShaderResource r{};
            r.cls = ResourceClass::ConstantBuffer; // reflection carries writable access
            r.binding = binding; r.format = DataFormat::Float32; r.num_components = 1;
            r.gpu_addr = reinterpret_cast<uintptr_t>(binding ? output.data() : input.data());
            r.size = sizeof(input);
            resources->resources.push_back(r);
        }
        item.resources = resources;
        item.launch.threads_x = item.launch.local_x = 64;
        item.launch.local_y = item.launch.local_z = 1;
        item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
        check(execute_live_compute_items({item}) &&
                  std::all_of(output.begin(), output.end(), [](float value) { return value == 7.0f; }),
              "buffer-only GPU work executes across timestamp pool growth");
    };
    gpu_retile_poison_output_for_test().store(!cpu && !clean);
    // Every load too, except where something is made to fail: that is meant for the retile.
    const bool loads_on_gpu = !cpu && !fault_mode && !compare_transfer;
    gpu_detile_fewest_bytes().store(loads_on_gpu ? 0 : UINT64_MAX);
    auto& capture = prosper::perf::interactive_performance_capture();
    const uint64_t capture_start = prosper::perf::monotonic_now_ns();
    const std::filesystem::path capture_directory = "gpu_retile_capture";
    if (clean) {
        std::filesystem::create_directories(capture_directory);
        check(capture.arm(capture_directory.string(), "fixture", "retile timestamps", "test",
                          capture_start, std::chrono::system_clock::now()).ok,
              "real retile integration arms bounded GPU timing");
        buffer_dispatch();
    }
    VkPhysicalDeviceLimits limits{};
    limits.maxStorageBufferRange = UINT32_MAX;
    limits.maxComputeWorkGroupSize[0] = limits.maxComputeWorkGroupInvocations = 128;
    limits.maxComputeWorkGroupCount[0] = limits.maxComputeWorkGroupCount[1] =
        limits.maxComputeWorkGroupCount[2] = 65535;
    limits.maxPushConstantsSize = 128;
    GpuRetileParameters params;
    check(params.initialize(3840, 2160, 4, 27, limits) &&
              params.linear_bytes == 33177600 && params.tiled_bytes == 33423360 &&
              params.groups_x == 30 && params.groups_y == 2176,
          "measured 4K layout is admitted with exact linear and padded sizes");
    check(!params.initialize(UINT32_MAX, UINT32_MAX, 16, 27, limits) &&
          !params.initialize(0, 2160, 4, 27, limits) &&
          !params.initialize(3840, 2160, 3, 27, limits) &&
          !params.initialize(3840, 2160, 4, 5, limits),
          "overflow, degenerate texels and other layouts decline");
    for (unsigned field = 0; field < 5; ++field) {
        auto reduced = limits;
        if (field == 0) reduced.maxStorageBufferRange = 1024;
        if (field == 1) reduced.maxPushConstantsSize = 64;
        if (field == 2) reduced.maxComputeWorkGroupInvocations = 64;
        if (field == 3) reduced.maxComputeWorkGroupCount[0] = 1;
        if (field == 4) reduced.maxComputeWorkGroupCount[1] = 1;
        check(!params.initialize(3840, 2160, 4, 27, reduced), "optional device limit declines");
    }
    auto padded_limits = limits;
    padded_limits.maxComputeWorkGroupCount[1] = 2160;
    check(!params.initialize(3840, 2160, 4, 27, padded_limits),
          "workgroup limit applies to padded height, not just visible rows");
    padded_limits = limits; padded_limits.maxComputeWorkGroupCount[0] = 3;
    check(!params.initialize(129, 1, 8, 24, padded_limits),
          "workgroup limit applies to padded width, not just visible columns");
    for (uint32_t mode : {9u, 24u, 27u}) for (uint32_t bpe : {4u, 8u, 16u})
    for (auto [bx, by] : {std::pair{0u, 0u}, std::pair{1u, 1u},
                          std::pair{3u, 5u}, std::pair{17u, 33u}})
        check(equation_covers_block(mode, bpe, bx, by),
              "full block equation writes every output word exactly once, including nonzero block coordinates");
    check(!equation_covers_block(27, 4, 0, 0, true),
          "equation coverage guard rejects a manually collapsed address bit");
    // The CPU layout supports SW_64KB_R_X volumes only for the 16-pipe pattern
    // (PROSPER_RX_PIPES varies it below); the GPU equation must follow exactly that support.
    const bool rx_volume = tile_mode_supports_volume(27);
    for (uint32_t mode : {5u, 9u, 27u})
        for (uint32_t bpe : {1u, 2u, 4u, 8u, 16u})
            check(volume_equation_covers_block(mode, bpe) == (mode != 27 || rx_volume),
                  "3D equation writes every physical word exactly once wherever the CPU layout "
                  "exists");
    check(!volume_equation_covers_block(9, 8, true),
          "3D coverage guard rejects a collapsed coordinate bit");
    // Metadata-only predicate checks, not execution of a multi-mip/MSAA image.
    // Real GPU/CPU integration below separately covers bytes, strides and widths.
    ShaderResource descriptor{};
    descriptor.width = descriptor.height = 512;
    check(gpu_retile_packed_descriptor_supported(descriptor, 2, 1),
          "descriptor predicate accepts unspecified allocation hints for an ordinary base view");
    descriptor.mip_chain_element_width = descriptor.mip_chain_element_height = 512;
    descriptor.mip_chain_bytes_per_block = 2;
    check(gpu_retile_packed_descriptor_supported(descriptor, 2, 1),
          "descriptor predicate accepts exact allocation hints");
    check(!gpu_retile_packed_descriptor_supported(descriptor, 4, 1) &&
          !gpu_retile_packed_descriptor_supported(descriptor, 2, 2),
          "descriptor predicate excludes other native widths and backend mip counts");
    descriptor.compression_enabled = descriptor.write_compress_enabled = true;
    descriptor.metadata_addr = 0x1000;
    check(gpu_retile_packed_descriptor_supported(descriptor, 2, 1),
          "a compressed image is stored uncompressed, so its descriptor is accepted");
    for (unsigned field = 0; field < 12; ++field) {
        auto changed = descriptor;
        switch (field) {
        case 0: changed.sample_count = 2; break;
        case 1: changed.declared_mip_levels = 2; break;
        case 2: changed.mip_chain_base_level = 1; break;
        case 3: changed.mip_chain_max_level = 1; break;
        case 4: changed.linear_row_pitch_bytes = 1024; break;
        case 5: changed.mip_tail_offset = 4; break;
        case 6: changed.mip_tail_bytes = 65536; break;
        case 7: changed.mip_tail_x = 1; break;
        case 8: changed.mip_tail_y = 1; break;
        case 9: changed.mip_chain_element_width = 256; break;
        case 10: changed.mip_chain_element_height = 256; break;
        case 11: changed.mip_chain_bytes_per_block = 4; break;
        }
        check(!gpu_retile_packed_descriptor_supported(changed, 2, 1),
              "descriptor-only sample/mip/pitch/hint change refuses paired retile");
    }
    check(params.initialize_packed_array(512, 512, 6, 2, 24, limits) &&
          params.linear_bytes == 3145728 && params.tiled_bytes == 3145728 &&
          params.words[23] == 131072 && params.words[24] == 131072 &&
          params.groups_x == 2 && params.groups_y == 512 && params.groups_z == 6,
          "six ordinary R16 layers have exact independent word strides");
    check(!params.initialize_packed_array(511, 512, 6, 2, 24, limits) &&
          !params.initialize_packed_array(512, 512, 0, 2, 24, limits) &&
          !params.initialize_packed_array(0, 512, 6, 2, 24, limits) &&
          !params.initialize_packed_array(512, 0, 6, 2, 24, limits) &&
          !params.initialize_packed_array(512, 512, 6, 2, 9, limits) &&
          !params.initialize_packed_array(UINT32_MAX - 1, UINT32_MAX, UINT32_MAX, 2, 24, limits) &&
          !params.initialize_packed_array(512, 512, UINT32_MAX, 2, 24, limits),
          "unpaired rows, unsupported modes, zero shape and overflow decline");
    for (unsigned field = 0; field < 7; ++field) {
        auto reduced = limits;
        if (field == 0) reduced.maxStorageBufferRange = 3145727;
        if (field == 1) reduced.maxPushConstantsSize = 103;
        if (field == 2) reduced.maxComputeWorkGroupInvocations = 127;
        if (field == 3) reduced.maxComputeWorkGroupCount[0] = 1;
        if (field == 4) reduced.maxComputeWorkGroupCount[1] = 511;
        if (field == 5) reduced.maxComputeWorkGroupCount[2] = 5;
        if (field == 6) reduced.maxComputeWorkGroupSize[0] = 127;
        check(!params.initialize_packed_array(512, 512, 6, 2, 24, reduced),
              "paired array respects every device range and dispatch limit");
    }
    for (auto [bx, by] : {std::pair{0u, 0u}, std::pair{1u, 1u},
                          std::pair{3u, 5u}, std::pair{17u, 33u}})
        check(equation_covers_block(24, 2, bx, by), "paired words cover each complete tile without overlap");
    check(!equation_covers_block(24, 2, 0, 0, true), "paired permutation guard detects a collapsed bit");
    for (uint32_t mode : {24u, 27u}) for (uint32_t bpe : {1u, 2u}) {
        if (mode == 24 && bpe == 1) {
            check(!equation_covers_block(mode, bpe, 0, 0),
                  "mode-24 bytes interleave y in the low word and refuse horizontal packing");
            check(params.initialize_packed_array(2560, 1440, 1, bpe, mode, limits) &&
                      params.kind == RetileShaderKind::PackedQuadArray &&
                      params.linear_bytes == uint64_t(2560) * 1440 &&
                      params.tiled_bytes == tiled_surface_bytes(2560, 1440, mode, 0, bpe) &&
                      params.groups_x == 5 && params.groups_y == 768 &&
                      !params.initialize_packed_array(2558, 1440, 1, bpe, mode, limits),
                  "they are tiled as 2x2 squares, two rows to an invocation");
            continue;
        }
        for (auto [bx, by] : {std::pair{0u, 0u}, std::pair{1u, 1u}, std::pair{17u, 33u}})
            check(equation_covers_block(mode, bpe, bx, by),
                  "packed byte/halfword equation covers every word once, including pipe XOR coordinates");
        check(!equation_covers_block(mode, bpe, 1, 1, true),
              "packed word coverage detects a deliberately collapsed address bit");
        check(params.initialize_packed_array(2560, 1440, 1, bpe, mode, limits) &&
              params.linear_bytes == uint64_t(2560) * 1440 * bpe &&
              params.tiled_bytes == tiled_surface_bytes(2560, 1440, mode, 0, bpe) &&
              params.words[2] == std::countr_zero(4 / bpe) && params.groups_z == 1,
              "ordinary packed surface keeps exact measured byte bounds and word grouping");
    }
    check(!params.initialize_packed_array(258, 131, 1, 1, 27, limits) &&
          !params.initialize_packed_array(260, 131, 1, 3, 27, limits) &&
          !params.initialize_packed_array(260, 131, 1, 0, 27, limits),
          "partial byte words and invalid element sizes retain fallback without unsafe division");
    struct Format { DataFormat format; uint32_t components, bpe; };
    const std::vector<Format> formats =
        subword   ? std::vector<Format>{{DataFormat::Unorm8, 1, 1}, {DataFormat::Uint8, 1, 1},
                                        {DataFormat::Unorm8, 2, 2}, {DataFormat::Uint16, 1, 2},
                                        {DataFormat::Uint8, 2, 2},  {DataFormat::Float16, 1, 2}}
        : array16 ? std::vector<Format>{{DataFormat::Uint16, 1, 2},   {DataFormat::Unorm8, 2, 2},
                                        {DataFormat::Float16, 1, 2},  {DataFormat::Uint32, 1, 4},
                                        {DataFormat::Unorm8, 4, 4},   {DataFormat::Float16, 4, 8},
                                        {DataFormat::Uint16, 2, 4},   {DataFormat::Uint16, 4, 8},
                                        {DataFormat::Uint32, 2, 8},   {DataFormat::Uint32, 4, 16},
                                        {DataFormat::Float32, 4, 16}, {DataFormat::Unorm8, 1, 1}}
                  : std::vector<Format>{{DataFormat::Uint32, 1, 4},
                                        {DataFormat::Uint8, 4, 4},
                                        {DataFormat::Unorm8, 4, 4},
                                        {DataFormat::Float16, 4, 8},
                                        {DataFormat::Float32, 4, 16}};
    check(params.initialize_volume(64, 64, 128, 8, 9, limits) &&
              params.linear_bytes == 4194304 && params.tiled_bytes == 4194304 &&
              params.groups_z == 128, "representative 4 MiB standard 3D RGBA16F volume is admitted");
    check(!params.initialize_volume(UINT32_MAX, UINT32_MAX, UINT32_MAX, 16, 9, limits) &&
              !params.initialize_volume(65, 64, 128, 2, 9, limits) &&
              !params.initialize_volume(66, 64, 128, 1, 9, limits) &&
              !params.initialize_volume(64, 64, 128, 3, 9, limits) &&
              !params.initialize_volume(64, 64, 128, 8, 24, limits),
          "overflow, rows that end inside a word and unsupported 3D layouts decline");
    check(params.initialize_volume(128, 128, 128, 2, 9, limits) && params.linear_bytes == 4194304 &&
              params.tiled_bytes == tiled_volume_bytes(128, 128, 128, 9, 2) &&
              params.kind == RetileShaderKind::PackedVolume3D,
          "a volume of two-byte texels is admitted at its exact tiled size");
    // SW_64KB_R_X volumes (UE's compute-written RGBA32F/RGBA16F volumes) are one 64 KiB block
    // row per slice: a 64x64x64 RGBA32F volume is 64 slices of one block, exactly
    // tiled_volume_bytes, so the guest-size equality in the live admission holds.
    if (rx_volume)
        check(params.initialize_volume(64, 64, 64, 16, 27, limits) &&
                  params.linear_bytes == 4194304 && params.groups_z == 64 &&
                  params.tiled_bytes == tiled_volume_bytes(64, 64, 64, 27, 16),
              "representative SW_64KB_R_X RGBA32F volume is admitted at its exact tiled size");
    else
        check(!params.initialize_volume(64, 64, 64, 16, 27, limits),
              "an SW_64KB_R_X volume the CPU layout cannot express keeps the CPU path");
    auto depth_limits = limits; depth_limits.maxComputeWorkGroupCount[2] = 21;
    check(!params.initialize_volume(67, 19, 21, 8, 9, depth_limits),
          "3D workgroup limit applies to padded depth");
    const std::vector<uint32_t> modes =
        ((subword && !volume) || array16)
            ? (subword ? std::vector<uint32_t>{9, 24, 27, 5} : std::vector<uint32_t>{24, 27})
        : mixed  ? std::vector<uint32_t>{9}
        : volume ? std::vector<uint32_t>{5, 9, 27}
                 : std::vector<uint32_t>{9, 24, 27, 5};
    const std::vector<std::pair<uint32_t, uint32_t>> extents =
        subword && !volume
            ? std::vector<std::pair<uint32_t, uint32_t>>{{260, 131}, {512, 512}, {259, 131}}
        : array16
            ? (shape_refusal ? std::vector<std::pair<uint32_t, uint32_t>>{{257, 131}, {258, 131}}
                             : std::vector<std::pair<uint32_t, uint32_t>>{{258, 131}, {512, 512}})
        : mixed ? std::vector<std::pair<uint32_t, uint32_t>>{{67, 19}}
        : volume
            // 160x136x3 spans several 64 KiB blocks in x AND y with more than one slice, so the
            // whole-volume byte compare exercises the z*blocks_y block-row term, the y bit-6 address
            // term 8-byte elements use, and x beyond one block -- none of which the single-block
            // shapes reach.
            ? std::vector<std::pair<uint32_t, uint32_t>>{{67, 19}, {128, 64}, {160, 136}}
            : std::vector<std::pair<uint32_t, uint32_t>>{{257, 131}, {384, 256}};
    uint64_t code = 0x34070000;
    for (uint32_t mode : modes) for (auto format : formats)
    for (auto [width, height] : extents)
    for (uint32_t view = 0; view < ((volume || mixed || array16) ? 1u : 4u); ++view) {
        if (view == 3 && format.format != DataFormat::Float16 &&
            format.format != DataFormat::Uint32) continue;
        if (mixed && !array16 && format.format != DataFormat::Float16) continue;
        // Of an array, 4 KiB blocks and small texels in SW_64KB_S are left to the CPU.
        if (!volume && view && (mode == 5 || (subword && mode == 9))) continue;
        // Word-width unsigned volumes use device-gated typed storage. Volumes with one- and
        // two-byte texels are packed on the GPU as well (--volume-subword).
        const bool native_volume = native_storage_3d_format_support_bit(
            format.format, format.components) != 0;
        const bool packed_row = format.bpe >= 4 || width % (4 / format.bpe) == 0;
        const bool single_layer_array_native_disabled =
            std::getenv("PROSPER_NO_NATIVE_SINGLE_LAYER_ARRAY_STORAGE") != nullptr;
        // An odd width ends inside a word only for texels narrower than one; the even extent has a
        // padded layer stride.
        const bool refused = shape_refusal && (!(width & 1) || format.bpe < 4);
        const bool gpu = !cpu && !refused && packed_row && (!volume || native_volume) &&
                         !(view == 3 && single_layer_array_native_disabled);
        if (fault_mode && !gpu) continue;
        // A one-layer array descriptor may be consumed through either a plain
        // 2D instruction or an array instruction retaining its layer coordinate.
        const uint32_t resource_dim = volume ? 2u : (array16 || view == 1 || view == 2) ? 5u : 1u;
        const uint32_t instruction_dim = volume ? 2u : (array16 || view == 2 || view == 3) ? 5u : 1u;
        const uint32_t depth = array16  ? 6u
                               : volume ? (width == 67    ? 21u
                                           : width == 160 ? 3u
                                                          : 32u)
                                        : 1u;
        const size_t linear_bytes = size_t(width) * height * depth * format.bpe;
        const size_t tile_slice = tiled_surface_bytes(width, height, mode, 0, format.bpe);
        const size_t layer_stride = tile_slice + (shape_refusal && !(width & 1) ? 65536 : 0);
        const size_t tiled_bytes = volume ? tiled_volume_bytes(width, height, depth, mode, format.bpe)
                                         : layer_stride * (depth - 1) + tile_slice;
        auto tile = [&](uint8_t* dst, const uint8_t* src) {
            if (volume) check(tile_volume(dst, tiled_bytes, src, width, height, depth, mode, format.bpe),
                              "CPU volume layout supports the test resource");
            else for (uint32_t layer = 0; layer < depth; ++layer)
                tile_surface(dst + layer * layer_stride,
                             src + size_t(layer) * width * height * format.bpe,
                             width, height, mode, 0, format.bpe);
        };
        std::vector<uint8_t> source_linear(linear_bytes), expected_linear(linear_bytes);
        std::vector<uint8_t> source(tiled_bytes, 0xb7), destination(tiled_bytes + 64, 0xcc);
        auto fill = [&](std::vector<uint8_t>& bytes, uint32_t salt) {
            auto mixed = [&](uint32_t index) {
                uint32_t v = index + salt * 0x9e3779b9u;
                v ^= v >> 16; v *= 0x85ebca6bu;
                v ^= v >> 13; v *= 0xc2b2ae35u; return v ^ (v >> 16);
            };
            if (format.format == DataFormat::Float16) {
                for (size_t i = 0; i < bytes.size() / 2; ++i) {
                    const auto bits = mixed(uint32_t(i));
                    const uint16_t v = uint16_t((bits & 0x8000) |
                        ((1 + bits % 29) << 10) | (bits & 1023)); // finite normal halves
                    std::memcpy(bytes.data() + i * 2, &v, 2);
                }
            } else {
                for (size_t i = 0; i < bytes.size() / 4; ++i) {
                    uint32_t v = mixed(uint32_t(i));
                    if (format.format == DataFormat::Float32)
                        v = (v & 0x807fffffu) | ((100 + v % 50) << 23); // finite normal floats
                    std::memcpy(bytes.data() + i * 4, &v, 4);
                }
                for (size_t i = bytes.size() / 4 * 4; i < bytes.size(); ++i)
                    bytes[i] = static_cast<uint8_t>(mixed(uint32_t(i)));
            }
        };
        fill(expected_linear, 173);
        tile(destination.data(), expected_linear.data());
        std::vector<uint32_t> coordinates(64), dummy(4);
        for (uint32_t lane = 0; lane < 64; ++lane) coordinates[lane] = lane;
        ShaderResourceTable resources;
        for (uint32_t binding = 0; binding < 4; ++binding) {
            ShaderResource r{}; r.cls = ResourceClass::ConstantBuffer; r.binding = binding;
            r.gpu_addr = reinterpret_cast<uint64_t>(binding ? dummy.data() : coordinates.data());
            r.size = binding ? 16 : uint32_t(coordinates.size() * 4);
            resources.resources.push_back(r);
        }
        for (uint32_t binding : {4u, 5u}) {
            ShaderResource r{}; r.cls = ResourceClass::StorageImage; r.binding = binding;
            r.sgpr_base = binding == 4 ? 0 : 8; r.img_dim = resource_dim;
            r.width = width; r.height = height; r.depth = depth;
            r.format = format.format; r.num_components = format.components; r.tile_mode = mode;
            r.size = uint32_t(tiled_bytes);
            if (array16) {
                // Both inferred and explicit exact strides occur in decoded resources.
                r.layer_stride_bytes = (width == 512 || shape_refusal) ? uint32_t(layer_stride) : 0;
                r.mip_chain_element_width = width; r.mip_chain_element_height = height;
                r.mip_chain_bytes_per_block = format.bpe;
            }
            r.gpu_addr = reinterpret_cast<uint64_t>(binding == 4 ? source.data() : destination.data());
            resources.resources.push_back(r);
        }
        std::vector<uint8_t> metadata;
        if (compressed) {
            ShaderResource& r = resources.resources.back();
            r.compression_enabled = r.write_compress_enabled = true;
            r.metadata_addr = 1;   // the footprint of a plane without an address is zero
            ShaderResource layers = r;
            if (depth > 1) layers.img_dim = 2;   // a volume's slices lie as an array's layers do
            // An array's clear is not applied yet (#5762): that one starts out as plain texels.
            metadata.resize(gpu_capture_dcc_metadata_footprint(layers), depth > 1 ? 0xff : 0x00);
            r.metadata_addr = reinterpret_cast<uint64_t>(metadata.data());
            if (metadata.empty()) continue;   // a layout without compression
            ++compressed_results;
            if (depth == 1) std::fill(expected_linear.begin(), expected_linear.end(), uint8_t{0});
        }
        const uint64_t output_images =
            std::getenv("PROSPER_NO_READONLY_STORAGE_WRITEBACK_SKIP") ? 2 : 1;
        const auto before = gpu_retile_recordings().load();
        const bool direct_format =
            // NOLINTNEXTLINE(concurrency-mt-unsafe): a test process that sets it before the first run
            direct && !std::getenv("PROSPER_NO_DIRECT_IMAGE_RETILE") &&
            mode != 5 &&   // the image kernels know 64 KiB blocks
            (format.format == DataFormat::Uint32 || format.format == DataFormat::Uint8);
        const auto direct_before = gpu_direct_retile_recordings().load();
        uint64_t extra_recordings = 0, transfer_failures = 0;
        const uint32_t rounds = direct ? 6 : 3;
        for (uint32_t round = 0; round < rounds; ++round) {
            // Additional A→B→A writes to the same last-row region challenge retained baselines.
            fill(source_linear, 7 + (round < 3 ? round * 31 : round == 4 ? 31 : 0));
            tile(source.data(), source_linear.data());
            const uint32_t row = round == 0 ? 0 : round == 1 ? height / 2 : height - 1;
            // Odd starts/ends independently update the high and low halves of paired stores.
            const uint32_t first_x = round >= 2 ? width - 64 : ((array16 || subword) && round == 1 ? 1 : 0);
            const uint32_t slice = round == 0 ? 0 : round == 1 ? depth / 2 : depth - 1;
            const uint32_t shader[]{
                0x4A0800FFu, first_x, // v_add_nc_u32 v4, first_x, v0
                0x7E0A02FFu, row, // v5=selected y
                0x7E0C02FFu, slice, // v6=selected depth slice or array layer zero
                0xF0000F00u | (instruction_dim << 3), 0x00000004u, 0xBF8C3F70u,
                0xF0200F00u | (instruction_dim << 3), 0x00020004u, 0xBF810000u};
            ComputeItem item;
            ComputeShaderConfig config;
            config.user_sgprs.resize(16); config.local_x = 64;
            config.local_y = config.local_z = 1; config.tidig_comp_cnt = 0;
            config.native_storage_format_support = volume
                ? native_storage_3d_format_support_bit(format.format, format.components)
                : native_storage_format_support_bit(format.format, format.components);
            item.spirv = recompile_compute(shader, std::size(shader), &resources, config);
            item.resources = std::make_shared<ShaderResourceTable>(resources);
            item.user_sgprs = config.user_sgprs;
            const auto reflection = validate_spirv_descriptor_interface(
                item.spirv, item.resources.get(), 0, SpirvShaderStage::Compute, false);
            size_t matching_views = 0;
            for (const auto& descriptor : reflection.descriptors)
                if (descriptor.kind == SpirvDescriptorKind::StorageImage &&
                    (descriptor.binding == 4 || descriptor.binding == 5) &&
                    descriptor.image_dim == (volume ? 2u : 1u) &&
                    descriptor.image_arrayed == (array16 || view == 2 || view == 3))
                    ++matching_views;
            check(reflection.ok() && matching_views == 2,
                  "both storage views reflect the intended ordinary or array shader type");
            if (view == 3) {
                size_t matching_numeric_classes = 0;
                size_t matching_storage_formats = 0;
                for (const auto& descriptor : reflection.descriptors)
                    if (descriptor.kind == SpirvDescriptorKind::StorageImage &&
                        (descriptor.binding == 4 || descriptor.binding == 5)) {
                        if (descriptor.image_numeric_class ==
                            ((single_layer_array_native_disabled || format.format == DataFormat::Uint32)
                                 ? SpirvImageNumericClass::Uint : SpirvImageNumericClass::Float))
                            ++matching_numeric_classes;
                        if (format.format == DataFormat::Uint32 &&
                            descriptor.storage_image_format ==
                                (single_layer_array_native_disabled ? 0u
                                                                    : kSpirvImageFormatR32ui))
                            ++matching_storage_formats;
                    }
                check(matching_numeric_classes == 2,
                      "one-layer array control changes both storage images between raw and typed");
                if (format.format == DataFormat::Uint32)
                    check(matching_storage_formats == 2,
                          "one-layer array control changes both integer storage formats");
            }
            if (array16) {
                const uint32_t declared =
                    native_uint_spirv_format(format.format, format.components);
                const bool integer = declared != 0;
                size_t matching_formats = 0;
                for (const auto& descriptor : reflection.descriptors)
                    if (descriptor.kind == SpirvDescriptorKind::StorageImage &&
                        (descriptor.binding == 4 || descriptor.binding == 5) &&
                        descriptor.image_numeric_class == (integer
                                                               ? SpirvImageNumericClass::Uint
                                                               : SpirvImageNumericClass::Float) &&
                        descriptor.storage_image_format == declared)
                        ++matching_formats;
                check(reflection.ok() && matching_formats == 2,
                      "array source and destination have the guest's own format");
            }
            const auto* source_access = find_spirv_descriptor_binding(reflection, 0, 4);
            const auto* destination_access = find_spirv_descriptor_binding(reflection, 0, 5);
            check(reflection.storage_image_writes_complete && source_access && destination_access &&
                      source_access->readable && !source_access->writable && !source_access->atomic_access &&
                      destination_access->writable,
                  "complete reflection proves one read-only source and one writable destination");
            item.launch.threads_x = item.launch.local_x = 64;
            item.launch.local_y = item.launch.local_z = 1;
            item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
            item.code_addr = code + round;
            // The oracle is derived from the guest store coordinates, before either GPU result
            // is observed. Inspecting both outputs detects a missing linear store even when guest
            // tiled bytes remain correct and a stale baseline happens to evade reuse.
            for (uint32_t lane : coordinates) {
                const uint32_t x = lane + first_x;
                std::copy_n(source_linear.data() + ((size_t(slice) * height + row) * width + x) * format.bpe,
                            format.bpe, expected_linear.data() + ((size_t(slice) * height + row) * width + x) * format.bpe);
            }
            uint32_t linear_reads = 0;
            if (direct_format)
                live_compute_set_image_readback_observer_for_test(
                    [&](uint32_t binding, const uint8_t* bytes, size_t size) {
                        if (binding != 5) return;
                        ++linear_reads;
                        check(size == expected_linear.size() && std::equal(expected_linear.begin(), expected_linear.end(), bytes),
                              "actual row-major result matches every written and untouched guest texel");
                    });
            if (failed_readback && code == 0x34070000 && round == 0) {
                const auto unchanged_guest = destination;
                live_compute_fail_next_storage_readback_for_test();
                const auto submissions = live_compute_queue_submit_attempts();
                const auto retiles = gpu_direct_retile_recordings().load();
                check(!execute_live_compute_items({item}) && destination == unchanged_guest &&
                          live_compute_queue_submit_attempts() == submissions + 1 &&
                          gpu_direct_retile_recordings().load() == retiles + 1,
                      "post-dispatch readback failure preserves guest bytes before retry");
                ++extra_recordings;
            }
            const auto host_snapshots = live_compute_image_result_snapshot_bytes();
            if (host_baseline && direct_format && !(linear_bytes & 15))
                live_compute_force_next_image_result_host_fallback_for_test();
            const auto barriers_before = backend_host_read_barrier_count().load();
            const auto row_major_before = row_major_results_left_on_device().load();
            const auto retile_before = gpu_retile_recordings().load();
            const bool inject = fault_mode && code == 0x34070000 && round == 0;
            const auto submits_before = live_compute_queue_submit_attempts();
            const auto detiled_before = gpu_detile_counters().total();
            const auto guest_before = destination;
            if (inject) live_compute_fail_next_retile_memory_for_test(mapping, loss);
            const bool transfer_failure = compare_transfer && !compare_fault_exercised && round == 1 && direct_format && !(linear_bytes & 15);
            if (transfer_failure) {
                gpu_retile_compare_bind_failure_for_test().store(VK_ERROR_OUT_OF_POOL_MEMORY);
                gpu_retile_bind_failure_for_test().store(VK_ERROR_OUT_OF_POOL_MEMORY);
            }
            std::vector<LiveTargetImageWrite> published;
            set_live_target_image_written_notifier([&](const LiveTargetImageWrite& write) {
                if (write.gpu_addr == reinterpret_cast<uint64_t>(destination.data()))
                    published.push_back(write);
            });
            const bool executed = !item.spirv.empty() && execute_live_compute_items({item});
            set_live_target_image_written_notifier({});
            if (transfer_failure) {
                check(gpu_retile_compare_bind_failure_for_test().load() == VK_SUCCESS &&
                      gpu_retile_bind_failure_for_test().load() == VK_SUCCESS,
                      "both fused and ordinary bindings fail before transfer fallback");
                compare_fault_exercised = true;
                ++transfer_failures;
            }
            if (inject) check(!live_compute_retile_memory_fault_pending_for_test(),
                              "injected error reached the actual allocator driver boundary");
            if (inject && loss) {
                live_compute_set_image_readback_observer_for_test({});
                check(!executed && destination == guest_before &&
                      live_compute_queue_submit_attempts() == submits_before,
                      "allocation or eager-map device loss stops before submission and guest writeback");
                check(!execute_live_compute_items({item}) &&
                      live_compute_queue_submit_attempts() == submits_before,
                      "device loss remains sticky on the following dispatch");
                return failures ? 1 : 0;
            }
            check(executed, "partial guest image copy executes through live Vulkan");
            check((gpu_detile_counters().total() > detiled_before) == (gpu && loads_on_gpu),
                  "the changed source leaves guest tiling on the selected side");
            live_compute_set_image_readback_observer_for_test({});
            if (direct_format) {
                check(linear_reads > 0, "changed direct output reaches the real linear readback observer");
                if (host_baseline && !(linear_bytes & 15))
                    check(live_compute_image_result_snapshot_bytes() - host_snapshots == linear_bytes,
                          "forced host baseline consumes the exact new linear result");
            }
            check(gpu_retile_recordings().load() - retile_before == (!gpu ? 0 : output_images - ((inject || transfer_failure) ? 1 : 0)),
                  "every actual output takes the selected GPU/CPU path");
            if (code == 0x34070000 && round == 0 && !inject)
                check(backend_host_read_barrier_count().load() - barriers_before +
                              row_major_results_left_on_device().load() - row_major_before ==
                          output_images * (gpu ? 2 : 1),
                      "first dispatch records host availability for every output the host reads");
            std::vector<uint8_t> expected(tiled_bytes, 0xcc);
            tile(expected.data(), expected_linear.data());
            check(
                std::all_of(metadata.begin(), metadata.end(), [](uint8_t v) { return v == 0xff; }),
                "the metadata says that the stored result is not compressed");
            // No renderer image takes this result, so its pixels have to be handed over.
            const auto* output = std::find_if(
                resources.resources.data(), resources.resources.data() + resources.resources.size(),
                [](const ShaderResource& r) { return r.binding == 5; });
            if (depth == 1 && storage_target_format(*output)) {
                ++renderer_results;
                check(published.size() == 1 && published[0].linear_pixels &&
                          *published[0].linear_pixels == expected_linear,
                      "the renderer is handed every pixel of a result it can show");
            } else if (!direct_format) {
                ++unread_results;
            }
            check(std::equal(expected.begin(), expected.end(), destination.begin()),
                  "every guest byte matches CPU tiling, including untouched texels and padding");
            check(std::all_of(destination.begin() + tiled_bytes, destination.end(),
                             [](uint8_t v) { return v == 0xcc; }), "writeback keeps destination guard bytes");
            // Ordinary host vectors have no submit-journal/write-watch authority. A changed warm
            // output may discard its source snapshot; the first repeat restores that proof, and
            // the second must exercise exact GPU equality without a host readback.
            for (unsigned repeat = 0; direct_format && !host_baseline && !fault_mode &&
                                      !(linear_bytes & 15) && repeat < 2; ++repeat) {
                uint32_t repeated_reads = 0;
                live_compute_set_image_readback_observer_for_test(
                    [&](uint32_t binding, const uint8_t*, size_t) { repeated_reads += binding == 5; });
                const auto repeated_guest = destination;
                const auto repeated_submits = live_compute_queue_submit_attempts();
                const auto repeated_fused = gpu_retile_compare_recordings().load();
                const auto repeated_separate = gpu_separate_image_compare_recordings().load();
                const bool force_compare_failure = (compare_fallback || compare_loss) && !compare_fault_exercised;
                if (force_compare_failure)
                    gpu_retile_compare_bind_failure_for_test().store(compare_loss ? VK_ERROR_DEVICE_LOST
                                                                                : VK_ERROR_OUT_OF_POOL_MEMORY);
                const bool repeated = execute_live_compute_items({item});
                live_compute_set_image_readback_observer_for_test({});
                if (force_compare_failure) {
                    check(gpu_retile_compare_bind_failure_for_test().load() == VK_SUCCESS,
                          "fused binding failure reaches the actual optional setup boundary");
                    compare_fault_exercised = true;
                    check(gpu_retile_compare_recordings().load() == repeated_fused,
                          "failed fused setup records no fused dispatch");
                    if (compare_loss) {
                        check(!repeated && destination == repeated_guest &&
                              live_compute_queue_submit_attempts() == repeated_submits,
                              "fused setup device loss stops before submission or guest mutation");
                        check(!execute_live_compute_items({item}) &&
                              live_compute_queue_submit_attempts() == repeated_submits,
                              "fused setup device loss remains sticky");
                        return failures ? 1 : 0;
                    }
                }
                check(repeated, "repeated output executes");
                check(destination == repeated_guest, "repeated output preserves every guest byte");
                if (repeat == 1) {
                    check(repeated_reads == 0, "validated repeated output skips host readback");
                    const bool control = std::getenv("PROSPER_NO_FUSED_RETILE_COMPARE") != nullptr;
                    check(gpu_retile_compare_recordings().load() - repeated_fused == (control ? 0 : output_images) &&
                          gpu_separate_image_compare_recordings().load() - repeated_separate == (control ? output_images : 0),
                          "each validated output records exactly one selected comparison path");
                }
                check(live_compute_queue_submit_attempts() == repeated_submits + 1,
                      "repeated output issues one submission");
                extra_recordings += output_images;
            }
        }
        std::printf("mode=%u bpe=%u format=%u extent=%ux%u resource-dim=%u instruction-dim=%u GPU retile dispatches=%llu\n",
            mode, format.bpe, unsigned(format.format), width, height, resource_dim, instruction_dim,
            static_cast<unsigned long long>(gpu_retile_recordings().load() - before));
        check(!gpu ? gpu_retile_recordings().load() == before : gpu_retile_recordings().load() == before + rounds * output_images - ((fault_mode ? 1 : 0) + transfer_failures) + extra_recordings,
              !gpu ? "CPU fallback used" : "GPU tiler actually recorded; CPU equivalence alone is insufficient");
        if (direct)
            check(gpu_direct_retile_recordings().load() - direct_before ==
                      (direct_format ? rounds * output_images + extra_recordings - ((fault_mode ? 1 : 0) + transfer_failures) : 0),
                  "only native integer formats record fused image conversion");
        if (fault_mode) return failures ? 1 : 0;
        code += 16;
    }
    if (clean) {
        buffer_dispatch();
        prosper::perf::ProcessSample sample;
        sample.monotonic_ns = std::max(prosper::perf::monotonic_now_ns(), capture_start + uint64_t{6'000'000'000});
        capture.observe_sample(sample);
        prosper::perf::CaptureOutcome outcome;
        check(capture.take_outcome(outcome) && outcome.ok && outcome.compute_records > 0 &&
                  !outcome.compute_dropped, "actual completed compute records reach F8");
        std::ifstream file(outcome.path);
        std::string line;
        double transfer = 0, retile = 0, storage = 0;
        uint64_t samples = 0;
        std::vector<std::array<double, 3>> observed;
        auto value = [](const std::string& line, const char* key) {
            const auto at = line.find(std::string("\"") + key + "\":");
            return at == std::string::npos ? -1.0 : std::stod(line.substr(at + std::strlen(key) + 3));
        };
        while (std::getline(file, line)) {
            if (line.find("\"type\":\"compute\"") == std::string::npos) continue;
            const double count = value(line, "gpu_timestamp_samples");
            const double image_ms = value(line, "gpu_image_transfer_ms");
            const double retile_ms = value(line, "gpu_retile_ms");
            observed.push_back({count, image_ms, retile_ms});
            if (count <= 0) continue;
            samples += uint64_t(count);
            const double storage_ms = value(line, "gpu_storage_copy_ms");
            check(image_ms >= 0 && retile_ms >= 0 && image_ms + retile_ms <= storage_ms + 0.00001,
                  "production transfer and retile timestamps remain within the storage bracket");
            transfer += image_ms; retile += retile_ms; storage += storage_ms;
        }
        const int support = live_compute_timestamp_support_for_test();
        check(support >= 0, "actual timestamp capability was observed, not assumed unsupported");
        if (support > 0) {
            check(samples > 2 && transfer > 0 && retile > 0 && storage > 0,
                  "supported queue measures real copies/retiles across query-pool growth");
            const std::array<double, 3> buffer_timing{1, 0, 0};
            check(observed.size() > 2 && observed.front() == buffer_timing && observed.back() == buffer_timing,
                  "buffer-only records measure six queries before and after the larger image pool");
        } else if (support == 0) {
            check(samples == 0, "unsupported queue retains functional retile without timestamps");
        }
        file.close();   // Windows refuses to remove an open file
        std::filesystem::remove(outcome.path);
    }
    check((compressed_results != 0) == compressed, "compressed destinations were exercised");
    // Expected placement read off the device itself, not off the production rule.
    VkPhysicalDeviceProperties properties{};
    if (const auto physical =
            static_cast<VkPhysicalDevice>(live_compute_physical_device_for_test()))
        vkGetPhysicalDeviceProperties(physical, &properties);
    const auto device_copies = gpu_retile_device_output_copies().load() - device_copies_at_start;
    if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !device_oom)
        check(device_copies == gpu_retile_recordings().load() - retiles_at_start,
              "a discrete GPU writes every retile to device memory first");
    if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !device_oom &&
        device_copies && unread_results)
        check(row_major_results_left_on_device().load() > row_major_at_start,
              "a discrete GPU keeps row-major results that no CPU reads");
    if (properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU || device_oom)
        check(device_copies == 0, "integrated, software and full devices retile to host memory");
    if (mixed && !volume && !array16)
        check(renderer_results > 0, "a format the renderer can show was tested");
    if (compare_fallback || compare_loss || compare_transfer)
        check(compare_fault_exercised, "requested fused-setup failure was exercised");
    if (direct && !host_baseline && !fault_mode && !cpu) {
        const bool control = std::getenv("PROSPER_NO_FUSED_RETILE_COMPARE") != nullptr;
        check((gpu_retile_compare_recordings().load() > fused_before) != control,
              control ? "control records no fused comparisons" :
                        "eligible retained outputs execute fused comparisons in the live backend");
    }
    return failures ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--mixed") == 0) {
        // All three use the same retained live context and its immutable retile pipelines.
        for (const char* option : {"--mixed-2d", "--mixed-volume", "--mixed-array16", "--mixed-2d"}) {
            char* args[]{argv[0], const_cast<char*>(option)};
            if (run_case(2, args)) return 1;
        }
        return 0;
    }
    return run_case(argc, argv);
}
