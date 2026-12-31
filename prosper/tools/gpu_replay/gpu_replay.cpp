#include "native_texels.hpp"
#include "rtt_seed_rgba8.hpp"

#include "gpu/capture/gpu_capture.hpp"
#include "gpu/capture/gpu_capture_bundle.hpp"
#include "gpu/execute/gpu_dependency_graph.hpp"
#include "gpu/diagnostics/diagnostic_selectors.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/spirv_fragment_vote_lowering.hpp"
#include "shared/live/live_renderer.hpp"
#include "shared/live/live_target_format.hpp"
#include "replay_output_extent.hpp"
#include "compute_recompile.hpp"
#include "fragment_wave_size.hpp"
#include "realized_shader_dump.hpp"
#include "pixel_input_linkage.hpp"
#include "post_compute_resource.hpp"
#include "resource_override.hpp"
#include "volume_target_dump.hpp"
#include "fixtures/render_runner.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
// Strict: only what this device runs at the guest's own wave width. --live-wave-policy asks for what
// prosper-app does (proven votes, and partly filled waves: ADR 0041).
prosper::gpu::FragmentWavePolicy g_wave_policy = prosper::gpu::FragmentWavePolicy::Strict;

const char* operation_kind_name(prosper::gpu::SubmitOperationKind kind) {
    switch (kind) {
        case prosper::gpu::SubmitOperationKind::Draw: return "draw";
        case prosper::gpu::SubmitOperationKind::Dispatch: return "dispatch";
        case prosper::gpu::SubmitOperationKind::DmaCopy: return "dma";
    }
    return "unknown";
}

bool set_environment(const std::string& name, const std::string& value) {
#ifdef _WIN32
    return _putenv_s(name.c_str(), value.c_str()) == 0;
#else
    return setenv(name.c_str(), value.c_str(), 1) == 0;
#endif
}

bool select_fragment_wave_size(const char* mode,
                              prosper::tools::ReplayFragmentWaveSelection& selection) {
    if (!prosper::tools::parse_replay_fragment_wave_size(
            std::getenv("PROSPER_GPU_REPLAY_FRAGMENT_WAVE_SIZE"), selection)) {
        std::fprintf(stderr,
                     "[%s] invalid PROSPER_GPU_REPLAY_FRAGMENT_WAVE_SIZE: expected a complete "
                     "unsigned 32 or 64 (base-0); refusing fragment regeneration\n", mode);
        return false;
    }
    return true;
}

void report_float_transport(const char* mode, prosper::gpu::FloatTransportConfig config,
                            const char* record, uint64_t index, bool retained) {
    std::fprintf(stderr, "[%s] float-transport=%s source=%s %s=%llu; producing host profile, "
                         "not guest FLOAT_MODE or replay device support\n", mode,
                 prosper::gpu::float_transport_profile_name(config),
                 retained ? "captured" : "legacy-unknown", record,
                 static_cast<unsigned long long>(index));
}

// v65 retains owned-wide markers, not a transport profile. Absence stays Unknown.
bool capture_retains_float_transport(uint32_t format_version) {
    return format_version >= 66;
}

bool capture_retains_fragment_float_flags(uint32_t format_version) {
    return format_version >= 67;
}

void report_fragment_float_flags(const char* mode, prosper::gpu::FragmentFloatFlags flags,
                                 prosper::gpu::FragmentLaunchRsrc1 raw, const char* record,
                                 uint64_t index, uint32_t format_version) {
    if (flags.available)
        std::fprintf(stderr, "[%s] fragment-float-flags ieee-mode=%u dx10-clamp=%u "
                             "source=captured %s=%llu; guest launch inputs, not host controls\n",
                     mode, flags.ieee_mode ? 1u : 0u, flags.dx10_clamp ? 1u : 0u,
                     record, static_cast<unsigned long long>(index));
    else
        std::fprintf(stderr, "[%s] fragment-float-flags=unavailable source=%s %s=%llu\n",
                     mode, capture_retains_fragment_float_flags(format_version) ? "captured" : "legacy-unknown",
                     record, static_cast<unsigned long long>(index));
    if (raw.available)
        std::fprintf(stderr, "[%s] fragment-rsrc1-ps=0x%08x source=captured %s=%llu \n", mode,
                     raw.value, record, static_cast<unsigned long long>(index));
    else
        std::fprintf(stderr, "[%s] fragment-rsrc1-ps=unavailable source=%s %s=%llu\n",
                     mode, capture_retains_fragment_float_flags(format_version) ? "captured" : "legacy-unknown",
                     record, static_cast<unsigned long long>(index));
}

void report_fragment_wave_size(const char* mode, const prosper::gpu::DrawItem& draw,
                              const prosper::tools::ReplayFragmentWaveSelection& selection,
                              uint32_t format_version) {
    const char* captured = draw.fragment_wave_config_available
        ? (draw.ps_wave32 ? "32" : "64") : "unavailable";
    const char* source = selection.explicit_override ? "override"
        : (draw.fragment_wave_config_available ? "captured" : "legacy-default");
    std::fprintf(stderr,
                 "[%s] fragment-wave=%u source=%s captured-width=%s draw=%llu; "
                 "guest compile request, not effective backend subgroup width\n",
                 mode, static_cast<uint32_t>(selection.size), source, captured,
                 static_cast<unsigned long long>(draw.draw_index));
    if (draw.ps_float_mode.available)
        std::fprintf(stderr, "[%s] fragment-float-mode=0x%02x source=captured draw=%llu; "
                             "guest launch input, not host float controls\n", mode,
                     static_cast<unsigned>(draw.ps_float_mode.value),
                     static_cast<unsigned long long>(draw.draw_index));
    else
        std::fprintf(stderr, "[%s] fragment-float-mode=unavailable source=legacy-unknown draw=%llu\n",
                     mode, static_cast<unsigned long long>(draw.draw_index));
    report_float_transport(mode, draw.float_transport, "draw", draw.draw_index,
                           capture_retains_float_transport(format_version));
    report_fragment_float_flags(mode, draw.ps_float_flags, draw.ps_launch_rsrc1,
                               "draw", draw.draw_index, format_version);
}

void usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s [--inspect|--inspect-only|--validate|--graph] "
                 "[--graph-json PATH] [--draw N[:M]] [--draw-with-compute-prefix] "
                 "[--through-operation N] [--compute-only N] [--warmup-repeats N] "
                 "[--output-target-after OP:ADDR [--native-texel X,Y]...] "
                 "[--bundle capture.prgbundle] [--bundle-tail N] "
                 "[--bundle-through-submit N] [--bundle-compact PATH] "
                 "[--bundle-intermediate-through-target WxH] "
                 "[--bundle-output-target WxH] "
                 "[--bundle-final-capsule PATH] "
                 "[--bundle-extract-submit N PATH] "
                 "[--bundle-ds-summary] "
                 "[--bundle-find-ds ADDR] "
                 "[--bundle-zero-boundary] "
                 "[--draw-steps PREFIX [--draw-steps-every N] [--draw-steps-target WxH]] "
                 "[--recompile-raw] "
                 "[--prepend producer.prgcap] "
                 "[--list-resources DRAW:vs|ps] [--dump-resource DRAW:vs|ps:BINDING PATH] "
                 "[--allow-mismatch] "
                 "[--override-resource DRAW:vs|ps:BINDING PATH] [--override-submit N] "
                 "[--dump-rtt-seed ADDR PATH] "
                 "[--dump-rtt-seed-raw ADDR PATH] "
                 "[--override-rtt-seed ADDR RAW-PATH] "
                 "[--dump-shader DRAW:vs|fs PATH] [--dump-compute N PATH] "
                 "[--override-fragment-spv DRAW PATH] "
                 "[--dump-compute-raw N PATH] "
                 "[--dump-shader-raw DRAW:vs|vs-main|fs PATH] "
                 "[--override-compute-spv N PATH] "
                 "[--dump-failed-shader FAILURE:STAGE PATH] "
                 "[--dump-failed-resource FAILURE:STAGE:BINDING PATH] "
                 "[--retry-failed-chain FAILURE] "
                 "[--retry-failed-chain-spv PATH] "
                 "[--probe-ngg-workgroup-s3 0xVALUE (with --retry-failed-chain; compile only)] "
                 "[--probe-ngg-packed-offsets (with --probe-ngg-workgroup-s3; compile only)] "
                 "[--probe-ngg-full-four-wave (with --retry-failed-chain; compile only)] "
                 "[--probe-ngg-native-wave64 (with --probe-ngg-full-four-wave; compile only)] "
                 "[--probe-ngg-trace=PC:VGPR (native ordinary-ALU probe)] "
                 "[--retry-failed-stage FAILURE:STAGE] "
                 "[--retry-failed-stage-spv PATH] "
                 "[--dump-compute-resource N:BINDING PATH] "
                 "[--override-compute-resource N:BINDING PATH] "
                 "[--dump-post-compute-resource N:BINDING PATH] "
                 "[--dump-volume-target ADDR PATH] "
                 "[--dump-post-compute-resource-unverified N:BINDING PATH.unverified] "
                 "[--require-post-change] [--expect-post-hash HASH] "
                 "[--legacy-htile-before-stencil] "
                 "<capture.prgcap> [output.bmp]\n",
                 argv0);
    // #3372: these four flags dump two DIFFERENT things, and the names alone do not say
    // which. Reading the guest RDNA2 out of a flag whose name suggested SPIR-V cost one
    // investigation a session, so the synopsis above is not left to speak for itself.
    std::fprintf(stderr,
                 "\nshader dumps -- what each one WRITES:\n"
                 "  --dump-shader DRAW:vs|fs PATH       prosper's recompiled SPIR-V\n"
                 "  --dump-shader-raw DRAW:vs|vs-main|fs PATH\n"
                 "                                      the guest's raw RDNA2 words that\n"
                 "                                      fed it (accepted alias:\n"
                 "                                      --dump-realized-shader)\n"
                 "  --dump-compute N PATH               recompiled SPIR-V for dispatch N\n"
                 "  --dump-compute-raw N PATH           the guest's raw RDNA2 for dispatch N\n"
                 "  --retry-failed-stage-spv PATH       retry output SPIR-V; requires\n"
                 "                                      --retry-failed-stage and an accepted descriptor contract\n"
                 "  --retry-failed-chain-spv PATH       compile-only chain retry SPIR-V;\n"
                 "                                      requires --retry-failed-chain\n"
                 "\nPROSPER_SHADER_DUMP_SUCCESS is honoured by cached COMPUTE recompiles in\n"
                 "--recompile-raw and compute --retry-failed-stage. Graphics recompiles bypass\n"
                 "this hook; use --retry-failed-stage-spv for graphics retry output.\n"
                 "A plain replay runs stored SPIR-V and writes nothing for this variable.\n");
    std::fprintf(stderr,
                 "\nPROSPER_GPU_REPLAY_FRAGMENT_WAVE_SIZE=32|64 selects the requested fragment\n"
                 "width for --recompile-raw and PROSPER_FS_TAP only (strict base-0 syntax).\n"
                 "Unset means the legacy Wave64 default, not captured per-draw width.\n"
                 "Failed-stage retries instead use their captured fragment ABI when available.\n");
}

// Targets at or below this many texels get a native-typed dump alongside any image conversion.
// Small enough that the report stays readable on a scalar or a tiny reduction result, which is
// the only place the numbers matter more than the picture.
constexpr uint64_t kNativeTexelReportLimit = 64;
constexpr size_t kNonfiniteTexelsListed = 24;

// `--native-texel X,Y` points, read back in the exact output target's native type whatever its
// size (#3765). The first-N report above cannot reach a chosen texel of a large HDR target.
std::vector<prosper::gpu::replay_tool::NativeTexelPoint> g_native_texel_points;

// The RGBA8 picture of a seed. The conversion lives in rtt_seed_rgba8.hpp so it can be tested
// without a Vulkan device, and so its switch is the one exhaustive place (#3765).
std::vector<uint8_t> inspect_rtt_seed(const prosper::gpu::GpuCaptureRttSeed& seed) {
    return prosper::gpu::replay_tool::rtt_seed_to_rgba8(seed);
}

std::vector<uint8_t> inspect_live_target(const prosper::gpu::LiveTargetSnapshot& snapshot) {
    if (!snapshot.pixels) return {};
    prosper::gpu::GpuCaptureRttSeed seed;
    seed.width = snapshot.width;
    seed.height = snapshot.height;
    seed.rgba = *snapshot.pixels;
    const auto* format = prosper::gpu::color_target_format(snapshot.format);
    if (!format) return {};
    seed.format = format->captured;
    return inspect_rtt_seed(seed);
}

bool plan_exact_output_target(
    const prosper::gpu::GpuReplayFrame& replay, size_t operation_index, uint64_t guest_addr,
    prosper::gpu::replay_tool::OutputTargetAfterOperation& target,
    uint64_t bundle_submit = UINT64_MAX) {
    const auto selected = prosper::gpu::replay_tool::replay_output_target_after_operation(
        replay, prosper::tools::OperationIndex{operation_index}, guest_addr);
    using Status = prosper::gpu::replay_tool::OutputTargetAfterStatus;
    if (selected.status != Status::Selected) {
        switch (selected.status) {
            case Status::InvalidOperation:
                std::fprintf(stderr, "gpu_replay: output-target operation %zu is out of range\n",
                             operation_index);
                break;
            case Status::NonDrawOperation:
                std::fprintf(stderr,
                             "gpu_replay: output-target operation %zu is %s, not a draw\n",
                             operation_index,
                             operation_kind_name(replay.operations[operation_index].kind));
                break;
            case Status::UnrealizedOperation:
                std::fprintf(stderr,
                             "gpu_replay: output-target operation %zu is an unrealized draw\n",
                             operation_index);
                break;
            case Status::DrawUnavailable:
                std::fprintf(stderr,
                             "gpu_replay: output-target operation %zu names unavailable "
                             "realized draw=%llu\n",
                             operation_index,
                             static_cast<unsigned long long>(
                                 replay.operations[operation_index].source_index));
                break;
            case Status::NotWrittenByOperation:
                std::fprintf(stderr,
                             "gpu_replay: output-target operation %zu draw=%llu does not "
                             "write addr=%016llx\n",
                             operation_index,
                             static_cast<unsigned long long>(
                                 replay.operations[operation_index].source_index),
                             static_cast<unsigned long long>(guest_addr));
                break;
            case Status::TargetIdentityUnavailable:
                std::fprintf(stderr,
                             "gpu_replay: output-target operation %zu writes addr=%016llx "
                             "but its exact extent/format identity is unavailable\n",
                             operation_index, static_cast<unsigned long long>(guest_addr));
                break;
            case Status::Selected:
                break;
        }
        return false;
    }
    target = selected.target;
    char submit_tag[64] = {};
    if (bundle_submit != UINT64_MAX)
        std::snprintf(submit_tag, sizeof submit_tag, " submit=%llu",
                      static_cast<unsigned long long>(bundle_submit));
    std::fprintf(stderr,
                 "[gpureplay] armed exact output%s op=%zu draw=%llu slot=%u addr=%016llx "
                 "extent=%ux%u format=%u resolve=%s\n",
                 submit_tag, prosper::tools::raw(target.operation_index),
                 static_cast<unsigned long long>(target.draw_index),
                 target.slot, static_cast<unsigned long long>(target.guest_addr), target.width,
                 target.height, target.format, target.fixed_function_resolve ? "yes" : "no");
    return true;
}

bool read_exact_output_target(
    const prosper::gpu::replay_tool::OutputTargetAfterOperation& target,
    std::vector<uint8_t>& pixels, uint64_t bundle_submit = UINT64_MAX) {
    prosper::gpu::LiveTargetSnapshot snapshot;
    const VkFormat requested_raw_format = static_cast<VkFormat>(target.format);
    const VkFormat requested_backend_format =
        prosper::test::backend_color_format(requested_raw_format);
    if (!prosper::gpu::read_live_render_target(target.guest_addr, snapshot)) {
        std::fprintf(stderr,
                     "gpu_replay: exact output readback unavailable op=%zu draw=%llu slot=%u "
                     "addr=%016llx extent=%ux%u format=%u/%u\n",
                     prosper::tools::raw(target.operation_index), static_cast<unsigned long long>(target.draw_index),
                     target.slot, static_cast<unsigned long long>(target.guest_addr), target.width,
                     target.height, target.format,
                     static_cast<unsigned>(requested_backend_format));
        return false;
    }
    const VkFormat readback_format =
        prosper::frontend::live_target_pixel_format_vk(snapshot.format);
    if (snapshot.width != target.width || snapshot.height != target.height ||
        readback_format != requested_backend_format) {
        std::fprintf(stderr,
                     "gpu_replay: exact output readback identity mismatch op=%zu draw=%llu "
                     "slot=%u addr=%016llx requested=%ux%u/%u/%u actual=%ux%u/%u\n",
                     prosper::tools::raw(target.operation_index), static_cast<unsigned long long>(target.draw_index),
                     target.slot, static_cast<unsigned long long>(target.guest_addr), target.width,
                     target.height, target.format,
                     static_cast<unsigned>(requested_backend_format), snapshot.width,
                     snapshot.height, static_cast<unsigned>(readback_format));
        return false;
    }
    // Native-typed values for a SMALL target, printed BEFORE the RGBA8 conversion below and
    // independently of whether that conversion exists for this format (#3765). The conversion
    // clamps to 0..1 and scales to 0..255, which is right for anything you look at and wrong for
    // anything you need the number of -- an exposure of 10 and one of 100 both arrive as 255.
    // Sonic Frontiers' tonemap reads its exposure from a 2x1 R32_SFLOAT target (#2790), and no
    // image of that answers the question it is read to answer.
    if (snapshot.pixels &&
        static_cast<uint64_t>(target.width) * target.height <= kNativeTexelReportLimit)
        std::fputs(prosper::gpu::replay_tool::format_native_texels(
                       snapshot.format, snapshot.pixels->data(), snapshot.pixels->size(),
                       snapshot.width, snapshot.height, kNativeTexelReportLimit).c_str(),
                   stderr);
    if (snapshot.pixels && !g_native_texel_points.empty())
        std::fputs(prosper::gpu::replay_tool::format_native_texels_at(
                       snapshot.format, snapshot.pixels->data(), snapshot.pixels->size(),
                       snapshot.width, snapshot.height, g_native_texel_points).c_str(),
                   stderr);
    if (snapshot.pixels)
        std::fputs(prosper::gpu::replay_tool::format_nonfinite_texels(
                       snapshot.format, snapshot.pixels->data(), snapshot.pixels->size(),
                       snapshot.width, snapshot.height, kNonfiniteTexelsListed)
                       .c_str(),
                   stderr);
    pixels = inspect_live_target(snapshot);
    const uint64_t expected_bytes =
        static_cast<uint64_t>(target.width) * target.height * 4u;
    if (expected_bytes > SIZE_MAX || pixels.size() != static_cast<size_t>(expected_bytes)) {
        std::fprintf(stderr,
                     "gpu_replay: exact output conversion unavailable op=%zu addr=%016llx "
                     "expected=%llu actual=%zu\n",
                     prosper::tools::raw(target.operation_index), static_cast<unsigned long long>(target.guest_addr),
                     static_cast<unsigned long long>(expected_bytes), pixels.size());
        return false;
    }
    char submit_tag[64] = {};
    if (bundle_submit != UINT64_MAX)
        std::snprintf(submit_tag, sizeof submit_tag, " submit=%llu",
                      static_cast<unsigned long long>(bundle_submit));
    std::fprintf(stderr,
                 "[gpureplay] exact output%s op=%zu draw=%llu slot=%u addr=%016llx "
                 "extent=%ux%u format=%u/%u bytes=%zu hash=%016llx\n",
                 submit_tag, prosper::tools::raw(target.operation_index),
                 static_cast<unsigned long long>(target.draw_index),
                 target.slot, static_cast<unsigned long long>(target.guest_addr), target.width,
                 target.height, target.format, static_cast<unsigned>(requested_backend_format),
                 pixels.size(),
                 static_cast<unsigned long long>(prosper::gpu::gpu_capture_hash(pixels)));
    return true;
}

struct PostComputeDumpRequest {
    size_t compute_index = SIZE_MAX;
    uint64_t dispatch_index = UINT64_MAX;
    uint32_t binding = UINT32_MAX;
    size_t operation_index = SIZE_MAX;
    size_t prefix_compute_executions = 0;
    size_t prefix_compute_failures = 0;
    size_t execution_count = 0;
    bool execution_succeeded = false;
    prosper::tools::PostComputeResourceSnapshot captured_seed;
    prosper::tools::PostComputeResourceSnapshot selected_before;
    prosper::tools::PostComputeResourceSnapshot after;
    std::string error;
};

std::vector<uint8_t> execute_frame(const prosper::gpu::GpuReplayFrame& replay,
                                   bool draws_only = false,
                                   size_t operation_limit = SIZE_MAX,
                                   PostComputeDumpRequest* post_compute_dump = nullptr) {
    std::vector<prosper::gpu::SubmitOperation> operations;
    std::vector<prosper::gpu::ReplayDmaCopy> dma_copies;
    const size_t count = std::min(operation_limit, replay.operations.size());
    for (size_t i = 0; i < count; ++i) {
        const auto& operation = replay.operations[i];
        if (!operation.realized) continue;
        size_t source_index = static_cast<size_t>(operation.source_index);
        if (operation.kind == prosper::gpu::SubmitOperationKind::DmaCopy) {
            if (source_index >= replay.dma_copies.size()) continue;
            source_index = dma_copies.size();
            dma_copies.push_back(replay.dma_copies[operation.source_index]);
        }
        operations.push_back({operation.kind, source_index, operation.command_order});
    }
    if (draws_only || replay.operations.empty())
        return prosper::gpu::render_submit_items(
            replay.items, replay.metadata.width, replay.metadata.height);
    if (operations.empty()) return {};
    auto result = prosper::gpu::execute_ordered_items(
        operations, replay.items, replay.computes, dma_copies,
        [](const auto& items, uint32_t width, uint32_t height) {
            return prosper::gpu::render_submit_items(items, width, height);
        },
        [&](const auto& items) {
            if (post_compute_dump)
                post_compute_dump->prefix_compute_executions += items.size();
            const bool selected = post_compute_dump && items.size() == 1 &&
                items.front().dispatch_index == post_compute_dump->dispatch_index;
            if (selected) {
                ++post_compute_dump->execution_count;
                if (!prosper::tools::snapshot_post_compute_resource(
                        items.front().resources.get(), post_compute_dump->binding,
                        post_compute_dump->selected_before, post_compute_dump->error)) {
                    post_compute_dump->execution_succeeded = false;
                    ++post_compute_dump->prefix_compute_failures;
                    return false;
                }
            }
            const bool ok = prosper::gpu::execute_compute_items(items);
            if (post_compute_dump && !ok)
                post_compute_dump->prefix_compute_failures += items.size();
            if (selected) {
                post_compute_dump->execution_succeeded = ok;
                if (ok && !prosper::tools::snapshot_post_compute_resource(
                              items.front().resources.get(), post_compute_dump->binding,
                              post_compute_dump->after, post_compute_dump->error))
                    post_compute_dump->execution_succeeded = false;
            }
            return ok;
        },
        replay.metadata.width, replay.metadata.height);
    return result.frame.bytes();
}

const char* class_name(prosper::gpu::ResourceClass c);

// Map a graph operation index to the compute program it runs, so producer/consumer questions can be
// answered without guessing. The graph identifies operations by INDEX only; asking "which shader is
// writer 1453" previously meant correlating by hand against a separate inspect dump, and getting it
// wrong is the adjacency-attribution mistake #2481 records twice.
//
// `command_order` is the join key rather than `source_index`: both the node and the captured compute
// carry it, it is a single global ordering, and it does not depend on the two containers agreeing on
// what their own indices mean. Draws resolve to 0 and print as `-`.
std::unordered_map<uint32_t, uint64_t> graph_operation_programs(
        const prosper::gpu::GpuReplayFrame& replay,
        const prosper::gpu::GpuDependencyGraph& graph) {
    std::unordered_map<uint64_t, uint64_t> program_by_order;
    for (const auto& compute : replay.computes)
        program_by_order.emplace(compute.command_order, compute.code_addr);
    std::unordered_map<uint32_t, uint64_t> program_by_operation;
    for (const auto& node : graph.nodes) {
        const auto it = program_by_order.find(node.command_order);
        if (it != program_by_order.end()) program_by_operation.emplace(node.operation_index, it->second);
    }
    return program_by_operation;
}

void print_graph(const prosper::gpu::GpuDependencyGraph& graph,
                 const prosper::gpu::GpuReplayFrame& replay) {
    const auto programs = graph_operation_programs(replay, graph);
    const auto program_of = [&](uint32_t operation) -> std::string {
        const auto it = programs.find(operation);
        if (it == programs.end()) return "-";
        char buf[32];
        std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(it->second));
        return buf;
    };
    std::printf("dependency-graph operations=%zu edges=%zu external-leaves=%zu programs-resolved=%zu\n",
                graph.nodes.size(), graph.edges.size(), graph.external_leaves.size(), programs.size());
    for (const auto& node : graph.nodes)
        if (!node.realized)
            std::printf("missing operation=%u kind=%s source=%llu order=%llu\n",
                        node.operation_index,
                        operation_kind_name(node.kind),
                        static_cast<unsigned long long>(node.source_index),
                        static_cast<unsigned long long>(node.command_order));
    for (const auto& edge : graph.edges)
        std::printf("edge producer=%u producer-program=%s consumer=%u consumer-program=%s "
                    "stage=%s binding=%u addr=%016llx bytes=%llu dims=%ux%u\n",
                    edge.producer_operation, program_of(edge.producer_operation).c_str(),
                    edge.consumer_operation, program_of(edge.consumer_operation).c_str(),
                    edge.access.stage.c_str(),
                    edge.access.binding, static_cast<unsigned long long>(edge.access.addr),
                    static_cast<unsigned long long>(edge.access.size), edge.access.width, edge.access.height);
    for (const auto& leaf : graph.external_leaves)
        std::printf("external consumers=%zu first=%u first-program=%s future-writer=%lld "
                    "writer-program=%s stage=%s binding=%u class=%s "
                    "addr=%016llx bytes=%llu dims=%ux%u\n",
                    leaf.consumer_operations.size(), leaf.consumer_operations.front(),
                    program_of(leaf.consumer_operations.front()).c_str(),
                    leaf.first_future_writer == UINT32_MAX ? -1ll : static_cast<long long>(leaf.first_future_writer),
                    leaf.first_future_writer == UINT32_MAX ? "-" : program_of(leaf.first_future_writer).c_str(),
                    leaf.access.stage.c_str(), leaf.access.binding,
                    class_name(leaf.access.resource_class),
                    static_cast<unsigned long long>(leaf.access.addr),
                    static_cast<unsigned long long>(leaf.access.size), leaf.access.width, leaf.access.height);
}

bool write_graph_json(const std::string& path, const prosper::gpu::GpuDependencyGraph& graph) {
    FILE* file = std::fopen(path.c_str(), "wb");
    if (!file) return false;
    std::fprintf(file, "{\n  \"operation_count\": %zu,\n  \"nodes\": [\n", graph.nodes.size());
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        const auto& node = graph.nodes[i];
        std::fprintf(file, "    {\"operation\":%u,\"kind\":\"%s\",\"source\":%llu,"
                           "\"order\":%llu,\"realized\":%s}%s\n",
                     node.operation_index,
                     operation_kind_name(node.kind),
                     static_cast<unsigned long long>(node.source_index),
                     static_cast<unsigned long long>(node.command_order),
                     node.realized ? "true" : "false", i + 1 == graph.nodes.size() ? "" : ",");
    }
    std::fprintf(file, "  ],\n  \"edges\": [\n");
    for (size_t i = 0; i < graph.edges.size(); ++i) {
        const auto& edge = graph.edges[i];
        std::fprintf(file, "    {\"producer\":%u,\"consumer\":%u,\"stage\":\"%s\","
                           "\"binding\":%u,\"addr\":%llu,\"bytes\":%llu,\"width\":%u,\"height\":%u}%s\n",
                     edge.producer_operation, edge.consumer_operation, edge.access.stage.c_str(),
                     edge.access.binding, static_cast<unsigned long long>(edge.access.addr),
                     static_cast<unsigned long long>(edge.access.size), edge.access.width,
                     edge.access.height, i + 1 == graph.edges.size() ? "" : ",");
    }
    std::fprintf(file, "  ],\n  \"external_leaves\": [\n");
    for (size_t i = 0; i < graph.external_leaves.size(); ++i) {
        const auto& leaf = graph.external_leaves[i];
        std::fprintf(file, "    {\"consumers\":[");
        for (size_t c = 0; c < leaf.consumer_operations.size(); ++c)
            std::fprintf(file, "%s%u", c ? "," : "", leaf.consumer_operations[c]);
        if (leaf.first_future_writer == UINT32_MAX) std::fprintf(file, "],\"future_writer\":null");
        else std::fprintf(file, "],\"future_writer\":%u", leaf.first_future_writer);
        std::fprintf(file, ",\"stage\":\"%s\",\"binding\":%u,"
                           "\"class\":\"%s\",\"addr\":%llu,\"bytes\":%llu,"
                           "\"width\":%u,\"height\":%u}%s\n",
                     leaf.access.stage.c_str(), leaf.access.binding,
                     class_name(leaf.access.resource_class),
                     static_cast<unsigned long long>(leaf.access.addr),
                     static_cast<unsigned long long>(leaf.access.size), leaf.access.width,
                     leaf.access.height, i + 1 == graph.external_leaves.size() ? "" : ",");
    }
    std::fprintf(file, "  ]\n}\n");
    return std::fclose(file) == 0;
}

const char* class_name(prosper::gpu::ResourceClass c) {
    using RC = prosper::gpu::ResourceClass;
    switch (c) {
    case RC::ConstantBuffer: return "CB"; case RC::VertexBuffer: return "VB";
    case RC::Texture: return "TEX"; case RC::Sampler: return "SAMP"; case RC::StorageImage: return "STORAGE";
    }
    return "?";
}

// Dispatch-entry user SGPR VALUES. A dispatch-constant entry SGPR decides scalar control flow, so
// these decide which intervals of a kernel can execute at all -- and the capture has always carried
// them while --inspect-only printed only the count.
//
// `realized` distinguishes the two populations, and the distinction is load-bearing: the failed set
// is selected on the very failure under investigation, so a statistic over it is near-tautological
// (a healthy dispatch cannot appear in it). Only the two together support a claim about a program.
// Each line repeats program= so a stanza is greppable on its own -- attributing these by adjacency
// to the nearest program= header five lines up is a mistake that has already been made once here.
void print_user_sgprs(uint64_t program_addr, const char* realized,
                      const std::vector<uint32_t>& user_sgprs) {
    for (size_t i = 0; i < user_sgprs.size(); ++i) {
        if (i % 8 == 0)
            std::printf("    user-sgpr program=%016llx %s [%2zu..]",
                        static_cast<unsigned long long>(program_addr), realized, i);
        std::printf(" %08x", user_sgprs[i]);
        if (i % 8 == 7 || i + 1 == user_sgprs.size())
            std::printf("\n");
    }
}

struct CapturedBytes {
    size_t nonzero = 0;
    uint64_t hash = 0;
};

// The draws of a frame bind the same few large images hundreds of times, and the capture keeps one
// copy of each: every copy is counted and hashed once, not once per binding.
CapturedBytes captured_bytes(const uint8_t* data, uint64_t size) {
    if (!data) return {};
    static std::map<std::pair<const uint8_t*, uint64_t>, CapturedBytes> known;
    const auto [entry, fresh] = known.try_emplace({data, size});
    if (fresh) {
        const auto bytes = static_cast<size_t>(size);
        entry->second.nonzero =
            bytes - static_cast<size_t>(std::count(data, data + bytes, uint8_t{0}));
        entry->second.hash = prosper::gpu::gpu_capture_hash(data, bytes);
    }
    return entry->second;
}

void inspect_table(const char* stage, const prosper::gpu::ShaderResourceTable* table,
                   const std::vector<prosper::gpu::GpuCaptureRttSeed>& seeds) {
    if (!table) { std::printf("  %s: none\n", stage); return; }
    for (const auto& r : table->resources) {
        const auto [nz, hash] = captured_bytes(r.host_data, r.host_data_size);
        uint32_t first = 0;
        if (r.host_data && r.host_data_size >= 4) std::memcpy(&first, r.host_data, 4);
        size_t metadata_nz = 0, metadata_unique = 0;
        size_t metadata_histogram[256] = {};
        uint32_t metadata_first = 0;
        if (r.dcc_metadata_host_data) {
            for (uint64_t i = 0; i < r.dcc_metadata_host_data_size; ++i) {
                const uint8_t value = r.dcc_metadata_host_data[i];
                metadata_nz += value != 0;
                metadata_histogram[value]++;
            }
            for (size_t count : metadata_histogram) metadata_unique += count != 0;
            if (r.dcc_metadata_host_data_size >= 4)
                std::memcpy(&metadata_first, r.dcc_metadata_host_data, 4);
        }
        const uint64_t metadata_hash = r.dcc_metadata_host_data
            ? prosper::gpu::gpu_capture_hash(r.dcc_metadata_host_data,
                                             static_cast<size_t>(r.dcc_metadata_host_data_size))
            : 0;
        const bool temporal_seed = std::any_of(seeds.begin(), seeds.end(), [&](const auto& seed) {
            return seed.guest_addr == r.gpu_addr;
        });
        std::printf("  %s %-7s b=%u addr=%016llx declared=%u footprint=%llu captured=%llu "
                    "nz=%zu hash=%016llx first=%08x "
                    "fmt=%u nc=%u stride=%u %ux%ux%u dim=%u srgb=%u tile=%u row-pitch=%u layer=%u+%u "
                    "mip-levels=%u in-tail=%u tail-off=%u tail-bytes=%u tail-xy=%u,%u "
                    "addr=%u%u%u swz=%u%u%u%u filt=%u/%u/%u "
                    "dcc=%u meta=%016llx meta-bytes=%llu/%llu meta-nz=%zu meta-unique=%zu "
                    "meta-first=%08x meta-hash=%016llx "
                    "blocks=%u/%u flags=%u%u%u%u "
                    "srt=%08x sgpr=%08x pc=%08x mode=%u%s\n",
                    stage, class_name(r.cls), r.binding, static_cast<unsigned long long>(r.gpu_addr),
                    r.size,
                    static_cast<unsigned long long>(prosper::gpu::gpu_capture_resource_footprint(r)),
                    static_cast<unsigned long long>(r.host_data_size), nz,
                    static_cast<unsigned long long>(hash), first,
                    static_cast<unsigned>(r.format), r.num_components, r.stride,
                    r.width, r.height, r.depth, r.img_dim, static_cast<unsigned>(r.srgb),
                    r.tile_mode, r.linear_row_pitch_bytes,
                    r.layer_stride_bytes, r.layer_mip_offset_bytes,
                    // A packed mip tail resolves the level's origin INSIDE a shared block, so a
                    // level's real texels are at tail-xy, not (0,0). #1578 was a wrong element
                    // origin here that no capsule report could show, because these never printed.
                    r.declared_mip_levels, static_cast<unsigned>(r.in_mip_tail),
                    r.mip_tail_offset, r.mip_tail_bytes, r.mip_tail_x, r.mip_tail_y,
                    r.addr_uvw[0], r.addr_uvw[1], r.addr_uvw[2],
                    r.swizzle[0], r.swizzle[1], r.swizzle[2], r.swizzle[3],
                    r.mag_filter, r.min_filter, r.mip_filter,
                    r.compression_enabled, static_cast<unsigned long long>(r.metadata_addr),
                    static_cast<unsigned long long>(r.dcc_metadata_host_data_size),
                    static_cast<unsigned long long>(r.dcc_metadata_size), metadata_nz,
                    metadata_unique, metadata_first,
                    static_cast<unsigned long long>(metadata_hash),
                    r.max_uncompressed_block_size, r.max_compressed_block_size,
                    r.meta_pipe_aligned, r.write_compress_enabled,
                    r.alpha_is_on_msb, r.color_transform,
                    r.srt_offset, r.sgpr_base, r.fetch_pc,
                    static_cast<unsigned>(r.fetch_index_mode),
                    temporal_seed ? " temporal-RTT-seed" : "");
        if (r.host_data && r.host_data_size >= 16 &&
            (r.cls == prosper::gpu::ResourceClass::ConstantBuffer ||
             r.cls == prosper::gpu::ResourceClass::VertexBuffer)) {
            uint32_t u[4]; float f[4]; std::memcpy(u, r.host_data, sizeof(u)); std::memcpy(f, u, sizeof(f));
            std::printf("    first4 u32=%08x,%08x,%08x,%08x f32=%g,%g,%g,%g\n",
                        u[0], u[1], u[2], u[3], f[0], f[1], f[2], f[3]);
        }
    }
}

bool capture_metadata_only(const prosper::gpu::GpuCaptureMetadata& metadata) {
    return std::any_of(
        metadata.renderer_env.begin(), metadata.renderer_env.end(), [](const auto& entry) {
            return entry.first == "PROSPER_GPU_CAPTURE_METADATA_ONLY" && !entry.second.empty() &&
                   entry.second != "0" && entry.second != "off";
        });
}

void print_frame_summary(const prosper::gpu::GpuReplayFrame& replay, size_t shader_count,
                         bool metadata_only) {
    const auto& m = replay.metadata;
    std::fprintf(
        stderr,
        "[gpureplay] rev=%s title=%s submit=%llu %ux%u draws=%zu computes=%zu "
        "operations=%zu shaders=%zu failed=%zu raw-shaders=%zu blobs=%zu "
        "RTT-seeds=%zu DS-seeds=%zu oracle=%s resource-data=%s\n",
        m.revision.c_str(), m.title_id.c_str(), static_cast<unsigned long long>(m.submit_index),
        m.width, m.height, replay.items.size(), replay.computes.size(), replay.operations.size(),
        shader_count, replay.failure_diagnostics.size(), replay.raw_shader_versions.size(),
        replay.blobs.size(), replay.rtt_seeds.size(), replay.ds_seeds.size(),
        replay.expected_output_valid ? "yes" : "no", metadata_only ? "omitted" : "present");
    // #3807: placeholders are part of the frame, not gaps; say how many so a reader does not go
    // looking for bytes that never existed.
    size_t unmapped_sources = 0;
    for (const auto& item : replay.items)
        for (const auto* table : {item.vrt.get(), item.prt.get()})
            if (table)
                for (const auto& resource : table->resources)
                    unmapped_sources += resource.replay_source_unavailable ? 1u : 0u;
    if (unmapped_sources)
        std::fprintf(stderr,
                     "[gpureplay] %zu draw binding(s) had no mapped source live; replay binds the "
                     "same all-zero fallback (capture v74 placeholders, #3807)\n",
                     unmapped_sources);
    const auto reads_by_address = [](const auto& table) {
        return table && std::ranges::any_of(table->resources, [](const auto& resource) {
                   return resource.table_selector_mode ==
                          prosper::gpu::BufferTableSelectorMode::GuestAddress;
               });
    };
    const auto by_address =
        std::ranges::count_if(replay.items,
                              [&](const auto& item) {
                                  return reads_by_address(item.vrt) || reads_by_address(item.prt);
                              }) +
        std::ranges::count_if(replay.computes,
                              [&](const auto& item) { return reads_by_address(item.resources); });
    if (by_address)
        std::fprintf(
            stderr,
            "[gpureplay] %td operation(s) read guest memory by address. A capture does not "
            "hold that memory: THEIR RESULTS DIFFER from what the game saw\n",
            by_address);
    const auto history_lower_bound =
        std::find_if(m.renderer_env.begin(), m.renderer_env.end(), [](const auto& entry) {
            return entry.first == "PROSPER_CAPTURE_HISTORY_LOWER_BOUND_SUBMIT";
        });
    if (history_lower_bound != m.renderer_env.end())
        std::fprintf(stderr,
                     "[gpureplay] producer history is phase-bounded at submit=%s; "
                     "unseeded earlier temporal provenance is unknown\n",
                     history_lower_bound->second.c_str());
    const auto save0 =
        std::find_if(m.renderer_env.begin(), m.renderer_env.end(), [](const auto& entry) {
            return entry.first == prosper::gpu::kGpuCaptureSave0Env;
        });
    if (save0 != m.renderer_env.end() || !m.savedata_dir.empty())
        std::fprintf(stderr,
                     "[gpureplay] capture save roots (saves sit in a per-title <root>/"
                     "<TITLE_ID>/ subdirectory, #2734): save0=%s savedata-memory=%s\n",
                     save0 == m.renderer_env.end() ? "unknown" : save0->second.c_str(),
                     m.savedata_dir.empty() ? "unknown" : m.savedata_dir.c_str());
}

void inspect_frame(const prosper::gpu::GpuReplayFrame& replay, uint32_t format_version) {
    auto print_volume_views = [](const auto& bindings,
                                 const prosper::gpu::ResolvedPipelineState* pipeline) {
        for (uint32_t slot = 0; slot < bindings.size(); ++slot) {
            const auto& target = bindings[slot];
            if (!target.selected_mip_depth) continue;
            // The bounded range is physical image coverage, not proof that a guest producer
            // actually exported every layer. A slot may also retain a programmed view while its
            // write mask is zero; print its base and mask so sticky state cannot be mistaken for
            // a second active output.
            std::printf("  target-volume slot=%u mip-depth=%u raw-start=%u raw-max=%u "
                        "bounded-start=%u bounded-count=%u base=%016llx mask=",
                        slot, target.selected_mip_depth, target.first_slice,
                        target.programmed_slice_max, target.first_slice, target.slice_count,
                        static_cast<unsigned long long>(target.base));
            if (pipeline)
                std::printf("%x\n", pipeline->color_targets[slot].write_mask);
            else
                std::printf("?\n");
        }
    };
    for (const auto& provenance : replay.resource_provenance) {
        const auto& realization = replay.blobs[provenance.realization_blob_index];
        const auto& post = replay.blobs[provenance.post_blob_index];
        const uint64_t realization_read = std::min<uint64_t>(
            provenance.requested_bytes, realization.bytes_read);
        const uint64_t post_read = post.bytes_read > provenance.post_blob_offset
            ? std::min<uint64_t>(provenance.requested_bytes,
                                 post.bytes_read - provenance.post_blob_offset)
            : 0;
        const char* verdict = realization_read != provenance.requested_bytes ||
                              post_read != provenance.requested_bytes
            ? "short-read"
            : provenance.realization_content_hash == provenance.post_content_hash
                ? "full-equal" : "full-changed";
        std::printf(
            "resource-provenance draw=%llu stage=%s binding=%u class=%s addr=%016llx "
            "bytes=%llu realization-read=%llu hash=%016llx post-read=%llu hash=%016llx "
            "srt=%08x sgpr=%08x verdict=%s\n",
            static_cast<unsigned long long>(provenance.draw_index),
            provenance.stage == prosper::gpu::ShaderProgramStage::Vertex ? "vs" : "ps",
            provenance.binding, class_name(provenance.resource_class),
            static_cast<unsigned long long>(provenance.guest_addr),
            static_cast<unsigned long long>(provenance.requested_bytes),
            static_cast<unsigned long long>(realization_read),
            static_cast<unsigned long long>(provenance.realization_content_hash),
            static_cast<unsigned long long>(post_read),
            static_cast<unsigned long long>(provenance.post_content_hash),
            provenance.srt_offset, provenance.sgpr_base, verdict);

        const prosper::gpu::ShaderResource* normalized = nullptr;
        bool ambiguous = false;
        for (const auto& draw : replay.items) {
            if (draw.draw_index != provenance.draw_index) continue;
            const auto& table = provenance.stage == prosper::gpu::ShaderProgramStage::Vertex
                ? draw.vrt : draw.prt;
            if (!table) continue;
            for (const auto& resource : table->resources) {
                if (resource.binding != provenance.binding) continue;
                if (normalized) { ambiguous = true; break; }
                normalized = &resource;
            }
            if (ambiguous) break;
        }
        const auto input_verdict = normalized && !ambiguous
            ? prosper::gpu::gpu_capture_resource_input_verdict(provenance, *normalized)
            : prosper::gpu::GpuCaptureResourceInputVerdict::Mismatch;
        if (input_verdict == prosper::gpu::GpuCaptureResourceInputVerdict::Unavailable &&
            provenance.input_mode ==
                prosper::gpu::GpuCaptureResourceInputMode::Unavailable) {
            std::printf(
                "resource-input draw=%llu stage=%s binding=%u raw-identity=unavailable reason=%s\n",
                static_cast<unsigned long long>(provenance.draw_index),
                provenance.stage == prosper::gpu::ShaderProgramStage::Vertex ? "vs" : "ps",
                provenance.binding,
                prosper::gpu::gpu_capture_resource_input_unavailable_reason_name(
                    provenance.input_unavailable_reason));
        } else {
            const char* input_name =
                input_verdict == prosper::gpu::GpuCaptureResourceInputVerdict::FullMatch
                    ? "full-match"
                    : input_verdict == prosper::gpu::GpuCaptureResourceInputVerdict::Unavailable
                        ? "unavailable" : "mismatch";
            std::printf(
                "resource-input draw=%llu stage=%s binding=%u raw-identity=%s%s%s sh-reg=%08x "
                "dwords=%08x,%08x,%08x,%08x writes=",
                static_cast<unsigned long long>(provenance.draw_index),
                provenance.stage == prosper::gpu::ShaderProgramStage::Vertex ? "vs" : "ps",
                provenance.binding, input_name,
                input_verdict == prosper::gpu::GpuCaptureResourceInputVerdict::Unavailable
                    ? " reason=" : "",
                input_verdict == prosper::gpu::GpuCaptureResourceInputVerdict::Unavailable
                    ? prosper::gpu::gpu_capture_resource_input_unavailable_reason_name(
                          provenance.input_unavailable_reason)
                    : "",
                provenance.input_sh_register_base,
                provenance.input_dwords[0], provenance.input_dwords[1],
                provenance.input_dwords[2], provenance.input_dwords[3]);
            for (size_t i = 0; i < provenance.input_last_writes.size(); ++i) {
                const uint64_t write = provenance.input_last_writes[i];
                const uint64_t source = provenance.input_write_sources[i];
                std::printf("%s%c%llu/q%u,f%llu,j%u", i ? "," : "",
                            (write & prosper::gpu::GpuState::kProvIndirect) ? 'i' : 'd',
                            static_cast<unsigned long long>(
                                write & ~prosper::gpu::GpuState::kProvIndirect),
                            static_cast<unsigned>(source & 0xffu),
                            static_cast<unsigned long long>(source >> 16u),
                            static_cast<unsigned>((source >> 8u) & 0xffu));
            }
            std::printf("\n");
        }
    }
    for (const auto& seed : replay.rtt_seeds) {
        const uint64_t hash = prosper::gpu::gpu_capture_hash(seed.rgba);
        const char* format = prosper::gpu::replay_tool::rtt_seed_format_name(seed.format);
        std::printf("rtt-seed addr=%016llx extent=%ux%u format=%s bytes=%zu hash=%016llx\n",
                    static_cast<unsigned long long>(seed.guest_addr), seed.width, seed.height,
                    format, seed.rgba.size(), static_cast<unsigned long long>(hash));
    }
    for (const auto& seed : replay.ds_seeds) {
        const uint64_t depth_hash = prosper::gpu::gpu_capture_hash(seed.depth);
        const uint64_t stencil_hash = prosper::gpu::gpu_capture_hash(seed.stencil);
        float depth_min = INFINITY, depth_max = -INFINITY, depth_first = 0.0f;
        size_t depth_finite = 0, depth_nonfinite = 0, depth_first_count = 0;
        uint32_t depth_first_bits = 0;
        if (seed.depth.size() >= sizeof(float))
            std::memcpy(&depth_first_bits, seed.depth.data(), sizeof(depth_first_bits));
        std::memcpy(&depth_first, &depth_first_bits, sizeof(depth_first));
        for (size_t offset = 0; offset + sizeof(float) <= seed.depth.size();
             offset += sizeof(float)) {
            uint32_t bits = 0;
            float value = 0.0f;
            std::memcpy(&bits, seed.depth.data() + offset, sizeof(bits));
            std::memcpy(&value, &bits, sizeof(value));
            depth_first_count += bits == depth_first_bits;
            if (std::isfinite(value)) {
                depth_min = std::min(depth_min, value);
                depth_max = std::max(depth_max, value);
                ++depth_finite;
            } else {
                ++depth_nonfinite;
            }
        }
        std::printf("ds-seed base-z=%016llx/%016llx base-s=%016llx/%016llx htile=%016llx "
                    "extent=%ux%u format=%s valid=%d/%d depth=%zu/%016llx stencil=%zu/%016llx "
                    "depth-stats first=%g/0x%08x same=%zu finite=%zu nonfinite=%zu range=[%g,%g]\n",
                    static_cast<unsigned long long>(seed.depth_read_base),
                    static_cast<unsigned long long>(seed.depth_write_base),
                    static_cast<unsigned long long>(seed.stencil_read_base),
                    static_cast<unsigned long long>(seed.stencil_write_base),
                    static_cast<unsigned long long>(seed.htile_data_base), seed.width, seed.height,
                    seed.format == prosper::gpu::GpuCaptureDsFormat::D32FloatS8 ? "D32S8" : "D32",
                    seed.depth_valid, seed.stencil_valid, seed.depth.size(),
                    static_cast<unsigned long long>(depth_hash), seed.stencil.size(),
                    static_cast<unsigned long long>(stencil_hash), depth_first, depth_first_bits,
                    depth_first_count, depth_finite, depth_nonfinite,
                    depth_finite ? depth_min : 0.0f, depth_finite ? depth_max : 0.0f);
    }
    for (size_t i = 0; i < replay.items.size(); ++i) {
        const auto& d = replay.items[i];
        const auto vs = prosper::tools::recompiled_shader_view(d, true);
        const auto fs = prosper::tools::recompiled_shader_view(d, false);
        // #1256: raw-vs-realized draw-count check. The capture retains the raw DrawIndexAuto/DrawIndex
        // index_count (raw_draw_count) decoded from the guest; for a non-indexed draw the realized
        // vertex_count MUST equal it, and for an indexed draw the fetched index count must equal it.
        // A divergence is a decode/realization bug (e.g. GTA #1163's shared-pool vertex-count inflation),
        // visible here offline without a live boot. raw_draw_count==0 && !raw_indexed = pre-v23 capture.
        char rawtag[80];
        if (d.raw_draw_count == 0 && !d.raw_indexed) {
            std::snprintf(rawtag, sizeof rawtag, " raw=?");
        } else if (d.raw_indexed) {
            std::snprintf(rawtag, sizeof rawtag, " raw=%u(idx)%s", d.raw_draw_count,
                          d.indices.size() == d.raw_draw_count ? "" : " [INDEX-COUNT-MISMATCH]");
        } else {
            // A PS5 RectList draw legitimately realizes ONE extra procedural vertex (3 -> 4, the
            // rectangle's synthesized fourth corner; see realize_draw_item's rect_list expansion), so
            // vertex_count == raw+1 is benign and must not flag. After #1163 that +1 is the only correct
            // realized>raw case; any larger excess is a real over-draw (the #1163 pool inflation was ~170x).
            // Rectangles whose corner the geometry stage adds are drawn whole, three vertices each.
            const bool whole_rects = !d.gs.empty() && d.ps.topology == 3u;
            std::snprintf(rawtag, sizeof rawtag, " raw=%u%s", d.raw_draw_count,
                          d.vertex_count > d.raw_draw_count + 1 ? " [INFLATED]"
                          : d.vertex_count <
                                  (whole_rects ? d.raw_draw_count / 3u * 3u : d.raw_draw_count)
                              ? " [DIVERGENT]"
                              : "");
        }
        std::printf("draw[%llu] item=%zu target=%016llx extent=%ux%u fmt=%u cwm=%x "
                    "target1=%016llx extent1=%ux%u fmt1=%u cwm1=%x vcount=%u indices=%zu voffset=%d modifier=%016llx topo=%u%s "
                    "depth=%d/%d/%u stencil=%d blend=%d raster=%u/%u/%u bias=%u/%g/%g/%g "
                    "viewport=%d %.1f,%.1f %.1fx%.1f zrange=%.9g..%.9g "
                    "scissor=%d [%d,%d)-[%d,%d) export=%08x downconvert=%08x "
                    "vs=%zu/%016llx/%s fs=%zu/%016llx/%s\n",
                    static_cast<unsigned long long>(d.draw_index), i,
                    static_cast<unsigned long long>(d.color0_base), d.color0_width, d.color0_height,
                    d.ps.color0_format, d.ps.color_write_mask,
                    static_cast<unsigned long long>(d.color1_base), d.color1_width, d.color1_height,
                    d.ps.color1_format, d.ps.color1_write_mask, d.vertex_count,
                    d.indices.size(),
                    d.vertex_offset, static_cast<unsigned long long>(d.raw_draw_modifier),
                    d.ps.topology, rawtag, d.ps.depth_test_enable,
                    d.ps.depth_write_enable, d.ps.depth_compare_op, d.ps.stencil_enable, d.ps.blend_enable,
                    d.ps.cull_mode, d.ps.front_face, d.ps.polygon_mode,
                    d.ps.depth_bias_enable, d.ps.depth_bias_constant, d.ps.depth_bias_slope,
                    d.ps.depth_bias_clamp,
                    d.ps.has_viewport, d.ps.viewport_x, d.ps.viewport_y, d.ps.viewport_w, d.ps.viewport_h,
                    d.ps.min_depth, d.ps.max_depth,
                    d.ps.has_scissor, d.ps.scissor_left, d.ps.scissor_top,
                    d.ps.scissor_right, d.ps.scissor_bottom,
                    d.ps.spi_shader_col_format, d.ps.sx_ps_downconvert,
                    vs.words->size(), static_cast<unsigned long long>(prosper::gpu::gpu_capture_hash(
                        reinterpret_cast<const uint8_t*>(vs.words->data()), vs.words->size() * 4)),
                    vs.shared ? "shared" : "owned",
                    fs.words->size(), static_cast<unsigned long long>(prosper::gpu::gpu_capture_hash(
                        reinterpret_cast<const uint8_t*>(fs.words->data()), fs.words->size() * 4)),
                    fs.shared ? "shared" : "owned");
        print_volume_views(d.color_targets, &d.ps);
        // Blend detail: UI compositing correctness hangs on the exact color AND alpha factor
        // programming (a separate-alpha UI backdrop writes a different alpha than its color
        // factors imply — #320's dialogue overlay), so make the full equation inspectable.
        std::printf("  blend color=%u,%u op=%u alpha=%u,%u aop=%u logic=%d/%u\n",
                    d.ps.src_color_blend_factor, d.ps.dst_color_blend_factor, d.ps.color_blend_op,
                    d.ps.src_alpha_blend_factor, d.ps.dst_alpha_blend_factor, d.ps.alpha_blend_op,
                    d.ps.logic_op_enable, d.ps.logic_op);
        // Per-draw diagnostic lines are ordered: color fixed-function state first (blend above, then
        // the raw color-state registers that decide the write masks on the draw line), then pixel
        // shader input linkage. Keep new lines grouped with the concern they explain.
        //
        // #1459: why this draw's color write mask is what it is. An absent target/shader mask means
        // write-all, so `present:value` is reported rather than the value alone — a zero mask from a
        // PRESENT zero register and one from MODE=DISABLE demand completely different fixes.
        if (format_version >= 43)
            std::printf("  color-state cb-control=%d:%08x mode=%u target-mask=%d:%08x "
                        "shader-mask=%d:%08x effective=%02x\n",
                        d.ps.has_cb_color_control, d.ps.cb_color_control,
                        (d.ps.cb_color_control >> prosper::agc::Pm4::CB_COLOR_CONTROL_MODE_SHIFT) &
                            prosper::agc::Pm4::CB_COLOR_CONTROL_MODE_MASK,
                        d.ps.has_cb_target_mask, d.ps.cb_target_mask,
                        d.ps.has_cb_shader_mask, d.ps.cb_shader_mask,
                        (d.ps.cb_target_mask & d.ps.cb_shader_mask) & 0xFFu);
        else
            std::printf("  color-state unavailable (capture v%u predates v43)\n", format_version);
        std::printf("  ps-wave captured-width=%s (guest compile ABI, not SPIR-V subgroup width)\n",
                    d.fragment_wave_config_available ? (d.ps_wave32 ? "32" : "64") : "unavailable");
        if (d.ps_float_mode.available)
            std::printf("  ps-float-mode captured=0x%02x (guest launch MODE)\n",
                        static_cast<unsigned>(d.ps_float_mode.value));
        else
            std::printf("  ps-float-mode captured=unavailable (guest semantics unverified)\n");
        if (d.ps_float_flags.available)
            std::printf("  ps-float-flags ieee-mode=%u dx10-clamp=%u source=captured (guest launch inputs)\n",
                        d.ps_float_flags.ieee_mode ? 1u : 0u, d.ps_float_flags.dx10_clamp ? 1u : 0u);
        else
            std::printf("  ps-float-flags unavailable source=%s (guest semantics unverified)\n",
                        capture_retains_fragment_float_flags(format_version) ? "captured" : "legacy-unknown");
        std::printf("  float-transport=%s source=%s (producing host profile, not replay device support)\n",
                    prosper::gpu::float_transport_profile_name(d.float_transport),
                    capture_retains_float_transport(format_version) ? "captured" : "legacy-unknown");
        if (d.ps_launch_rsrc1.available)
            std::printf("  ps-rsrc1=0x%08x source=captured \n", d.ps_launch_rsrc1.value);
        else
            std::printf("  ps-rsrc1 unavailable source=%s\n",
                        capture_retains_fragment_float_flags(format_version) ? "captured" : "legacy-unknown");
        // Resolved SPI_PS_INPUT_CNTL linkage (see pixel_input_linkage.hpp): which producer PARAM
        // slot each pixel-shader input actually reads, or whether the interpolator synthesizes a
        // constant instead. Retained since capture v36; older captures print `none` rather than
        // inventing a mapping.
        if (!d.has_pixel_inputs) {
            std::printf("  ps-inputs none\n");
        } else {
            const auto& pi = d.pixel_inputs;
            const uint32_t effective = pi.effective_passthrough_mask();
            std::printf("  ps-inputs valid=%08x passthrough=%08x effective-passthrough=%08x",
                        pi.valid_mask, pi.passthrough_mask, effective);
            for (uint32_t input = 0; input < pi.controls.size(); ++input) {
                const auto linkage = prosper::gpu::replay_tool::pixel_input_linkage(
                    pi, input, effective);
                switch (linkage.kind) {
                    case prosper::gpu::replay_tool::PixelInputKind::Unused:
                        break;
                    case prosper::gpu::replay_tool::PixelInputKind::Param:
                        std::printf(" %u=param%u", input, linkage.param);
                        break;
                    case prosper::gpu::replay_tool::PixelInputKind::ParamPassthrough:
                        std::printf(" %u=param%u/pass", input, linkage.param);
                        break;
                    case prosper::gpu::replay_tool::PixelInputKind::ConstantDefault:
                        std::printf(" %u=default(xyz=%s,w=%s)", input,
                                    linkage.default_xyz_one ? "1.0" : "0.0",
                                    linkage.default_w_one ? "1.0" : "0.0");
                        break;
                }
            }
            std::printf("\n");
        }
        for (uint32_t slot = 2; slot < d.color_targets.size(); ++slot) {
            const auto& target = d.color_targets[slot];
            const auto& pipeline = d.ps.color_targets[slot];
            if (!target.base && !pipeline.format && !pipeline.write_mask) continue;
            std::printf("  target%u=%016llx extent=%ux%u fmt=%u cwm=%x "
                        "blend=%d %u,%u/%u %u,%u/%u clear=%d disable-rop3=%d\n",
                        slot, static_cast<unsigned long long>(target.base),
                        target.width, target.height, pipeline.format, pipeline.write_mask,
                        pipeline.blend_enable, pipeline.src_color_blend_factor,
                        pipeline.dst_color_blend_factor, pipeline.color_blend_op,
                        pipeline.src_alpha_blend_factor, pipeline.dst_alpha_blend_factor,
                        pipeline.alpha_blend_op, pipeline.has_clear, pipeline.disable_rop3);
        }
        std::printf("  depth clear=%g stencil clear=%u cmp=%u/%u fail=%u/%u pass=%u/%u zfail=%u/%u "
                    "ref=%u/%u opval=%u/%u cmask=%02x/%02x wmask=%02x/%02x\n",
                    static_cast<double>(d.ps.depth_clear_value), d.ps.stencil_clear_value,
                    d.ps.stencil_compare_op[0], d.ps.stencil_compare_op[1], d.ps.stencil_fail_op[0],
                    d.ps.stencil_fail_op[1], d.ps.stencil_pass_op[0], d.ps.stencil_pass_op[1],
                    d.ps.stencil_depth_fail_op[0], d.ps.stencil_depth_fail_op[1],
                    d.ps.stencil_ref[0], d.ps.stencil_ref[1], d.ps.stencil_op_val[0],
                    d.ps.stencil_op_val[1], d.ps.stencil_compare_mask[0],
                    d.ps.stencil_compare_mask[1], d.ps.stencil_write_mask[0],
                    d.ps.stencil_write_mask[1]);
        std::printf("  ds rc=%08x clear=%d/%d programmed=%d/%d base z=%016llx/%016llx s=%016llx/%016llx "
                    "rawops=%u,%u,%u/%u,%u,%u shaderctl=%08x stexport=%d/%d\n",
                    d.ps.db_render_control, d.ps.depth_clear_enable, d.ps.stencil_clear_enable,
                    d.ps.has_depth_clear, d.ps.has_stencil_clear,
                    static_cast<unsigned long long>(d.ps.depth_read_base),
                    static_cast<unsigned long long>(d.ps.depth_write_base),
                    static_cast<unsigned long long>(d.ps.stencil_read_base),
                    static_cast<unsigned long long>(d.ps.stencil_write_base),
                    d.ps.raw_stencil_op[0][0], d.ps.raw_stencil_op[0][1], d.ps.raw_stencil_op[0][2],
                    d.ps.raw_stencil_op[1][0], d.ps.raw_stencil_op[1][1], d.ps.raw_stencil_op[1][2],
                    d.ps.db_shader_control, d.ps.stencil_test_val_export_enable,
                    d.ps.stencil_op_val_export_enable);
        std::printf("  ds-surface view=%08x override=%08x/%08x htile=%016llx hsurface=%08x "
                    "size-xy=%08x depth-size=%08x slice=%08x info=%08x z=%08x s=%08x "
                    "dfsm=%08x rmi=%08x\n",
                    d.ps.db_depth_view, d.ps.db_render_override, d.ps.db_render_override2,
                    static_cast<unsigned long long>(d.ps.htile_data_base), d.ps.db_htile_surface,
                    d.ps.db_depth_size_xy, d.ps.db_depth_size, d.ps.db_depth_slice,
                    d.ps.db_depth_info, d.ps.db_z_info, d.ps.db_stencil_info,
                    d.ps.db_dfsm_control, d.ps.db_rmi_l2_cache_control);
        if (!d.indices.empty()) {
            // The default 16 answers "is this a quad list?"; a corruption that starts later in the
            // stream is invisible at that length, so allow the whole list to be printed on request.
            // Malformed values keep the default rather than silently printing an unintended amount.
            size_t preview_limit = 16;
            if (const char* env = std::getenv("PROSPER_REPLAY_INDEX_PREVIEW")) {
                char* end = nullptr;
                errno = 0;
                const unsigned long long wanted = std::strtoull(env, &end, 0);
                if (!errno && end != env && end && !*end && wanted > 0)
                    preview_limit = static_cast<size_t>(wanted);
            }
            const size_t preview_count = std::min<size_t>(d.indices.size(), preview_limit);
            std::printf("  indices first[%zu/%zu]=", preview_count, d.indices.size());
            for (size_t index = 0; index < preview_count; ++index)
                std::printf("%s%u", index ? "," : "", d.indices[index]);
            std::printf("\n");
        }
        inspect_table("VS", d.vrt.get(), replay.rtt_seeds);
        inspect_table("PS", d.prt.get(), replay.rtt_seeds);
    }
    for (size_t i = 0; i < replay.computes.size(); ++i) {
        const auto& c = replay.computes[i];
        const bool raw_available = c.recompile_config_available &&
            c.raw_shader_index < replay.raw_shader_versions.size();
        std::printf("compute[%zu] source=%llu order=%llu code=%016llx groups=%ux%ux%u local=%ux%ux%u "
                    "subgroup=%u shader=%zu/%016llx raw=%s\n",
                    i, static_cast<unsigned long long>(c.dispatch_index),
                    static_cast<unsigned long long>(c.command_order),
                    static_cast<unsigned long long>(c.code_addr), c.launch.groups_x,
                    c.launch.groups_y, c.launch.groups_z, c.launch.local_x, c.launch.local_y,
                    c.launch.local_z, c.required_subgroup_size, c.spirv.size(),
                    static_cast<unsigned long long>(prosper::gpu::gpu_capture_hash(
                        reinterpret_cast<const uint8_t*>(c.spirv.data()), c.spirv.size() * 4)),
                    raw_available ? "yes" : "no");
        // The v66 profile tail is independent of the older compute-config availability bit.
        std::printf("    float-transport=%s source=%s (producing host profile)\n",
                    prosper::gpu::float_transport_profile_name(c.recompile_config.float_transport),
                    capture_retains_float_transport(format_version) ? "captured" : "legacy-unknown");
        if (c.recompile_config_available) {
            std::printf("    compute-contract program=%016llx native-storage-formats=%08x\n",
                        static_cast<unsigned long long>(c.code_addr),
                        c.recompile_config.native_storage_format_support);
            print_user_sgprs(c.code_addr, "realized", c.recompile_config.user_sgprs);
        }
        inspect_table("CS", c.resources.get(), replay.rtt_seeds);
    }
    for (size_t i = 0; i < replay.dma_copies.size(); ++i) {
        const auto& copy = replay.dma_copies[i];
        std::printf("dma[%zu] order=%llu src=%016llx dst=%016llx bytes=%u sels=%08x packet=%016llx backing=%s/%s\n",
                    i, static_cast<unsigned long long>(copy.command_order),
                    static_cast<unsigned long long>(copy.src),
                    static_cast<unsigned long long>(copy.dst), copy.bytes, copy.sels,
                    static_cast<unsigned long long>(copy.packet_addr),
                    copy.source_data ? "yes" : "no",
                    copy.destination_data ? "yes" : "no");
    }
    for (size_t i = 0; i < replay.operations.size(); ++i) {
        const auto& operation = replay.operations[i];
        std::printf("operation[%zu] %s source=%llu order=%llu realized=%s\n", i,
                    operation_kind_name(operation.kind),
                    static_cast<unsigned long long>(operation.source_index),
                    static_cast<unsigned long long>(operation.command_order),
                    operation.realized ? "yes" : "no");
    }
    if (!replay.failure_diagnostics_available) {
        std::printf("failure-diagnostics: unavailable (capture predates v7)\n");
    } else if (replay.failure_diagnostics.empty()) {
        std::printf("failure-diagnostics: none\n");
    }
    for (size_t i = 0; i < replay.failure_diagnostics.size(); ++i) {
        const auto& failure = replay.failure_diagnostics[i];
        std::printf("failure[%zu] %s source=%llu order=%llu reason=%s stages=%zu "
                    "float-transport=%s source=%s\n", i,
                    operation_kind_name(failure.kind),
                    static_cast<unsigned long long>(failure.source_index),
                    static_cast<unsigned long long>(failure.command_order),
                    prosper::gpu::realization_failure_reason_name(failure.reason),
                    failure.stages.size(),
                    prosper::gpu::float_transport_profile_name(failure.float_transport),
                    capture_retains_float_transport(format_version) ? "captured" : "legacy-unknown");
        if (failure.kind == prosper::gpu::SubmitOperationKind::Draw) {
            if (failure.ps_launch_rsrc1.available)
                std::printf("  ps-rsrc1=0x%08x source=captured \n", failure.ps_launch_rsrc1.value);
            else
                std::printf("  ps-rsrc1 unavailable source=%s\n",
                            capture_retains_fragment_float_flags(format_version) ? "captured" : "legacy-unknown");
            if (failure.ps_float_flags.available)
                std::printf("  ps-float-flags ieee-mode=%u dx10-clamp=%u source=captured (guest launch inputs)\n",
                            failure.ps_float_flags.ieee_mode ? 1u : 0u, failure.ps_float_flags.dx10_clamp ? 1u : 0u);
            else
                std::printf("  ps-float-flags unavailable source=%s (guest semantics unverified)\n",
                            capture_retains_fragment_float_flags(format_version) ? "captured" : "legacy-unknown");
            std::printf("  target=%016llx extent=%ux%u vertices=%u instances=",
                        static_cast<unsigned long long>(failure.color0_base),
                        failure.color0_width, failure.color0_height, failure.vertex_count);
            // Some early failures never reach draw realization, and a v57 capture can be
            // rewritten in v58 format without acquiring the missing count. Zero is the
            // unknown sentinel in both cases, not proof of a zero-instance draw.
            if (failure.instance_count)
                std::printf("%u", failure.instance_count);
            else
                std::printf("?");
            std::printf(" pipeline=%s", failure.pipeline_present ? "yes" : "no");
            if (failure.pipeline_present) {
                std::printf(" fmt=%u cwm=%x topo=%u depth=%d/%d/%u stencil=%d blend=%d"
                            " raster=%u/%u/%u",
                            failure.pipeline.color0_format, failure.pipeline.color_write_mask,
                            failure.pipeline.topology,
                            failure.pipeline.depth_test_enable, failure.pipeline.depth_write_enable,
                            failure.pipeline.depth_compare_op, failure.pipeline.stencil_enable,
                            failure.pipeline.blend_enable, failure.pipeline.cull_mode,
                            failure.pipeline.front_face, failure.pipeline.polygon_mode);
                // A no-effect verdict hinges on the exact per-face stencil program — print it so a
                // wrongly-skipped stencil writer is visible from the summary alone.
                if (failure.pipeline.stencil_enable)
                    std::printf(" sops=%u/%u/%u|%u/%u/%u swm=%02x/%02x scmp=%u/%u sref=%u/%u"
                                " sopval=%u/%u",
                                failure.pipeline.stencil_fail_op[0],
                                failure.pipeline.stencil_pass_op[0],
                                failure.pipeline.stencil_depth_fail_op[0],
                                failure.pipeline.stencil_fail_op[1],
                                failure.pipeline.stencil_pass_op[1],
                                failure.pipeline.stencil_depth_fail_op[1],
                                failure.pipeline.stencil_write_mask[0],
                                failure.pipeline.stencil_write_mask[1],
                                failure.pipeline.stencil_compare_op[0],
                                failure.pipeline.stencil_compare_op[1],
                                failure.pipeline.stencil_ref[0],
                                failure.pipeline.stencil_ref[1],
                                failure.pipeline.stencil_op_val[0],
                                failure.pipeline.stencil_op_val[1]);
            }
            std::printf("\n");
            print_volume_views(failure.color_targets,
                               failure.pipeline_present ? &failure.pipeline : nullptr);
            // #1459: a suppressed draw is usually suppressed BECAUSE its resolved write mask is
            // zero, so the raw registers behind that mask are exactly what this population needs to
            // explain. Realized draws print the same line; without it here the no-effect draws --
            // often the bulk of a frame's geometry -- stay unattributable offline.
            if (failure.pipeline_present) {
                if (format_version >= 43)
                    std::printf("  color-state cb-control=%d:%08x mode=%u target-mask=%d:%08x "
                                "shader-mask=%d:%08x effective=%02x\n",
                                failure.pipeline.has_cb_color_control,
                                failure.pipeline.cb_color_control,
                                (failure.pipeline.cb_color_control >>
                                 prosper::agc::Pm4::CB_COLOR_CONTROL_MODE_SHIFT) &
                                    prosper::agc::Pm4::CB_COLOR_CONTROL_MODE_MASK,
                                failure.pipeline.has_cb_target_mask,
                                failure.pipeline.cb_target_mask,
                                failure.pipeline.has_cb_shader_mask,
                                failure.pipeline.cb_shader_mask,
                                (failure.pipeline.cb_target_mask &
                                 failure.pipeline.cb_shader_mask) & 0xFFu);
                else
                    std::printf("  color-state unavailable (capture v%u predates v43)\n",
                                format_version);
            }
        } else {
            const auto& launch = failure.compute_launch;
            std::printf("  threads=%ux%ux%u local=%ux%ux%u groups=%ux%ux%u\n",
                        launch.threads_x, launch.threads_y, launch.threads_z,
                        launch.local_x, launch.local_y, launch.local_z,
                        launch.groups_x, launch.groups_y, launch.groups_z);
        }
        for (const auto& stage : failure.stages) {
            const prosper::gpu::GpuCaptureRawShaderVersion* raw = nullptr;
            if (stage.raw_shader_index < replay.raw_shader_versions.size())
                raw = &replay.raw_shader_versions[stage.raw_shader_index];
            std::printf("  %s program=%016llx raw=%s",
                        prosper::gpu::shader_program_stage_name(stage.stage),
                        static_cast<unsigned long long>(stage.program_addr), raw ? "yes" : "no");
            if (raw)
                std::printf(" words=%zu bytes=%zu hash=%016llx endpgm=%s",
                            raw->words.size(), raw->words.size() * sizeof(uint32_t),
                            static_cast<unsigned long long>(raw->content_hash),
                            raw->has_endpgm ? "yes" : "no");
            std::printf(" recompiled=%s resources=%s/%u descriptors=%u",
                        stage.recompiled ? "yes" : "no",
                        stage.resource_table_present ? "present" : "absent",
                        stage.resource_count, stage.descriptor_issue_count);
            if (stage.stage == prosper::gpu::ShaderProgramStage::Compute)
                std::printf(" config=%s float-transport=%s source=%s",
                            stage.recompile_config_available ? "present" : "absent",
                            prosper::gpu::float_transport_profile_name(stage.recompile_config.float_transport),
                            capture_retains_float_transport(format_version) ? "captured" : "legacy-unknown");
            if (stage.first_descriptor_issue != 0xFFFFFFFFu)
                std::printf(" first-descriptor=%s", prosper::gpu::descriptor_issue_name(
                    static_cast<prosper::gpu::DescriptorIssueCode>(stage.first_descriptor_issue)));
            std::printf("\n    coverage total=%u alu=%u exports=%u table-dependent=%u unsupported=%u",
                        stage.coverage.total, stage.coverage.alu, stage.coverage.exports,
                        stage.coverage.table_dependent, stage.coverage.unsupported);
            if (stage.coverage.first_bad_fmt >= 0)
                std::printf(" first-reject pc=%u fmt=%d op=0x%x", stage.coverage.first_bad_pc,
                            stage.coverage.first_bad_fmt, stage.coverage.first_bad_op);
            std::printf("\n");
            if (stage.recompile_config_available) {
                const auto& config = stage.recompile_config;
                std::printf("    compute-config user-sgprs=%zu local=%ux%ux%u "
                            "threads=%ux%ux%u wave=%u lds=%u subgroup=%u\n",
                            config.user_sgprs.size(), config.local_x, config.local_y,
                            config.local_z, config.threads_x, config.threads_y,
                            config.threads_z, config.wave_size, config.lds_bytes,
                            config.native_subgroup_size);
                // The VALUES, not just the count. A dispatch-constant entry SGPR decides scalar
                // control flow -- s10==0 is what proves GTA V 0x413ce6000's pc35 branch untaken and
                // its pc62..179 interval (and the pc70/153/156/158 resources in it) dead. The
                // capture has always retained these; printing only `.size()` sent one investigation
                // through a live GPU probe and a reverted per-lane predicate to reach a fact that
                // was already sitting in the artifact. Eight per line, indexed, so a specific sN is
                // greppable.
                print_user_sgprs(stage.program_addr, "failed", config.user_sgprs);
            }
            for (size_t resource_index = 0;
                 resource_index < stage.resource_table.resources.size(); ++resource_index) {
                const auto& captured = stage.resource_table.resources[resource_index];
                const auto& resource = captured.resource;
                std::printf("    resource[%zu] cls=%u binding=%u addr=%016llx size=%u "
                            "stride=%u fmt=%u comps=%u srt=%08x sgpr=%08x fetch=%08x "
                            "index-mode=%u span-bytes=%llu blob=%s\n",
                            resource_index, static_cast<unsigned>(resource.cls),
                            resource.binding,
                            static_cast<unsigned long long>(resource.gpu_addr),
                            resource.size, resource.stride,
                            static_cast<unsigned>(resource.format),
                            resource.num_components, resource.srt_offset,
                            resource.sgpr_base, resource.fetch_pc,
                            static_cast<unsigned>(resource.fetch_index_mode),
                            static_cast<unsigned long long>(captured.captured_size),
                            captured.blob_index == UINT32_MAX ? "none" : "present");
            }
        }
    }
}

bool validate_stored_stage(const char* operation, uint64_t index, size_t item, const char* name,
                           const std::vector<uint32_t>& spirv,
                           const prosper::gpu::ShaderResourceTable* table, uint32_t set,
                           prosper::gpu::SpirvShaderStage stage) {
    auto report = prosper::gpu::validate_spirv_descriptor_interface(spirv, table, set, stage, true);
    std::printf("%s[%llu] item=%zu %s descriptors=%zu runtime=%zu result=%s\n", operation,
                static_cast<unsigned long long>(index), item, name, report.descriptors.size(),
                table ? table->resources.size() : 0, report.ok() ? "accept" : "reject");
    for (const auto& binding : report.descriptors)
        std::printf("  set=%u binding=%u type=%s required=%llu%s\n", binding.set, binding.binding,
                    prosper::gpu::spirv_descriptor_kind_name(binding.kind),
                    static_cast<unsigned long long>(binding.required_bytes),
                    binding.dynamic_access ? "+dynamic" : "");
    for (const auto& issue : report.issues) {
        std::printf(
            "  %s %s set=%u binding=%u expected=%s actual=%s required=%llu available=%llu\n",
            issue.error ? "ERROR" : "warn", prosper::gpu::descriptor_issue_name(issue.code),
            issue.set, issue.binding, prosper::gpu::spirv_descriptor_kind_name(issue.expected),
            prosper::gpu::spirv_descriptor_kind_name(issue.actual),
            static_cast<unsigned long long>(issue.required_bytes),
            static_cast<unsigned long long>(issue.available_bytes));
    }
    return report.ok();
}

bool validate_frame(const prosper::gpu::GpuReplayFrame& replay) {
    bool valid = true;
    for (size_t i = 0; i < replay.items.size(); ++i) {
        const auto& d = replay.items[i];
        const auto vs = prosper::tools::recompiled_shader_view(d, true);
        const auto fs = prosper::tools::recompiled_shader_view(d, false);
        struct StageInput {
            const char* name;
            const std::vector<uint32_t>* spirv;
            const prosper::gpu::ShaderResourceTable* table;
            uint32_t set;
            prosper::gpu::SpirvShaderStage stage;
        } stages[] = {
            {"VS", vs.words, d.vrt.get(), 0, prosper::gpu::SpirvShaderStage::Vertex},
            {"PS", fs.words, d.prt.get(), 1, prosper::gpu::SpirvShaderStage::Fragment},
        };
        for (const auto& s : stages) {
            valid &= validate_stored_stage("draw", d.draw_index, i, s.name, *s.spirv, s.table,
                                           s.set, s.stage);
        }
    }
    return valid;
}

struct BundleTarget {
    uint64_t addr = 0;
    uint64_t size = 0;
    uint64_t submit = 0;
};

uint64_t range_end(uint64_t addr, uint64_t size) {
    return size > UINT64_MAX - addr ? UINT64_MAX : addr + size;
}

bool ranges_overlap(uint64_t a, uint64_t as, uint64_t b, uint64_t bs) {
    return a < range_end(b, bs) && b < range_end(a, as);
}

struct BundleDsIdentity {
    uint64_t depth_read = 0, depth_write = 0;
    uint64_t stencil_read = 0, stencil_write = 0;

    bool operator<(const BundleDsIdentity& other) const {
        return std::tie(depth_read, depth_write, stencil_read, stencil_write) <
               std::tie(other.depth_read, other.depth_write,
                        other.stencil_read, other.stencil_write);
    }
    bool operator==(const BundleDsIdentity& other) const {
        return depth_read == other.depth_read && depth_write == other.depth_write &&
               stencil_read == other.stencil_read && stencil_write == other.stencil_write;
    }
};

BundleDsIdentity ds_identity(const prosper::gpu::ResolvedPipelineState& ps) {
    return {ps.depth_read_base, ps.depth_write_base,
            ps.stencil_read_base, ps.stencil_write_base};
}

bool uses_depth_stencil(const prosper::gpu::ResolvedPipelineState& ps) {
    return prosper::gpu::uses_depth_stencil_attachment(ps);
}

struct BundleDsProgramming {
    uint32_t view = 0, render_override = 0, render_override2 = 0;
    uint64_t htile = 0;
    uint32_t size_xy = 0, dfsm = 0, depth_info = 0, z_info = 0, stencil_info = 0;
    uint32_t depth_size = 0, depth_slice = 0, htile_surface = 0, rmi = 0;

    bool operator<(const BundleDsProgramming& other) const {
        return std::tie(view, render_override, render_override2, htile, size_xy, dfsm,
                        depth_info, z_info, stencil_info, depth_size, depth_slice,
                        htile_surface, rmi) <
               std::tie(other.view, other.render_override, other.render_override2, other.htile,
                        other.size_xy, other.dfsm, other.depth_info, other.z_info,
                        other.stencil_info, other.depth_size, other.depth_slice,
                        other.htile_surface, other.rmi);
    }
    bool operator==(const BundleDsProgramming& other) const {
        return !(*this < other) && !(other < *this);
    }
};

BundleDsProgramming ds_programming(const prosper::gpu::ResolvedPipelineState& ps) {
    return {ps.db_depth_view, ps.db_render_override, ps.db_render_override2,
            ps.htile_data_base, ps.db_depth_size_xy, ps.db_dfsm_control,
            ps.db_depth_info, ps.db_z_info, ps.db_stencil_info,
            ps.db_depth_size, ps.db_depth_slice, ps.db_htile_surface,
            ps.db_rmi_l2_cache_control};
}

int summarize_bundle_ds(const prosper::gpu::GpuCaptureBundle& bundle,
                        size_t first_submit_index, std::string& error) {
    struct Stats {
        uint64_t first_submit = UINT64_MAX, last_submit = 0;
        size_t submits = 0, passes = 0, draws = 0;
        size_t tests = 0, writes = 0, clears = 0;
        uint32_t compare_mask = 0;
        std::set<std::pair<uint32_t, uint32_t>> targets;
        std::set<BundleDsProgramming> programming;
    };
    std::map<BundleDsIdentity, Stats> totals;
    std::map<uint64_t, BundleDsIdentity> previous_by_target;
    std::map<uint64_t, BundleDsProgramming> previous_programming_by_target;
    size_t ds_submits = 0, ds_passes = 0, mixed_passes = 0;
    size_t anonymous_passes = 0, cache_key_transitions = 0, programming_transitions = 0;

    for (size_t i = first_submit_index; i < bundle.submits.size(); ++i) {
        prosper::gpu::GpuCaptureFile manifest;
        if (!prosper::gpu::materialize_gpu_capture_bundle_manifest(bundle, i, manifest, error)) {
            std::fprintf(stderr, "gpu_replay: cannot reconstruct bundle manifest %zu: %s\n",
                         i, error.c_str());
            return 2;
        }
        std::set<BundleDsIdentity> submit_identities;
        bool submit_uses_ds = false;
        size_t pass_begin = 0;
        while (pass_begin < manifest.draws.size()) {
            const uint64_t target = manifest.draws[pass_begin].color0_base;
            size_t pass_end = pass_begin + 1;
            while (pass_end < manifest.draws.size() &&
                   manifest.draws[pass_end].color0_base == target)
                ++pass_end;

            std::set<BundleDsIdentity> pass_identities;
            BundleDsIdentity selected_identity{};
            BundleDsProgramming selected_programming{};
            bool have_selected_identity = false;
            for (size_t draw_index = pass_begin; draw_index < pass_end; ++draw_index) {
                const auto& draw = manifest.draws[draw_index];
                const auto& ps = draw.ps;
                if (!uses_depth_stencil(ps)) continue;
                submit_uses_ds = true;
                const BundleDsIdentity identity = ds_identity(ps);
                if (!have_selected_identity) {
                    selected_identity = identity;
                    selected_programming = ds_programming(ps);
                    have_selected_identity = true;
                }
                pass_identities.insert(identity);
                submit_identities.insert(identity);
                Stats& stats = totals[identity];
                stats.first_submit = std::min(stats.first_submit, manifest.metadata.submit_index);
                stats.last_submit = std::max(stats.last_submit, manifest.metadata.submit_index);
                ++stats.draws;
                stats.tests += ps.depth_test_enable;
                stats.writes += ps.depth_write_enable;
                stats.clears += ps.depth_clear_enable || ps.stencil_clear_enable;
                if (ps.depth_test_enable && ps.depth_compare_op < 32)
                    stats.compare_mask |= 1u << ps.depth_compare_op;
                stats.targets.insert({draw.color0_width, draw.color0_height});
                stats.programming.insert(ds_programming(ps));
            }
            if (!pass_identities.empty()) {
                ++ds_passes;
                for (const auto& identity : pass_identities) ++totals[identity].passes;
                if (pass_identities.size() > 1) {
                    ++mixed_passes;
                    std::printf("ds-mixed-submit=%llu target=%016llx extent=%ux%u identities=%zu\n",
                                static_cast<unsigned long long>(manifest.metadata.submit_index),
                                static_cast<unsigned long long>(target),
                                manifest.draws[pass_begin].color0_width,
                                manifest.draws[pass_begin].color0_height,
                                pass_identities.size());
                }
                if (selected_identity == BundleDsIdentity{}) ++anonymous_passes;
                auto previous = previous_by_target.find(target);
                if (previous != previous_by_target.end() &&
                    !(previous->second == selected_identity))
                    ++cache_key_transitions;
                previous_by_target[target] = selected_identity;
                auto previous_programming = previous_programming_by_target.find(target);
                if (previous_programming != previous_programming_by_target.end() &&
                    !(previous_programming->second == selected_programming))
                    ++programming_transitions;
                previous_programming_by_target[target] = selected_programming;
            }
            pass_begin = pass_end;
        }
        if (submit_uses_ds) ++ds_submits;
        for (const auto& identity : submit_identities) ++totals[identity].submits;
    }

    for (const auto& [identity, stats] : totals) {
        const auto first_target = stats.targets.empty()
            ? std::pair<uint32_t, uint32_t>{0, 0} : *stats.targets.begin();
        std::printf("ds-identity z=%016llx/%016llx s=%016llx/%016llx "
                    "submits=%zu passes=%zu draws=%zu first=%llu last=%llu "
                    "tests=%zu writes=%zu clears=%zu compare-mask=%08x "
                    "targets=%zu first-target=%ux%u programming=%zu\n",
                    static_cast<unsigned long long>(identity.depth_read),
                    static_cast<unsigned long long>(identity.depth_write),
                    static_cast<unsigned long long>(identity.stencil_read),
                    static_cast<unsigned long long>(identity.stencil_write),
                    stats.submits, stats.passes, stats.draws,
                    static_cast<unsigned long long>(stats.first_submit),
                    static_cast<unsigned long long>(stats.last_submit),
                    stats.tests, stats.writes, stats.clears, stats.compare_mask,
                    stats.targets.size(), first_target.first, first_target.second,
                    stats.programming.size());
        if (stats.programming.size() > 1) {
            for (const auto& p : stats.programming)
                std::printf("  ds-programming view=%08x override=%08x/%08x htile=%016llx "
                            "hsurface=%08x size=%08x/%08x/%08x info=%08x/%08x/%08x "
                            "dfsm=%08x rmi=%08x\n",
                            p.view, p.render_override, p.render_override2,
                            static_cast<unsigned long long>(p.htile), p.htile_surface,
                            p.size_xy, p.depth_size, p.depth_slice,
                            p.depth_info, p.z_info, p.stencil_info, p.dfsm, p.rmi);
        }
    }
    std::fprintf(stderr,
                 "[gpureplay] DS summary submits=%zu/%zu passes=%zu identities=%zu "
                 "mixed-passes=%zu anonymous-passes=%zu target-key-transitions=%zu "
                 "programming-transitions=%zu\n",
                 ds_submits, bundle.submits.size() - first_submit_index, ds_passes,
                 totals.size(), mixed_passes, anonymous_passes, cache_key_transitions,
                 programming_transitions);
    return totals.empty() ? 1 : 0;
}

int replay_bundle(const std::string& path, const char* output_path, bool zero_boundary,
                  size_t tail_count, uint64_t through_submit_no,
                  const std::string& compact_path,
                  uint32_t intermediate_target_width, uint32_t intermediate_target_height,
                  uint32_t output_target_width, uint32_t output_target_height,
                  size_t output_target_after_operation, uint64_t output_target_after_addr,
                  const std::string& final_capsule_path,
                  uint64_t extract_submit_no, const std::string& extract_submit_path,
                  uint64_t find_ds_addr, bool ds_summary,
                  bool resource_override_requested,
                  const prosper::tools::ResourceOverrideSelector& resource_override_selector,
                  const std::string& resource_override_path,
                  uint64_t resource_override_submit_no,
                  bool allow_mismatch) {
    prosper::gpu::GpuCaptureBundle bundle;
    std::string error;
    if (!prosper::gpu::read_gpu_capture_bundle(path, bundle, error)) {
        std::fprintf(stderr, "gpu_replay: cannot read bundle: %s\n", error.c_str()); return 2;
    }
    if (!bundle.producer_note.empty())
        std::fprintf(
            stderr,
            "gpu_replay: WARNING: this recording may not make the picture saved with it: %s\n",
            bundle.producer_note.c_str());
    if (through_submit_no) {
        const auto selected = std::find_if(bundle.submits.begin(), bundle.submits.end(),
                                           [&](const auto& submit) {
                                               return submit.submit_index == through_submit_no;
                                           });
        if (selected == bundle.submits.end()) {
            std::fprintf(stderr, "gpu_replay: bundle has no submit %llu\n",
                         static_cast<unsigned long long>(through_submit_no));
            return 2;
        }
        bundle.submits.erase(selected + 1, bundle.submits.end());
        bundle.logical_bytes = 0;
        for (const auto& submit : bundle.submits)
            bundle.logical_bytes += submit.logical_bytes;
    }
    const uint64_t unique_bytes = prosper::gpu::gpu_capture_bundle_unique_bytes(bundle);
    const auto stats = prosper::gpu::gpu_capture_bundle_stats(bundle);
    size_t first_submit_index = tail_count && tail_count < bundle.submits.size()
        ? bundle.submits.size() - tail_count : 0;
    std::fprintf(stderr, "[gpureplay] bundle v%u submits=%zu logical=%llu unique=%llu ratio=%.3f "
                         "chunks=%zu resources=%zu refs=%llu exact-reuse=%llu "
                         "resource-logical=%llu resource-unique=%llu manifest-unique=%llu\n",
                 bundle.version,
                 bundle.submits.size(), static_cast<unsigned long long>(bundle.logical_bytes),
                 static_cast<unsigned long long>(unique_bytes),
                 bundle.logical_bytes ? static_cast<double>(unique_bytes) / bundle.logical_bytes : 0.0,
                 bundle.chunks.size(), bundle.resources.size(),
                 static_cast<unsigned long long>(stats.resource_reference_count),
                 static_cast<unsigned long long>(stats.exact_reuse_count),
                 static_cast<unsigned long long>(stats.resource_logical_bytes),
                 static_cast<unsigned long long>(stats.resource_unique_bytes),
                 static_cast<unsigned long long>(stats.manifest_unique_bytes));
    // (b) --bundle-final-capsule does NOT return early: it runs inside the loop's last iteration.
    //     It is refused for a different reason -- it exports a capsule that later runs treat as an
    //     oracle, and baking a deliberately falsified input into an oracle would make every future
    //     comparison against it wrong, silently and permanently.
    if (resource_override_requested && !final_capsule_path.empty()) {
        std::fprintf(stderr,
                     "gpu_replay: --override-resource cannot be combined with --bundle-final-capsule: "
                     "the exported capsule is used as an oracle, and it would carry the overridden "
                     "input\n");
        return 2;
    }
    // Two DIFFERENT reasons, kept apart because a refusal that states the wrong one is a refusal
    // the reader will go and disprove.
    //
    // (a) --bundle-ds-summary and --bundle-find-ds always return before the submit loop, so an
    //     override would be silently ignored and the tool would exit 0 having overridden nothing.
    //     --bundle-compact and --bundle-extract-submit return early ONLY when no output path was
    //     given; with one they replay normally and the override is honoured, so they are refused
    //     only in the early-return shape.
    if (resource_override_requested &&
        (ds_summary || find_ds_addr ||
         (!compact_path.empty() && !output_path) ||
         (!extract_submit_path.empty() && !output_path))) {
        std::fprintf(stderr,
                     "gpu_replay: --override-resource has no effect in this mode -- it returns "
                     "before any submit is replayed, so the override would be silently ignored\n");
        return 2;
    }
    if (ds_summary) return summarize_bundle_ds(bundle, first_submit_index, error);
    if (find_ds_addr) {
        size_t matching_submits = 0;
        for (size_t i = first_submit_index; i < bundle.submits.size(); ++i) {
            prosper::gpu::GpuCaptureFile manifest;
            if (!prosper::gpu::materialize_gpu_capture_bundle_manifest(bundle, i, manifest, error)) {
                std::fprintf(stderr, "gpu_replay: cannot reconstruct bundle manifest %zu: %s\n",
                             i, error.c_str());
                return 2;
            }
            size_t matches = 0, tests = 0, writes = 0, clears = 0;
            uint32_t compare_mask = 0, width = 0, height = 0;
            uint64_t first_draw = UINT64_MAX, last_draw = 0;
            for (const auto& draw : manifest.draws) {
                const auto& ps = draw.ps;
                if (ps.depth_read_base != find_ds_addr && ps.depth_write_base != find_ds_addr &&
                    ps.stencil_read_base != find_ds_addr && ps.stencil_write_base != find_ds_addr)
                    continue;
                ++matches;
                tests += ps.depth_test_enable;
                writes += ps.depth_write_enable;
                clears += ps.depth_clear_enable || ps.stencil_clear_enable;
                if (ps.depth_test_enable && ps.depth_compare_op < 32)
                    compare_mask |= 1u << ps.depth_compare_op;
                if (first_draw == UINT64_MAX) {
                    first_draw = draw.draw_index; width = draw.color0_width; height = draw.color0_height;
                }
                last_draw = draw.draw_index;
            }
            if (!matches) continue;
            ++matching_submits;
            std::printf("ds-submit=%llu draws=%zu first=%llu last=%llu target=%ux%u "
                        "tests=%zu writes=%zu clears=%zu compare-mask=%08x\n",
                        static_cast<unsigned long long>(manifest.metadata.submit_index), matches,
                        static_cast<unsigned long long>(first_draw),
                        static_cast<unsigned long long>(last_draw), width, height,
                        tests, writes, clears, compare_mask);
        }
        std::fprintf(stderr, "[gpureplay] DS address %016llx matched %zu/%zu submits\n",
                     static_cast<unsigned long long>(find_ds_addr), matching_submits,
                     bundle.submits.size() - first_submit_index);
        return matching_submits ? 0 : 1;
    }
    if (first_submit_index)
        std::fprintf(stderr, "[gpureplay] replaying tail submits=%zu range=%llu..%llu\n",
                     bundle.submits.size() - first_submit_index,
                     static_cast<unsigned long long>(bundle.submits[first_submit_index].submit_index),
                     static_cast<unsigned long long>(bundle.submits.back().submit_index));
    if (!compact_path.empty()) {
        const uint64_t before = prosper::gpu::gpu_capture_bundle_unique_bytes(bundle);
        if (first_submit_index) {
            bundle.submits.erase(bundle.submits.begin(), bundle.submits.begin() + first_submit_index);
            bundle.logical_bytes = 0;
            for (const auto& submit : bundle.submits) bundle.logical_bytes += submit.logical_bytes;
            first_submit_index = 0;
        }
        if (!prosper::gpu::compact_gpu_capture_bundle(bundle, error) ||
            !prosper::gpu::write_gpu_capture_bundle(compact_path, bundle, error)) {
            std::fprintf(stderr, "gpu_replay: cannot compact bundle: %s\n", error.c_str());
            return 2;
        }
        const uint64_t after = prosper::gpu::gpu_capture_bundle_unique_bytes(bundle);
        std::fprintf(stderr, "[gpureplay] compacted unique=%llu -> %llu resources=%zu chunks=%zu -> %s\n",
                     static_cast<unsigned long long>(before),
                     static_cast<unsigned long long>(after), bundle.resources.size(),
                     bundle.chunks.size(), compact_path.c_str());
        if (!output_path && final_capsule_path.empty() && extract_submit_path.empty()) return 0;
    }
    if (!extract_submit_path.empty()) {
        const auto manifest = std::find_if(bundle.submits.begin(), bundle.submits.end(),
            [&](const auto& submit) { return submit.submit_index == extract_submit_no; });
        if (manifest == bundle.submits.end()) {
            std::fprintf(stderr, "gpu_replay: bundle has no submit %llu\n",
                         static_cast<unsigned long long>(extract_submit_no));
            return 2;
        }
        prosper::gpu::GpuCaptureFile extracted;
        const size_t index = static_cast<size_t>(manifest - bundle.submits.begin());
        if (!prosper::gpu::materialize_gpu_capture_bundle_submit(bundle, index, extracted, error) ||
            !prosper::gpu::write_gpu_capture(extract_submit_path, extracted, error)) {
            std::fprintf(stderr, "gpu_replay: cannot extract bundle submit: %s\n", error.c_str());
            return 2;
        }
        std::fprintf(stderr, "[gpureplay] extracted submit=%llu -> %s\n",
                     static_cast<unsigned long long>(extract_submit_no), extract_submit_path.c_str());
        if (!output_path && final_capsule_path.empty()) return 0;
    }

    prosper::gpu::GpuCaptureFile final_capture;
    if (!prosper::gpu::materialize_gpu_capture_bundle_submit(
            bundle, bundle.submits.size() - 1, final_capture, error)) {
        std::fprintf(stderr, "gpu_replay: cannot reconstruct final submit: %s\n", error.c_str()); return 2;
    }
    const prosper::gpu::GpuCaptureMetadata final_metadata = final_capture.metadata;
    const bool expected_output_valid = final_capture.expected_output_valid;
    const uint64_t expected_output_bytes = final_capture.expected_output_bytes;
    const uint64_t expected_output_hash = final_capture.expected_output_hash;
    prosper::gpu::replay_tool::OutputTargetAfterOperation exact_bundle_output_target;
    if (output_target_after_operation != SIZE_MAX) {
        prosper::gpu::GpuReplayFrame final_replay;
        if (!prosper::gpu::materialize_gpu_replay(final_capture, final_replay, error)) {
            std::fprintf(stderr, "gpu_replay: cannot materialize final bundle submit: %s\n",
                         error.c_str());
            return 2;
        }
        const size_t final_submit_index = bundle.submits.size() - 1;
        const auto selected =
            prosper::gpu::replay_tool::replay_bundle_output_target_after_operation(
                final_replay, final_submit_index, final_submit_index,
                prosper::tools::OperationIndex{output_target_after_operation},
                output_target_after_addr);
        if (!selected.applies_to_submit) {
            std::fprintf(stderr,
                         "gpu_replay: exact output selector did not apply to final bundle submit\n");
            return 2;
        }
        if (!plan_exact_output_target(final_replay, output_target_after_operation,
                                      output_target_after_addr, exact_bundle_output_target,
                                      final_metadata.submit_index))
            return 2;
    }
    for (const auto& [name, value] : final_capture.metadata.renderer_env)
        if (!set_environment(name, value)) {
            std::fprintf(stderr, "gpu_replay: cannot set %s\n", name.c_str()); return 2;
        }
    set_environment("PROSPER_RENDER_FIRST", "0");
    set_environment("PROSPER_RENDER_LAST", "2147483647");
    set_environment("PROSPER_GPU_REPLAY_RTT_SEEDS", "1");
    set_environment("PROSPER_GPU_REPLAY_DS_SEEDS", "1");
    if (!final_capsule_path.empty()) {
        set_environment("PROSPER_GPU_REPLAY_EXPORT_RTT", "1");
        set_environment("PROSPER_GPU_REPLAY_EXPORT_DS", "1");
    }
    prosper::frontend::register_live_renderer(".", false, g_wave_policy);
    final_capture = {};

    std::vector<BundleTarget> prior_targets;
    std::vector<uint8_t> final_pixels;
    prosper::gpu::replay_tool::OutputTarget selected_output_target;
    uint64_t temporal_resolved = 0, temporal_seeded = 0, temporal_bounded = 0, temporal_unresolved = 0;
    // A named submit the window excludes must say so HERE, before a multi-gigabyte replay, and must
    // not surface later as the generic "matched no draw" -- which would blame the selector for a
    // window the caller set with --bundle-tail / --bundle-through-submit. Same wrong-reason class
    // the probe exists to prevent.
    if (resource_override_requested && resource_override_submit_no &&
        std::none_of(bundle.submits.begin() + first_submit_index, bundle.submits.end(),
                     [&](const auto& submit) {
                         return submit.submit_index == resource_override_submit_no;
                     })) {
        std::fprintf(stderr,
                     "gpu_replay: --override-submit %llu is not in the replayed window "
                     "(submits %llu..%llu)\n",
                     (unsigned long long)resource_override_submit_no,
                     (unsigned long long)bundle.submits[first_submit_index].submit_index,
                     (unsigned long long)bundle.submits.back().submit_index);
        return 2;
    }
    // A requested override that never matches any draw must FAIL, not replay unmodified: a silent
    // no-op reproduces exactly the void comparison this feature exists to make impossible.
    bool resource_override_applied = false;
    uint64_t resource_override_extra_matches = 0;   // submits the bare selector ALSO matched
    uint64_t resource_override_submit_applied = 0;
    uint64_t resource_override_draw_index = 0;
    size_t resource_override_output_bytes = SIZE_MAX;   // output of the submit it applied to
    for (size_t i = first_submit_index; i < bundle.submits.size(); ++i) {
        prosper::gpu::GpuCaptureFile capture;
        if (!prosper::gpu::materialize_gpu_capture_bundle_submit(bundle, i, capture, error)) {
            std::fprintf(stderr, "gpu_replay: cannot reconstruct bundle submit %zu: %s\n",
                         i, error.c_str()); return 2;
        }
        prosper::gpu::GpuReplayFrame replay;
        if (!prosper::gpu::materialize_gpu_replay(capture, replay, error)) {
            std::fprintf(stderr, "gpu_replay: cannot materialize bundle submit %llu: %s\n",
                         static_cast<unsigned long long>(capture.metadata.submit_index), error.c_str());
            return 2;
        }
        // A resource override applies to the ONE submit that owns the selected draw. Every other
        // submit replays untouched, so the surrounding state a bundle exists to provide is intact --
        // which is the whole reason this is worth supporting here rather than on an extracted
        // capsule, where the isolated replay produces no output to compare at all.
        if (resource_override_requested) {
            // Probe FIRST, so "this submit does not contain the selected draw" (expected, silent)
            // is never confused with "it does and the override failed" (a real error). Applying
            // blind and treating any failure as a non-match reported a size mismatch as
            // "matched no draw" -- a reason naming the wrong problem, which sends the reader after
            // a draw that was there all along. Measured: a 33,177,600-byte replacement for a
            // binding whose captured span is 33,423,360.
            prosper::tools::ResourceOverrideTarget probe;
            std::string probe_error;
            const bool submit_named =
                resource_override_submit_no && capture.metadata.submit_index == resource_override_submit_no;
            const bool submit_eligible = !resource_override_submit_no || submit_named;
            const bool probe_matched = submit_eligible &&
                prosper::tools::find_resource_override_target(
                    replay, resource_override_selector, probe, probe_error);
            // A NAMED submit that does not match is definitionally an error: the caller said which
            // submit they meant. find_resource_override_target distinguishes six outcomes -- two of
            // them ("binding is ambiguous", "has no captured bytes") are real problems with a draw
            // that IS present -- and collapsing all six into a silent skip reproduces exactly the
            // wrong-reason reporting this block's first comment exists to prevent.
            if (submit_named && !probe_matched) {
                std::fprintf(stderr,
                             "gpu_replay: --override-submit %llu names a submit where the selector "
                             "does not resolve: %s\n",
                             static_cast<unsigned long long>(resource_override_submit_no),
                             probe_error.c_str());
                return 2;
            }
            // FIRST match only. Draw indices REPEAT across submits, so a bare DRAW:stage:BINDING
            // selector matches several -- applying to all of them silently overrides submits the
            // caller never named, and if a later one has a different captured span the run aborts
            // after the intended override already applied. Count the rest and say so, because an
            // ambiguous selector the tool silently resolved is a result nobody can attribute.
            if (probe_matched && resource_override_applied) {
                ++resource_override_extra_matches;
            } else if (probe_matched) {
                prosper::tools::AppliedResourceOverride applied;
                std::string override_error;
                if (!prosper::tools::apply_resource_override_file(
                        replay, resource_override_selector, resource_override_path, applied,
                        override_error)) {
                    std::fprintf(stderr,
                                 "gpu_replay: cannot override resource in submit %llu: %s\n",
                                 static_cast<unsigned long long>(capture.metadata.submit_index),
                                 override_error.c_str());
                    return 2;
                }
                resource_override_applied = true;
                resource_override_submit_applied = capture.metadata.submit_index;
                resource_override_draw_index = applied.selector.draw_index;
                // A sampled resource whose address has live-RTT/DS authority is bound from the
                // renderer's own image and the host_data decode path is bypassed entirely
                // (live_renderer.cpp has_live_rtt / has_ds_live), so rewriting the table entry
                // changes bytes the renderer never reads. Bundle replay deliberately seeds those
                // targets (PROSPER_GPU_REPLAY_RTT_SEEDS above), which makes this the EXPECTED case
                // for anything the bundle also produces -- a shadow map in a multi-submit bundle,
                // for instance. The [resource-override] line proves only that the table entry was
                // rewritten, so say plainly when that is likely to be all it proves.
                const uint64_t overridden_addr = applied.target.gpu_addr;
                const bool seeded_rtt = std::any_of(
                    capture.rtt_seeds.begin(), capture.rtt_seeds.end(),
                    [&](const auto& seed) { return seed.guest_addr == overridden_addr; });
                // Also consult targets EARLIER submits produced: the loop deliberately skips
                // restoring a seed for an address already in prior_targets because the renderer
                // owns the live version, so the capsule's own seed list alone understates which
                // addresses resolve through renderer authority.
                const bool renderer_produced = std::any_of(
                    prior_targets.begin(), prior_targets.end(),
                    [&](const auto& target) { return target.addr == overridden_addr; });
                const bool seeded_ds = std::any_of(
                    capture.ds_seeds.begin(), capture.ds_seeds.end(),
                    [&](const auto& seed) {
                        return seed.depth_read_base == overridden_addr ||
                               seed.depth_write_base == overridden_addr ||
                               seed.stencil_read_base == overridden_addr ||
                               seed.stencil_write_base == overridden_addr;
                    });
                if (seeded_rtt || seeded_ds || renderer_produced)
                    std::fprintf(stderr,
                                 "gpu_replay: WARNING 0x%llx is a %s target, so the renderer binds "
                                 "its own image and may never read the overridden bytes -- an "
                                 "unchanged result here is NOT evidence about this resource\n",
                                 (unsigned long long)overridden_addr,
                                 seeded_rtt          ? "seeded RTT"
                                 : seeded_ds         ? "seeded depth/stencil"
                                                     : "renderer-produced");
                std::fprintf(stderr,
                             "[resource-override] submit=%llu draw=%llu stage=%s binding=%u "
                             "addr=%016llx size=%llu original-hash=%016llx new-hash=%016llx\n",
                             static_cast<unsigned long long>(capture.metadata.submit_index),
                             static_cast<unsigned long long>(applied.selector.draw_index),
                             prosper::tools::resource_override_stage_name(applied.selector.stage),
                             applied.selector.binding,
                             static_cast<unsigned long long>(applied.target.gpu_addr),
                             static_cast<unsigned long long>(applied.target.captured_size),
                             static_cast<unsigned long long>(applied.original_hash),
                             static_cast<unsigned long long>(applied.replacement_hash));
            }
        }
        // Renderer metadata is submit-local. In particular, front-buffer identity changes when a
        // title rotates its VideoOut buffers inside a multi-frame bundle; applying only the final
        // manifest before the loop makes every earlier present select the wrong surface.
        for (const auto& [name, value] : capture.metadata.renderer_env)
            if (!set_environment(name, value)) {
                std::fprintf(stderr, "gpu_replay: cannot set %s for bundle submit %llu\n",
                             name.c_str(),
                             static_cast<unsigned long long>(capture.metadata.submit_index));
                return 2;
            }
        prosper::gpu::GpuDependencyGraph graph;
        if (!prosper::gpu::build_gpu_dependency_graph(replay, graph, error)) {
            std::fprintf(stderr, "gpu_replay: cannot graph bundle submit %llu: %s\n",
                         static_cast<unsigned long long>(capture.metadata.submit_index), error.c_str());
            return 2;
        }
        // Operation sources are semantic draw IDs; unrealized draws leave holes in the compact item vector.
        std::unordered_map<uint64_t, size_t> draw_item_by_index;
        for (size_t item_index = 0; item_index < replay.items.size(); ++item_index)
            draw_item_by_index[replay.items[item_index].draw_index] = item_index;
        size_t operation_limit = replay.operations.size();
        const auto exact_for_submit = output_target_after_operation != SIZE_MAX
            ? prosper::gpu::replay_tool::replay_bundle_output_target_after_operation(
                  replay, i, bundle.submits.size() - 1,
                  prosper::tools::OperationIndex{output_target_after_operation},
                  output_target_after_addr)
            : prosper::gpu::replay_tool::BundleOutputTargetAfterSelection{};
        if (exact_for_submit.applies_to_submit) {
            if (exact_for_submit.selection.status !=
                prosper::gpu::replay_tool::OutputTargetAfterStatus::Selected) {
                std::fprintf(stderr,
                             "gpu_replay: final bundle submit exact output plan changed after "
                             "preflight validation\n");
                return 2;
            }
            operation_limit = prosper::tools::raw(exact_for_submit.selection.target.operation_index) + 1;
        } else if (i + 1 < bundle.submits.size() && intermediate_target_width) {
            operation_limit = 0;
            for (size_t operation_index = 0; operation_index < replay.operations.size(); ++operation_index) {
                const auto& operation = replay.operations[operation_index];
                if (!operation.realized ||
                    operation.kind != prosper::gpu::SubmitOperationKind::Draw) continue;
                const auto item = draw_item_by_index.find(operation.source_index);
                if (item == draw_item_by_index.end()) continue;
                const auto& draw = replay.items[item->second];
                if (draw.color0_width == intermediate_target_width &&
                    draw.color0_height == intermediate_target_height)
                    operation_limit = operation_index + 1;
            }
            if (!operation_limit) {
                std::fprintf(stderr,
                             "gpu_replay: bundle submit %llu has no realized %ux%u target\n",
                             static_cast<unsigned long long>(capture.metadata.submit_index),
                             intermediate_target_width, intermediate_target_height);
                return 2;
            }
            for (const auto& leaf : graph.external_leaves) {
                if (leaf.first_future_writer == UINT32_MAX ||
                    leaf.consumer_operations.front() >= operation_limit ||
                    (leaf.access.resource_class != prosper::gpu::ResourceClass::Texture &&
                     leaf.access.resource_class != prosper::gpu::ResourceClass::StorageImage) ||
                    (leaf.access.width == intermediate_target_width &&
                     leaf.access.height == intermediate_target_height)) continue;
                std::fprintf(stderr,
                             "gpu_replay: refusing intermediate truncation at submit %llu: "
                             "temporal leaf op=%u is %ux%u, not %ux%u\n",
                             static_cast<unsigned long long>(capture.metadata.submit_index),
                             leaf.consumer_operations.front(), leaf.access.width, leaf.access.height,
                             intermediate_target_width, intermediate_target_height);
                return 2;
            }
        }
        std::vector<uint64_t> diagnostic_zero_seeds;
        if (i == first_submit_index && zero_boundary) {
            for (const auto& leaf : graph.external_leaves) {
                if (leaf.first_future_writer == UINT32_MAX || !leaf.access.addr ||
                    !leaf.access.width || !leaf.access.height ||
                    (leaf.access.resource_class != prosper::gpu::ResourceClass::Texture &&
                     leaf.access.resource_class != prosper::gpu::ResourceClass::StorageImage) ||
                    std::any_of(replay.rtt_seeds.begin(), replay.rtt_seeds.end(), [&](const auto& seed) {
                        return seed.guest_addr == leaf.access.addr;
                    })) continue;
                prosper::gpu::GpuCaptureRttSeed seed;
                seed.guest_addr = leaf.access.addr;
                seed.width = leaf.access.width; seed.height = leaf.access.height;
                const uint64_t seed_bytes = static_cast<uint64_t>(seed.width) * seed.height * 4;
                constexpr uint64_t kMaxDiagnosticSeedBytes = 1ull << 30;
                if (seed_bytes > kMaxDiagnosticSeedBytes || seed_bytes > SIZE_MAX) {
                    std::fprintf(stderr,
                                 "[gpureplay] skip oversized diagnostic zero seed addr=%016llx "
                                 "dims=%ux%u bytes=%llu\n",
                                 static_cast<unsigned long long>(seed.guest_addr), seed.width, seed.height,
                                 static_cast<unsigned long long>(seed_bytes));
                    continue;
                }
                seed.rgba.resize(static_cast<size_t>(seed_bytes), 0);
                replay.rtt_seeds.push_back(std::move(seed));
                diagnostic_zero_seeds.push_back(leaf.access.addr);
            }
            std::fprintf(stderr, "[gpureplay] diagnostic zero-boundary seeds=%zu\n",
                         diagnostic_zero_seeds.size());
        }
        for (const auto& leaf : graph.external_leaves) {
            if (leaf.first_future_writer == UINT32_MAX ||
                (leaf.access.resource_class != prosper::gpu::ResourceClass::Texture &&
                 leaf.access.resource_class != prosper::gpu::ResourceClass::StorageImage)) continue;
            auto seed = std::find_if(replay.rtt_seeds.begin(), replay.rtt_seeds.end(),
                [&](const auto& candidate) { return candidate.guest_addr == leaf.access.addr; });
            auto producer = std::find_if(prior_targets.rbegin(), prior_targets.rend(),
                [&](const auto& target) {
                    return ranges_overlap(leaf.access.addr, leaf.access.size, target.addr, target.size);
                });
            const char* stop = i == first_submit_index ? "configured-bound" : "unresolved-producer";
            uint64_t producer_submit = 0;
            if (producer != prior_targets.rend()) {
                stop = "included-producer"; producer_submit = producer->submit; ++temporal_resolved;
            } else if (seed != replay.rtt_seeds.end()) {
                stop = std::find(diagnostic_zero_seeds.begin(), diagnostic_zero_seeds.end(),
                                 leaf.access.addr) != diagnostic_zero_seeds.end()
                    ? "diagnostic-zero-seed" : "initialized-seed";
                ++temporal_seeded;
            } else {
                if (i == first_submit_index) ++temporal_bounded;
                else ++temporal_unresolved;
            }
            std::fprintf(stderr, "[gpureplay] frontier submit=%llu op=%u addr=%016llx dims=%ux%u "
                                 "stop=%s producer=%llu\n",
                         static_cast<unsigned long long>(capture.metadata.submit_index),
                         leaf.consumer_operations.front(),
                         static_cast<unsigned long long>(leaf.access.addr),
                         leaf.access.width, leaf.access.height, stop,
                         static_cast<unsigned long long>(producer_submit));
        }

        std::vector<prosper::gpu::GpuCaptureRttSeed> seeds;
        for (const auto& seed : replay.rtt_seeds)
            if (std::none_of(prior_targets.begin(), prior_targets.end(), [&](const auto& target) {
                    return target.addr == seed.guest_addr;
                })) seeds.push_back(seed);
        if (!prosper::gpu::restore_gpu_replay_ds_seeds(replay.ds_seeds, error)) {
            std::fprintf(stderr, "gpu_replay: cannot restore bundle DS seeds: %s\n", error.c_str());
            return 2;
        }
        bool final_capsule_prepared = false;
        size_t final_cache_surfaces = 0, final_required = 0;
        size_t final_exported = 0, final_refreshed = 0, final_migrated_failures = 0;
        uint64_t final_ds_snapshot_bytes = 0;
        if (i + 1 == bundle.submits.size() && !final_capsule_path.empty()) {
            std::unordered_set<uint64_t> required;
            for (const auto& leaf : graph.external_leaves) {
                if (leaf.first_future_writer == UINT32_MAX ||
                    (leaf.access.resource_class != prosper::gpu::ResourceClass::Texture &&
                     leaf.access.resource_class != prosper::gpu::ResourceClass::StorageImage)) continue;
                required.insert(leaf.access.addr);
            }
            std::vector<prosper::gpu::GpuCaptureRttSeed> snapshot;
            if (!prosper::gpu::read_all_gpu_capture_rtt_seeds(snapshot, error)) {
                std::fprintf(stderr, "gpu_replay: cannot snapshot final RTT cache: %s\n",
                             error.c_str());
                return 2;
            }
            for (auto& seed : snapshot) {
                const uint64_t addr = seed.guest_addr;
                auto existing = std::find_if(capture.rtt_seeds.begin(), capture.rtt_seeds.end(),
                    [&](const auto& candidate) { return candidate.guest_addr == addr; });
                if (existing == capture.rtt_seeds.end()) {
                    capture.rtt_seeds.push_back(std::move(seed));
                    ++final_exported;
                } else {
                    *existing = std::move(seed);
                    ++final_refreshed;
                }
            }
            for (uint64_t addr : required)
                if (std::none_of(capture.rtt_seeds.begin(), capture.rtt_seeds.end(),
                    [&](const auto& seed) { return seed.guest_addr == addr; })) {
                    std::fprintf(stderr,
                                 "gpu_replay: final RTT snapshot lacks required temporal seed %016llx\n",
                                 static_cast<unsigned long long>(addr));
                    return 2;
                }
            std::vector<prosper::gpu::GpuCaptureDsSeed> ds_snapshot;
            if (!prosper::gpu::read_all_gpu_capture_ds_seeds(ds_snapshot, error)) {
                std::fprintf(stderr, "gpu_replay: cannot snapshot final DS cache: %s\n",
                             error.c_str());
                return 2;
            }
            for (const auto& seed : ds_snapshot)
                final_ds_snapshot_bytes += seed.depth.size() + seed.stencil.size();
            capture.ds_seeds = std::move(ds_snapshot);
            if (!capture.failure_diagnostics_available) {
                for (const auto& operation : capture.operations) {
                    if (operation.realized) continue;
                    prosper::gpu::GpuCapturedOperationFailure failure;
                    failure.kind = operation.kind;
                    failure.source_index = operation.source_index;
                    failure.command_order = operation.command_order;
                    failure.reason = prosper::gpu::RealizationFailureReason::Unknown;
                    capture.failure_diagnostics.push_back(std::move(failure));
                    ++final_migrated_failures;
                }
                capture.failure_diagnostics_available = true;
            }
            for (const char* name : {"PROSPER_DS_GUEST_WRITE_INVALIDATE",
                                     "PROSPER_GPU_REPLAY_LEGACY_HTILE_BEFORE_STENCIL"}) {
                const char* value = std::getenv(name);
                if (!value) continue;
                auto existing = std::find_if(capture.metadata.renderer_env.begin(),
                                             capture.metadata.renderer_env.end(),
                    [&](const auto& entry) { return entry.first == name; });
                if (existing == capture.metadata.renderer_env.end())
                    capture.metadata.renderer_env.emplace_back(name, value);
                else
                    existing->second = value;
            }
            final_cache_surfaces = snapshot.size(); final_required = required.size();
            final_capsule_prepared = true;
        }
        if (!prosper::gpu::restore_gpu_replay_rtt_seeds(seeds, error)) {
            std::fprintf(stderr, "gpu_replay: cannot restore bundle RTT seeds: %s\n", error.c_str());
            return 2;
        }
        // Guard 1 proves the selector MATCHED, not that the overridden draw RAN. operation_limit is
        // computed above and can truncate that draw out of the executed prefix (--output-target-after,
        // intermediate-target truncation on non-final submits). A run where the draw
        // never executes would otherwise report success with an unmodified image: exactly the void
        // comparison the match guard claims to make impossible.
        if (resource_override_applied &&
            capture.metadata.submit_index == resource_override_submit_applied) {
            // By DRAW index, not item index. An operation's source_index is the semantic draw
            // ordinal; replay.items holds only REALIZED draws, so an unrealized draw leaves a hole
            // and the two diverge. Matching on the item index silently resolved to an EARLIER
            // draw's operation, so a truncated prefix looked executed and the guard never fired --
            // reintroducing the void comparison it exists to prevent. Invisible in the GTA V
            // evidence because that submit realized all 30 operations, where the two coincide.
            // replay_operation_index_for_draw() also filters on `realized`, which the hand-rolled
            // loop did not.
            const prosper::tools::OperationIndex overridden_operation =
                prosper::tools::replay_operation_index_for_draw(
                    replay, prosper::tools::DrawIndex{resource_override_draw_index});
            if (overridden_operation == prosper::tools::kNoOperationIndex ||
                prosper::tools::raw(overridden_operation) >= operation_limit)
                std::fprintf(stderr,
                             "gpu_replay: WARNING the overridden draw (%llu) is NOT in this "
                             "submit's executed prefix (%llu of %llu operations), so it cannot "
                             "affect the result -- any comparison against another arm is VOID\n",
                             (unsigned long long)resource_override_draw_index,
                             (unsigned long long)operation_limit,
                             (unsigned long long)replay.operations.size());
        }
        final_pixels = execute_frame(replay, false, operation_limit);
        if (exact_for_submit.applies_to_submit &&
            !read_exact_output_target(exact_bundle_output_target, final_pixels,
                                      capture.metadata.submit_index))
            return 2;
        if (output_target_width) {
            const auto target = prosper::gpu::replay_tool::replay_last_target_matching_extent(
                replay, output_target_width, output_target_height, operation_limit);
            if (target) selected_output_target = target;
        }
        if (final_capsule_prepared) {
            if (final_pixels.empty()) {
                std::fprintf(stderr, "gpu_replay: final submit produced no checkpoint oracle\n");
                return 2;
            }
            capture.expected_output_valid = true;
            capture.expected_output_bytes = final_pixels.size();
            capture.expected_output_hash = prosper::gpu::gpu_capture_hash(final_pixels);
            if (!prosper::gpu::write_gpu_capture(final_capsule_path, capture, error)) {
                std::fprintf(stderr, "gpu_replay: cannot write final seeded capsule: %s\n",
                             error.c_str());
                return 2;
            }
            std::fprintf(stderr,
                         "[gpureplay] exported final seeded capsule cache-surfaces=%zu required=%zu "
                         "new-seeds=%zu refreshed=%zu total-seeds=%zu DS-seeds=%zu DS-bytes=%llu "
                         "migrated-failures=%zu oracle=%016llx/%llu -> %s\n",
                         final_cache_surfaces, final_required, final_exported, final_refreshed,
                         capture.rtt_seeds.size(), capture.ds_seeds.size(),
                         static_cast<unsigned long long>(final_ds_snapshot_bytes),
                         final_migrated_failures,
                         static_cast<unsigned long long>(capture.expected_output_hash),
                         static_cast<unsigned long long>(capture.expected_output_bytes),
                         final_capsule_path.c_str());
        }
        for (size_t operation_index = 0; operation_index < operation_limit; ++operation_index) {
            const auto& operation = replay.operations[operation_index];
            if (!operation.realized ||
                operation.kind != prosper::gpu::SubmitOperationKind::Draw) continue;
            const auto item = draw_item_by_index.find(operation.source_index);
            if (item == draw_item_by_index.end()) continue;
            const auto& draw = replay.items[item->second];
            for (const auto& target : draw.color_targets)
                if (target.base && target.width && target.height)
                    prior_targets.push_back({target.base,
                        static_cast<uint64_t>(target.width) * target.height * 4,
                        capture.metadata.submit_index});
        }
        // Per-submit, because `final_pixels` is reassigned every iteration: testing it after the
        // loop asks about the LAST submit, while the override may have applied to any earlier one.
        // The documented trap (an overridden submit reporting output_bytes=0) would then be
        // detected only in the coincidence that it happened to be last.
        if (resource_override_applied &&
            capture.metadata.submit_index == resource_override_submit_applied)
            resource_override_output_bytes = final_pixels.size();
        std::fprintf(stderr, "[gpureplay] bundle-submit=%llu operations=%zu/%zu output_bytes=%zu hash=%016llx\n",
                     static_cast<unsigned long long>(capture.metadata.submit_index),
                     operation_limit, replay.operations.size(), final_pixels.size(),
                     static_cast<unsigned long long>(prosper::gpu::gpu_capture_hash(final_pixels)));
    }
    if (resource_override_requested && !resource_override_applied) {
        std::fprintf(stderr,
                     "gpu_replay: --override-resource matched no draw in any replayed submit; "
                     "nothing was overridden and this replay is NOT an override arm\n");
        return 2;
    }
    // An override that fired over an EMPTY output is the trap this feature exists to remove: the
    // "[resource-override]" line proves the lever moved, which is exactly the reassurance that stops
    // a reader checking whether there was anything for it to move. Two arms both producing no bytes
    // compare equal for a reason that has nothing to do with the substituted resource.
    // An ambiguous selector the tool resolved on the caller's behalf is a result nobody can
    // attribute, so name it rather than leaving the reader to assume the only match was theirs.
    if (resource_override_extra_matches)
        std::fprintf(stderr,
                     "gpu_replay: WARNING --override-resource also matched %llu later submit(s); "
                     "only submit %llu was overridden. Pass --override-submit N to choose\n",
                     (unsigned long long)resource_override_extra_matches,
                     (unsigned long long)resource_override_submit_applied);
    // The overridden SUBMIT's own output, not the run's last. A submit that realizes its operations
    // and emits zero bytes has nothing for an override to change, so two arms compare equal for a
    // reason that has nothing to do with the substituted resource -- and the "[resource-override]"
    // line above proves the lever moved, which is exactly the reassurance that stops a reader
    // asking whether there was anything for it to move.
    // A NOTE, not a verdict. That the overridden submit emitted no image of its own does NOT mean it
    // cannot affect the run: its draws write renderer-owned targets that later submits sample, which
    // is the whole reason a bundle exists -- and is what this file's own seed-skip logic and the
    // renderer-authority warning above both assert. Rounds 2 and 3 stated it as VOID and were wrong
    // in the same way twice: the quantity measured here is the overridden SUBMIT's pixels, while the
    // run's result is the LAST submit's, and those coincide only when the override lands on the last
    // submit. The VOID verdict now lives below, on the run's actual result.
    if (resource_override_applied && resource_override_output_bytes == 0)
        std::fprintf(stderr,
                     "[gpureplay] note: submit %llu (draw %llu) emitted 0 output bytes of its own; "
                     "its contribution can reach the result only through live targets a later "
                     "submit samples\n",
                     (unsigned long long)resource_override_submit_applied,
                     (unsigned long long)resource_override_draw_index);
    std::fprintf(stderr, "[gpureplay] closure temporal-resolved=%llu seeded=%llu bounded=%llu "
                         "unresolved=%llu\n",
                 static_cast<unsigned long long>(temporal_resolved),
                 static_cast<unsigned long long>(temporal_seeded),
                 static_cast<unsigned long long>(temporal_bounded),
                 static_cast<unsigned long long>(temporal_unresolved));
    if (output_target_width) {
        if (!selected_output_target) {
            std::fprintf(stderr, "gpu_replay: bundle prefix has no realized %ux%u color target\n",
                         output_target_width, output_target_height);
            return 2;
        }
        prosper::gpu::LiveTargetSnapshot snapshot;
        if (!prosper::gpu::read_live_render_target(selected_output_target.guest_addr, snapshot) ||
            snapshot.width != output_target_width || snapshot.height != output_target_height) {
            std::fprintf(stderr,
                         "gpu_replay: cannot read selected %ux%u target addr=%016llx draw=%llu\n",
                         output_target_width, output_target_height,
                         static_cast<unsigned long long>(selected_output_target.guest_addr),
                         static_cast<unsigned long long>(selected_output_target.draw_index));
            return 2;
        }
        final_pixels = inspect_live_target(snapshot);
        if (final_pixels.size() != static_cast<uint64_t>(output_target_width) *
                                   output_target_height * 4) {
            std::fprintf(stderr,
                         "gpu_replay: cannot convert selected %ux%u target addr=%016llx\n",
                         output_target_width, output_target_height,
                         static_cast<unsigned long long>(selected_output_target.guest_addr));
            return 2;
        }
        std::fprintf(stderr,
                     "[gpureplay] selected output target=%ux%u addr=%016llx draw=%llu "
                     "output_bytes=%zu hash=%016llx\n",
                     output_target_width, output_target_height,
                     static_cast<unsigned long long>(selected_output_target.guest_addr),
                     static_cast<unsigned long long>(selected_output_target.draw_index),
                     final_pixels.size(),
                     static_cast<unsigned long long>(prosper::gpu::gpu_capture_hash(final_pixels)));
    }
    const uint32_t dump_width = exact_bundle_output_target
        ? exact_bundle_output_target.width
        : output_target_width ? output_target_width : final_metadata.width;
    const uint32_t dump_height = exact_bundle_output_target
        ? exact_bundle_output_target.height
        : output_target_height ? output_target_height : final_metadata.height;
    // THE run's result, after every channel has resolved into final_pixels. Both target modes
    // `return 2` when they cannot produce bytes, so an empty result here means the replay genuinely
    // produced nothing and any comparison against another arm is void regardless of channel.
    if (resource_override_applied && final_pixels.empty())
        std::fprintf(stderr,
                     "gpu_replay: WARNING the replay produced no IMAGE result, so comparing this "
                     "run's output against another arm is VOID, not negative (the per-submit "
                     "bundle-submit hashes above are still comparable)\n");
    if (output_path && !final_pixels.empty() &&
        !prosper::test::dump_bmp(output_path, final_pixels,
                                 dump_width, dump_height)) {
        std::fprintf(stderr, "gpu_replay: cannot write %s\n", output_path); return 2;
    }
    // The oracle describes the UNMODIFIED frame, so an applied override invalidates it by
    // construction -- and comparing against it anyway inverts the exit code with respect to the arm
    // this feature exists to produce: an override that genuinely changes the image would exit 1
    // "mismatch" while one that changes nothing exits 0. A scripted A/B would read the successful
    // case as a tool failure. `--allow-mismatch` is documented for intentional input changes
    // (tools/gpu_replay/README.md) but was accepted and ignored on this path.
    // An EMPTY result is never explained by substituting bytes, so it must not be absorbed by the
    // override waiver: that would turn a genuine replay failure (pre-PR rc=1) into a silent rc=0.
    // The waiver covers "the image legitimately differs from the oracle", not "there is no image".
    const bool oracle_expected_to_differ =
        (resource_override_applied || allow_mismatch) && !final_pixels.empty();
    if (!output_target_width && !exact_bundle_output_target && expected_output_valid &&
        (final_pixels.size() != expected_output_bytes ||
         prosper::gpu::gpu_capture_hash(final_pixels) != expected_output_hash)) {
        if (!oracle_expected_to_differ) {
            std::fprintf(stderr, "gpu_replay: bundle output mismatch\n"); return 1;
        }
        std::fprintf(stderr,
                     "[gpureplay] bundle output differs from the capture oracle, as expected (%s)\n",
                     resource_override_applied ? "an override was applied" : "--allow-mismatch");
    }
    return 0;
}

// Only these terminal report commands can take the opaque observation endpoint. Any
// other option, including future options, retains strict materialization.
bool capture_observation_command(int argc, char** argv) {
    bool terminal_report = false;
    size_t inputs = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--inspect-only" || arg == "--validate" || arg == "--graph") {
            terminal_report = true;
        } else if (arg == "--graph-json" && i + 1 < argc) {
            terminal_report = true;
            ++i;
        } else if (arg == "--inspect") {
            // --inspect alone still renders; a separate terminal report is required.
        } else if (!arg.empty() && arg.front() != '-') {
            ++inputs;
        } else {
            return false;
        }
    }
    return terminal_report && inputs == 1;
}

} // namespace

namespace prosper::gpu {

// Trusted report adapters have no runtime-frame getter or promotion endpoint.
class GpuCaptureObservationReports {
public:
    static void summary(const GpuCaptureObservation& observation, size_t shader_count,
                        bool metadata_only) {
        print_frame_summary(observation.normalized_, shader_count, metadata_only);
        std::fprintf(stderr,
                     "[gpureplay] capture observation; execution admission not evaluated\n");
    }
    static void inspect(const GpuCaptureObservation& observation) {
        inspect_frame(observation.normalized_, observation.format_version_);
    }
    static bool validate_descriptors(const GpuCaptureObservation& observation) {
        bool valid = true;
        for (size_t i = 0; i < observation.pending_stages_.size(); ++i) {
            const auto& pending = observation.pending_stages_[i];
            const auto& draw = observation.normalized_.items[i];
            for (bool vertex : {true, false}) {
                const auto& words = vertex ? draw.vs : draw.fs;
                const auto* table = vertex ? draw.vrt.get() : draw.prt.get();
                const auto* name = vertex ? "VS" : "PS";
                if (words.empty()) {
                    std::printf(
                        "draw[%llu] %s descriptor validation unavailable: %s stored stage\n",
                        static_cast<unsigned long long>(draw.draw_index), name,
                        (vertex ? pending.vertex : pending.fragment) ? "captured pending"
                                                                     : "missing");
                    valid = false;
                    continue;
                }
                valid &= validate_stored_stage(
                    "draw", draw.draw_index, i, name, words, table, vertex ? 0 : 1,
                    vertex ? SpirvShaderStage::Vertex : SpirvShaderStage::Fragment);
            }
        }
        for (size_t i = 0; i < observation.normalized_.computes.size(); ++i) {
            const auto& compute = observation.normalized_.computes[i];
            if (compute.spirv.empty()) {
                std::printf(
                    "compute[%llu] CS descriptor validation unavailable: missing stored stage\n",
                    static_cast<unsigned long long>(compute.dispatch_index));
                valid = false;
                continue;
            }
            valid &=
                validate_stored_stage("compute", compute.dispatch_index, i, "CS", compute.spirv,
                                      compute.resources.get(), 0, SpirvShaderStage::Compute);
        }
        return valid;
    }
    static void graph(const GpuCaptureObservation& observation, const GpuDependencyGraph& graph) {
        print_graph(graph, observation.normalized_);
    }
};

}   // namespace prosper::gpu

// MinGW's UCRT headers have no setenv/unsetenv, so gpu_replay did not COMPILE on Windows --
// which is why it was Linux-only. Same shape tools/screenshot/screenshot.cpp already uses.
// `_putenv_s(name, "")` is the documented Win32 way to remove a variable.
static bool set_environment(const char* name, const char* value) {
#ifdef _WIN32
    return _putenv_s(name, value) == 0;
#else
    return setenv(name, value, 1) == 0;
#endif
}

static bool clear_environment(const char* name) {
#ifdef _WIN32
    return _putenv_s(name, "") == 0;
#else
    return unsetenv(name) == 0;
#endif
}

int main(int argc, char** argv) {
    // This process has no guest mapping table: it compares guest addresses as addresses (#4619).
    prosper::guest_addresses_name_memory() = true;
    bool inspect = false, inspect_only = false, validate_only = false, allow_mismatch = false;
    bool recompile_raw = false;
    bool graph_only = false, bundle_zero_boundary = false, bundle_ds_summary = false;
    bool legacy_htile_before_stencil = false, draw_with_compute_prefix = false;
    bool require_post_change = false, expected_post_hash_set = false;
    uint64_t expected_post_hash = 0;
    size_t bundle_tail = 0;
    uint64_t bundle_through_submit_no = 0;
    uint32_t bundle_intermediate_target_width = 0, bundle_intermediate_target_height = 0;
    uint32_t bundle_output_target_width = 0, bundle_output_target_height = 0;
    bool draw_selected = false;
    uint64_t draw_first = 0, draw_last = 0;
    int through_operation = -1;
    prosper::gpu::replay_tool::VolumeTargetDump volume_dump;
    size_t output_target_after_operation = SIZE_MAX;
    uint64_t output_target_after_addr = 0;
    int compute_only = -1;
    std::string draw_steps_prefix;     // --draw-steps PREFIX: filmstrip of the composite per operation-step
    int draw_steps_every = 0;          // --draw-steps-every N (0 = auto ~30 frames)
    uint32_t draw_steps_target_w = 0, draw_steps_target_h = 0;   // --draw-steps-target WxH (0 = any target)
    uint32_t warmup_repeats = 0;
    std::string dump_spec, dump_path, shader_spec, shader_path;
    std::string compute_shader_spec, compute_shader_path;
    std::string compute_raw_spec, compute_raw_path;
    std::string compute_override_spec, compute_override_path;
    uint64_t fragment_override_draw = 0;
    bool fragment_override_requested = false;
    std::string fragment_override_path;
    bool resource_override_requested = false;
    uint64_t resource_override_submit_no = 0;   // 0 = first matching submit (legacy behaviour)
    prosper::tools::ResourceOverrideSelector resource_override_selector;
    std::string resource_override_path;
    bool compute_resource_override_requested = false;
    prosper::tools::ComputeResourceOverrideSelector compute_resource_override_selector;
    std::string compute_resource_override_path;
    std::string compute_resource_spec, compute_resource_path;
    std::string post_compute_resource_spec, post_compute_resource_path;
    bool post_compute_dump_requested = false;
    bool post_compute_unverified = false;
    std::string failed_shader_spec, failed_shader_path;
    bool failed_resource_requested = false;
    std::string failed_resource_spec, failed_resource_path;
    std::string retry_failed_chain_spec, retry_failed_stage_spec;
    std::string probe_ngg_workgroup_s3_spec;
    bool probe_ngg_packed_offsets = false;
    bool probe_ngg_full_four_wave = false;
    bool probe_ngg_native_wave64 = false;
    uint32_t probe_ngg_trace_pc = UINT32_MAX;
    uint32_t probe_ngg_trace_vgpr = UINT32_MAX;
    std::string retry_failed_stage_spv_path;
    std::string retry_failed_chain_spv_path;
    std::string list_resources_spec;   // #2373
    std::string realized_shader_spec, realized_shader_path;
    std::string rtt_seed_path;
    std::string rtt_seed_raw_path;
    std::string graph_json_path, prepend_path;
    std::string bundle_path, bundle_compact_path;
    std::string bundle_final_capsule_path;
    std::string bundle_extract_submit_path;
    uint64_t bundle_extract_submit_no = 0;
    uint64_t bundle_find_ds_addr = 0;
    uint64_t rtt_seed_addr = 0;
    uint64_t rtt_seed_raw_addr = 0;
    uint64_t rtt_seed_override_addr = 0;
    std::string rtt_seed_override_path;
    std::vector<const char*> positional;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--inspect") inspect = true;
        else if (std::string(argv[i]) == "--inspect-only") inspect = inspect_only = true;
        else if (std::string(argv[i]) == "--validate") validate_only = true;
        else if (std::string(argv[i]) == "--graph") graph_only = true;
        else if (std::string(argv[i]) == "--graph-json" && i + 1 < argc) {
            graph_only = true; graph_json_path = argv[++i];
        }
        else if (std::string(argv[i]) == "--allow-mismatch") allow_mismatch = true;
        else if (std::string(argv[i]) == "--recompile-raw") recompile_raw = true;
        else if (std::string(argv[i]) == "--live-wave-policy")
            g_wave_policy = prosper::gpu::FragmentWavePolicy::ProvenVotes;
        else if (std::string(argv[i]) == "--legacy-htile-before-stencil")
            legacy_htile_before_stencil = true;
        else if (std::string(argv[i]) == "--bundle" && i + 1 < argc) bundle_path = argv[++i];
        else if (std::string(argv[i]) == "--bundle-zero-boundary") bundle_zero_boundary = true;
        else if (std::string(argv[i]) == "--bundle-ds-summary") bundle_ds_summary = true;
        else if (std::string(argv[i]) == "--bundle-compact" && i + 1 < argc)
            bundle_compact_path = argv[++i];
        else if (std::string(argv[i]) == "--bundle-tail" && i + 1 < argc) {
            char* end = nullptr;
            const unsigned long long value = std::strtoull(argv[++i], &end, 0);
            if (!end || *end || !value || value > SIZE_MAX) { usage(argv[0]); return 2; }
            bundle_tail = static_cast<size_t>(value);
        }
        else if (std::string(argv[i]) == "--bundle-through-submit" && i + 1 < argc) {
            char* end = nullptr;
            bundle_through_submit_no = std::strtoull(argv[++i], &end, 0);
            if (!end || *end || !bundle_through_submit_no) { usage(argv[0]); return 2; }
        }
        else if (std::string(argv[i]) == "--bundle-intermediate-through-target" && i + 1 < argc) {
            unsigned width = 0, height = 0; char tail = 0;
            if (std::sscanf(argv[++i], "%ux%u%c", &width, &height, &tail) != 2 ||
                !width || !height) { usage(argv[0]); return 2; }
            bundle_intermediate_target_width = width;
            bundle_intermediate_target_height = height;
        }
        else if (std::string(argv[i]) == "--bundle-output-target" && i + 1 < argc) {
            unsigned width = 0, height = 0; char tail = 0;
            if (std::sscanf(argv[++i], "%ux%u%c", &width, &height, &tail) != 2 ||
                !width || !height) { usage(argv[0]); return 2; }
            bundle_output_target_width = width;
            bundle_output_target_height = height;
        }
        else if (std::string(argv[i]) == "--bundle-final-capsule" && i + 1 < argc)
            bundle_final_capsule_path = argv[++i];
        else if (std::string(argv[i]) == "--bundle-extract-submit" && i + 2 < argc) {
            char* end = nullptr;
            bundle_extract_submit_no = std::strtoull(argv[++i], &end, 0);
            if (!end || *end || !bundle_extract_submit_no) { usage(argv[0]); return 2; }
            bundle_extract_submit_path = argv[++i];
        }
        else if (std::string(argv[i]) == "--bundle-find-ds" && i + 1 < argc) {
            char* end = nullptr;
            bundle_find_ds_addr = std::strtoull(argv[++i], &end, 0);
            if (!end || *end || !bundle_find_ds_addr) { usage(argv[0]); return 2; }
        }
        else if (std::string(argv[i]) == "--prepend" && i + 1 < argc) prepend_path = argv[++i];
        else if (std::string(argv[i]) == "--draw" && i + 1 < argc) {
            draw_selected = prosper::gpu::parse_diagnostic_draw_range(
                argv[++i], draw_first, draw_last);
            if (!draw_selected) { usage(argv[0]); return 2; }
        }
        else if (std::string(argv[i]) == "--draw-with-compute-prefix")
            draw_with_compute_prefix = true;
        else if (std::string(argv[i]) == "--draw-steps" && i + 1 < argc)
            draw_steps_prefix = argv[++i];
        else if (std::string(argv[i]) == "--draw-steps-every" && i + 1 < argc) {
            char* end = nullptr;
            const long value = std::strtol(argv[++i], &end, 0);
            if (!end || *end || value <= 0 || value > INT_MAX) { usage(argv[0]); return 2; }
            draw_steps_every = static_cast<int>(value);
        }
        else if (std::string(argv[i]) == "--draw-steps-target" && i + 1 < argc) {
            if (std::sscanf(argv[++i], "%ux%u", &draw_steps_target_w, &draw_steps_target_h) != 2 ||
                !draw_steps_target_w || !draw_steps_target_h) { usage(argv[0]); return 2; }
        }
        else if (std::string(argv[i]) == "--through-operation" && i + 1 < argc) {
            char* end = nullptr;
            const long value = std::strtol(argv[++i], &end, 0);
            if (!end || *end || value < 0 || value > INT_MAX) { usage(argv[0]); return 2; }
            through_operation = static_cast<int>(value);
        }
        else if (std::string(argv[i]) == "--output-target-after" && i + 1 < argc) {
            const char* spec = argv[++i];
            char* operation_end = nullptr;
            errno = 0;
            const unsigned long long operation = std::strtoull(spec, &operation_end, 0);
            if (*spec == '-' || errno == ERANGE || !operation_end || operation_end == spec ||
                *operation_end != ':' || operation >= SIZE_MAX) {
                usage(argv[0]); return 2;
            }
            const char* address_begin = operation_end + 1;
            char* address_end = nullptr;
            errno = 0;
            const unsigned long long address =
                std::strtoull(address_begin, &address_end, 0);
            if (*address_begin == '-' || errno == ERANGE || !address_end ||
                address_end == address_begin ||
                *address_end || !address) {
                usage(argv[0]); return 2;
            }
            output_target_after_operation = static_cast<size_t>(operation);
            output_target_after_addr = static_cast<uint64_t>(address);
        }
        else if (std::string(argv[i]) == "--native-texel" && i + 1 < argc) {
            const char* spec = argv[++i];
            char* x_end = nullptr;
            errno = 0;
            const unsigned long x = std::strtoul(spec, &x_end, 10);
            if (*spec == '-' || errno == ERANGE || x_end == spec || *x_end != ',' ||
                x > UINT32_MAX) {
                usage(argv[0]); return 2;
            }
            const char* y_begin = x_end + 1;
            char* y_end = nullptr;
            errno = 0;
            const unsigned long y = std::strtoul(y_begin, &y_end, 10);
            if (*y_begin == '-' || errno == ERANGE || y_end == y_begin || *y_end ||
                y > UINT32_MAX) {
                usage(argv[0]); return 2;
            }
            g_native_texel_points.push_back(
                {static_cast<uint32_t>(x), static_cast<uint32_t>(y)});
        }
        else if (std::string(argv[i]) == "--compute-only" && i + 1 < argc) {
            char* end = nullptr;
            const long value = std::strtol(argv[++i], &end, 0);
            if (!end || *end || value < 0 || value > INT_MAX) { usage(argv[0]); return 2; }
            compute_only = static_cast<int>(value);
        }
        else if (std::string(argv[i]) == "--warmup-repeats" && i + 1 < argc) {
            char* end = nullptr;
            const unsigned long value = std::strtoul(argv[++i], &end, 0);
            if (!end || *end || !value || value > 1024) { usage(argv[0]); return 2; }
            warmup_repeats = static_cast<uint32_t>(value);
        }
        else if (std::string(argv[i]) == "--list-resources" && i + 1 < argc)
            list_resources_spec = argv[++i];   // #2373
        else if (std::string(argv[i]) == "--dump-resource" && i + 2 < argc) {
            dump_spec = argv[++i]; dump_path = argv[++i];
        }
        else if (std::string(argv[i]) == "--override-resource" && i + 2 < argc) {
            if (resource_override_requested) {
                std::fprintf(stderr, "gpu_replay: duplicate --override-resource\n");
                return 2;
            }
            const char* selector = argv[++i];
            if (!prosper::tools::parse_resource_override_selector(
                    selector, resource_override_selector)) {
                std::fprintf(stderr, "gpu_replay: invalid resource override selector %s\n",
                             selector);
                return 2;
            }
            resource_override_path = argv[++i];
            resource_override_requested = true;
        }
        else if (std::string(argv[i]) == "--dump-rtt-seed" && i + 2 < argc) {
            char* end = nullptr;
            rtt_seed_addr = std::strtoull(argv[++i], &end, 0);
            if (!end || *end || !rtt_seed_addr) { usage(argv[0]); return 2; }
            rtt_seed_path = argv[++i];
        }
        else if (std::string(argv[i]) == "--dump-rtt-seed-raw" && i + 2 < argc) {
            if (rtt_seed_raw_addr ||
                !prosper::gpu::parse_diagnostic_uint64(argv[++i], rtt_seed_raw_addr) ||
                !rtt_seed_raw_addr) {
                usage(argv[0]); return 2;
            }
            rtt_seed_raw_path = argv[++i];
            if (rtt_seed_raw_path.empty()) { usage(argv[0]); return 2; }
        }
        else if (std::string(argv[i]) == "--override-rtt-seed" && i + 2 < argc) {
            if (rtt_seed_override_addr ||
                !prosper::gpu::parse_diagnostic_uint64(argv[++i], rtt_seed_override_addr) ||
                !rtt_seed_override_addr) {
                usage(argv[0]); return 2;
            }
            rtt_seed_override_path = argv[++i];
        }
        else if (std::string(argv[i]) == "--override-fragment-spv" && i + 2 < argc) {
            if (fragment_override_requested ||
                !prosper::gpu::parse_diagnostic_draw_id(argv[++i], fragment_override_draw)) {
                usage(argv[0]); return 2;
            }
            fragment_override_path = argv[++i];
            fragment_override_requested = true;
        }
        else if (std::string(argv[i]) == "--dump-shader" && i + 2 < argc) {
            shader_spec = argv[++i]; shader_path = argv[++i];
        }
        // #3372: --dump-shader-raw is the spelling that matches the --dump-compute /
        // --dump-compute-raw pair, where -raw already means "the guest RDNA2 that fed it".
        // --dump-realized-shader keeps working: it is cited in docs/ and in existing scripts.
        else if ((std::string(argv[i]) == "--dump-shader-raw" ||
                  std::string(argv[i]) == "--dump-realized-shader") && i + 2 < argc) {
            realized_shader_spec = argv[++i]; realized_shader_path = argv[++i];
        }
        else if (std::string(argv[i]) == "--dump-compute" && i + 2 < argc) {
            compute_shader_spec = argv[++i]; compute_shader_path = argv[++i];
        }
        else if (std::string(argv[i]) == "--dump-compute-raw" && i + 2 < argc) {
            compute_raw_spec = argv[++i]; compute_raw_path = argv[++i];
        }
        else if (std::string(argv[i]) == "--dump-failed-resource" && i + 2 < argc) {
            failed_resource_requested = true;
            failed_resource_spec = argv[++i]; failed_resource_path = argv[++i];
        }
        else if (std::string(argv[i]) == "--override-compute-spv" && i + 2 < argc) {
            compute_override_spec = argv[++i]; compute_override_path = argv[++i];
        }
        else if (std::string(argv[i]) == "--dump-compute-resource" && i + 2 < argc) {
            compute_resource_spec = argv[++i]; compute_resource_path = argv[++i];
        }
        else if (std::string(argv[i]) == "--override-compute-resource" && i + 2 < argc) {
            if (compute_resource_override_requested) {
                std::fprintf(stderr, "gpu_replay: duplicate --override-compute-resource\n");
                return 2;
            }
            const char* selector = argv[++i];
            if (!prosper::tools::parse_compute_resource_override_selector(
                    selector, compute_resource_override_selector)) {
                std::fprintf(stderr,
                             "gpu_replay: invalid compute resource override selector %s\n",
                             selector);
                return 2;
            }
            compute_resource_override_path = argv[++i];
            compute_resource_override_requested = true;
        } else if (std::string(argv[i]) == "--dump-volume-target" && i + 2 < argc) {
            volume_dump.address = std::strtoull(argv[++i], nullptr, 16);
            volume_dump.path = argv[++i];
        } else if (std::string(argv[i]) == "--dump-post-compute-resource" && i + 2 < argc) {
            if (post_compute_dump_requested) {
                std::fprintf(stderr, "gpu_replay: duplicate post-compute dump selector\n");
                return 2;
            }
            post_compute_dump_requested = true;
            post_compute_resource_spec = argv[++i];
            post_compute_resource_path = argv[++i];
        } else if (std::string(argv[i]) == "--dump-post-compute-resource-unverified" &&
                   i + 2 < argc) {
            if (post_compute_dump_requested) {
                std::fprintf(stderr, "gpu_replay: duplicate post-compute dump selector\n");
                return 2;
            }
            post_compute_dump_requested = true;
            post_compute_resource_spec = argv[++i];
            post_compute_resource_path = argv[++i];
            post_compute_unverified = true;
        } else if (std::string(argv[i]) == "--require-post-change")
            require_post_change = true;
        else if (std::string(argv[i]) == "--expect-post-hash" && i + 1 < argc) {
            char* end = nullptr;
            const char* begin = argv[++i];
            errno = 0;
            const unsigned long long value = std::strtoull(begin, &end, 0);
            if (!end || end == begin || *end || errno == ERANGE || *begin == '-') {
                usage(argv[0]); return 2;
            }
            expected_post_hash = static_cast<uint64_t>(value);
            expected_post_hash_set = true;
        }
        else if (std::string(argv[i]) == "--override-submit" && i + 1 < argc) {
            // Reject a leading '-' explicitly: strtoull WRAPS a negative, so a typo'd "-1" becomes
            // 18446744073709551615, matches no submit, and surfaces as the generic "matched no
            // draw" -- a reason that names the wrong problem. An empty string parses as 0, which
            // is the unset sentinel, so it would silently revert to matching any submit.
            // std::strtoull, ERANGE-checked, and no leading sign or space: strtoull WRAPS a
            // negative and skips leading whitespace, so "-1" and " -1" would both become an
            // unmatchable id and surface as a window error rather than a parse error.
            const char* text = argv[++i];
            char* end = nullptr;
            errno = 0;
            resource_override_submit_no = std::strtoull(text, &end, 0);
            if (!text[0] || text[0] == '-' || text[0] == '+' || std::isspace((unsigned char)text[0]) ||
                !end || *end || errno == ERANGE || !resource_override_submit_no) {
                std::fprintf(stderr,
                             "gpu_replay: --override-submit needs a positive submit index\n");
                return 2;
            }
        }
        else if (std::string(argv[i]) == "--dump-failed-shader" && i + 2 < argc) {
            failed_shader_spec = argv[++i]; failed_shader_path = argv[++i];
        }
        else if (std::string(argv[i]) == "--retry-failed-chain" && i + 1 < argc)
            retry_failed_chain_spec = argv[++i];
        else if (std::string(argv[i]) == "--retry-failed-chain-spv") {
            if (i + 1 >= argc || !argv[i + 1][0] || argv[i + 1][0] == '-') {
                std::fprintf(stderr, "gpu_replay: --retry-failed-chain-spv needs a PATH\n");
                return 2;
            }
            retry_failed_chain_spv_path = argv[++i];
        }
        else if (std::string(argv[i]) == "--probe-ngg-workgroup-s3" && i + 1 < argc)
            probe_ngg_workgroup_s3_spec = argv[++i];
        else if (std::string(argv[i]) == "--probe-ngg-packed-offsets")
            probe_ngg_packed_offsets = true;
        else if (std::string(argv[i]) == "--probe-ngg-full-four-wave")
            probe_ngg_full_four_wave = true;
        else if (std::string(argv[i]) == "--probe-ngg-native-wave64")
            probe_ngg_native_wave64 = true;
        else if (std::strncmp(argv[i], "--probe-ngg-trace=", 18) == 0) {
            if (probe_ngg_trace_pc != UINT32_MAX) {
                std::fprintf(stderr, "gpu_replay: duplicate NGG trace selector\n");
                return 2;
            }
            const char* spec = argv[i] + 18;
            char* end = nullptr;
            errno = 0;
            const unsigned long pc = std::strtoul(spec, &end, 0);
            if (errno || end == spec || !end || *end != ':' || pc >= UINT32_MAX) {
                std::fprintf(stderr, "gpu_replay: expected --probe-ngg-trace=PC:VGPR\n");
                return 2;
            }
            const char* reg = end + 1;
            errno = 0;
            const unsigned long vgpr = std::strtoul(reg, &end, 0);
            if (errno || end == reg || !end || *end || vgpr > 255u) {
                std::fprintf(stderr, "gpu_replay: expected --probe-ngg-trace=PC:VGPR\n");
                return 2;
            }
            probe_ngg_trace_pc = static_cast<uint32_t>(pc);
            probe_ngg_trace_vgpr = static_cast<uint32_t>(vgpr);
        }
        else if (std::string(argv[i]) == "--retry-failed-stage" && i + 1 < argc)
            retry_failed_stage_spec = argv[++i];
        else if (std::string(argv[i]) == "--retry-failed-stage-spv") {
            if (i + 1 >= argc || !argv[i + 1][0] || argv[i + 1][0] == '-') {
                std::fprintf(stderr, "gpu_replay: --retry-failed-stage-spv needs a PATH\n");
                return 2;
            }
            retry_failed_stage_spv_path = argv[++i];
        }
        else positional.push_back(argv[i]);
    }
    if (!probe_ngg_workgroup_s3_spec.empty() && retry_failed_chain_spec.empty()) {
        std::fprintf(stderr,
                     "gpu_replay: --probe-ngg-workgroup-s3 requires --retry-failed-chain\n");
        return 2;
    }
    if (probe_ngg_packed_offsets && probe_ngg_workgroup_s3_spec.empty()) {
        std::fprintf(stderr,
                     "gpu_replay: --probe-ngg-packed-offsets requires --probe-ngg-workgroup-s3\n");
        return 2;
    }
    if (probe_ngg_full_four_wave &&
        (!probe_ngg_workgroup_s3_spec.empty() || probe_ngg_packed_offsets ||
         retry_failed_chain_spec.empty())) {
        std::fprintf(stderr,
                     "gpu_replay: --probe-ngg-full-four-wave requires a chain retry and "
                     "cannot combine with synthetic s3/offset probes\n");
        return 2;
    }
    if (probe_ngg_native_wave64 && !probe_ngg_full_four_wave) {
        std::fprintf(stderr,
                     "gpu_replay: --probe-ngg-native-wave64 requires --probe-ngg-full-four-wave\n");
        return 2;
    }
    if (probe_ngg_trace_pc != UINT32_MAX && !probe_ngg_native_wave64) {
        std::fprintf(stderr,
                     "gpu_replay: --probe-ngg-trace requires --probe-ngg-native-wave64\n");
        return 2;
    }
    if (!retry_failed_chain_spv_path.empty() &&
        (retry_failed_chain_spec.empty() || !bundle_path.empty() ||
         !retry_failed_stage_spec.empty() || graph_only ||
         !list_resources_spec.empty() || !realized_shader_spec.empty() ||
         !failed_shader_spec.empty())) {
        std::fprintf(stderr,
                     "gpu_replay: --retry-failed-chain-spv requires a standalone chain retry without another terminal diagnostic\n");
        return 2;
    }
    if (legacy_htile_before_stencil)
        set_environment("PROSPER_GPU_REPLAY_LEGACY_HTILE_BEFORE_STENCIL", "1");
    // #3372: a silent dump directory is not evidence that the shader never compiled. Only
    // cached compute recompilation reaches maybe_dump_successful_shader(); the direct graphics
    // emitters (including chain retries) bypass it. The selected retry stage is checked below.
    const bool replay_may_dump_compute = recompile_raw || !retry_failed_stage_spec.empty();
    if (std::getenv("PROSPER_SHADER_DUMP_SUCCESS") && !replay_may_dump_compute)
        std::fprintf(stderr,
                     "[gpureplay] PROSPER_SHADER_DUMP_SUCCESS is set, but this mode does not use\n"
                     "            cached COMPUTE recompilation, so no file will be written for it.\n"
                     "            Compute --recompile-raw and compute --retry-failed-stage honour it.\n"
                     "            Graphics retries use --retry-failed-stage-spv; stored draw modules\n"
                     "            use --dump-shader DRAW:vs|fs (SPIR-V).\n");
    // An argument that silently does nothing is the class this PR spent three rounds removing.
    if (resource_override_submit_no && !resource_override_requested) {
        std::fprintf(stderr,
                     "gpu_replay: --override-submit requires --override-resource\n");
        return 2;
    }
    if (rtt_seed_raw_addr && rtt_seed_override_addr) {
        std::fprintf(stderr,
                     "gpu_replay: --dump-rtt-seed-raw cannot combine with --override-rtt-seed "
                     "(the dump must retain captured bytes)\n");
        return 2;
    }
    if (!g_native_texel_points.empty() && output_target_after_operation == SIZE_MAX) {
        std::fprintf(stderr,
                     "gpu_replay: --native-texel requires --output-target-after (it reads back "
                     "that exact target)\n");
        return 2;
    }
    if (!retry_failed_stage_spv_path.empty()) {
        if (retry_failed_stage_spec.empty()) {
            std::fprintf(stderr,
                         "gpu_replay: --retry-failed-stage-spv requires --retry-failed-stage\n");
            return 2;
        }
        if (!bundle_path.empty()) {
            std::fprintf(stderr,
                         "gpu_replay: --retry-failed-stage-spv requires a standalone capture, not --bundle\n");
            return 2;
        }
        // These modes can return before the retry block. Never report success while silently
        // omitting an explicitly requested export, even when another diagnostic also succeeds.
        if (graph_only || !list_resources_spec.empty() || !realized_shader_spec.empty() ||
            !failed_shader_spec.empty() || !retry_failed_chain_spec.empty()) {
            std::fprintf(stderr,
                         "gpu_replay: --retry-failed-stage-spv cannot combine with another terminal diagnostic\n");
            return 2;
        }
    }
    if (!bundle_path.empty()) {
        if (bundle_ds_summary && bundle_find_ds_addr) { usage(argv[0]); return 2; }
        if (output_target_after_operation != SIZE_MAX &&
            (bundle_intermediate_target_width || bundle_output_target_width ||
             !bundle_compact_path.empty() || !bundle_final_capsule_path.empty() ||
             !bundle_extract_submit_path.empty() || bundle_find_ds_addr || bundle_ds_summary)) {
            usage(argv[0]); return 2;
        }
        if (positional.size() > 1 || inspect || inspect_only || validate_only || graph_only ||
            draw_selected || draw_with_compute_prefix || through_operation >= 0 ||
            compute_only >= 0 ||
            warmup_repeats || !dump_spec.empty() || rtt_seed_addr || rtt_seed_raw_addr ||
            rtt_seed_override_addr || fragment_override_requested ||
            !shader_spec.empty() || !compute_shader_spec.empty() ||
            !compute_raw_spec.empty() ||
            !realized_shader_spec.empty() ||
            !compute_override_spec.empty() ||
            compute_resource_override_requested ||
            !compute_resource_spec.empty() || !post_compute_resource_spec.empty() ||
            failed_resource_requested ||
            require_post_change || expected_post_hash_set || !failed_shader_spec.empty() ||
            !retry_failed_chain_spec.empty() || !probe_ngg_workgroup_s3_spec.empty() ||
            probe_ngg_full_four_wave || probe_ngg_native_wave64 ||
            // These three are read only AFTER the `return replay_bundle(...)` below, so a bundle
            // run that passed one used to execute the ordinary replay and exit 0 having silently
            // ignored it -- the void experiment the sibling guard below is careful to make loud.
            // Measured: `--bundle <b> --retry-failed-stage 99:99`, a deliberately out-of-range
            // selector, exited 0 with no diagnostic, and so did the in-range selector whose
            // answer was being relied on. All three need `replay.items` /
            // `replay.failure_diagnostics`, which only the capture path builds; refusing is
            // correct, being quiet was not. #2790, instrument trap 287.
            !retry_failed_stage_spec.empty() || !list_resources_spec.empty() || recompile_raw ||
            !prepend_path.empty() || !draw_steps_prefix.empty()) {
            usage(argv[0]); return 2;
        }
        if (output_target_after_operation != SIZE_MAX &&
            !set_environment("PROSPER_PREFIX_INSPECT", "1")) {
            std::fprintf(stderr, "gpu_replay: cannot set PROSPER_PREFIX_INSPECT\n"); return 2;
        }
        return replay_bundle(bundle_path, positional.empty() ? nullptr : positional[0],
                             bundle_zero_boundary, bundle_tail, bundle_through_submit_no,
                             bundle_compact_path,
                             bundle_intermediate_target_width,
                             bundle_intermediate_target_height,
                             bundle_output_target_width,
                             bundle_output_target_height,
                             output_target_after_operation,
                             output_target_after_addr,
                             bundle_final_capsule_path,
                             bundle_extract_submit_no,
                             bundle_extract_submit_path,
                             bundle_find_ds_addr,
                             bundle_ds_summary,
                             resource_override_requested,
                             resource_override_selector,
                             resource_override_path,
                             resource_override_submit_no,
                             allow_mismatch);
    }
    if (bundle_zero_boundary || bundle_tail || bundle_through_submit_no ||
        !bundle_compact_path.empty() ||
        bundle_intermediate_target_width || !bundle_final_capsule_path.empty() ||
        bundle_output_target_width ||
        !bundle_extract_submit_path.empty() || bundle_find_ds_addr || bundle_ds_summary ||
        resource_override_submit_no) {
        usage(argv[0]); return 2;
    }
    if (positional.empty() || positional.size() > 2) { usage(argv[0]); return 2; }
    // This export is a terminal capture-time diagnostic. Reject any extra switch rather than
    // silently skipping an inspection or replay that the caller also requested.
    if (failed_resource_requested && (argc != 5 || positional.size() != 1)) {
        std::fprintf(stderr,
                     "gpu_replay: --dump-failed-resource cannot combine with another mode\n");
        return 2;
    }
    if (failed_resource_requested && (failed_resource_spec.empty() ||
                                      failed_resource_path.empty())) {
        std::fprintf(stderr, "gpu_replay: --dump-failed-resource needs a selector and PATH\n");
        return 2;
    }
    if (rtt_seed_override_addr && !prepend_path.empty()) {
        std::fprintf(stderr, "gpu_replay: --override-rtt-seed cannot combine with --prepend\n");
        return 2;
    }
    if (fragment_override_requested && !prepend_path.empty()) {
        std::fprintf(stderr, "gpu_replay: --override-fragment-spv cannot combine with --prepend\n");
        return 2;
    }
    if ((draw_selected && through_operation >= 0) ||
        (output_target_after_operation != SIZE_MAX &&
         (draw_selected || through_operation >= 0 || compute_only >= 0 ||
          inspect_only || validate_only || graph_only || warmup_repeats ||
          !draw_steps_prefix.empty())) ||
        (compute_only >= 0 && (draw_selected || through_operation >= 0))) {
        usage(argv[0]); return 2;
    }
    if ((require_post_change || expected_post_hash_set) &&
        post_compute_resource_spec.empty()) {
        usage(argv[0]); return 2;
    }
    if (post_compute_unverified &&
        !post_compute_resource_path.ends_with(".unverified")) {
        std::fprintf(stderr,
                     "gpu_replay: unverified post-compute output path must end in .unverified\n");
        return 2;
    }
    if (!post_compute_resource_spec.empty() &&
        (inspect_only || validate_only || graph_only || draw_selected ||
         through_operation >= 0 || output_target_after_operation != SIZE_MAX ||
         compute_only >= 0 || warmup_repeats ||
         !prepend_path.empty() || !draw_steps_prefix.empty())) {
        usage(argv[0]); return 2;
    }
    if (draw_with_compute_prefix && !draw_selected) { usage(argv[0]); return 2; }
    // #1332: the filmstrip sub-flags configure --draw-steps; alone they would be silently unused.
    if ((draw_steps_every > 0 || draw_steps_target_w) && draw_steps_prefix.empty()) {
        usage(argv[0]); return 2;
    }
    // #1330: ordered-prefix inspection modes must see the pass a prefix actually ends on, even when
    // that pass renders a non-RGBA8 target (an FP16 HDR scene). The shared live renderer publishes an
    // inspection-converted fallback only under this env, so full replays and live runs are unchanged.
    if ((draw_selected || through_operation >= 0 ||
         output_target_after_operation != SIZE_MAX || !draw_steps_prefix.empty() ||
         !post_compute_resource_spec.empty()) &&
        !set_environment("PROSPER_PREFIX_INSPECT", "1")) {
        std::fprintf(stderr, "gpu_replay: cannot set PROSPER_PREFIX_INSPECT\n"); return 2;
    }
    prosper::gpu::GpuCaptureFile capture; std::string error;
    if (!prosper::gpu::read_gpu_capture(positional[0], capture, error)) {
        std::fprintf(stderr, "gpu_replay: %s: %s\n", positional[0], error.c_str()); return 2;
    }
    if (failed_resource_requested) {
        // A failed operation has no realized draw whose resource table --dump-resource can read.
        // The opt-in failed-input snapshot is capture-time evidence, never a post-draw result.
        unsigned long long failure_index = 0, stage_index = 0, binding = 0;
        char tail = 0;
        if (std::sscanf(failed_resource_spec.c_str(), "%llu:%llu:%llu%c",
                        &failure_index, &stage_index, &binding, &tail) != 3 ||
            failure_index >= capture.failure_diagnostics.size() ||
            stage_index >= capture.failure_diagnostics[failure_index].stages.size() ||
            binding > UINT32_MAX) {
            std::fprintf(stderr, "gpu_replay: invalid failed-resource selector %s\n",
                         failed_resource_spec.c_str());
            return 2;
        }
        const auto& table = capture.failure_diagnostics[failure_index]
                                .stages[stage_index].resource_table;
        const auto it = std::find_if(table.resources.begin(), table.resources.end(),
                                     [&](const auto& r) { return r.resource.binding == binding; });
        if (!table.present || it == table.resources.end()) {
            std::fprintf(stderr, "gpu_replay: failed resource %s has no captured binding\n",
                         failed_resource_spec.c_str());
            return 2;
        }
        if (std::find_if(std::next(it), table.resources.end(),
                         [&](const auto& r) { return r.resource.binding == binding; }) !=
            table.resources.end()) {
            std::fprintf(stderr, "gpu_replay: failed resource %s has ambiguous binding\n",
                         failed_resource_spec.c_str());
            return 2;
        }
        if (it->blob_index == UINT32_MAX || it->captured_size == 0) {
            std::fprintf(stderr, "gpu_replay: failed resource %s has metadata but no captured bytes\n",
                         failed_resource_spec.c_str());
            return 2;
        }
        if (it->blob_index >= capture.blobs.size() ||
            it->blob_offset > capture.blobs[it->blob_index].bytes_read ||
            it->captured_size > capture.blobs[it->blob_index].bytes_read - it->blob_offset) {
            std::fprintf(stderr, "gpu_replay: failed resource %s has invalid blob bounds\n",
                         failed_resource_spec.c_str());
            return 2;
        }
        const auto& bytes = capture.blobs[it->blob_index].bytes;
        FILE* f = std::fopen(failed_resource_path.c_str(), "wb");
        const size_t size = static_cast<size_t>(it->captured_size);
        const bool wrote = f && std::fwrite(bytes.data() + it->blob_offset, 1, size, f) == size;
        const bool closed = f && std::fclose(f) == 0;
        if (!wrote || !closed) {
            std::fprintf(stderr, "gpu_replay: cannot write failed resource %s\n",
                         failed_resource_path.c_str());
            return 2;
        }
        std::fprintf(stderr, "[gpureplay] dumped failed resource %s (%zu capture-time bytes) to %s\n",
                     failed_resource_spec.c_str(), size, failed_resource_path.c_str());
        return 0;
    }
    if (capture_observation_command(argc, argv)) {
        prosper::gpu::GpuCaptureObservation observation;
        if (!prosper::gpu::materialize_gpu_capture_observation(capture, observation, error)) {
            std::fprintf(stderr, "gpu_replay: cannot observe capture: %s\n", error.c_str());
            return 2;
        }
        using Reports = prosper::gpu::GpuCaptureObservationReports;
        if (graph_only) {
            prosper::gpu::GpuDependencyGraph graph;
            if (!prosper::gpu::build_gpu_capture_observation_graph(observation, graph, error)) {
                std::fprintf(stderr, "gpu_replay: cannot build dependency graph: %s\n",
                             error.c_str());
                return 2;
            }
            if (graph_json_path.empty())
                Reports::graph(observation, graph);
            else if (!write_graph_json(graph_json_path, graph)) {
                std::fprintf(stderr, "gpu_replay: cannot write graph JSON %s\n",
                             graph_json_path.c_str());
                return 2;
            }
            return 0;
        }
        Reports::summary(observation, capture.shader_versions.size(),
                         capture_metadata_only(capture.metadata));
        if (inspect) Reports::inspect(observation);
        if (validate_only) return Reports::validate_descriptors(observation) ? 0 : 1;
        return 0;
    }
    for (const auto& [name, value] : capture.metadata.renderer_env) {
        if (!set_environment(name, value)) {
            std::fprintf(stderr, "gpu_replay: cannot set %s\n", name.c_str()); return 2;
        }
    }
    // A replay is already at its target submit; live-run windowing must never skip it.
    set_environment("PROSPER_RENDER_FIRST", "0"); set_environment("PROSPER_RENDER_LAST", "2147483647");
    prosper::gpu::GpuReplayFrame replay;
    if (!prosper::gpu::materialize_gpu_replay(capture, replay, error)) {
        std::fprintf(stderr, "gpu_replay: cannot materialize: %s\n", error.c_str()); return 2;
    }
    if (rtt_seed_override_addr) {
        uint64_t original_hash = 0, replacement_hash = 0;
        if (!prosper::tools::apply_rtt_seed_override_file(
                replay, rtt_seed_override_addr, rtt_seed_override_path,
                original_hash, replacement_hash, error)) {
            std::fprintf(stderr, "gpu_replay: cannot override RTT seed: %s\n", error.c_str());
            return 2;
        }
        allow_mismatch = true;
        std::fprintf(stderr,
                     "[rtt-seed-override] addr=0x%llx original-hash=%016llx "
                     "new-hash=%016llx (replay-only; captured oracle unchanged)\n",
                     static_cast<unsigned long long>(rtt_seed_override_addr),
                     static_cast<unsigned long long>(original_hash),
                     static_cast<unsigned long long>(replacement_hash));
    }
    if (fragment_override_requested) {
        const auto index = prosper::tools::replay_item_index_for_draw(
            replay, prosper::tools::DrawIndex{fragment_override_draw});
        if (index == prosper::tools::kNoItemIndex) {
            std::fprintf(stderr, "gpu_replay: fragment override draw is not realized\n");
            return 2;
        }
        std::ifstream file(fragment_override_path, std::ios::binary | std::ios::ate);
        const std::streampos end = file ? file.tellg() : std::streampos(-1);
        if (end < 4 || end > (16 << 20) || static_cast<uint64_t>(end) % 4) {
            std::fprintf(stderr, "gpu_replay: fragment override must be 4-byte-aligned SPIR-V <=16 MiB\n");
            return 2;
        }
        std::vector<uint32_t> words(static_cast<size_t>(end) / 4);
        file.seekg(0, std::ios::beg);
        if (!file.read(reinterpret_cast<char*>(words.data()),
                       static_cast<std::streamsize>(end)) || words[0] != 0x07230203u) {
            std::fprintf(stderr, "gpu_replay: cannot read fragment override SPIR-V\n");
            return 2;
        }
        auto& draw = replay.items[prosper::tools::raw(index)];
        const auto descriptor_interface = prosper::gpu::validate_spirv_descriptor_interface(
            words, draw.prt.get(), 1, prosper::gpu::SpirvShaderStage::Fragment, true);
        if (!descriptor_interface.ok()) {
            std::fprintf(stderr, "gpu_replay: fragment override descriptor interface rejected\n");
            return 2;
        }
        const uint64_t original_hash = prosper::gpu::gpu_capture_hash(
            reinterpret_cast<const uint8_t*>(draw.fs_words().data()),
            draw.fs_words().size() * sizeof(uint32_t));
        const uint64_t replacement_hash = prosper::gpu::gpu_capture_hash(
            reinterpret_cast<const uint8_t*>(words.data()), words.size() * sizeof(uint32_t));
        draw.set_fs(std::move(words));
        allow_mismatch = true;
        std::fprintf(stderr,
                     "[fragment-override] draw=%llu original-hash=%016llx "
                     "new-hash=%016llx (replay-only; captured oracle unchanged)\n",
                     static_cast<unsigned long long>(fragment_override_draw),
                     static_cast<unsigned long long>(original_hash),
                     static_cast<unsigned long long>(replacement_hash));
    }
    prosper::tools::AppliedResourceOverride applied_resource_override;
    if (resource_override_requested) {
        if (!prosper::tools::apply_resource_override_file(
                replay, resource_override_selector, resource_override_path,
                applied_resource_override, error)) {
            std::fprintf(stderr, "gpu_replay: cannot override resource: %s\n", error.c_str());
            return 2;
        }
        const auto& selector = applied_resource_override.selector;
        const auto& target = applied_resource_override.target;
        std::fprintf(stderr,
                     "[resource-override] draw=%llu stage=%s binding=%u addr=%016llx "
                     "size=%llu original-hash=%016llx new-hash=%016llx\n",
                     static_cast<unsigned long long>(selector.draw_index),
                     prosper::tools::resource_override_stage_name(selector.stage),
                     selector.binding, static_cast<unsigned long long>(target.gpu_addr),
                     static_cast<unsigned long long>(target.captured_size),
                     static_cast<unsigned long long>(applied_resource_override.original_hash),
                     static_cast<unsigned long long>(applied_resource_override.replacement_hash));
    }
    prosper::tools::AppliedComputeResourceOverride applied_compute_resource_override;
    if (compute_resource_override_requested) {
        if (!prosper::tools::apply_compute_resource_override_file(
                replay, compute_resource_override_selector, compute_resource_override_path,
                applied_compute_resource_override, error)) {
            std::fprintf(stderr, "gpu_replay: cannot override compute resource: %s\n",
                         error.c_str());
            return 2;
        }
        const auto& selector = applied_compute_resource_override.selector;
        const auto& target = applied_compute_resource_override.target;
        std::fprintf(stderr,
                     "[compute-resource-override] compute=%zu binding=%u addr=%016llx "
                     "size=%llu original-hash=%016llx new-hash=%016llx\n",
                     selector.compute_index, selector.binding,
                     static_cast<unsigned long long>(target.gpu_addr),
                     static_cast<unsigned long long>(target.captured_size),
                     static_cast<unsigned long long>(
                         applied_compute_resource_override.original_hash),
                     static_cast<unsigned long long>(
                         applied_compute_resource_override.replacement_hash));
        allow_mismatch = true;
    }
    prosper::gpu::GpuCaptureFile prepend_capture;
    prosper::gpu::GpuReplayFrame prepend;
    if (!prepend_path.empty() &&
        (!prosper::gpu::read_gpu_capture(prepend_path, prepend_capture, error) ||
         !prosper::gpu::materialize_gpu_replay(prepend_capture, prepend, error))) {
        std::fprintf(stderr, "gpu_replay: cannot load predecessor %s: %s\n",
                     prepend_path.c_str(), error.c_str()); return 2;
    }
    if (!prepend_path.empty() && prepend.metadata.submit_index >= replay.metadata.submit_index) {
        std::fprintf(stderr, "gpu_replay: predecessor submit must be earlier than consumer submit\n");
        return 2;
    }
    // Seed-writer registration is decided when the renderer is installed. Raw compute replay may
    // install it early to query this device's capabilities, so publish every consumer/predecessor
    // seed-presence flag before that path (or any later path) can register the renderer.
    if (!replay.rtt_seeds.empty() || !prepend.rtt_seeds.empty())
        set_environment("PROSPER_GPU_REPLAY_RTT_SEEDS", "1");
    if (!replay.ds_seeds.empty() || !prepend.ds_seeds.empty())
        set_environment("PROSPER_GPU_REPLAY_DS_SEEDS", "1");
    const bool metadata_only = capture_metadata_only(replay.metadata);
    // --recompile-raw: a capsule stores already-recompiled SPIR-V, so recompiler changes are
    // invisible to a default replay. This mode re-recompiles every retained raw graphics shader and,
    // for v39+, every retained compute shader with the CURRENT recompiler. v36 keeps the graphics
    // pixel ABI; v39 keeps compute's semantic launch ABI and user SGPRs.
    // offline A/B vehicle for recompiler work (stored vs current output diff via the replay hash —
    // the #1394/#1287 localization loop). Items without a retained raw stream, or whose
    // re-recompile fails, keep their stored SPIR-V — counted and reported, never silent.
    // PROSPER_FS_TAP is masked during the mass loop (recompile_fragment reads it per compile, so an
    // unmasked env would tap every shader containing that pc) and restored after, so the per-draw
    // tap block below still applies to exactly its semantic draw.
    bool renderer_registered = false;
    // Rendering a raw-compute replay must compile against capabilities enabled on this exact Vulkan
    // device. register_live_renderer publishes them up front; commands which provably return before
    // renderer execution use the capture host's recorded mask without requiring a GPU.
    prosper::tools::ReplayRenderIntent render_intent;
    render_intent.metadata_only = metadata_only;
    render_intent.graph_only = graph_only;
    render_intent.validate_only = validate_only;
    render_intent.inspect_only = inspect_only;
    render_intent.inspect = inspect;
    render_intent.positional_count = positional.size();
    render_intent.realized_shader_dump = !realized_shader_spec.empty();
    render_intent.failed_shader_dump = !failed_shader_spec.empty();
    render_intent.retry_failed_chain = !retry_failed_chain_spec.empty();
    render_intent.retry_failed_stage = !retry_failed_stage_spec.empty();
    prosper::tools::ReplayFragmentWaveSelection raw_fragment_wave;
    if (!recompile_raw && capture.format_version < 84 && capture_has_guest_order_atomics(capture))
        std::fprintf(
            stderr,
            "[gpu-replay] WARNING capture v%u: its compute modules look for the texels of a "
            "tiled atomic image in linear order, and v84 gives them the guest's order. Use "
            "--recompile-raw, or that image comes out scrambled\n",
            capture.format_version);
    // Validate this diagnostic before Vulkan initialization can obscure a malformed request.
    if (recompile_raw && capture.format_version >= 36 &&
        !select_fragment_wave_size("recompile-raw", raw_fragment_wave)) return 2;
    // Report the per-draw choice before Vulkan registration. Mixed-width submits must not use
    // one process-wide request as though every realized draw had the same captured launch ABI.
    if (recompile_raw && capture.format_version >= 36) {
        for (const auto& item : replay.items) {
            if (item.fs_raw_shader_index >= replay.raw_shader_versions.size()) continue;
            const auto selection = prosper::tools::resolve_replay_fragment_wave_size(
                raw_fragment_wave, item.fragment_wave_config_available, item.ps_wave32);
            report_fragment_wave_size("recompile-raw", item, selection, capture.format_version);
        }
    }
    if (recompile_raw && capture.format_version >= 39 &&
        prosper::tools::replay_will_render(render_intent)) {
        prosper::frontend::register_live_renderer(".", false, g_wave_policy);
        renderer_registered = true;
    }
    if (recompile_raw && capture.format_version < 36) {
        std::fprintf(stderr,
                     "[recompile-raw] capture v%u predates v36 pixel-stage ABI state; "
                     "keeping all stored graphics modules\n",
                     capture.format_version);
    } else if (recompile_raw) {
        const char* tap_env_raw = std::getenv("PROSPER_FS_TAP");
        const std::string tap_env = tap_env_raw ? tap_env_raw : "";
        if (tap_env_raw) clear_environment("PROSPER_FS_TAP");
        size_t vs_swapped = 0, fs_swapped = 0, vs_kept = 0, fs_kept = 0;
        for (auto& it : replay.items) {
            const bool owned_vertex = it.owned_waves && it.owned_waves->vertex_pending;
            const bool owned_fragment = it.owned_waves && it.owned_waves->fragment_pending;
            if (it.owned_waves) {
                // Materialization already rederived full-original PC/window/input admission.
                // Both routes execute those SAME captured owners on the actual graphics device;
                // ordinary native recompile cannot replace a logical64 plan with THIS-lane SMEM.
                if (it.owned_waves->fragment_pending) {
                    const auto wave = prosper::tools::resolve_replay_fragment_wave_size(
                        raw_fragment_wave, it.fragment_wave_config_available, it.ps_wave32);
                    if (wave.wave32()) {
                        std::fprintf(
                            stderr,
                            "owned fragment-wave replay requires its producing logical64 launch\n");
                        return 2;
                    }
                }
            }
            // #2945: the same dead-varying bound the live path applies, or this mode recompiles a
            // vertex interface the live renderer would never build.
            if (!owned_fragment && it.has_pixel_inputs &&
                it.fs_raw_shader_index < replay.raw_shader_versions.size()) {
                const auto& fs_raw = replay.raw_shader_versions[it.fs_raw_shader_index];
                prosper::gpu::apply_fragment_consumption(
                    it.pixel_inputs, fs_raw.words.data(), fs_raw.words.size());
            }
            const auto* pixel_inputs = it.has_pixel_inputs ? &it.pixel_inputs : nullptr;
            const auto* system_inputs = it.has_system_inputs ? &it.system_inputs : nullptr;
            std::vector<uint32_t> vs, fs, gs;
            bool requires_geometry = false;
            if (!owned_vertex && it.vs_raw_shader_index < replay.raw_shader_versions.size()) {
                const auto& raw = replay.raw_shader_versions[it.vs_raw_shader_index];
                if (it.vs_chain_raw_shader_index < replay.raw_shader_versions.size()) {
                    const auto& main = replay.raw_shader_versions[it.vs_chain_raw_shader_index];
                    vs = prosper::gpu::recompile_vertex_chain(
                        raw.words.data(), raw.words.size(), main.words.data(), main.words.size(),
                        it.vrt.get(), pixel_inputs, false, it.vertex_lds_dwords,
                        {prosper::gpu::RecompileDiagnosticStage::Vertex, 0}, it.float_transport,
                        it.vertex_float_mode);
                } else {
                    vs = prosper::gpu::recompile_vertex(
                        raw.words.data(), raw.words.size(), it.vrt.get(), pixel_inputs, false,
                        it.vertex_lds_dwords, {prosper::gpu::RecompileDiagnosticStage::Vertex, 0},
                        it.float_transport, it.vertex_float_mode);
                }
            } else if (!owned_vertex)
                ++vs_kept;
            if (!owned_fragment && it.fs_raw_shader_index < replay.raw_shader_versions.size()) {
                const auto& raw = replay.raw_shader_versions[it.fs_raw_shader_index];
                const auto interpolation = prosper::gpu::fragment_interpolation_layout(
                    raw.words.data(), raw.words.size(), system_inputs, pixel_inputs);
                if (interpolation.valid) {
                    requires_geometry = interpolation.requires_geometry;
                    const auto fragment_wave = prosper::tools::resolve_replay_fragment_wave_size(
                        raw_fragment_wave, it.fragment_wave_config_available, it.ps_wave32);
                    fs = prosper::gpu::recompile_fragment(
                        raw.words.data(), raw.words.size(), it.prt.get(), system_inputs, UINT32_MAX,
                        &interpolation, fragment_wave.wave32(),
                        {prosper::gpu::RecompileDiagnosticStage::Fragment, 0}, it.ps_float_mode,
                        it.float_transport, it.ps_float_flags,
                        // #4703: the captured col_format and target classes, exactly as live.
                        prosper::gpu::fragment_export_formats(it.ps), it.ps_launch_rsrc1);
                    if (interpolation.requires_geometry && it.ps.topology >= 3u &&
                        it.ps.topology <= 5u)
                        gs = prosper::gpu::recompile_interpolation_geometry(
                            interpolation, false, false, it.float_transport);
                }
            } else if (!owned_fragment)
                ++fs_kept;
            if ((owned_vertex || !vs.empty()) && (owned_fragment || !fs.empty()) &&
                (!requires_geometry || !gs.empty())) {
                if (!owned_vertex) it.set_vs(std::move(vs));
                if (!owned_fragment) {
                    it.set_fs(std::move(fs));
                    it.gs = std::move(gs);
                }
                ++vs_swapped;
                ++fs_swapped;
            } else {
                if (owned_vertex || it.vs_raw_shader_index < replay.raw_shader_versions.size())
                    ++vs_kept;
                if (owned_fragment || it.fs_raw_shader_index < replay.raw_shader_versions.size())
                    ++fs_kept;
            }
        }
        if (tap_env_raw) set_environment("PROSPER_FS_TAP", tap_env.c_str());
        std::fprintf(stderr, "[recompile-raw] substituted vs=%zu fs=%zu kept-stored vs=%zu fs=%zu of %zu draws\n",
                     vs_swapped, fs_swapped, vs_kept, fs_kept, replay.items.size());
    }
    if (recompile_raw && capture.format_version < 39) {
        std::fprintf(stderr,
                     "[recompile-raw] capture v%u predates v39 compute source/ABI state; "
                     "keeping all %zu stored compute modules\n",
                     capture.format_version, replay.computes.size());
    } else if (recompile_raw) {
        size_t compute_swapped = 0, compute_kept = 0;
        const prosper::gpu::SharedVulkanContext replay_device =
            prosper::gpu::shared_vulkan_context();
        for (auto& compute : replay.computes) {
            report_float_transport("recompile-raw", compute.recompile_config.float_transport,
                                   "dispatch", compute.dispatch_index, capture_retains_float_transport(capture.format_version));
            if (!prosper::tools::recompile_captured_compute(
                    compute, replay.raw_shader_versions,
                    replay_device.valid() ? &replay_device : nullptr,
                    std::getenv("PROSPER_NATIVE_COMPUTE_MULTIWAVE") != nullptr,
                    std::getenv("PROSPER_NO_NATIVE_COMPUTE_SUBGROUP") != nullptr,
                    std::getenv("PROSPER_NO_PACKED_R11_STORAGE") == nullptr)) {
                ++compute_kept;
                continue;
            }
            ++compute_swapped;
        }
        std::fprintf(stderr,
                     "[recompile-raw] substituted compute=%zu kept-stored=%zu of %zu dispatches "
                     "device-formats=0x%x\n",
                     compute_swapped, compute_kept, replay.computes.size(),
                     replay_device.valid() ? replay_device.native_storage_format_support : 0u);
    }
    // Geometry probe (PROSPER_GEOM_PROBE=N): a capsule stores already-recompiled SPIR-V, so rebuild
    // draw N from its raw RDNA2 and decorate the last pre-rasterization stage for transform feedback.
    // That is normally the VS, but explicit interpolation inserts a generated GS which must own XFB.
    // render_runner then binds a TF buffer around the draw and reports where the final clip vertices
    // land. v31+ capsules retain separately-installed linked vertex mains and graphics LDS.
    if (const char* g = std::getenv("PROSPER_GEOM_PROBE")) {
        if (capture.format_version < 36) {
            std::fprintf(stderr,
                         "[geom-probe] capture v%u predates v36 pixel-stage ABI state\n",
                         capture.format_version);
            return 2;
        }
        uint64_t n = 0;
        if (!prosper::gpu::parse_diagnostic_draw_id(g, n)) {
            std::fprintf(stderr, "[geom-probe] invalid semantic draw selector '%s'\n", g);
            return 2;
        }
        const auto draw_label = static_cast<unsigned long long>(n);
        const prosper::tools::ItemIndex item_index =
            prosper::tools::replay_item_index_for_draw(replay, prosper::tools::DrawIndex{n});
        if (item_index != prosper::tools::kNoItemIndex) {
            auto& it = replay.items[prosper::tools::raw(item_index)];
            const prosper::tools::OperationIndex operation_index =
                prosper::tools::replay_operation_index_for_draw(
                    replay, prosper::tools::DrawIndex{n});
            const long long operation_label =
                operation_index == prosper::tools::kNoOperationIndex
                    ? -1 : static_cast<long long>(prosper::tools::raw(operation_index));
            // #2945: stamp the dead-varying bound before ANY rebuild below reads the mapping. A
            // capsule does not serialize `consumed_mask`/`consumed_known` (they are derived from
            // the fragment program), so a loaded item arrives with the bound unset and this probe
            // would otherwise rebuild the 32-location fan-out the live renderer no longer emits --
            // and this is the instrument whose output is quoted as evidence about the vertex
            // stage, so it must not be measuring a pipeline the renderer would never build.
            if (it.has_pixel_inputs && it.fs_raw_shader_index < replay.raw_shader_versions.size()) {
                const auto& fs_raw = replay.raw_shader_versions[it.fs_raw_shader_index];
                prosper::gpu::apply_fragment_consumption(
                    it.pixel_inputs, fs_raw.words.data(), fs_raw.words.size());
            }
            const auto* pixel_inputs = it.has_pixel_inputs ? &it.pixel_inputs : nullptr;
            const auto* system_inputs = it.has_system_inputs ? &it.system_inputs : nullptr;
            std::vector<uint32_t> rebuilt_geometry;
            if (it.fs_raw_shader_index < replay.raw_shader_versions.size()) {
                const auto& fragment = replay.raw_shader_versions[it.fs_raw_shader_index];
                const auto interpolation = prosper::gpu::fragment_interpolation_layout(
                    fragment.words.data(), fragment.words.size(), system_inputs, pixel_inputs);
                if (interpolation.valid && interpolation.requires_geometry &&
                    it.ps.topology >= 3u && it.ps.topology <= 5u) {
                    rebuilt_geometry = prosper::gpu::recompile_interpolation_geometry(
                        interpolation, true, false, it.float_transport);
                }
            }
            const bool has_raw_vertex =
                it.vs_raw_shader_index < replay.raw_shader_versions.size();
            const auto probe_stage = prosper::tools::select_geometry_probe_stage(
                !rebuilt_geometry.empty(), !it.gs.empty(), has_raw_vertex);
            if (probe_stage == prosper::tools::GeometryProbeStage::Unsupported) {
                if (!it.gs.empty()) {
                    std::fprintf(stderr,
                                 "[geom-probe] draw %llu: cannot rebuild its geometry stage for xfb\n",
                                 draw_label);
                } else {
                    std::fprintf(stderr, "[geom-probe] draw %llu: no captured raw VS stream "
                                         "(capsule predates v19 or source was unreadable)\n",
                                         draw_label);
                }
                return 2;
            }
            if (probe_stage == prosper::tools::GeometryProbeStage::GeneratedGeometry) {
                it.gs = std::move(rebuilt_geometry);
                std::fprintf(stderr,
                             "[geom-probe] draw=%llu item=%zu operation=%lld reused stored VS "
                             "with xfb in GS (%zu VS words, %zu GS words, lds=%u dwords)\n",
                             draw_label, prosper::tools::raw(item_index), operation_label, it.vs_words().size(),
                             it.gs.size(), it.vertex_lds_dwords);
            } else {
                const auto& raw = replay.raw_shader_versions[it.vs_raw_shader_index];
                std::vector<uint32_t> xfb;
                const bool linked =
                    it.vs_chain_raw_shader_index < replay.raw_shader_versions.size();
                if (linked) {
                    const auto& main =
                        replay.raw_shader_versions[it.vs_chain_raw_shader_index];
                    xfb = prosper::gpu::recompile_vertex_chain(
                        raw.words.data(), raw.words.size(), main.words.data(), main.words.size(),
                        it.vrt.get(), pixel_inputs, true, it.vertex_lds_dwords,
                        {prosper::gpu::RecompileDiagnosticStage::Vertex, 0}, it.float_transport,
                        it.vertex_float_mode);
                } else {
                    xfb = prosper::gpu::recompile_vertex(
                        raw.words.data(), raw.words.size(), it.vrt.get(), pixel_inputs, true,
                        it.vertex_lds_dwords, {prosper::gpu::RecompileDiagnosticStage::Vertex, 0},
                        it.float_transport, it.vertex_float_mode);
                }
                if (xfb.empty()) {
                    std::fprintf(stderr, "[geom-probe] draw %llu: xfb re-recompile produced no VS "
                                         "(unsupported raw stream)\n", draw_label);
                    return 2;
                }
                it.set_vs(std::move(xfb));
                std::fprintf(stderr,
                             "[geom-probe] draw=%llu item=%zu operation=%lld VS%s re-recompiled "
                             "with xfb in VS (%zu VS words, 0 GS words, lds=%u dwords)\n",
                             draw_label, prosper::tools::raw(item_index), operation_label,
                             linked ? "+main" : "", it.vs_words().size(),
                             it.vertex_lds_dwords);
            }
        } else {
            std::fprintf(stderr, "[geom-probe] unrealized semantic draw %llu\n", draw_label);
            return 2;
        }
    }
    // Fragment I/O tap (PROSPER_FS_TAP=draw:pc): re-recompile draw N's raw FS (recompile_fragment reads the
    // pc after the ':' and redirects its MRT0 colour export to the intermediate value at that PC) and swap it
    // in, so that draw's rendered pixels visualise the tapped value. Requires a v19+ capsule with the raw FS.
    if (const char* f = std::getenv("PROSPER_FS_TAP")) {
        if (capture.format_version < 36) {
            std::fprintf(stderr,
                         "[fs-tap] capture v%u predates v36 pixel-stage ABI state\n",
                         capture.format_version);
            return 2;
        }
        prosper::tools::ReplayFragmentWaveSelection fragment_wave;
        if (!select_fragment_wave_size("fs-tap", fragment_wave)) return 2;
        uint64_t n = 0;
        uint32_t tap_pc = 0;
        if (!prosper::gpu::parse_fragment_tap_selector(f, n, tap_pc)) {
            std::fprintf(stderr, "[fs-tap] invalid draw:pc selector '%s'\n", f);
            return 2;
        }
        const auto draw_label = static_cast<unsigned long long>(n);
        const prosper::tools::ItemIndex item_index =
            prosper::tools::replay_item_index_for_draw(replay, prosper::tools::DrawIndex{n});
        if (item_index != prosper::tools::kNoItemIndex) {
            auto& it = replay.items[prosper::tools::raw(item_index)];
            fragment_wave = prosper::tools::resolve_replay_fragment_wave_size(
                fragment_wave, it.fragment_wave_config_available, it.ps_wave32);
            report_fragment_wave_size("fs-tap", it, fragment_wave, capture.format_version);
            const prosper::tools::OperationIndex operation_index =
                prosper::tools::replay_operation_index_for_draw(
                    replay, prosper::tools::DrawIndex{n});
            const long long operation_label =
                operation_index == prosper::tools::kNoOperationIndex
                    ? -1 : static_cast<long long>(prosper::tools::raw(operation_index));
            if (it.fs_raw_shader_index < replay.raw_shader_versions.size()) {
                const auto& raw = replay.raw_shader_versions[it.fs_raw_shader_index];
                const auto interpolation = prosper::gpu::fragment_interpolation_layout(
                    raw.words.data(), raw.words.size(),
                    it.has_system_inputs ? &it.system_inputs : nullptr,
                    it.has_pixel_inputs ? &it.pixel_inputs : nullptr);
                auto fs = prosper::gpu::recompile_fragment(
                    raw.words.data(), raw.words.size(), it.prt.get(),
                    it.has_system_inputs ? &it.system_inputs : nullptr, UINT32_MAX, &interpolation,
                    fragment_wave.wave32(), {prosper::gpu::RecompileDiagnosticStage::Fragment, 0},
                    it.ps_float_mode, it.float_transport, it.ps_float_flags,
                    prosper::gpu::fragment_export_formats(it.ps), it.ps_launch_rsrc1);
                if (!fs.empty()) {
                    it.set_fs(std::move(fs));
                    std::fprintf(stderr,
                                 "[fs-tap] draw=%llu item=%zu operation=%lld FS re-recompiled "
                                 "at pc=%u with colour tap (%zu words)\n",
                                 draw_label, prosper::tools::raw(item_index), operation_label, tap_pc, it.fs.size());
                } else {
                    std::fprintf(stderr, "[fs-tap] draw %llu: FS re-recompile produced no output "
                                         "(no raw stream / unsupported)\n", draw_label);
                }
            } else {
                std::fprintf(stderr, "[fs-tap] draw %llu: no captured raw FS stream "
                                     "(capsule predates v19)\n", draw_label);
            }
        } else {
            std::fprintf(stderr, "[fs-tap] unrealized semantic draw %llu\n", draw_label);
            return 2;
        }
    }
    if (!compute_override_spec.empty()) {
        char* end = nullptr;
        const long index = std::strtol(compute_override_spec.c_str(), &end, 0);
        if (!end || *end || index < 0 || static_cast<size_t>(index) >= replay.computes.size()) {
            std::fprintf(stderr, "gpu_replay: invalid compute override selector %s\n",
                         compute_override_spec.c_str());
            return 2;
        }
        FILE* file = std::fopen(compute_override_path.c_str(), "rb");
        if (!file || std::fseek(file, 0, SEEK_END) != 0) {
            if (file) std::fclose(file);
            std::fprintf(stderr, "gpu_replay: cannot read compute override %s\n",
                         compute_override_path.c_str());
            return 2;
        }
        const long byte_count = std::ftell(file);
        if (byte_count < 20 || byte_count > 16 * 1024 * 1024 || (byte_count & 3) != 0 ||
            std::fseek(file, 0, SEEK_SET) != 0) {
            std::fclose(file);
            std::fprintf(stderr, "gpu_replay: invalid SPIR-V size for compute override %s\n",
                         compute_override_path.c_str());
            return 2;
        }
        std::vector<uint32_t> words(static_cast<size_t>(byte_count) / sizeof(uint32_t));
        if (std::fread(words.data(), 1, static_cast<size_t>(byte_count), file) !=
                static_cast<size_t>(byte_count) || words[0] != 0x07230203u) {
            std::fclose(file);
            std::fprintf(stderr, "gpu_replay: invalid SPIR-V compute override %s\n",
                         compute_override_path.c_str());
            return 2;
        }
        std::fclose(file);
        auto& overridden = replay.computes[static_cast<size_t>(index)];
        overridden.spirv = std::move(words);
        // Guest-ISA shortcuts cannot stand in for an explicitly substituted SPIR-V program.
        overridden.cpu_fast_path = prosper::gpu::ComputeCpuFastPath::None;
        overridden.terminator_only_program_validated = false;
        allow_mismatch = true;
        std::fprintf(stderr, "[gpureplay] override compute %ld with %ld bytes from %s\n",
                     index, byte_count, compute_override_path.c_str());
    }
    if (compute_only >= 0) {
        if (static_cast<size_t>(compute_only) >= replay.computes.size()) {
            std::fprintf(stderr, "gpu_replay: compute index %d is out of range\n", compute_only);
            return 2;
        }
        const prosper::gpu::ComputeItem& item = replay.computes[static_cast<size_t>(compute_only)];
        replay.operations = {{prosper::gpu::SubmitOperationKind::Dispatch,
                              item.dispatch_index, item.command_order, true}};
        replay.items.clear();
        allow_mismatch = true;
        std::fprintf(stderr, "[gpureplay] selected compute %d (dispatch=%llu code=0x%llx)\n",
                     compute_only, static_cast<unsigned long long>(item.dispatch_index),
                     static_cast<unsigned long long>(item.code_addr));
    }
    if (rtt_seed_addr) {
        const auto seed = std::find_if(replay.rtt_seeds.begin(), replay.rtt_seeds.end(),
            [&](const auto& candidate) { return candidate.guest_addr == rtt_seed_addr; });
        if (seed == replay.rtt_seeds.end()) {
            std::fprintf(stderr, "gpu_replay: RTT seed %016llx not found\n",
                         static_cast<unsigned long long>(rtt_seed_addr));
            return 2;
        }
        const std::vector<uint8_t> rgba = inspect_rtt_seed(*seed);
        if (rgba.empty() || !prosper::test::dump_bmp(
                rtt_seed_path.c_str(), rgba, seed->width, seed->height)) {
            std::fprintf(stderr, "gpu_replay: cannot write RTT seed %s\n",
                         rtt_seed_path.c_str());
            return 2;
        }
        std::fprintf(stderr,
                     "[gpureplay] dumped RTT seed %016llx %ux%u format=%s -> %s\n",
                     static_cast<unsigned long long>(seed->guest_addr), seed->width, seed->height,
                     prosper::gpu::replay_tool::rtt_seed_format_name(seed->format),
                     rtt_seed_path.c_str());
    }
    if (rtt_seed_raw_addr) {
        const auto seed = std::find_if(replay.rtt_seeds.begin(), replay.rtt_seeds.end(),
            [&](const auto& candidate) { return candidate.guest_addr == rtt_seed_raw_addr; });
        if (seed == replay.rtt_seeds.end() || seed->rgba.empty()) {
            std::fprintf(stderr, "gpu_replay: raw RTT seed %016llx not found or empty\n",
                         static_cast<unsigned long long>(rtt_seed_raw_addr));
            return 2;
        }
        FILE* f = std::fopen(rtt_seed_raw_path.c_str(), "wb");
        const bool wrote = f && std::fwrite(seed->rgba.data(), 1, seed->rgba.size(), f) == seed->rgba.size();
        const bool closed = f && std::fclose(f) == 0;
        if (!wrote || !closed) {
            std::fprintf(stderr, "gpu_replay: cannot write raw RTT seed %s\n",
                         rtt_seed_raw_path.c_str());
            return 2;
        }
        std::fprintf(stderr, "[gpureplay] dumped raw RTT seed %016llx %ux%u format=%s bytes=%zu -> %s\n",
                     static_cast<unsigned long long>(seed->guest_addr), seed->width, seed->height,
                     prosper::gpu::replay_tool::rtt_seed_format_name(seed->format), seed->rgba.size(),
                     rtt_seed_raw_path.c_str());
    }
    if (graph_only) {
        prosper::gpu::GpuDependencyGraph graph;
        if (!prosper::gpu::build_gpu_dependency_graph(replay, graph, error)) {
            std::fprintf(stderr, "gpu_replay: cannot build dependency graph: %s\n", error.c_str()); return 2;
        }
        if (graph_json_path.empty()) print_graph(graph, replay);
        else if (!write_graph_json(graph_json_path, graph)) {
            std::fprintf(stderr, "gpu_replay: cannot write graph JSON %s\n", graph_json_path.c_str()); return 2;
        }
        return 0;
    }
    // #2373: enumerate a draw's bindings instead of probing for them. `--inspect-only` has always
    // printed this table for COMPUTE dispatches and never for draws, so answering "what does this
    // draw sample, and what is in it" meant one process launch per candidate index — 65 of them to
    // find nine textures on Sonic Origins (#1871), and a wrong guess reads identically to a capture
    // gap. That question is the last step of most wrong-pixel investigations.
    if (!list_resources_spec.empty()) {
        const size_t colon = list_resources_spec.find(':');
        char* draw_end = nullptr;
        const unsigned long long draw_index =
            std::strtoull(list_resources_spec.c_str(), &draw_end, 0);
        const std::string stage = colon == std::string::npos
            ? std::string() : list_resources_spec.substr(colon + 1);
        const prosper::tools::ItemIndex di = colon != std::string::npos &&
                          draw_end == list_resources_spec.c_str() + colon
            ? prosper::tools::replay_item_index_for_draw(replay, prosper::tools::DrawIndex{draw_index}) : prosper::tools::kNoItemIndex;
        if (di == prosper::tools::kNoItemIndex || (stage != "vs" && stage != "ps")) {
            std::fprintf(stderr, "gpu_replay: invalid selector %s (want DRAW:vs|ps)\n",
                         list_resources_spec.c_str());
            return 2;
        }
        const auto* table = stage == "vs" ? replay.items[prosper::tools::raw(di)].vrt.get() : replay.items[prosper::tools::raw(di)].prt.get();
        if (!table) {
            std::printf("draw %llu %s: no captured resource table\n", draw_index, stage.c_str());
            return 0;
        }
        std::printf("draw %llu %s: %zu resource(s)\n", draw_index, stage.c_str(),
                    table->resources.size());
        for (const auto& r : table->resources) {
            // `bytes` is what --dump-resource would write, and 0 marks exactly the case that used to
            // be indistinguishable from a wrong binding number.
            std::printf("  binding=%-3u cls=%u fmt=%u comps=%u %ux%ux%u stride=%u "
                        "addr=0x%llx size=%llu bytes=%llu%s\n",
                        r.binding, static_cast<unsigned>(r.cls), static_cast<unsigned>(r.format),
                        r.num_components, r.width, r.height, r.depth, r.stride,
                        static_cast<unsigned long long>(r.gpu_addr),
                        static_cast<unsigned long long>(r.size),
                        static_cast<unsigned long long>(r.host_data ? r.host_data_size : 0),
                        r.host_data ? ""
                        : r.replay_source_unavailable
                            ? "  <- source unmapped live: all-zero fallback, no bytes by design"
                            : "  <- no captured bytes");
        }
        if (positional.size() == 1 && !inspect && dump_spec.empty()) return 0;
    }
    if (!dump_spec.empty()) {
        size_t c1 = dump_spec.find(':'), c2 = c1 == std::string::npos ? c1 : dump_spec.find(':', c1 + 1);
        if (c1 == std::string::npos || c2 == std::string::npos) { usage(argv[0]); return 2; }
        char* draw_end = nullptr;
        const unsigned long long draw_index = std::strtoull(dump_spec.c_str(), &draw_end, 0);
        const prosper::tools::ItemIndex di = dump_spec[0] != '-' && draw_end == dump_spec.c_str() + c1
            ? prosper::tools::replay_item_index_for_draw(replay, prosper::tools::DrawIndex{draw_index}) : prosper::tools::kNoItemIndex;
        std::string stage = dump_spec.substr(c1 + 1, c2 - c1 - 1);
        int binding = std::atoi(dump_spec.c_str() + c2 + 1);
        if (di == prosper::tools::kNoItemIndex || (stage != "vs" && stage != "ps")) {
            std::fprintf(stderr, "gpu_replay: invalid resource selector %s\n", dump_spec.c_str()); return 2;
        }
        const auto* table = stage == "vs" ? replay.items[prosper::tools::raw(di)].vrt.get() : replay.items[prosper::tools::raw(di)].prt.get();
        const prosper::gpu::ShaderResource* found = nullptr;
        if (table) for (const auto& resource : table->resources)
            if (static_cast<int>(resource.binding) == binding) { found = &resource; break; }
        // #2373: one message used to cover three different failures — no table, no such binding, and
        // a binding captured without bytes — and only the LAST is a capture defect. Reading it as
        // that one is how a wrong guess at a binding number gets published as "the bundle did not
        // retain the sampled bytes". Say which, and on a wrong guess name the bindings that DO
        // exist, since the answer the caller wants is almost always one of them.
        if (!table) {
            std::fprintf(stderr,
                         "gpu_replay: draw %llu stage %s has no captured resource table "
                         "(so no binding can be dumped; this is not a per-binding capture gap)\n",
                         draw_index, stage.c_str());
            return 2;
        }
        if (!found) {
            std::string present;
            for (const auto& resource : table->resources) {
                if (!present.empty()) present += ", ";
                present += std::to_string(resource.binding);
            }
            std::fprintf(stderr,
                         "gpu_replay: draw %llu stage %s has no binding %d. Present: %s\n",
                         draw_index, stage.c_str(), binding,
                         present.empty() ? "(none)" : present.c_str());
            return 2;
        }
        if (!found->host_data && found->replay_source_unavailable) {
            // #3807: not a gap. The live renderer found nothing mapped there and bound zeros.
            std::fprintf(stderr,
                         "gpu_replay: draw %llu stage %s binding %d had no mapped source live; the "
                         "renderer bound its all-zero fallback and the capture recorded that, so "
                         "there are no bytes to dump\n",
                         draw_index, stage.c_str(), binding);
            return 2;
        }
        if (!found->host_data) {
            std::fprintf(stderr,
                         "gpu_replay: draw %llu stage %s binding %d exists but was captured "
                         "WITHOUT bytes (this one IS a capture gap)\n",
                         draw_index, stage.c_str(), binding);
            return 2;
        }
        FILE* f = std::fopen(dump_path.c_str(), "wb");
        if (!f || std::fwrite(found->host_data, 1, static_cast<size_t>(found->host_data_size), f) != found->host_data_size) {
            if (f) std::fclose(f); std::fprintf(stderr, "gpu_replay: cannot write %s\n", dump_path.c_str()); return 2;
        }
        std::fclose(f);
        std::fprintf(stderr, "[gpureplay] dumped %s (%llu bytes) to %s\n", dump_spec.c_str(),
                     static_cast<unsigned long long>(found->host_data_size), dump_path.c_str());
    }
    if (!shader_spec.empty()) {
        bool shared = false;
        const auto* words = prosper::tools::select_recompiled_shader(
            replay, shader_spec, shared, error);
        if (!words) {
            std::fprintf(stderr, "gpu_replay: %s\n", error.c_str()); return 2;
        }
        FILE* f = std::fopen(shader_path.c_str(), "wb"); size_t bytes = words->size() * sizeof(uint32_t);
        if (!f || std::fwrite(words->data(), 1, bytes, f) != bytes) {
            if (f) std::fclose(f); std::fprintf(stderr, "gpu_replay: cannot write %s\n", shader_path.c_str()); return 2;
        }
        std::fclose(f);
        std::fprintf(stderr, "[gpureplay] dumped %s (%zu bytes, %s) to %s\n", shader_spec.c_str(),
                     bytes, shared ? "shared" : "owned", shader_path.c_str());
    }
    if (!realized_shader_spec.empty()) {
        const auto* raw = prosper::tools::select_realized_raw_shader(
            replay, realized_shader_spec, error);
        if (!raw) {
            std::fprintf(stderr, "gpu_replay: %s\n", error.c_str());
            return 2;
        }
        FILE* f = std::fopen(realized_shader_path.c_str(), "wb");
        const size_t bytes = raw->words.size() * sizeof(uint32_t);
        if (!f || std::fwrite(raw->words.data(), 1, bytes, f) != bytes) {
            if (f) std::fclose(f);
            std::fprintf(stderr, "gpu_replay: cannot write %s\n", realized_shader_path.c_str());
            return 2;
        }
        std::fclose(f);
        std::fprintf(stderr, "[gpureplay] dumped realized shader %s (%zu bytes) to %s\n",
                     realized_shader_spec.c_str(), bytes, realized_shader_path.c_str());
        if (positional.size() == 1 && !inspect) return 0;
    }
    if (!failed_shader_spec.empty()) {
        const size_t colon = failed_shader_spec.find(':');
        char* failure_end = nullptr;
        const long failure_index = std::strtol(failed_shader_spec.c_str(), &failure_end, 0);
        char* stage_end = nullptr;
        const long stage_index = colon == std::string::npos ? -1 :
            std::strtol(failed_shader_spec.c_str() + colon + 1, &stage_end, 0);
        if (colon == std::string::npos || failure_end != failed_shader_spec.c_str() + colon ||
            !stage_end || *stage_end || failure_index < 0 || stage_index < 0 ||
            static_cast<size_t>(failure_index) >= replay.failure_diagnostics.size() ||
            static_cast<size_t>(stage_index) >=
                replay.failure_diagnostics[static_cast<size_t>(failure_index)].stages.size()) {
            std::fprintf(stderr, "gpu_replay: invalid failed-shader selector %s\n",
                         failed_shader_spec.c_str());
            return 2;
        }
        const auto& stage = replay.failure_diagnostics[static_cast<size_t>(failure_index)]
                                .stages[static_cast<size_t>(stage_index)];
        if (stage.raw_shader_index >= replay.raw_shader_versions.size()) {
            std::fprintf(stderr, "gpu_replay: failed shader %s has no captured raw stream\n",
                         failed_shader_spec.c_str());
            return 2;
        }
        const auto& words = replay.raw_shader_versions[stage.raw_shader_index].words;
        FILE* f = std::fopen(failed_shader_path.c_str(), "wb");
        const size_t bytes = words.size() * sizeof(uint32_t);
        if (!f || std::fwrite(words.data(), 1, bytes, f) != bytes) {
            if (f) std::fclose(f);
            std::fprintf(stderr, "gpu_replay: cannot write %s\n", failed_shader_path.c_str());
            return 2;
        }
        std::fclose(f);
        std::fprintf(stderr, "[gpureplay] dumped failed shader %s (%zu bytes) to %s\n",
                     failed_shader_spec.c_str(), bytes, failed_shader_path.c_str());
        if (positional.size() == 1 && !inspect) return 0;
    }
    if (!retry_failed_chain_spec.empty()) {
        char* failure_end = nullptr;
        const long failure_index = std::strtol(
            retry_failed_chain_spec.c_str(), &failure_end, 0);
        if (!failure_end || *failure_end || failure_index < 0 ||
            static_cast<size_t>(failure_index) >= replay.failure_diagnostics.size()) {
            std::fprintf(stderr, "gpu_replay: invalid failed-chain selector %s\n",
                         retry_failed_chain_spec.c_str());
            return 2;
        }
        const auto& failure = replay.failure_diagnostics[static_cast<size_t>(failure_index)];
        report_float_transport("retry-failed-chain", failure.float_transport,
                               "failure", static_cast<uint64_t>(failure_index), capture_retains_float_transport(capture.format_version));
        if (failure.stages.size() < 2 ||
            failure.stages[0].stage != prosper::gpu::ShaderProgramStage::Vertex ||
            failure.stages[1].stage != prosper::gpu::ShaderProgramStage::Vertex) {
            std::fprintf(stderr,
                         "gpu_replay: failure %s does not retain a split vertex chain\n",
                         retry_failed_chain_spec.c_str());
            return 2;
        }
        const auto& prolog_stage = failure.stages[0];
        const auto& main_stage = failure.stages[1];
        if (prolog_stage.raw_shader_index >= replay.raw_shader_versions.size() ||
            main_stage.raw_shader_index >= replay.raw_shader_versions.size()) {
            std::fprintf(stderr,
                         "gpu_replay: failed chain %s has no captured raw streams\n",
                         retry_failed_chain_spec.c_str());
            return 2;
        }
        if (prolog_stage.resource_table_present != prolog_stage.resource_table.present ||
            prolog_stage.resource_count != prolog_stage.resource_table.resources.size()) {
            std::fprintf(stderr,
                         "gpu_replay: failed chain %s lacks exact resource metadata "
                         "(capture predates v35)\n", retry_failed_chain_spec.c_str());
            return 2;
        }
        prosper::gpu::ShaderResourceTable table;
        table.resources.reserve(prolog_stage.resource_table.resources.size());
        for (const auto& captured : prolog_stage.resource_table.resources)
            table.resources.push_back(captured.resource);
        // build_stage_table installed the draw's vertex count in the vertex table before the
        // live chain compile. The captured table serializes descriptors only; reconstruct this
        // non-descriptor compile argument from the failed draw's own packet count.
        table.vertices_per_instance = failure.vertex_count;
        table.instances = failure.instance_count;
        const auto& prolog = replay.raw_shader_versions[prolog_stage.raw_shader_index];
        const auto& main = replay.raw_shader_versions[main_stage.raw_shader_index];
        const prosper::gpu::ShaderResourceTable* resources =
            prolog_stage.resource_table.present ? &table : nullptr;
        const bool exact = failure.vertex_retry_config_available;
        const prosper::gpu::PixelInputMapping* pixel_inputs =
            exact && failure.has_pixel_inputs ? &failure.pixel_inputs : nullptr;
        std::vector<uint32_t> spirv;
        uint32_t provisional_s3 = 0;
        size_t linked_dwords = 0;
        if (!probe_ngg_workgroup_s3_spec.empty() || probe_ngg_full_four_wave) {
            if (!exact || !resources || !failure.vertex_count ||
                failure.vertex_lds_dwords > 16384u) {
                std::fprintf(stderr,
                             "gpu_replay: workgroup compile probe requires captured resources, "
                             "vertex count and LDS settings\n");
                return 2;
            }
            if (!probe_ngg_full_four_wave) {
                const char* s3_text = probe_ngg_workgroup_s3_spec.c_str();
                char* s3_end = nullptr;
                errno = 0;
                const unsigned long long parsed = std::strtoull(s3_text, &s3_end, 0);
                if (probe_ngg_workgroup_s3_spec.size() < 3 || s3_text[0] != '0' ||
                    (s3_text[1] != 'x' && s3_text[1] != 'X') || !s3_end || *s3_end ||
                    errno == ERANGE || parsed > UINT32_MAX) {
                    std::fprintf(stderr,
                                 "gpu_replay: workgroup compile probe requires explicit 0xS3\n");
                    return 2;
                }
                provisional_s3 = static_cast<uint32_t>(parsed);
            }
            const auto info = prosper::gpu::rdna2_vertex_prolog_info(
                prolog.words.data(), prolog.words.size());
            const size_t main_span = prosper::gpu::rdna2_recompile_code_span(
                main.words.data(), main.words.size());
            if (!info.valid || !main_span || info.prefix_dwords > SIZE_MAX - main_span) {
                std::fprintf(stderr, "gpu_replay: workgroup compile probe cannot link this chain\n");
                return 2;
            }
            std::vector<uint32_t> linked;
            linked.reserve(info.prefix_dwords + main_span);
            linked.insert(linked.end(), prolog.words.begin(),
                          prolog.words.begin() + info.prefix_dwords);
            linked.insert(linked.end(), main.words.begin(), main.words.begin() + main_span);
            linked_dwords = linked.size();
            spirv = prosper::gpu::recompile_ngg_exports_for_test(
                linked.data(), linked.size(), probe_ngg_full_four_wave ? 10u :
                    (probe_ngg_packed_offsets ? 2u : 0u),
                failure.vertex_lds_dwords * 4u,
                resources, failure.vertex_count, provisional_s3,
                {prosper::gpu::RecompileDiagnosticStage::Vertex, main_stage.program_addr},
                probe_ngg_packed_offsets || probe_ngg_full_four_wave,
                probe_ngg_full_four_wave, probe_ngg_native_wave64,
                probe_ngg_trace_pc, probe_ngg_trace_vgpr);
        } else {
            spirv = prosper::gpu::recompile_vertex_chain(
                prolog.words.data(), prolog.words.size(), main.words.data(), main.words.size(),
                resources, pixel_inputs, exact && failure.capture_vertex_position,
                exact ? failure.vertex_lds_dwords : 0u,
                {prosper::gpu::RecompileDiagnosticStage::Vertex, main_stage.program_addr},
                failure.float_transport, failure.vertex_float_mode);
        }
        const std::string reason = spirv.empty()
            ? prosper::gpu::last_terminal_reject_reason(main_stage.program_addr) : "";
        std::fprintf(stderr,
                     "[retry-failed-chain] %s %s resources=%zu vertices=%u spirv-dwords=%zu "
                     "config=%s lds=%u pixel-inputs=%d capture-position=%d reason=%s\n",
                     retry_failed_chain_spec.c_str(),
                     spirv.empty() ? "rejected" : "recompiled", table.resources.size(),
                     table.vertices_per_instance, spirv.size(),
                     exact ? "captured" : "defaults",
                     exact ? failure.vertex_lds_dwords : 0u,
                     exact && failure.has_pixel_inputs,
                     exact && failure.capture_vertex_position,
                     reason.empty() ? "unrecorded" : reason.c_str());
        if (probe_ngg_full_four_wave)
            std::fprintf(stderr,
                         "[ngg-workgroup-probe] COMPILE ONLY, not a raster/ABI proof; "
                         "full-four-wave=1 native-wave64=%d trace-pc=%u trace-vgpr=%u "
                         "s3=unbound-launch-input "
                         "linked-dwords=%zu result=%s\n",
                         probe_ngg_native_wave64, probe_ngg_trace_pc,
                         probe_ngg_trace_vgpr, linked_dwords,
                         spirv.empty() ? "rejected" : "module-emitted");
        else if (!probe_ngg_workgroup_s3_spec.empty())
            std::fprintf(stderr,
                         "[ngg-workgroup-probe] COMPILE ONLY, not a raster/ABI proof; "
                         "provisional-s3=0x%08x packed-offsets=%d linked-dwords=%zu result=%s\n",
                         provisional_s3, probe_ngg_packed_offsets, linked_dwords,
                         spirv.empty() ? "rejected" : "module-emitted");
        if (!retry_failed_chain_spv_path.empty()) {
            if (spirv.empty()) {
                std::fprintf(stderr,
                             "gpu_replay: refusing chain SPIR-V export: empty module\n");
                return 1;
            }
            FILE* f = std::fopen(retry_failed_chain_spv_path.c_str(), "wb");
            if (!f) {
                std::fprintf(stderr, "gpu_replay: cannot write chain SPIR-V %s: %s\n",
                             retry_failed_chain_spv_path.c_str(), std::strerror(errno));
                return 2;
            }
            const size_t written = std::fwrite(spirv.data(), sizeof(uint32_t), spirv.size(), f);
            const int closed = std::fclose(f);
            if (written != spirv.size() || closed != 0) {
                std::fprintf(stderr, "gpu_replay: cannot finish writing chain SPIR-V %s\n",
                             retry_failed_chain_spv_path.c_str());
                return 2;
            }
            std::fprintf(stderr, "[retry-failed-chain] wrote %zu SPIR-V dwords to %s\n",
                         spirv.size(), retry_failed_chain_spv_path.c_str());
        }
        if (positional.size() == 1 && !inspect) return spirv.empty() ? 1 : 0;
    }
    if (!retry_failed_stage_spec.empty()) {
        const size_t colon = retry_failed_stage_spec.find(':');
        char* failure_end = nullptr;
        const long failure_index = std::strtol(
            retry_failed_stage_spec.c_str(), &failure_end, 0);
        char* stage_end = nullptr;
        const long stage_index = colon == std::string::npos ? -1 :
            std::strtol(retry_failed_stage_spec.c_str() + colon + 1, &stage_end, 0);
        if (colon == std::string::npos ||
            failure_end != retry_failed_stage_spec.c_str() + colon ||
            !stage_end || *stage_end || failure_index < 0 || stage_index < 0 ||
            static_cast<size_t>(failure_index) >= replay.failure_diagnostics.size() ||
            static_cast<size_t>(stage_index) >= replay.failure_diagnostics[
                static_cast<size_t>(failure_index)].stages.size()) {
            std::fprintf(stderr, "gpu_replay: invalid failed-stage selector %s\n",
                         retry_failed_stage_spec.c_str());
            return 2;
        }
        const auto& failure = replay.failure_diagnostics[static_cast<size_t>(failure_index)];
        const auto& stage = failure.stages[static_cast<size_t>(stage_index)];
        report_float_transport("retry-failed-stage",
            stage.stage == prosper::gpu::ShaderProgramStage::Compute
                ? stage.recompile_config.float_transport : failure.float_transport,
            "failure", static_cast<uint64_t>(failure_index), capture_retains_float_transport(capture.format_version));
        if (std::getenv("PROSPER_SHADER_DUMP_SUCCESS") &&
            stage.stage != prosper::gpu::ShaderProgramStage::Compute)
            std::fprintf(stderr,
                         "[gpureplay] PROSPER_SHADER_DUMP_SUCCESS does not dump graphics retries;\n"
                         "            use --retry-failed-stage-spv PATH for this stage's SPIR-V.\n");
        if (stage.raw_shader_index >= replay.raw_shader_versions.size()) {
            std::fprintf(stderr, "gpu_replay: failed stage %s has no captured raw stream\n",
                         retry_failed_stage_spec.c_str());
            return 2;
        }
        if (stage.resource_table_present != stage.resource_table.present ||
            stage.resource_count != stage.resource_table.resources.size()) {
            std::fprintf(stderr,
                         "gpu_replay: failed stage %s lacks exact resource metadata "
                         "(capture predates v35)\n", retry_failed_stage_spec.c_str());
            return 2;
        }
        prosper::gpu::ShaderResourceTable table;
        table.resources.reserve(stage.resource_table.resources.size());
        for (const auto& captured : stage.resource_table.resources)
            table.resources.push_back(captured.resource);
        const auto& raw = replay.raw_shader_versions[stage.raw_shader_index];
        const prosper::gpu::ShaderResourceTable* resources =
            stage.resource_table.present ? &table : nullptr;
        std::vector<uint32_t> spirv;
        switch (stage.stage) {
            case prosper::gpu::ShaderProgramStage::Vertex:
                spirv = prosper::gpu::recompile_vertex(
                    raw.words.data(), raw.words.size(), resources, nullptr, false, 0,
                    {prosper::gpu::RecompileDiagnosticStage::Vertex, stage.program_addr},
                    failure.float_transport, failure.vertex_float_mode);
                break;
            case prosper::gpu::ShaderProgramStage::Fragment: {
                // v61 carries the same pixel/system-input and wave ABI used by live compilation.
                // Older files remain retryable but their default ABI is explicitly unverified.
                const auto* pixel_inputs = failure.fragment_retry_config_available &&
                        failure.has_pixel_inputs ? &failure.pixel_inputs : nullptr;
                const auto* system_inputs = failure.fragment_retry_config_available &&
                        failure.has_system_inputs ? &failure.system_inputs : nullptr;
                const auto interpolation = failure.fragment_retry_config_available
                    ? prosper::gpu::fragment_interpolation_layout(
                          raw.words.data(), raw.words.size(), system_inputs, pixel_inputs)
                    : prosper::gpu::FragmentInterpolationLayout{};
                std::fprintf(stderr,
                             "[retry-failed-stage] fragment-abi=%s pixel-inputs=%u "
                             "system-inputs=%u wave=%s\n",
                             failure.fragment_retry_config_available ? "captured" : "unknown/defaults",
                             pixel_inputs ? 1u : 0u, system_inputs ? 1u : 0u,
                             !failure.fragment_retry_config_available ? "unknown(default=64)" :
                                 (failure.ps_wave32 ? "32" : "64"));
                if (failure.ps_float_mode.available)
                    std::fprintf(stderr, "[retry-failed-stage] fragment-float-mode=0x%02x "
                                         "source=captured\n",
                                 static_cast<unsigned>(failure.ps_float_mode.value));
                else
                    std::fprintf(stderr, "[retry-failed-stage] fragment-float-mode=unavailable "
                                         "source=legacy-unknown\n");
                report_fragment_float_flags("retry-failed-stage", failure.ps_float_flags,
                    failure.ps_launch_rsrc1, "failure", static_cast<uint64_t>(failure_index), capture.format_version);
                // Preserve the real program address in rejection diagnostics and deduplication.
                spirv = prosper::gpu::recompile_fragment(
                    raw.words.data(), raw.words.size(), resources, system_inputs,
                    /*pcrel_dispatch_target=*/UINT32_MAX,
                    failure.fragment_retry_config_available ? &interpolation : nullptr,
                    failure.fragment_retry_config_available && failure.ps_wave32,
                    {prosper::gpu::RecompileDiagnosticStage::Fragment, stage.program_addr},
                    failure.ps_float_mode, failure.float_transport, failure.ps_float_flags,
                    // #4703: a failure record without its pipeline cannot name the targets, so
                    // it retries with the historical f16/float module and says so.
                    failure.pipeline_present
                        ? prosper::gpu::fragment_export_formats(failure.pipeline)
                        : prosper::gpu::FragmentExportFormats{},
                    failure.ps_launch_rsrc1);
                if (!failure.pipeline_present)
                    std::fprintf(stderr, "[retry-failed-stage] fragment-export-formats=unavailable "
                                         "(no captured pipeline; f16 decode, float outputs)\n");
                break;
            }
            case prosper::gpu::ShaderProgramStage::Compute:
                if (!prosper::tools::recompile_failed_compute_stage(
                        stage, replay.raw_shader_versions, spirv, error)) {
                    std::fprintf(stderr, "gpu_replay: %s\n", error.c_str());
                    return 2;
                }
                break;
        }
        const prosper::gpu::DescriptorValidationReport retry_contract =
            prosper::tools::validate_recompiled_failed_stage_contract(
                stage.stage, spirv, resources);
        std::fprintf(stderr,
                     "[retry-failed-stage] %s %s resources=%zu spirv-dwords=%zu contract=%s\n",
                     retry_failed_stage_spec.c_str(),
                     spirv.empty() ? "rejected" : "recompiled",
                     table.resources.size(), spirv.size(),
                     retry_contract.ok() ? "accepted" : "rejected");
        for (const auto& issue : retry_contract.issues) {
            if (!issue.error) continue;
            std::fprintf(stderr,
                         "[retry-failed-stage] contract error=%s set=%u binding=%u "
                         "required=%llu available=%llu\n",
                         prosper::gpu::descriptor_issue_name(issue.code), issue.set,
                         issue.binding,
                         static_cast<unsigned long long>(issue.required_bytes),
                         static_cast<unsigned long long>(issue.available_bytes));
        }
        if (!retry_failed_stage_spv_path.empty()) {
            // Open only after admission, preserving any existing output on a failed retry.
            // This checks the descriptor contract; offline spirv-val still validates the module.
            if (spirv.empty() || !retry_contract.ok()) {
                std::fprintf(stderr,
                             "gpu_replay: refusing retry SPIR-V export: empty module or rejected descriptor contract\n");
                return 1;
            }
            FILE* f = std::fopen(retry_failed_stage_spv_path.c_str(), "wb");
            if (!f) {
                std::fprintf(stderr, "gpu_replay: cannot write retry SPIR-V %s: %s\n",
                             retry_failed_stage_spv_path.c_str(), std::strerror(errno));
                return 2;
            }
            const size_t written = std::fwrite(spirv.data(), sizeof(uint32_t), spirv.size(), f);
            const int closed = std::fclose(f);
            if (written != spirv.size() || closed != 0) {
                std::fprintf(stderr, "gpu_replay: cannot finish writing retry SPIR-V %s\n",
                             retry_failed_stage_spv_path.c_str());
                return 2;
            }
            std::fprintf(stderr, "[retry-failed-stage] wrote %zu SPIR-V dwords to %s\n",
                         spirv.size(), retry_failed_stage_spv_path.c_str());
        }
        if (positional.size() == 1 && !inspect)
            return spirv.empty() || !retry_contract.ok() ? 1 : 0;
    }
    if (!compute_shader_spec.empty()) {
        char* end = nullptr;
        const long index = std::strtol(compute_shader_spec.c_str(), &end, 0);
        if (!end || *end || index < 0 || static_cast<size_t>(index) >= replay.computes.size()) {
            std::fprintf(stderr, "gpu_replay: invalid compute selector %s\n",
                         compute_shader_spec.c_str());
            return 2;
        }
        const auto& words = replay.computes[static_cast<size_t>(index)].spirv;
        FILE* f = std::fopen(compute_shader_path.c_str(), "wb");
        const size_t bytes = words.size() * sizeof(uint32_t);
        if (!f || std::fwrite(words.data(), 1, bytes, f) != bytes) {
            if (f) std::fclose(f);
            std::fprintf(stderr, "gpu_replay: cannot write %s\n", compute_shader_path.c_str());
            return 2;
        }
        std::fclose(f);
        std::fprintf(stderr, "[gpureplay] dumped compute %ld (%zu bytes) to %s\n",
                     index, bytes, compute_shader_path.c_str());
    }
    // The GUEST stream for a realized compute. `--dump-failed-shader` already exposes this for a
    // FAILED stage, which left the common case unreachable: a dispatch that ran and produced wrong
    // data is exactly the one whose original RDNA2 you want to disassemble, and it is never a
    // failure. Answering "does the guest use an instruction our SPIR-V does not contain?" needed
    // both halves, and only one existed.
    if (!compute_raw_spec.empty()) {
        char* end = nullptr;
        const long index = std::strtol(compute_raw_spec.c_str(), &end, 0);
        if (!end || *end || index < 0 || static_cast<size_t>(index) >= replay.computes.size()) {
            std::fprintf(stderr, "gpu_replay: invalid compute selector %s\n",
                         compute_raw_spec.c_str());
            return 2;
        }
        const auto& compute = replay.computes[static_cast<size_t>(index)];
        if (compute.raw_shader_index >= replay.raw_shader_versions.size()) {
            std::fprintf(stderr,
                         "gpu_replay: compute %ld retains no raw guest stream "
                         "(capture predates v39, or the program was not recorded)\n", index);
            return 2;
        }
        const auto& raw = replay.raw_shader_versions[compute.raw_shader_index];
        const size_t bytes = raw.words.size() * sizeof(uint32_t);
        FILE* f = std::fopen(compute_raw_path.c_str(), "wb");
        // fclose is CHECKED, unlike the sibling dumps. A guest stream is small enough to sit
        // entirely inside stdio's buffer -- this one is 2 KiB against a 4 KiB default -- so nothing
        // reaches the filesystem until the close, and ENOSPC/EDQUOT surfaces THERE and nowhere
        // earlier. Ignoring it would print "dumped" and exit 0 over a truncated or empty file, on a
        // machine whose scratch filesystem hits EDQUOT routinely. That is the exact shape this flag
        // exists to avoid: an instrument that reports success while producing nothing.
        const bool wrote = f && std::fwrite(raw.words.data(), 1, bytes, f) == bytes;
        const bool closed = f && std::fclose(f) == 0;
        if (!wrote || !closed) {
            std::fprintf(stderr, "gpu_replay: cannot write %s\n", compute_raw_path.c_str());
            return 2;
        }
        std::fprintf(stderr,
                     "[gpureplay] dumped compute %ld raw guest stream code=0x%llx "
                     "(%zu dwords, %zu bytes, endpgm=%d) to %s\n",
                     index, static_cast<unsigned long long>(compute.code_addr),
                     raw.words.size(), bytes, raw.has_endpgm ? 1 : 0, compute_raw_path.c_str());
    }
    if (!compute_resource_spec.empty()) {
        const size_t colon = compute_resource_spec.find(':');
        char* index_end = nullptr;
        const long index = std::strtol(compute_resource_spec.c_str(), &index_end, 0);
        char* binding_end = nullptr;
        const long binding = colon == std::string::npos ? -1 :
            std::strtol(compute_resource_spec.c_str() + colon + 1, &binding_end, 0);
        if (colon == std::string::npos || index_end != compute_resource_spec.c_str() + colon ||
            !binding_end || *binding_end || index < 0 || binding < 0 ||
            static_cast<size_t>(index) >= replay.computes.size()) {
            std::fprintf(stderr, "gpu_replay: invalid compute resource selector %s\n",
                         compute_resource_spec.c_str());
            return 2;
        }
        const auto& compute = replay.computes[static_cast<size_t>(index)];
        const prosper::gpu::ShaderResource* found = nullptr;
        if (compute.resources)
            for (const auto& resource : compute.resources->resources)
                if (resource.binding == static_cast<uint32_t>(binding)) {
                    found = &resource;
                    break;
                }
        if (!found || !found->host_data) {
            std::fprintf(stderr, "gpu_replay: compute resource %s not found or has no captured bytes\n",
                         compute_resource_spec.c_str());
            return 2;
        }
        FILE* f = std::fopen(compute_resource_path.c_str(), "wb");
        if (!f || std::fwrite(found->host_data, 1, static_cast<size_t>(found->host_data_size), f) !=
                      found->host_data_size) {
            if (f) std::fclose(f);
            std::fprintf(stderr, "gpu_replay: cannot write %s\n", compute_resource_path.c_str());
            return 2;
        }
        std::fclose(f);
        std::fprintf(stderr, "[gpureplay] dumped compute resource %s (%llu bytes) to %s\n",
                     compute_resource_spec.c_str(),
                     static_cast<unsigned long long>(found->host_data_size),
                     compute_resource_path.c_str());
    }
    PostComputeDumpRequest post_compute_dump;
    PostComputeDumpRequest* post_compute_dump_ptr = nullptr;
    if (!post_compute_resource_spec.empty()) {
        const size_t colon = post_compute_resource_spec.find(':');
        const char* index_begin = post_compute_resource_spec.c_str();
        char* index_end = nullptr;
        errno = 0;
        const unsigned long long index = std::strtoull(index_begin, &index_end, 0);
        const bool index_out_of_range = errno == ERANGE || index > SIZE_MAX;
        const char* binding_begin = colon == std::string::npos ? index_begin :
            index_begin + colon + 1;
        char* binding_end = nullptr;
        errno = 0;
        const unsigned long long binding = colon == std::string::npos ? UINT64_MAX :
            std::strtoull(binding_begin, &binding_end, 0);
        if (colon == std::string::npos ||
            index_end == index_begin || index_end != index_begin + colon ||
            *index_begin == '-' || index_out_of_range ||
            !binding_end || binding_end == binding_begin || *binding_end ||
            *binding_begin == '-' || errno == ERANGE || binding > UINT32_MAX ||
            static_cast<size_t>(index) >= replay.computes.size()) {
            std::fprintf(stderr, "gpu_replay: invalid post-compute resource selector %s\n",
                         post_compute_resource_spec.c_str());
            return 2;
        }
        post_compute_dump.compute_index = static_cast<size_t>(index);
        post_compute_dump.dispatch_index =
            replay.computes[post_compute_dump.compute_index].dispatch_index;
        post_compute_dump.binding = static_cast<uint32_t>(binding);
        if (!prosper::tools::snapshot_post_compute_resource(
                replay.computes[post_compute_dump.compute_index].resources.get(),
                post_compute_dump.binding, post_compute_dump.captured_seed,
                post_compute_dump.error)) {
            std::fprintf(stderr, "gpu_replay: cannot arm post-compute resource %s: %s\n",
                         post_compute_resource_spec.c_str(),
                         post_compute_dump.error.c_str());
            return 2;
        }
        size_t matches = 0;
        for (size_t operation_index = 0; operation_index < replay.operations.size();
             ++operation_index) {
            const auto& operation = replay.operations[operation_index];
            if (operation.kind != prosper::gpu::SubmitOperationKind::Dispatch ||
                operation.source_index != post_compute_dump.dispatch_index ||
                !operation.realized)
                continue;
            post_compute_dump.operation_index = operation_index;
            ++matches;
        }
        if (matches != 1) {
            std::fprintf(stderr,
                         "gpu_replay: post-compute selector %s resolves to %zu realized "
                         "operations (expected exactly one)\n",
                         post_compute_resource_spec.c_str(), matches);
            return 2;
        }
        post_compute_dump_ptr = &post_compute_dump;
        allow_mismatch = true;
        std::fprintf(stderr,
                     "[post-compute-resource] armed compute=%zu dispatch=%llu operation=%zu "
                     "binding=%u before-raw=%016llx before-linear=%016llx\n",
                     post_compute_dump.compute_index,
                     static_cast<unsigned long long>(post_compute_dump.dispatch_index),
                     post_compute_dump.operation_index, post_compute_dump.binding,
                     static_cast<unsigned long long>(post_compute_dump.captured_seed.raw_hash),
                     static_cast<unsigned long long>(post_compute_dump.captured_seed.linear_hash));
    }
    size_t selected_operation_limit = post_compute_dump_ptr
        ? post_compute_dump.operation_index + 1 : SIZE_MAX;
    if (draw_selected) {
        if (draw_last < draw_first) {
            std::fprintf(stderr, "gpu_replay: draw range %llu:%llu is out of range\n",
                         static_cast<unsigned long long>(draw_first),
                         static_cast<unsigned long long>(draw_last));
            return 2;
        }
        std::vector<prosper::gpu::DrawItem> selected;
        std::unordered_set<uint64_t> selected_draw_indexes;
        for (auto& item : replay.items) {
            if (item.draw_index < draw_first || item.draw_index > draw_last)
                continue;
            selected_draw_indexes.insert(item.draw_index);
            selected.push_back(std::move(item));
        }
        if (selected.empty()) {
            std::fprintf(stderr, "gpu_replay: semantic draw range %llu:%llu has no realized items\n",
                         static_cast<unsigned long long>(draw_first),
                         static_cast<unsigned long long>(draw_last));
            return 2;
        }
        if (draw_with_compute_prefix) {
            for (size_t operation_index = 0; operation_index < replay.operations.size();
                 ++operation_index) {
                const auto& operation = replay.operations[operation_index];
                if (operation.kind == prosper::gpu::SubmitOperationKind::Draw &&
                    selected_draw_indexes.count(operation.source_index))
                    selected_operation_limit = operation_index + 1;
            }
            if (selected_operation_limit == SIZE_MAX) {
                std::fprintf(stderr, "gpu_replay: selected draw range has no submit operation\n");
                return 2;
            }
        }
        replay.items = std::move(selected); allow_mismatch = true;
        std::fprintf(stderr, "[gpureplay] selected semantic draws %llu:%llu (%zu realized)%s\n",
                     static_cast<unsigned long long>(draw_first),
                     static_cast<unsigned long long>(draw_last), replay.items.size(),
                     draw_with_compute_prefix ? " with compute prefix" : "");
    }
    if (through_operation >= 0) {
        if (static_cast<size_t>(through_operation) >= replay.operations.size()) {
            std::fprintf(stderr, "gpu_replay: operation %d is out of range\n", through_operation);
            return 2;
        }
        allow_mismatch = true;
        std::fprintf(stderr, "[gpureplay] executing through mixed operation %d\n", through_operation);
    }
    prosper::gpu::replay_tool::OutputTargetAfterOperation exact_output_target;
    bool automatic_intermediate_output = false;
    auto automatic_output_status = prosper::gpu::replay_tool::OutputTargetAfterStatus::Selected;
    if (output_target_after_operation != SIZE_MAX) {
        if (!plan_exact_output_target(replay, output_target_after_operation,
                                      output_target_after_addr, exact_output_target))
            return 2;
        allow_mismatch = true;
    } else if (!draw_selected && through_operation < 0 && selected_operation_limit == SIZE_MAX &&
               !replay.expected_output_valid &&
               std::any_of(replay.metadata.renderer_env.begin(), replay.metadata.renderer_env.end(),
                           [](const auto& entry) {
                               return entry.first == prosper::gpu::kGpuReplayNoScanoutDrawEnv &&
                                      entry.second == "1";
                           })) {
        const auto selected =
            prosper::gpu::replay_tool::replay_last_written_output_target(replay);
        automatic_output_status = selected.status;
        if (selected.status == prosper::gpu::replay_tool::OutputTargetAfterStatus::Selected) {
            exact_output_target = selected.target;
            automatic_intermediate_output = true;
            std::fprintf(stderr,
                         "[gpureplay] no scanout draw: showing last written target %016llx "
                         "after the full submit; no presented-frame oracle\n",
                         static_cast<unsigned long long>(exact_output_target.guest_addr));
        } else {
            std::fprintf(stderr,
                         "[gpureplay] no proven scanout draw and no realized colour writer; "
                         "no pixel image or presented-frame oracle is available\n");
        }
    }
    print_frame_summary(replay, capture.shader_versions.size(), metadata_only);
    if (inspect) inspect_frame(replay, capture.format_version);
    if (validate_only) return validate_frame(replay) ? 0 : 1;
    if (inspect_only) return 0;
    if (metadata_only) {
        std::fprintf(stderr, "gpu_replay: metadata-only capture cannot render; use --inspect-only, "
                             "--validate, or --graph\n");
        return 2;
    }
    if (!renderer_registered) prosper::frontend::register_live_renderer(".", false, g_wave_policy);
    std::unordered_set<uint64_t> predecessor_targets;
    if (!prepend_path.empty()) {
        if (!prosper::gpu::restore_gpu_replay_rtt_seeds(prepend.rtt_seeds, error)) {
            std::fprintf(stderr, "gpu_replay: cannot restore predecessor RTT seeds: %s\n",
                         error.c_str());
            return 2;
        }
        if (!prosper::gpu::restore_gpu_replay_ds_seeds(prepend.ds_seeds, error)) {
            std::fprintf(stderr, "gpu_replay: cannot restore predecessor DS seeds: %s\n",
                         error.c_str());
            return 2;
        }
        std::vector<uint8_t> predecessor_pixels = execute_frame(prepend);
        for (const auto& draw : prepend.items)
            for (const auto& target : draw.color_targets)
                if (target.base) predecessor_targets.insert(target.base);
        std::fprintf(stderr, "[gpureplay] prepended submit=%llu operations=%zu targets=%zu "
                             "output_bytes=%zu hash=%016llx\n",
                     static_cast<unsigned long long>(prepend.metadata.submit_index),
                     prepend.operations.size(), predecessor_targets.size(), predecessor_pixels.size(),
                     static_cast<unsigned long long>(prosper::gpu::gpu_capture_hash(predecessor_pixels)));
    }
    std::vector<prosper::gpu::GpuCaptureRttSeed> consumer_seeds;
    for (const auto& seed : replay.rtt_seeds)
        if (!predecessor_targets.count(seed.guest_addr)) consumer_seeds.push_back(seed);
    if (!prosper::gpu::restore_gpu_replay_rtt_seeds(consumer_seeds, error)) {
        std::fprintf(stderr, "gpu_replay: cannot restore RTT seeds: %s\n", error.c_str()); return 2;
    }
    if (!prosper::gpu::restore_gpu_replay_ds_seeds(replay.ds_seeds, error)) {
        std::fprintf(stderr, "gpu_replay: cannot restore DS seeds: %s\n", error.c_str()); return 2;
    }
    for (uint32_t repeat = 0; repeat < warmup_repeats; ++repeat) {
        std::vector<uint8_t> warmup_pixels = execute_frame(replay);
        std::fprintf(stderr, "[gpureplay] warmup repeat=%u/%u output_bytes=%zu hash=%016llx\n",
                     repeat + 1, warmup_repeats, warmup_pixels.size(),
                     static_cast<unsigned long long>(
                         prosper::gpu::gpu_capture_hash(warmup_pixels)));
    }
    // --draw-steps: visual bisection. Render the composite through each operation-step (mixed draws +
    // compute in captured order) and dump a numbered BMP filmstrip, so the first step where a defect
    // (e.g. a black quad) appears is found by scrubbing — no oracle needed. Reuses execute_frame's
    // ordered-prefix render; the per-step [draw-step] log also gives nonzero-byte + hash for a numeric
    // bisection. Default step ~= total/30 (a ~30-frame contact sheet); narrow with --draw-steps-every.
    if (!draw_steps_prefix.empty()) {
        const size_t total_ops = replay.operations.size();
        if (total_ops == 0) {
            std::fprintf(stderr, "gpu_replay: --draw-steps: capture has no operations\n"); return 2;
        }
        const int every = draw_steps_every > 0 ? draw_steps_every
                        : std::max<int>(1, static_cast<int>((total_ops + 29) / 30));
        std::fprintf(stderr, "[gpureplay] --draw-steps: %zu operations, every=%d (~%zu frames) prefix=%s\n",
                     total_ops, every, (total_ops + every - 1) / every, draw_steps_prefix.c_str());
        for (size_t k = every;; k += every) {
            const size_t limit = std::min(k, total_ops);
            std::vector<uint8_t> px = execute_frame(replay, false, limit);
            const auto ext = prosper::gpu::replay_tool::replay_output_extent(
                replay, prosper::gpu::replay_tool::OutputExtentMode::OrderedPrefix, px.size(), limit);
            // --draw-steps-target WxH: only dump steps whose prefix actually renders that target extent
            // (e.g. the scanout), so the filmstrip shows one surface building up instead of every
            // intermediate RTT. Match on the real pixel count, not the extent heuristic (which can
            // over-report a mid-prefix operation's target).
            if (draw_steps_target_w &&
                px.size() != static_cast<size_t>(draw_steps_target_w) * draw_steps_target_h * 4) {
                if (limit >= total_ops) break;
                continue;
            }
            // `visible` counts RGBA pixels whose R|G|B is nonzero — the true "visible content" signal, so
            // a scrub of the numeric log tracks what's actually on screen (raw nonzero-bytes is misleading
            // because a fully-opaque black frame is ~25% nonzero from the alpha channel alone).
            size_t nonzero = 0, visible = 0;
            for (size_t p = 0; p + 3 < px.size(); p += 4) {
                if (px[p] | px[p + 1] | px[p + 2] | px[p + 3]) ++nonzero;
                if (px[p] | px[p + 1] | px[p + 2]) ++visible;
            }
            const uint32_t dw = draw_steps_target_w ? draw_steps_target_w : ext.width;
            const uint32_t dh = draw_steps_target_w ? draw_steps_target_h : ext.height;
            char path[1024];
            std::snprintf(path, sizeof path, "%s_op%06zu.bmp", draw_steps_prefix.c_str(), limit);
            const bool wrote = px.size() == static_cast<size_t>(dw) * dh * 4 &&
                               prosper::test::dump_bmp(path, px, dw, dh);
            std::fprintf(stderr,
                         "[draw-step] op<=%zu %ux%u nonzero-px=%zu visible-px=%zu hash=%016llx -> %s\n",
                         limit, dw, dh, nonzero, visible,
                         static_cast<unsigned long long>(prosper::gpu::gpu_capture_hash(px)),
                         wrote ? path : "(unwritable extent)");
            if (limit >= total_ops) break;
        }
        return 0;
    }
    const size_t operation_limit = exact_output_target && !automatic_intermediate_output
        ? prosper::tools::raw(exact_output_target.operation_index) + 1
        : through_operation >= 0
            ? static_cast<size_t>(through_operation) + 1 : selected_operation_limit;
    const bool selected_draws_only = draw_selected && !draw_with_compute_prefix;
    std::vector<uint8_t> pixels = execute_frame(
        replay, selected_draws_only, operation_limit, post_compute_dump_ptr);
    if (exact_output_target && !read_exact_output_target(exact_output_target, pixels)) return 2;
    prosper::gpu::replay_tool::replay_discard_unproven_default_pixels(
        automatic_output_status, pixels);
    if (post_compute_dump_ptr) {
        if (post_compute_dump.execution_count != 1) {
            std::fprintf(stderr,
                         "gpu_replay: selected post-compute dispatch executed %zu times "
                         "(expected exactly one)\n",
                         post_compute_dump.execution_count);
            return 1;
        }
        if (!post_compute_dump.execution_succeeded) {
            std::fprintf(stderr, "gpu_replay: selected post-compute dispatch failed%s%s\n",
                         post_compute_dump.error.empty() ? "" : ": ",
                         post_compute_dump.error.c_str());
            return 1;
        }
        if (post_compute_dump.prefix_compute_failures && !post_compute_unverified) {
            std::fprintf(stderr,
                         "gpu_replay: post-compute prefix had %zu failed compute dispatches "
                         "among %zu executions\n",
                         post_compute_dump.prefix_compute_failures,
                         post_compute_dump.prefix_compute_executions);
            return 1;
        }
        if (post_compute_unverified)
            std::fprintf(stderr,
                         "[post-compute-resource] UNVERIFIED prefix-failures=%zu/%zu; "
                         "selected success does not validate preceding inputs or this output\n",
                         post_compute_dump.prefix_compute_failures,
                         post_compute_dump.prefix_compute_executions);
        FILE* file = std::fopen(post_compute_resource_path.c_str(), "wb");
        if (!file ||
            std::fwrite(post_compute_dump.after.linear.data(), 1,
                        post_compute_dump.after.linear.size(), file) !=
                post_compute_dump.after.linear.size()) {
            if (file) std::fclose(file);
            std::fprintf(stderr, "gpu_replay: cannot write %s\n",
                         post_compute_resource_path.c_str());
            return 2;
        }
        std::fclose(file);
        const bool raw_changed = post_compute_dump.selected_before.raw_hash !=
                                 post_compute_dump.after.raw_hash;
        const auto change_evidence = prosper::tools::post_compute_change_evidence(
            post_compute_dump.captured_seed, post_compute_dump.selected_before,
            post_compute_dump.after);
        std::fprintf(stderr,
                     "[post-compute-resource] compute=%zu dispatch=%llu operation=%zu "
                     "binding=%u prefix-computes=%zu selected-executions=%zu succeeded=yes "
                     "raw-bytes=%zu linear-bytes=%zu "
                     "selected-raw-hash=%016llx->%016llx changed=%s "
                     "selected-linear-hash=%016llx->%016llx changed=%s "
                     "captured-seed-linear=%016llx prefix-changed=%s output=%s\n",
                     post_compute_dump.compute_index,
                     static_cast<unsigned long long>(post_compute_dump.dispatch_index),
                     post_compute_dump.operation_index, post_compute_dump.binding,
                     post_compute_dump.prefix_compute_executions,
                     post_compute_dump.execution_count, post_compute_dump.after.raw.size(),
                     post_compute_dump.after.linear.size(),
                     static_cast<unsigned long long>(post_compute_dump.selected_before.raw_hash),
                     static_cast<unsigned long long>(post_compute_dump.after.raw_hash),
                     raw_changed ? "yes" : "no",
                     static_cast<unsigned long long>(post_compute_dump.selected_before.linear_hash),
                     static_cast<unsigned long long>(post_compute_dump.after.linear_hash),
                     change_evidence.selected_changed ? "yes" : "no",
                     static_cast<unsigned long long>(
                         post_compute_dump.captured_seed.linear_hash),
                     change_evidence.prefix_changed ? "yes" : "no",
                     post_compute_resource_path.c_str());
        if (post_compute_dump.after.has_r11_stats) {
            const auto& stats = post_compute_dump.after.r11;
            std::fprintf(stderr,
                         "[post-compute-resource] r11 texels=%llu channels=%llu finite=%llu "
                         "zero=%llu gt1=%llu +inf=%llu nan=%llu min=%g max=%g mean=%g\n",
                         static_cast<unsigned long long>(stats.texels),
                         static_cast<unsigned long long>(stats.channels),
                         static_cast<unsigned long long>(stats.finite),
                         static_cast<unsigned long long>(stats.zero),
                         static_cast<unsigned long long>(stats.above_one),
                         static_cast<unsigned long long>(stats.positive_infinity),
                         static_cast<unsigned long long>(stats.nan), stats.finite_min,
                         stats.finite_max, stats.finite_mean);
        }
        if (require_post_change && !change_evidence.selected_changed) {
            std::fprintf(stderr,
                         "gpu_replay: selected dispatch did not change descriptor-visible "
                         "resource content\n");
            return 1;
        }
        if (expected_post_hash_set &&
            post_compute_dump.after.raw_hash != expected_post_hash) {
            std::fprintf(stderr,
                         "gpu_replay: post-compute raw hash mismatch: got=%016llx "
                         "expected=%016llx\n",
                         static_cast<unsigned long long>(post_compute_dump.after.raw_hash),
                         static_cast<unsigned long long>(expected_post_hash));
            return 1;
        }
    }
    // Diagnostic: after rendering, read back every persistent depth/stencil surface's STENCIL plane and
    // write it as a grayscale image (value*80) plus a value histogram. This shows exactly where a
    // stencil-counting clip mask reached each count — e.g. GTA V's menu artwork is gated on stencil==2
    // and renders as black wedges wherever the count never reaches 2 (#1231).
    if (const char* sdump = getenv("PROSPER_STENCIL_DUMP")) {
        std::vector<prosper::gpu::GpuCaptureDsSeed> seeds;
        std::string derr;
        if (prosper::test::snapshot_persistent_ds_images(seeds, derr)) {
            for (size_t si = 0; si < seeds.size(); ++si) {
                const auto& s = seeds[si];
                if (!s.stencil_valid || s.stencil.empty()) continue;
                const size_t n = static_cast<size_t>(s.width) * s.height;
                std::vector<uint8_t> rgba(n * 4, 255);
                uint64_t histo[8] = {0};
                for (size_t p = 0; p < n && p < s.stencil.size(); ++p) {
                    const uint8_t sv = s.stencil[p];
                    const uint8_t v = static_cast<uint8_t>(sv > 3 ? 255 : sv * 80);
                    rgba[p * 4 + 0] = v; rgba[p * 4 + 1] = v; rgba[p * 4 + 2] = v; rgba[p * 4 + 3] = 255;
                    histo[sv < 8 ? sv : 7]++;
                }
                char path[600];
                std::snprintf(path, sizeof path, "%s_ds%zu_%ux%u.bmp", sdump, si, s.width, s.height);
                prosper::test::dump_bmp(path, rgba, s.width, s.height);
                std::fprintf(stderr, "[stencil-dump] ds%zu %ux%u -> %s histo[0..7+]="
                             " %llu %llu %llu %llu %llu %llu %llu %llu\n",
                             si, s.width, s.height, path,
                             (unsigned long long)histo[0], (unsigned long long)histo[1],
                             (unsigned long long)histo[2], (unsigned long long)histo[3],
                             (unsigned long long)histo[4], (unsigned long long)histo[5],
                             (unsigned long long)histo[6], (unsigned long long)histo[7]);
            }
        } else {
            std::fprintf(stderr, "[stencil-dump] snapshot failed: %s\n", derr.c_str());
        }
    }
    // Sibling depth-plane dump (#1275): grayscale each persistent DEPTH plane + numeric stats, so a
    // shadow atlas whose casters rasterize nothing is distinguishable from a populated one.
    if (const char* ddump = getenv("PROSPER_DEPTH_DUMP")) {
        std::vector<prosper::gpu::GpuCaptureDsSeed> seeds;
        std::string derr;
        if (prosper::test::snapshot_persistent_ds_images(seeds, derr)) {
            for (size_t si = 0; si < seeds.size(); ++si) {
                const auto& s = seeds[si];
                if (!s.depth_valid || s.depth.empty()) continue;
                const size_t n = static_cast<size_t>(s.width) * s.height;
                const float* dz = reinterpret_cast<const float*>(s.depth.data());
                const size_t nz = std::min(n, s.depth.size() / 4);
                float dmin = 1e30f, dmax = -1e30f;
                size_t nonzero = 0;
                std::vector<uint8_t> rgba(n * 4, 255);
                for (size_t p = 0; p < nz; ++p) {
                    const float v = dz[p];
                    dmin = std::min(dmin, v); dmax = std::max(dmax, v);
                    if (v != 0.0f) ++nonzero;
                    const uint8_t g = static_cast<uint8_t>(
                        std::clamp(v, 0.0f, 1.0f) * 255.0f);
                    rgba[p * 4 + 0] = g; rgba[p * 4 + 1] = g; rgba[p * 4 + 2] = g;
                    rgba[p * 4 + 3] = 255;
                }
                char path[600];
                std::snprintf(path, sizeof path, "%s_depth%zu_%ux%u.bmp", ddump, si,
                              s.width, s.height);
                prosper::test::dump_bmp(path, rgba, s.width, s.height);
                // The picture is 8 bits of a reversed, far plane: the values themselves go beside it.
                std::ofstream(std::string(path) + ".f32", std::ios::binary)
                    .write(reinterpret_cast<const char*>(s.depth.data()),
                           static_cast<std::streamsize>(nz * sizeof(float)));
                std::fprintf(stderr,
                             "[depth-dump] ds%zu dr=%016llx dw=%016llx %ux%u "
                             "min=%g max=%g nonzero=%zu/%zu -> %s\n",
                             si, static_cast<unsigned long long>(s.depth_read_base),
                             static_cast<unsigned long long>(s.depth_write_base),
                             s.width, s.height, dmin, dmax, nonzero, nz, path);
            }
        } else {
            std::fprintf(stderr, "[depth-dump] snapshot failed: %s\n", derr.c_str());
        }
    }
    const auto extent_mode = selected_draws_only
        ? prosper::gpu::replay_tool::OutputExtentMode::SelectedDraws
        : (through_operation >= 0 || exact_output_target ||
           (draw_selected && draw_with_compute_prefix))
            ? prosper::gpu::replay_tool::OutputExtentMode::OrderedPrefix
            : prosper::gpu::replay_tool::OutputExtentMode::Capture;
    const bool no_default_pixel_image =
        automatic_output_status != prosper::gpu::replay_tool::OutputTargetAfterStatus::Selected;
    const auto output_extent = no_default_pixel_image
        ? prosper::gpu::replay_tool::OutputExtent{}
        : exact_output_target
            ? prosper::gpu::replay_tool::OutputExtent{
                  exact_output_target.width, exact_output_target.height,
                  exact_output_target.guest_addr, exact_output_target.draw_index}
            : prosper::gpu::replay_tool::replay_output_extent(
                  replay, extent_mode, pixels.size(), operation_limit);
    const uint32_t output_width = output_extent.width;
    const uint32_t output_height = output_extent.height;
    uint64_t hash = no_default_pixel_image ? 0 : prosper::gpu::gpu_capture_hash(pixels);
    if (volume_dump.address && !prosper::gpu::replay_tool::dump_volume_target(volume_dump))
        return 1;
    // Name the surface, not just its size. A prefix replay renders the LAST EXECUTED DRAW TARGET, so
    // adjacent `--through-operation` cutoffs can report two different buffers; without the address that
    // reads as one surface changing. `target=` makes such a comparison self-invalidating.
    char target_tag[192] = " target=capture";
    if (no_default_pixel_image)
        std::snprintf(target_tag, sizeof target_tag, " target=none");
    else if (exact_output_target)
        std::snprintf(target_tag, sizeof target_tag,
                      " target=%016llx op=%zu draw=%llu slot=%u format=%u",
                      static_cast<unsigned long long>(exact_output_target.guest_addr),
                      prosper::tools::raw(exact_output_target.operation_index),
                      static_cast<unsigned long long>(exact_output_target.draw_index),
                      exact_output_target.slot, exact_output_target.format);
    else if (output_extent.target_addr)
        std::snprintf(target_tag, sizeof target_tag, " target=%016llx draw=%llu",
                      static_cast<unsigned long long>(output_extent.target_addr),
                      static_cast<unsigned long long>(output_extent.target_draw_index));
    std::fprintf(stderr, "[gpureplay] output=%ux%u%s bytes=%zu hash=%016llx "
                         "expected_bytes=%llu expected_hash=%016llx\n",
                 output_width, output_height, target_tag,
                 pixels.size(), static_cast<unsigned long long>(hash),
                 static_cast<unsigned long long>(replay.expected_output_bytes),
                 static_cast<unsigned long long>(replay.expected_output_hash));
    if (positional.size() == 2 && !pixels.empty() &&
        (pixels.size() != static_cast<size_t>(output_width) * output_height * 4 ||
         !prosper::test::dump_bmp(positional[1], pixels, output_width, output_height))) {
        std::fprintf(stderr, "gpu_replay: cannot write %s\n", positional[1]); return 2;
    }
    if (!allow_mismatch && replay.expected_output_valid &&
        (pixels.size() != replay.expected_output_bytes || hash != replay.expected_output_hash)) {
        std::fprintf(stderr, "gpu_replay: output mismatch\n"); return 1;
    }
    return 0;
}
