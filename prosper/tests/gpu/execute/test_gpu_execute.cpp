// test_gpu_execute — the GPU-executor core spine (Stage A): a GpuState (exactly what SubmitDcb folds a
// Dcb into) -> execute_gpustate() [recompile shaders from their PGM addresses + resolve pipeline] ->
// a caller-supplied Vulkan render -> present_write_frame -> present_readback. Proves the executor entry
// point that agc_driver_submit_dcb will call, and the scanout round-trip, end to end on llvmpipe.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/diagnostics/lost_draw_programs.hpp"
#include "diagnostics/perf/perf_ledger.hpp"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/present/videoout_present.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/state/vk_translate.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "fixtures/agc_shader_blob.hpp"
#include "fixtures/render_runner.h"
#include "fixtures/test_scratch.h"

// #2287 uses these to capture the validator's own stderr output; MSVC/MinGW spell the POSIX names
// with a leading underscore.
#ifdef _WIN32
#include <io.h>
#define PROSPER_DUP _dup
#define PROSPER_DUP2 _dup2
#define PROSPER_FILENO _fileno
#define PROSPER_CLOSE _close
#else
#include <unistd.h>
#define PROSPER_DUP dup
#define PROSPER_DUP2 dup2
#define PROSPER_FILENO fileno
#define PROSPER_CLOSE close
#endif
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

using namespace prosper::gpu;

namespace P = prosper::agc::Pm4;

static int fails = 0;
#define CHECK(c, m) do { if (!(c)) { printf("  [FAIL] %s\n", m); fails++; } \
                         else       { printf("  [ok]   %s\n", m); } } while (0)

// Fullscreen-triangle VS + solid-green PS (llvm-mc gfx1030), 256-aligned so their host addresses round-trip
// through the RDNA2 (lo<<8)|((hi&0xff)<<40) SHADER_PGM encoding. (Same blobs as test_gpustate_render.)
alignas(256) static const uint32_t kVs[] = {
    0x36020081u, 0x2C040081u, 0x7E020D01u, 0x7E040D02u, 0x7E0A02F6u, 0x7E0C02F2u, 0x10020B01u,
    0x08020D01u, 0x10040B02u, 0x08040D02u, 0x7E060280u, 0x7E0802F2u, 0xF80008CFu, 0x04030201u, 0xBF810000u,
};
alignas(256) static const uint32_t kPs[] = {
    0x7E000280u, 0x7E0202F2u, 0x7E040280u, 0x7E0602F2u, 0xF800180Fu, 0x03020100u, 0xBF810000u,
};
// Byte-identical shader at a distinct program address. The test renderer registers kPs with a
// descriptor-free header during setup, and the production registry intentionally resolves the
// oldest header for a recycled address. A distinct identity lets the provenance integration test
// exercise its one-cbuffer declaration instead of accidentally reusing that earlier header.
alignas(256) static uint32_t kResourcePs[] = {
    0x7E000280u, 0x7E0202F2u, 0x7E040280u, 0x7E0602F2u, 0xF800180Fu, 0x03020100u, 0xBF810000u,
};
alignas(256) static uint32_t kResourceNoopCs[] = {0xBF810000u};
// Descriptor-free clear-RG helper emitted by AGC for CB_COLOR_CONTROL.DCC_DECOMPRESS. Hardware
// interprets its export as a metadata operation; it must not run as an ordinary Vulkan color shader.
alignas(256) static const uint32_t kDccPs[] = {
    0x7E000280u, 0xF8001803u, 0x00000000u, 0xBF810000u,
};
// The second observed AGC helper (Hollow Knight: Silksong): exports compressed fp16 1.0 to all four
// channels. Run as an ordinary draw it paints the target WHITE, which was the title's boot screen.
alignas(256) static const uint32_t kDccFp16OnePs[] = {
    0x7E0002FFu, 0x3C003C00u, 0xF8001C0Fu, 0x00000000u, 0xBF810000u,
};
alignas(256) static const uint32_t kNoopCs[] = {0xBF810000u};
// Distinct code identity: a later fixture registers kNoopCs with its own header. Mutable storage
// prevents link-time merging of two byte-identical const shader arrays.
alignas(256) static uint32_t kOrderedNoopCs[] = {0xBF810000u};
alignas(256) static const uint32_t kRealizeZeroMipCs[] = {
    0xf40c0500u, 0xfa000000u,                // s_load_dwordx8 s[20:27], s[0:1], 0
    0x7e040207u,                             // v_mov_b32 v2, s7
    0xbf8cc07fu,                             // s_waitcnt lgkmcnt(0)
    0xf0043f08u, 0x00050000u,                // IMAGE_LOAD_MIP, exact 2D dmask-xyzw shape
    0xbf810000u,
};
alignas(256) static uint32_t kOrderedLateCs[] = {0u};
static void set_pgm(GpuState& st, uint32_t lo_off, uint32_t hi_off, const void* p) {
    uint64_t a = (uint64_t)(uintptr_t)p;
    st.sh[lo_off] = (uint32_t)((a >> 8) & 0xFFFFFFFFu);
    st.sh[hi_off] = (uint32_t)((a >> 40) & 0xFFu);
}

static void set_test_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}

static void make_zero_mip_tsharp(uint32_t t[8], uint64_t base,
                                 uint32_t width, uint32_t height) {
    std::memset(t, 0, 8u * sizeof(uint32_t));
    const uint64_t encoded_base = base >> 8;
    t[0] = static_cast<uint32_t>(encoded_base);
    t[1] = static_cast<uint32_t>((encoded_base >> 32) & 0xffu) |
           (60u << 20) | (((width - 1u) & 0x3u) << 30); // Uint8x4
    t[2] = (((width - 1u) >> 2) & 0xfffu) | (((height - 1u) & 0x3fffu) << 14);
    t[3] = (9u << 28) | 0xfacu;               // 2D, linear, identity component selection
}

int main() {
    printf("== test_gpu_execute ==\n");
    prosper::register_agc_hle();
    const uint32_t W = 64, H = 64;

    uint64_t occurrence = 0;
    CHECK(should_log_recompile_reject(0xfeed0001, 0xfeed0002, 0, 0, 0, &occurrence) &&
          occurrence == 1,
          "recompile rejection limiter logs a shader pair's first occurrence");
    CHECK(should_log_recompile_reject(0xfeed0001, 0xfeed0002, 0, 0, 0, &occurrence) &&
          occurrence == 2,
          "recompile rejection limiter logs the second power-of-two occurrence");
    CHECK(!should_log_recompile_reject(0xfeed0001, 0xfeed0002, 0, 0, 0, &occurrence) &&
          occurrence == 3,
          "recompile rejection limiter suppresses a non-power-of-two repeat");
    CHECK(should_log_recompile_reject(0xfeed0001, 0xfeed0002, 0, 0, 0, &occurrence) &&
          occurrence == 4 &&
          !should_log_recompile_reject(0xfeed0001, 0xfeed0002, 0, 0, 0, &occurrence) &&
          occurrence == 5,
          "recompile rejection limiter reports exponential recurrence counts");
    CHECK(should_log_recompile_reject(0xfeed0001, 0xfeed0003, 0, 0, 0, &occurrence) &&
          occurrence == 1,
          "recompile rejection limiter tracks distinct shader pairs independently");

    // Build the GpuState the CommandProcessor produces for one green fullscreen-triangle draw.
    GpuState st;
    set_pgm(st, P::SPI_SHADER_PGM_LO_ES, P::SPI_SHADER_PGM_HI_ES, kVs);
    set_pgm(st, P::SPI_SHADER_PGM_LO_PS, P::SPI_SHADER_PGM_HI_PS, kPs);
    st.uc[P::VGT_PRIMITIVE_TYPE] = 4;     // triangle list
    st.cx[P::CB_TARGET_MASK]     = 0xF;   // write RGBA
    st.num_instances = 4;
    GpuState::Draw source_draw;
    source_draw.index_count = 3;
    source_draw.instance_count = 4;
    st.draws.push_back(source_draw);
    st.num_instances = 0; // later state must not rewrite the already-recorded draw in folded mode

    // A mixed submit realizes graphics eagerly but executes it in PM4 order. That eager vector is
    // consumed once per draw; both the transfer path and its same-binary copy control must hand the
    // renderer the same shader and indexed-geometry payloads in the same order.
    {
        DrawItem source;
        source.vs = {11, 12, 13};
        source.gs = {21, 22};
        source.fs = {31, 32, 33};
        source.indices = {0, 1, 2};
        const uint32_t* original_vs = source.vs.data();
        const uint32_t* original_gs = source.gs.data();
        const uint32_t* original_indices = source.indices.data();
        DrawItem transferred = transfer_eager_draw(source, false);
        CHECK(transferred.vs.data() == original_vs &&
                  transferred.gs.data() == original_gs &&
                  transferred.indices.data() == original_indices &&
                  source.vs.empty() && source.gs.empty() && source.indices.empty(),
              "eager draw transfer takes ownership of shader and index payloads");

        DrawItem retained = transferred;
        const uint32_t* retained_vs = retained.vs.data();
        DrawItem copy_control_item = transfer_eager_draw(retained, true);
        CHECK(retained.vs.data() == retained_vs &&
                  copy_control_item.vs == retained.vs &&
                  copy_control_item.vs.data() != retained_vs,
              "eager draw copy control preserves the source allocation");

        const uint16_t guest_indices[] = {0, 1, 2};
        GpuState mixed = st;
        mixed.index_type = 0;
        mixed.draws[0].indexed = true;
        mixed.draws[0].index_addr = reinterpret_cast<uint64_t>(guest_indices);
        mixed.draws[0].command_order = 100;
        mixed.draws.push_back(mixed.draws[0]);
        mixed.draws[1].command_order = 300;
        auto create_shader = prosper::Hle::lookup("f3dg2CSgRKY");
        static prosper::test::AgcShaderBlob<2> ordered_compute_blob;
        ordered_compute_blob.reset({{{P::COMPUTE_PGM_LO, 0}, {P::COMPUTE_PGM_HI, 0}}},
                                   sizeof(kOrderedNoopCs));
        auto& ordered_compute_header = ordered_compute_blob.header;
        void* registered_shader = nullptr;
        const bool registered = create_shader &&
            create_shader(reinterpret_cast<uint64_t>(&registered_shader),
                          reinterpret_cast<uint64_t>(&ordered_compute_header),
                          reinterpret_cast<uint64_t>(kOrderedNoopCs), 0, 0, 0) == 0 &&
            registered_shader == &ordered_compute_header;
        CHECK(registered, "register the interleaved ordered compute shader");
        set_pgm(mixed, P::COMPUTE_PGM_LO, P::COMPUTE_PGM_HI, kOrderedNoopCs);
        GpuState::Dispatch dispatch;
        dispatch.threads_x = dispatch.threads_y = dispatch.threads_z = 1;
        dispatch.command_order = 200;
        mixed.dispatches.push_back(dispatch);

        using DrawWitness = std::tuple<uint32_t, std::vector<uint32_t>, std::vector<uint32_t>,
                                       std::vector<uint32_t>, std::vector<uint32_t>>;
        struct OrderedWitness {
            std::vector<DrawWitness> draws;
            std::vector<std::pair<long, long>> shader_refs;
            std::vector<char> schedule;
        };
        auto observe = [&](const GpuState& state, const char* copy_control) {
            set_test_env("PROSPER_EAGER_DRAW_COPY", copy_control);
            OrderedWitness seen;
            set_submit_renderer([&](const std::vector<DrawItem>& items, uint32_t, uint32_t) {
                seen.schedule.push_back('R');
                for (const DrawItem& item : items) {
                    seen.draws.emplace_back(item.draw_index, item.vs_words(), item.gs,
                                            item.fs_words(), item.indices);
                    seen.shader_refs.emplace_back(item.vs_shared.use_count(),
                                                  item.fs_shared.use_count());
                }
                return RenderedFrame{};
            });
            set_submit_compute([&](const std::vector<ComputeItem>& items) {
                if (items.size() == 1) seen.schedule.push_back('C');
                return items.size() == 1;
            });
            execute_ordered_and_present(state, W, H, 77, /*publish=*/false);
            set_submit_renderer({});
            set_submit_compute({});
            return seen;
        };
        // Eager realization is reachable only for a fragment launch with observed Wave32
        // metadata: since #4374 a draw whose SPI_PS_IN_CONTROL is unwritten or Wave64 is routed
        // to ordered realization for the original scalar bank, which never consults the eager
        // vector or its copy control.
        GpuState wave32 = mixed;
        wave32.cx[P::SPI_PS_IN_CONTROL] = 1u << P::SPI_PS_IN_CONTROL_PS_W32_EN_SHIFT;
        // Warm the shared-shader cache so reference counts compare the handoff rather than cache
        // admission. A copy leaves one extra shared owner in the eager vector during rendering.
        (void)observe(wave32, nullptr);
        const auto copied = observe(wave32, "1");
        const auto moved = observe(wave32, "0");
        const auto defaulted = observe(wave32, nullptr);
        (void)observe(mixed, nullptr);
        const auto ordered_copied = observe(mixed, "1");
        const auto ordered_moved = observe(mixed, "0");
        set_test_env("PROSPER_EAGER_DRAW_COPY", nullptr);
        CHECK(copied.draws.size() == 2 && moved.draws == copied.draws &&
                  defaulted.draws == copied.draws &&
                  std::get<0>(copied.draws[0]) == 0 &&
                  std::get<0>(copied.draws[1]) == 1 &&
                  !std::get<1>(copied.draws[0]).empty() &&
                  !std::get<3>(copied.draws[0]).empty() &&
                  std::get<4>(copied.draws[0]) == std::vector<uint32_t>({0, 1, 2}) &&
                  copied.schedule == std::vector<char>({'R', 'C', 'R'}) &&
                  moved.schedule == copied.schedule && defaulted.schedule == copied.schedule,
              "ordered draw-compute-draw preserves shader, index, and execution order");
        CHECK(copied.shader_refs.size() == 2 && moved.shader_refs.size() == 2 &&
                  defaulted.shader_refs.size() == 2 &&
                  copied.shader_refs[0].first > moved.shader_refs[0].first &&
                  moved.shader_refs == defaulted.shader_refs &&
                  moved.shader_refs[0].first > 0,
              "production ordered handoff moves shared shader ownership by default");
        CHECK(ordered_copied.draws == copied.draws && ordered_moved.draws == copied.draws &&
                  ordered_copied.schedule == copied.schedule &&
                  ordered_copied.shader_refs.size() == 2 &&
                  ordered_copied.shader_refs == ordered_moved.shader_refs,
              "unobserved Wave32 launch realizes in order, outside the eager copy control");
    }

    // The executor core, with the offscreen Vulkan renderer supplied as the backend (as the HLE will
    // supply the live-device renderer). execute_gpustate does recompile + resolve + render internally.
    // The backend gets the submit's DrawItem list; this test submits a single draw, so render items[0] via
    // the single-draw wrapper (default empty-buffer resources), exactly as before.
    DrawItem realized_draw;
    auto backend = [&](const std::vector<DrawItem>& items) -> std::vector<uint8_t> {
        if (items.empty()) return {};
        realized_draw = items[0];
        return prosper::test::render_triangle_rgba(
            items[0].vs_words(), items[0].fs_words(), W, H, &items[0].ps);
    };
    std::vector<uint8_t> px = execute_gpustate(st, backend);
    CHECK(px.size() == (size_t)W * H * 4, "execute_gpustate rendered a frame from the GpuState");
    if (px.size() != (size_t)W * H * 4) { printf("== FAIL: executor produced no frame ==\n"); return 1; }

    auto isGreen = [&](uint32_t x, uint32_t y){ const uint8_t* p = &px[((size_t)y*W+x)*4]; return p[1] > 0x80 && p[0] < 0x40 && p[2] < 0x40; };
    uint32_t green = 0, total = 0;
    for (uint32_t y : {0u, H/2, H-1}) for (uint32_t x : {0u, W/2, W-1}) { total++; if (isGreen(x, y)) green++; }
    CHECK(green == total, "GpuState -> executor -> GREEN frame (full recompile+resolve+render spine)");
    CHECK(realized_draw.instance_count == 4,
          "draw realization retains the folded hardware instance count");
    {
        GpuState volume = st;
        volume.cx[P::CB_COLOR0_VIEW] = 0x00040000u;
        volume.cx[P::CB_COLOR0_ATTRIB3] = 0x4606c01fu;
        DrawItem volume_draw;
        const bool made = realize_draw_item(volume, &volume.draws[0],
                                            volume.draws[0].index_count, 0x10000u,
                                            false, volume_draw);
        CHECK(made && volume_draw.color_targets[0].selected_mip_depth == 32u &&
                  volume_draw.color_targets[0].first_slice == 0u &&
                  volume_draw.color_targets[0].slice_count == 32u &&
                  volume_draw.color_targets[0].programmed_slice_max == 32u &&
                  volume_draw.color_targets[0].native_layout_known &&
                  volume_draw.color_targets[0].tile_mode == 27u &&
                  volume_draw.color_targets[0].mip_level == 0u &&
                  !volume_draw.color_targets[0].in_mip_tail,
              "realized draw carries Kena's bounded 3D view and native layout proof");
    }
    {
        // #4457: a 4xaa SW_64KB_R_X colour target (Summer Sports) has no exact extent -- only Z_X
        // 4xaa has one -- so the realized binding must carry that refusal and the conservative
        // footprint bound the ordered-DMA predicate decides against.
        GpuState msaa = st;
        msaa.cx[P::CB_COLOR0_BASE] = 0x400000u;   // 0x40000000: registers only, never dereferenced
        msaa.cx[P::CB_COLOR0_BASE_EXT] = 0u;
        msaa.cx[P::CB_COLOR0_INFO] = 0xau << P::CB_COLOR0_INFO_FORMAT_SHIFT;
        msaa.cx[P::CB_COLOR0_ATTRIB2] = (63u << P::CB_COLOR0_ATTRIB2_MIP0_WIDTH_SHIFT) | 63u;
        msaa.cx[P::CB_COLOR0_ATTRIB3] = (1u << P::CB_COLOR0_ATTRIB3_RESOURCE_TYPE_SHIFT) |
                                        (27u << P::CB_COLOR0_ATTRIB3_COLOR_SW_MODE_SHIFT);
        msaa.cx[P::CB_COLOR0_ATTRIB] = 2u << P::CB_COLOR0_ATTRIB_NUM_SAMPLES_SHIFT;
        DrawItem msaa_draw;
        const bool made = realize_draw_item(msaa, &msaa.draws[0], msaa.draws[0].index_count,
                                            0x10000u, false, msaa_draw);
        const ColorTargetState state = extract_render_state(msaa).color_targets[0];
        const auto& binding = msaa_draw.color_targets[0];
        CHECK(made && binding.raw_snapshot_footprint_bytes == 0u &&
                  binding.footprint_refusal == ColorExtentRefusal::Msaa &&
                  binding.footprint_bound_bytes >= 65536u &&   // at least the one 64 KiB block
                  binding.footprint_bound_bytes == color_target_footprint_bound_bytes(state),
              "realized draw carries an unproved MSAA target's refusal and footprint bound");
    }
    {
        // The live draw path must acquire one exact fragment version and share it across metadata
        // and compilation, then acquire again for the next draw. Besides detecting a stale
        // address-only shortcut, the acquisition count distinguishes the production fast path from
        // the old sequence of independent consumed/interpolation/compile validations.
        alignas(256) uint32_t versioned_ps[] = {
            0x7e000280u, 0x7e0202f2u, 0x7e040280u, 0x7e0602f2u,
            0xf800180fu, 0x03020100u, 0xbf810000u,
        };
        static const uint32_t replacement_ps[] = {
            0x7e000280u, 0x7e020280u, 0x7e040280u, 0x7e0602f2u,
            0xf800180fu, 0x03020100u, 0xbf810000u,
        };
        GpuState versioned = st;
        set_pgm(versioned, P::SPI_SHADER_PGM_LO_PS, P::SPI_SHADER_PGM_HI_PS, versioned_ps);
        clear_shader_recompile_cache();
        clear_shader_analysis_cache();
        // Vulkan was initialized above, so the producing host profile can differ from the
        // direct compiler's Unknown default. Reproduce the exact realized compile inputs;
        // keep byte equality as the version/cache oracle rather than ignoring declarations.
        const auto expected_fragment = [](const uint32_t* code, size_t dwords,
                                          const DrawItem& item) {
            const auto* system = item.has_system_inputs ? &item.system_inputs : nullptr;
            const auto* pixels = item.has_pixel_inputs ? &item.pixel_inputs : nullptr;
            const auto interpolation = fragment_interpolation_layout(code, dwords, system, pixels);
            return recompile_fragment(code, dwords, item.prt.get(), system, UINT32_MAX,
                                      &interpolation, item.ps_wave32,
                                      {RecompileDiagnosticStage::Fragment, item.fs_guest_addr},
                                      item.ps_float_mode, item.float_transport);
        };
        DrawItem first_version;
        const bool made_first = realize_draw_item(
            versioned, &versioned.draws[0], versioned.draws[0].index_count,
            0x10000u, false, first_version);
        const ShaderAnalysisCacheStats first_analysis = shader_analysis_cache_stats();
        const std::vector<uint32_t> expected_first = expected_fragment(
            versioned_ps, std::size(versioned_ps), first_version);
        if (first_analysis.misses != 2 || first_analysis.hits != 0)
            std::printf("  fragment analysis acquisitions: hits=%llu misses=%llu\n",
                        static_cast<unsigned long long>(first_analysis.hits),
                        static_cast<unsigned long long>(first_analysis.misses));
        CHECK(made_first && first_analysis.misses == 2 && first_analysis.hits == 0,
              "production draw shares one fragment analysis after stage-table construction");
        std::copy(std::begin(replacement_ps), std::end(replacement_ps), versioned_ps);
        DrawItem second_version;
        const bool made_second = realize_draw_item(
            versioned, &versioned.draws[0], versioned.draws[0].index_count,
            0x10000u, false, second_version);
        const ShaderAnalysisCacheStats second_analysis = shader_analysis_cache_stats();
        const std::vector<uint32_t> expected_second = expected_fragment(
            replacement_ps, std::size(replacement_ps), second_version);
        const bool rewrite_ok = made_first && made_second &&
            first_version.fs_words() == expected_first &&
            second_version.fs_words() == expected_second &&
            first_version.fs_words() != second_version.fs_words() &&
            second_analysis.invalidations == first_analysis.invalidations + 1;
        if (!rewrite_ok)
            std::printf("  fragment rewrite: made=%u/%u sizes=%zu/%zu expected=%zu/%zu "
                        "invalidations=%llu/%llu\n",
                        made_first, made_second, first_version.fs_words().size(),
                        second_version.fs_words().size(), expected_first.size(),
                        expected_second.size(),
                        static_cast<unsigned long long>(first_analysis.invalidations),
                        static_cast<unsigned long long>(second_analysis.invalidations));
        CHECK(rewrite_ok,
              "a later draw observes a same-address fragment rewrite without mixing versions");
    }
    {
        GpuState offset_state = st;
        offset_state.uc[P::GE_INDX_OFFSET] = 37;
        offset_state.draws[0].modifier = 0x1122334455667788ull;
        DrawItem offset_item;
        const bool made_offset = realize_draw_item(
            offset_state, &offset_state.draws[0], offset_state.draws[0].index_count,
            0x10000u, false, offset_item);
        CHECK(made_offset && offset_item.vertex_offset == 37 &&
              offset_item.raw_draw_modifier == 0x1122334455667788ull,
              "draw realization retains GE_INDX_OFFSET and the raw ShaderDrawModifier");
    }

    // DCC_DECOMPRESS binds a graphics helper whose color export is interpreted by the hardware as a
    // metadata operation. Prosper stores only materialized Vulkan color, so realization substitutes
    // a NULL-export fragment module while retaining the target's ordinary write mask/cache identity.
    GpuState dcc = st;
    set_pgm(dcc, P::SPI_SHADER_PGM_LO_PS, P::SPI_SHADER_PGM_HI_PS, kDccPs);
    dcc.cx[P::CB_COLOR_CONTROL] =
        (P::CB_COLOR_CONTROL_MODE_DCC_DECOMPRESS << P::CB_COLOR_CONTROL_MODE_SHIFT) |
        (0xCCu << P::CB_COLOR_CONTROL_ROP3_SHIFT);
    std::vector<uint8_t> dcc_px = execute_gpustate(dcc, backend);
    bool dcc_preserved = dcc_px.size() == (size_t)W * H * 4;
    if (dcc_preserved) {
        const uint8_t* center = &dcc_px[((size_t)(H / 2) * W + W / 2) * 4];
        dcc_preserved = center[2] > 0x80 && center[0] < 0x40 && center[1] < 0x40;
    }
    CHECK(dcc_preserved,
          "DCC decompress keeps the color attachment unchanged instead of running its helper export");
    bool dcc_has_output_variable = false;
    for (size_t word = 5; word < realized_draw.fs.size();) {
        const uint32_t instruction = realized_draw.fs[word];
        const uint32_t word_count = instruction >> 16;
        const uint32_t opcode = instruction & 0xffffu;
        if (!word_count || word_count > realized_draw.fs.size() - word) break;
        // OpVariable's third operand is its StorageClass; 3 is Output. A fragment module with no
        // output interface is the Vulkan equivalent of the hardware metadata operation.
        if (opcode == 59u && word_count >= 4u && realized_draw.fs[word + 3u] == 3u)
            dcc_has_output_variable = true;
        word += word_count;
    }
    CHECK(!dcc_has_output_variable,
          "DCC decompress replacement exposes no ordinary fragment-color output");

    // Silksong's helper variant under the same mode. Unrecognised, it ran as an ordinary draw and
    // exported 1.0 -- the centre would read white (all channels > 0x80) instead of the clear colour.
    GpuState dcc_one = dcc;
    set_pgm(dcc_one, P::SPI_SHADER_PGM_LO_PS, P::SPI_SHADER_PGM_HI_PS, kDccFp16OnePs);
    const std::vector<uint8_t> dcc_one_px = execute_gpustate(dcc_one, backend);
    bool dcc_one_preserved = dcc_one_px.size() == static_cast<size_t>(W) * H * 4;
    if (dcc_one_preserved) {
        const uint8_t* center = &dcc_one_px[(static_cast<size_t>(H / 2) * W + W / 2) * 4];
        dcc_one_preserved = center[2] > 0x80 && center[0] < 0x40 && center[1] < 0x40;
    }
    CHECK(dcc_one_preserved, "DCC decompress with the fp16-1.0 AGC helper keeps the attachment "
                             "instead of painting it white");
    // Positive control for the check above: the same program in NORMAL mode really paints white, so
    // the preserved centre there is the recognition at work, not a dropped or empty draw.
    GpuState one_normal = dcc_one;
    one_normal.cx[P::CB_COLOR_CONTROL] =
        (P::CB_COLOR_CONTROL_MODE_NORMAL << P::CB_COLOR_CONTROL_MODE_SHIFT) |
        (0xCCu << P::CB_COLOR_CONTROL_ROP3_SHIFT);
    const std::vector<uint8_t> one_normal_px = execute_gpustate(one_normal, backend);
    bool one_normal_white = one_normal_px.size() == static_cast<size_t>(W) * H * 4;
    if (one_normal_white) {
        const uint8_t* center = &one_normal_px[(static_cast<size_t>(H / 2) * W + W / 2) * 4];
        one_normal_white = center[0] > 0xf0 && center[1] > 0xf0 && center[2] > 0xf0;
    }
    CHECK(one_normal_white,
          "the fp16-1.0 helper program outside DCC_DECOMPRESS draws white (control)");

    // A folded submit can retain MODE=6 after the guest has restored normal mode. Do not classify a
    // real shader from the following post-process pass as the helper merely because of that residue.
    GpuState stale_dcc_mode = st;
    stale_dcc_mode.cx[P::CB_COLOR_CONTROL] = dcc.cx[P::CB_COLOR_CONTROL];
    const std::vector<uint8_t> stale_dcc_px = execute_gpustate(stale_dcc_mode, backend);
    bool stale_dcc_green = stale_dcc_px.size() == static_cast<size_t>(W) * H * 4;
    if (stale_dcc_green) {
        const uint8_t* center =
            &stale_dcc_px[(static_cast<size_t>(H / 2) * W + W / 2) * 4];
        stale_dcc_green = center[1] > 0x80 && center[0] < 0x40 && center[2] < 0x40;
    }
    CHECK(stale_dcc_green,
          "stale DCC mode does not suppress the following ordinary color shader");

    // Astro's DCC helpers operate on native FP16 post-process targets. Seed one persistent target
    // with the ordinary green shader, then execute the realized metadata helper against the same
    // image with LOAD semantics. A format-specific pipeline mistake here would silently erase HDR
    // intermediates even though the RGBA8 clear-preservation check above passed.
    constexpr uint64_t dcc_fp16_target_id = 0x8250000000000016ull;
    ResolvedPipelineState fp16_state = realized_draw.ps;
    fp16_state.color0_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    prosper::test::BackendDraw fp16_seed_draw;
    fp16_seed_draw.vs = realized_draw.vs;
    fp16_seed_draw.fs = recompile_fragment(kPs, std::size(kPs));
    fp16_seed_draw.ps = &fp16_state;
    fp16_seed_draw.vcount = 3;
    prosper::test::BackendColorTarget fp16_seed_target{
        dcc_fp16_target_id, false, true, VK_FORMAT_R16G16B16A16_SFLOAT};
    const std::vector<uint8_t> fp16_seed = prosper::test::render_draws_rgba(
        {fp16_seed_draw}, W, H, nullptr, nullptr, false, &fp16_seed_target);
    auto fp16_dcc_backend = [&](const std::vector<DrawItem>& items) -> std::vector<uint8_t> {
        if (items.empty()) return {};
        ResolvedPipelineState fp16_dcc_state = items[0].ps;
        fp16_dcc_state.color0_format = VK_FORMAT_R16G16B16A16_SFLOAT;
        prosper::test::BackendDraw draw;
        draw.vs = items[0].vs_words();
        draw.fs = items[0].fs_words();
        draw.ps = &fp16_dcc_state;
        draw.vcount = items[0].vertex_count;
        prosper::test::BackendColorTarget target{
            dcc_fp16_target_id, true, true, VK_FORMAT_R16G16B16A16_SFLOAT};
        return prosper::test::render_draws_rgba(
            {std::move(draw)}, W, H, nullptr, nullptr, false, &target);
    };
    const std::vector<uint8_t> fp16_dcc = execute_gpustate(dcc, fp16_dcc_backend);
    CHECK(fp16_seed.size() == static_cast<size_t>(W) * H * 8 && fp16_dcc == fp16_seed,
          "DCC decompress preserves a native FP16 color attachment byte-for-byte");
    prosper::test::invalidate_persistent_color_target(dcc_fp16_target_id);

    // Present round-trip: hand the frame to the scanout path and read it back (what videoout presents).
    prosper::gpu::present_reset();
    prosper::gpu::present_write_frame(px.data(), W, H);
    CHECK(prosper::gpu::present_has_frame(), "present accepted the executor's frame");
    // #399: the rendered-frame dims are reported separately from the display dims, so a scaled-render
    // readback consumer (screenshot) can size its buffer correctly instead of dropping every frame.
    CHECK(prosper::gpu::present_frame_width() == W && prosper::gpu::present_frame_height() == H,
          "present_frame_width/height report the rendered frame's actual dims");
    std::vector<uint8_t> scan((size_t)W * H * 4, 0);
    size_t n = prosper::gpu::present_readback(scan.data(), scan.size());
    CHECK(n == px.size() && scan == px, "present_readback returns the executor's frame byte-for-byte");

    // An empty (state-only) submit renders nothing — mirrors the game's setup Dcb (0 draws).
    GpuState empty; empty.draws.clear();
    CHECK(execute_gpustate(empty, backend).empty(), "a draw-less GpuState renders no frame (state-only submit)");

    // Exercise the complete compute realization path: user pointer -> s_load T# fold -> per-use zero
    // proof -> descriptor materialization -> cached recompile. This pins the production assignment in
    // realize_compute_dispatches. A multilevel descriptor cannot gain the marker; a DCC descriptor
    // keeps the instruction proof and leaves decompressed-source authority to the live backend.
    {
        auto create_shader = prosper::Hle::lookup("f3dg2CSgRKY");
        AgcShaderHeader zero_mip_compute_header{};
        zero_mip_compute_header.file_header = 0x34333231u;
        zero_mip_compute_header.version = 0x18u;
        zero_mip_compute_header.shader_size = sizeof(kRealizeZeroMipCs);
        zero_mip_compute_header.type = 0;
        void* registered_zero_mip_compute = nullptr;
        CHECK(create_shader &&
                  create_shader(reinterpret_cast<uint64_t>(&registered_zero_mip_compute),
                                reinterpret_cast<uint64_t>(&zero_mip_compute_header),
                                reinterpret_cast<uint64_t>(kRealizeZeroMipCs), 0, 0, 0) == 0 &&
                  registered_zero_mip_compute == &zero_mip_compute_header,
              "register production-realization IMAGE_LOAD_MIP compute shader");

        alignas(256) static uint8_t realized_zero_mip_bytes[8192]{};
        alignas(256) static uint8_t realized_zero_mip_metadata[256]{};
        alignas(32) uint32_t safe_tsharp[8];
        make_zero_mip_tsharp(safe_tsharp,
                             reinterpret_cast<uint64_t>(realized_zero_mip_bytes), 4, 4);
        alignas(32) uint32_t multilevel_tsharp[8];
        std::copy(std::begin(safe_tsharp), std::end(safe_tsharp), multilevel_tsharp);
        multilevel_tsharp[3] |= 1u << 16;
        multilevel_tsharp[5] |= 1u << 4;
        alignas(32) uint32_t dcc_tsharp[8];
        std::copy(std::begin(safe_tsharp), std::end(safe_tsharp), dcc_tsharp);
        const uint64_t metadata_field =
            reinterpret_cast<uint64_t>(realized_zero_mip_metadata) >> 8;
        dcc_tsharp[6] = 0x00280000u |
            (static_cast<uint32_t>(metadata_field) << 24);
        dcc_tsharp[7] = static_cast<uint32_t>(metadata_field >> 8);

        auto make_zero_mip_submit = [&](const uint32_t* descriptor) {
            GpuState submit;
            auto dispatch_state = std::make_shared<GpuState>();
            set_pgm(*dispatch_state, P::COMPUTE_PGM_LO, P::COMPUTE_PGM_HI,
                    kRealizeZeroMipCs);
            dispatch_state->sh[P::COMPUTE_PGM_RSRC2] =
                8u << P::COMPUTE_PGM_RSRC2_USER_SGPR_SHIFT;
            dispatch_state->sh[P::COMPUTE_NUM_THREAD_X] = 1;
            dispatch_state->sh[P::COMPUTE_NUM_THREAD_Y] = 1;
            dispatch_state->sh[P::COMPUTE_NUM_THREAD_Z] = 1;
            const uint64_t descriptor_addr = reinterpret_cast<uint64_t>(descriptor);
            dispatch_state->sh[P::COMPUTE_USER_DATA_0 + 0] =
                static_cast<uint32_t>(descriptor_addr);
            dispatch_state->sh[P::COMPUTE_USER_DATA_0 + 1] =
                static_cast<uint32_t>(descriptor_addr >> 32);
            dispatch_state->sh[P::COMPUTE_USER_DATA_0 + 7] = 0;
            GpuState::Dispatch dispatch;
            dispatch.threads_x = dispatch.threads_y = dispatch.threads_z = 1;
            dispatch.state = std::move(dispatch_state);
            submit.dispatches.push_back(std::move(dispatch));
            return submit;
        };

        clear_shader_recompile_cache();
        std::vector<OperationRealizationFailure> safe_failures;
        const std::vector<ComputeItem> safe_items = realize_compute_dispatches(
            make_zero_mip_submit(safe_tsharp), 2481, &safe_failures);
        const ShaderResource* safe_texture = safe_items.size() == 1 && safe_items[0].resources
            ? safe_items[0].resources->by_fetch_pc(4) : nullptr;
        CHECK(safe_items.size() == 1 && safe_failures.empty() && safe_texture &&
                  safe_texture->proven_zero_mip &&
                  safe_texture->declared_mip_levels == 1 &&
                  !safe_texture->compression_enabled,
              "realize_compute_dispatches carries the exact safe zero-mip marker into recompilation");

        auto unsafe_realization_fails = [&](const uint32_t* descriptor,
                                            bool expect_compressed,
                                            uint32_t expect_levels) {
            std::vector<OperationRealizationFailure> failures;
            const std::vector<ComputeItem> items = realize_compute_dispatches(
                make_zero_mip_submit(descriptor), 2482, &failures);
            const ShaderResource* texture = nullptr;
            if (failures.size() == 1 && failures[0].stages.size() == 1 &&
                failures[0].stages[0].resources)
                texture = failures[0].stages[0].resources->by_fetch_pc(4);
            return items.empty() && failures.size() == 1 &&
                failures[0].reason == RealizationFailureReason::ShaderRecompile && texture &&
                !texture->proven_zero_mip &&
                texture->compression_enabled == expect_compressed &&
                texture->declared_mip_levels == expect_levels;
        };
        CHECK(unsafe_realization_fails(multilevel_tsharp, false, 2),
              "compute realization keeps a multilevel IMAGE_LOAD_MIP fail-visible");
        std::vector<OperationRealizationFailure> dcc_failures;
        const std::vector<ComputeItem> dcc_items = realize_compute_dispatches(
            make_zero_mip_submit(dcc_tsharp), 2483, &dcc_failures);
        const ShaderResource* dcc_texture = dcc_items.size() == 1 && dcc_items[0].resources
            ? dcc_items[0].resources->by_fetch_pc(4) : nullptr;
        // Compression does not refuse the program: the compute backend refuses the dispatch if no
        // authoritative pixels exist (test_live_compute_depth_stencil_copy).
        CHECK(dcc_items.size() == 1 && dcc_failures.empty() && dcc_texture &&
                  dcc_texture->proven_zero_mip && dcc_texture->compression_enabled,
              "a DCC-backed IMAGE_LOAD_MIP reaches the compute backend with its proof");
    }

    // #584: graphics and compute are one PM4 timeline. The planner must retain the asymmetric
    // draw-before-dispatch-before-draw dependency that exposed Dead Cells' future buffer read.
    {
        GpuState mixed;
        GpuState::Draw before, after;
        before.command_order = 100;
        after.command_order = 300;
        mixed.draws = {before, after};
        GpuState::Dispatch dispatch;
        dispatch.threads_x = dispatch.threads_y = dispatch.threads_z = 1;
        dispatch.command_order = 200;
        mixed.dispatches.push_back(dispatch);
        auto operations = plan_submit_operations(mixed);
        CHECK(operations.size() == 3 &&
              operations[0].kind == SubmitOperationKind::Draw && operations[0].index == 0 &&
              operations[1].kind == SubmitOperationKind::Dispatch && operations[1].index == 0 &&
              operations[2].kind == SubmitOperationKind::Draw && operations[2].index == 1,
              "mixed submit planner retains draw-compute-draw PM4 order");

        uint32_t aliased_value = 7;
        std::vector<uint32_t> observed;
        std::vector<LiveRenderPhase> phases;
        GuestGpuWriteSnapshot validation;
        GuestGpuWriteQuery overlapping = GuestGpuWriteQuery::Unknown;
        GuestGpuWriteQuery unrelated = GuestGpuWriteQuery::Unknown;
        DrawItem first, second;
        first.draw_index = 0;
        second.draw_index = 1;
        ComputeItem fill;
        fill.dispatch_index = 0;
        LiveRenderFn observe = [&](const std::vector<DrawItem>& items, uint32_t, uint32_t) {
            for (size_t i = 0; i < items.size(); ++i) observed.push_back(aliased_value);
            phases.push_back(live_render_phase());
            if (phases.size() == 1) {
                validation = guest_gpu_write_snapshot();
            } else {
                overlapping = guest_gpu_writes_since(validation, 0x2080, 16);
                unrelated = guest_gpu_writes_since(validation, 0x4000, 16);
            }
            return std::vector<uint8_t>(4, static_cast<uint8_t>(aliased_value));
        };
        LiveComputeFn mutate = [&](const std::vector<ComputeItem>&) {
            aliased_value = 9;
            notify_guest_gpu_write(0x2000, 0x100);
            return true;
        };
        OrderedSubmitResult ordered = execute_ordered_items(
            operations, {first, second}, {fill}, observe, mutate, 1, 1);
        CHECK(observed == std::vector<uint32_t>({7, 9}),
              "ordered executor exposes pre-compute bytes to draw 0 and post-compute bytes to draw 1");
        CHECK(ordered.compute_executed && ordered.render_spans == 2 && phases.size() == 2 &&
              phases[0].first_span && !phases[0].final_span &&
              !phases[1].first_span && phases[1].final_span,
              "ordered executor brackets one submit across two graphics spans");
        CHECK(phases[0].allows_deferred_scanout_readback() &&
              !phases[1].allows_deferred_scanout_readback(),
              "only a non-final graphics span may defer scanout readback across compute");
        CHECK(phases[0].source_submit == 0 && phases[1].source_submit == 0,
              "direct ordered execution has no live architectural submit identity");
        std::vector<uint64_t> live_submit_ids;
        execute_ordered_items(operations, {first, second}, {fill},
                              std::vector<GpuState::DmaCopy>{},
                              [&](const std::vector<DrawItem>&, uint32_t, uint32_t) {
                                  live_submit_ids.push_back(live_render_phase().source_submit);
                                  return RenderedFrame{};
                              }, mutate, 1, 1, 77);
        CHECK(live_submit_ids == std::vector<uint64_t>({77, 77}) &&
              live_render_phase().source_submit == 0,
              "both live ordered spans carry their exact submit identity without leaking it");
        CHECK(overlapping == GuestGpuWriteQuery::Overlap &&
              unrelated == GuestGpuWriteQuery::Unchanged,
              "write journal distinguishes overlapping and unrelated in-submit GPU writes");
        CHECK(guest_gpu_writes_since(validation, 0x4000, 16) == GuestGpuWriteQuery::Unknown,
              "write journal snapshots cannot suppress validation after submit completion");
    }

#if defined(__linux__)
    // The in-submit journal expires by design. A persistent page watch must still become Dirty when
    // the same GPU/DMA notification occurs between submits, or a cross-submit decoded-texture cache
    // could trust stale guest bytes after releasing its redundant exact source snapshot.
    {
        constexpr size_t watch_bytes = 0x1000;
        auto* watched = static_cast<uint8_t*>(mmap(
            nullptr, watch_bytes, PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        CHECK(watched != MAP_FAILED, "map GPU-write watch regression page");
        if (watched != MAP_FAILED) {
            prosper::host::guest_write_watch_set_fault_onstack(true);
            prosper::host::guest_write_watch_notify_direct_mapping_added(
                reinterpret_cast<uint64_t>(watched), watch_bytes, 0x6a0000,
                0x3 /* SCE CPU_READ|CPU_WRITE */);
            constexpr uint64_t logical_offset = 128;
            constexpr uint64_t logical_bytes = 64;
            auto watch = prosper::host::GuestWriteWatch::create(
                reinterpret_cast<uint64_t>(watched) + logical_offset, logical_bytes);
            CHECK(static_cast<bool>(watch) &&
                      watch.query() == prosper::host::GuestWriteWatchQuery::Unchanged,
                  "arm cross-submit watch before GPU notification");
            bool preserving_write_observed = false;
            set_guest_gpu_write_observer([&](uint64_t addr, uint64_t size, const char*) {
                preserving_write_observed =
                    addr == reinterpret_cast<uint64_t>(watched) + logical_offset + 8u &&
                    size == 16u;
            });
            notify_guest_gpu_write_preserving_bytes(
                reinterpret_cast<uint64_t>(watched) + logical_offset + 8u, 16u);
            set_guest_gpu_write_observer({});
            CHECK(preserving_write_observed,
                  "byte-preserving GPU result still notifies renderer-resident aliases");
            CHECK(watch.query() == prosper::host::GuestWriteWatchQuery::Unchanged,
                  "byte-preserving GPU result keeps the exact guest source watch clean");
            notify_guest_gpu_write(reinterpret_cast<uint64_t>(watched) + 32u, 16u);
            CHECK(watch.query() == prosper::host::GuestWriteWatchQuery::Unchanged,
                  "adjacent same-page GPU write does not dirty a nonoverlapping logical source");
            notify_guest_gpu_write(
                reinterpret_cast<uint64_t>(watched) + logical_offset + 16u, 16u);
            CHECK(watch.query() == prosper::host::GuestWriteWatchQuery::Dirty,
                  "guest GPU write notification invalidates a persistent page watch");
            watch.reset();
            prosper::host::guest_write_watch_notify_direct_mapping_removed(
                reinterpret_cast<uint64_t>(watched), watch_bytes);
            prosper::host::guest_write_watch_set_fault_onstack(false);
            munmap(watched, watch_bytes);
        }
    }
#endif

    // #189: address-backed DMA is an in-stream producer, not a completion write. It must split a
    // graphics span so an earlier consumer sees old bytes and a later consumer sees copied bytes.
    {
        uint8_t source = 0x39;
        uint8_t target = 0x17;
        GpuState mixed;
        GpuState::Draw before, after;
        before.command_order = 100;
        after.command_order = 300;
        mixed.draws = {before, after};
        mixed.dma_copies.push_back({
            (uint64_t)(uintptr_t)&target, (uint64_t)(uintptr_t)&source,
            1, 0, 200, 0});
        const auto operations = plan_submit_operations(mixed);

        DrawItem first, second;
        first.draw_index = 0;
        second.draw_index = 1;
        // #4439: the span before the copy renders the copy's destination, so its targets must be
        // published first. (A copy touching no span target skips that readback; block below.)
        first.color0_base = first.color_targets[0].base = (uint64_t)(uintptr_t)&target;
        first.color_targets[0].raw_snapshot_footprint_bytes = 1;
        std::vector<uint8_t> observed;
        std::vector<LiveRenderPhase> dma_phases;
        LiveRenderFn consume = [&](const std::vector<DrawItem>& items, uint32_t, uint32_t) {
            for (size_t i = 0; i < items.size(); ++i) observed.push_back(target);
            dma_phases.push_back(live_render_phase());
            return std::vector<uint8_t>(4, target);
        };
        const OrderedSubmitResult result = execute_ordered_items(
            operations, {first, second}, {}, mixed.dma_copies, consume, {}, 1, 1);
        CHECK(observed == std::vector<uint8_t>({0x17, 0x39}) && target == source,
              "ordered DMA exposes old bytes before the copy and new bytes afterward");
        CHECK(result.render_spans == 2,
              "an ordered DMA copy splits graphics consumers into two render spans");
        CHECK(dma_phases.size() == 2 && dma_phases[0].authoritative_readback &&
              !dma_phases[1].authoritative_readback,
              "the graphics span immediately before DMA requests authoritative target readback");
        CHECK(!dma_phases[0].allows_deferred_scanout_readback() &&
              !dma_phases[1].allows_deferred_scanout_readback(),
              "DMA producers and final spans cannot defer scanout readback");
    }

    // #4439: the same ordered copy, but the span before it renders a target elsewhere. The copy
    // can neither observe nor overwrite those bytes, so the span flushes without the
    // authoritative readback -- and the copy and its ordering are unchanged.
    {
        uint8_t source = 0x5a;
        uint8_t target = 0x21;
        uint8_t unrelated[64] = {};
        GpuState mixed;
        GpuState::Draw before, after;
        before.command_order = 100;
        after.command_order = 300;
        mixed.draws = {before, after};
        mixed.dma_copies.push_back({
            (uint64_t)(uintptr_t)&target, (uint64_t)(uintptr_t)&source,
            1, 0, 200, 0});
        const auto operations = plan_submit_operations(mixed);
        DrawItem first, second;
        first.draw_index = 0;
        second.draw_index = 1;
        first.color0_base = first.color_targets[0].base = (uint64_t)(uintptr_t)unrelated;
        first.color_targets[0].raw_snapshot_footprint_bytes = sizeof(unrelated);
        std::vector<uint8_t> observed;
        std::vector<LiveRenderPhase> dma_phases;
        LiveRenderFn consume = [&](const std::vector<DrawItem>& items, uint32_t, uint32_t) {
            for (size_t i = 0; i < items.size(); ++i) observed.push_back(target);
            dma_phases.push_back(live_render_phase());
            return std::vector<uint8_t>(4, target);
        };
        const OrderedSubmitResult result = execute_ordered_items(
            operations, {first, second}, {}, mixed.dma_copies, consume, {}, 1, 1);
        CHECK(observed == std::vector<uint8_t>({0x21, 0x5a}) && target == source,
              "a disjoint ordered DMA still exposes old bytes before and new bytes after");
        CHECK(result.render_spans == 2, "a disjoint ordered DMA still splits the span");
        CHECK(dma_phases.size() == 2 && !dma_phases[0].authoritative_readback,
              "a DMA that touches no span target does not request the authoritative readback");
    }

    // A rendered target's authoritative bytes can live only in the backend cache. Resolve the
    // requested interior range after the preceding graphics span rather than reading stale/unmapped
    // guest backing at the target address.
    {
        constexpr uint64_t live_base = 0x100000000ull;
        const std::vector<uint8_t> live_pixels = {0x10, 0x21, 0x32, 0x43, 0x54, 0x65};
        uint8_t target[3] = {0, 0, 0};
        bool producer_rendered = false;
        set_live_target_byte_range_reader(
            [&](uint64_t addr, uint32_t bytes, std::vector<uint8_t>& output) {
                if (addr < live_base || addr >= live_base + live_pixels.size())
                    return LiveTargetByteReadResult::NotFound;
                const uint64_t offset = addr - live_base;
                if (!producer_rendered || bytes > live_pixels.size() - offset)
                    return LiveTargetByteReadResult::InvalidRange;
                output.assign(live_pixels.begin() + static_cast<size_t>(offset),
                              live_pixels.begin() + static_cast<size_t>(offset + bytes));
                return LiveTargetByteReadResult::Success;
            });
        GpuState state;
        GpuState::Draw producer;
        producer.command_order = 100;
        state.draws.push_back(producer);
        state.dma_copies.push_back({
            (uint64_t)(uintptr_t)target, live_base + 2, sizeof target, 0, 200, 0});
        DrawItem draw;
        draw.draw_index = 0;
        LiveRenderFn render = [&](const std::vector<DrawItem>&, uint32_t, uint32_t) {
            producer_rendered = true;
            return std::vector<uint8_t>(4, 0xff);
        };
        execute_ordered_items(plan_submit_operations(state), {draw}, {}, state.dma_copies,
                              render, {}, 1, 1);
        CHECK(producer_rendered &&
              std::vector<uint8_t>(target, target + sizeof target) ==
                  std::vector<uint8_t>({0x32, 0x43, 0x54}),
              "ordered DMA reads an interior range from the preceding live render target");
        set_live_target_byte_range_reader({});
    }

    // A no-draw submit still executes DMA before a later compute consumer. The old completion-FIFO
    // path left this copy pending because execute_submit_work's compute-only branch never drained it.
    {
        uint8_t source = 0xA5;
        uint8_t target = 0x4C;
        GpuState compute_only;
        compute_only.dma_copies.push_back({
            (uint64_t)(uintptr_t)&target, (uint64_t)(uintptr_t)&source,
            1, 0, 100, 0});
        GpuState::Dispatch dispatch;
        dispatch.threads_x = dispatch.threads_y = dispatch.threads_z = 1;
        dispatch.command_order = 200;
        compute_only.dispatches.push_back(dispatch);
        const auto operations = plan_submit_operations(compute_only);
        ComputeItem consume;
        consume.dispatch_index = 0;
        uint8_t observed = 0;
        LiveComputeFn compute = [&](const std::vector<ComputeItem>&) {
            observed = target;
            return true;
        };
        const OrderedSubmitResult result = execute_ordered_items(
            operations, {}, {consume}, compute_only.dma_copies, {}, compute, 0, 0);
        CHECK(result.compute_executed && observed == source && target == source,
              "compute-only timeline executes a preceding DMA copy before its consumer");
    }

    // Overflow or otherwise incomplete write history must fall back to exact validation.
    {
        DrawItem first, second;
        first.draw_index = 0;
        second.draw_index = 1;
        ComputeItem fill;
        fill.dispatch_index = 0;
        const std::vector<SubmitOperation> operations = {
            {SubmitOperationKind::Draw, 0, 100},
            {SubmitOperationKind::Dispatch, 0, 200},
            {SubmitOperationKind::Draw, 1, 300},
        };
        GuestGpuWriteSnapshot validation;
        GuestGpuWriteQuery after_overflow = GuestGpuWriteQuery::Unchanged;
        size_t renders = 0;
        LiveRenderFn observe = [&](const std::vector<DrawItem>&, uint32_t, uint32_t) {
            if (renders++ == 0) validation = guest_gpu_write_snapshot();
            else after_overflow = guest_gpu_writes_since(validation, 0x8000, 16);
            return std::vector<uint8_t>(4, 0);
        };
        LiveComputeFn overflow = [&](const std::vector<ComputeItem>&) {
            for (size_t i = 0; i <= kGuestGpuWriteJournalCapacity; ++i)
                notify_guest_gpu_write(0x100000 + i * 0x10, 1);
            return true;
        };
        execute_ordered_items(operations, {first, second}, {fill}, observe, overflow, 1, 1);
        CHECK(after_overflow == GuestGpuWriteQuery::Unknown,
              "write journal overflow forces conservative validation");
    }

    // #611: a compute fast-clear writes HTILE guest memory between graphics spans. The detached
    // Vulkan depth image must be invalidated through the core's backend-agnostic write observer.
    // Depth and stencil live at separate guest addresses, so direct writes invalidate only the
    // corresponding Vulkan aspect; HTILE remains conservative because it can describe both.
    {
        prosper::register_builtin_hle();
        const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapNamedFlexibleMemory"));
        const auto unmap = prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap"));
        CHECK(map && unmap, "tracked guest mapping APIs serve DS invalidation fixture");
        if (!map || !unmap) return 1;
        uint64_t mapped_base = 0;
        constexpr uint64_t mapped_bytes = 0x400000;
        CHECK(map(reinterpret_cast<uint64_t>(&mapped_base), mapped_bytes, 2, 0,
                  reinterpret_cast<uint64_t>("gpu-execute-ds"), 0) == 0 && mapped_base,
              "DS invalidation fixture has tracked disjoint guest ranges");
        if (!mapped_base) return 1;
        struct MappingGuard {
            prosper::HleFn unmap;
            uint64_t base, bytes;
            ~MappingGuard() { unmap(base, bytes, 0, 0, 0, 0); }
        } mapping{unmap, mapped_base, mapped_bytes};
        auto& cache = prosper::test::persistent_ds_cache();
        cache.clear();
        prosper::test::PersistentDsKey scene;
        scene.dr = scene.dw = mapped_base;
        scene.sr = scene.sw = mapped_base + 0x100000;
        scene.htile = mapped_base + 0x200000;
        scene.w = 642; scene.h = 362; scene.fmt = 1;
        auto& image = cache[scene];
        image.depth_valid = true;
        image.stencil_valid = true;
        set_guest_gpu_write_observer([](uint64_t addr, uint64_t size, const char*) {
            prosper::test::invalidate_persistent_ds_guest_write(addr, size);
        });
        notify_guest_gpu_write(scene.htile, 0x8000);
        CHECK(!image.depth_valid && !image.stencil_valid,
              "HTILE guest write invalidates both cached Vulkan DS planes");
        image.depth_valid = image.stencil_valid = true;
        notify_guest_gpu_write(scene.dr + 0x100, 16);
        CHECK(!image.depth_valid && image.stencil_valid,
              "partial depth-plane write preserves the independent cached stencil aspect");
        image.depth_valid = image.stencil_valid = true;
        notify_guest_gpu_write(scene.sr + 0x100, 16);
        CHECK(image.depth_valid && !image.stencil_valid,
              "partial stencil-plane write preserves depth for a later sampled-depth pass");
        image.depth_valid = image.stencil_valid = true;
        notify_guest_gpu_write(mapped_base + 0x300000, 0x8000);
        CHECK(image.depth_valid && image.stencil_valid,
              "unrelated guest write preserves cached Vulkan DS planes");
        set_guest_gpu_write_observer({});
        cache.clear();
    }

    // --- Indexed draws through the executor (issue #64) -------------------------------------------------
    // realize_draw_item fetches a REAL 16-bit guest index buffer (index_type 0, the SetIndexType reset
    // default this title relies on) and the backend renders it with vkCmdDrawIndexed — gl_VertexIndex is
    // then the FETCHED index. kVs computes the fullscreen triangle from gl_VertexIndex, so indices
    // {0,1,2} reproduce the non-indexed green frame exactly, while degenerate indices {0,0,0} collapse
    // the triangle and leave the frame blue (clear) — proving the index data actually drives the draw.
    auto backend_idx = [&](const std::vector<DrawItem>& items) -> std::vector<uint8_t> {
        if (items.empty()) return {};
        prosper::test::BackendDraw d;
        d.vs = items[0].vs_words(); d.fs = items[0].fs_words(); d.ps = &items[0].ps;
        d.vcount = items[0].vertex_count; d.indices = items[0].indices;
        d.vertex_offset = items[0].vertex_offset;
        return prosper::test::render_draws_rgba({std::move(d)}, W, H);
    };
    static const uint16_t kIdx012[3] = {0, 1, 2};
    static const uint16_t kIdx000[3] = {0, 0, 0};
    GpuState sti = st;
    sti.index_type = 0;   // 16-bit
    auto set_indexed = [&](const uint16_t* idx, uint32_t n) {
        GpuState::Draw d; d.index_count = n; d.indexed = true;
        d.index_addr = (uint64_t)(uintptr_t)idx;
        sti.draws.clear(); sti.draws.push_back(d);
    };
    set_indexed(kIdx012, 3);
    std::vector<uint8_t> pxi = execute_gpustate(sti, backend_idx);
    CHECK(pxi.size() == px.size() && pxi == px,
          "16-bit indexed draw {0,1,2} renders the SAME green frame as the non-indexed triangle");
    set_indexed(kIdx000, 3);
    std::vector<uint8_t> pxz = execute_gpustate(sti, backend_idx);
    bool all_blue = pxz.size() == (size_t)W * H * 4;
    if (all_blue) for (uint32_t y : {0u, H/2, H-1}) for (uint32_t x : {0u, W/2, W-1}) {
        const uint8_t* p = &pxz[((size_t)y*W+x)*4];
        if (!(p[2] > 0x80 && p[0] < 0x40 && p[1] < 0x40)) all_blue = false;
    }
    CHECK(all_blue, "degenerate indices {0,0,0} collapse the triangle (frame stays clear-blue)");
    // Unknown index element size -> loud fallback to a NON-indexed draw of the hint count (never
    // misread the buffer): with kVs that is the plain fullscreen triangle again.
    set_indexed(kIdx012, 3);
    sti.index_type = 7;   // no such encoding (0=16-bit, 1=32-bit)
    std::vector<uint8_t> pxu = execute_gpustate(sti, backend_idx);
    CHECK(pxu == px, "unknown index_type falls back to a non-indexed draw of the hint count");

    // #400: a zero-vertex-count non-indexed draw is a hardware no-op. realize_draw_item must SKIP it
    // (return false), not fabricate a phantom triangle (the vcount default was 3) nor sweep the residual
    // vertex pool. A positive count still realizes — the guard is specific to zero, not a regression.
    {
        DrawItem it0;
        bool made0 = realize_draw_item(st, nullptr, /*vcount_hint*/0u, 0x10000u, /*log*/false, it0);
        CHECK(!made0, "zero vertex-count draw is skipped (no phantom triangle / VB sweep)");
        DrawItem it3;
        bool made3 = realize_draw_item(st, nullptr, /*vcount_hint*/3u, 0x10000u, /*log*/false, it3);
        CHECK(made3 && it3.vertex_count == 3u, "non-zero vertex-count draw still realizes");
        CHECK(made3 && it3.raw_draw_count == 3u && !it3.raw_indexed,
              "#1256: realize_draw_item records the raw non-indexed draw-packet count (3) for capture");

        // #3951: a draw whose vertex stage fails to recompile never reaches the renderer's pass
        // loop, so it must be counted as a dropped draw HERE, with the stage named, or the
        // `dropped-draws` alarm stays silent while a recompiler refusal removes nearly every draw.
        // The failing program exports no POS0, which the vertex recompiler refuses; the positive
        // control is `st` itself, which realizes without moving the counter.
        {
            namespace perf = prosper::diagnostics::perf;
            alignas(256) static const uint32_t kVsNoPos0[] = {
                0x7E060280u,   // v_mov_b32 v3, 0
                0xBF810000u,   // s_endpgm (no exp pos0)
            };
            const auto vertex_drops = [] {
                return perf::ledger().drop_reasons[static_cast<size_t>(
                    perf::DropReason::ShaderRecompileVertex)].load();
            };
            const auto frontend_drops = [] {
                return perf::ledger().counters[static_cast<size_t>(
                    perf::Counter::DroppedDrawsFrontend)].load();
            };
            const uint64_t ok_before = vertex_drops();
            DrawItem ok_item;
            const bool ok_made = realize_draw_item(st, nullptr, 3u, 0x10000u, false, ok_item);
            CHECK(ok_made && vertex_drops() == ok_before,
                  "a draw that realizes does not count a shader-recompile/vertex drop");
            GpuState bad_vs = st;
            set_pgm(bad_vs, P::SPI_SHADER_PGM_LO_ES, P::SPI_SHADER_PGM_HI_ES, kVsNoPos0);
            const uint64_t v0 = vertex_drops(), f0 = frontend_drops();
            DrawItem bad_item;
            const bool bad_made = realize_draw_item(bad_vs, nullptr, 3u, 0x10000u, false, bad_item);
            CHECK(!bad_made && vertex_drops() - v0 == 1 && frontend_drops() - f0 == 1,
                  "#3951: a vertex recompile failure counts one shader-recompile/vertex dropped draw");
            {
                const auto lost = lost_draw_programs().ranked();
                const auto address = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kVsNoPos0));
                CHECK(std::ranges::any_of(lost,
                                          [&](const LostDrawProgram& r) {
                                              return r.stage == "es" && r.program == address &&
                                                     r.reason == "recompile" && r.draws == 1;
                                          }),
                      "#5562: the end-of-run list names the vertex program that lost the draw");
            }
            // An F9/menu capture re-realizes the same draws for its bundle; that is not a live drop.
            {
                const perf::SuppressDrawDropCounting not_live;
                const uint64_t v1 = vertex_drops();
                DrawItem again;
                const bool again_made = realize_draw_item(bad_vs, nullptr, 3u, 0x10000u, false, again);
                CHECK(!again_made && vertex_drops() == v1,
                      "#3951: a suppressed (capture) re-realization does not count the drop again");
            }
            // The guard is thread-local, and realize_gpustate_draws fans a submit of >= 32 draws
            // out to worker threads. A suppressed capture must still count nothing; the unguarded
            // control proves the same submit does count every drop through that path.
            {
                GpuState many_bad = bad_vs;
                many_bad.draws.clear();
                for (int i = 0; i < 40; ++i) many_bad.draws.push_back(st.draws.front());
                const uint64_t c0 = vertex_drops();
                const auto unguarded = realize_gpustate_draws(many_bad);
                const uint64_t c1 = vertex_drops();
                CHECK(unguarded.empty() && c1 - c0 == 40,
                      "#3951: 40 failing draws realized together count 40 vertex drops (control)");
                {
                    const perf::SuppressDrawDropCounting not_live;
                    const auto guarded = realize_gpustate_draws(many_bad);
                    CHECK(guarded.empty() && vertex_drops() == c1,
                          "#3951: a suppressed multi-draw realization counts nothing on any thread");
                }
            }
        }

        // #2287: realize_draw_item resolves PROSPER_DESCRIPTOR_VALIDATE from the caller's hoisted
        // value when given one, and reads the environment only when it is not. The parallel draw
        // workers call this once per draw, and on Windows getenv takes a process-wide lock, so two
        // reads per draw per worker is contention that grows with the worker count.
        //
        // The obvious test here is an EQUIVALENCE -- "hoisted strict behaves like live strict" --
        // and it is worthless on this fixture. Measured, not assumed: this state realizes
        // identically under `strict` and `off`, so all three equivalence arms passed while the
        // parameter was being ignored. That is exactly #2130, and it is why the observable below is
        // the validator's OUTPUT rather than its verdict.
        //
        // `mode=all` prints a `[descriptor]` line even when the report is clean, whereas an unset
        // mode returns on the first line and prints nothing. So a hoisted `all` against an unset
        // environment produces output that CANNOT be produced by ignoring the parameter.
        {
            auto set_mode = [](const char* v) {
#ifdef _WIN32
                _putenv_s("PROSPER_DESCRIPTOR_VALIDATE", v);
#else
                if (*v) setenv("PROSPER_DESCRIPTOR_VALIDATE", v, 1);
                else unsetenv("PROSPER_DESCRIPTOR_VALIDATE");
#endif
            };
            // Capture stderr around one realization and return what it wrote.
            auto realize_capturing = [&](const char* const* hoisted) {
                const std::string path =
                    (prosper_test::test_scratch_dir() / "descriptor_mode_probe.txt").string();
                fflush(stderr);
                const int saved = PROSPER_DUP(PROSPER_FILENO(stderr));
                FILE* sink = fopen(path.c_str(), "w");
                PROSPER_DUP2(PROSPER_FILENO(sink), PROSPER_FILENO(stderr));
                DrawItem item;
                realize_draw_item(st, nullptr, /*vcount_hint*/3u, 0x10000u, /*log*/false,
                                  item, nullptr, false, hoisted);
                fflush(stderr);
                PROSPER_DUP2(saved, PROSPER_FILENO(stderr));
                PROSPER_CLOSE(saved);
                fclose(sink);
                std::string text;
                if (FILE* f = fopen(path.c_str(), "rb")) {
                    char buf[512];
                    size_t n;
                    while ((n = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
                    fclose(f);
                }
                return text;
            };

            set_mode("");                                   // environment says: validation OFF
            const char* const verbose_mode = "all";
            const std::string hoisted_out = realize_capturing(&verbose_mode);
            CHECK(hoisted_out.find("[descriptor]") != std::string::npos,
                  "#2287: realize_draw_item uses the caller's hoisted validation mode -- a hoisted "
                  "'all' validates even though the environment is unset");

            // The control, and the half that makes the arm above mean something: same fixture, same
            // unset environment, no hoisted value. Ignoring the parameter would produce THIS.
            const std::string live_out = realize_capturing(nullptr);
            CHECK(live_out.find("[descriptor]") == std::string::npos,
                  "#2287: with no hoisted value the environment is still what decides, and it is "
                  "unset here, so nothing is validated");
        }

        GpuState rect = st;
        rect.uc[P::VGT_PRIMITIVE_TYPE] = 7;
        DrawItem rect_item;
        bool made_rect = realize_draw_item(rect, nullptr, /*vcount_hint*/3u, 0x10000u,
                                           /*log*/false, rect_item);
        CHECK(made_rect && rect_item.vertex_count == 4u &&
              rect_item.ps.topology == static_cast<uint32_t>(VkTopology::TriangleStrip),
              "PS5 procedural RectList expands three vertices to a four-corner Vulkan strip");
        DrawItem rects_item;
        CHECK(realize_draw_item(rect, nullptr, /*vcount_hint*/ 7u, 0x10000u, /*log*/ false,
                                rects_item) &&
                  rects_item.vertex_count == 6u && !rects_item.gs.empty() &&
                  rects_item.ps.topology == static_cast<uint32_t>(VkTopology::TriangleList),
              "seven procedural RectList vertices are two rectangles from the geometry stage");
        DrawItem tile_item;
        CHECK(realize_draw_item(rect, nullptr, /*vcount_hint*/ 4u, 0x10000u, /*log*/ false,
                                tile_item) &&
                  tile_item.vertex_count == 3u && !tile_item.gs.empty(),
              "four procedural RectList vertices are one rectangle of the first three");

        ShaderResourceTable rect_vrt;
        ShaderResource rect_vb;
        rect_vb.cls = ResourceClass::VertexBuffer;
        rect_vb.stride = 12u;
        rect_vb.size = 3u * rect_vb.stride;
        rect_vrt.resources.push_back(rect_vb);
        CHECK(needs_rect_list_synthesis(7u, false, 3u, &rect_vrt) &&
              needs_rect_list_synthesis(17u, false, 3u, &rect_vrt),
              "GFX10 and standard VB-backed RectList forms request post-VS fourth-corner synthesis");
        CHECK(!needs_rect_list_synthesis(7u, true, 3u, &rect_vrt) &&
                  !needs_rect_list_synthesis(7u, false, 2u, &rect_vrt) &&
                  !needs_rect_list_synthesis(7u, false, 3u, nullptr) &&
                  !needs_rect_list_synthesis(6u, false, 3u, &rect_vrt),
              "RectList synthesis does not alter indexed, incomplete, procedural three-vertex, or "
              "ordinary strip draws");
        CHECK(needs_rect_list_synthesis(17u, false, 4u, &rect_vrt) &&
                  needs_rect_list_synthesis(17u, false, 4u, nullptr) &&
                  needs_rect_list_synthesis(7u, false, 6u, &rect_vrt),
              "a RectList of more than three vertices is one rectangle per three of them");
    }

    // #1163: a non-indexed DrawIndexAuto count is the AUTHORITATIVE hardware vertex count. The bound VB's
    // record count (vb_records = size/stride) must NOT override it — a title binding a SHARED vertex pool
    // (GTA V's Scaleform UI: per-draw counts 3/6/30 against a fixed ~4096-byte pool -> vb_records
    // 146/1024/512) would otherwise sweep the whole pool, rasterizing stale-data triangles that inflate the
    // stencil masks past their EQUAL==2 clip (the black menu wedges). The VB record count is only a fallback
    // when the draw supplied NO count (draw_count == 0, already skipped as a no-op upstream). WITHOUT the
    // fix (old: `if (vb_records > count) count = vb_records`) every one of these would return the record
    // count, so each real-count assertion below would fail.
    CHECK(resolve_nonindexed_vertex_count(/*draw_count*/6u,  /*vb_records*/1024u) == 6u,
          "#1163: GTA Scaleform mask draw (6 verts vs 1024-record shared pool) keeps its real count");
    CHECK(resolve_nonindexed_vertex_count(/*draw_count*/3u,  /*vb_records*/146u)  == 3u,
          "#1163: a 3-vertex non-indexed draw is not inflated to the VB record count");
    CHECK(resolve_nonindexed_vertex_count(/*draw_count*/30u, /*vb_records*/512u)  == 30u,
          "#1163: a 30-vertex non-indexed draw is not inflated to the VB record count");
    CHECK(resolve_nonindexed_vertex_count(/*draw_count*/0u,  /*vb_records*/1024u) == 1024u,
          "#1163: a draw with NO count falls back to the VB record count (zero-count guard)");

    // #461: an indexed draw whose fetched index buffer contains a garbage-large value (an announced
    // 32-bit index buffer, or a torn read of concurrently-freed guest memory) must NOT inflate
    // vertex_count / the VB upload unboundedly (OOM guard). realize_draw_item clamps vertex_count to the
    // index-count ceiling (1<<20) instead of max_index+1 = ~0x0F000001.
    {
        static const uint32_t kBigIdx[3] = { 0u, 1u, 0x0F000000u };   // one garbage/huge 32-bit index
        GpuState sbig = st;
        sbig.index_type = 1;   // 32-bit (announced -> the <0x10000 fingerprint is not run)
        GpuState::Draw db; db.index_count = 3; db.indexed = true; db.index_addr = (uint64_t)(uintptr_t)kBigIdx;
        sbig.draws.clear(); sbig.draws.push_back(db);
        DrawItem itb;
        bool madeb = realize_draw_item(sbig, &sbig.draws[0], sbig.draws[0].index_count, 0x10000u, /*log*/false, itb);
        CHECK(madeb && itb.vertex_count == (1u << 20),
              "#461: garbage-large index clamps vertex_count to the 1<<20 ceiling (no multi-GB VB)");
        CHECK(madeb && itb.raw_draw_count == 3u && itb.raw_indexed,
              "#1256: realize_draw_item records the raw indexed draw-packet count (3) + indexed flag");
    }

    // #3009: the announcement gate, end to end through realize_draw_item.
    //
    // ONE buffer, ONE index_type (0), TWO announcement states. The bytes are the live DOLL banner
    // quad stored 32-bit, so the #304 zero-high-half fingerprint matches them: read as 16-bit they
    // are the degenerate [0,0,1,0,2,0], read as 32-bit the real [0,1,2,2,1,3].
    //
    // Before #3009 the executor had only `index_type == 0` to go on, so BOTH calls below produced
    // the 32-bit reading -- an announced 16-bit buffer of this shape was silently reinterpreted, and
    // no fixture could tell the two states apart because they were the same state. The arms are a
    // matched pair on purpose: the unannounced one is the control proving the detector still fires,
    // and without it the announced arm would pass just as well against a detector that never runs.
    {
        alignas(4) static const uint32_t kQuad32[6] = { 0, 1, 2, 2, 1, 3 };
        auto realize_with = [&](bool announced, DrawItem& out) {
            GpuState sq = st;
            sq.index_type = 0;                       // 16-bit reading, both times
            sq.index_type_announced = announced;
            GpuState::Draw dq;
            dq.index_count = 6; dq.indexed = true;
            dq.index_addr = (uint64_t)(uintptr_t)kQuad32;
            sq.draws.clear(); sq.draws.push_back(dq);
            return realize_draw_item(sq, &sq.draws[0], 6u, 0x10000u, /*log*/false, out);
        };
        DrawItem unannounced_item, announced_item;
        const bool made_unannounced = realize_with(/*announced*/false, unannounced_item);
        const bool made_announced   = realize_with(/*announced*/true,  announced_item);
        const std::vector<uint32_t> as32 = { 0, 1, 2, 2, 1, 3 };
        const std::vector<uint32_t> as16 = { 0, 0, 1, 0, 2, 0 };
        CHECK(made_unannounced && unannounced_item.indices == as32,
              "#3009 control: with NO announcement the #304 detector still recovers the 32-bit quad");
        CHECK(made_announced && announced_item.indices == as16,
              "#3009: the SAME bytes at the SAME index_type are read as announced 16-bit once the "
              "guest announced -- the heuristic no longer overrules what the guest said");
        CHECK(made_unannounced && made_announced &&
              unannounced_item.indices != announced_item.indices,
              "#3009: the two previously-indistinguishable states now produce different index data");
    }

    // The live-submit registry path — exactly what agc_driver_submit_dcb drives once a device is wired.
    // #189: production submit execution must realize an indexed draw only after a preceding DMA
    // supplies its index buffer. Callback ordering alone is insufficient because realization owns
    // a copied index vector; the old eager path permanently captured {0,0,0} before DMA ran.
    {
        uint16_t copied_indices[3] = {0, 0, 0};
        uint16_t source_indices[3] = {0, 1, 2};
        GpuState ordered = st;
        ordered.index_type = 0;
        ordered.draws.clear();
        ordered.dispatches.clear();
        ordered.dma_copies.clear();
        ordered.ordered_memory_effects.clear();
        GpuState::Draw draw;
        draw.index_count = 3;
        draw.indexed = true;
        draw.index_addr = (uint64_t)(uintptr_t)copied_indices;
        draw.command_order = 200;
        ordered.draws.push_back(draw);
        ordered.dma_copies.push_back({
            (uint64_t)(uintptr_t)copied_indices, (uint64_t)(uintptr_t)source_indices,
            sizeof(copied_indices), 0, 100, 0});
        std::vector<uint32_t> submitted_indices;
        std::vector<ComputeAuthorityBoundary> authority_boundaries;
        set_compute_authority_boundary_observer(
            [&](const ComputeAuthorityBoundary& boundary) {
                authority_boundaries.push_back(boundary);
            });
        set_submit_renderer([&](const std::vector<DrawItem>& items, uint32_t, uint32_t) {
            if (!items.empty()) submitted_indices = items.front().indices;
            return RenderedFrame{};
        });
        execute_ordered_and_present(ordered, W, H, 77, /*publish=*/false);
        set_submit_renderer({});
        set_compute_authority_boundary_observer({});
        CHECK(submitted_indices == std::vector<uint32_t>({0, 1, 2}),
              "DMA-backed index buffer is realized after the ordered copy in the production path");
        CHECK(authority_boundaries.size() == 6 &&
                  authority_boundaries[0].kind ==
                      ComputeAuthorityBoundaryKind::SubmitBegin &&
                  authority_boundaries[0].submit_no == 77 &&
                  authority_boundaries[1].kind == ComputeAuthorityBoundaryKind::Dma &&
                  authority_boundaries[1].range_known &&
                  authority_boundaries[1].address ==
                      reinterpret_cast<uint64_t>(source_indices) &&
                  authority_boundaries[1].bytes == sizeof(source_indices) &&
                  authority_boundaries[2].kind == ComputeAuthorityBoundaryKind::Dma &&
                  authority_boundaries[2].range_known &&
                  authority_boundaries[2].address ==
                      reinterpret_cast<uint64_t>(copied_indices) &&
                  authority_boundaries[2].bytes == sizeof(copied_indices) &&
                  authority_boundaries[3].kind == ComputeAuthorityBoundaryKind::Draw &&
                  !authority_boundaries[3].range_known &&
                  authority_boundaries[3].command_order == 200 &&
                  authority_boundaries[4].kind ==
                      ComputeAuthorityBoundaryKind::DrawResourceEnd &&
                  authority_boundaries[4].draw_realized &&
                  authority_boundaries[4].command_order == 200 &&
                  authority_boundaries[5].kind ==
                      ComputeAuthorityBoundaryKind::SubmitEnd,
              "authority hook preserves submit, DMA, draw audit, and end order");
    }

    // #1732: an ordered memory-to-GDS DMA consumes one guest/render-target source range, but its
    // destination is an offset in the private GDS share. Publishing GDS+0x24 as a second guest
    // authority range reproduces the same domain confusion that used to poison Astro Bot's waits.
    {
        uint32_t source = 0x7A6B5C4Du;
        uint8_t* gds = compute_gds_backing();
        memset(gds + 0x24, 0, sizeof(source));
        GpuState ordered;
        ordered.dma_copies.push_back({
            0x24, reinterpret_cast<uint64_t>(&source), sizeof(source),
            1u | (3u << 8) | kDmaDataAddressSource, 100, 0});
        std::vector<ComputeAuthorityBoundary> authority_boundaries;
        set_compute_authority_boundary_observer(
            [&](const ComputeAuthorityBoundary& boundary) {
                authority_boundaries.push_back(boundary);
            });
        execute_ordered_and_present(ordered, W, H, 78, /*publish=*/false);
        set_compute_authority_boundary_observer({});
        uint32_t copied = 0;
        memcpy(&copied, gds + 0x24, sizeof(copied));
        CHECK(copied == source,
              "production ordered executor copies mapped memory into the GDS share");
        CHECK(authority_boundaries.size() == 3 &&
                  authority_boundaries[0].kind ==
                      ComputeAuthorityBoundaryKind::SubmitBegin &&
                  authority_boundaries[1].kind == ComputeAuthorityBoundaryKind::Dma &&
                  authority_boundaries[1].range_known &&
                  authority_boundaries[1].address == reinterpret_cast<uint64_t>(&source) &&
                  authority_boundaries[1].bytes == sizeof(source) &&
                  authority_boundaries[2].kind == ComputeAuthorityBoundaryKind::SubmitEnd,
              "memory-to-GDS authority reports only the guest source, not GDS+0x24");
    }

    // Renderer-owned sources need not have CPU-readable guest backing. An exact live snapshot is
    // authoritative for this ordered copy; InvalidRange must instead preserve GDS and poison a
    // post-stall indirect consumer, while making the failure visible to the authority census.
    {
        constexpr uint64_t renderer_owned_source = 0x4000;
        const uint32_t snapshot_value = 0x4D3C2B1Au;
        uint8_t* gds = compute_gds_backing();
        memset(gds + 0x30, 0, sizeof(snapshot_value));
        CHECK(!guest_readable(renderer_owned_source, sizeof(snapshot_value)),
              "renderer-owned DMA source is deliberately not guest-readable");

        set_live_target_byte_range_reader(
            [&](uint64_t addr, uint32_t bytes, std::vector<uint8_t>& output) {
                if (addr != renderer_owned_source || bytes != sizeof(snapshot_value))
                    return LiveTargetByteReadResult::NotFound;
                output.resize(bytes);
                memcpy(output.data(), &snapshot_value, bytes);
                return LiveTargetByteReadResult::Success;
            });
        GpuState ordered;
        ordered.dma_copies.push_back({
            0x30, renderer_owned_source, sizeof(snapshot_value),
            1u | (3u << 8) | kDmaDataAddressSource, 100, 0});
        std::vector<ComputeAuthorityBoundary> authority_boundaries;
        set_compute_authority_boundary_observer(
            [&](const ComputeAuthorityBoundary& boundary) {
                authority_boundaries.push_back(boundary);
            });
        execute_ordered_and_present(ordered, W, H, 781, /*publish=*/false);
        set_compute_authority_boundary_observer({});
        uint32_t copied = 0;
        memcpy(&copied, gds + 0x30, sizeof(copied));
        CHECK(copied == snapshot_value,
              "authoritative live snapshot supplies an otherwise unreadable memory-to-GDS source");
        CHECK(authority_boundaries.size() == 3 &&
                  authority_boundaries[1].kind == ComputeAuthorityBoundaryKind::Dma &&
                  authority_boundaries[1].range_known &&
                  authority_boundaries[1].address == renderer_owned_source &&
                  authority_boundaries[1].bytes == sizeof(snapshot_value),
              "renderer-owned source retains its exact guest identity in authority evidence");

        const uint32_t sentinel = 0xA5A5A5A5u;
        memcpy(gds + 0x30, &sentinel, sizeof(sentinel));
        set_live_target_byte_range_reader(
            [&](uint64_t addr, uint32_t bytes, std::vector<uint8_t>&) {
                return addr == renderer_owned_source && bytes == sizeof(snapshot_value)
                    ? LiveTargetByteReadResult::InvalidRange
                    : LiveTargetByteReadResult::NotFound;
            });
        uint16_t indices[3] = {0, 1, 2};
        uint32_t stale_args[5] = {3, 1, 0, 0, 0};
        GpuState failed = st;
        failed.draws.clear();
        failed.dispatches.clear();
        failed.dma_copies = ordered.dma_copies;
        failed.parser_stalls.clear();
        failed.ordered_memory_effects.clear();
        failed.index_type = 0;
        failed.parser_stalls.push_back({150});
        GpuState::Draw indirect;
        indirect.indexed = true;
        indirect.index_base = reinterpret_cast<uint64_t>(indices);
        indirect.indirect = true;
        indirect.indirect_args_addr = reinterpret_cast<uint64_t>(stale_args);
        indirect.command_order = 200;
        failed.draws.push_back(indirect);
        uint32_t backend_draws = 0;
        authority_boundaries.clear();
        set_submit_renderer([&](const std::vector<DrawItem>& items, uint32_t, uint32_t) {
            backend_draws += static_cast<uint32_t>(items.size());
            return RenderedFrame{};
        });
        set_compute_authority_boundary_observer(
            [&](const ComputeAuthorityBoundary& boundary) {
                authority_boundaries.push_back(boundary);
            });
        execute_ordered_and_present(failed, W, H, 782, /*publish=*/false);
        set_compute_authority_boundary_observer({});
        set_submit_renderer({});
        set_live_target_byte_range_reader({});
        memcpy(&copied, gds + 0x30, sizeof(copied));
        CHECK(
            copied == sentinel && backend_draws == 1,
            "InvalidRange leaves GDS unchanged and an indirect draw with arguments elsewhere runs");
        CHECK(std::any_of(authority_boundaries.begin(), authority_boundaries.end(),
                          [](const ComputeAuthorityBoundary& boundary) {
                              return boundary.kind == ComputeAuthorityBoundaryKind::Dma &&
                                     !boundary.range_known;
                          }),
              "InvalidRange emits an explicit DMA failure boundary");
    }

    // The reverse form reads the counter back. Its GDS offset is never published as a guest address.
    {
        const uint32_t counter = 0x00012345u;
        std::memcpy(compute_gds_backing() + 0x24, &counter, sizeof counter);
        uint32_t destination = 0xCAFEBABEu;
        GpuState reverse;
        reverse.dma_copies.push_back({
            reinterpret_cast<uint64_t>(&destination), 0x24, sizeof(destination),
            3u | (1u << 8) | kDmaDataAddressSource, 100, 0});
        std::vector<ComputeAuthorityBoundary> authority_boundaries;
        set_compute_authority_boundary_observer(
            [&](const ComputeAuthorityBoundary& boundary) {
                authority_boundaries.push_back(boundary);
            });
        execute_ordered_and_present(reverse, W, H, 783, /*publish=*/false);
        set_compute_authority_boundary_observer({});
        CHECK(destination == counter, "GDS-to-memory DMA stores the counter in guest memory");
        CHECK(authority_boundaries.size() == 3 &&
                  authority_boundaries[0].kind == ComputeAuthorityBoundaryKind::SubmitBegin &&
                  authority_boundaries[1].kind == ComputeAuthorityBoundaryKind::Dma &&
                  authority_boundaries[1].range_known &&
                  authority_boundaries[1].address == reinterpret_cast<uint64_t>(&destination) &&
                  authority_boundaries[2].kind == ComputeAuthorityBoundaryKind::SubmitEnd,
              "reverse DMA reports the guest destination only, never the GDS source as a VA");
    }

    {
        DrawItem draw_resource_probe;
        draw_resource_probe.command_order = 321;
        draw_resource_probe.prt = std::make_shared<ShaderResourceTable>();
        ShaderResource atlas_resource;
        atlas_resource.cls = ResourceClass::Texture;
        atlas_resource.binding = 7;
        atlas_resource.gpu_addr = 0x2107e50000ull;
        atlas_resource.size = 12779520;
        draw_resource_probe.prt->resources.push_back(atlas_resource);
        ShaderResource replay_owned = atlas_resource;
        uint8_t replay_bytes[4]{};
        replay_owned.binding = 8;
        replay_owned.host_data = replay_bytes;
        replay_owned.host_data_size = sizeof(replay_bytes);
        draw_resource_probe.prt->resources.push_back(replay_owned);
        const std::vector<ComputeAuthorityBoundary> resource_boundaries =
            compute_authority_draw_resource_boundaries(draw_resource_probe, 88);
        CHECK(resource_boundaries.size() == 2 &&
                  resource_boundaries[0].kind ==
                      ComputeAuthorityBoundaryKind::DrawResource &&
                  resource_boundaries[0].submit_no == 88 &&
                  resource_boundaries[0].command_order == 321 &&
                  resource_boundaries[0].range_known &&
                  resource_boundaries[0].address == atlas_resource.gpu_addr &&
                  resource_boundaries[0].bytes == atlas_resource.size &&
                  resource_boundaries[0].binding == 7 &&
                  resource_boundaries[0].resource_class ==
                      static_cast<uint32_t>(ResourceClass::Texture) &&
                  resource_boundaries[1].kind ==
                      ComputeAuthorityBoundaryKind::DrawResourceEnd &&
                  resource_boundaries[1].draw_realized,
              "draw authority audit emits the exact live atlas resource and ignores replay-owned bytes");
    }

    // Indirect arguments are generated memory, not command-fold inputs. Supply them through an
    // earlier ordered copy and verify that the production path reads the five-dword indexed draw
    // only after that producer, including the instance count.
    {
        alignas(4) uint32_t generated_args[5] = {3, 2, 0, 7, 0};
        alignas(4) uint32_t consumed_args[5] = {};
        uint16_t indirect_indices[3] = {0, 1, 2};
        GpuState ordered = st;
        ordered.index_type = 0;
        ordered.draws.clear();
        ordered.dispatches.clear();
        ordered.dma_copies.clear();
        ordered.ordered_memory_effects.clear();
        GpuState::Draw draw;
        draw.indexed = true;
        draw.index_base = reinterpret_cast<uint64_t>(indirect_indices);
        draw.indirect = true;
        draw.indirect_args_addr = reinterpret_cast<uint64_t>(consumed_args);
        draw.command_order = 200;
        ordered.draws.push_back(draw);
        ordered.dma_copies.push_back({
            reinterpret_cast<uint64_t>(consumed_args),
            reinterpret_cast<uint64_t>(generated_args), sizeof(consumed_args), 0, 100, 0});
        const std::filesystem::path capture_path =
            prosper_test::test_scratch_dir() /
            "prosper_dma_indirect_draw_capture.prgcap";
        std::error_code capture_filesystem_error;
        std::filesystem::remove(capture_path, capture_filesystem_error);
        request_interactive_gpu_capture(capture_path.string());
        std::vector<uint32_t> submitted_indices;
        uint32_t submitted_instances = 0;
        int32_t submitted_vertex_offset = 0;
        uint32_t submitted_raw_count = 0;
        set_submit_renderer([&](const std::vector<DrawItem>& items, uint32_t, uint32_t) {
            if (!items.empty()) {
                submitted_indices = items.front().indices;
                submitted_instances = items.front().instance_count;
                submitted_vertex_offset = items.front().vertex_offset;
                submitted_raw_count = items.front().raw_draw_count;
            }
            return RenderedFrame{};
        });
        execute_ordered_and_present(ordered, W, H, 78, /*publish=*/false);
        set_submit_renderer({});
        CHECK(submitted_indices == std::vector<uint32_t>({0, 1, 2}) && submitted_instances == 2 &&
                  submitted_vertex_offset == 0 && submitted_raw_count == 3,
              "indexed indirect arguments resolve lazily after their ordered producer");
        GpuCaptureFile indirect_capture;
        GpuReplayFrame indirect_replay;
        std::string indirect_capture_error;
        const bool captured = read_gpu_capture(
            capture_path.string(), indirect_capture, indirect_capture_error);
        const bool destination_was_zero = captured && indirect_capture.dma_copies.size() == 1 &&
            indirect_capture.dma_copies[0].destination_blob_index <
                indirect_capture.blobs.size() && [&] {
                    const auto& dma = indirect_capture.dma_copies[0];
                    const auto& blob = indirect_capture.blobs[dma.destination_blob_index];
                    if (dma.destination_blob_offset + sizeof(consumed_args) > blob.bytes.size())
                        return false;
                    return std::all_of(
                        blob.bytes.begin() + static_cast<ptrdiff_t>(dma.destination_blob_offset),
                        blob.bytes.begin() + static_cast<ptrdiff_t>(
                            dma.destination_blob_offset + sizeof(consumed_args)),
                        [](uint8_t value) { return value == 0; });
                }();
        CHECK(
            captured && indirect_capture.draws.size() == 1 &&
                indirect_capture.draws[0].raw_draw_count == 3 &&
                indirect_capture.draws[0].instance_count == 2 &&
                indirect_capture.draws[0].vertex_offset == 0 &&
                indirect_capture.dma_copies.size() == 1 && destination_was_zero &&
                materialize_gpu_replay(indirect_capture, indirect_replay, indirect_capture_error) &&
                indirect_replay.items.size() == 1 && indirect_replay.items[0].raw_draw_count == 3 &&
                indirect_replay.items[0].instance_count == 2 &&
                indirect_replay.items[0].vertex_offset == 0,
            "deferred capture combines exact post-DMA indirect draw fields with pre-submit bytes");
        std::filesystem::remove(capture_path, capture_filesystem_error);
    }

    // #2929: the NON-indexed indirect draw (sceAgcDcbDrawIndirect) resolves from the FOUR-dword
    // argument form — (vertexCount, instanceCount, startVertex, startInstance) — and reaches the
    // backend as a real draw. The indexed path above reads five dwords and requires an index base;
    // running this draw through it produces no draw at all, which is the silent disappearance the
    // missing registration caused in the first place.
    //
    // The start vertex goes to the register the draw names, never into the vertex numbers
    // (tests/gpu/execute/test_indirect_draw.cpp), so the backend draws from vertex 0.
    {
        alignas(4) uint32_t nonindexed_args[4] = {3, 2, 9, 0};
        GpuState nonindexed = st;
        nonindexed.draws.clear();
        nonindexed.dispatches.clear();
        nonindexed.dma_copies.clear();
        nonindexed.ordered_memory_effects.clear();
        GpuState::Draw draw;
        draw.indexed = false;
        draw.indirect = true;
        draw.indirect_args_addr = reinterpret_cast<uint64_t>(nonindexed_args);
        draw.command_order = 300;
        nonindexed.draws.push_back(draw);
        bool submitted = false;
        uint32_t submitted_raw_count = 0;
        uint32_t submitted_instances = 0;
        int32_t submitted_vertex_offset = 0;
        bool submitted_indexed = true;
        set_submit_renderer([&](const std::vector<DrawItem>& items, uint32_t, uint32_t) {
            if (!items.empty()) {
                submitted = true;
                submitted_raw_count = items.front().raw_draw_count;
                submitted_instances = items.front().instance_count;
                submitted_vertex_offset = items.front().vertex_offset;
                submitted_indexed = items.front().raw_indexed;
            }
            return RenderedFrame{};
        });
        execute_ordered_and_present(nonindexed, W, H, 79, /*publish=*/false);
        set_submit_renderer({});
        CHECK(submitted && submitted_raw_count == 3 && submitted_instances == 2 &&
                  submitted_vertex_offset == 0 && !submitted_indexed,
              "#2929: non-indexed indirect arguments resolve to a real non-indexed draw");
    }

    // A parser stall makes later indirect packets depend on every producer in the preceding epoch.
    // Valid stale argument bytes must never leak through when that producer failed: doing so can
    // turn last frame's plausible counts into a real backend draw.
    for (bool failed_dma : {false, true}) {
        alignas(4) uint32_t stale_args[5] = {3, 1, 0, 0, 0};
        uint16_t stale_indices[3] = {0, 1, 2};
        GpuState dependent = st;
        dependent.index_type = 0;
        dependent.draws.clear();
        dependent.dispatches.clear();
        dependent.dma_copies.clear();
        dependent.parser_stalls.clear();
        dependent.ordered_memory_effects.clear();
        if (failed_dma) {
            dependent.dma_copies.push_back({reinterpret_cast<uint64_t>(stale_args),
                                            0xdead00000000ull, sizeof(uint32_t), 0, 50, 0});
        } else {
            GpuState::Dispatch failed_dispatch;
            failed_dispatch.threads_x = failed_dispatch.threads_y =
                failed_dispatch.threads_z = 1;
            failed_dispatch.command_order = 50;
            dependent.dispatches.push_back(failed_dispatch);
        }
        dependent.parser_stalls.push_back({100});
        dependent.parser_stalls.push_back({110});
        GpuState::Draw dependent_draw;
        dependent_draw.indexed = true;
        dependent_draw.index_base = reinterpret_cast<uint64_t>(stale_indices);
        dependent_draw.indirect = true;
        dependent_draw.indirect_args_addr = reinterpret_cast<uint64_t>(stale_args);
        dependent_draw.command_order = 150;
        dependent.draws.push_back(dependent_draw);
        uint32_t backend_draws = 0;
        set_submit_renderer([&](const std::vector<DrawItem>& items, uint32_t, uint32_t) {
            backend_draws += static_cast<uint32_t>(items.size());
            return RenderedFrame{};
        });
        set_submit_compute([](const std::vector<ComputeItem>&) { return true; });
        execute_ordered_and_present(dependent, W, H, failed_dma ? 80 : 79,
                                    /*publish=*/false);
        set_submit_renderer({});
        set_submit_compute({});
        CHECK(backend_draws == 0,
              failed_dma
                  ? "failed DMA producer poisons the stalled indirect consumer"
                  : "failed compute realization poisons the stalled indirect consumer");
    }

    // Compute-only submissions bypass presentation. Their capture must remain deferred even without
    // DMA so finish receives the exact realized/executed compute rather than eagerly materializing
    // the intentionally empty pre-execution lists as an unrealized operation.
    {
        auto create_shader = prosper::Hle::lookup("f3dg2CSgRKY");
        ShaderReg compute_registers[2] = {
            {P::COMPUTE_PGM_LO, 0}, {P::COMPUTE_PGM_HI, 0},
        };
        AgcShaderHeader compute_header{};
        compute_header.file_header = 0x34333231u;
        compute_header.version = 0x18;
        compute_header.sh_registers = compute_registers;
        compute_header.shader_size = sizeof(kNoopCs);
        compute_header.type = 0;
        compute_header.num_sh_registers = 2;
        void* registered_shader = nullptr;
        CHECK(create_shader &&
                  create_shader(reinterpret_cast<uint64_t>(&registered_shader),
                                reinterpret_cast<uint64_t>(&compute_header),
                                reinterpret_cast<uint64_t>(kNoopCs), 0, 0, 0) == 0 &&
                  registered_shader == &compute_header,
              "register a descriptor-free compute shader for non-render capture");
        GpuState nonrender;
        nonrender.sh[P::COMPUTE_PGM_LO] = compute_registers[0].value;
        nonrender.sh[P::COMPUTE_PGM_HI] = compute_registers[1].value;

        // A zero direct dimension is a hardware no-op. Keep it out of resource realization,
        // ordered execution, and the semantic operation plan; otherwise an unreachable shader gap
        // is counted as a failed dispatch and can poison a later indirect consumer epoch. Mutating
        // the same X dimension to one must cross all three boundaries and execute normally.
        GpuState zero_direct = nonrender;
        GpuState::Dispatch zero_dispatch;
        zero_dispatch.threads_x = 0;
        zero_dispatch.threads_y = zero_dispatch.threads_z = 1;
        zero_dispatch.command_order = 13;
        zero_direct.dispatches.push_back(zero_dispatch);
        std::vector<OperationRealizationFailure> zero_failures;
        const std::vector<ComputeItem> zero_items =
            realize_compute_dispatches(zero_direct, 1440, &zero_failures);
        const std::vector<SubmitOperation> zero_operations =
            plan_submit_operations(zero_direct);
        uint32_t zero_backend_calls = 0;
        set_submit_compute([&](const std::vector<ComputeItem>& items) {
            zero_backend_calls += static_cast<uint32_t>(items.size());
            return !items.empty();
        });
        const bool zero_executed = execute_nonrender_submit_work(zero_direct, 1440);
        set_submit_compute({});
        CHECK(zero_items.empty() && zero_failures.empty() && zero_operations.empty() &&
                  !zero_executed && zero_backend_calls == 0,
              "zero direct compute dimension is an unplanned hardware no-op");

        GpuState one_direct = zero_direct;
        one_direct.dispatches[0].threads_x = 1;
        std::vector<OperationRealizationFailure> one_failures;
        const std::vector<ComputeItem> one_items =
            realize_compute_dispatches(one_direct, 1440, &one_failures);
        const std::vector<SubmitOperation> one_operations =
            plan_submit_operations(one_direct);
        uint32_t one_backend_calls = 0;
        set_submit_compute([&](const std::vector<ComputeItem>& items) {
            one_backend_calls += static_cast<uint32_t>(items.size());
            return !items.empty();
        });
        const bool one_executed = execute_nonrender_submit_work(one_direct, 1440);
        set_submit_compute({});
        CHECK(one_items.size() == 1 && one_failures.empty() &&
                  one_operations.size() == 1 && one_executed && one_backend_calls == 1,
              "nonzero mutation reaches direct compute realization, planning, and execution");

        // Indirect dimensions become known only at their ordered position. A zero indirect packet
        // must be a neutral no-op rather than a failed producer epoch; after the parser stall, the
        // following valid indirect consumer still executes.
        alignas(4) uint32_t zero_indirect_args[3] = {0, 1, 1};
        alignas(4) uint32_t one_indirect_args[3] = {1, 1, 1};
        GpuState indirect_noop_then_work = nonrender;
        GpuState::Dispatch indirect_zero;
        indirect_zero.indirect = true;
        indirect_zero.indirect_args_addr =
            reinterpret_cast<uint64_t>(zero_indirect_args);
        indirect_zero.command_order = 10;
        GpuState::Dispatch indirect_one = indirect_zero;
        indirect_one.indirect_args_addr =
            reinterpret_cast<uint64_t>(one_indirect_args);
        indirect_one.command_order = 30;
        indirect_noop_then_work.dispatches = {indirect_zero, indirect_one};
        indirect_noop_then_work.parser_stalls.push_back({20});
        uint32_t indirect_backend_calls = 0;
        set_submit_compute([&](const std::vector<ComputeItem>& items) {
            indirect_backend_calls += static_cast<uint32_t>(items.size());
            return !items.empty();
        });
        const bool indirect_after_noop_executed =
            execute_nonrender_submit_work(indirect_noop_then_work, 1440);
        set_submit_compute({});
        CHECK(indirect_after_noop_executed && indirect_backend_calls == 1,
              "zero indirect dispatch does not poison the following producer epoch");

        // Classification precedes backend selection. With no compute callback, the zero packet is
        // still neutral; mutating the same runtime argument to one makes the missing backend an
        // unknown compute boundary.
        GpuState backendless_indirect = indirect_noop_then_work;
        backendless_indirect.dispatches.resize(1);
        backendless_indirect.parser_stalls.clear();
        std::vector<ComputeAuthorityBoundary> backendless_boundaries;
        set_submit_compute({});
        set_submit_renderer([](const std::vector<DrawItem>&, uint32_t, uint32_t) {
            return RenderedFrame{};
        });
        set_compute_authority_boundary_observer(
            [&](const ComputeAuthorityBoundary& boundary) {
                backendless_boundaries.push_back(boundary);
            });
        const bool backendless_zero_executed =
            execute_ordered_and_present(
                backendless_indirect, W, H, 1440, /*publish=*/false);
        const bool backendless_zero_unknown = std::any_of(
            backendless_boundaries.begin(), backendless_boundaries.end(),
            [](const ComputeAuthorityBoundary& boundary) {
                return boundary.kind == ComputeAuthorityBoundaryKind::Compute;
            });
        const bool backendless_zero_argument_read =
            backendless_boundaries.size() == 3 &&
            backendless_boundaries[1].kind ==
                ComputeAuthorityBoundaryKind::IndirectArgumentRead &&
            backendless_boundaries[1].range_known &&
            backendless_boundaries[1].address ==
                reinterpret_cast<uint64_t>(zero_indirect_args) &&
            backendless_boundaries[1].bytes == sizeof(zero_indirect_args) &&
            backendless_boundaries[1].command_order == indirect_zero.command_order;
        zero_indirect_args[0] = 1;
        backendless_boundaries.clear();
        const bool backendless_one_executed =
            execute_ordered_and_present(
                backendless_indirect, W, H, 1440, /*publish=*/false);
        const bool backendless_one_unknown = std::any_of(
            backendless_boundaries.begin(), backendless_boundaries.end(),
            [](const ComputeAuthorityBoundary& boundary) {
                return boundary.kind == ComputeAuthorityBoundaryKind::Compute;
            });
        const bool backendless_one_argument_read =
            backendless_boundaries.size() == 4 &&
            backendless_boundaries[1].kind ==
                ComputeAuthorityBoundaryKind::IndirectArgumentRead &&
            backendless_boundaries[1].range_known &&
            backendless_boundaries[1].address ==
                reinterpret_cast<uint64_t>(zero_indirect_args) &&
            backendless_boundaries[1].bytes == sizeof(zero_indirect_args) &&
            backendless_boundaries[2].kind == ComputeAuthorityBoundaryKind::Compute;

        // The boundary must precede the actual CPU memcpy, not merely precede the later
        // classification event. Turn a no-op into a ready dispatch inside the observer; with no
        // backend, only the newly read value can produce the unknown Compute boundary.
        zero_indirect_args[0] = 0;
        backendless_boundaries.clear();
        bool argument_observer_changed_bytes = false;
        set_compute_authority_boundary_observer(
            [&](const ComputeAuthorityBoundary& boundary) {
                backendless_boundaries.push_back(boundary);
                if (boundary.kind == ComputeAuthorityBoundaryKind::IndirectArgumentRead &&
                    boundary.address == reinterpret_cast<uint64_t>(zero_indirect_args) &&
                    boundary.bytes == sizeof(zero_indirect_args)) {
                    zero_indirect_args[0] = 1;
                    argument_observer_changed_bytes = true;
                }
            });
        const bool observer_mutation_executed =
            execute_ordered_and_present(
                backendless_indirect, W, H, 1440, /*publish=*/false);
        const bool observer_mutation_changed_resolution =
            backendless_boundaries.size() == 4 &&
            backendless_boundaries[1].kind ==
                ComputeAuthorityBoundaryKind::IndirectArgumentRead &&
            backendless_boundaries[2].kind == ComputeAuthorityBoundaryKind::Compute;
        set_compute_authority_boundary_observer({});
        set_submit_renderer({});
        zero_indirect_args[0] = 0;
        CHECK(!backendless_zero_executed && !backendless_zero_unknown &&
                  backendless_zero_argument_read &&
                  !backendless_one_executed && backendless_one_unknown &&
                  backendless_one_argument_read && !observer_mutation_executed &&
                  argument_observer_changed_bytes && observer_mutation_changed_resolution,
              "indirect CPU argument read precedes the actual memcpy and backend classification");

        // #3891 skipped-dispatches: each documented exclusion, with the positive control that
        // shows the same submit IS counted once the excluded condition is removed.
        {
            namespace perf = prosper::diagnostics::perf;
            const auto skips = [] {
                return perf::ledger()
                    .counters[static_cast<size_t>(perf::Counter::SkippedDispatches)].load();
            };
            const auto reason = [](perf::DispatchSkip r) {
                return perf::ledger().dispatch_skips[static_cast<size_t>(r)].load();
            };
            // The producer: buffer_store_dword v0, off, s[0:3], 0 into the arguments the second
            // dispatch launches with. (kNoopCs writes nothing, so losing it strands nobody.)
            alignas(256) static const uint32_t kStoreCs[] = {0x7E000281u, 0xE0702000u, 0x80000000u,
                                                             0xBF810000u};
            GpuState storing = nonrender;
            ShaderReg store_registers[2] = {{P::COMPUTE_PGM_LO, 0}, {P::COMPUTE_PGM_HI, 0}};
            AgcShaderHeader store_header = compute_header;
            store_header.sh_registers = store_registers;
            store_header.shader_size = sizeof(kStoreCs);
            void* store_shader = nullptr;
            CHECK(create_shader(reinterpret_cast<uint64_t>(&store_shader),
                                reinterpret_cast<uint64_t>(&store_header),
                                reinterpret_cast<uint64_t>(kStoreCs), 0, 0, 0) == 0,
                  "#3891: register the producer");
            storing.sh[P::COMPUTE_PGM_LO] = store_registers[0].value;
            storing.sh[P::COMPUTE_PGM_HI] = store_registers[1].value;
            storing.sh[P::COMPUTE_PGM_RSRC2] = 4u << P::COMPUTE_PGM_RSRC2_USER_SGPR_SHIFT;
            const uint64_t stored = reinterpret_cast<uint64_t>(one_indirect_args);
            storing.sh[P::COMPUTE_USER_DATA_0 + 0] = static_cast<uint32_t>(stored);
            storing.sh[P::COMPUTE_USER_DATA_0 + 1] = static_cast<uint32_t>(stored >> 32u);
            storing.sh[P::COMPUTE_USER_DATA_0 + 2] = sizeof(one_indirect_args);
            storing.sh[P::COMPUTE_USER_DATA_0 + 3] = 0x20014FACu;
            // (1) No compute backend. A DMA copy keeps execute_nonrender_submit_work on the
            // ordered path; an unreadable indirect dispatch is followed by a dependent one.
            uint8_t dma_source = 0x5a, dma_target = 0;
            GpuState stranded = storing;
            stranded.dispatches.clear();
            stranded.dma_copies.push_back({
                (uint64_t)(uintptr_t)&dma_target, (uint64_t)(uintptr_t)&dma_source, 1, 0, 5, 0});
            GpuState::Dispatch unreadable;
            unreadable.indirect = true;
            unreadable.indirect_args_addr = 0xdead00000000ull;
            unreadable.command_order = 20;
            GpuState::Dispatch dependent = indirect_one;
            dependent.command_order = 30;
            stranded.dispatches = {unreadable, dependent};
            set_submit_compute({});
            uint64_t before = skips();
            (void)execute_nonrender_submit_work(stranded, 1451);
            CHECK(skips() == before,
                  "#3891: with no compute backend, indirect dispatches are not skipped-dispatches");
            set_submit_compute([](const std::vector<ComputeItem>& items) { return !items.empty(); });
            before = skips();
            uint64_t args_before = reason(perf::DispatchSkip::IndirectArguments);
            uint64_t deps_before = reason(perf::DispatchSkip::IndirectDependencies);
            (void)execute_nonrender_submit_work(stranded, 1452);
            set_submit_compute({});
            CHECK(skips() - before == 2 &&
                      reason(perf::DispatchSkip::IndirectArguments) - args_before == 1 &&
                      reason(perf::DispatchSkip::IndirectDependencies) - deps_before == 1,
                  "#3891: ...with a backend, the same submit counts indirect-arguments and the "
                  "dependent indirect-dependencies");

            // (2) A deliberate decline (what PROSPER_COMPUTE_SKIP_PROGRAM's selector does inside
            // the live backend) and the indirect dispatch whose producer epoch it broke.
            GpuState declined = storing;
            declined.dispatches = one_direct.dispatches;
            GpuState::Dispatch stranded_after = indirect_one;
            stranded_after.command_order = 40;
            declined.dispatches.push_back(stranded_after);
            set_submit_compute([](const std::vector<ComputeItem>&) {
                perf::note_deliberate_dispatch_decline();
                return false;
            });
            before = skips();
            (void)execute_nonrender_submit_work(declined, 1453);
            CHECK(skips() == before,
                  "#3891: a deliberate backend decline, and the indirect dispatch it strands, are "
                  "not skipped-dispatches");
            set_submit_compute([](const std::vector<ComputeItem>&) { return false; });
            before = skips();
            const uint64_t declined_before = reason(perf::DispatchSkip::BackendDeclined);
            deps_before = reason(perf::DispatchSkip::IndirectDependencies);
            (void)execute_nonrender_submit_work(declined, 1454);
            set_submit_compute({});
            CHECK(skips() - before == 2 &&
                      reason(perf::DispatchSkip::BackendDeclined) - declined_before == 1 &&
                      reason(perf::DispatchSkip::IndirectDependencies) - deps_before == 1,
                  "#3891: ...a genuine refusal counts backend-declined and the stranded dispatch");
        }

        // The production capture below sees the same indirect argument address twice: first as a
        // zero-workgroup no-op, then after the ordered WRITE_DATA mutates X to one. This is the
        // capture mutation arm for the no-op classifier itself.
        GpuState::Dispatch captured_zero_dispatch = indirect_zero;
        captured_zero_dispatch.command_order = 16;
        nonrender.dispatches.push_back(captured_zero_dispatch);
        GpuState::Dispatch direct_dispatch;
        direct_dispatch.threads_x = direct_dispatch.threads_y = direct_dispatch.threads_z = 1;
        direct_dispatch.command_order = 17;
        nonrender.dispatches.push_back(direct_dispatch);
        GpuState::Dispatch captured_one_dispatch = captured_zero_dispatch;
        captured_one_dispatch.command_order = 19;
        nonrender.dispatches.push_back(captured_one_dispatch);
        GpuState::Dispatch unresolved_dispatch;
        unresolved_dispatch.indirect = true;
        unresolved_dispatch.indirect_args_addr = 0xdead00000000ull;
        unresolved_dispatch.command_order = 20;
        nonrender.dispatches.push_back(unresolved_dispatch);
        const uint32_t authority_effect_value = 1;
        Pm4Command authority_effect;
        authority_effect.kind = Pm4Command::Kind::WriteData;
        authority_effect.wd_addr = reinterpret_cast<uint64_t>(zero_indirect_args);
        authority_effect.wd_declared_num = 1;
        authority_effect.wd_num = 1;
        authority_effect.wd_data = &authority_effect_value;
        authority_effect.wd_valid = true;
        nonrender.ordered_memory_effects.emplace_back(authority_effect, 18);
        const std::filesystem::path path =
            prosper_test::test_scratch_dir() / "prosper_nonrender_submit_capture.prgcap";
        std::error_code filesystem_error;
        std::filesystem::remove(path, filesystem_error);
#ifdef _WIN32
        _putenv_s("PROSPER_GPU_CAPTURE", path.string().c_str());
        _putenv_s("PROSPER_GPU_CAPTURE_METADATA_ONLY", "1");
#else
        setenv("PROSPER_GPU_CAPTURE", path.string().c_str(), 1);
        setenv("PROSPER_GPU_CAPTURE_METADATA_ONLY", "1", 1);
#endif
        uint32_t compute_calls = 0;
        std::vector<ComputeAuthorityBoundary> nonrender_authority_boundaries;
        set_compute_authority_boundary_observer(
            [&](const ComputeAuthorityBoundary& boundary) {
                nonrender_authority_boundaries.push_back(boundary);
            });
        set_submit_compute([&](const std::vector<ComputeItem>& items) {
            compute_calls += static_cast<uint32_t>(items.size());
            return !items.empty();
        });
        const bool executed = execute_nonrender_submit_work(nonrender, 1441);
        set_submit_compute({});
        set_compute_authority_boundary_observer({});
#ifdef _WIN32
        _putenv_s("PROSPER_GPU_CAPTURE", "");
        _putenv_s("PROSPER_GPU_CAPTURE_METADATA_ONLY", "");
#else
        unsetenv("PROSPER_GPU_CAPTURE");
        unsetenv("PROSPER_GPU_CAPTURE_METADATA_ONLY");
#endif
        GpuCaptureFile captured;
        std::string capture_error;
        const bool captured_read = read_gpu_capture(path.string(), captured, capture_error);
        const GpuCapturedOperationFailure* unresolved_failure = captured.failure_diagnostics.empty()
            ? nullptr : &captured.failure_diagnostics.front();
        const GpuCapturedStageDiagnostic* unresolved_stage = unresolved_failure &&
            unresolved_failure->stages.size() == 1
                ? &unresolved_failure->stages.front() : nullptr;
        CHECK(executed && compute_calls == 2 && captured_read &&
                  captured.metadata.submit_index == 1441 && captured.computes.size() == 2 &&
                  captured.computes[0].code_addr == reinterpret_cast<uint64_t>(kNoopCs) &&
                  captured.computes[1].code_addr == reinterpret_cast<uint64_t>(kNoopCs) &&
                  captured.operations.size() == 3 && captured.operations[0].realized &&
                  captured.operations[0].kind == SubmitOperationKind::Dispatch &&
                  captured.operations[0].source_index == 1 &&
                  captured.operations[0].command_order == direct_dispatch.command_order &&
                  captured.operations[1].realized &&
                  captured.operations[1].kind == SubmitOperationKind::Dispatch &&
                  captured.operations[1].source_index == 2 &&
                  captured.operations[1].command_order == captured_one_dispatch.command_order &&
                  !captured.operations[2].realized &&
                  captured.operations[2].kind == SubmitOperationKind::Dispatch &&
                  captured.operations[2].source_index == 3 &&
                  captured.operations[2].command_order == unresolved_dispatch.command_order &&
                  captured.failure_diagnostics.size() == 1 && unresolved_failure &&
                  unresolved_failure->kind == SubmitOperationKind::Dispatch &&
                  unresolved_failure->source_index == 3 &&
                  unresolved_failure->command_order == unresolved_dispatch.command_order &&
                  // #2481: an unresolvable indirect ARGUMENT address is now named, not collapsed
                  // into the catch-all. GTA V's later compute phase is 67 root failures of this
                  // family cascading into 128 dependency failures, and every one of them read as
                  // "unknown" until these three sites were separated.
                  unresolved_failure->reason ==
                      RealizationFailureReason::IndirectArguments &&
                  unresolved_failure->compute_launch.groups_x == 0 &&
                  unresolved_failure->compute_launch.groups_y == 0 &&
                  unresolved_failure->compute_launch.groups_z == 0 &&
                  unresolved_stage && !unresolved_stage->recompiled &&
                  unresolved_stage->stage == ShaderProgramStage::Compute &&
                  unresolved_stage->program_addr == reinterpret_cast<uint64_t>(kNoopCs) &&
                  unresolved_stage->raw_shader_index <
                      captured.raw_shader_versions.size() &&
                  captured.raw_shader_versions[unresolved_stage->raw_shader_index].words ==
                      std::vector<uint32_t>(std::begin(kNoopCs), std::end(kNoopCs)) &&
                  !captured.expected_output_valid,
              "ordered capture omits an indirect no-op and retains its nonzero mutation");
        CHECK(nonrender_authority_boundaries.size() == 7 &&
                  nonrender_authority_boundaries[0].kind ==
                      ComputeAuthorityBoundaryKind::SubmitBegin &&
                  nonrender_authority_boundaries[0].submit_no == 1441 &&
                  nonrender_authority_boundaries[1].kind ==
                      ComputeAuthorityBoundaryKind::IndirectArgumentRead &&
                  nonrender_authority_boundaries[1].range_known &&
                  nonrender_authority_boundaries[1].address ==
                      reinterpret_cast<uint64_t>(zero_indirect_args) &&
                  nonrender_authority_boundaries[1].bytes == sizeof(zero_indirect_args) &&
                  nonrender_authority_boundaries[1].command_order ==
                      captured_zero_dispatch.command_order &&
                  nonrender_authority_boundaries[2].kind ==
                      ComputeAuthorityBoundaryKind::OrderedMemoryEffect &&
                  nonrender_authority_boundaries[2].range_known &&
                  nonrender_authority_boundaries[2].address ==
                      reinterpret_cast<uint64_t>(zero_indirect_args) &&
                  nonrender_authority_boundaries[2].bytes == sizeof(uint32_t) &&
                  nonrender_authority_boundaries[2].command_order == 18 &&
                  zero_indirect_args[0] == authority_effect_value &&
                  nonrender_authority_boundaries[3].kind ==
                      ComputeAuthorityBoundaryKind::IndirectArgumentRead &&
                  nonrender_authority_boundaries[3].address ==
                      reinterpret_cast<uint64_t>(zero_indirect_args) &&
                  nonrender_authority_boundaries[3].command_order ==
                      captured_one_dispatch.command_order &&
                  nonrender_authority_boundaries[4].kind ==
                      ComputeAuthorityBoundaryKind::Compute &&
                  !nonrender_authority_boundaries[4].range_known &&
                  nonrender_authority_boundaries[4].command_order ==
                      unresolved_dispatch.command_order &&
                  nonrender_authority_boundaries[5].kind ==
                      ComputeAuthorityBoundaryKind::Capture &&
                  nonrender_authority_boundaries[6].kind ==
                      ComputeAuthorityBoundaryKind::SubmitEnd,
              "ordered authority records actual indirect CPU reads, then fail-closes unreadable args");
        zero_indirect_args[0] = 0;
        std::filesystem::remove(path, filesystem_error);

        // Exact capture has no operation to replay for a zero-workgroup indirect packet. Exercise
        // the empty-exact-plan seam so capture does not synthesize an Unknown shader failure merely
        // because no ComputeItem was produced.
        GpuState captured_indirect_noop = indirect_noop_then_work;
        captured_indirect_noop.dispatches.clear();
        captured_indirect_noop.parser_stalls.clear();
        captured_indirect_noop.dispatches.push_back(indirect_zero);

        auto captured_noop_pending = std::make_unique<PendingGpuCapture>();
        captured_noop_pending->materialized = false;
        captured_noop_pending->path = path.string();
        captured_noop_pending->capture.metadata.submit_index = 1442;
        const std::vector<SubmitOperation> captured_noop_operations;
        const std::vector<OperationRealizationFailure> captured_noop_failures;
        const std::vector<DrawItem> captured_noop_draws;
        const std::vector<ComputeItem> captured_noop_computes;
        const bool captured_noop_written = finish_requested_gpu_capture(
            std::move(captured_noop_pending), {}, capture_error,
            &captured_noop_draws, &captured_noop_computes,
            &captured_noop_operations, &captured_indirect_noop,
            &captured_noop_failures);
        GpuCaptureFile captured_noop;
        const bool captured_noop_read = captured_noop_written &&
            read_gpu_capture(path.string(), captured_noop, capture_error);
        CHECK(captured_noop_read && captured_noop.operations.empty() &&
                  captured_noop.computes.empty() &&
                  captured_noop.failure_diagnostics.empty(),
              "exact capture omits an indirect zero-workgroup hardware no-op");
        std::filesystem::remove(path, filesystem_error);

        // Mutating that exact plan to retain the same dispatch must synthesize the missing failure;
        // this guards the empty-plan distinction rather than only asserting an already-empty input.
        auto captured_matching_pending = std::make_unique<PendingGpuCapture>();
        captured_matching_pending->materialized = false;
        captured_matching_pending->path = path.string();
        captured_matching_pending->capture.metadata.submit_index = 1442;
        const std::vector<SubmitOperation> captured_matching_operations = {
            {SubmitOperationKind::Dispatch, 0, indirect_zero.command_order},
        };
        const bool captured_matching_written = finish_requested_gpu_capture(
            std::move(captured_matching_pending), {}, capture_error,
            &captured_noop_draws, &captured_noop_computes,
            &captured_matching_operations, &captured_indirect_noop,
            &captured_noop_failures);
        GpuCaptureFile captured_matching;
        const bool captured_matching_read = captured_matching_written &&
            read_gpu_capture(path.string(), captured_matching, capture_error);
        CHECK(captured_matching_read && captured_matching.operations.size() == 1 &&
                  !captured_matching.operations[0].realized &&
                  captured_matching.failure_diagnostics.size() == 1 &&
                  captured_matching.failure_diagnostics[0].reason ==
                      RealizationFailureReason::Unknown &&
                  captured_matching.failure_diagnostics[0].source_index == 0 &&
                  captured_matching.failure_diagnostics[0].command_order ==
                      indirect_zero.command_order,
              "retaining the matching operation synthesizes its missing exact failure");
        std::filesystem::remove(path, filesystem_error);

        // A partial exact trace can identify an operation whose source index happens to exist in
        // the semantic state but whose command order does not. Never attach that other dispatch's
        // program or resources to the exact failure.
        constexpr uint64_t kMismatchedOrder = 20;
        auto mismatched_pending = std::make_unique<PendingGpuCapture>();
        mismatched_pending->materialized = false;
        mismatched_pending->path = path.string();
        mismatched_pending->capture.metadata.submit_index = 1442;
        const std::vector<SubmitOperation> mismatched_operations = {
            {SubmitOperationKind::Dispatch, 1, kMismatchedOrder},
        };
        const std::vector<OperationRealizationFailure> mismatched_failures = {
            {SubmitOperationKind::Dispatch, 1, kMismatchedOrder,
             RealizationFailureReason::Unknown},
        };
        const std::vector<DrawItem> no_draws;
        const std::vector<ComputeItem> no_computes;
        const bool mismatched_written = finish_requested_gpu_capture(
            std::move(mismatched_pending), {}, capture_error, &no_draws, &no_computes,
            &mismatched_operations, &nonrender, &mismatched_failures);
        GpuCaptureFile mismatched_capture;
        const bool mismatched_read = mismatched_written &&
            read_gpu_capture(path.string(), mismatched_capture, capture_error);
        CHECK(mismatched_read && mismatched_capture.operations.size() == 1 &&
                  mismatched_capture.operations[0].source_index == 1 &&
                  mismatched_capture.operations[0].command_order == kMismatchedOrder &&
                  !mismatched_capture.operations[0].realized &&
                  mismatched_capture.failure_diagnostics.size() == 1 &&
                  mismatched_capture.failure_diagnostics[0].source_index == 1 &&
                  mismatched_capture.failure_diagnostics[0].command_order == kMismatchedOrder &&
                  mismatched_capture.failure_diagnostics[0].stages.empty(),
              "semantic stage enrichment requires exact dispatch command-order identity");
        std::filesystem::remove(path, filesystem_error);

        // Vulkan guarantees only 65,535 workgroups per axis, but real devices may advertise more
        // (RADV exposes UINT32_MAX in X). Astro Bot emits indirect 1D dispatches above the portable
        // minimum during world-map loading, after already using a 131,072-group direct dispatch.
        // Resolution is device-independent: retain the guest count here and let the Vulkan backend
        // compare it with the selected physical device's actual maxComputeWorkGroupCount.
        alignas(4) uint32_t large_indirect_args[3] = {80266, 1, 1};
        GpuState indirect = nonrender;
        indirect.dispatches.clear();
        GpuState::Dispatch indirect_dispatch;
        indirect_dispatch.indirect = true;
        indirect_dispatch.indirect_args_addr =
            reinterpret_cast<uint64_t>(large_indirect_args);
        indirect_dispatch.command_order = 18;
        indirect.dispatches.push_back(indirect_dispatch);
        ComputeLaunchDimensions resolved_large{};
        bool resolved_large_was_indirect = false;
        compute_calls = 0;
        set_submit_compute([&](const std::vector<ComputeItem>& items) {
            compute_calls += static_cast<uint32_t>(items.size());
            if (!items.empty()) {
                resolved_large = items.front().launch;
                resolved_large_was_indirect = items.front().indirect_dispatch;
            }
            return !items.empty();
        });
        const bool indirect_executed = execute_nonrender_submit_work(indirect, 1442);
        set_submit_compute({});
        CHECK(indirect_executed && compute_calls == 1 && resolved_large_was_indirect &&
                  resolved_large.groups_x == large_indirect_args[0] &&
                  resolved_large.groups_y == 1 && resolved_large.groups_z == 1,
              "indirect dispatch retains workgroup counts above Vulkan's portable minimum");

        // Direct compute packets also need ordered realization. The first backend call stands in for
        // a producer that updates guest-visible shader/resource bytes; the later direct dispatch must
        // be realized only after that producer completes. Eager whole-submit realization would reject
        // kOrderedLateCs while it still contains an unsupported zero word and invoke the backend once.
        ShaderReg late_registers[2] = {
            {P::COMPUTE_PGM_LO, 0}, {P::COMPUTE_PGM_HI, 0},
        };
        AgcShaderHeader late_header{};
        late_header.file_header = 0x34333231u;
        late_header.version = 0x18;
        late_header.sh_registers = late_registers;
        late_header.shader_size = sizeof(kOrderedLateCs);
        late_header.type = 0;
        late_header.num_sh_registers = 2;
        registered_shader = nullptr;
        kOrderedLateCs[0] = 0u;
        CHECK(create_shader &&
                  create_shader(reinterpret_cast<uint64_t>(&registered_shader),
                                reinterpret_cast<uint64_t>(&late_header),
                                reinterpret_cast<uint64_t>(kOrderedLateCs), 0, 0, 0) == 0 &&
                  registered_shader == &late_header,
              "register a mutable late compute consumer for ordered realization");
        GpuState direct_ordered;
        auto first_state = std::make_shared<GpuState>();
        first_state->sh[P::COMPUTE_PGM_LO] = compute_registers[0].value;
        first_state->sh[P::COMPUTE_PGM_HI] = compute_registers[1].value;
        auto late_state = std::make_shared<GpuState>();
        late_state->sh[P::COMPUTE_PGM_LO] = late_registers[0].value;
        late_state->sh[P::COMPUTE_PGM_HI] = late_registers[1].value;
        GpuState::Dispatch first_direct;
        first_direct.threads_x = first_direct.threads_y = first_direct.threads_z = 1;
        first_direct.command_order = 10;
        first_direct.state = first_state;
        GpuState::Dispatch late_direct = first_direct;
        late_direct.command_order = 20;
        late_direct.state = late_state;
        direct_ordered.dispatches = {first_direct, late_direct};
        uint32_t ordered_compute_calls = 0;
        bool late_consumer_executed = false;
        bool ordered_calls_were_direct = true;
        set_submit_compute([&](const std::vector<ComputeItem>& items) {
            if (items.empty()) return false;
            ++ordered_compute_calls;
            ordered_calls_were_direct &= !items.front().indirect_dispatch;
            if (items.front().code_addr == reinterpret_cast<uint64_t>(kNoopCs)) {
                kOrderedLateCs[0] = 0xBF810000u;
            } else if (items.front().code_addr ==
                       reinterpret_cast<uint64_t>(kOrderedLateCs)) {
                late_consumer_executed = true;
            }
            return true;
        });
        execute_ordered_and_present(direct_ordered, W, H, 1443, /*publish=*/false);
        set_submit_compute({});
        CHECK(ordered_compute_calls == 2 && late_consumer_executed &&
                  ordered_calls_were_direct,
              "direct compute consumer is realized after its in-submit producer completes");
        kOrderedLateCs[0] = 0u;
    }

    // Lazy realization can drop a semantic draw only after earlier spans have already executed.
    // Finality follows actual ordered execution: a successful terminal span finalizes directly;
    // an earlier flushed span needs an empty terminal callback after the refused trailing draw.
    for (bool failed_first : {false, true}) {
        uint8_t source = 0x7A, target = 0;
        GpuState ordered = st;
        ordered.draws.clear();
        ordered.dma_copies.clear();
        GpuState::Draw good{3};
        GpuState::Draw bad{0};
        if (failed_first) {
            bad.command_order = 100;
            good.command_order = 300;
            ordered.draws = {bad, good};
        } else {
            good.command_order = 100;
            bad.command_order = 300;
            ordered.draws = {good, bad};
        }
        // #4439: the copy lands inside the span's colour target, so the span before it must be
        // published -- the requirement the terminal callback has to preserve.
        alignas(256) static uint8_t rendered[16u * 8u * 4u] = {};
        const uint64_t rt = (uint64_t)(uintptr_t)rendered;
        ordered.cx[P::CB_COLOR0_BASE] = uint32_t(rt >> 8u);
        ordered.cx[P::CB_COLOR0_BASE_EXT] = uint32_t(rt >> 40u);
        ordered.cx[P::CB_COLOR0_INFO] = 0xau << P::CB_COLOR0_INFO_FORMAT_SHIFT;
        ordered.cx[P::CB_COLOR0_ATTRIB2] = (15u << P::CB_COLOR0_ATTRIB2_MIP0_WIDTH_SHIFT) | 7u;
        ordered.cx[P::CB_COLOR0_ATTRIB3] = 1u << P::CB_COLOR0_ATTRIB3_RESOURCE_TYPE_SHIFT;
        ordered.dma_copies.push_back({rt + 16u, (uint64_t)(uintptr_t)&source,
                                      sizeof(target), 0, 200, 0});
        std::vector<LiveRenderPhase> phases;
        size_t realized_callbacks = 0, terminal_callbacks = 0;
        set_submit_renderer([&](const std::vector<DrawItem>& items, uint32_t, uint32_t) {
            phases.push_back(live_render_phase());
            if (items.empty()) {
                terminal_callbacks++;
                return RenderedFrame(std::vector<uint8_t>(4, 0x5A));
            }
            realized_callbacks++;
            return RenderedFrame{};
        });
        execute_ordered_and_present(ordered, 1, 1, 78 + failed_first, /*publish=*/false);
        set_submit_renderer({});
        CHECK(realized_callbacks == 1 && terminal_callbacks == (failed_first ? 0u : 1u) &&
                  phases.size() == (failed_first ? 1u : 2u),
              failed_first ? "failed leading span still finalizes the later successful span"
                           : "failed trailing span still finalizes the earlier successful span");
        CHECK(phases.front().first_span && phases.back().final_span &&
                  (failed_first || (!phases.front().final_span && !phases.back().first_span)),
              "lazy-span terminal callback closes the submit exactly once");
        CHECK(!phases.front().allows_deferred_scanout_readback() &&
                  !phases.back().allows_deferred_scanout_readback(),
              "terminal finalization preserves the prior span's readback requirement");
    }

    // #3948 stage 2: only a span whose next ordered operation is a dispatch may leave its graphics
    // batch wait pending, and the executor must retire it before any later non-dispatch operation
    // (here a WRITE_DATA label, which tells the guest everything before it is done) and before
    // the submit returns. With the switch off nothing is ever deferred. Where batches have completion
    // numbers (2), labels wait for those: no span is waited for, not even the last one.
    for (int mode : {0, 1, 2}) {
        const int enabled = mode != 0;
        const bool numbered = mode == 2;
        alignas(4) static uint32_t label = 0;
        label = 0;
        const uint32_t label_value = 0x3948u;
        GpuState ordered = st;
        ordered.draws.clear();
        ordered.dispatches.clear();
        ordered.dma_copies.clear();
        ordered.parser_stalls.clear();
        ordered.ordered_memory_effects.clear();
        GpuState::Draw first{3}, second{3}, third{3};
        first.command_order = 100;
        second.command_order = 300;
        third.command_order = 500;
        ordered.draws = {first, second, third};
        GpuState::Dispatch dispatch;
        dispatch.threads_x = dispatch.threads_y = dispatch.threads_z = 1;
        dispatch.command_order = 200;
        ordered.dispatches.push_back(dispatch);
        Pm4Command write;
        write.kind = Pm4Command::Kind::WriteData;
        write.wd_addr = reinterpret_cast<uint64_t>(&label);
        write.wd_declared_num = 1;
        write.wd_num = 1;
        write.wd_data = &label_value;
        write.wd_valid = true;
        ordered.ordered_memory_effects.emplace_back(write, 400);
        // Events: 'R' + defer flag + final flag per render callback; 'X' + label seen per retire.
        static std::vector<std::string> events;
        events.clear();
        set_graphics_deferred_wait_for_test(enabled);
        set_deferred_graphics_retirer(+[] {
            events.push_back(label == 0 ? "X0" : "X1");
        });
        if (numbered) set_numbered_graphics_leaver(+[] {});
        set_submit_renderer([&](const std::vector<DrawItem>& items, uint32_t, uint32_t) {
            const LiveRenderPhase phase = live_render_phase();
            if (phase.final_span) events.push_back("F");
            if (!items.empty())
                events.push_back(std::string("R") + (phase.defer_batch_completion ? "d" : "-") +
                                 (phase.final_span ? "f" : "-"));
            return RenderedFrame{};
        });
        execute_ordered_and_present(ordered, W, H, 3948, /*publish=*/false);
        set_submit_renderer({});
        set_deferred_graphics_retirer(nullptr);
        set_numbered_graphics_leaver(nullptr);
        set_graphics_deferred_wait_for_test(-1);
        std::string trace;
        for (const std::string& event : events) trace += event + " ";
        if (numbered) {
            // X0: the third draw may read what WRITE_DATA wrote, so that lands before it.
            CHECK(trace == "Rd- Rd- X0 F Rdf " && label == label_value,
                  "numbered batches are left running, before a label and at the end");
            if (trace != "Rd- Rd- X0 F Rdf ")
                std::fprintf(stderr, "  numbered trace: %s\n", trace.c_str());
            continue;
        }
        const auto at = [&](const char* event) {
            return std::find(events.begin(), events.end(), event) - events.begin();
        };
        const long renders = std::count_if(events.begin(), events.end(),
                                           [](const std::string& e) { return e[0] == 'R'; });
        const long deferred = std::count_if(events.begin(), events.end(),
                                            [](const std::string& e) { return e == "Rd-"; });
        CHECK(renders == 3 && label == label_value,
              "deferred-wait fixture renders three spans and lands its label");
        CHECK(deferred == (enabled ? 1 : 0),
              enabled ? "the span before a dispatch requests deferred completion"
                      : "with the switch off no span requests deferred completion");
        const long final_callback = at("F");
        CHECK(std::count(events.begin(), events.end(), "F") == 1 &&
                  std::count(events.begin(), events.end(), "R-f") == 1 &&
                  final_callback + 1 == at("R-f"),
              "deferred-wait submit finalizes its pending third draw exactly once");
        if (enabled) {
            const long first_render = at("Rd-");
            const long label_retire = at("X0");
            CHECK(first_render == 0 && label_retire > first_render && label_retire < final_callback,
                  "a deferred batch is retired before the ordered label write lands");
            CHECK(at("X1") > label_retire && at("X1") < final_callback,
                  "post-label deferred work retires before final publication");
            CHECK(!events.empty() && events.back() == "X1" &&
                      static_cast<long>(events.size() - 1) > final_callback,
                  "a deferred batch is retired again before the submit returns");
        }
        if (!(renders == 3 && deferred == (enabled ? 1 : 0)))
            std::fprintf(stderr, "  deferred-wait trace (enabled=%d): %s\n", enabled,
                         trace.c_str());
    }

    CHECK(!have_submit_renderer(), "no live renderer registered by default (game path stays inert)");
    CHECK(!execute_and_present(st, W, H), "execute_and_present is a no-op with no renderer registered");
    std::shared_ptr<const std::vector<uint8_t>> live_storage;
    unsigned live_calls = 0;
    set_submit_renderer([&](const std::vector<DrawItem>& items, uint32_t w, uint32_t h) -> RenderedFrame {
        if (items.empty()) return {};
        live_calls++;
        live_storage = std::make_shared<const std::vector<uint8_t>>(
            prosper::test::render_triangle_rgba(
                items[0].vs_words(), items[0].fs_words(), w, h, &items[0].ps));
        return RenderedFrame(live_storage);
    });
    CHECK(have_submit_renderer(), "live renderer registered");
    prosper::gpu::present_reset();
    CHECK(!execute_ordered_and_present(st, W, H, 1, /*publish=*/false),
          "ordered publication suppression reports no presented frame");
    CHECK(live_calls == 1, "ordered publication suppression still executes the live renderer");
    CHECK(!prosper::gpu::present_has_frame(),
          "ordered publication suppression leaves the scanout path unchanged");
    CHECK(!execute_and_present(st, W, H, /*publish=*/false),
          "publication suppression reports no presented frame");
    CHECK(live_calls == 2, "publication suppression still executes the live renderer");
    CHECK(!prosper::gpu::present_has_frame(),
          "publication suppression leaves the scanout path unchanged");
    CHECK(execute_and_present(st, W, H), "execute_and_present rendered + presented the submit");
    CHECK(live_calls == 3, "normal publication executes the live renderer again");
    CHECK(prosper::gpu::present_has_frame(), "the presented submit frame reached the scanout path");
    std::vector<uint8_t> submit_scan((size_t)W * H * 4, 0);
    prosper::gpu::present_readback(submit_scan.data(), submit_scan.size());
    CHECK(submit_scan == px, "live-submit path presents the same GREEN frame as the direct executor");
    prosper::gpu::PresentFrameLease submit_lease;
    CHECK(prosper::gpu::present_acquire_rendered_frame(submit_lease) && submit_lease.rgba &&
          submit_lease.rgba->data() == live_storage->data(),
          "live-submit path publishes the renderer allocation without copying");
    CHECK(!execute_and_present(empty, W, H), "execute_and_present skips a draw-less submit even with a renderer");
    set_submit_renderer({});  // restore inert default

    // #1434: a shared shader value WINS over the owned vector, so assigning `vs`/`fs` on an item
    // that already carries one silently keeps rendering the ORIGINAL shader. That reads as "my
    // substitution changed nothing" rather than as an error, and it cost real time during the
    // #1427 investigation. set_vs()/set_fs() are the safe form: they drop the shared value and the
    // cache identity, so persistent backend caches compare the new words instead of hitting the
    // stale entry.
    {
        DrawItem shadowed;
        shadowed.vs_shared = std::make_shared<const std::vector<uint32_t>>(
            std::vector<uint32_t>{0x07230203u, 111u});
        shadowed.fs_shared = std::make_shared<const std::vector<uint32_t>>(
            std::vector<uint32_t>{0x07230203u, 222u});
        shadowed.vs_identity = 0xAAAA; shadowed.fs_identity = 0xBBBB;

        shadowed.vs = {0x07230203u, 999u};          // the trap: direct assignment
        CHECK(shadowed.vs_words() == std::vector<uint32_t>({0x07230203u, 111u}),
              "a direct vs assignment is shadowed by vs_shared (the #1434 trap)");
        CHECK(shadowed.has_shadowed_shader(),
              "has_shadowed_shader() reports the shadowed assignment");

        shadowed.set_vs({0x07230203u, 999u});
        CHECK(shadowed.vs_words() == std::vector<uint32_t>({0x07230203u, 999u}) &&
                  !shadowed.vs_shared && shadowed.vs_identity == 0,
              "set_vs substitutes the words and clears the shared value and cache identity");
        CHECK(shadowed.fs_words() == std::vector<uint32_t>({0x07230203u, 222u}) &&
                  shadowed.fs_identity == 0xBBBB,
              "set_vs leaves the fragment stage untouched");

        shadowed.set_fs({0x07230203u, 888u});
        CHECK(shadowed.fs_words() == std::vector<uint32_t>({0x07230203u, 888u}) &&
                  !shadowed.fs_shared && shadowed.fs_identity == 0 &&
                  !shadowed.has_shadowed_shader(),
              "set_fs substitutes the fragment stage and clears the shadow");

        DrawItem owned;                              // no shared value: unchanged behavior
        owned.set_vs({0x07230203u, 7u});
        CHECK(owned.vs_words() == std::vector<uint32_t>({0x07230203u, 7u}) &&
                  !owned.has_shadowed_shader(),
              "set_vs on an item without a shared value behaves like a plain assignment");

        // BackendDraw carries the identical accessor precedence (the line #1434 originally cited),
        // so it gets the same setters. This is the struct the frontend hands the Vulkan backend.
        prosper::test::BackendDraw backend;
        backend.vs_shared = std::make_shared<const std::vector<uint32_t>>(
            std::vector<uint32_t>{0x07230203u, 111u});
        backend.vs_identity = 0xCCCC;
        backend.vs = {0x07230203u, 999u};
        CHECK(backend.vs_words() == std::vector<uint32_t>({0x07230203u, 111u}),
              "BackendDraw shows the same shadowing before substitution (#1434)");
        backend.set_vs({0x07230203u, 999u});
        CHECK(backend.vs_words() == std::vector<uint32_t>({0x07230203u, 999u}) &&
                  !backend.vs_shared && backend.vs_identity == 0,
              "BackendDraw::set_vs substitutes and clears the shared value and identity");
    }


    // #1636: a draw that does not realize must record WHY, at the point it failed. This path used to
    // `break` without touching capture_trace->failures, so gpu_capture synthesized an empty Unknown
    // record and offline inspection reported reason=unknown with no target, extent or pipeline.
    //
    // Each case below asserts the SPECIFIC reason. Asserting merely that a record exists, or that it
    // is non-empty, would pass against a fix that reports Unknown for everything — which is the exact
    // failure mode this guards.
    {
        const auto capture_path =
            prosper_test::test_scratch_dir() / "prosper_draw_failure_reasons.prgcap";
        auto run_and_read = [&](const GpuState& state, uint64_t submit_no,
                                GpuCaptureFile& captured) -> bool {
            std::error_code ec;
            std::filesystem::remove(capture_path, ec);
            // The interactive (F9) arm deliberately bypasses every env AT/AFTER/MIN selector, so it
            // is the only trigger that reliably fires on an arbitrary submit inside a test process.
            request_interactive_gpu_capture(capture_path.string());
            set_submit_renderer([&](const std::vector<DrawItem>&, uint32_t, uint32_t) {
                return RenderedFrame{};
            });
            execute_ordered_and_present(state, W, H, submit_no, /*publish=*/false);
            set_submit_renderer({});
            std::string error;
            return read_gpu_capture(capture_path.string(), captured, error);
        };
        auto reason_for_draw = [](const GpuCaptureFile& captured, uint64_t command_order) {
            for (const auto& diagnostic : captured.failure_diagnostics)
                if (diagnostic.kind == SubmitOperationKind::Draw &&
                    diagnostic.command_order == command_order)
                    return diagnostic.reason;
            return RealizationFailureReason::None;
        };

        // (a) Unresolvable indirect arguments — returns before realize_draw_item is ever reached, so
        // it cannot inherit a shader/pipeline diagnostic and needs a reason of its own.
        {
            GpuState indirect = st;
            indirect.draws.clear();
            indirect.dispatches.clear();
            indirect.dma_copies.clear();
            indirect.ordered_memory_effects.clear();
            GpuState::Draw bad_args;
            bad_args.indirect = true;
            bad_args.indirect_args_addr = 0xdead00000000ull;   // not guest-readable
            bad_args.command_order = 300;
            indirect.draws.push_back(bad_args);
            GpuCaptureFile captured;
            const bool read = run_and_read(indirect, 2101, captured);
            const auto reason = reason_for_draw(captured, 300);
            CHECK(read && reason == RealizationFailureReason::IndirectArguments,
                  "#1636: an unresolvable indirect draw records reason=indirect-arguments");
            CHECK(read && reason != RealizationFailureReason::Unknown,
                  "#1636: ...and specifically NOT the old synthesized Unknown");
            CHECK(read && captured.failure_diagnostics.size() == 1 &&
                      captured.failure_diagnostics[0].instance_count == 0,
                  "an early indirect-argument failure leaves instance count unavailable");
        }

        // (b) A draw whose realization genuinely fails inside realize_draw_item must FORWARD that
        // reason, not flatten it. No pixel shader is bound here, so the executor knows exactly why.
        {
            uint32_t dma_source[2] = {1, 2};
            uint32_t dma_destination[2] = {};
            GpuState no_program = st;
            no_program.draws.clear();
            no_program.dispatches.clear();
            no_program.dma_copies.clear();
            no_program.ordered_memory_effects.clear();
            no_program.sh[P::SPI_SHADER_PGM_LO_PS] = 0;
            no_program.sh[P::SPI_SHADER_PGM_HI_PS] = 0;
            no_program.sh[P::SPI_SHADER_PGM_LO_ES] = 0;
            no_program.sh[P::SPI_SHADER_PGM_HI_ES] = 0;
            no_program.cx[P::CB_COLOR0_BASE] = 0x001000u;
            no_program.cx[P::CB_COLOR0_VIEW] = 0x00040000u;
            no_program.cx[P::CB_COLOR0_ATTRIB3] = 0x4606c01fu;
            GpuState::Draw plain;
            plain.index_count = 3;
            plain.command_order = 310;
            no_program.draws.push_back(plain);
            // An ordered DMA both routes the submit through the ordered path AND disables eager
            // pre-realization (can_eagerly_realize_draws = !has_ordered_dma && !has_indirect), so
            // the draw is realized by realize_retained_draw — the function this issue is about.
            // With eager realization active the reason is lost in a DIFFERENT pass, whose call
            // site passes no failures out-parameter; that is tracked separately (#1643) and is NOT
            // what this asserts.
            no_program.dma_copies.push_back({
                (uint64_t)(uintptr_t)dma_destination, (uint64_t)(uintptr_t)dma_source,
                sizeof(dma_destination), 0, 305, 0});
            GpuCaptureFile captured;
            const bool read = run_and_read(no_program, 2102, captured);
            const auto reason = reason_for_draw(captured, 310);
            // DELIBERATELY WEAK, and it PASSES against the unfixed code: gpu_capture synthesizes an
            // empty Unknown for any unrealized operation, so "a record exists" proves nothing. Kept
            // next to the specific assertion below as a standing demonstration of that trap — do not
            // "tighten" it, and do not treat it as coverage.
            CHECK(read && reason != RealizationFailureReason::None,
                  "#1636: a draw that fails inside realize_draw_item records a failure at all");
            CHECK(read && reason != RealizationFailureReason::Unknown,
                  "#1636: ...and forwards realize_draw_item's specific reason rather than Unknown");
            CHECK(read && reason == RealizationFailureReason::MissingProgram,
                  "#1636: an unbound shader program records reason=missing-program");
            CHECK(read && captured.failure_diagnostics.size() == 1u &&
                      captured.failure_diagnostics[0].color_targets[0].selected_mip_depth == 32u &&
                      captured.failure_diagnostics[0].color_targets[0].first_slice == 0u &&
                      captured.failure_diagnostics[0].color_targets[0].slice_count == 32u &&
                      captured.failure_diagnostics[0].color_targets[0].programmed_slice_max == 32u,
                  "failed draw retains its bounded 3D target shape through capture");
        }

        // (c) The new reasons must have names, or gpu_replay --inspect-only prints "unknown" for them
        // and the fix is invisible exactly where it pays off. (That a new reason survives the capture
        // validator and reader — which both bounded at Filtered — is proven by case (a) above, which
        // round-trips IndirectArguments through a real written .prgcap.)
        CHECK(std::string(realization_failure_reason_name(
                  RealizationFailureReason::IndirectArguments)) == "indirect-arguments" &&
              std::string(realization_failure_reason_name(
                  RealizationFailureReason::IndirectDependencies)) == "indirect-dependencies" &&
              std::string(realization_failure_reason_name(
                  RealizationFailureReason::RetainedDrawNotSelected)) == "retained-draw-not-selected",
              "#1636: the new reasons have names, so gpu_replay --inspect-only can print them");
        std::error_code cleanup;
        std::filesystem::remove(capture_path, cleanup);
    }

    // #1849: a submit with direct draws plus compute prepares its draws eagerly, but executes them
    // through the ordered path. The selected temporal resource must be sampled exactly once at that
    // ordered draw position—not during eager preparation and not after the renderer mutates it.
    // Keeping this registration last lets these stack-backed synthetic AGC headers remain valid for
    // the process-lifetime registry through every subsequent lookup.
    {
        auto create_shader = prosper::Hle::lookup("f3dg2CSgRKY");
        ShaderReg pixel_registers[2] = {
            {P::SPI_SHADER_PGM_LO_PS, 0}, {P::SPI_SHADER_PGM_HI_PS, 0},
        };
        AgcShaderSharp cbuffer_sharp[1];
        cbuffer_sharp[0].bits = 0;  // one four-dword V# at PS user SGPR 0
        AgcShaderUserData pixel_user_data{};
        pixel_user_data.sharp_resource_offset[3] = cbuffer_sharp;
        pixel_user_data.sharp_resource_count[3] = 1;
        AgcShaderHeader pixel_header{};
        pixel_header.file_header = 0x34333231u;
        pixel_header.version = 0x18;
        pixel_header.user_data = &pixel_user_data;
        pixel_header.sh_registers = pixel_registers;
        pixel_header.shader_size = sizeof(kResourcePs);
        pixel_header.type = 1;
        pixel_header.num_sh_registers = 2;

        ShaderReg compute_registers[2] = {
            {P::COMPUTE_PGM_LO, 0}, {P::COMPUTE_PGM_HI, 0},
        };
        AgcShaderHeader compute_header{};
        compute_header.file_header = 0x34333231u;
        compute_header.version = 0x18;
        compute_header.sh_registers = compute_registers;
        compute_header.shader_size = sizeof(kResourceNoopCs);
        compute_header.type = 0;
        compute_header.num_sh_registers = 2;

        void* registered_pixel = nullptr;
        void* registered_compute = nullptr;
        CHECK(create_shader &&
                  create_shader(reinterpret_cast<uint64_t>(&registered_pixel),
                                reinterpret_cast<uint64_t>(&pixel_header),
                                reinterpret_cast<uint64_t>(kResourcePs), 0, 0, 0) == 0 &&
                  registered_pixel == &pixel_header &&
                  create_shader(reinterpret_cast<uint64_t>(&registered_compute),
                                reinterpret_cast<uint64_t>(&compute_header),
                                reinterpret_cast<uint64_t>(kResourceNoopCs), 0, 0, 0) == 0 &&
                  registered_compute == &compute_header,
              "register draw and compute programs for ordered temporal capture");

        std::array<uint8_t, 16> cbuffer{};
        for (size_t i = 0; i < cbuffer.size(); ++i)
            cbuffer[i] = static_cast<uint8_t>(0x20 + i);
        const auto realization_bytes = cbuffer;
        std::array<uint8_t, 16> post_bytes{};
        for (size_t i = 0; i < post_bytes.size(); ++i)
            post_bytes[i] = static_cast<uint8_t>(0xb0 + i);

        GpuState ordered = st;
        ordered.draws.clear();
        ordered.dispatches.clear();
        ordered.dma_copies.clear();
        ordered.ordered_memory_effects.clear();
        ordered.sh[P::SPI_SHADER_PGM_LO_PS] = pixel_registers[0].value;
        ordered.sh[P::SPI_SHADER_PGM_HI_PS] = pixel_registers[1].value;
        const uint64_t cbuffer_addr = reinterpret_cast<uint64_t>(cbuffer.data());
        ordered.sh[P::SPI_SHADER_USER_DATA_PS_0 + 0] =
            static_cast<uint32_t>(cbuffer_addr);
        ordered.sh[P::SPI_SHADER_USER_DATA_PS_0 + 1] =
            static_cast<uint32_t>((cbuffer_addr >> 32) & 0xffffu);
        ordered.sh[P::SPI_SHADER_USER_DATA_PS_0 + 2] =
            static_cast<uint32_t>(cbuffer.size());
        ordered.sh[P::SPI_SHADER_USER_DATA_PS_0 + 3] = (22u << 12) | 0xFACu;
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t reg = P::SPI_SHADER_USER_DATA_PS_0 + i;
            ordered.sh_prov[reg] = 90u + i;
            ordered.sh_prov_src[reg] = GpuState::pack_prov_src(1, 0, 77);
        }
        GpuState::Draw draw;
        draw.index_count = 3;
        draw.command_order = 100;
        ordered.draws.push_back(draw);
        auto dispatch_state = std::make_shared<GpuState>();
        dispatch_state->sh[P::COMPUTE_PGM_LO] = compute_registers[0].value;
        dispatch_state->sh[P::COMPUTE_PGM_HI] = compute_registers[1].value;
        GpuState::Dispatch dispatch;
        dispatch.threads_x = dispatch.threads_y = dispatch.threads_z = 1;
        dispatch.command_order = 200;
        dispatch.state = dispatch_state;
        ordered.dispatches.push_back(dispatch);

        const auto capture_path = prosper_test::test_scratch_dir() /
            "prosper_ordered_resource_provenance.prgcap";
        std::error_code filesystem_error;
        std::filesystem::remove(capture_path, filesystem_error);
        const char* original_selector_value =
            std::getenv(kGpuCaptureResourceProvenanceEnv);
        const bool had_original_selector = original_selector_value != nullptr;
        const std::string original_selector =
            original_selector_value ? original_selector_value : "";
        set_test_env(kGpuCaptureResourceProvenanceEnv, "0:ps:32");
        request_interactive_gpu_capture(capture_path.string());
        bool renderer_saw_resource = false;
        bool compute_executed = false;
        unsigned producer_callbacks = 0;
        unsigned empty_terminal_callbacks = 0;
        bool producer_shape = true;
        bool empty_terminal_shape = true;
        set_submit_renderer([&](const std::vector<DrawItem>& items, uint32_t, uint32_t) {
            if (items.empty()) {
                ++empty_terminal_callbacks;
                const auto phase = live_render_phase();
                empty_terminal_shape &= phase.final_span && !phase.first_span &&
                                        phase.source_submit == 781 && !phase.defer_batch_completion;
                return RenderedFrame{};
            }
            ++producer_callbacks;
            const auto phase = live_render_phase();
            producer_shape &= phase.first_span && !phase.final_span && phase.source_submit == 781;
            renderer_saw_resource =
                items.front().prt && items.front().prt->by_binding(32) != nullptr;
            cbuffer = post_bytes;
            return RenderedFrame{};
        });
        set_submit_compute([&](const std::vector<ComputeItem>& items) {
            compute_executed = !items.empty();
            return compute_executed;
        });
        execute_ordered_and_present(ordered, W, H, 781, /*publish=*/false);
        set_submit_renderer({});
        set_submit_compute({});
        set_test_env(kGpuCaptureResourceProvenanceEnv,
                     had_original_selector ? original_selector.c_str() : nullptr);

        CHECK(producer_callbacks == 1 && producer_shape && renderer_saw_resource &&
                  empty_terminal_callbacks == 1 && empty_terminal_shape,
              "temporal capture sees one resource producer and one empty final callback");
        GpuCaptureFile captured;
        std::string capture_error;
        const bool read = read_gpu_capture(capture_path.string(), captured, capture_error);
        const auto* provenance = read && captured.resource_provenance.size() == 1
            ? &captured.resource_provenance.front() : nullptr;
        const auto* realization_blob = provenance &&
                provenance->realization_blob_index < captured.blobs.size()
            ? &captured.blobs[provenance->realization_blob_index] : nullptr;
        const auto* post_blob = provenance &&
                provenance->post_blob_index < captured.blobs.size()
            ? &captured.blobs[provenance->post_blob_index] : nullptr;
        const ShaderResource* captured_normalized = nullptr;
        if (read && !captured.draws.empty())
            for (const auto& resource : captured.draws[0].prt.resources)
                if (resource.resource.binding == 32)
                    captured_normalized = &resource.resource;
        const bool exact_temporal_samples = provenance && realization_blob && post_blob &&
            provenance->draw_index == 0 &&
            provenance->stage == ShaderProgramStage::Fragment &&
            provenance->binding == 32 &&
            provenance->resource_class == ResourceClass::ConstantBuffer &&
            provenance->guest_addr == cbuffer_addr &&
            provenance->requested_bytes == cbuffer.size() &&
            realization_blob->bytes_read == cbuffer.size() &&
            post_blob->bytes_read >= provenance->post_blob_offset + cbuffer.size() &&
            std::equal(realization_bytes.begin(), realization_bytes.end(),
                       realization_blob->bytes.begin()) &&
            std::equal(post_bytes.begin(), post_bytes.end(),
                       post_blob->bytes.begin() + provenance->post_blob_offset);
        const bool exact_raw_identity = provenance && captured_normalized &&
            provenance->input_mode == GpuCaptureResourceInputMode::DirectVSharp &&
            provenance->input_sh_register_base == P::SPI_SHADER_USER_DATA_PS_0 &&
            provenance->input_write_provenance_mask == 0x0f &&
            gpu_capture_resource_input_verdict(*provenance, *captured_normalized) ==
                GpuCaptureResourceInputVerdict::FullMatch;
        if (!renderer_saw_resource || !compute_executed || !exact_temporal_samples ||
            !exact_raw_identity)
            std::printf("  [diag] ordered resource provenance: renderer=%d compute=%d read=%d "
                        "temporal=%d raw=%d error=%s records=%zu\n",
                        renderer_saw_resource ? 1 : 0, compute_executed ? 1 : 0,
                        read ? 1 : 0, exact_temporal_samples ? 1 : 0,
                        exact_raw_identity ? 1 : 0, capture_error.c_str(),
                        captured.resource_provenance.size());
        CHECK(renderer_saw_resource && compute_executed && exact_temporal_samples &&
                  exact_raw_identity,
              "ordered selected draw captures temporal bytes and matching raw direct-V# input");
        std::filesystem::remove(capture_path, filesystem_error);
    }

    if (fails) { printf("== FAIL: %d ==\n", fails); return 1; }
    printf("== PASS ==\n");
    return 0;
}
