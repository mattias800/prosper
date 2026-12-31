// render_state.cpp — see render_state.hpp.
#include "gpu/state/render_state.hpp"
#include "gpu/state/fragment_export_state.hpp"
#include "gpu/state/graphics_float_mode.hpp"

#include <cstdlib>
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/texture/tile.hpp"
#include "gpu/state/vk_translate.hpp"
#include "diagnostics/env_cache.hpp"   // cached PROSPER_* gates on per-draw/per-resource paths
#include "diagnostics/env_submit.hpp"  // PROSPER_ENV_ON_PER_SUBMIT: re-sampled each submit
#include "diagnostics/exit_reports.hpp"
#include <algorithm>
#include <array>
#include <memory>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <set>
#include <tuple>

namespace prosper::gpu {

namespace {
namespace P = prosper::agc::Pm4;

// Read a register value from a class file (0 if unset).
uint32_t rd(const RegisterFile& file, uint32_t off) {
    auto it = file.find(off);
    return it == file.end() ? 0u : it->second;
}

// RDNA2 base-address pair: LO holds bits [39:8], HI holds bits [47:40]. Verified vs Kyty
// GraphicsRun.cpp (`(lo<<8) | ((hi&0xff)<<40)`).
uint64_t addr_of(uint32_t lo, uint32_t hi) {
    return (static_cast<uint64_t>(lo) << 8) | (static_cast<uint64_t>(hi & 0xffu) << 40);
}

uint32_t color_format_bytes_per_texel(uint32_t format, uint32_t number_type,
                                      uint32_t comp_swap) {
    switch (vk_color_format(format, number_type, comp_swap)) {
        case VkFormat::R8_UNORM:
        case VkFormat::R8_SNORM:
        case VkFormat::R8_UINT:
        case VkFormat::R8_SINT:
            return 1u;
        case VkFormat::R16_UNORM:
        case VkFormat::R16_SNORM:
        case VkFormat::R16_UINT:
        case VkFormat::R16_SINT:
        case VkFormat::R16_SFLOAT:
        case VkFormat::R8G8_UNORM:
        case VkFormat::R8G8_SNORM:
        case VkFormat::R8G8_UINT:
        case VkFormat::R8G8_SINT:
        case VkFormat::B5G6R5_UNORM_PACK16:
        case VkFormat::R5G6B5_UNORM_PACK16:
            return 2u;
        case VkFormat::R32_UINT:
        case VkFormat::R32_SINT:
        case VkFormat::R32_SFLOAT:
        case VkFormat::R16G16_UNORM:
        case VkFormat::R16G16_SNORM:
        case VkFormat::R16G16_UINT:
        case VkFormat::R16G16_SINT:
        case VkFormat::R16G16_SFLOAT:
        case VkFormat::B10G11R11_UFLOAT_PACK32:
        case VkFormat::A2B10G10R10_UNORM_PACK32:
        case VkFormat::A2R10G10B10_UNORM_PACK32:
        case VkFormat::A2B10G10R10_UINT_PACK32:
        case VkFormat::A2R10G10B10_UINT_PACK32:
        case VkFormat::R8G8B8A8_UNORM:
        case VkFormat::R8G8B8A8_SNORM:
        case VkFormat::R8G8B8A8_UINT:
        case VkFormat::R8G8B8A8_SINT:
        case VkFormat::R8G8B8A8_SRGB:
        case VkFormat::B8G8R8A8_UNORM:
        case VkFormat::B8G8R8A8_SNORM:
        case VkFormat::B8G8R8A8_UINT:
        case VkFormat::B8G8R8A8_SINT:
        case VkFormat::B8G8R8A8_SRGB:
            return 4u;
        case VkFormat::R32G32_UINT:
        case VkFormat::R32G32_SINT:
        case VkFormat::R32G32_SFLOAT:
        case VkFormat::R16G16B16A16_UNORM:
        case VkFormat::R16G16B16A16_SNORM:
        case VkFormat::R16G16B16A16_UINT:
        case VkFormat::R16G16B16A16_SINT:
        case VkFormat::R16G16B16A16_SFLOAT:
            return 8u;
        case VkFormat::R32G32B32A32_UINT:
        case VkFormat::R32G32B32A32_SINT:
        case VkFormat::R32G32B32A32_SFLOAT:
            return 16u;
        default:
            return 0u;
    }
}

// PA_CL_VPORT_* registers hold IEEE-754 floats.
float flt(uint32_t bits) {
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

int32_t add_scissor_offset(uint32_t coordinate, int32_t offset, bool disabled) {
    const int64_t value = static_cast<int64_t>(coordinate) + (disabled ? 0 : offset);
    return static_cast<int32_t>(std::clamp<int64_t>(
        value, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()));
}

int32_t scale_scissor_boundary(int32_t value, float scale, bool lower) {
    const double scaled = static_cast<double>(value) * static_cast<double>(scale);
    const double rounded = lower ? std::floor(scaled) : std::ceil(scaled);
    return static_cast<int32_t>(std::clamp(
        rounded, static_cast<double>(std::numeric_limits<int32_t>::min()),
        static_cast<double>(std::numeric_limits<int32_t>::max())));
}

// CB_COLOR_CONTROL.MODE selects what the color block DOES with a rasterized primitive, and only
// NORMAL blends the bound pixel shader's color export into the target. prosper models two of the
// other values as their own operation: RESOLVE becomes cb_resolve, and DCC_DECOMPRESS keeps the
// AGC helper-program handling in gpu_execute.hpp. Every REMAINING value of the 3-bit field is
// reported here. ELIMINATE_FAST_CLEAR(2) is a color-block metadata operation that hardware performs
// INSTEAD of shading. MODE alone cannot identify it (titles latch MODE=2 onto ordinary draws that
// must still write), so the operation is recognised in gpu_execute.hpp from AGC's own rectangle
// vertex program (efc_helper_program.hpp, #1588) and every other MODE=2 draw still runs as an
// ordinary color draw; this counter sees both, because it runs before the vertex program is known. Values
// 4, 5 and 7 are grouped with it because they are simply "not one of the values prosper models",
// NOT because their operation is known: 4 and 5 are decompress modes in the published enum, 7 is
// not defined there, and no title here exercises any of them.
//
// #1724 added DISABLE to that reported population. prosper no longer models it as anything: it is
// now an unmodeled color-block operation run as an ordinary draw, which is exactly what this
// counter exists to size. Keeping it excluded would have made #1708's instrument silent in the one
// branch #1706 needs measured. Live populations are large — 36,613 of 268,899 traced Plucky Squire
// draws — so this is a per-mode aggregate, not a per-draw log.
bool cb_mode_is_unmodeled_operation(uint32_t mode) {
    return mode != P::CB_COLOR_CONTROL_MODE_NORMAL &&
           mode != P::CB_COLOR_CONTROL_MODE_RESOLVE &&
           mode != P::CB_COLOR_CONTROL_MODE_DCC_DECOMPRESS;
}

std::atomic<uint64_t> g_unmodeled_cb_mode_counts[P::CB_COLOR_CONTROL_MODE_MASK + 1u];

// Print the EXACT per-mode totals once at exit, so the powers-of-two report below stops being the
// only number a run produces. #1706's central quantity is per-title exposure to unmodeled
// colour-block modes; `unmodeled_cb_color_mode_count` has always answered it exactly and had NO
// production caller, which is why three independent lanes quoted powers-of-two LOWER BOUNDS on the
// same night. Registered on the FIRST unmodeled draw, and modes that never counted are omitted from
// the line -- but NOT for the reason an earlier revision of this comment gave. It claimed that keeps
// a title which decodes none "usable as a control"; that is wrong, because an absent line is
// indistinguishable from an atexit lost to one of the four paths below, so absence proves nothing
// either way. The real reason is sharper than "the absence of a measurement": three of the eight
// slots are STRUCTURALLY zero forever. `cb_mode_is_unmodeled_operation` excludes NORMAL(1),
// RESOLVE(3) and DCC_DECOMPRESS(6), so indices 1, 3 and 6 can never be incremented by anything. A
// row of zeroes would print `mode1=0` on every run of every title -- on PPSA05143 that is 1,320 +
// 2,533 NORMAL scanout draws reported as a zero. That is not a missing measurement; it is a
// permanent structural zero wearing the shape of a measured population, which is strictly worse.
//
// EXIT PATHS. This summary is registered through diagnostics/exit_reports.hpp rather than bare
// std::atexit, because almost no run here returns from main(): prosper-app, tools/screenshot,
// tools/boot_trace's host-exception path and the guest's own exit all end in _Exit/_exit, which
// skip atexit, and each of them now flushes the registry first (#3353). Two paths are still NOT
// covered and a missing line means "not reachable here", not zero: SIGTERM (how a
// `timeout`-wrapped run ends) and the worker-fault `_exit(90)`, which runs in signal context where a
// report is unsafe. Use `PROSPER_COLORSTATETRACE`, whose per-draw records carry `mode=`
// unconditionally, when the number has to survive those -- it also covers `NORMAL`, which this
// counter never sees.
void report_unmodeled_cb_color_mode(uint32_t mode) {
    static const bool exit_dump_registered = [] {
        prosper::diagnostics::register_exit_report([] {
            char line[256];
            if (unmodeled_cb_color_mode_summary(line, sizeof line))
                fprintf(stderr, "%s\n", line);
        });
        return true;
    }();
    (void)exit_dump_registered;
    const uint64_t count =
        ++g_unmodeled_cb_mode_counts[mode & P::CB_COLOR_CONTROL_MODE_MASK];
    // This line used to dedupe on a bitmask of modes already seen, so a whole run emitted exactly
    // one line per distinct value and "once" was indistinguishable from "hundreds of thousands".
    // #1588 therefore had to be sized from a separate PROSPER_COLORSTATETRACE run — the same
    // under-reporting recorded as instruments #9 and #13 in docs/process/GAME_COMPAT_ORCHESTRATION.md.
    // Print at powers of two so the volume stays bounded on a title that does this every frame, and
    // carry the count in EVERY line, so a printed number is that occurrence's exact ordinal rather
    // than an unreadable cap. It is NOT the total: the highest ordinal printed is a lower bound on
    // it, and because draws realize on parallel workers the lines can also arrive out of order. Use
    // unmodeled_cb_color_mode_count() for the total — that is what makes per-title exposure
    // measurable for #1706. The atomic pre-increment gives every caller a distinct value, so no
    // power-of-two line is duplicated or lost when threads race here.
    if ((count & (count - 1u)) == 0u)
        fprintf(stderr,
                "[gpu] resolve_pipeline_state: CB_COLOR_CONTROL.MODE=%u is an unmodeled "
                "color-block operation -> executed as an ordinary color draw unless "
                "it is AGC's eliminate-fast-clear rectangle (count=%llu)\n",
                mode, static_cast<unsigned long long>(count));
}

// sRGB (gamma-encoded) 8-bit sample -> linear [0,1]. VkClearColorValue's float channels are LINEAR
// for an sRGB attachment (Vulkan re-encodes on store), so an sRGB fast-clear word must be linearized
// here to round-trip to the exact stored byte. Identity at 0 and 1, so black/white are exact.
float srgb_to_linear(float c) {
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

// Decode a CB fast-clear word into an RGBA float clear color (Vulkan order: out[0]=R). Returns false
// for formats we do not decode yet, so the caller falls back to opaque black — the correct PS5
// default and never worse than the old debug blue. CONFIDENCE: HIGH for 8_8_8_8 (the live-verified
// Messenger / PPSA02664 target); the byte order matches vk_color_format's 0xA row (STD->R8G8B8A8,
// ALT->B8G8R8A8) and the sRGB rows are linearized. Other formats: MED -> left to the black fallback.
bool decode_clear_color(uint32_t format, uint32_t number_type, uint32_t comp_swap,
                        bool has_clear, uint32_t w0, float out[4]) {
    if (!has_clear) return false;
    if (format == 0xAu) {  // COLOR_8_8_8_8
        // UINT (4) and SINT (5) store the raw integer, not a normalized value: the clear word's
        // byte 255 is the integer 255, and a SINT byte is two's complement. The backend clears an
        // integer attachment BY VALUE (backend_clear_color_value), so normalizing here stored 255
        // as 1 and every byte 1..254 as 0 (#4703 review B1).
        const auto byte = [&](uint32_t k) -> float {
            const uint32_t b = (w0 >> (8u * k)) & 0xFFu;
            if (number_type == 4u) return static_cast<float>(b);
            if (number_type == 5u) return static_cast<float>(static_cast<int8_t>(b));
            return b / 255.0f;
        };
        const float b0 = byte(0), b1 = byte(1), b2 = byte(2), b3 = byte(3);
        float r, g, b, a = b3;                     // alpha is byte 3 for both swaps
        if (comp_swap == 1u) { r = b2; g = b1; b = b0; }   // ALT: B8G8R8A8 (byte0=B)
        else                            { r = b0; g = b1; b = b2; }  // STD: R8G8B8A8 (byte0=R)
        const bool is_srgb = (number_type == 6u);
        out[0] = is_srgb ? srgb_to_linear(r) : r;
        out[1] = is_srgb ? srgb_to_linear(g) : g;
        out[2] = is_srgb ? srgb_to_linear(b) : b;
        out[3] = a;                                // alpha is always linear
        return true;
    }
    return false;  // unmapped format -> caller uses opaque-black fallback
}
// A slice whose place is unknown keeps the first slice's address: its draws land on the wrong layer.
void report_unplaced_slice(const ColorTargetState& target) {
    static std::atomic<int> reported{0};
    if (reported.fetch_add(1) >= 8) return;
    std::fprintf(stderr,
                 "[render_state] target 0x%llx: slice %u of a 2D array has no known address "
                 "(mip %u of %u, format %u, tile %u); its draws go to slice 0\n",
                 static_cast<unsigned long long>(target.allocation_base), target.slice_start,
                 target.mip_level, target.max_mip, target.format, target.color_sw_mode);
}

}  // namespace

const char* color_extent_refusal_name(ColorExtentRefusal refusal) {
    switch (refusal) {
        case ColorExtentRefusal::None: return "none";
        case ColorExtentRefusal::Unbound: return "unbound";
        case ColorExtentRefusal::NoExtent: return "no-extent";
        case ColorExtentRefusal::NoAttrib3: return "no-attrib3";
        case ColorExtentRefusal::Dimensions: return "dimensions";
        case ColorExtentRefusal::Format: return "format";
        case ColorExtentRefusal::MipLevel: return "mip-level";
        case ColorExtentRefusal::MipTail: return "mip-tail";
        case ColorExtentRefusal::VolumeView: return "volume-view";
        case ColorExtentRefusal::VolumeMsaa: return "volume-msaa";
        case ColorExtentRefusal::VolumeTileMode: return "volume-tile-mode";
        case ColorExtentRefusal::ArrayOrLayered: return "array-or-layered";
        case ColorExtentRefusal::Msaa: return "msaa";
        case ColorExtentRefusal::TileMode: return "tile-mode";
        case ColorExtentRefusal::Count: break;
    }
    return "?";
}

TargetGuestLayout color_target_guest_layout(const ColorTargetState& target) {
    if (!target.layer_placed) return {};
    return {target.in_mip_tail ? target.base - target.mip_tail_offset : target.base,
            target.width,
            target.height,
            target.color_sw_mode,
            color_format_bytes_per_texel(target.format, target.number_type, target.comp_swap),
            target.mip_tail_x,
            target.mip_tail_y,
            target.in_mip_tail,
            target.mip0_depth || target.max_mip};
}

uint64_t color_target_physical_bytes(const ColorTargetState& target, ColorExtentRefusal* why) {
    ColorExtentRefusal ignored;
    ColorExtentRefusal& refusal = why ? *why : ignored;
    const auto refuse = [&](ColorExtentRefusal reason) {
        refusal = reason;
        return uint64_t{0};
    };
    // A size helper can still decline a shape the checks above admitted.
    const auto sized = [&](uint64_t bytes, ColorExtentRefusal reason) {
        return bytes ? bytes : refuse(reason);
    };
    refusal = ColorExtentRefusal::None;
    const uint32_t bpp = color_format_bytes_per_texel(target.format, target.number_type,
                                                     target.comp_swap);
    if (!target.base) return refuse(ColorExtentRefusal::Unbound);
    if (!target.has_extent) return refuse(ColorExtentRefusal::NoExtent);
    if (!target.has_attrib3) return refuse(ColorExtentRefusal::NoAttrib3);
    if (!target.width || !target.height || target.width > 16384u || target.height > 16384u)
        return refuse(ColorExtentRefusal::Dimensions);
    if (!bpp) return refuse(ColorExtentRefusal::Format);
    if (target.mip_level) return refuse(ColorExtentRefusal::MipLevel);
    if (target.in_mip_tail) return refuse(ColorExtentRefusal::MipTail);
    if (target.resource_type == 2u) {
        const auto view = color_target_volume_view(target);
        if (!view.slice_count) return refuse(ColorExtentRefusal::VolumeView);
        if (target.log2_samples) return refuse(ColorExtentRefusal::VolumeMsaa);
        if (!tile_mode_supports_volume(target.color_sw_mode))
            return refuse(ColorExtentRefusal::VolumeTileMode);
        return sized(tiled_volume_bytes(target.width, target.height, view.selected_mip_depth,
                                        target.color_sw_mode, bpp),
                     ColorExtentRefusal::VolumeTileMode);
    }
    // No complete array/1D producer contract here.
    if (target.resource_type != 1u || target.mip0_depth || target.slice_start || target.slice_max)
        return refuse(ColorExtentRefusal::ArrayOrLayered);
    if (target.log2_samples) {
        if (target.log2_samples > 3u) return refuse(ColorExtentRefusal::Msaa);
        return sized(tiled_msaa_surface_bytes(target.width, target.height, target.color_sw_mode,
                                              bpp, 1u << target.log2_samples),
                     ColorExtentRefusal::Msaa);
    }
    switch (static_cast<TileMode>(target.color_sw_mode)) {
        case TileMode::Linear:
            return sized(linear_sampled_surface_bytes(target.width, target.height, bpp),
                         ColorExtentRefusal::Dimensions);
        case TileMode::Sw256BS:
        case TileMode::Sw4KbS:
        case TileMode::Sw64KbS:
        case TileMode::Sw64KbZX:
        case TileMode::Sw64KbRX:
            return sized(
                tiled_surface_bytes(target.width, target.height, target.color_sw_mode, 0, bpp),
                ColorExtentRefusal::TileMode);
        default: return refuse(ColorExtentRefusal::TileMode);
    }
}

uint64_t color_target_footprint_bound_bytes(const ColorTargetState& target) {
    ColorExtentRefusal refusal = ColorExtentRefusal::None;
    if (const uint64_t exact = color_target_physical_bytes(target, &refusal)) return exact;
    // Every earlier check (binding, programming, dimensions, format, mip, volume, array) passed:
    // what is missing is only an exact size for this sample count or swizzle mode.
    if (refusal != ColorExtentRefusal::Msaa && refusal != ColorExtentRefusal::TileMode) return 0;
    // The mip check proves only that the VIEW selects level 0, not that the allocation has one
    // level. GFX10 stores level 0 last, above the tail and levels max..1, and extract_render_state
    // moves `base` onto it only for modes tiled_mip_level_layout() models -- the ones that already
    // have an exact size. So for a chained allocation here `base` is the allocation origin, and a
    // level-0-sized range from it would miss the top of level 0 (#4464 review).
    if (target.max_mip || target.log2_samples > 4u) return 0;
    const uint32_t bpp =
        color_format_bytes_per_texel(target.format, target.number_type, target.comp_swap);
    return thin_surface_bytes_upper_bound(target.width, target.height, target.color_sw_mode, bpp,
                                          1u << target.log2_samples);
}

// #1724 diagnostic-only escape hatch; see render_state.hpp. Read once: resolve_pipeline_state is
// on the per-draw path.
bool legacy_cb_disable_mask_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("PROSPER_LEGACY_CB_DISABLE_MASK");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

// PROSPER_CB_EFC_NO_COLOR=1 — diagnostic A/B lever for #1588, DEFAULT OFF, never a shipping mode.
// The shipping behaviour is narrower: gpu_execute.hpp suppresses colour only for AGC's own
// eliminate-fast-clear rectangle (efc_helper_program.hpp). This lever still acts on EVERY draw that
// decodes as MODE=2, so it remains the superset arm for measuring what the narrow rule leaves out.
//
// ELIMINATE_FAST_CLEAR is a colour-block metadata operation hardware performs INSTEAD of shading:
// it expands a compressed fast-clear representation into explicit pixels. prosper does not model
// compressed colour surfaces at all, so on this backend the expansion has nothing to do, while
// running the pass as an ordinary colour draw writes the bound pixel shader's export over the
// target. Whether that is what turns a title's composite into a flat clear is a QUESTION, not a
// conclusion, and this lever exists so it can be answered in one run rather than argued.
//
// With it on, an EFC draw keeps its depth/stencil effects and writes no colour. That is a
// behaviour change on a shared path in EVERY title (Plucky Squire alone reported 36,613 such draws
// in one trace), which is exactly why it is opt-in: the measurement has to be separable from the
// decision. Do NOT make it the default without a cross-title snapshot pass.
//
// And read #1706 before believing either arm: the decoded MODE is not per-draw-trustworthy,
// because a utility sequence's operation bits stay latched onto later ordinary draws. This lever
// therefore acts on every draw that DECODES as EFC, which is a superset of the draws that ARE one.
// That is the reason a positive arm cannot justify flipping the default no matter how good the
// frames look: it localises a POPULATION of draws, and identifying an OPERATION is a different
// claim that this lever is structurally unable to make.
//
// KNOWN HAZARD, #2915: on PPSA29343 a SIGSEGV inside libvulkan_radeon.so on AgcSubmissionTh
// appeared in 2 of 3 runs with this on and 0 of 2 with it off. Neither the cause nor even the
// association is established — the lever arm also did roughly 12x more GPU work (56% vs 1% of the
// run producing frames), so "correlates with the lever" and "correlates with actually rendering"
// are not separated by those five runs; and PROSPER_LEGACY_CB_DISABLE_MASK ten lines above
// performs the identical three assignments, so zeroed masks alone are not obviously the mechanism.
// Recorded here because this is where a reader arrives by grepping the variable name.
bool cb_eliminate_fast_clear_writes_no_color() {
    static const bool enabled = [] {
        const char* v = std::getenv("PROSPER_CB_EFC_NO_COLOR");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

uint64_t unmodeled_cb_color_mode_count(uint32_t mode) {
    return g_unmodeled_cb_mode_counts[mode & P::CB_COLOR_CONTROL_MODE_MASK].load();
}

bool unmodeled_cb_color_mode_summary(char* out, size_t cap) {
    if (!out || cap == 0) return false;
    uint64_t total = 0;
    for (uint32_t m = 0; m <= P::CB_COLOR_CONTROL_MODE_MASK; ++m)
        total += unmodeled_cb_color_mode_count(m);
    if (!total) { out[0] = '\0'; return false; }
    int at = std::snprintf(out, cap,
                           "[gpu] CB_COLOR_CONTROL unmodeled-mode totals (EXACT, not the "
                           "powers-of-two report above):");
    for (uint32_t m = 0; m <= P::CB_COLOR_CONTROL_MODE_MASK && at > 0 && (size_t)at < cap; ++m) {
        const uint64_t n = unmodeled_cb_color_mode_count(m);
        if (!n) continue;
        at += std::snprintf(out + at, cap - (size_t)at, " mode%u=%llu",
                            m, (unsigned long long)n);
    }
    return true;
}

namespace {
std::atomic<uint64_t> g_render_state_computations{0};
}   // namespace

uint64_t render_state_computations() {
    return g_render_state_computations.load(std::memory_order_relaxed);
}

namespace {
// Everything that comes from the shader and user-config files: a draw changes those far more often
// than the context file (user data, an index offset), and nothing else here depends on them.
void take_shader_registers(RenderState& rs, const GpuState& st) {
    // Shader program addresses (SH register file).
    rs.ps_addr = addr_of(rd(st.sh, P::SPI_SHADER_PGM_LO_PS), rd(st.sh, P::SPI_SHADER_PGM_HI_PS));
    rs.gs_addr = addr_of(rd(st.sh, P::SPI_SHADER_PGM_LO_GS), rd(st.sh, P::SPI_SHADER_PGM_HI_GS));
    rs.es_addr = addr_of(rd(st.sh, P::SPI_SHADER_PGM_LO_ES), rd(st.sh, P::SPI_SHADER_PGM_HI_ES));
    rs.hs_addr = addr_of(rd(st.sh, P::SPI_SHADER_PGM_LO_HS), rd(st.sh, P::SPI_SHADER_PGM_HI_HS));
    // The merged vertex and hull program: its front half carries the address.
    if (!rs.hs_addr)
        rs.hs_addr =
            addr_of(rd(st.sh, P::SPI_SHADER_PGM_LO_LS), rd(st.sh, P::SPI_SHADER_PGM_HI_LS));
    rs.vertex_float_mode = vertex_graphics_float_mode(st);
    rs.ps_launch_rsrc1 = {};
    rs.ps_float_mode = {};
    rs.ps_float_flags = {};
    if (const auto rsrc1 = st.sh.find(P::SPI_SHADER_PGM_RSRC1_PS); rsrc1 != st.sh.end()) {
        rs.ps_launch_rsrc1 = {true, rsrc1->second};
        rs.ps_float_mode = {true, static_cast<uint8_t>(PM4_FIELD(
                                      rsrc1->second, SPI_SHADER_PGM_RSRC1_PS, FLOAT_MODE))};
        rs.ps_float_flags = {
            true,
            PM4_FIELD(rsrc1->second, SPI_SHADER_PGM_RSRC1_PS, IEEE_MODE) != 0,
            PM4_FIELD(rsrc1->second, SPI_SHADER_PGM_RSRC1_PS, DX10_CLAMP) != 0,
            {true, PM4_FIELD(rsrc1->second, SPI_SHADER_PGM_RSRC1_PS, FP16_OVFL) != 0}};
    }

    // Primitive topology. VGT_PRIMITIVE_TYPE (0x242) is a UCONFIG register in RDNA2 (the game sets it via
    // a Uc-class SetRegsIndirect / CreatePrimState's uc[2]), NOT a context register — read it from st.uc.
    // (Reading st.cx left it 0 -> the default PointList topology, so triangles rasterized as ~3 points.)
    rs.prim_type = PM4_FIELD(rd(st.uc, P::VGT_PRIMITIVE_TYPE), VGT_PRIMITIVE_TYPE, PRIM_TYPE);
    rs.ge_indx_offset = rd(st.uc, P::GE_INDX_OFFSET);
}
}   // namespace

// NOLINTNEXTLINE(readability-function-size): the extraction as it was, under its second name
RenderState extract_render_state_uncached(const GpuState& st) {
    g_render_state_computations.fetch_add(1, std::memory_order_relaxed);
    RenderState rs;
    take_shader_registers(rs, st);

    for (uint32_t i = 0; i < rs.ps_input_cntl.size(); ++i) {
        const uint32_t reg = P::SPI_PS_INPUT_CNTL_0 + i;
        auto it = st.cx.find(reg);
        if (it == st.cx.end()) continue;
        rs.ps_input_cntl[i] = it->second;
        rs.ps_input_cntl_valid_mask |= 1u << i;
    }
    rs.ps_input_ena = rd(st.cx, P::SPI_PS_INPUT_ENA);
    if (const auto value = st.cx.find(P::SPI_PS_INPUT_ENA); value != st.cx.end()) {
        rs.ps_raster_launch.input_ena_available = true;
        rs.ps_raster_launch.input_ena = value->second;
    }
    if (const auto value = st.cx.find(P::SPI_PS_INPUT_ADDR); value != st.cx.end()) {
        rs.ps_raster_launch.input_addr_available = true;
        rs.ps_raster_launch.input_addr = value->second;
    }
    rs.ps_input_addr = rd(st.cx, P::SPI_PS_INPUT_ADDR);
    if (const auto value = st.cx.find(P::SPI_PS_IN_CONTROL); value != st.cx.end()) {
        rs.ps_raster_launch.ps_in_control_available = true;
        rs.ps_raster_launch.ps_in_control = value->second;
    }
    if (const auto value = st.cx.find(P::SPI_BARYC_CNTL); value != st.cx.end()) {
        rs.ps_raster_launch.baryc_cntl_available = true;
        rs.ps_raster_launch.baryc_cntl = value->second;
    }
    // Preserve actual producing words independently of legacy semantic fields/defaults. The
    // draw/capture owners copy this carrier; later register writes cannot change its launch facts.
    const auto observe_launch = [&](uint32_t reg, bool& available, uint32_t& word) {
        if (const auto value = st.cx.find(reg); value != st.cx.end()) {
            available = true;
            word = value->second;
        }
    };
    auto& launch = rs.ps_raster_launch;
    observe_launch(P::PA_SC_SHADER_CONTROL, launch.sc_shader_control_available,
                   launch.sc_shader_control);
    observe_launch(P::PA_SC_MODE_CNTL_0, launch.sc_mode_cntl_0_available, launch.sc_mode_cntl_0);
    observe_launch(P::PA_SC_MODE_CNTL_1, launch.sc_mode_cntl_1_available, launch.sc_mode_cntl_1);
    observe_launch(P::PA_SC_AA_CONFIG, launch.sc_aa_config_available, launch.sc_aa_config);
    observe_launch(P::DB_SHADER_CONTROL, launch.db_shader_control_available,
                   launch.db_shader_control);
    rs.ps_wave32 = PM4_FIELD(rd(st.cx, P::SPI_PS_IN_CONTROL),
                             SPI_PS_IN_CONTROL, PS_W32_EN) != 0;

    // Color MRT 0 (context register file).
    rs.color0_base            = addr_of(rd(st.cx, P::CB_COLOR0_BASE), rd(st.cx, P::CB_COLOR0_BASE_EXT));
    const uint32_t cinfo       = rd(st.cx, P::CB_COLOR0_INFO);
    rs.color0_format           = PM4_FIELD(cinfo, CB_COLOR0_INFO, FORMAT);
    rs.color0_number_type      = PM4_FIELD(cinfo, CB_COLOR0_INFO, NUMBER_TYPE);
    rs.color0_comp_swap        = PM4_FIELD(cinfo, CB_COLOR0_INFO, COMP_SWAP);

    auto color_attrib2 = st.cx.find(P::CB_COLOR0_ATTRIB2);
    if (color_attrib2 != st.cx.end()) {
        rs.color0_has_extent = true;
        rs.color0_width  = PM4_FIELD(color_attrib2->second, CB_COLOR0_ATTRIB2, MIP0_WIDTH) + 1u;
        rs.color0_height = PM4_FIELD(color_attrib2->second, CB_COLOR0_ATTRIB2, MIP0_HEIGHT) + 1u;
    }

    // Diagnostic (PROSPER_MSAA_LOG): report MSAA sample/fragment programming and the CB color mode so we
    // can tell whether a title uses MSAA + hardware resolve (CB_COLOR_CONTROL.MODE=3), which prosper renders
    // single-sample and does not yet resolve. Gated; no default behavior change.
    if (PROSPER_ENV_ON("PROSPER_MSAA_LOG")) {
        const uint32_t cattr    = st.cx.count(P::CB_COLOR0_ATTRIB)   ? rd(st.cx, P::CB_COLOR0_ATTRIB)   : 0u;
        const uint32_t aacfg    = st.cx.count(P::PA_SC_AA_CONFIG)    ? rd(st.cx, P::PA_SC_AA_CONFIG)    : 0u;
        const uint32_t modecntl = st.cx.count(P::PA_SC_MODE_CNTL_0)  ? rd(st.cx, P::PA_SC_MODE_CNTL_0)  : 0u;
        const uint32_t ctrl     = st.cx.count(P::CB_COLOR_CONTROL)   ? rd(st.cx, P::CB_COLOR_CONTROL)   : 0u;
        const uint32_t nsamp  = PM4_FIELD(cattr, CB_COLOR0_ATTRIB, NUM_SAMPLES);
        const uint32_t aa_ns  = PM4_FIELD(aacfg, PA_SC_AA_CONFIG, MSAA_NUM_SAMPLES);
        const uint32_t msaaen = PM4_FIELD(modecntl, PA_SC_MODE_CNTL_0, MSAA_ENABLE);
        const uint32_t cbmode = PM4_FIELD(ctrl, CB_COLOR_CONTROL, MODE);
        const uint64_t c1base  = addr_of(rd(st.cx, P::CB_COLOR1_BASE), rd(st.cx, P::CB_COLOR1_BASE_EXT));
        const uint32_t tmask   = st.cx.count(P::CB_TARGET_MASK) ? rd(st.cx, P::CB_TARGET_MASK) : 0xffffffffu;
        fprintf(stderr, "[msaa] color0=0x%llx fmt=%u %ux%u ATTRIB.NUM_SAMPLES=%u(=%ux) "
                        "AA.NUM_SAMPLES=%u(=%ux) MSAA_ENABLE=%u CB_MODE=%u color1=0x%llx tgtmask=0x%x\n",
                (unsigned long long)rs.color0_base, rs.color0_format, rs.color0_width, rs.color0_height,
                nsamp, 1u << nsamp, aa_ns, 1u << aa_ns, msaaen, cbmode,
                (unsigned long long)c1base, tmask);
    }

    // CB fast-clear color (CB_COLOR0_CLEAR_WORD0/1). Present only when the game programs a fast-clear
    // for MRT 0; the words carry the clear value in the target's pixel format (decoded in resolve).
    rs.color0_has_clear   = st.cx.count(P::CB_COLOR0_CLEAR_WORD0) || st.cx.count(P::CB_COLOR0_CLEAR_WORD1);
    rs.color0_clear_word0 = st.cx.count(P::CB_COLOR0_CLEAR_WORD0) ? rd(st.cx, P::CB_COLOR0_CLEAR_WORD0) : 0u;
    rs.color0_clear_word1 = st.cx.count(P::CB_COLOR0_CLEAR_WORD1) ? rd(st.cx, P::CB_COLOR0_CLEAR_WORD1) : 0u;
    // PROSPER_CLEARLOG=1 -- diagnostic only, no behaviour change. `st.cx` is the PERSISTENT context
    // register map, so `count()` answers "has this register ever been written", not "was it written
    // for THIS target". If a title programs a fast-clear once and later binds a different colour
    // target without reprogramming it, the stale value still reaches the render pass as its loadOp
    // clear. This prints what each resolve actually decided, keyed to the target it decided it for,
    // so that hypothesis can be confirmed or killed on a real run before anything is changed (#2014).
    //
    // IT MUST STAY BELOW THE TWO ASSIGNMENTS ABOVE. It used to sit above them and read
    // `rs.color0_clear_word0`/`_word1` while they still held `RenderState`'s member initializer,
    // so EVERY line this diagnostic has ever printed said `word0=0x00000000 word1=0x00000000` --
    // in every title, for every target, whatever the guest programmed. That is the worst shape a
    // diagnostic can take: not silence, which invites suspicion, but a confident constant that
    // reads as a measurement. On #2014 a whole hypothesis was retired on it ("across a 320 s run
    // all 33 distinct combinations report word0=0x00000000, so the decode cannot produce this
    // title's colour"), and the run could not have produced any other number. The dedup key was
    // built from the same unassigned field, so the "distinct combinations" it counted were really
    // just distinct (base, format) pairs.
    // NOLINTNEXTLINE(concurrency-mt-unsafe): per-submit sample (env_submit.hpp)
    const bool clearlog_armed = PROSPER_ENV_ON_PER_SUBMIT("PROSPER_CLEARLOG");
    // NOLINTNEXTLINE(concurrency-mt-unsafe): the value is read live, and only once armed
    if (const char* clearlog = clearlog_armed ? std::getenv("PROSPER_CLEARLOG") : nullptr) {
        if (clearlog[0] == '1' && clearlog[1] == '\0') {
            static std::mutex clear_mutex;
            static std::set<std::tuple<uint64_t, uint32_t, uint32_t>> clear_seen;
            bool first = false;
            {
                std::lock_guard<std::mutex> lock(clear_mutex);
                first = clear_seen.emplace(rs.color0_base, rs.color0_format,
                                           rs.color0_clear_word0).second;
            }
            if (first)
                fprintf(stderr,
                        "[clearlog] color0_base=0x%llx fmt=%u numtype=%u swap=%u has_clear=%d "
                        "word0=0x%08x word1=0x%08x\n",
                        (unsigned long long)rs.color0_base, rs.color0_format,
                        rs.color0_number_type, rs.color0_comp_swap, (int)rs.color0_has_clear,
                        rs.color0_clear_word0, rs.color0_clear_word1);
        }
    }

    // Color MRT 1 uses the same field layouts as MRT0, with the RDNA2 target-block stride encoded by
    // the named register constants in pm4_registers.hpp.
    rs.color1_base = addr_of(rd(st.cx, P::CB_COLOR1_BASE), rd(st.cx, P::CB_COLOR1_BASE_EXT));
    const uint32_t cinfo1 = rd(st.cx, P::CB_COLOR1_INFO);
    rs.color1_format = PM4_FIELD(cinfo1, CB_COLOR0_INFO, FORMAT);
    rs.color1_number_type = PM4_FIELD(cinfo1, CB_COLOR0_INFO, NUMBER_TYPE);
    rs.color1_comp_swap = PM4_FIELD(cinfo1, CB_COLOR0_INFO, COMP_SWAP);
    auto color1_attrib2 = st.cx.find(P::CB_COLOR1_ATTRIB2);
    if (color1_attrib2 != st.cx.end()) {
        rs.color1_has_extent = true;
        rs.color1_width = PM4_FIELD(color1_attrib2->second, CB_COLOR0_ATTRIB2, MIP0_WIDTH) + 1u;
        rs.color1_height = PM4_FIELD(color1_attrib2->second, CB_COLOR0_ATTRIB2, MIP0_HEIGHT) + 1u;
    }
    rs.color1_has_clear = st.cx.count(P::CB_COLOR1_CLEAR_WORD0) ||
                          st.cx.count(P::CB_COLOR1_CLEAR_WORD1);
    rs.color1_clear_word0 = st.cx.count(P::CB_COLOR1_CLEAR_WORD0)
        ? rd(st.cx, P::CB_COLOR1_CLEAR_WORD0) : 0u;
    rs.color1_clear_word1 = st.cx.count(P::CB_COLOR1_CLEAR_WORD1)
        ? rd(st.cx, P::CB_COLOR1_CLEAR_WORD1) : 0u;

    // Complete RDNA2 MRT programming. CB_COLORn's main block has a 0xf-register stride; BASE_EXT
    // and ATTRIB2 are dense arrays. Keep the named MRT0/MRT1 fields above for source compatibility,
    // while every new consumer uses this hardware-sized array.
    for (uint32_t slot = 0; slot < rs.color_targets.size(); ++slot) {
        constexpr uint32_t kColorRegisterStride = 0xf;
        ColorTargetState& target = rs.color_targets[slot];
        const uint32_t base_reg = P::CB_COLOR0_BASE + slot * kColorRegisterStride;
        const uint32_t info_reg = P::CB_COLOR0_INFO + slot * kColorRegisterStride;
        const uint32_t clear0_reg = P::CB_COLOR0_CLEAR_WORD0 + slot * kColorRegisterStride;
        const uint32_t clear1_reg = clear0_reg + 1u;
        target.allocation_base =
            addr_of(rd(st.cx, base_reg), rd(st.cx, P::CB_COLOR0_BASE_EXT + slot));
        target.base = target.allocation_base;
        const uint32_t info = rd(st.cx, info_reg);
        target.format = PM4_FIELD(info, CB_COLOR0_INFO, FORMAT);
        target.number_type = PM4_FIELD(info, CB_COLOR0_INFO, NUMBER_TYPE);
        target.comp_swap = PM4_FIELD(info, CB_COLOR0_INFO, COMP_SWAP);
        if (PM4_FIELD(info, CB_COLOR0_INFO, DCC_ENABLE))
            target.dcc_base =
                (uint64_t{rd(st.cx, P::CB_COLOR0_DCC_BASE + slot * kColorRegisterStride)} << 8u) |
                (uint64_t{rd(st.cx, P::CB_COLOR0_DCC_BASE_EXT + slot) & 0xffu} << 40u);
        const uint32_t view_reg = P::CB_COLOR0_VIEW + slot * kColorRegisterStride;
        const auto view_it = st.cx.find(view_reg);
        const uint32_t view = view_it == st.cx.end() ? 0u : view_it->second;
        target.has_view = view_it != st.cx.end();
        target.slice_start = PM4_FIELD(view, CB_COLOR0_VIEW, SLICE_START);
        target.slice_max = PM4_FIELD(view, CB_COLOR0_VIEW, SLICE_MAX);
        target.mip_level = PM4_FIELD(view, CB_COLOR0_VIEW, MIP_LEVEL);
        const auto attrib2 = st.cx.find(P::CB_COLOR0_ATTRIB2 + slot);
        if (attrib2 != st.cx.end()) {
            target.has_extent = true;
            target.width = PM4_FIELD(attrib2->second, CB_COLOR0_ATTRIB2, MIP0_WIDTH) + 1u;
            target.height = PM4_FIELD(attrib2->second, CB_COLOR0_ATTRIB2, MIP0_HEIGHT) + 1u;
            target.max_mip = PM4_FIELD(attrib2->second, CB_COLOR0_ATTRIB2, MAX_MIP);
        }
        const auto attrib3_it = st.cx.find(P::CB_COLOR0_ATTRIB3 + slot);
        const uint32_t attrib3 = attrib3_it == st.cx.end() ? 0u : attrib3_it->second;
        target.has_attrib3 = attrib3_it != st.cx.end();
        target.mip0_depth = PM4_FIELD(attrib3, CB_COLOR0_ATTRIB3, MIP0_DEPTH);
        target.resource_type = PM4_FIELD(attrib3, CB_COLOR0_ATTRIB3, RESOURCE_TYPE);
        target.color_sw_mode = PM4_FIELD(attrib3, CB_COLOR0_ATTRIB3, COLOR_SW_MODE);
        target.log2_samples = PM4_FIELD(rd(st.cx, P::CB_COLOR0_ATTRIB + slot * kColorRegisterStride),
                                        CB_COLOR0_ATTRIB, NUM_SAMPLES);

        // The CB base is the allocation origin, not necessarily the address of the selected view.
        // GTA V's environment-lighting pass renders a six-level 1024x512 R11G11B10F chain by keeping
        // BASE fixed and advancing VIEW.MIP_LEVEL. Treating all six draws as mip 0 made every pass
        // overwrite one surface and left the later lighting shader sampling stale guest bytes.
        if (target.has_extent && target.base && target.mip_level <= target.max_mip) {
            const uint32_t mip0_width = target.width;
            const uint32_t mip0_height = target.height;
            const uint32_t bytes_per_texel = color_format_bytes_per_texel(
                target.format, target.number_type, target.comp_swap);
            const TiledMipLevelLayout layout = tiled_mip_level_layout(
                mip0_width, mip0_height, bytes_per_texel, target.color_sw_mode,
                target.max_mip, target.mip_level);
            if (layout.supported) {
                target.in_mip_tail = layout.in_tail;
                target.mip_tail_offset = static_cast<uint32_t>(layout.byte_offset);
                target.mip_tail_x = layout.tail_x;
                target.mip_tail_y = layout.tail_y;
                // A tail level too: its bytes start there inside the shared block, and every level
                // of the tail must be a surface of its own.
                if (layout.byte_offset <= UINT64_MAX - target.base)
                    target.base += layout.byte_offset;
                target.width = std::max(mip0_width >> target.mip_level, 1u);
                target.height = std::max(mip0_height >> target.mip_level, 1u);
            }
            // Every slice of a 2D array or cube is a complete mip chain of its own, one stride apart
            // -- the address image_base_level_view() gives a sampled slice. Without it the draws into
            // a cube's six faces all landed on the first (The Forgotten City's sky light: #1890).
            const bool flat = target.resource_type == 1u && !target.log2_samples;
            target.layer_placed = flat && layout.supported;
            if (flat && target.slice_start) {
                const size_t stride = tiled_mip_chain_bytes(
                    mip0_width, mip0_height, bytes_per_texel, target.color_sw_mode, target.max_mip);
                if (stride && target.slice_start <= (UINT64_MAX - target.base) / stride)
                    target.base += uint64_t{target.slice_start} * stride;
                else {
                    target.layer_placed = false;
                    report_unplaced_slice(target);
                }
            }
        }
        target.has_clear = st.cx.count(clear0_reg) || st.cx.count(clear1_reg);
        target.clear_word0 = st.cx.count(clear0_reg) ? rd(st.cx, clear0_reg) : 0u;
        target.clear_word1 = st.cx.count(clear1_reg) ? rd(st.cx, clear1_reg) : 0u;
    }

    // The named MRT0/MRT1 fields are compatibility aliases used by older capture and backend paths.
    // Keep them identical to the complete array after applying CB_COLORn_VIEW.
    rs.color0_base = rs.color_targets[0].base;
    rs.color0_has_extent = rs.color_targets[0].has_extent;
    rs.color0_width = rs.color_targets[0].width;
    rs.color0_height = rs.color_targets[0].height;
    rs.color1_base = rs.color_targets[1].base;
    rs.color1_has_extent = rs.color_targets[1].has_extent;
    rs.color1_width = rs.color_targets[1].width;
    rs.color1_height = rs.color_targets[1].height;

    // Depth/stencil test state (decoded fields of DB_DEPTH_CONTROL).
    const uint32_t dc = rd(st.cx, P::DB_DEPTH_CONTROL);
    rs.stencil_enable = PM4_FIELD(dc, DB_DEPTH_CONTROL, STENCIL_ENABLE) != 0;
    rs.z_enable       = PM4_FIELD(dc, DB_DEPTH_CONTROL, Z_ENABLE) != 0;
    rs.z_write_enable = PM4_FIELD(dc, DB_DEPTH_CONTROL, Z_WRITE_ENABLE) != 0;
    rs.zfunc          = PM4_FIELD(dc, DB_DEPTH_CONTROL, ZFUNC);
    rs.depth_bounds_enable = PM4_FIELD(dc, DB_DEPTH_CONTROL, DEPTH_BOUNDS_ENABLE) != 0;
    rs.depth_bounds_min = flt(rd(st.cx, P::DB_DEPTH_BOUNDS_MIN));
    rs.depth_bounds_max = flt(rd(st.cx, P::DB_DEPTH_BOUNDS_MAX));

    // Depth/stencil clear values (DB_DEPTH_CLEAR = IEEE-754 float, DB_STENCIL_CLEAR = 8-bit). Present
    // only when the game programmed them; the depth attachment's LOAD_OP_CLEAR must use the guest's
    // value (not a fixed 0.5) or a standard depth test wrongly rejects fragments (#371).
    rs.has_depth_clear     = st.cx.count(P::DB_DEPTH_CLEAR) != 0;
    rs.has_stencil_clear   = st.cx.count(P::DB_STENCIL_CLEAR) != 0;
    rs.depth_clear_value   = rs.has_depth_clear ? flt(rd(st.cx, P::DB_DEPTH_CLEAR)) : 1.0f;
    rs.stencil_clear_value = PM4_FIELD(rd(st.cx, P::DB_STENCIL_CLEAR), DB_STENCIL_CLEAR, CLEAR);
    rs.db_render_control   = rd(st.cx, P::DB_RENDER_CONTROL);
    rs.depth_clear_enable = PM4_FIELD(rs.db_render_control, DB_RENDER_CONTROL, DEPTH_CLEAR_ENABLE) != 0;
    rs.stencil_clear_enable = PM4_FIELD(rs.db_render_control, DB_RENDER_CONTROL, STENCIL_CLEAR_ENABLE) != 0;
    rs.depth_read_base = addr_of(rd(st.cx, P::DB_Z_READ_BASE), rd(st.cx, P::DB_Z_READ_BASE_HI));
    rs.depth_write_base = addr_of(rd(st.cx, P::DB_Z_WRITE_BASE), rd(st.cx, P::DB_Z_WRITE_BASE_HI));
    rs.stencil_read_base = addr_of(rd(st.cx, P::DB_STENCIL_READ_BASE), rd(st.cx, P::DB_STENCIL_READ_BASE_HI));
    rs.stencil_write_base = addr_of(rd(st.cx, P::DB_STENCIL_WRITE_BASE), rd(st.cx, P::DB_STENCIL_WRITE_BASE_HI));
    // #1353: on GFX10 the READ and WRITE base registers describe ONE surface — drivers program
    // both from a single address (the split is a pre-GFX10 TC-compat remnant), so a lone zero on
    // either side is never a coherent state. Blue Prince's Gen5 indirect register arenas carry
    // stale slots that parse as (DB_Z_WRITE_BASE, 0) AFTER the real pair write in the SAME array
    // (PROSPER_DBBASETRACE capture on the issue; the #1335 screen-scissor fold is the same
    // family), leaving every shadow-caster pass with (read=P, write=0) and splitting the
    // persistent-DS identity. Recover the clobbered half from its partner and log fail-visibly;
    // a genuine unbind writes both halves 0 and is untouched. Divergent NONZERO pairs are kept
    // as-is (not observed; hardware would not produce them either).
    const auto recover_pair = [](uint64_t& a, uint64_t& b, const char* which) {
        if (a == b || (a && b)) return;
        static std::atomic<int> logged{0};
        if (logged.fetch_add(1) < 8)
            fprintf(stderr,
                    "[render_state] lone-zero DB %s base recovered from partner "
                    "(read=0x%llx write=0x%llx, #1353 stale arena slot)\n",
                    which, (unsigned long long)a, (unsigned long long)b);
        if (!a) a = b; else b = a;
    };
    recover_pair(rs.depth_read_base, rs.depth_write_base, "Z");
    recover_pair(rs.stencil_read_base, rs.stencil_write_base, "STENCIL");
    rs.db_depth_view = rd(st.cx, P::DB_DEPTH_VIEW);
    rs.db_render_override = rd(st.cx, P::DB_RENDER_OVERRIDE);
    rs.db_render_override2 = rd(st.cx, P::DB_RENDER_OVERRIDE2);
    rs.htile_data_base = addr_of(rd(st.cx, P::DB_HTILE_DATA_BASE), rd(st.cx, P::DB_HTILE_DATA_BASE_HI));
    rs.has_db_depth_size_xy = st.cx.count(P::DB_DEPTH_SIZE_XY) != 0;
    rs.db_depth_size_xy = rd(st.cx, P::DB_DEPTH_SIZE_XY);
    rs.db_dfsm_control = rd(st.cx, P::DB_DFSM_CONTROL);
    rs.db_depth_info = rd(st.cx, P::DB_DEPTH_INFO);
    rs.db_z_info = rd(st.cx, P::DB_Z_INFO);
    rs.db_stencil_info = rd(st.cx, P::DB_STENCIL_INFO);
    rs.db_depth_size = rd(st.cx, P::DB_DEPTH_SIZE);
    rs.db_depth_slice = rd(st.cx, P::DB_DEPTH_SLICE);
    rs.db_htile_surface = rd(st.cx, P::DB_HTILE_SURFACE);
    rs.db_rmi_l2_cache_control = rd(st.cx, P::DB_RMI_L2_CACHE_CONTROL);
    rs.db_shader_control = rd(st.cx, P::DB_SHADER_CONTROL);
    rs.stencil_test_val_export_enable =
        PM4_FIELD(rs.db_shader_control, DB_SHADER_CONTROL, STENCIL_TEST_VAL_EXPORT_ENABLE) != 0;
    rs.stencil_op_val_export_enable =
        PM4_FIELD(rs.db_shader_control, DB_SHADER_CONTROL, STENCIL_OP_VAL_EXPORT_ENABLE) != 0;

    // Color blend state (decoded fields of CB_BLEND0_CONTROL).
    const uint32_t bc = rd(st.cx, P::CB_BLEND0_CONTROL);
    rs.blend_enable    = PM4_FIELD(bc, CB_BLEND0_CONTROL, ENABLE) != 0;
    rs.color_src_blend = PM4_FIELD(bc, CB_BLEND0_CONTROL, COLOR_SRCBLEND);
    rs.color_dst_blend = PM4_FIELD(bc, CB_BLEND0_CONTROL, COLOR_DESTBLEND);
    rs.color_comb_fcn  = PM4_FIELD(bc, CB_BLEND0_CONTROL, COLOR_COMB_FCN);
    // Separate alpha blend (#381): the alpha channel has its own factors/op when SEPARATE_ALPHA_BLEND
    // is set (a common UI/premultiplied pattern: color SrcAlpha/OneMinusSrcAlpha but alpha One/OneMinus).
    rs.separate_alpha_blend = PM4_FIELD(bc, CB_BLEND0_CONTROL, SEPARATE_ALPHA_BLEND) != 0;
    rs.alpha_src_blend = PM4_FIELD(bc, CB_BLEND0_CONTROL, ALPHA_SRCBLEND);
    rs.alpha_dst_blend = PM4_FIELD(bc, CB_BLEND0_CONTROL, ALPHA_DESTBLEND);
    rs.alpha_comb_fcn  = PM4_FIELD(bc, CB_BLEND0_CONTROL, ALPHA_COMB_FCN);
    rs.disable_rop3    = PM4_FIELD(bc, CB_BLEND0_CONTROL, DISABLE_ROP3) != 0;

    const uint32_t bc1 = rd(st.cx, P::CB_BLEND1_CONTROL);
    rs.blend1_enable = PM4_FIELD(bc1, CB_BLEND0_CONTROL, ENABLE) != 0;
    rs.color1_src_blend = PM4_FIELD(bc1, CB_BLEND0_CONTROL, COLOR_SRCBLEND);
    rs.color1_dst_blend = PM4_FIELD(bc1, CB_BLEND0_CONTROL, COLOR_DESTBLEND);
    rs.color1_comb_fcn = PM4_FIELD(bc1, CB_BLEND0_CONTROL, COLOR_COMB_FCN);
    rs.separate_alpha_blend1 = PM4_FIELD(bc1, CB_BLEND0_CONTROL, SEPARATE_ALPHA_BLEND) != 0;
    rs.alpha1_src_blend = PM4_FIELD(bc1, CB_BLEND0_CONTROL, ALPHA_SRCBLEND);
    rs.alpha1_dst_blend = PM4_FIELD(bc1, CB_BLEND0_CONTROL, ALPHA_DESTBLEND);
    rs.alpha1_comb_fcn = PM4_FIELD(bc1, CB_BLEND0_CONTROL, ALPHA_COMB_FCN);
    rs.disable_rop3_1 = PM4_FIELD(bc1, CB_BLEND0_CONTROL, DISABLE_ROP3) != 0;

    for (uint32_t slot = 0; slot < rs.color_targets.size(); ++slot) {
        ColorTargetState& target = rs.color_targets[slot];
        const uint32_t blend = rd(st.cx, P::CB_BLEND0_CONTROL + slot);
        target.blend_enable = PM4_FIELD(blend, CB_BLEND0_CONTROL, ENABLE) != 0;
        target.color_src_blend = PM4_FIELD(blend, CB_BLEND0_CONTROL, COLOR_SRCBLEND);
        target.color_dst_blend = PM4_FIELD(blend, CB_BLEND0_CONTROL, COLOR_DESTBLEND);
        target.color_comb_fcn = PM4_FIELD(blend, CB_BLEND0_CONTROL, COLOR_COMB_FCN);
        target.separate_alpha_blend =
            PM4_FIELD(blend, CB_BLEND0_CONTROL, SEPARATE_ALPHA_BLEND) != 0;
        target.alpha_src_blend = PM4_FIELD(blend, CB_BLEND0_CONTROL, ALPHA_SRCBLEND);
        target.alpha_dst_blend = PM4_FIELD(blend, CB_BLEND0_CONTROL, ALPHA_DESTBLEND);
        target.alpha_comb_fcn = PM4_FIELD(blend, CB_BLEND0_CONTROL, ALPHA_COMB_FCN);
        target.disable_rop3 = PM4_FIELD(blend, CB_BLEND0_CONTROL, DISABLE_ROP3) != 0;
    }

    // Faithful raw state registers.
    rs.db_depth_control  = dc;
    // Rasterizer cull/front-face/polygon mode (#456). Absent -> 0 -> CULL_NONE/CCW/FILL (prior default).
    rs.pa_su_sc_mode_cntl = rd(st.cx, P::PA_SU_SC_MODE_CNTL);
    rs.pa_su_poly_offset_front_scale  = rd(st.cx, P::PA_SU_POLY_OFFSET_FRONT_SCALE);
    rs.pa_su_poly_offset_front_offset = rd(st.cx, P::PA_SU_POLY_OFFSET_FRONT_OFFSET);
    rs.pa_su_poly_offset_back_scale   = rd(st.cx, P::PA_SU_POLY_OFFSET_BACK_SCALE);
    rs.pa_su_poly_offset_back_offset  = rd(st.cx, P::PA_SU_POLY_OFFSET_BACK_OFFSET);
    rs.pa_su_poly_offset_clamp        = rd(st.cx, P::PA_SU_POLY_OFFSET_CLAMP);
    rs.pa_su_poly_offset_db_fmt_cntl  = rd(st.cx, P::PA_SU_POLY_OFFSET_DB_FMT_CNTL);
    // Stencil op + ref/mask registers (absent -> 0; stencil_enable already gates whether they apply).
    rs.db_stencil_control   = st.cx.count(P::DB_STENCIL_CONTROL)   ? rd(st.cx, P::DB_STENCIL_CONTROL)   : 0u;
    rs.db_stencilrefmask    = st.cx.count(P::DB_STENCILREFMASK)    ? rd(st.cx, P::DB_STENCILREFMASK)    : 0u;
    rs.db_stencilrefmask_bf = st.cx.count(P::DB_STENCILREFMASK_BF) ? rd(st.cx, P::DB_STENCILREFMASK_BF) : 0u;
    // PROSPER_STENCILLOG (gated, off by default): the guest's RAW depth/stencil register dwords per
    // stencil-enabled draw — ground truth for compare/op decode questions (the translated fields
    // above can be audited against exactly what the title programmed). Dedup on change.
    if (rs.stencil_enable && PROSPER_ENV_ON("PROSPER_STENCILLOG")) {
        static thread_local uint32_t last_dc, last_sc, last_rm, last_rmb, last_prim = 0xFFFFFFFFu;
        if (dc != last_dc || rs.db_stencil_control != last_sc ||
            rs.db_stencilrefmask != last_rm || rs.db_stencilrefmask_bf != last_rmb ||
            rs.prim_type != last_prim) {
            last_dc = dc; last_sc = rs.db_stencil_control;
            last_rm = rs.db_stencilrefmask; last_rmb = rs.db_stencilrefmask_bf; last_prim = rs.prim_type;
            fprintf(stderr, "[stencil-raw] dc=%08x sc=%08x rm=%08x rmb=%08x prim=%u backface_en=%u\n",
                    dc, rs.db_stencil_control, rs.db_stencilrefmask, rs.db_stencilrefmask_bf,
                    rs.prim_type, PM4_FIELD(dc, DB_DEPTH_CONTROL, BACKFACE_ENABLE));
        }
    }
    rs.has_cb_color_control = st.cx.count(P::CB_COLOR_CONTROL) != 0;
    rs.cb_color_control  = rd(st.cx, P::CB_COLOR_CONTROL);
    rs.cb_blend0_control = bc;
    // CB_TARGET_MASK (per-MRT color write mask). The AGC driver defaults it to write-all when the game
    // does not program register 0x8E explicitly — and this game NEVER emits it (verified with
    // PROSPER_RESDUMP: the title/cutscene bind CB_COLOR0_BASE/INFO but no 0x8E), relying on that default.
    // Our register file starts empty, so an ABSENT CB_TARGET_MASK must resolve to write-all (0xF per MRT),
    // NOT 0 — reading 0 dropped every color draw (color_write_mask==0 skip), i.e. the "blue screen" where
    // the real art rendered only under PROSPER_FORCE_COLORWRITE. A register that IS present (even 0) is
    // honored, so a genuine depth-only pass that programs mask 0 still skips correctly.
    rs.has_cb_target_mask = st.cx.count(P::CB_TARGET_MASK) != 0;
    rs.cb_target_mask    = st.cx.count(P::CB_TARGET_MASK) ? rd(st.cx, P::CB_TARGET_MASK) : 0xFFFFFFFFu;
    // CB_SHADER_MASK is programmed from the pixel shader's color-export contract. Like the target
    // mask, an absent register must not suppress color in synthetic/legacy command streams. The
    // resolved Vulkan write mask intersects both registers so channels the shader does not export
    // preserve their existing attachment contents (AMD RDNA2 EXP EN semantics, Table 56).
    rs.has_cb_shader_mask = st.cx.count(P::CB_SHADER_MASK) != 0;
    rs.cb_shader_mask    = st.cx.count(P::CB_SHADER_MASK) ? rd(st.cx, P::CB_SHADER_MASK) : 0xFFFFFFFFu;
    rs.spi_shader_col_format = st.cx.count(P::SPI_SHADER_COL_FORMAT)
        ? rd(st.cx, P::SPI_SHADER_COL_FORMAT) : 0u;
    rs.sx_ps_downconvert = st.cx.count(P::SX_PS_DOWNCONVERT)
        ? rd(st.cx, P::SX_PS_DOWNCONVERT) : 0u;
    rs.position_output.has_pos_format = st.cx.count(P::SPI_SHADER_POS_FORMAT) != 0;
    rs.position_output.has_vs_out_control = st.cx.count(P::PA_CL_VS_OUT_CNTL) != 0;
    rs.position_output.pos_format = rd(st.cx, P::SPI_SHADER_POS_FORMAT);
    rs.position_output.vs_out_control = rd(st.cx, P::PA_CL_VS_OUT_CNTL);

    // Viewport 0 transform (guest floats; all-zero when never programmed).
    rs.vport_xscale  = flt(rd(st.cx, P::PA_CL_VPORT_XSCALE));
    rs.vport_xoffset = flt(rd(st.cx, P::PA_CL_VPORT_XOFFSET));
    rs.vport_yscale  = flt(rd(st.cx, P::PA_CL_VPORT_YSCALE));
    rs.vport_yoffset = flt(rd(st.cx, P::PA_CL_VPORT_YOFFSET));
    rs.vport_zscale  = flt(rd(st.cx, P::PA_CL_VPORT_ZSCALE));
    rs.vport_zoffset = flt(rd(st.cx, P::PA_CL_VPORT_ZOFFSET));

    // AMD's rasterization contract intersects screen, window, generic, and optionally viewport
    // scissors. Window-space rectangles apply PA_SC_WINDOW_OFFSET independently unless their own
    // WINDOW_OFFSET_DISABLE bit is set. AGC initializes every rectangle to [0,16384), so missing
    // members of a partially-programmed state use that published driver default rather than zero.
    const uint32_t scissor_registers[] = {
        P::PA_SC_SCREEN_SCISSOR_TL, P::PA_SC_SCREEN_SCISSOR_BR,
        P::PA_SC_WINDOW_OFFSET, P::PA_SC_WINDOW_SCISSOR_TL, P::PA_SC_WINDOW_SCISSOR_BR,
        P::PA_SC_GENERIC_SCISSOR_TL, P::PA_SC_GENERIC_SCISSOR_BR,
        P::PA_SC_VPORT_SCISSOR_0_TL, P::PA_SC_VPORT_SCISSOR_0_BR, P::PA_SC_MODE_CNTL_0,
    };
    rs.has_scissor = std::any_of(std::begin(scissor_registers), std::end(scissor_registers),
                                 [&](uint32_t reg) { return st.cx.count(reg) != 0; });
    if (rs.has_scissor) {
        uint32_t screen_tl = st.cx.count(P::PA_SC_SCREEN_SCISSOR_TL)
            ? rd(st.cx, P::PA_SC_SCREEN_SCISSOR_TL) : 0u;
        uint32_t screen_br = st.cx.count(P::PA_SC_SCREEN_SCISSOR_BR)
            ? rd(st.cx, P::PA_SC_SCREEN_SCISSOR_BR) : 0x40004000u;
        // #1335: a PRESENT-but-degenerate screen pair (BR <= TL on either axis) is never a
        // coherently-programmed state — no draw intends a zero-area SCREEN scissor (the same
        // contract as the window-offset recovery below). Blue Prince writes the TL thousands of
        // times per route and the BR exactly once, with 0, folded out of a foreign span inside an
        // indirect-register arena at the Day One transition; honoring it blanks every subsequent
        // draw and freezes the presented frame (full evidence chain on the issue). Real hardware
        // keeps the register's initialized full-screen value because that byte range is not
        // consumed as a register write. Substitute the full default and log fail-visibly; genuine
        // per-pass closes arrive via the WINDOW/GENERIC/VPORT rects, which stay fully honored.
        // Both halves are reset, not only the BR: a degenerate partner poisons trust in the pair
        // (the observed live TL of (0,1024) would otherwise clip 1024 of 1080 rows on its own),
        // and the init state is the only coherent recovery target.
        {
            const auto s16 = [](uint32_t v, uint32_t shift) {
                return static_cast<int32_t>(static_cast<int16_t>((v >> shift) & 0xffffu));
            };
            if (s16(screen_br, 0) <= s16(screen_tl, 0) ||
                s16(screen_br, 16) <= s16(screen_tl, 16)) {
                static std::atomic<int> logged{0};
                if (logged.fetch_add(1) < 8)
                    fprintf(stderr,
                            "[scissor] degenerate SCREEN pair recovered: tl=%08x br=%08x -> "
                            "full (#1335)\n",
                            screen_tl, screen_br);
                screen_tl = 0u;
                screen_br = 0x40004000u;
            }
        }
        const uint32_t window_offset = st.cx.count(P::PA_SC_WINDOW_OFFSET)
            ? rd(st.cx, P::PA_SC_WINDOW_OFFSET) : 0u;
        const uint32_t window_tl = st.cx.count(P::PA_SC_WINDOW_SCISSOR_TL)
            ? rd(st.cx, P::PA_SC_WINDOW_SCISSOR_TL) : 0x80000000u;
        const uint32_t window_br = st.cx.count(P::PA_SC_WINDOW_SCISSOR_BR)
            ? rd(st.cx, P::PA_SC_WINDOW_SCISSOR_BR) : 0x40004000u;
        const uint32_t generic_tl = st.cx.count(P::PA_SC_GENERIC_SCISSOR_TL)
            ? rd(st.cx, P::PA_SC_GENERIC_SCISSOR_TL) : 0x80000000u;
        const uint32_t generic_br = st.cx.count(P::PA_SC_GENERIC_SCISSOR_BR)
            ? rd(st.cx, P::PA_SC_GENERIC_SCISSOR_BR) : 0x40004000u;
        const uint32_t viewport_tl = st.cx.count(P::PA_SC_VPORT_SCISSOR_0_TL)
            ? rd(st.cx, P::PA_SC_VPORT_SCISSOR_0_TL) : 0x80000000u;
        const uint32_t viewport_br = st.cx.count(P::PA_SC_VPORT_SCISSOR_0_BR)
            ? rd(st.cx, P::PA_SC_VPORT_SCISSOR_0_BR) : 0x40004000u;
        const uint32_t mode = st.cx.count(P::PA_SC_MODE_CNTL_0)
            ? rd(st.cx, P::PA_SC_MODE_CNTL_0) : 0x2u;

        const int32_t offset_x = static_cast<int16_t>(PM4_FIELD(
            window_offset, PA_SC_WINDOW_OFFSET, WINDOW_X_OFFSET));
        const int32_t offset_y = static_cast<int16_t>(PM4_FIELD(
            window_offset, PA_SC_WINDOW_OFFSET, WINDOW_Y_OFFSET));
        const auto screen = [](uint32_t value) {
            return std::max<int32_t>(0, static_cast<int16_t>(value));
        };

        int32_t left = 0, top = 0, right = 0, bottom = 0;
        // Intersect screen ∩ window ∩ generic ∩ (optional) viewport. `apply_offset` gates whether
        // PA_SC_WINDOW_OFFSET participates at all, so the whole combine can be re-run without it.
        auto combine = [&](bool apply_offset) -> bool {
            left = screen(PM4_FIELD(screen_tl, PA_SC_SCREEN_SCISSOR_TL, TL_X));
            top = screen(PM4_FIELD(screen_tl, PA_SC_SCREEN_SCISSOR_TL, TL_Y));
            right = screen(PM4_FIELD(screen_br, PA_SC_SCREEN_SCISSOR_BR, BR_X));
            bottom = screen(PM4_FIELD(screen_br, PA_SC_SCREEN_SCISSOR_BR, BR_Y));
            const int32_t ox = apply_offset ? offset_x : 0;
            const int32_t oy = apply_offset ? offset_y : 0;
            auto intersect = [&](uint32_t tl_x, uint32_t tl_y, uint32_t br_x, uint32_t br_y,
                                 bool offset_disabled) {
                left = std::max(left, add_scissor_offset(tl_x, ox, offset_disabled));
                top = std::max(top, add_scissor_offset(tl_y, oy, offset_disabled));
                right = std::min(right, add_scissor_offset(br_x, ox, offset_disabled));
                bottom = std::min(bottom, add_scissor_offset(br_y, oy, offset_disabled));
            };
            intersect(PM4_FIELD(window_tl, PA_SC_WINDOW_SCISSOR_TL, TL_X),
                      PM4_FIELD(window_tl, PA_SC_WINDOW_SCISSOR_TL, TL_Y),
                      PM4_FIELD(window_br, PA_SC_WINDOW_SCISSOR_BR, BR_X),
                      PM4_FIELD(window_br, PA_SC_WINDOW_SCISSOR_BR, BR_Y),
                      PM4_FIELD(window_tl, PA_SC_WINDOW_SCISSOR_TL, WINDOW_OFFSET_DISABLE) != 0);
            intersect(PM4_FIELD(generic_tl, PA_SC_GENERIC_SCISSOR_TL, TL_X),
                      PM4_FIELD(generic_tl, PA_SC_GENERIC_SCISSOR_TL, TL_Y),
                      PM4_FIELD(generic_br, PA_SC_GENERIC_SCISSOR_BR, BR_X),
                      PM4_FIELD(generic_br, PA_SC_GENERIC_SCISSOR_BR, BR_Y),
                      PM4_FIELD(generic_tl, PA_SC_GENERIC_SCISSOR_TL, WINDOW_OFFSET_DISABLE) != 0);
            if (PM4_FIELD(mode, PA_SC_MODE_CNTL_0, VPORT_SCISSOR_ENABLE))
                intersect(PM4_FIELD(viewport_tl, PA_SC_VPORT_SCISSOR_0_TL, TL_X),
                          PM4_FIELD(viewport_tl, PA_SC_VPORT_SCISSOR_0_TL, TL_Y),
                          PM4_FIELD(viewport_br, PA_SC_VPORT_SCISSOR_0_BR, BR_X),
                          PM4_FIELD(viewport_br, PA_SC_VPORT_SCISSOR_0_BR, BR_Y),
                          PM4_FIELD(viewport_tl, PA_SC_VPORT_SCISSOR_0_TL,
                                    WINDOW_OFFSET_DISABLE) != 0);
            // #1164: a window offset can push the scissor ENTIRELY off the render target while
            // leaving it non-empty in ABSOLUTE coordinates. E.g. a VPORT rect [0,2048) offset by
            // +2560 becomes [2560,4608): right>left (absolutely non-empty), but its overlap with a
            // 2048-wide target is [max(2560,0), min(4608,2048)) = [2560,2048) = empty. Judge
            // emptiness against the color0 extent so the recover below fires for that off-target
            // case too, not only the absolute-degenerate case #1161 handled. Only when the extent
            // is known (a color pass); a depth-only pass has no extent and keeps the absolute test.
            if (rs.color0_has_extent) {
                const int32_t cw = static_cast<int32_t>(rs.color0_width);
                const int32_t ch = static_cast<int32_t>(rs.color0_height);
                return std::min(right, cw) > std::max(left, 0) &&
                       std::min(bottom, ch) > std::max(top, 0);
            }
            return right > left && bottom > top;
        };

        // A non-zero PA_SC_WINDOW_OFFSET that collapses the intersection to empty has pushed an
        // offset-enabled viewport/window rectangle entirely off the render target. An emitted draw
        // never intends an empty scissor (it would clip the whole frame to nothing), so when the
        // offset is the cause, recover by re-running the combine without it. Observed on Bendy and
        // the Ink Machine (PPSA27616), whose title/menu/gameplay draws leave the VPORT scissor
        // offset-enabled while PA_SC_WINDOW_OFFSET carries a large value; the un-offset scissor is
        // the correct full-target region and the frame renders. #1164 extends the empty test to
        // "empty after clamping to the color0 extent" so in-game draws whose offset shifts the
        // scissor off-target (non-empty in absolute coords) also recover. CONFIDENCE: MED —
        // mechanism verified against the live capture; the un-offset recovery matches hardware.
        if (!combine(/*apply_offset=*/true) && (offset_x != 0 || offset_y != 0))
            combine(/*apply_offset=*/false);
        // PROSPER_SCISSORLOG (#1287 bring-up): print the raw scissor registers whenever the combined
        // rectangle is empty — Blue Prince resolves 699 of ~2,400 Day One draws to [0,0)x[0,0).
        if (right <= left || bottom <= top) {
            static const bool scissor_log = getenv("PROSPER_SCISSORLOG") != nullptr;
            // Atomic like the #1335 recovery log above: extract_render_state runs from
            // DrawRealizationPool workers, so a plain int here was a formal data race (#1345).
            static std::atomic<int> logged{0};
            if (scissor_log && logged.fetch_add(1) < 24) {
                // screen= is the EFFECTIVE pair — the #1335 degenerate-pair recovery above may
                // have substituted the full default; the recovery's own log prints the raw pair.
                fprintf(stderr,
                        "[scissor] EMPTY combined=[%d,%d)-[%d,%d) screen=%08x/%08x window=%08x/%08x "
                        "generic=%08x/%08x vport=%08x/%08x offset=%08x mode=%08x\n",
                        left, top, right, bottom, screen_tl, screen_br, window_tl, window_br,
                        generic_tl, generic_br, viewport_tl, viewport_br, window_offset, mode);
            }
        }
        rs.scissor_left = left; rs.scissor_top = top;
        rs.scissor_right = right; rs.scissor_bottom = bottom;
    }

    return rs;
}

// The render state is a function of the three register files and nothing else, and one draw asks
// for it about ten times over: realization, the owned-wave and scalar-bank admission questions,
// the read-point issuer and the producers each extract it again from the same state. Measured on
// MOUSE: P.I. For Hire (1,350 draws a frame) the extraction was the largest single symbol of the
// whole process, 6.9% of its CPU samples, ahead of the allocator.
//
// So keep answers per thread, named by the context file's content id (RegisterFile, CONTENT
// IDENTITY): equal ids mean equal registers, hence an equal answer. What comes from the other two
// files is a dozen registers, read again each time (take_shader_registers). As many as a submit has draws,
// because the passes that ask each go over all of its draws: with four, every pass computed every
// state again (Syberia's hotel lobby, 5% of the submit thread, 2026-12-25).
//
// Off, and every call computes, when:
//   - PROSPER_NO_RENDER_STATE_MEMO is set -- the control arm of the A/B that justified this;
//   - a diagnostic that reports per CALL rather than per distinct state is armed
//     (PROSPER_MSAA_LOG, PROSPER_STENCILLOG, PROSPER_SCISSORLOG), so their output is unchanged.
// PROSPER_CLEARLOG needs neither: it reports each distinct target once, and every distinct state
// is still computed at least once -- on each thread that sees it.
//
// One thing this changes for the future: an answer computed from a state that another thread was
// writing at that moment used to be wrong for one call and is now wrong until the ids move on.
// Every reader of a state that is still being folded holds the submit lock today; one that did
// not would have to stop reusing.
DrawPrograms extract_draw_programs(const GpuState& st) {
    DrawPrograms programs;
    programs.ps_addr =
        addr_of(rd(st.sh, P::SPI_SHADER_PGM_LO_PS), rd(st.sh, P::SPI_SHADER_PGM_HI_PS));
    programs.es_addr =
        addr_of(rd(st.sh, P::SPI_SHADER_PGM_LO_ES), rd(st.sh, P::SPI_SHADER_PGM_HI_ES));
    const auto control = st.cx.find(P::SPI_PS_IN_CONTROL);
    programs.ps_in_control_available = control != st.cx.end();
    programs.ps_wave32 = programs.ps_in_control_available &&
                         PM4_FIELD(control->second, SPI_PS_IN_CONTROL, PS_W32_EN) != 0;
    return programs;
}

RenderState extract_render_state(const GpuState& st) {
    // NOLINTBEGIN(concurrency-mt-unsafe): four cached environment reads, made once
    static const bool every_call =
        PROSPER_ENV_ON("PROSPER_NO_RENDER_STATE_MEMO") || PROSPER_ENV_ON("PROSPER_MSAA_LOG") ||
        PROSPER_ENV_ON("PROSPER_STENCILLOG") || PROSPER_ENV_ON("PROSPER_SCISSORLOG");
    // NOLINTEND(concurrency-mt-unsafe)
    if (every_call) return extract_render_state_uncached(st);
    struct Remembered {
        uint64_t cx = UINT64_MAX;   // an id no file ever has
        RenderState state;
    };
    struct Set {
        std::array<std::unique_ptr<Remembered>, 4> entries;
        uint32_t oldest = 0;
    };
    thread_local std::array<Set, 256> remembered;
    const uint64_t cx = st.cx.content_id();
    // Draws write a regular number of registers, so their ids step regularly: mix them.
    Set& set = remembered[(cx * 0x9e3779b97f4a7c15ull) >> 56];
    for (const auto& entry : set.entries) {
        if (!entry || entry->cx != cx) continue;
        take_shader_registers(entry->state, st);
        return entry->state;
    }
    std::unique_ptr<Remembered>& slot = set.entries[set.oldest++ % set.entries.size()];
    if (!slot) slot = std::make_unique<Remembered>();
    Remembered& entry = *slot;
    entry.cx = UINT64_MAX;   // not a hit for anybody while it is being filled
    entry.state = extract_render_state_uncached(st);
    entry.cx = cx;
    return entry.state;
}

ColorStateTraceSnapshot snapshot_color_state_trace(const RenderState& rs,
                                                   const ResolvedPipelineState& ps) {
    ColorStateTraceSnapshot out;
    out.es_addr = rs.es_addr;
    out.ps_addr = rs.ps_addr;
    out.has_cb_color_control = rs.has_cb_color_control;
    out.has_cb_target_mask = rs.has_cb_target_mask;
    out.has_cb_shader_mask = rs.has_cb_shader_mask;
    out.cb_color_control = rs.cb_color_control;
    out.cb_color_mode = PM4_FIELD(rs.cb_color_control, CB_COLOR_CONTROL, MODE);
    out.cb_target_mask = rs.cb_target_mask;
    out.cb_shader_mask = rs.cb_shader_mask;
    for (uint32_t slot = 0; slot < out.color_targets.size(); ++slot) {
        out.color_targets[slot] = {
            rs.color_targets[slot].base,
            rs.color_targets[slot].width,
            rs.color_targets[slot].height,
            rs.color_targets[slot].format,
            ps.color_targets[slot].format,
            ps.color_targets[slot].write_mask,
        };
    }
    out.has_depth_extent = rs.has_db_depth_size_xy;
    out.raw_depth_size_xy = rs.db_depth_size_xy;
    if (out.has_depth_extent) {
        out.depth_width = PM4_FIELD(rs.db_depth_size_xy, DB_DEPTH_SIZE_XY, X_MAX) + 1u;
        out.depth_height = PM4_FIELD(rs.db_depth_size_xy, DB_DEPTH_SIZE_XY, Y_MAX) + 1u;
    }
    out.depth_read_base = rs.depth_read_base;
    out.depth_write_base = rs.depth_write_base;
    out.stencil_read_base = rs.stencil_read_base;
    out.stencil_write_base = rs.stencil_write_base;
    out.htile_data_base = rs.htile_data_base;
    return out;
}

bool color_state_trace_matches_dimension(const ColorStateTraceSnapshot& snapshot,
                                         uint32_t width, uint32_t height) {
    return std::any_of(snapshot.color_targets.begin(), snapshot.color_targets.end(),
                       [&](const auto& target) {
                           return target.width == width && target.height == height;
                       });
}

ResolvedPipelineState resolve_pipeline_state(const RenderState& rs) {
    ResolvedPipelineState ps;
    ps.topology      = static_cast<uint32_t>(vk_topology(rs.prim_type));
    ps.color0_format = static_cast<uint32_t>(
        vk_color_format(rs.color0_format, rs.color0_number_type, rs.color0_comp_swap));
    ps.color1_format = rs.color1_format ? static_cast<uint32_t>(
        vk_color_format(rs.color1_format, rs.color1_number_type, rs.color1_comp_swap)) : 0u;
    ps.spi_shader_col_format = rs.spi_shader_col_format;
    ps.sx_ps_downconvert = rs.sx_ps_downconvert;
    // Carry the raw color-state triple through resolution unchanged (#1459). These are pure
    // provenance for the masks computed below: nothing here reads them back, so a resolved pipeline
    // keeps recording WHY its color write mask ended up where it did, not merely what it became.
    ps.has_cb_color_control = rs.has_cb_color_control;
    ps.has_cb_target_mask = rs.has_cb_target_mask;
    ps.has_cb_shader_mask = rs.has_cb_shader_mask;
    ps.cb_color_control = rs.cb_color_control;
    ps.cb_target_mask = rs.cb_target_mask;
    ps.cb_shader_mask = rs.cb_shader_mask;

    // Fast-clear color: decode the CB_COLOR0_CLEAR_WORD when the game programmed one (#309). A
    // decode miss (no fast-clear, or an unmapped format) leaves has_clear_color false and the
    // default opaque-black clear_color, which the backend uses instead of the old debug blue.
    ps.has_clear_color = decode_clear_color(
        rs.color0_format, rs.color0_number_type, rs.color0_comp_swap,
        rs.color0_has_clear, rs.color0_clear_word0, ps.clear_color);
    ps.has_clear_color1 = decode_clear_color(
        rs.color1_format, rs.color1_number_type, rs.color1_comp_swap,
        rs.color1_has_clear, rs.color1_clear_word0, ps.clear_color1);

    ps.depth_test_enable  = rs.z_enable;
    ps.depth_write_enable = rs.z_write_enable;
    ps.depth_compare_op   = vk_compare_op(rs.zfunc);
    ps.depth_bounds_enable = rs.depth_bounds_enable;
    if (ps.depth_bounds_enable) {
        // Vulkan requires bounds inside [0, 1] (without VK_EXT_depth_range_unrestricted), and so
        // does every stored depth a D32 attachment can hold here. Clamping a bound that lies
        // OUTSIDE the stored range toward it changes no outcome -- min < 0 or max > 1 -- but
        // clamping one that lies beyond the far side would: min > 1 clamped to 1 lets a stored 1.0
        // pass, and max < 0 clamped to 0 lets a stored 0.0 (reverse-Z's cleared far plane) pass,
        // where hardware passes nothing. Those, and a NaN bound (which compares false on
        // hardware), become the empty range (1, 0) rather than a test that passes something.
        const auto clamp01 = [](float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); };
        const bool nan_bound = rs.depth_bounds_min != rs.depth_bounds_min ||
                               rs.depth_bounds_max != rs.depth_bounds_max;
        const bool empty = nan_bound || rs.depth_bounds_min > 1.0f || rs.depth_bounds_max < 0.0f;
        ps.depth_bounds_min = empty ? 1.0f : clamp01(rs.depth_bounds_min);
        ps.depth_bounds_max = empty ? 0.0f : clamp01(rs.depth_bounds_max);
    }
    // Depth clear value (#371): use the guest's DB_DEPTH_CLEAR when programmed. Otherwise pick a default
    // matching the resolved compare op — LESS/LESS_OR_EQUAL clear to 1.0 (far), GREATER/GREATER_OR_EQUAL
    // (reversed-Z) clear to 0.0 (near) — the overwhelmingly common convention, and never a fixed 0.5
    // (which discards every fragment on the wrong side of 0.5 under a standard depth test).
    if (rs.has_depth_clear) {
        ps.depth_clear_value = rs.depth_clear_value;
    } else {
        const uint32_t op = ps.depth_compare_op;   // VkCompareOp: LESS=1, LEQUAL=3, GREATER=4, GEQUAL=6
        ps.depth_clear_value = (op == 4u || op == 6u) ? 0.0f : 1.0f;
    }
    ps.stencil_clear_value = rs.stencil_clear_value;
    ps.has_depth_clear = rs.has_depth_clear;
    ps.has_stencil_clear = rs.has_stencil_clear;
    ps.db_render_control = rs.db_render_control;
    ps.depth_clear_enable = rs.depth_clear_enable;
    ps.stencil_clear_enable = rs.stencil_clear_enable;
    ps.depth_read_base = rs.depth_read_base;
    ps.depth_write_base = rs.depth_write_base;
    ps.stencil_read_base = rs.stencil_read_base;
    ps.stencil_write_base = rs.stencil_write_base;
    ps.db_depth_view = rs.db_depth_view;
    ps.db_render_override = rs.db_render_override;
    ps.db_render_override2 = rs.db_render_override2;
    ps.htile_data_base = rs.htile_data_base;
    ps.db_depth_size_xy = rs.db_depth_size_xy;
    ps.db_dfsm_control = rs.db_dfsm_control;
    ps.db_depth_info = rs.db_depth_info;
    ps.db_z_info = rs.db_z_info;
    ps.db_stencil_info = rs.db_stencil_info;
    ps.db_depth_size = rs.db_depth_size;
    ps.db_depth_slice = rs.db_depth_slice;
    ps.db_htile_surface = rs.db_htile_surface;
    ps.db_rmi_l2_cache_control = rs.db_rmi_l2_cache_control;
    ps.db_shader_control = rs.db_shader_control;
    ps.stencil_test_val_export_enable = rs.stencil_test_val_export_enable;
    ps.stencil_op_val_export_enable = rs.stencil_op_val_export_enable;

    // Stencil: compare func from DB_DEPTH_CONTROL (STENCILFUNC / _BF), ops from DB_STENCIL_CONTROL,
    // ref/masks from DB_STENCILREFMASK[_BF]. [0]=front, [1]=back. Only meaningful when stencil_enable.
    ps.stencil_enable = rs.stencil_enable;
    if (rs.stencil_enable) {
        const uint32_t dc2 = rs.db_depth_control, sc = rs.db_stencil_control;
        const uint32_t rm = rs.db_stencilrefmask, rmb = rs.db_stencilrefmask_bf;
        ps.stencil_compare_op[0]    = vk_compare_op(PM4_FIELD(dc2, DB_DEPTH_CONTROL, STENCILFUNC));
        ps.stencil_compare_op[1]    = vk_compare_op(PM4_FIELD(dc2, DB_DEPTH_CONTROL, STENCILFUNC_BF));
        ps.stencil_fail_op[0]       = vk_stencil_op(PM4_FIELD(sc, DB_STENCIL_CONTROL, STENCILFAIL));
        ps.stencil_pass_op[0]       = vk_stencil_op(PM4_FIELD(sc, DB_STENCIL_CONTROL, STENCILZPASS));
        ps.stencil_depth_fail_op[0] = vk_stencil_op(PM4_FIELD(sc, DB_STENCIL_CONTROL, STENCILZFAIL));
        ps.stencil_fail_op[1]       = vk_stencil_op(PM4_FIELD(sc, DB_STENCIL_CONTROL, STENCILFAIL_BF));
        ps.stencil_pass_op[1]       = vk_stencil_op(PM4_FIELD(sc, DB_STENCIL_CONTROL, STENCILZPASS_BF));
        ps.stencil_depth_fail_op[1] = vk_stencil_op(PM4_FIELD(sc, DB_STENCIL_CONTROL, STENCILZFAIL_BF));
        ps.stencil_ref[0]           = PM4_FIELD(rm,  DB_STENCILREFMASK,    STENCILTESTVAL);
        ps.stencil_op_val[0]        = PM4_FIELD(rm,  DB_STENCILREFMASK,    STENCILOPVAL);
        ps.stencil_compare_mask[0]  = PM4_FIELD(rm,  DB_STENCILREFMASK,    STENCILMASK);
        ps.stencil_write_mask[0]    = PM4_FIELD(rm,  DB_STENCILREFMASK,    STENCILWRITEMASK);
        ps.stencil_ref[1]           = PM4_FIELD(rmb, DB_STENCILREFMASK_BF, STENCILTESTVAL_BF);
        ps.stencil_op_val[1]        = PM4_FIELD(rmb, DB_STENCILREFMASK_BF, STENCILOPVAL_BF);
        ps.stencil_compare_mask[1]  = PM4_FIELD(rmb, DB_STENCILREFMASK_BF, STENCILMASK_BF);
        ps.stencil_write_mask[1]    = PM4_FIELD(rmb, DB_STENCILREFMASK_BF, STENCILWRITEMASK_BF);
        // #466: ONES(2)/REPLACE_TEST(3)/REPLACE_OP(4) all resolve to VK REPLACE but write DIFFERENT
        // values — ONES writes the constant 0xFF, REPLACE_TEST writes STENCILTESTVAL, REPLACE_OP writes
        // STENCILOPVAL. The backend feeds stencil_op_val as the Vk REPLACE `reference` (does_replace path),
        // so set it to what the face's replace op actually writes. Vulkan has ONE reference per face, so a
        // face mixing replace variants can't be fully represented — precedence ONES > REPLACE_TEST (the
        // common case is a single replace op per face, e.g. an ALWAYS-compare stencil-prime that writes
        // 0xFF). Runs BEFORE the #377 back-face mirror so a mirrored back inherits the corrected value.
        const uint32_t raw_ops[2][3] = {
            { PM4_FIELD(sc, DB_STENCIL_CONTROL, STENCILFAIL),    PM4_FIELD(sc, DB_STENCIL_CONTROL, STENCILZPASS),    PM4_FIELD(sc, DB_STENCIL_CONTROL, STENCILZFAIL) },
            { PM4_FIELD(sc, DB_STENCIL_CONTROL, STENCILFAIL_BF), PM4_FIELD(sc, DB_STENCIL_CONTROL, STENCILZPASS_BF), PM4_FIELD(sc, DB_STENCIL_CONTROL, STENCILZFAIL_BF) },
        };
        for (int fb = 0; fb < 2; fb++)
            for (int k = 0; k < 3; k++) ps.raw_stencil_op[fb][k] = raw_ops[fb][k] & 0xFu;
        for (int fb = 0; fb < 2; fb++) {
            bool ones = false, rtest = false;
            for (int k = 0; k < 3; k++) { uint32_t o = raw_ops[fb][k] & 0xFu; if (o == 2u) ones = true; else if (o == 3u) rtest = true; }
            if (ones)       ps.stencil_op_val[fb] = 0xFFu;                // ONES writes the constant 0xFF
            else if (rtest) ps.stencil_op_val[fb] = ps.stencil_ref[fb];  // REPLACE_TEST writes STENCILTESTVAL
            // else REPLACE_OP (or no replace): keep STENCILOPVAL, already set.
        }
        // DB_DEPTH_CONTROL.BACKFACE_ENABLE == 0 means the FRONT state applies to BOTH faces (the _BF
        // registers are ignored). Sourcing back from _BF regardless left back faces with the
        // unprogrammed _BF defaults — STENCILFUNC_BF=0 -> VK_COMPARE_OP_NEVER, dropping every back
        // face out of a two-sided stencil pass. Match RDNA2 (Kyty GraphicsRender: else back = front). #377
        if (PM4_FIELD(dc2, DB_DEPTH_CONTROL, BACKFACE_ENABLE) == 0) {
            ps.stencil_compare_op[1]    = ps.stencil_compare_op[0];
            ps.stencil_fail_op[1]       = ps.stencil_fail_op[0];
            ps.stencil_pass_op[1]       = ps.stencil_pass_op[0];
            ps.stencil_depth_fail_op[1] = ps.stencil_depth_fail_op[0];
            ps.stencil_ref[1]           = ps.stencil_ref[0];
            ps.stencil_op_val[1]        = ps.stencil_op_val[0];
            ps.stencil_compare_mask[1]  = ps.stencil_compare_mask[0];
            ps.stencil_write_mask[1]    = ps.stencil_write_mask[0];
            for (int k = 0; k < 3; k++) ps.raw_stencil_op[1][k] = ps.raw_stencil_op[0][k];
        }
    }

    ps.blend_enable = rs.blend_enable;
    vk_blend_factors(rs.color_src_blend, rs.color_dst_blend,
                     ps.src_color_blend_factor, ps.dst_color_blend_factor);
    ps.color_blend_op = vk_blend_op(rs.color_comb_fcn);
    // Alpha blend factors/op (#381): use the separate ALPHA_* fields when SEPARATE_ALPHA_BLEND is set,
    // else mirror the color factors (RDNA2 behavior — Kyty GraphicsRender). The backend reads these
    // directly, so it no longer has to reuse the color factors for the alpha channel (which corrupted
    // stored dst-alpha on any target later read back — RTT composites, alpha-test/text layers).
    if (rs.separate_alpha_blend) {
        vk_blend_factors(rs.alpha_src_blend, rs.alpha_dst_blend,
                         ps.src_alpha_blend_factor, ps.dst_alpha_blend_factor);
        ps.alpha_blend_op         = vk_blend_op(rs.alpha_comb_fcn);
    } else {
        ps.src_alpha_blend_factor = ps.src_color_blend_factor;
        ps.dst_alpha_blend_factor = ps.dst_color_blend_factor;
        ps.alpha_blend_op         = ps.color_blend_op;
    }

    ps.blend1_enable = rs.blend1_enable;
    vk_blend_factors(rs.color1_src_blend, rs.color1_dst_blend,
                     ps.src_color_blend_factor1, ps.dst_color_blend_factor1);
    ps.color_blend_op1 = vk_blend_op(rs.color1_comb_fcn);
    if (rs.separate_alpha_blend1) {
        vk_blend_factors(rs.alpha1_src_blend, rs.alpha1_dst_blend,
                         ps.src_alpha_blend_factor1, ps.dst_alpha_blend_factor1);
        ps.alpha_blend_op1 = vk_blend_op(rs.alpha1_comb_fcn);
    } else {
        ps.src_alpha_blend_factor1 = ps.src_color_blend_factor1;
        ps.dst_alpha_blend_factor1 = ps.dst_color_blend_factor1;
        ps.alpha_blend_op1 = ps.color_blend_op1;
    }

    // CB_TARGET_MASK and CB_SHADER_MASK each hold a 4-bit mask per MRT. Hardware writes only their
    // intersection; RDNA2's R/G/B/A bit order matches VkColorComponentFlags 1:1.
    const uint32_t effective_color_mask = rs.cb_target_mask & rs.cb_shader_mask;
    ps.color_write_mask = effective_color_mask & 0xFu;
    ps.color1_write_mask = (effective_color_mask >> 4) & 0xFu;

    // Resolve the complete MRT array. Slots 0/1 mirror the named compatibility fields; slots 2..7
    // come directly from the generic register decode above.
    for (uint32_t slot = 0; slot < ps.color_targets.size(); ++slot) {
        auto& out = ps.color_targets[slot];
        const ColorTargetState& in = rs.color_targets[slot];
        out.format = in.format ? static_cast<uint32_t>(
            vk_color_format(in.format, in.number_type, in.comp_swap)) : 0u;
        out.has_clear = decode_clear_color(
            in.format, in.number_type, in.comp_swap, in.has_clear, in.clear_word0, out.clear);
        out.blend_enable = in.blend_enable;
        vk_blend_factors(in.color_src_blend, in.color_dst_blend,
                         out.src_color_blend_factor, out.dst_color_blend_factor);
        out.color_blend_op = vk_blend_op(in.color_comb_fcn);
        if (in.separate_alpha_blend) {
            vk_blend_factors(in.alpha_src_blend, in.alpha_dst_blend,
                             out.src_alpha_blend_factor, out.dst_alpha_blend_factor);
            out.alpha_blend_op = vk_blend_op(in.alpha_comb_fcn);
        } else {
            out.src_alpha_blend_factor = out.src_color_blend_factor;
            out.dst_alpha_blend_factor = out.dst_color_blend_factor;
            out.alpha_blend_op = out.color_blend_op;
        }
        out.write_mask = (effective_color_mask >> (slot * 4u)) & 0xFu;
        out.disable_rop3 = in.disable_rop3;
        out.log2_samples = in.log2_samples;
    }
    // Direct/synthetic RenderState callers predate color_targets and still populate the named fields.
    auto& out0 = ps.color_targets[0];
    out0.format = ps.color0_format; out0.has_clear = ps.has_clear_color;
    std::copy(std::begin(ps.clear_color), std::end(ps.clear_color), out0.clear);
    out0.blend_enable = ps.blend_enable;
    out0.src_color_blend_factor = ps.src_color_blend_factor;
    out0.dst_color_blend_factor = ps.dst_color_blend_factor;
    out0.color_blend_op = ps.color_blend_op;
    out0.src_alpha_blend_factor = ps.src_alpha_blend_factor;
    out0.dst_alpha_blend_factor = ps.dst_alpha_blend_factor;
    out0.alpha_blend_op = ps.alpha_blend_op;
    out0.write_mask = ps.color_write_mask; out0.disable_rop3 = rs.disable_rop3;
    auto& out1 = ps.color_targets[1];
    out1.format = ps.color1_format; out1.has_clear = ps.has_clear_color1;
    std::copy(std::begin(ps.clear_color1), std::end(ps.clear_color1), out1.clear);
    out1.blend_enable = ps.blend1_enable;
    out1.src_color_blend_factor = ps.src_color_blend_factor1;
    out1.dst_color_blend_factor = ps.dst_color_blend_factor1;
    out1.color_blend_op = ps.color_blend_op1;
    out1.src_alpha_blend_factor = ps.src_alpha_blend_factor1;
    out1.dst_alpha_blend_factor = ps.dst_alpha_blend_factor1;
    out1.alpha_blend_op = ps.alpha_blend_op1;
    out1.write_mask = ps.color1_write_mask; out1.disable_rop3 = rs.disable_rop3_1;
    if (blends_second_color(ps)) {
        ps.color1_write_mask = 0;
        for (uint32_t slot = 1; slot < ps.color_targets.size(); ++slot)
            ps.color_targets[slot].write_mask = 0;
    }

    // #1724: the color write mask comes from CB_TARGET_MASK & CB_SHADER_MASK above.
    // CB_COLOR_CONTROL.MODE selects a color-block OPERATION and is not consulted for the mask.
    // (RESOLVE below is a separate matter: it replaces the draw outright, which is a stronger
    // MODE-keyed decision than the one removed here. It is left exactly as it was.)
    //
    // #919 added a `MODE == DISABLE -> zero every mask` override. That issue says in its own text
    // that neither of its two items was "exercised by the currently-booting titles", calling them
    // "latent incompleteness, not active bugs" — so the override was written from the AMD enum NAME
    // rather than from observed title behavior.
    //
    // Measured per draw, joining mode against the guest's own effective mask:
    //
    //   Dragon Quest VII         mode=0      7 draws, ALL effective == 0
    //   Astro Bot submit 6179    mode=0     30 draws, ALL effective != 0
    //   The Plucky Squire        mode=0 (menu-phase trace) 36,613 draws, 8,326 != 0
    //   The Plucky Squire        mode=0 (full run)        200,113 draws, 9,580 != 0 (4.79%)
    //
    // DQ7 programs both signals consistently, so the override is redundant there and the defect is
    // invisible — which is why it survived. Astro contradicts it on every one, including
    // draw[70]/[71]: target-mask=0x737 (three MRTs), shader-mask=0xff, and a 140,825-dword fragment
    // shader at 3840x2160 — the title's main world/lighting shader, not a depth prepass by any
    // reading. Those resolved to cwm=0 and the executor's existing no-effect path then dropped 30 of
    // that submit's 36 draws.
    //
    // What this does NOT claim, and an earlier revision of this comment wrongly did: that prosper's
    // MODE decode is untrustworthy. It is not. OREGON_TRAIL_STATUS.md records 12,390 CB_COLOR_CONTROL
    // writes with MODE=1 dominant 7:1 and all 1,050 of 1,050 suppressed draws joining exactly to a
    // CB_DISABLE the guest wrote immediately before them. The decode is exact, and that title's guest
    // programs CB_DISABLE deliberately. The narrower and correct statement is that a settled DECODE
    // was never evidence of a settled RESPONSE to the decoded value.
    //
    // Nor is this cost-free: Plucky's mode=0 draws that DO carry a mask now write where they
    // previously did not. Sized on a retained full run (533,964 records), that is 9,580 draws,
    // 4.79% of its mode=0 population, front-loaded in the menu/loading minutes -- the phases the
    // live A/B covers, at 0.08-0.24% differing pixels with no visible corruption. Its 87.6-95.3%
    // mode=0 world phase contains 63 of them (0.35%), because the depth/shadow prepass there
    // programs CB_TARGET_MASK=0 as well as MODE=DISABLE. Per-minute table and the two ways to get
    // this wrong: tools/colorstate/README.md. If a title is ever shown to depend on MODE=DISABLE
    // suppressing an explicitly programmed mask, this is the code that must become per-draw
    // attribution (#1706) rather than an unconditional read.
    //
    // #919's real contract is preserved: a colour-disabled pass that programs CB_TARGET_MASK=0 still
    // resolves to no colour write, via the derivation above, and still executes for its DS side
    // effect. That is the idiom the tests cover; it is not the only idiom hardware allows.
    const uint32_t cb_mode = PM4_FIELD(rs.cb_color_control, CB_COLOR_CONTROL, MODE);
    if (rs.has_cb_color_control) {
        // Diagnostic-only escape hatch for the blast radius above: PROSPER_LEGACY_CB_DISABLE_MASK=1
        // restores #919's override so a suspected regression can be A/B'd in place, without a
        // rebuild or a revert. It is NOT a supported rendering mode and nothing should ship
        // depending on it; it exists because this change alters colour writes in every title and
        // the next agent to find a broken frame should be able to rule this out in one run.
        if (cb_mode == P::CB_COLOR_CONTROL_MODE_DISABLE && legacy_cb_disable_mask_enabled()) {
            ps.color_write_mask = 0;
            ps.color1_write_mask = 0;
            for (auto& target : ps.color_targets) target.write_mask = 0;
        } else if (cb_mode == P::CB_COLOR_CONTROL_MODE_RESOLVE) {
            // MSAA resolve: color0 (MSAA source) -> color1 (single-sample dest). The live backend copies
            // the already-rendered color0 surface into color1 instead of running these as ordinary draws.
            ps.cb_resolve = true;
        } else if (cb_mode_is_unmodeled_operation(cb_mode)) {
            report_unmodeled_cb_color_mode(cb_mode);
            // #1588's A/B arm. Reported first, so the census counts the same population whichever
            // way the lever is set and the two runs stay comparable.
            if (cb_mode == P::CB_COLOR_CONTROL_MODE_ELIMINATE_FAST_CLEAR &&
                cb_eliminate_fast_clear_writes_no_color()) {
                ps.color_write_mask = 0;
                ps.color1_write_mask = 0;
                for (auto& target : ps.color_targets) target.write_mask = 0;
            }
        }
    }

    // CB_COLOR_CONTROL.ROP3 is AMD's global raster operation. Vulkan exposes the same 16
    // source/destination Boolean functions as VkLogicOp. COPY stays disabled here: enabling Vulkan
    // COPY would suppress ordinary blending, while disabled COPY preserves the hardware's normal
    // blend-then-copy path. CB_BLENDn_CONTROL.DISABLE_ROP3 can opt an attachment out; Vulkan's logic
    // op is global, so a mixed two-target enable cannot be represented and falls back visibly to COPY.
    //
    // The MODE == NORMAL gate is deliberately NOT relaxed by #1724. That change stops MODE vetoing
    // the WRITE MASK; it makes no claim that a non-NORMAL mode should acquire a logic op it does not
    // have today. Astro's affected draws are unaffected either way (ROP3=0xCC is COPY, excluded
    // here), so relaxing it would be an untested behavior change with no evidence behind it. A title
    // that programs a non-COPY ROP3 alongside a non-NORMAL mode would silently lose the logic op:
    // that gap is real, is not new, and is tracked rather than guessed at here.
    const uint32_t rop3 = PM4_FIELD(rs.cb_color_control, CB_COLOR_CONTROL, ROP3);
    uint32_t logic_op = 3;
    if (cb_mode == P::CB_COLOR_CONTROL_MODE_NORMAL && vk_logic_op(rop3, logic_op) && logic_op != 3u) {
        bool any_target_uses_rop3 = false;
        bool every_target_uses_rop3 = true;
        for (uint32_t slot = 0; slot < ps.color_targets.size(); ++slot) {
            const auto& target = ps.color_targets[slot];
            // Preserve the historical MRT0 contract for synthetic/direct callers: a programmed
            // target mask is enough to exercise ROP3 even when no CB format was supplied.
            const bool active = target.write_mask != 0 && (slot == 0 || target.format != 0);
            any_target_uses_rop3 |= active && !target.disable_rop3;
            every_target_uses_rop3 &= !active || !target.disable_rop3;
        }
        if (any_target_uses_rop3 && every_target_uses_rop3) {
            ps.logic_op_enable = true;
            ps.logic_op = logic_op;
        } else if (any_target_uses_rop3) {
            static std::once_flag logged;
            std::call_once(logged, [] {
                fprintf(stderr, "[gpu] resolve_pipeline_state: per-target DISABLE_ROP3 cannot be "
                                "represented by Vulkan -> COPY fallback\n");
            });
        }
    }

    // Viewport: hardware maps screen = offset + scale * ndc; Vulkan maps px = (x + w/2) + ndc * (w/2).
    // Equating the two: x = xoffset - xscale, w = 2*xscale (same for y). A guest with GNM's +Y-up NDC
    // programs a NEGATIVE yscale, which lands here as a negative-height Vulkan viewport (core 1.1) —
    // the exact hardware Y orientation, with no flip heuristics. Depth: hw z = zoffset + zscale * ndc_z
    // and Vulkan z = min + ndc_z * (max - min), so min = zoffset, max = zoffset + zscale (clamped to
    // Vulkan's required [0,1]; a zero zscale/zoffset pair means "never programmed" -> default 0..1).
    if (rs.vport_xscale != 0.0f && rs.vport_yscale != 0.0f) {
        ps.has_viewport = true;
        ps.viewport_x   = rs.vport_xoffset - rs.vport_xscale;
        ps.viewport_w   = 2.0f * rs.vport_xscale;
        ps.viewport_y   = rs.vport_yoffset - rs.vport_yscale;
        ps.viewport_h   = 2.0f * rs.vport_yscale;
        if (rs.vport_zscale != 0.0f || rs.vport_zoffset != 0.0f) {
            ps.min_depth = std::clamp(rs.vport_zoffset, 0.0f, 1.0f);
            ps.max_depth = std::clamp(rs.vport_zoffset + rs.vport_zscale, 0.0f, 1.0f);
        }
    }

    ps.has_scissor = rs.has_scissor;
    if (rs.has_scissor) {
        ps.scissor_left = rs.scissor_left;
        ps.scissor_top = rs.scissor_top;
        ps.scissor_right = std::max(rs.scissor_right, rs.scissor_left);
        ps.scissor_bottom = std::max(rs.scissor_bottom, rs.scissor_top);
    }

    // Rasterizer cull/front-face/polygon mode from PA_SU_SC_MODE_CNTL (#456). CULL_FRONT[0]/CULL_BACK[1]
    // -> VkCullModeFlags (FRONT_BIT=1, BACK_BIT=2). AMD FACE[2] and VkFrontFace have the same encoding:
    // 0 = CCW is front, 1 = CW is front. The guest's negative Y scale is already represented by the
    // Vulkan viewport and does not change this field mapping. POLY_MODE[4:3]==0 -> FILL; otherwise the
    // front-face
    // PTYPE[7:5] (0=points,1=lines,2=triangles) selects VkPolygonMode (POINT=2, LINE=1, FILL=0).
    const uint32_t su = rs.pa_su_sc_mode_cntl;
    ps.cull_mode  = (PM4_FIELD(su, PA_SU_SC_MODE_CNTL, CULL_FRONT) ? 1u : 0u)
                  | (PM4_FIELD(su, PA_SU_SC_MODE_CNTL, CULL_BACK)  ? 2u : 0u);
    ps.front_face = PM4_FIELD(su, PA_SU_SC_MODE_CNTL, FACE);
    // Depth bias (#1349): PA_SU_POLY_OFFSET_* hold float BIT PATTERNS; Vulkan's mapping is the
    // radv inverse (radv programs FRONT_OFFSET = fui(constantFactor), FRONT_SCALE =
    // fui(slopeFactor * 16), CLAMP = fui(clamp)). Blue Prince programs the D32F configuration
    // (DB_FMT_CNTL NEG_NUM_DB_BITS=-23 + FLOAT_FMT) during its shadow passes; without the bias
    // those maps self-shadow into broad acne bands. Vulkan has a single bias for both faces —
    // prefer the FRONT block when FRONT_ENABLE is set, else the BACK block. CONFIDENCE: MED for
    // titles that program asymmetric front/back offsets (none observed).
    const bool bias_front = PM4_FIELD(su, PA_SU_SC_MODE_CNTL, POLY_OFFSET_FRONT_ENABLE) != 0u;
    const bool bias_back  = PM4_FIELD(su, PA_SU_SC_MODE_CNTL, POLY_OFFSET_BACK_ENABLE) != 0u;
    ps.depth_bias_enable = (bias_front || bias_back) ? 1u : 0u;
    if (ps.depth_bias_enable) {
        const auto as_float = [](uint32_t bits) {
            float value; std::memcpy(&value, &bits, sizeof value); return value;
        };
        const uint32_t scale  = bias_front ? rs.pa_su_poly_offset_front_scale
                                           : rs.pa_su_poly_offset_back_scale;
        const uint32_t offset = bias_front ? rs.pa_su_poly_offset_front_offset
                                           : rs.pa_su_poly_offset_back_offset;
        ps.depth_bias_constant = as_float(offset);
        ps.depth_bias_slope    = as_float(scale) / 16.0f;
        ps.depth_bias_clamp    = as_float(rs.pa_su_poly_offset_clamp);
        // The unscaled-constant inverse above is exact only for the float depth configuration:
        // prosper hosts depth exclusively as D32F, so the host driver always programs the float
        // DB_FMT_CNTL, and the guest must agree (NEG_NUM_DB_BITS=-23 + FLOAT_FMT = 0x1E9 — the
        // value Blue Prince programs). A UNORM-style guest config (D16/D24 units; constants
        // conventionally in the hundreds) would silently misscale by orders of magnitude — warn
        // once, fail-visibly, rather than guess a conversion (#1351).
        if ((rs.pa_su_poly_offset_db_fmt_cntl & 0x1FFu) != 0x1E9u) {
            static std::atomic<bool> warned_fmt{false};
            if (!warned_fmt.exchange(true))
                std::fprintf(stderr,
                             "[render_state] depth bias enabled with non-float "
                             "PA_SU_POLY_OFFSET_DB_FMT_CNTL=0x%08x (expected 0x1E9 config); "
                             "constant may be misscaled\n",
                             rs.pa_su_poly_offset_db_fmt_cntl);
        }
        // A non-finite register value would poison the pipeline; treat it as no bias. Huge-but-
        // finite values are equally implausible as float-config bias factors and DO occur as
        // float-decoded stale cx-arena garbage on this title family (#1264/#1335) — bound them
        // out too. 2^24 passes every plausible legitimate value including unorm-convention
        // constants while rejecting essentially all garbage bit patterns (#1351).
        const auto bias_bad = [](float v) {
            return !std::isfinite(v) || std::fabs(v) > 16777216.0f;
        };
        if (bias_bad(ps.depth_bias_constant) || bias_bad(ps.depth_bias_slope) ||
            bias_bad(ps.depth_bias_clamp)) {
            static std::atomic<bool> warned_mag{false};
            if (!warned_mag.exchange(true))
                std::fprintf(stderr,
                             "[render_state] implausible depth-bias values "
                             "(constant=%g slope=%g clamp=%g) — disabling bias for this draw\n",
                             ps.depth_bias_constant, ps.depth_bias_slope, ps.depth_bias_clamp);
            ps.depth_bias_enable = 0u;
            ps.depth_bias_constant = ps.depth_bias_slope = ps.depth_bias_clamp = 0.0f;
        }
    }
    if (PM4_FIELD(su, PA_SU_SC_MODE_CNTL, POLY_MODE) == 0u) {
        ps.polygon_mode = 0u;   // FILL
    } else {
        switch (PM4_FIELD(su, PA_SU_SC_MODE_CNTL, POLYMODE_FRONT_PTYPE)) {
            case 0u:  ps.polygon_mode = 2u; break;   // points -> VK_POLYGON_MODE_POINT
            case 1u:  ps.polygon_mode = 1u; break;   // lines  -> VK_POLYGON_MODE_LINE
            default:  ps.polygon_mode = 0u; break;   // triangles / other -> FILL
        }
    }

    return ps;
}

void scale_resolved_render_area(ResolvedPipelineState& ps, float scale_x, float scale_y) {
    if (ps.has_viewport) {
        ps.viewport_x *= scale_x; ps.viewport_w *= scale_x;
        ps.viewport_y *= scale_y; ps.viewport_h *= scale_y;
    }
    if (ps.has_scissor) {
        ps.scissor_left = scale_scissor_boundary(ps.scissor_left, scale_x, true);
        ps.scissor_top = scale_scissor_boundary(ps.scissor_top, scale_y, true);
        ps.scissor_right = scale_scissor_boundary(ps.scissor_right, scale_x, false);
        ps.scissor_bottom = scale_scissor_boundary(ps.scissor_bottom, scale_y, false);
        ps.scissor_right = std::max(ps.scissor_right, ps.scissor_left);
        ps.scissor_bottom = std::max(ps.scissor_bottom, ps.scissor_top);
    }
}

} // namespace prosper::gpu
