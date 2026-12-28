// render_state.hpp — interpret a GpuState's register files into a semantic render-state.
//
// Third CommandProcessor stage (after decode + apply): read the well-defined RDNA2 hardware registers
// out of the folded register files and expose them as a small, typed RenderState that a Vulkan
// backend (M4) can turn into a pipeline + draw. Register offsets/masks come from pm4_registers.hpp
// (vendored from Kyty). Address fields use the confirmed RDNA2 convention `addr = (LO<<8) |
// ((HI&0xff)<<40)` (verified against Kyty GraphicsRun.cpp). Fields whose in-word bit layout is not
// yet confirmed are exposed as faithful RAW register values rather than guessed-apart, so nothing
// here is fabricated.
#pragma once
#include "gpu/pm4/command_processor.hpp"
#include "gpu/recompiler/fragment_float_mode.hpp"
#include "gpu/recompiler/fragment_float_flags.hpp"
#include "gpu/recompiler/graphics_float_mode.hpp"
#include "gpu/recompiler/raster_launch_facts.hpp"
#include <array>
#include <cstddef>
#include <cstdint>

namespace prosper::gpu {

constexpr uint32_t kColorTargetCount = 8;

// One RDNA2 CB_COLORn surface plus its per-target blend state. The named MRT0/MRT1 fields below
// remain as compatibility aliases while backends migrate to this complete hardware-sized array.
struct ColorTargetState {
    uint64_t base = 0;
    uint32_t format = 0, number_type = 0, comp_swap = 0;
    bool has_extent = false;
    uint32_t width = 0, height = 0;
    bool has_clear = false;
    uint32_t clear_word0 = 0, clear_word1 = 0;
    bool blend_enable = false;
    uint32_t color_src_blend = 0, color_dst_blend = 0, color_comb_fcn = 0;
    bool separate_alpha_blend = false;
    uint32_t alpha_src_blend = 0, alpha_dst_blend = 0, alpha_comb_fcn = 0;
    bool disable_rop3 = false;

    // GFX10 color-target view identity. CB_COLORn_BASE names the complete allocation while
    // CB_COLORn_VIEW.MIP_LEVEL selects the level rendered by this attachment. `base`, `width`, and
    // `height` above are the effective level view consumed by the backend; these fields retain the
    // allocation programming needed to diagnose packed-tail aliases and reconstruct full chains.
    uint64_t allocation_base = 0;
    uint32_t mip_level = 0, max_mip = 0, color_sw_mode = 0;
    // The color view's programmed slice range and image shape are distinct. In particular,
    // MIP0_DEPTH is the allocation extent minus one, while VIEW selects a renderable subset.
    // Retain both raw decodes (and register presence) until the renderer proves a layered view;
    // a missing register must not be mistaken for a one-slice view.
    bool has_view = false, has_attrib3 = false;
    uint32_t slice_start = 0, slice_max = 0;
    // CB_COLORn_ATTRIB.NUM_SAMPLES (log2). prosper renders single-sample, but an MSAA target's
    // guest footprint is `samples` times its single-sample size (#3906 overlap checks).
    uint32_t log2_samples = 0;
    uint32_t mip0_depth = 0, resource_type = 0;
    uint64_t dcc_base = 0;   // the compression metadata of the allocation; zero: not compressed
    bool in_mip_tail = false;
    // The view selects one layer and level of a flat single-sampled target, and `base` is where they start.
    bool layer_placed = false;
    uint32_t mip_tail_offset = 0, mip_tail_x = 0, mip_tail_y = 0;
};

// Why color_target_physical_bytes() could not prove an extent, in check order. Diagnostic only:
// it lets a caller that pays for an unproved extent say which shape is missing (#4457).
enum class ColorExtentRefusal : uint8_t {
    None,
    Unbound,
    NoExtent,
    NoAttrib3,
    Dimensions,
    Format,
    MipLevel,
    MipTail,
    VolumeView,
    VolumeMsaa,
    VolumeTileMode,
    ArrayOrLayered,
    Msaa,
    TileMode,
    Count
};
const char* color_extent_refusal_name(ColorExtentRefusal refusal);

// Where the texels of a single-sampled 2D target lie in guest memory.
struct TargetGuestLayout {
    uint64_t block = 0;   // the level's own start, or the tail block's; 0: not known
    uint32_t width = 0, height = 0;   // of the level
    uint32_t tile_mode = 0, bytes_per_texel = 0;
    uint32_t tail_x = 0, tail_y = 0;
    bool in_tail = false;
    bool one_of_several = false;   // a slice or a level of a larger texture
};
TargetGuestLayout color_target_guest_layout(const ColorTargetState& target);

// Complete physical extent of one supported native color view; zero means unproved. This
// certificate is used before raw input snapshots, not a guess from a host image's linear size.
// `why`, when given, receives the first check that refused (None for a proved extent).
uint64_t color_target_physical_bytes(const ColorTargetState& target,
                                     ColorExtentRefusal* why = nullptr);

// An upper bound on the guest bytes the same colour view occupies, for overlap tests that must be
// conservative (#4457: the ordered-DMA span readback). It is the exact extent wherever
// color_target_physical_bytes() proves one. Where that refuses only because the sample count or
// the swizzle mode has no exact size helper, it bounds a single-level 2D surface by its block-size
// class (thin_surface_bytes_upper_bound); a mip-chained allocation gets none, because `base` is not
// moved onto level 0 for those modes. Never use it as a raw-snapshot extent: it is not a
// certificate. Zero means no bound.
uint64_t color_target_footprint_bound_bytes(const ColorTargetState& target);

struct ColorTargetVolumeView {
    uint32_t selected_mip_depth = 0; // physical depth after selecting CB_COLORn_VIEW.MIP_LEVEL
    uint32_t first_slice = 0;
    uint32_t slice_count = 0; // zero means no proven renderable volume view
    bool clipped_to_mip = false;
};

// GFX10's 3D CB view uses inclusive SLICE_MAX (PAL's 3D color-target setup writes
// start + extent - 1), but a programmed maximum can exceed the selected mip's depth.
// The physical image bounds the renderable range: do not invent a slice beyond it, and keep
// the clipping observable for callers. An absent register or impossible interval declines.
constexpr ColorTargetVolumeView color_target_volume_view(const ColorTargetState& target) {
    ColorTargetVolumeView view;
    if (!target.has_view || !target.has_attrib3 || target.resource_type != 2u)
        return view;
    view.selected_mip_depth = (target.mip0_depth + 1u) >> target.mip_level;
    if (!view.selected_mip_depth) view.selected_mip_depth = 1u;
    view.first_slice = target.slice_start;
    // Keep malformed or wholly out-of-allocation programming observable. No slices from either
    // interval may be rendered, but dropping the raw view here would hide why the draw declined.
    if (target.slice_max < target.slice_start ||
        target.slice_start >= view.selected_mip_depth) {
        view.clipped_to_mip = target.slice_start >= view.selected_mip_depth;
        return view;
    }
    view.clipped_to_mip = target.slice_max >= view.selected_mip_depth;
    const uint32_t last = view.clipped_to_mip
        ? view.selected_mip_depth - 1u : target.slice_max;
    view.slice_count = last - view.first_slice + 1u;
    return view;
}

enum class LayerOutputRoute : uint8_t { None, Pos1Z, Unsupported };

// The position export format and the primitive assembler's use bits are separate registers.
// PA_CL_VS_OUT_CNTL[18] consumes render-target array index from VS_OUT_MISC_VEC.z, while [21]
// enables that vector. Kena programs POS0/POS1 as four-component exports (0x44) and writes
// POS1.z. Keep raw values and presence: a programmed but unsupported shape must not turn into
// layer zero merely because a host shader interface cannot express it yet.
struct PositionOutputState {
    bool has_pos_format = false, has_vs_out_control = false;
    uint32_t pos_format = 0, vs_out_control = 0;

    constexpr LayerOutputRoute layer_route() const {
        constexpr uint32_t kUseRenderTargetIndex = 1u << 18;
        constexpr uint32_t kMiscVectorEnable = 1u << 21;
        if (!has_vs_out_control || !(vs_out_control & kUseRenderTargetIndex))
            return LayerOutputRoute::None;
        if (has_pos_format && (vs_out_control & kMiscVectorEnable) &&
            (pos_format & 0xFu) == 4u && ((pos_format >> 4) & 0xFu) == 4u)
            return LayerOutputRoute::Pos1Z;
        return LayerOutputRoute::Unsupported;
    }
};

struct RenderState {
    RasterLaunchFacts ps_raster_launch{};
    std::array<ColorTargetState, kColorTargetCount> color_targets{};
    PositionOutputState position_output{};
    // Shader program GPU addresses per stage (byte address; 0 if that stage's PGM regs were unset).
    uint64_t ps_addr = 0;   // pixel  (SPI_SHADER_PGM_{LO,HI}_PS)
    uint64_t gs_addr = 0;   // geometry (…_GS)
    uint64_t es_addr = 0;   // export/vertex (…_ES)
    uint64_t hs_addr = 0;   // hull/tess (…_HS)
    GraphicsFloatMode vertex_float_mode{};

    // Pixel-input wiring (SPI_PS_INPUT_CNTL_0..31). Each programmed word maps a PS interpolant
    // number to an ES/VS PARAM export slot, or selects one of the hardware constant defaults when
    // OFFSET=0x20. Vulkan has no equivalent fixed-function remap/default stage, so the vertex
    // recompiler materializes this contract in its output interface.
    std::array<uint32_t, 32> ps_input_cntl{};
    uint32_t ps_input_cntl_valid_mask = 0;

    // Hardware-provided PS VGPR inputs (barycentrics, floating-point position, face/sample data).
    // INPUT_ADDR controls slot reservation even for terms disabled in INPUT_ENA, so both raw words
    // are retained for the fragment recompiler.
    uint32_t ps_input_ena = 0;
    uint32_t ps_input_addr = 0;
    bool ps_wave32 = false; // SPI_PS_IN_CONTROL.PS_W32_EN
    FragmentFloatMode ps_float_mode{};
    FragmentFloatFlags ps_float_flags{};
    FragmentLaunchRsrc1 ps_launch_rsrc1{};

    // Color MRT 0. format/number_type/comp_swap together select the VkFormat (see vk_translate).
    uint64_t color0_base        = 0;   // byte address (CB_COLOR0_BASE + BASE_EXT)
    uint32_t color0_format      = 0;   // CB_COLOR0_INFO.FORMAT       (surface format)
    uint32_t color0_number_type = 0;   // CB_COLOR0_INFO.NUMBER_TYPE  (UNORM/SRGB/…)
    uint32_t color0_comp_swap   = 0;   // CB_COLOR0_INFO.COMP_SWAP    (channel order: RGBA/BGRA/…)

    // Gen5 target extent from CB_COLOR0_ATTRIB2. Fields store dimension-1. This is independent
    // of VideoOut and of the viewport: Unity's grading LUT is a 1024x32 render target (#526).
    bool     color0_has_extent = false;
    uint32_t color0_width = 0, color0_height = 0;

    // CB fast-clear for MRT 0 (CB_COLOR0_CLEAR_WORD0/1 = 0x323/0x324). `has_clear` is true when the
    // game PROGRAMMED the clear words (register present); the words hold the clear value in the
    // target's pixel format, decoded to an RGBA float in resolve_pipeline_state (#309).
    bool     color0_has_clear   = false;
    uint32_t color0_clear_word0 = 0, color0_clear_word1 = 0;

    // Color MRT 1 compatibility aliases. Complete hardware state for MRT0..7 lives in
    // color_targets above; these named fields preserve source and old-capture compatibility.
    uint64_t color1_base        = 0;
    uint32_t color1_format      = 0;
    uint32_t color1_number_type = 0;
    uint32_t color1_comp_swap   = 0;
    bool     color1_has_extent  = false;
    uint32_t color1_width = 0, color1_height = 0;
    bool     color1_has_clear   = false;
    uint32_t color1_clear_word0 = 0, color1_clear_word1 = 0;

    // Primitive topology (VGT_PRIMITIVE_TYPE.PRIM_TYPE).
    uint32_t prim_type = 0;
    // Signed base vertex/start vertex supplied through the UCONFIG GE_INDX_OFFSET register.
    // Non-indexed draws pass it as firstVertex; indexed draws pass it as vertexOffset.
    uint32_t ge_indx_offset = 0;

    // Depth/stencil test state, decoded from DB_DEPTH_CONTROL (field shifts/masks from pm4_registers.hpp,
    // matching Kyty hw_ctx_set_depth_control).
    bool     z_enable       = false;
    bool     z_write_enable = false;
    bool     stencil_enable = false;
    uint32_t zfunc          = 0;      // compare op, 0..7 (RDNA2 order == VkCompareOp order)
    // DB_DEPTH_CONTROL.DEPTH_BOUNDS_ENABLE with DB_DEPTH_BOUNDS_MIN/MAX (IEEE-754 floats). The test
    // compares the depth already STORED in the attachment, independent of Z_ENABLE, and discards the
    // fragment when that value lies outside [min, max]. UE4 restricts each shadow cascade's
    // projection and each deferred light's volume to its depth slice this way.
    bool     depth_bounds_enable = false;
    float    depth_bounds_min    = 0.0f;
    float    depth_bounds_max    = 1.0f;

    // Depth/stencil CLEAR values (DB_DEPTH_CLEAR = float depth, DB_STENCIL_CLEAR = 8-bit stencil).
    // has_depth_clear == the game PROGRAMMED DB_DEPTH_CLEAR (register present); otherwise resolve picks
    // a compare-op-appropriate default (1.0 for LESS, 0.0 for GREATER) instead of a fixed 0.5 (#371).
    bool     has_depth_clear     = false;
    bool     has_stencil_clear   = false;
    float    depth_clear_value   = 1.0f;
    uint32_t stencil_clear_value = 0;

    // Guest depth/stencil attachment identity and explicit clear intent. These are distinct from
    // enabling the tests: DB_RENDER_CONTROL requests a hardware clear, while the *_BASE registers
    // identify contents that must survive color-target changes and later submits (#518).
    uint32_t db_render_control = 0;
    bool depth_clear_enable = false, stencil_clear_enable = false;
    uint64_t depth_read_base = 0, depth_write_base = 0;
    uint64_t stencil_read_base = 0, stencil_write_base = 0;
    // Raw guest depth-surface programming retained for cache-lifetime diagnostics (#611). The four
    // plane bases alone do not distinguish mip/slice views, HTILE metadata, or a re-described backing.
    uint32_t db_depth_view = 0, db_render_override = 0, db_render_override2 = 0;
    uint64_t htile_data_base = 0;
    bool has_db_depth_size_xy = false;
    uint32_t db_depth_size_xy = 0, db_dfsm_control = 0, db_depth_info = 0;
    uint32_t db_z_info = 0, db_stencil_info = 0;
    uint32_t db_depth_size = 0, db_depth_slice = 0;
    uint32_t db_htile_surface = 0, db_rmi_l2_cache_control = 0;
    uint32_t db_shader_control = 0;
    bool stencil_test_val_export_enable = false, stencil_op_val_export_enable = false;

    // Color blend state for MRT 0, decoded from CB_BLEND0_CONTROL (RDNA2 factor/op enum values;
    // map to Vulkan with vk_blend_factor / vk_blend_op).
    bool     blend_enable    = false;
    uint32_t color_src_blend = 0;     // COLOR_SRCBLEND
    uint32_t color_dst_blend = 0;     // COLOR_DESTBLEND
    uint32_t color_comb_fcn  = 0;     // COLOR_COMB_FCN (blend op)
    // Separate alpha-channel blend (CB_BLEND0_CONTROL.SEPARATE_ALPHA_BLEND @29): when set, the alpha
    // channel blends with its OWN factors/op; when clear, alpha mirrors the color factors (#381).
    bool     separate_alpha_blend = false;
    uint32_t alpha_src_blend  = 0;    // ALPHA_SRCBLEND  (@16)
    uint32_t alpha_dst_blend  = 0;    // ALPHA_DESTBLEND (@24)
    uint32_t alpha_comb_fcn   = 0;    // ALPHA_COMB_FCN  (@21)
    bool     disable_rop3     = false; // DISABLE_ROP3    (@31)

    // MRT1 blend state has the same register layout as CB_BLEND0_CONTROL.
    bool     blend1_enable = false;
    uint32_t color1_src_blend = 0, color1_dst_blend = 0, color1_comb_fcn = 0;
    bool     separate_alpha_blend1 = false;
    uint32_t alpha1_src_blend = 0, alpha1_dst_blend = 0, alpha1_comb_fcn = 0;
    bool     disable_rop3_1 = false;

    // Raw state registers — remaining bit layouts decoded by the Vulkan backend later (kept faithful).
    uint32_t db_depth_control  = 0;   // DB_DEPTH_CONTROL
    uint32_t db_stencil_control   = 0;   // DB_STENCIL_CONTROL   (front/back stencil-fail / z-pass / z-fail ops)
    uint32_t db_stencilrefmask    = 0;   // DB_STENCILREFMASK    (front ref / compare-mask / write-mask)
    uint32_t db_stencilrefmask_bf = 0;   // DB_STENCILREFMASK_BF (back-face ref / compare-mask / write-mask)
    // MODE=0 means DISABLE when the register was explicitly programmed, but zero is also the
    // historical value of an absent register in synthetic/legacy streams. Retain presence so the
    // resolver can honor a real disable without turning old direct RenderState users into no-ops.
    bool     has_cb_color_control = false;
    uint32_t cb_color_control  = 0;   // CB_COLOR_CONTROL
    uint32_t cb_blend0_control = 0;   // CB_BLEND0_CONTROL
    // The effective values below intentionally default to write-all when absent. Keep presence as a
    // separate diagnostic fact so a zero programmed mask can be distinguished from that fallback.
    bool     has_cb_target_mask = false;
    uint32_t cb_target_mask    = 0;   // CB_TARGET_MASK (per-MRT write mask)
    // Synthetic/direct RenderState users historically supplied only CB_TARGET_MASK. Match the
    // hardware/command-stream absent-register fallback so adding CB_SHADER_MASK cannot silently
    // turn those otherwise-valid color writes off.
    bool     has_cb_shader_mask = false;
    uint32_t cb_shader_mask    = 0xFFFFFFFFu; // CB_SHADER_MASK (components exported by the pixel shader)
    uint32_t spi_shader_col_format = 0; // SPI_SHADER_COL_FORMAT (4-bit export format per MRT)
    uint32_t sx_ps_downconvert = 0;      // SX_PS_DOWNCONVERT (4-bit target conversion per MRT)
    // Rasterizer cull/front-face/polygon mode (PA_SU_SC_MODE_CNTL). An ABSENT register reads 0, which
    // decodes to CULL_NONE + CCW-front + FILL — exactly the prior hardcoded default, so nothing changes
    // for a guest that never programs it. Decoded in resolve to Vk enums (#456).
    uint32_t pa_su_sc_mode_cntl = 0;
    // Polygon-offset (depth bias) raw registers (#1349). Float bit patterns, the radv convention:
    // Vulkan depthBiasConstantFactor = asfloat(OFFSET), SlopeFactor = asfloat(SCALE)/16,
    // Clamp = asfloat(CLAMP). Absent registers stay 0 (bias disabled resolves harmlessly).
    uint32_t pa_su_poly_offset_front_scale  = 0;
    uint32_t pa_su_poly_offset_front_offset = 0;
    uint32_t pa_su_poly_offset_back_scale   = 0;
    uint32_t pa_su_poly_offset_back_offset  = 0;
    uint32_t pa_su_poly_offset_clamp        = 0;
    uint32_t pa_su_poly_offset_db_fmt_cntl  = 0;

    // Viewport 0 transform (PA_CL_VPORT_{X,Y,Z}{SCALE,OFFSET} — IEEE-754 floats stored in the context
    // registers; 0 when the guest never set them). Hardware applies screen = offset + scale * ndc, with
    // screen-space Y increasing downward — a NEGATIVE yscale is how GNM-style +Y-up NDC reaches the
    // top-left-origin render target.
    float vport_xscale = 0, vport_xoffset = 0;
    float vport_yscale = 0, vport_yoffset = 0;
    float vport_zscale = 0, vport_zoffset = 0;

    // Effective guest scissor after intersecting screen, window, generic, and (when enabled)
    // viewport scissors. Coordinates follow the hardware convention: left/top inclusive and
    // right/bottom exclusive. `has_scissor` is false only when none of the relevant registers was
    // programmed, preserving the backend's full-target default for synthetic/legacy state.
    bool has_scissor = false;
    int32_t scissor_left = 0, scissor_top = 0, scissor_right = 0, scissor_bottom = 0;
};

// Extract the render-state from a folded GpuState (pure; reads register files only).
// Repeated calls for unchanged registers reuse the answer (render_state.cpp).
RenderState extract_render_state(const GpuState& st);
// Which programs the draw runs: the same answer as those four fields, without the rest of the state.
struct DrawPrograms {
    uint64_t es_addr = 0, ps_addr = 0;
    bool ps_wave32 = false, ps_in_control_available = false;
};
DrawPrograms extract_draw_programs(const GpuState& st);
// The same answer, always computed. For the comparison arm and for a test that needs a
// diagnostic inside the extraction to run; nothing on a draw path should call it.
RenderState extract_render_state_uncached(const GpuState& st);
// How many times the extraction has been computed, by either call, in this process. It lets a
// test see that an unchanged state is NOT computed again; it is not a statistic to report.
uint64_t render_state_computations();

// A pipeline's fixed-function state with every RDNA2 enum already translated to its Vulkan value
// (via vk_translate). All fields are plain integers equal to the corresponding Vk* enumerators, so
// the Vulkan backend can drop them straight into a VkGraphicsPipelineCreateInfo with no further
// mapping — and this resolution is unit-testable with no Vulkan dependency (it runs on any host).
struct ResolvedPipelineState {
    uint32_t topology         = 0;   // == VkPrimitiveTopology
    uint32_t color0_format    = 0;   // == VkFormat (0 = VK_FORMAT_UNDEFINED)
    uint32_t spi_shader_col_format = 0;
    uint32_t sx_ps_downconvert = 0;

    // CB_COLOR_CONTROL.MODE == RESOLVE (3): this draw is a hardware MSAA resolve of the color0 (MSAA)
    // surface into the color1 destination, not an ordinary draw. prosper renders single-sample, so the
    // live backend implements it as a straight copy of the already-rendered color0 surface into color1.
    bool     cb_resolve       = false;

    // Raw color-state registers behind the resolved color write masks (#1459). Presence is
    // deliberately distinct from the effective fallback value, because an ABSENT CB_TARGET_MASK or
    // CB_SHADER_MASK resolves to write-all: a resolved mask of zero therefore means one of them is
    // PRESENT with a zero value, or CB_COLOR_CONTROL.MODE is DISABLE. Only the raw triple can tell
    // those causes apart, and a capsule stores already-resolved pipeline state, so without these
    // fields "why is this draw's color write mask zero" is unanswerable offline for every title.
    bool     has_cb_color_control = false;
    bool     has_cb_target_mask   = false;
    bool     has_cb_shader_mask   = false;
    uint32_t cb_color_control     = 0;
    uint32_t cb_target_mask       = 0;
    uint32_t cb_shader_mask       = 0;

    // Color-target clear value, decoded from CB_COLOR0_CLEAR_WORD0/1 per the surface format (#309).
    // has_clear_color == the game programmed a fast-clear that we decoded; clear_color is RGBA in
    // Vulkan order (float32[0]=R). When has_clear_color is false the backend clears to opaque black —
    // NOT the old diagnostic blue, which now lives behind the PROSPER_CLEAR_DEBUG env in render_runner.
    bool     has_clear_color  = false;
    float    clear_color[4]   = {0.0f, 0.0f, 0.0f, 1.0f};
    bool     depth_test_enable  = false;
    bool     depth_write_enable = false;
    uint32_t depth_compare_op  = 0;  // == VkCompareOp
    // Depth-bounds test (DB_DEPTH_CONTROL.DEPTH_BOUNDS_ENABLE): fragments whose STORED depth lies
    // outside [depth_bounds_min, depth_bounds_max] are discarded. It reads the depth attachment
    // even when depth_test_enable is false, so such a draw must still bind it.
    bool     depth_bounds_enable = false;
    float    depth_bounds_min    = 0.0f;
    float    depth_bounds_max    = 1.0f;
    // Depth/stencil CLEAR value for VK_ATTACHMENT_LOAD_OP_CLEAR. Resolve sets depth_clear_value from the
    // guest's DB_DEPTH_CLEAR when programmed, else a compare-op-appropriate default (1.0 for LESS/LEQUAL,
    // 0.0 for GREATER/GEQUAL) — never a fixed 0.5, which wrongly rejects far-half geometry under a
    // standard depth test (#371). stencil_clear_value from DB_STENCIL_CLEAR.
    float    depth_clear_value   = 1.0f;
    uint32_t stencil_clear_value = 0;
    bool     has_depth_clear = false, has_stencil_clear = false;
    uint32_t db_render_control = 0;
    bool     depth_clear_enable = false, stencil_clear_enable = false;
    uint64_t depth_read_base = 0, depth_write_base = 0;
    uint64_t stencil_read_base = 0, stencil_write_base = 0;
    uint32_t db_depth_view = 0, db_render_override = 0, db_render_override2 = 0;
    uint64_t htile_data_base = 0;
    uint32_t db_depth_size_xy = 0, db_dfsm_control = 0, db_depth_info = 0;
    uint32_t db_z_info = 0, db_stencil_info = 0;
    uint32_t db_depth_size = 0, db_depth_slice = 0;
    uint32_t db_htile_surface = 0, db_rmi_l2_cache_control = 0;
    uint32_t db_shader_control = 0;
    bool stencil_test_val_export_enable = false, stencil_op_val_export_enable = false;

    // Stencil test state, resolved from DB_DEPTH_CONTROL (enable + STENCILFUNC) + DB_STENCIL_CONTROL
    // (ops) + DB_STENCILREFMASK[_BF] (ref / compare-mask / write-mask). Index [0]=front, [1]=back.
    // A UI mask (e.g. The Messenger's title shimmer) writes the stencil in one draw and tests it in the
    // next — with these left off the mask draw is unmasked (#264). Values are the Vk* enumerators.
    bool     stencil_enable          = false;
    uint32_t stencil_compare_op[2]   = {7, 7};       // == VkCompareOp (7 = ALWAYS)
    uint32_t stencil_fail_op[2]      = {0, 0};        // == VkStencilOp (0 = KEEP)
    uint32_t stencil_pass_op[2]      = {0, 0};        // depth-pass op
    uint32_t stencil_depth_fail_op[2]= {0, 0};
    uint32_t stencil_ref[2]          = {0, 0};        // STENCILTESTVAL — the COMPARE reference
    uint32_t stencil_op_val[2]       = {0, 0};        // STENCILOPVAL — the value written by a REPLACE op
    uint32_t stencil_compare_mask[2] = {0xFF, 0xFF};
    uint32_t stencil_write_mask[2]   = {0xFF, 0xFF};
    uint32_t raw_stencil_op[2][3]    = {{0, 0, 0}, {0, 0, 0}}; // fail, z-pass, z-fail

    bool     blend_enable        = false;
    uint32_t src_color_blend_factor = 0;   // == VkBlendFactor
    uint32_t dst_color_blend_factor = 0;   // == VkBlendFactor
    uint32_t color_blend_op         = 0;   // == VkBlendOp
    // Alpha-channel blend factors/op (== VkBlendFactor/VkBlendOp). Resolve sets these from the separate
    // ALPHA_* fields when SEPARATE_ALPHA_BLEND is set, else mirrors the color factors — so the backend
    // can always read ps->*_alpha_* directly instead of guessing (#381).
    uint32_t src_alpha_blend_factor = 0;   // == VkBlendFactor
    uint32_t dst_alpha_blend_factor = 0;   // == VkBlendFactor
    uint32_t alpha_blend_op         = 0;   // == VkBlendOp
    uint32_t color_write_mask       = 0xF; // == VkColorComponentFlags (RGBA); MRT0 nibble of CB_TARGET_MASK

    // Guest viewport as a Vulkan viewport rect. `has_viewport` is false when the guest never programmed
    // PA_CL_VPORT (then the backend keeps its full-target default). A guest with a negative yscale
    // resolves to a NEGATIVE viewport_h — Vulkan's core-1.1 (maintenance1) flipped viewport — which
    // reproduces the hardware's Y orientation exactly.
    bool  has_viewport = false;
    float viewport_x = 0, viewport_y = 0, viewport_w = 0, viewport_h = 0;
    float min_depth = 0.0f, max_depth = 1.0f;

    // Rasterizer state resolved from PA_SU_SC_MODE_CNTL (#456). Values == the Vulkan enumerators, so the
    // backend drops them straight in. Defaults reproduce the prior hardcode (no cull, CCW front, fill),
    // so a draw that never programs the register — and every test building a ResolvedPipelineState
    // directly — is byte-identical. cull_mode == VkCullModeFlags (0=NONE,1=FRONT,2=BACK,3=FRONT_AND_BACK);
    // front_face == VkFrontFace (0=CCW,1=CW); polygon_mode == VkPolygonMode (0=FILL,1=LINE,2=POINT).
    uint32_t cull_mode    = 0;   // VK_CULL_MODE_NONE
    uint32_t front_face   = 0;   // VK_FRONT_FACE_COUNTER_CLOCKWISE / guest FACE=0
    uint32_t polygon_mode = 0;   // VK_POLYGON_MODE_FILL
    // Depth bias from PA_SU_POLY_OFFSET_* (#1349): shadow-map passes rely on it against acne.
    // Values are ready for VkPipelineRasterizationStateCreateInfo; enable is FRONT|BACK from
    // PA_SU_SC_MODE_CNTL (Vulkan has one bias for both faces; titles program them identically).
    uint32_t depth_bias_enable   = 0;
    float    depth_bias_constant = 0.0f;
    float    depth_bias_slope    = 0.0f;
    float    depth_bias_clamp    = 0.0f;

    // Optional second color attachment. These fields are appended so capture versions through v9
    // retain their exact serialized prefix and materialize with MRT1 disabled.
    uint32_t color1_format = 0;  // == VkFormat (0 = VK_FORMAT_UNDEFINED)
    bool     has_clear_color1 = false;
    float    clear_color1[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    bool     blend1_enable = false;
    uint32_t src_color_blend_factor1 = 0, dst_color_blend_factor1 = 0, color_blend_op1 = 0;
    uint32_t src_alpha_blend_factor1 = 0, dst_alpha_blend_factor1 = 0, alpha_blend_op1 = 0;
    uint32_t color1_write_mask = 0; // MRT1 nibble of CB_TARGET_MASK

    // Effective guest scissor in framebuffer coordinates. Appended so legacy capture prefixes and
    // aggregate initializers retain their existing layout/default behavior.
    bool has_scissor = false;
    int32_t scissor_left = 0, scissor_top = 0, scissor_right = 0, scissor_bottom = 0;

    // Global framebuffer logic operation. COPY is represented by logic_op_enable=false so ordinary
    // blending remains active; logic_op values are the VkLogicOp enumerants.
    bool logic_op_enable = false;
    uint32_t logic_op = 3; // VK_LOGIC_OP_COPY

    struct ColorTarget {
        uint32_t format = 0;  // == VkFormat
        bool has_clear = false;
        float clear[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        bool blend_enable = false;
        uint32_t src_color_blend_factor = 0, dst_color_blend_factor = 0;
        uint32_t color_blend_op = 0;
        uint32_t src_alpha_blend_factor = 0, dst_alpha_blend_factor = 0;
        uint32_t alpha_blend_op = 0;
        uint32_t write_mask = 0;
        bool disable_rop3 = false;
        // CB_COLORn_ATTRIB.NUM_SAMPLES (log2): guest footprint only; prosper renders single-sample.
        // Not serialized in captures (a replay sees 0, the pre-#3906 single-sample footprint).
        uint32_t log2_samples = 0;
    };
    // Complete hardware MRT state. Slots 0/1 mirror the legacy named fields above.
    std::array<ColorTarget, kColorTargetCount> color_targets{};
};

// Immutable facts emitted by the opt-in late-draw color-state trace. Keeping construction pure makes
// the diagnostic boundary testable without environment variables, logging, shader recompilation, or
// Vulkan. Raw-register presence is intentionally distinct from its effective fallback value.
struct ColorStateTraceSnapshot {
    struct Target {
        uint64_t base = 0;
        uint32_t width = 0, height = 0;
        uint32_t raw_format = 0, resolved_format = 0, resolved_write_mask = 0;
    };

    uint64_t es_addr = 0, ps_addr = 0;
    bool has_cb_color_control = false, has_cb_target_mask = false, has_cb_shader_mask = false;
    uint32_t cb_color_control = 0, cb_color_mode = 0;
    uint32_t cb_target_mask = 0, cb_shader_mask = 0;
    std::array<Target, kColorTargetCount> color_targets{};

    bool has_depth_extent = false;
    uint32_t depth_width = 0, depth_height = 0, raw_depth_size_xy = 0;
    uint64_t depth_read_base = 0, depth_write_base = 0;
    uint64_t stencil_read_base = 0, stencil_write_base = 0, htile_data_base = 0;
};

ColorStateTraceSnapshot snapshot_color_state_trace(const RenderState& rs,
                                                   const ResolvedPipelineState& ps);
bool color_state_trace_matches_dimension(const ColorStateTraceSnapshot& snapshot,
                                         uint32_t width, uint32_t height);

// The TESTS that make a draw bind its depth/stencil attachment: depth, depth bounds, stencil. The
// backend's attach decision is this or an effective clear (render_runner.h), and NGG layer
// admission's single-slice proof is uses_depth_stencil_attachment below, which contains it -- one
// list, so a reason the backend attaches for cannot be missed by the proof (#4750 review: depth
// bounds with Z off is UE4's shadow-cascade shape).
inline bool depth_stencil_tests_enabled(const ResolvedPipelineState& ps) {
    return ps.depth_test_enable || ps.depth_bounds_enable || ps.stencil_enable;
}

// The draw reads or writes the depth/stencil attachment, so the pass must bind one. The depth-bounds
// test belongs here although it writes nothing: it reads the stored depth, and a draw drawn without
// its attachment silently loses the test and covers every pixel.
inline bool uses_depth_stencil_attachment(const ResolvedPipelineState& ps) {
    return depth_stencil_tests_enabled(ps) || ps.depth_write_enable || ps.depth_clear_enable ||
           ps.stencil_clear_enable;
}

// A color-disabled draw must still execute when it can change the depth/stencil attachment consumed
// by later draws. KEEP-only stencil tests without a depth write have no attachment side effect.
inline bool has_depth_stencil_side_effect(const ResolvedPipelineState& ps) {
    if (ps.depth_write_enable || ps.depth_clear_enable || ps.stencil_clear_enable) return true;
    if (!ps.stencil_enable) return false;
    for (int fb = 0; fb < 2; ++fb)
        if (ps.stencil_write_mask[fb] != 0 &&
            (ps.stencil_fail_op[fb] != 0 || ps.stencil_pass_op[fb] != 0 || ps.stencil_depth_fail_op[fb] != 0))
            return true;
    return false;
}

// Translate a RenderState's RDNA2 register semantics into Vulkan-ready pipeline state. The returned
// state is a pure function of `rs`, but the call is NOT side-effect-free: it reports and counts
// unmodeled CB_COLOR_CONTROL.MODE values (see unmodeled_cb_color_mode_count below). It always did
// the reporting half; the count is now queryable, so the distinction is worth stating.
ResolvedPipelineState resolve_pipeline_state(const RenderState& rs);

// Process-wide running total of draws whose CB_COLOR_CONTROL.MODE named a color-block metadata
// operation prosper does not model as its own pass, and which it therefore still executed as an
// ordinary color draw (#1588). The stderr report prints at powers of two to bound its volume on a
// title that does this every frame, so the highest ordinal it printed is only a LOWER BOUND on the
// total; this accessor is the exact count, so per-title exposure can be measured rather than
// inferred from a deduped or capped log line (instruments #9/#13 in
// docs/process/GAME_COMPAT_ORCHESTRATION.md). `mode` is masked to the 3-bit field.
//
// Measuring that exposure is the immediate use: #1706 established that prosper's decoded MODE is
// not per-draw-trustworthy — a utility sequence's operation bits stay latched onto later ordinary
// draws — so knowing WHICH titles decode an unmodeled mode, and how often, is a precondition for
// acting on the value at all.
uint64_t unmodeled_cb_color_mode_count(uint32_t mode);

// Format the EXACT per-mode totals into `out` as one line, e.g.
//   [gpu] CB_COLOR_CONTROL unmodeled-mode totals (EXACT, ...): mode0=32768 mode2=4
// Returns false and writes an empty string when no unmodeled mode has been decoded, so a title that
// programs none stays a usable control rather than printing a row of zeroes. Split out from the
// atexit dump that calls it so the formatting is testable without a process exit.
bool unmodeled_cb_color_mode_summary(char* out, size_t cap);

// #1724 diagnostic-only: true when PROSPER_LEGACY_CB_DISABLE_MASK=1 restores #919's
// `MODE == DISABLE -> zero every colour write mask` override, for A/B-ing a suspected regression
// without a revert. Read once into a static; not a supported rendering mode.
bool legacy_cb_disable_mask_enabled();

// #1588 diagnostic-only: true when PROSPER_CB_EFC_NO_COLOR=1 makes an ELIMINATE_FAST_CLEAR draw
// write no colour, so "is the unmodeled EFC pass what flattens this title's composite?" can be
// answered by an A/B instead of an argument. DEFAULT OFF and not a supported rendering mode.
//
// Read the #1706 caveat above before believing either arm: prosper's decoded MODE is not
// per-draw-trustworthy, because a utility sequence's operation bits stay latched onto later
// ordinary draws. So this lever suppresses colour on every draw that DECODES as EFC, which is a
// superset of the draws that ARE EFC — a positive result localises the population, it does not
// identify the operation.
bool cb_eliminate_fast_clear_writes_no_color();

// Apply the renderer's reduced-resolution scale to both viewport and scissor state. Scissor outer
// bounds round outward so resolution scaling never discards a guest-covered sample.
void scale_resolved_render_area(ResolvedPipelineState& ps, float scale_x, float scale_y);

} // namespace prosper::gpu
