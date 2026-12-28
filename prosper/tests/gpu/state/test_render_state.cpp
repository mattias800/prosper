// test_render_state — validates the render-state extractor (src/gpu/state/render_state.cpp) end-to-end:
// build a command buffer that sets real RDNA2 registers (shader program addresses, color target,
// primitive type, depth/blend state) via the AGC Dcb builders, replay it into a GpuState, then
// extract the semantic RenderState and assert every field (addresses use the RDNA2 <<8|<<40 rule).
#include "hle/dispatch/dispatch.hpp"
#include <gtest/gtest.h>
#include <array>
#include "gpu/pm4/command_processor.hpp"
#include "gpu/state/fragment_export_state.hpp"
#include "gpu/state/render_state.hpp"
#include "gpu/state/vk_translate.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

using namespace prosper;
using namespace prosper::gpu;
namespace P = prosper::agc::Pm4;

static int fails = 0;
#define CHECK(c, m) EXPECT_TRUE(c) << (m)

#ifdef _WIN32
static int test_fileno(FILE* stream) { return _fileno(stream); }
static int test_dup(int fd) { return _dup(fd); }
static int test_dup2(int from, int to) { return _dup2(from, to); }
static int test_close(int fd) { return _close(fd); }
#else
static int test_fileno(FILE* stream) { return fileno(stream); }
static int test_dup(int fd) { return dup(fd); }
static int test_dup2(int from, int to) { return dup2(from, to); }
static int test_close(int fd) { return close(fd); }
#endif

template <typename Fn>
static std::string capture_stderr(Fn&& fn) {
    FILE* capture = tmpfile();
    if (!capture) return {};
    const int stderr_fd = test_fileno(stderr);
    const int saved_fd = test_dup(stderr_fd);
    if (saved_fd < 0) { fclose(capture); return {}; }
    fflush(stderr);
    if (test_dup2(test_fileno(capture), stderr_fd) < 0) {
        test_close(saved_fd);
        fclose(capture);
        return {};
    }
    fn();
    fflush(stderr);
    test_dup2(saved_fd, stderr_fd);
    test_close(saved_fd);
    rewind(capture);
    std::string output;
    char buffer[256];
    while (size_t n = fread(buffer, 1, sizeof buffer, capture))
        output.append(buffer, n);
    fclose(capture);
    return output;
}

static size_t occurrence_count(const std::string& text, const char* needle) {
    size_t count = 0;
    for (size_t pos = 0; (pos = text.find(needle, pos)) != std::string::npos;
         pos += strlen(needle))
        ++count;
    return count;
}
#define CHECK_NEAR(a, b, m) CHECK(std::fabs((a) - (b)) < 1e-4f, m)

// Mirror of render_state.cpp's sRGB->linear (VkClearColorValue floats are linear for sRGB targets).
static float srgb2lin(float c) {
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

struct Dcb { uint32_t* bottom; uint32_t* top; uint32_t* cursor_up; uint32_t* cursor_down;
             void* callback; void* user_data; uint32_t reserved_dw; uint32_t pad; };

static uint64_t rdna2_addr(uint32_t lo, uint32_t hi) {
    return ((uint64_t)lo << 8) | (((uint64_t)hi & 0xff) << 40);
}

TEST(RenderState, Contract) {
    printf("== test_render_state ==\n");
    register_builtin_hle();
    auto setcx = Hle::lookup("ZvwO9euwYzc");   // SetCxRegistersIndirect
    auto setsh = Hle::lookup("-HOOCn0JY48");   // SetShRegistersIndirect
    auto setuc = Hle::lookup("hvUfkUIQcOE");   // SetUcRegistersIndirect (VGT_PRIMITIVE_TYPE is uconfig)
    CHECK(setcx && setsh && setuc, "AGC Dcb builders registered");
    if (!(setcx && setsh && setuc)) { printf("== FAIL ==\n"); FAIL() << "legacy early exit"; }

    // Context registers: color target base(+ext), color info(format), prim type, depth/blend/mask.
    ShaderReg cx_regs[] = {
        { P::CB_COLOR0_BASE,     0x00100000u },
        { P::CB_COLOR0_BASE_EXT, 0x00000012u },
        // CB_COLOR0_INFO: FORMAT=0xA (bits[6:2]) | NUMBER_TYPE=6/SRGB (bits[10:8]) | COMP_SWAP=1/BGRA (bits[12:11])
        { P::CB_COLOR0_INFO,     (0x0Au << 2) | (6u << 8) | (1u << 11) },
        { P::CB_COLOR1_BASE,     0x00110000u },
        { P::CB_COLOR1_BASE_EXT, 0x00000012u },
        { P::CB_COLOR1_INFO,     (0x0Au << 2) },
        // DB_DEPTH_CONTROL: Z_ENABLE(bit1)|Z_WRITE_ENABLE(bit2)|ZFUNC=4(bits[6:4]) = 0x46
        { P::DB_DEPTH_CONTROL,   0x00000046u },
        { P::DB_RENDER_CONTROL,  0x00000002u }, // explicit stencil clear
        { P::DB_SHADER_CONTROL,  0x00000006u }, // shader exports stencil test/op values
        { P::DB_STENCIL_CLEAR,   0x00000003u },
        { P::DB_Z_READ_BASE,     0x00200000u }, { P::DB_Z_READ_BASE_HI, 0x00000021u },
        { P::DB_Z_WRITE_BASE,    0x00210000u }, { P::DB_Z_WRITE_BASE_HI, 0x00000021u },
        { P::DB_STENCIL_READ_BASE,  0x00220000u }, { P::DB_STENCIL_READ_BASE_HI,  0x00000021u },
        { P::DB_STENCIL_WRITE_BASE, 0x00230000u }, { P::DB_STENCIL_WRITE_BASE_HI, 0x00000021u },
        { P::DB_DEPTH_VIEW, 0x04002001u },
        { P::DB_RENDER_OVERRIDE, 0x00000011u }, { P::DB_RENDER_OVERRIDE2, 0x00000022u },
        { P::DB_HTILE_DATA_BASE, 0x00240000u }, { P::DB_HTILE_DATA_BASE_HI, 0x00000021u },
        { P::DB_DEPTH_SIZE_XY, 0x01230234u }, { P::DB_DFSM_CONTROL, 0x00000033u },
        { P::DB_DEPTH_INFO, 0x00000044u }, { P::DB_Z_INFO, 0x00000055u },
        { P::DB_STENCIL_INFO, 0x00000066u }, { P::DB_DEPTH_SIZE, 0x00000077u },
        { P::DB_DEPTH_SLICE, 0x00000088u }, { P::DB_HTILE_SURFACE, 0x00000099u },
        { P::DB_RMI_L2_CACHE_CONTROL, 0x000000AAu },
        { P::CB_COLOR_CONTROL,   0x00CC0010u },
        // CB_BLEND0_CONTROL: ENABLE(bit30) | SRCBLEND=4/SrcAlpha | DESTBLEND=5/OneMinusSrcAlpha | COMB_FCN=0/Add
        { P::CB_BLEND0_CONTROL,  (1u << 30) | (4u << 0) | (5u << 8) | (0u << 5) },
        { P::CB_BLEND1_CONTROL,  (1u << 30) | (1u << 0) | (5u << 8) | (0u << 5) },
        { P::CB_TARGET_MASK,     0x000000FFu },
        { P::CB_SHADER_MASK,     0x000000F3u },
        { P::SPI_SHADER_COL_FORMAT, 0x00000004u },
        { P::SX_PS_DOWNCONVERT,     0x00000005u },
        // CB fast-clear (#309): CLEAR_WORD0 holds one texel in the surface's 8_8_8_8 format.
        { P::CB_COLOR0_CLEAR_WORD0, 0x11223344u },
        { P::CB_COLOR0_CLEAR_WORD1, 0x00000000u },
        { P::CB_COLOR0_ATTRIB2, ((1024u - 1u) << 14) | (32u - 1u) },
        { P::CB_COLOR1_CLEAR_WORD0, 0xFF0000FFu },
        { P::CB_COLOR1_ATTRIB2, ((1024u - 1u) << 14) | (32u - 1u) },
        { P::SPI_PS_INPUT_CNTL_0, 0x00000401u }, // PS input 0 <- PARAM1, flat
        { P::SPI_PS_INPUT_CNTL_0 + 1u, 0x00000320u }, // PS input 1 <- DEFAULT_VAL 1111
        { P::SPI_PS_INPUT_ENA, 0x00000303u }, // perspective sample/center + float position X/Y
        { P::SPI_PS_IN_CONTROL, 1u << P::SPI_PS_IN_CONTROL_PS_W32_EN_SHIFT },
        { P::SPI_PS_INPUT_ADDR, 0x000003CFu }, // reserve disabled centroid/pull-model slots
        // #531: effective scissor is the intersection of screen/window/generic/viewport. Window and
        // viewport apply (-10,+5); generic disables the offset. Right/bottom are exclusive.
        { P::PA_SC_SCREEN_SCISSOR_TL, 0xFFFDFFFCu }, // (-4,-3), hardware clamps negative to zero
        { P::PA_SC_SCREEN_SCISSOR_BR, 0x005A0064u }, // (100,90)
        { P::PA_SC_WINDOW_OFFSET, 0x0005FFF6u },     // (-10,+5)
        { P::PA_SC_WINDOW_SCISSOR_TL, 0x000A0014u }, // (20,10), offset enabled -> (10,15)
        { P::PA_SC_WINDOW_SCISSOR_BR, 0x0050005Au }, // (90,80), offset -> (80,85)
        { P::PA_SC_GENERIC_SCISSOR_TL, 0x8012000Cu },// (12,18), offset disabled
        { P::PA_SC_GENERIC_SCISSOR_BR, 0x004B0046u },// (70,75)
        { P::PA_SC_VPORT_SCISSOR_0_TL, 0x000E000Fu },// (15,14), offset -> (5,19)
        { P::PA_SC_VPORT_SCISSOR_0_BR, 0x00460050u },// (80,70), offset -> (70,75)
        { P::PA_SC_MODE_CNTL_0, 0x00000002u },       // VPORT_SCISSOR_ENABLE
    };
    // Shader-stage program addresses.
    ShaderReg sh_regs[] = {
        { P::SPI_SHADER_PGM_LO_PS, 0x00ABCDEFu }, { P::SPI_SHADER_PGM_HI_PS, 0x00000012u },
        { P::SPI_SHADER_PGM_LO_ES, 0x00111111u }, { P::SPI_SHADER_PGM_HI_ES, 0x00000034u },
    };

    uint32_t buffer[256]; memset(buffer, 0, sizeof buffer);
    Dcb dcb{}; dcb.bottom = buffer; dcb.top = buffer + 256; dcb.cursor_up = buffer; dcb.cursor_down = buffer + 256;
    auto D = (uint64_t)(uintptr_t)&dcb;
    ShaderReg uc_regs[] = {
        { P::VGT_PRIMITIVE_TYPE, 0x00000004u }, // PRIM_TYPE = 4 (uconfig register)
        { P::GE_INDX_OFFSET, 0xFFFFFFF9u },      // signed vertex offset = -7
    };
    setcx(D, (uint64_t)(uintptr_t)cx_regs, sizeof(cx_regs)/sizeof(cx_regs[0]), 0, 0, 0);
    setsh(D, (uint64_t)(uintptr_t)sh_regs, sizeof(sh_regs)/sizeof(sh_regs[0]), 0, 0, 0);
    setuc(D, (uint64_t)(uintptr_t)uc_regs, sizeof(uc_regs)/sizeof(uc_regs[0]), 0, 0, 0);

    GpuState st;
    run_command_buffer(buffer, 256, st);
    RenderState rs = extract_render_state(st);

    // GFX10 CB_COLORn_BASE names a complete allocation; VIEW.MIP_LEVEL selects the rendered view.
    // GTA V builds this exact 1024x512 R11G11B10F SW_64KB_R_X chain one draw per level. Pin the
    // reverse/tail-first addresses here so a regression cannot silently collapse all six passes
    // back onto allocation base + mip-0 extent.
    {
        constexpr uint64_t allocation = 0x209c980000ull;
        constexpr uint32_t mip0_width = 1024u, mip0_height = 512u, max_mip = 5u;
        constexpr uint64_t expected_base[] = {
            allocation + 0xC0000u, allocation + 0x40000u, allocation + 0x20000u,
            allocation + 0x10000u, allocation + 0x8000u,  allocation + 0x4000u,
        };
        constexpr uint32_t expected_width[] = {1024u, 512u, 256u, 128u, 64u, 32u};
        constexpr uint32_t expected_height[] = {512u, 256u, 128u, 64u, 32u, 16u};
        bool chain_ok = true;
        for (uint32_t mip = 0; mip <= max_mip; ++mip) {
            GpuState mip_state;
            mip_state.cx[P::CB_COLOR0_BASE] = static_cast<uint32_t>(allocation >> 8);
            mip_state.cx[P::CB_COLOR0_BASE_EXT] = static_cast<uint32_t>(allocation >> 40);
            mip_state.cx[P::CB_COLOR0_VIEW] =
                mip << P::CB_COLOR0_VIEW_MIP_LEVEL_SHIFT;
            mip_state.cx[P::CB_COLOR0_INFO] =
                (0x7u << P::CB_COLOR0_INFO_FORMAT_SHIFT) |
                (0x7u << P::CB_COLOR0_INFO_NUMBER_TYPE_SHIFT);
            mip_state.cx[P::CB_COLOR0_ATTRIB2] =
                (max_mip << P::CB_COLOR0_ATTRIB2_MAX_MIP_SHIFT) |
                ((mip0_width - 1u) << P::CB_COLOR0_ATTRIB2_MIP0_WIDTH_SHIFT) |
                ((mip0_height - 1u) << P::CB_COLOR0_ATTRIB2_MIP0_HEIGHT_SHIFT);
            mip_state.cx[P::CB_COLOR0_ATTRIB3] =
                27u << P::CB_COLOR0_ATTRIB3_COLOR_SW_MODE_SHIFT;
            const RenderState mip_render = extract_render_state(mip_state);
            const ColorTargetState& target = mip_render.color_targets[0];
            chain_ok = chain_ok && target.allocation_base == allocation &&
                target.base == expected_base[mip] && target.width == expected_width[mip] &&
                target.height == expected_height[mip] && target.mip_level == mip &&
                target.max_mip == max_mip && target.color_sw_mode == 27u &&
                target.in_mip_tail == (mip >= 4u) &&
                mip_render.color0_base == target.base &&
                mip_render.color0_width == target.width &&
                mip_render.color0_height == target.height;
        }
        CHECK(chain_ok,
              "CB_COLOR0_VIEW selects distinct reverse/tail-first mip target views");
    }

    // Kena's 3D LUT target exposes a distinction the 2D path never needed: ATTRIB3 gives a
    // 32-slice allocation, while VIEW names a raw max of 32. Bounding the physical view to 32
    // slices does not establish whether the guest intended that overlarge endpoint.
    {
        GpuState volume;
        volume.cx[P::CB_COLOR0_VIEW] = 0x00040000u;
        volume.cx[P::CB_COLOR0_ATTRIB3] = 0x4606c01fu;
        const RenderState volume_render = extract_render_state(volume);
        const ColorTargetState& target = volume_render.color_targets[0];
        CHECK(target.has_view && target.has_attrib3 && target.slice_start == 0u &&
                  target.slice_max == 32u && target.mip0_depth == 31u &&
                  target.resource_type == 2u,
              "3D color target retains distinct raw view maximum and allocation depth");
        const ColorTargetVolumeView kena_view = color_target_volume_view(target);
        CHECK(kena_view.selected_mip_depth == 32u && kena_view.first_slice == 0u &&
                  kena_view.slice_count == 32u && kena_view.clipped_to_mip,
              "3D view clips Kena's inclusive maximum to its 32-slice allocation");
        volume.cx[P::SPI_SHADER_POS_FORMAT] = 0x00000044u;
        volume.cx[P::PA_CL_VS_OUT_CNTL] = 0x01240000u;
        const PositionOutputState kena_output = extract_render_state(volume).position_output;
        CHECK(kena_output.has_pos_format && kena_output.has_vs_out_control &&
                  kena_output.pos_format == 0x44u &&
                  kena_output.vs_out_control == 0x01240000u &&
                  kena_output.layer_route() == LayerOutputRoute::Pos1Z,
              "Kena's programmed POS1.z is the render-target array-index route");
        volume.cx[P::PA_CL_VS_OUT_CNTL] &= ~(1u << 18);
        CHECK(extract_render_state(volume).position_output.layer_route() ==
                  LayerOutputRoute::None,
              "an unconsumed POS1.z is not a layer export");
        volume.cx[P::PA_CL_VS_OUT_CNTL] = 0x01240000u & ~(1u << 21);
        CHECK(extract_render_state(volume).position_output.layer_route() ==
                  LayerOutputRoute::Unsupported,
              "a requested layer without the misc vector remains unresolved");
        volume.cx[P::PA_CL_VS_OUT_CNTL] = 0x01240000u;
        volume.cx[P::SPI_SHADER_POS_FORMAT] = 0x00000014u;
        CHECK(extract_render_state(volume).position_output.layer_route() ==
                  LayerOutputRoute::Unsupported,
              "a one-component POS1 cannot silently supply its z channel");
        volume.cx.erase(P::SPI_SHADER_POS_FORMAT);
        CHECK(extract_render_state(volume).position_output.layer_route() ==
                  LayerOutputRoute::Unsupported,
              "an absent position format cannot authorize a layered shader");
        const RenderState absent_render = extract_render_state(GpuState{});
        const ColorTargetState& absent = absent_render.color_targets[0];
        CHECK(!absent.has_view && !absent.has_attrib3 &&
                  color_target_volume_view(absent).slice_count == 0u,
              "absent color view registers do not imply a programmed one-slice target");
        ColorTargetState ordinary = target;
        ordinary.mip0_depth = 7u;
        ordinary.slice_start = 3u;
        ordinary.slice_max = 6u;
        const ColorTargetVolumeView subview = color_target_volume_view(ordinary);
        CHECK(subview.selected_mip_depth == 8u && subview.first_slice == 3u &&
                  subview.slice_count == 4u && !subview.clipped_to_mip,
              "a valid 3D subview keeps its inclusive guest slice range");
        ordinary.slice_start = 8u;
        CHECK(color_target_volume_view(ordinary).selected_mip_depth == 8u &&
                  color_target_volume_view(ordinary).first_slice == 8u &&
                  color_target_volume_view(ordinary).slice_count == 0u,
              "an out-of-allocation view declines without erasing its raw start");
        ordinary.slice_start = 6u;
        ordinary.slice_max = 5u;
        CHECK(color_target_volume_view(ordinary).selected_mip_depth == 8u &&
                  color_target_volume_view(ordinary).first_slice == 6u &&
                  color_target_volume_view(ordinary).slice_count == 0u,
              "a reversed raw view remains visible but has no renderable slices");
        ordinary.slice_start = 0u;
        ordinary.slice_max = 31u;
        ordinary.mip0_depth = 31u;
        ordinary.mip_level = 2u;
        CHECK(color_target_volume_view(ordinary).selected_mip_depth == 8u &&
                  color_target_volume_view(ordinary).slice_count == 8u,
              "3D view bounds slices to the selected mip's depth");
        // ATTRIB3 is dense across MRT slots; VIEW uses the 0xf-register color slot stride.
        volume.cx.erase(P::CB_COLOR0_VIEW);
        volume.cx.erase(P::CB_COLOR0_ATTRIB3);
        volume.cx[P::CB_COLOR0_VIEW + 0xfu] =
            (5u << P::CB_COLOR0_VIEW_SLICE_START_SHIFT) |
            (7u << P::CB_COLOR0_VIEW_SLICE_MAX_SHIFT);
        volume.cx[P::CB_COLOR0_ATTRIB3 + 1u] =
            (7u << P::CB_COLOR0_ATTRIB3_MIP0_DEPTH_SHIFT) |
            (1u << P::CB_COLOR0_ATTRIB3_RESOURCE_TYPE_SHIFT);
        const RenderState mrt = extract_render_state(volume);
        CHECK(!mrt.color_targets[0].has_view && !mrt.color_targets[0].has_attrib3 &&
                  mrt.color_targets[1].has_view && mrt.color_targets[1].has_attrib3 &&
                  mrt.color_targets[1].slice_start == 5u &&
                  mrt.color_targets[1].slice_max == 7u &&
                  mrt.color_targets[1].mip0_depth == 7u &&
                  mrt.color_targets[1].resource_type == 1u,
              "MRT1 layered-view registers stay independent of absent MRT0 state");
        // #3906: CB_COLORn_ATTRIB.NUM_SAMPLES (log2), at the 0xf-register colour slot stride.
        volume.cx[P::CB_COLOR0_ATTRIB + 0xfu] = 3u << P::CB_COLOR0_ATTRIB_NUM_SAMPLES_SHIFT;
        volume.cx[P::CB_COLOR0_ATTRIB] = 0u;
        const RenderState msaa = extract_render_state(volume);
        CHECK(msaa.color_targets[1].log2_samples == 3u && msaa.color_targets[0].log2_samples == 0u,
              "MRT1 NUM_SAMPLES decodes from its own CB_COLOR1_ATTRIB (8x), MRT0 stays single-sample");
    }

    CHECK(rs.ps_addr == rdna2_addr(0x00ABCDEFu, 0x12u), "PS shader addr = (LO<<8)|(HI<<40)");
    CHECK(rs.es_addr == rdna2_addr(0x00111111u, 0x34u), "ES shader addr = (LO<<8)|(HI<<40)");
    CHECK(rs.gs_addr == 0 && rs.hs_addr == 0, "unset GS/HS shader addrs are 0");
    CHECK(static_cast<int32_t>(rs.ge_indx_offset) == -7,
          "signed GE_INDX_OFFSET survives render-state extraction");
    CHECK(rs.ps_input_cntl_valid_mask == 0x3u &&
          rs.ps_input_cntl[0] == 0x00000401u && rs.ps_input_cntl[1] == 0x00000320u,
          "programmed SPI_PS_INPUT_CNTL words and presence mask are retained");
    CHECK(rs.ps_input_ena == 0x00000303u && rs.ps_input_addr == 0x000003CFu,
          "SPI_PS_INPUT_ENA/ADDR system-value VGPR controls are retained");
    CHECK(rs.ps_wave32, "SPI_PS_IN_CONTROL.PS_W32_EN is retained as fragment wave mode");
    CHECK(rs.spi_shader_col_format == 4u && rs.sx_ps_downconvert == 5u &&
          resolve_pipeline_state(rs).spi_shader_col_format == 4u &&
          resolve_pipeline_state(rs).sx_ps_downconvert == 5u,
          "pixel export and render-target downconversion formats survive resolution");
    CHECK(rs.has_scissor && rs.scissor_left == 12 && rs.scissor_top == 19 &&
          rs.scissor_right == 70 && rs.scissor_bottom == 75,
          "screen/window/generic/enabled-viewport scissors intersect with per-rectangle offsets");
    {
        ResolvedPipelineState sc = resolve_pipeline_state(rs);
        CHECK(sc.has_scissor && sc.scissor_left == 12 && sc.scissor_top == 19 &&
              sc.scissor_right == 70 && sc.scissor_bottom == 75,
              "resolved pipeline retains the effective exclusive scissor rectangle");

        GpuState no_viewport_scissor = st;
        no_viewport_scissor.cx[P::PA_SC_MODE_CNTL_0] = 0;
        const RenderState no_vport = extract_render_state(no_viewport_scissor);
        CHECK(no_vport.scissor_left == 12 && no_vport.scissor_top == 18 &&
              no_vport.scissor_right == 70 && no_vport.scissor_bottom == 75,
              "disabled VPORT_SCISSOR_ENABLE excludes the viewport rectangle");

        CHECK(!extract_render_state(GpuState{}).has_scissor,
              "completely absent guest scissor state preserves the full-target backend default");

        // #1335: Blue Prince's Day One transition folds one foreign-span entry (0xd, 0x0) into
        // PA_SC_SCREEN_SCISSOR_BR while the game only ever programs the TL — a PRESENT-but-
        // degenerate screen pair. Honoring it blanks every draw (right=min(...,0)); hardware keeps
        // the register's initialized full-screen value because that byte range is never consumed as
        // a register write. The recovery substitutes the full default; the coherent WINDOW/GENERIC/
        // VPORT constraints (genuine per-pass closes) must remain fully honored.
        GpuState degenerate_screen = st;
        degenerate_screen.cx[P::PA_SC_SCREEN_SCISSOR_TL] = 0x04000000u; // TL=(0,1024) — observed live
        degenerate_screen.cx[P::PA_SC_SCREEN_SCISSOR_BR] = 0x00000000u; // BR=(0,0) — the stale fold
        const RenderState recovered = extract_render_state(degenerate_screen);
        CHECK(recovered.has_scissor && recovered.scissor_left == 12 && recovered.scissor_top == 19 &&
              recovered.scissor_right == 70 && recovered.scissor_bottom == 75,
              "degenerate SCREEN pair (BR<=TL, never coherently programmed) recovers to full and "
              "keeps the window/generic/vport intersection");
        // Regression-proof the SIGNED half interpretation: a coherent negative-TL pair whose BR
        // BINDS the combine (50,60 < the 70/75 window/generic/vport bounds) must NOT trigger the
        // recovery — an unsigned comparison would misread TL=(-4,-3) as huge and substitute full,
        // which this exact-bound assertion would catch.
        GpuState negative_tl = st;
        negative_tl.cx[P::PA_SC_SCREEN_SCISSOR_TL] = 0xFFFDFFFCu;       // (-4,-3)
        negative_tl.cx[P::PA_SC_SCREEN_SCISSOR_BR] = 0x003C0032u;       // (50,60)
        const RenderState neg_tl = extract_render_state(negative_tl);
        CHECK(neg_tl.has_scissor && neg_tl.scissor_left == 12 && neg_tl.scissor_top == 19 &&
              neg_tl.scissor_right == 50 && neg_tl.scissor_bottom == 60,
              "coherent negative-TL screen pair stays binding -- no recovery misfire");

        GpuState closed_vport = degenerate_screen;
        closed_vport.cx[P::PA_SC_VPORT_SCISSOR_0_TL] = 0x04000000u;     // tile TL=(0,1024)
        closed_vport.cx[P::PA_SC_VPORT_SCISSOR_0_BR] = 0x00000000u;     // genuine close: BR=(0,0)
        const RenderState still_closed = extract_render_state(closed_vport);
        CHECK(still_closed.has_scissor &&
              (still_closed.scissor_right <= still_closed.scissor_left ||
               still_closed.scissor_bottom <= still_closed.scissor_top),
              "a genuine VPORT close stays closed -- the screen recovery must not unmask it");

        // #1349: PA_SU_POLY_OFFSET_* -> Vulkan depth bias (radv inverse: constant=asfloat(OFFSET),
        // slope=asfloat(SCALE)/16, clamp=asfloat(CLAMP)); enable from PA_SU_SC_MODE_CNTL bit 11/12.
        GpuState biased = st;
        biased.cx[P::PA_SU_SC_MODE_CNTL] = st.cx.count(P::PA_SU_SC_MODE_CNTL)
            ? st.cx[P::PA_SU_SC_MODE_CNTL] | (1u << 11) : (1u << 11);
        auto fbits = [](float value) { uint32_t bits; memcpy(&bits, &value, sizeof bits); return bits; };
        biased.cx[P::PA_SU_POLY_OFFSET_FRONT_SCALE]  = fbits(32.0f);   // slope 32/16 = 2.0
        biased.cx[P::PA_SU_POLY_OFFSET_FRONT_OFFSET] = fbits(4.0f);
        biased.cx[P::PA_SU_POLY_OFFSET_CLAMP]        = fbits(0.5f);
        const ResolvedPipelineState with_bias =
            resolve_pipeline_state(extract_render_state(biased));
        CHECK(with_bias.depth_bias_enable == 1u && with_bias.depth_bias_constant == 4.0f &&
              with_bias.depth_bias_slope == 2.0f && with_bias.depth_bias_clamp == 0.5f,
              "POLY_OFFSET front block resolves to Vulkan depth bias (constant/slope/16/clamp)");
        const ResolvedPipelineState no_bias = resolve_pipeline_state(extract_render_state(st));
        CHECK(no_bias.depth_bias_enable == 0u && no_bias.depth_bias_constant == 0.0f,
              "no POLY_OFFSET enable bit resolves to bias disabled");
        GpuState poisoned = biased;
        poisoned.cx[P::PA_SU_POLY_OFFSET_FRONT_SCALE] = 0x7fc00000u;   // NaN bit pattern
        const ResolvedPipelineState nan_bias =
            resolve_pipeline_state(extract_render_state(poisoned));
        CHECK(nan_bias.depth_bias_enable == 0u,
              "a non-finite POLY_OFFSET register disables the bias instead of poisoning it");
        // #1351: huge-but-finite float-decoded garbage (documented stale cx-arena phenomenon on
        // this title family, #1264/#1335) must not become an absurd bias — bound at 2^24.
        GpuState huge = biased;
        huge.cx[P::PA_SU_POLY_OFFSET_FRONT_OFFSET] = fbits(1e30f);
        const ResolvedPipelineState huge_bias =
            resolve_pipeline_state(extract_render_state(huge));
        CHECK(huge_bias.depth_bias_enable == 0u && huge_bias.depth_bias_constant == 0.0f,
              "an implausibly large POLY_OFFSET value (>2^24) disables the bias");
        // The float depth config (0x1E9) must keep the bias enabled — the DB_FMT_CNTL check is
        // fail-visible logging only, never a behavior gate for the exercised configuration.
        GpuState float_cfg = biased;
        float_cfg.cx[P::PA_SU_POLY_OFFSET_DB_FMT_CNTL] = 0x1E9u;
        const ResolvedPipelineState float_cfg_bias =
            resolve_pipeline_state(extract_render_state(float_cfg));
        CHECK(float_cfg_bias.depth_bias_enable == 1u &&
              float_cfg_bias.depth_bias_constant == 4.0f,
              "the float DB_FMT_CNTL configuration (0x1E9) keeps the decoded bias intact");

        RenderState empty{}; empty.has_scissor = true;
        empty.scissor_left = 10; empty.scissor_top = 20;
        empty.scissor_right = 5; empty.scissor_bottom = 15;
        const ResolvedPipelineState normalized = resolve_pipeline_state(empty);
        CHECK(normalized.scissor_right == 10 && normalized.scissor_bottom == 20,
              "empty guest intersections normalize to a safe zero-area rectangle");

        ResolvedPipelineState scaled{}; scaled.has_scissor = true;
        scaled.scissor_left = -3; scaled.scissor_top = 5;
        scaled.scissor_right = 7; scaled.scissor_bottom = 9;
        scale_resolved_render_area(scaled, 0.5f, 0.5f);
        CHECK(scaled.scissor_left == -2 && scaled.scissor_top == 2 &&
              scaled.scissor_right == 4 && scaled.scissor_bottom == 5,
              "reduced-resolution scissors round outward without losing guest coverage");
    }
    {
        // Bendy and the Ink Machine (PPSA27616): the title/menu/gameplay draws leave the VPORT
        // scissor offset-enabled (bit31 clear) while PA_SC_WINDOW_OFFSET carries a large value.
        // Adding that offset to the on-target VPORT rectangle pushed it entirely off the render
        // target, collapsing the intersection to empty and clipping every fragment (black frame).
        // extract_render_state must drop the offset when it is the sole cause of an empty scissor,
        // recovering the on-target rectangle so the frame renders. Values are the exact live capture.
        GpuState bendy;
        bendy.cx[P::PA_SC_SCREEN_SCISSOR_TL] = 0x00000000u;   // (0,0)
        bendy.cx[P::PA_SC_SCREEN_SCISSOR_BR] = 0x40004000u;   // (16384,16384) AGC default
        bendy.cx[P::PA_SC_WINDOW_OFFSET]      = 0xe559ee99u;  // (X=-4455, Y=-6823) off-target
        bendy.cx[P::PA_SC_WINDOW_SCISSOR_TL]  = 0x80000000u;  // offset disabled, full
        bendy.cx[P::PA_SC_WINDOW_SCISSOR_BR]  = 0x40004000u;
        bendy.cx[P::PA_SC_GENERIC_SCISSOR_TL] = 0x80000000u;  // offset disabled, full
        bendy.cx[P::PA_SC_GENERIC_SCISSOR_BR] = 0x40004000u;
        bendy.cx[P::PA_SC_VPORT_SCISSOR_0_TL] = 0x00000000u;  // (0,0), offset ENABLED (bit31 clear)
        bendy.cx[P::PA_SC_VPORT_SCISSOR_0_BR] = 0x08000800u;  // (2048,2048)
        bendy.cx[P::PA_SC_MODE_CNTL_0]        = 0x00000002u;  // VPORT_SCISSOR_ENABLE
        const RenderState recovered = extract_render_state(bendy);
        CHECK(recovered.has_scissor && recovered.scissor_left == 0 && recovered.scissor_top == 0 &&
              recovered.scissor_right == 2048 && recovered.scissor_bottom == 2048,
              "a window offset that empties an offset-enabled VPORT scissor is dropped, recovering the on-target rectangle");

        // A window offset that keeps the VPORT scissor on-target is genuine and must be preserved
        // (this is the #531 contract): only the empty-collapse case drops the offset.
        GpuState shifted = bendy;
        shifted.cx[P::PA_SC_WINDOW_OFFSET] = 0x00100010u;     // (+16,+16), keeps VPORT on-target
        const RenderState kept = extract_render_state(shifted);
        CHECK(kept.scissor_left == 16 && kept.scissor_top == 16 &&
              kept.scissor_right == 2064 && kept.scissor_bottom == 2064,
              "a window offset that keeps the VPORT scissor on-target is preserved, not dropped");
    }
    {
        // #1164: the OFF-TARGET recover — a window offset that leaves the scissor NON-EMPTY in
        // absolute coordinates but shifts it entirely off the render target (empty only after
        // clamping to the color0 extent). The #1161 recover above tests the absolute-empty case;
        // this tests the absolute-non-empty-but-off-target case, which needs a known color extent.
        // WOULD-FAIL-WITHOUT-FIX: without the extent-aware emptiness test, combine(true) reports the
        // off-target rect as non-empty (screen scissor 16384 wide leaves [2560,4608) intact), no
        // recover fires, and the final scissor is the off-target [2560,4608) — asserted against here.
        GpuState off;
        off.cx[P::PA_SC_SCREEN_SCISSOR_TL]  = 0x00000000u;    // (0,0)
        off.cx[P::PA_SC_SCREEN_SCISSOR_BR]  = 0x40004000u;    // (16384,16384) AGC default
        off.cx[P::PA_SC_WINDOW_SCISSOR_TL]  = 0x80000000u;    // offset disabled, full
        off.cx[P::PA_SC_WINDOW_SCISSOR_BR]  = 0x40004000u;
        off.cx[P::PA_SC_GENERIC_SCISSOR_TL] = 0x80000000u;    // offset disabled, full
        off.cx[P::PA_SC_GENERIC_SCISSOR_BR] = 0x40004000u;
        off.cx[P::PA_SC_VPORT_SCISSOR_0_TL] = 0x00000000u;    // (0,0), offset ENABLED (bit31 clear)
        off.cx[P::PA_SC_VPORT_SCISSOR_0_BR] = 0x08000800u;    // (2048,2048)
        off.cx[P::PA_SC_MODE_CNTL_0]        = 0x00000002u;    // VPORT_SCISSOR_ENABLE
        off.cx[P::CB_COLOR0_ATTRIB2]        = ((2048u - 1u) << 14) | (2048u - 1u);   // 2048x2048 target
        off.cx[P::PA_SC_WINDOW_OFFSET]      = 0x0A000A00u;    // (+2560,+2560): VPORT -> [2560,4608)^2
        const RenderState recovered_off = extract_render_state(off);
        CHECK(recovered_off.has_scissor && recovered_off.scissor_left == 0 &&
              recovered_off.scissor_top == 0 && recovered_off.scissor_right == 2048 &&
              recovered_off.scissor_bottom == 2048,
              "a window offset that pushes an absolute-non-empty VPORT scissor off the color0 extent "
              "is dropped, recovering the on-target rectangle (#1164)");

        // Boundary: an offset that leaves the VPORT scissor PARTIALLY on-target (overlaps the extent)
        // is genuine and preserved — the recover must not fire. VPORT [0,2048) offset +1900 ->
        // [1900,3948): overlap with the 2048 extent is [1900,2048), non-empty -> kept as-is.
        GpuState partial = off;
        partial.cx[P::PA_SC_WINDOW_OFFSET] = 0x0000076Cu;     // (X=+1900, Y=0)
        const RenderState kept_partial = extract_render_state(partial);
        CHECK(kept_partial.scissor_left == 1900 && kept_partial.scissor_right == 3948 &&
              kept_partial.scissor_top == 0 && kept_partial.scissor_bottom == 2048,
              "a window offset leaving the VPORT scissor partially on-target is preserved, not dropped");
    }

    CHECK(rs.color0_base == rdna2_addr(0x00100000u, 0x12u), "color0_base = (BASE<<8)|(EXT<<40)");
    CHECK(rs.color0_format == 0x0Au, "color0_format = 0x0A (FORMAT field)");
    CHECK(rs.color0_number_type == 6u, "color0_number_type = 6 (SRGB)");
    CHECK(rs.color0_comp_swap == 1u, "color0_comp_swap = 1 (BGRA)");
    CHECK(rs.color0_has_extent && rs.color0_width == 1024 && rs.color0_height == 32,
          "CB_COLOR0_ATTRIB2 dimension-minus-one fields decode to 1024x32");
    CHECK(rs.color1_base == rdna2_addr(0x00110000u, 0x12u) &&
          rs.color1_format == 0x0Au && rs.color1_number_type == 0u &&
          rs.color1_comp_swap == 0u && rs.color1_has_extent &&
          rs.color1_width == 1024 && rs.color1_height == 32,
          "MRT1 base, format, and extent decode from the second color block");
    CHECK(vk_color_format(rs.color0_format, rs.color0_number_type, rs.color0_comp_swap)
              == VkFormat::B8G8R8A8_SRGB, "color format -> VK B8G8R8A8_SRGB");
    CHECK(vk_color_format(0x0Au, 0u, 0u) == VkFormat::R8G8B8A8_UNORM, "0xA/UNORM/RGBA -> R8G8B8A8_UNORM");
    // #133: the non-8888 CB rows (standard GCN/RDNA format table; values == VkFormat enumerators).
    CHECK(vk_color_format(0xCu, 7u, 0u) == VkFormat::R16G16B16A16_SFLOAT, "0xC/FLOAT -> R16G16B16A16_SFLOAT (97)");
    CHECK(vk_color_format(0xCu, 0u, 0u) == VkFormat::R16G16B16A16_UNORM,  "0xC/UNORM -> R16G16B16A16_UNORM (91)");
    CHECK(vk_color_format(0x9u, 0u, 0u) == VkFormat::A2B10G10R10_UNORM_PACK32, "0x9/UNORM/STD -> A2B10G10R10 (64)");
    CHECK(vk_color_format(0x9u, 0u, 1u) == VkFormat::A2R10G10B10_UNORM_PACK32, "0x9/UNORM/ALT -> A2R10G10B10 (58)");
    CHECK(vk_color_format(0x7u, 7u, 0u) == VkFormat::B10G11R11_UFLOAT_PACK32,  "0x7/FLOAT -> B10G11R11 (122)");
    // #465: the aliased packed codes 0x6 (COLOR_10_11_11) and 0x8 (COLOR_10_10_10_2) resolve to the same
    // formats as 0x7 / 0x9 (shadPS4 canonicalizes 0x7->0x6, 0x8->0x9). Previously they fell to Undefined.
    CHECK(vk_color_format(0x6u, 7u, 0u) == VkFormat::B10G11R11_UFLOAT_PACK32, "0x6 (alias of 0x7)/FLOAT -> B10G11R11");
    CHECK(vk_color_format(0x8u, 0u, 0u) == VkFormat::A2B10G10R10_UNORM_PACK32, "0x8 (alias of 0x9)/UNORM/STD -> A2B10G10R10");
    CHECK(vk_color_format(0x8u, 0u, 1u) == VkFormat::A2R10G10B10_UNORM_PACK32, "0x8 (alias of 0x9)/UNORM/ALT -> A2R10G10B10");
    // #913: SWAP_STD places R at the low end (proven by the live-verified 0xA STD->R8G8B8A8 and the
    // 0x9 STD->A2B10G10R10 rows above). For a 565 word R-at-low is B5G6R5; STD/ALT were reversed here.
    CHECK(vk_color_format(0x10u, 0u, 0u) == VkFormat::B5G6R5_UNORM_PACK16, "0x10/UNORM/STD -> B5G6R5 (R low)");
    CHECK(vk_color_format(0x10u, 0u, 1u) == VkFormat::R5G6B5_UNORM_PACK16, "0x10/UNORM/ALT -> R5G6B5 (R high)");
    CHECK(vk_color_format(0x1u, 0u, 0u) == VkFormat::R8_UNORM,   "0x1/UNORM -> R8_UNORM (9, Kyty's R8Unorm row)");
    CHECK(vk_color_format(0x4u, 7u, 0u) == VkFormat::R32_SFLOAT, "0x4/FLOAT -> R32_SFLOAT (100)");
    CHECK(vk_color_format(0x5u, 7u, 0u) == VkFormat::R16G16_SFLOAT, "0x5/FLOAT -> R16G16_SFLOAT (83)");
    CHECK(vk_color_format(0xAu, 4u, 1u) == VkFormat::B8G8R8A8_UINT, "0xA/UINT/ALT -> B8G8R8A8_UINT (48)");
    // Still-unmapped triples resolve to Undefined (logged once), never a bogus format.
    CHECK(vk_color_format(0x16u, 7u, 0u) == VkFormat::Undefined, "COLOR_X24_8_32 stays Undefined");
    CHECK(vk_color_format(0xCu, 7u, 2u)  == VkFormat::Undefined, "REV comp_swap stays Undefined");
    CHECK(rs.prim_type == 0x04u, "prim_type = 4");
    CHECK(vk_topology(rs.prim_type) == VkTopology::TriangleList, "prim_type 4 -> VK TriangleList");
    CHECK(vk_topology(6) == VkTopology::TriangleStrip && vk_topology(1) == VkTopology::PointList,
          "topology map: 6 -> TriangleStrip, 1 -> PointList");
    CHECK(vk_topology(7) == VkTopology::TriangleStrip,
          "PS5 primitive type 7 translates RectList to a Vulkan triangle strip");
    // #384: RectList/QuadList are the screen-space primitives full-screen passes emit; they must not
    // collapse to PointList (3 stray points instead of a covered target). Kyty's strip/fan approximation.
    CHECK(vk_topology(17) == VkTopology::TriangleStrip, "prim_type 17 (RectList) -> TriangleStrip");
    CHECK(vk_topology(19) == VkTopology::TriangleFan,   "prim_type 19 (QuadList) -> TriangleFan");

    // Decoded DB_DEPTH_CONTROL fields (value 0x46).
    CHECK(rs.z_enable, "z_enable = true (bit 1)");
    CHECK(rs.z_write_enable, "z_write_enable = true (bit 2)");
    CHECK(!rs.stencil_enable, "stencil_enable = false (bit 0)");
    CHECK(rs.zfunc == 4u, "zfunc = 4 (bits [6:4])");
    CHECK(vk_compare_op(rs.zfunc) == 4u, "zfunc 4 -> VkCompareOp GREATER (1:1)");
    CHECK(!rs.depth_clear_enable && rs.stencil_clear_enable && rs.db_render_control == 2u,
          "DB_RENDER_CONTROL clear intent is extracted independently");
    CHECK(rs.has_stencil_clear && rs.stencil_clear_value == 3u,
          "programmed DB_STENCIL_CLEAR is distinguished from absent/default zero");
    CHECK(rs.stencil_test_val_export_enable && rs.stencil_op_val_export_enable &&
          rs.db_shader_control == 6u, "DB_SHADER_CONTROL stencil-export intent is extracted");
    CHECK(rs.depth_read_base == rdna2_addr(0x00200000u, 0x21u) &&
          rs.depth_write_base == rdna2_addr(0x00210000u, 0x21u) &&
          rs.stencil_read_base == rdna2_addr(0x00220000u, 0x21u) &&
          rs.stencil_write_base == rdna2_addr(0x00230000u, 0x21u),
          "guest depth/stencil read/write surface identities are extracted");
    CHECK(rs.db_depth_view == 0x04002001u && rs.htile_data_base == rdna2_addr(0x00240000u, 0x21u) &&
          rs.db_depth_size_xy == 0x01230234u && rs.db_z_info == 0x55u &&
          rs.db_stencil_info == 0x66u && rs.db_htile_surface == 0x99u,
          "depth view, HTILE, format, and extent programming is retained");

    // #1353: GFX10 read/write DB bases describe one surface; a LONE zero half is a stale
    // Gen5 indirect-arena slot (observed live as (DB_Z_WRITE_BASE, 0) folded AFTER the real
    // pair write in the same array) and recovers from its partner. Pair-zero (a genuine
    // unbind) and divergent nonzero pairs (asserted verbatim above) are untouched.
    {
        GpuState lone;
        lone.cx[P::DB_Z_READ_BASE] = 0x21135e00u;
        lone.cx[P::DB_Z_WRITE_BASE] = 0u;
        lone.cx[P::DB_STENCIL_WRITE_BASE] = 0x21136000u;
        const RenderState rec = extract_render_state(lone);
        CHECK(rec.depth_write_base == rec.depth_read_base &&
              rec.depth_read_base == rdna2_addr(0x21135e00u, 0u),
              "a lone-zero DB_Z_WRITE_BASE recovers from the read base (#1353)");
        CHECK(rec.stencil_read_base == rec.stencil_write_base &&
              rec.stencil_write_base == rdna2_addr(0x21136000u, 0u),
              "a lone-zero DB_STENCIL_READ_BASE recovers from the write base");

        GpuState unbound;
        unbound.cx[P::DB_DEPTH_CONTROL] = 0x46u;
        const RenderState none = extract_render_state(unbound);
        CHECK(none.depth_read_base == 0 && none.depth_write_base == 0 &&
              none.stencil_read_base == 0 && none.stencil_write_base == 0,
              "pair-zero (unbound) DB bases stay zero -- no invented identity");
    }

    // #371: depth clear value. The sample stream programs no DB_DEPTH_CLEAR, so resolve defaults it by
    // the compare op — 0.0 for GREATER (this stream), 1.0 for LESS — never a fixed 0.5. A programmed
    // DB_DEPTH_CLEAR is used verbatim.
    CHECK(!rs.has_depth_clear, "no DB_DEPTH_CLEAR programmed in the sample stream");
    {
        ResolvedPipelineState pd = resolve_pipeline_state(rs);
        CHECK(pd.depth_compare_op == 4u && pd.depth_clear_value == 0.0f,
              "no DB_DEPTH_CLEAR + GREATER -> depth clears to 0.0 (reversed-Z near), not 0.5");
        CHECK(pd.stencil_clear_enable && pd.stencil_clear_value == 3u &&
              pd.stencil_write_base == rs.stencil_write_base,
              "resolved state preserves stencil clear intent/value/surface identity");
        CHECK(pd.stencil_test_val_export_enable && pd.stencil_op_val_export_enable,
              "resolved state preserves fragment shader stencil-export intent");
        CHECK(pd.db_depth_view == rs.db_depth_view && pd.htile_data_base == rs.htile_data_base &&
              pd.db_depth_info == rs.db_depth_info && pd.db_depth_size == rs.db_depth_size &&
              pd.db_depth_slice == rs.db_depth_slice &&
              pd.db_rmi_l2_cache_control == rs.db_rmi_l2_cache_control,
              "resolved state preserves complete depth-surface programming");
        RenderState less_rs = rs; less_rs.zfunc = 1u;   // LESS
        CHECK(resolve_pipeline_state(less_rs).depth_clear_value == 1.0f,
              "no DB_DEPTH_CLEAR + LESS -> depth clears to 1.0 (far), not 0.5");
        RenderState prog = rs; prog.has_depth_clear = true; prog.depth_clear_value = 0.25f;
        prog.stencil_clear_value = 7u;
        ResolvedPipelineState pp = resolve_pipeline_state(prog);
        CHECK(pp.depth_clear_value == 0.25f && pp.stencil_clear_value == 7u,
              "programmed DB_DEPTH_CLEAR / DB_STENCIL_CLEAR used verbatim");
    }

    // #456: PA_SU_SC_MODE_CNTL -> cull/front-face/polygon-mode. Absent (the sample stream) -> the prior
    // hardcode: CULL_NONE(0) / CCW-front(0) / FILL(0). Programmed fields resolve to the Vk enumerators.
    CHECK(rs.pa_su_sc_mode_cntl == 0u, "no PA_SU_SC_MODE_CNTL in the sample stream");
    {
        ResolvedPipelineState pd = resolve_pipeline_state(rs);
        CHECK(pd.cull_mode == 0u && pd.front_face == 0u && pd.polygon_mode == 0u,
              "absent PA_SU_SC_MODE_CNTL -> CULL_NONE + CCW + FILL (prior default preserved)");
        RenderState r2 = rs;
        r2.pa_su_sc_mode_cntl = (1u << 1);   // CULL_BACK
        CHECK(resolve_pipeline_state(r2).cull_mode == 2u, "CULL_BACK -> VkCullMode BACK(2)");
        r2.pa_su_sc_mode_cntl = (1u << 0) | (1u << 1);   // CULL_FRONT | CULL_BACK
        CHECK(resolve_pipeline_state(r2).cull_mode == 3u, "CULL_FRONT|CULL_BACK -> FRONT_AND_BACK(3)");
        r2.pa_su_sc_mode_cntl = (1u << 2);   // FACE = 1 (CW is front)
        CHECK(resolve_pipeline_state(r2).front_face == 1u, "FACE=1 -> VkFrontFace CLOCKWISE(1)");
        r2.pa_su_sc_mode_cntl = (1u << 3) | (1u << 5);   // POLY_MODE enabled + FRONT_PTYPE=1 (lines)
        CHECK(resolve_pipeline_state(r2).polygon_mode == 1u, "POLY_MODE lines -> VK_POLYGON_MODE_LINE(1)");
    }

    // #466: the three "replace-ish" stencil ops (ONES=2, REPLACE_TEST=3, REPLACE_OP=4) all resolve to
    // VK REPLACE but write DIFFERENT values via the backend's stencil_op_val reference. Build a stencil
    // state (ALWAYS compare, one pass op) and check the resolved op-val picks the right source.
    {
        RenderState s{};
        s.stencil_enable = true;
        s.db_depth_control = (1u << 0) | (7u << 8);   // STENCIL_ENABLE | STENCILFUNC=ALWAYS(7), BACKFACE_ENABLE=0
        s.db_stencilrefmask = (0x33u << 24) | 0x22u;  // STENCILOPVAL=0x33, STENCILTESTVAL=0x22
        s.db_stencil_control = (2u << 4);             // STENCILZPASS = ONES(2)
        CHECK(resolve_pipeline_state(s).stencil_op_val[0] == 0xFFu,
              "#466: ONES stencil op writes the constant 0xFF (not STENCILOPVAL)");
        s.db_stencil_control = (3u << 4);             // STENCILZPASS = REPLACE_TEST(3)
        CHECK(resolve_pipeline_state(s).stencil_op_val[0] == 0x22u,
              "#466: REPLACE_TEST writes STENCILTESTVAL (0x22)");
        s.db_stencil_control = (4u << 4);             // STENCILZPASS = REPLACE_OP(4)
        CHECK(resolve_pipeline_state(s).stencil_op_val[0] == 0x33u,
              "#466: REPLACE_OP writes STENCILOPVAL (0x33), unchanged");
        // Back face mirrors front (BACKFACE_ENABLE=0) — ONES 0xFF propagates to the back op-val too.
        s.db_stencil_control = (2u << 4);
        CHECK(resolve_pipeline_state(s).stencil_op_val[1] == 0xFFu,
              "#466: mirrored back face inherits the ONES 0xFF write value");
    }

    // #520: color-disabled draws are retained only when they change depth/stencil state.
    {
        ResolvedPipelineState p{}; p.color_write_mask = 0;
        CHECK(!has_depth_stencil_side_effect(p), "color-disabled state with no DS writes is a true no-op");
        p.depth_write_enable = true;
        CHECK(has_depth_stencil_side_effect(p), "color-disabled depth write must execute");
        p.depth_write_enable = false; p.stencil_enable = true; p.stencil_pass_op[0] = 2;
        CHECK(has_depth_stencil_side_effect(p), "color-disabled stencil REPLACE must execute");
        p.stencil_pass_op[0] = 0;
        CHECK(!has_depth_stencil_side_effect(p), "KEEP-only stencil test has no attachment side effect");
        p.stencil_clear_enable = true;
        CHECK(has_depth_stencil_side_effect(p), "explicit stencil clear must execute without color writes");
    }

    // Decoded blend state + RDNA2->Vulkan factor/op mapping.
    CHECK(rs.blend_enable, "blend_enable = true (bit 30)");
    CHECK(rs.color_src_blend == 4u && vk_blend_factor(rs.color_src_blend) == 6u,
          "src blend 4/SrcAlpha -> VK SRC_ALPHA(6)");
    CHECK(rs.color_dst_blend == 5u && vk_blend_factor(rs.color_dst_blend) == 7u,
          "dst blend 5/OneMinusSrcAlpha -> VK ONE_MINUS_SRC_ALPHA(7)");
    CHECK(rs.color_comb_fcn == 0u && vk_blend_op(rs.color_comb_fcn) == 0u, "comb_fcn 0/Add -> VK ADD(0)");
    CHECK(rs.blend1_enable && rs.color1_src_blend == 1u && rs.color1_dst_blend == 5u,
          "CB_BLEND1_CONTROL decodes independently from MRT0");
    CHECK(vk_blend_factor(0x08u) == 4u, "RDNA2 DstColor(8) -> VK DST_COLOR(4) (non-identity)");
    uint32_t both_src_alpha = UINT32_MAX, both_src_alpha_duplicate = UINT32_MAX;
    uint32_t both_inv_src_alpha = UINT32_MAX, unknown_blend = UINT32_MAX;
    const std::string blend_diagnostics = capture_stderr([&] {
        both_src_alpha = vk_blend_factor(0x0bu);
        both_src_alpha_duplicate = vk_blend_factor(0x0bu);
        both_inv_src_alpha = vk_blend_factor(0x0cu);
        unknown_blend = vk_blend_factor(0x7fu);
    });
    CHECK(both_src_alpha == 0u && both_src_alpha_duplicate == 0u &&
              both_inv_src_alpha == 0u,
          "paired blend factors retain the fail-visible single-factor ZERO fallback");
    CHECK(unknown_blend == 0u,
          "unknown RDNA2 blend factor retains the fail-visible ZERO fallback");
    CHECK(occurrence_count(blend_diagnostics, "factor=0xb ") == 1u &&
              occurrence_count(blend_diagnostics, "factor=0xc ") == 1u &&
              occurrence_count(blend_diagnostics, "factor=0x7f ") == 1u,
          "unsupported blend diagnostics emit once per distinct factor");
    {
        RenderState paired{};
        paired.color_src_blend = 0x0bu;  // BOTH_SRC_ALPHA
        paired.color_dst_blend = 0x00u;  // overridden by the paired source mode
        paired.separate_alpha_blend = true;
        paired.alpha_src_blend = 0x0cu;  // BOTH_INV_SRC_ALPHA
        paired.alpha_dst_blend = 0x01u;  // overridden by the paired source mode
        paired.color1_src_blend = 0x0cu;
        paired.color1_dst_blend = 0x00u;
        paired.separate_alpha_blend1 = true;
        paired.alpha1_src_blend = 0x0bu;
        paired.alpha1_dst_blend = 0x01u;
        const ResolvedPipelineState resolved = resolve_pipeline_state(paired);
        CHECK(resolved.src_color_blend_factor == 6u && resolved.dst_color_blend_factor == 7u,
              "BOTH_SRC_ALPHA resolves to SRC_ALPHA/ONE_MINUS_SRC_ALPHA and overrides dst");
        CHECK(resolved.src_alpha_blend_factor == 7u && resolved.dst_alpha_blend_factor == 6u,
              "separate alpha BOTH_INV_SRC_ALPHA resolves to inverse paired factors");
        CHECK(resolved.src_color_blend_factor1 == 7u && resolved.dst_color_blend_factor1 == 6u,
              "MRT1 BOTH_INV_SRC_ALPHA resolves to inverse paired factors");
        CHECK(resolved.src_alpha_blend_factor1 == 6u && resolved.dst_alpha_blend_factor1 == 7u,
              "MRT1 separate alpha BOTH_SRC_ALPHA resolves to paired factors");
    }
    CHECK(vk_blend_op(2u) == 3u, "RDNA2 comb Min(2) -> VK MIN(3) (non-identity)");

    // #381: separate alpha blend. The extractor's rs (bit 29 clear) mirrors color into alpha on resolve;
    // with SEPARATE_ALPHA_BLEND set, the alpha channel resolves from its OWN factors, independent of color.
    CHECK(!rs.separate_alpha_blend, "SEPARATE_ALPHA_BLEND not set in the sample stream");
    {
        ResolvedPipelineState mirror = resolve_pipeline_state(rs);
        CHECK(mirror.src_alpha_blend_factor == mirror.src_color_blend_factor &&
              mirror.dst_alpha_blend_factor == mirror.dst_color_blend_factor &&
              mirror.alpha_blend_op == mirror.color_blend_op,
              "no SEPARATE_ALPHA_BLEND -> alpha factors mirror color");
        RenderState sep = rs;
        sep.separate_alpha_blend = true;
        sep.alpha_src_blend = 1u;  // One
        sep.alpha_dst_blend = 5u;  // OneMinusSrcAlpha
        sep.alpha_comb_fcn  = 0u;  // Add
        ResolvedPipelineState psep = resolve_pipeline_state(sep);
        CHECK(psep.src_alpha_blend_factor == vk_blend_factor(1u) &&
              psep.dst_alpha_blend_factor == vk_blend_factor(5u) &&
              psep.src_alpha_blend_factor != psep.src_color_blend_factor,
              "SEPARATE_ALPHA_BLEND -> alpha uses its own factors (One/OneMinusSrcAlpha), not color's");
    }

    CHECK(rs.db_depth_control  == 0x00000046u, "db_depth_control raw preserved");
    CHECK(rs.has_cb_color_control && rs.cb_color_control == 0x00CC0010u,
          "programmed cb_color_control presence and raw value preserved");
    CHECK(rs.has_cb_target_mask && rs.cb_target_mask == 0x000000FFu,
          "programmed cb_target_mask presence and raw value preserved");
    CHECK(rs.has_cb_shader_mask && rs.cb_shader_mask == 0x000000F3u,
          "programmed cb_shader_mask presence and raw value preserved");
    CHECK(rs.has_db_depth_size_xy,
          "programmed DB_DEPTH_SIZE_XY presence is distinct from an absent zero value");

    // The opt-in late-draw trace snapshots the raw-to-resolved boundary without depending on
    // environment variables or logging. This is the evidence needed to distinguish an explicit
    // disabled color mode from either fixed-function mask suppressing an otherwise-live shader.
    {
        const ResolvedPipelineState resolved = resolve_pipeline_state(rs);
        const ColorStateTraceSnapshot trace = snapshot_color_state_trace(rs, resolved);
        CHECK(trace.es_addr == rs.es_addr && trace.ps_addr == rs.ps_addr &&
              trace.has_cb_color_control && trace.cb_color_control == 0x00CC0010u &&
              trace.cb_color_mode == P::CB_COLOR_CONTROL_MODE_NORMAL,
              "color-state snapshot retains shader identity and raw CB color mode");
        CHECK(trace.has_cb_target_mask && trace.cb_target_mask == 0xFFu &&
              trace.has_cb_shader_mask && trace.cb_shader_mask == 0xF3u &&
              trace.color_targets[0].resolved_write_mask == 0x3u &&
              trace.color_targets[1].resolved_write_mask == 0xFu,
              "color-state snapshot relates raw target/shader masks to every resolved MRT mask");
        CHECK(trace.color_targets[0].base == rs.color0_base &&
              trace.color_targets[0].width == 1024u && trace.color_targets[0].height == 32u &&
              trace.color_targets[0].raw_format == 0xAu,
              "color-state snapshot retains color target identity, dimensions, and raw format");
        CHECK(trace.has_depth_extent && trace.depth_width == 0x235u &&
              trace.depth_height == 0x124u && trace.raw_depth_size_xy == 0x01230234u &&
              trace.depth_read_base == rs.depth_read_base &&
              trace.depth_write_base == rs.depth_write_base &&
              trace.stencil_read_base == rs.stencil_read_base &&
              trace.stencil_write_base == rs.stencil_write_base &&
              trace.htile_data_base == rs.htile_data_base,
              "color-state snapshot retains decoded depth extent and every backing identity");
        CHECK(color_state_trace_matches_dimension(trace, 1024u, 32u) &&
              !color_state_trace_matches_dimension(trace, 3840u, 2160u),
              "color-state trace dimension filter matches programmed color targets only");

        // #1459: a resolved pipeline must carry WHY its color write mask is zero, not merely that it
        // is. A present zero target mask and a present zero shader mask both resolve to
        // color_write_mask == 0 for different reasons, each demanding a different fix, so a capsule
        // that records only the resolved mask makes them indistinguishable offline. Assert the
        // retained triple separates them.
        //
        // #1724 removed the third case: MODE=DISABLE no longer zeroes an explicitly programmed mask,
        // so that state now resolves to write-all and is asserted as such below. The raw triple is
        // still retained for it, which is what keeps the offline question answerable.
        GpuState zero_target_state;
        zero_target_state.cx[P::CB_TARGET_MASK] = 0u;
        zero_target_state.cx[P::CB_SHADER_MASK] = 0xFFu;
        zero_target_state.cx[P::CB_COLOR_CONTROL] = 0x00CC0010u;   // MODE = NORMAL
        const ResolvedPipelineState zero_target =
            resolve_pipeline_state(extract_render_state(zero_target_state));

        GpuState zero_shader_state;
        zero_shader_state.cx[P::CB_TARGET_MASK] = 0xFFu;
        zero_shader_state.cx[P::CB_SHADER_MASK] = 0u;
        zero_shader_state.cx[P::CB_COLOR_CONTROL] = 0x00CC0010u;   // MODE = NORMAL
        const ResolvedPipelineState zero_shader =
            resolve_pipeline_state(extract_render_state(zero_shader_state));

        GpuState disabled_state;
        disabled_state.cx[P::CB_TARGET_MASK] = 0xFFu;
        disabled_state.cx[P::CB_SHADER_MASK] = 0xFFu;
        disabled_state.cx[P::CB_COLOR_CONTROL] = 0x00CC0000u;      // MODE = DISABLE
        const ResolvedPipelineState disabled =
            resolve_pipeline_state(extract_render_state(disabled_state));

        CHECK(zero_target.color_write_mask == 0 && zero_shader.color_write_mask == 0,
              "both mask-derived suppression causes resolve to the same zero color write mask");
        // #1724: the guest's explicit write-all mask survives MODE=DISABLE. Astro Bot programs
        // exactly this combination on 30 of 36 draws in submit 6179 — including a 140,825-dword
        // fragment shader across three MRTs — and the old override dropped every one of them.
        CHECK(disabled.color_write_mask == 0xFu && disabled.color1_write_mask == 0xFu,
              "MODE=DISABLE does not override an explicitly programmed CB_TARGET_MASK");
        CHECK(zero_target.has_cb_target_mask && zero_target.cb_target_mask == 0u &&
              zero_target.has_cb_shader_mask && zero_target.cb_shader_mask == 0xFFu,
              "a present zero CB_TARGET_MASK is retained as present-and-zero");
        CHECK(zero_shader.has_cb_shader_mask && zero_shader.cb_shader_mask == 0u &&
              zero_shader.has_cb_target_mask && zero_shader.cb_target_mask == 0xFFu,
              "a present zero CB_SHADER_MASK is distinguishable from a zero target mask");
        CHECK(disabled.has_cb_color_control &&
              ((disabled.cb_color_control >> P::CB_COLOR_CONTROL_MODE_SHIFT) &
               P::CB_COLOR_CONTROL_MODE_MASK) == P::CB_COLOR_CONTROL_MODE_DISABLE &&
              disabled.cb_target_mask == 0xFFu && disabled.cb_shader_mask == 0xFFu,
              "the raw triple still records MODE=DISABLE alongside the write-all masks");

        // The absent case must stay distinct from all of them: no register programmed at all
        // resolves to write-all, which is the opposite outcome of a present zero.
        const ResolvedPipelineState absent = resolve_pipeline_state(extract_render_state(GpuState{}));
        CHECK(!absent.has_cb_target_mask && !absent.has_cb_shader_mask &&
              !absent.has_cb_color_control && absent.color_write_mask == 0xFu,
              "an absent color-state triple stays distinct and still resolves to write-all");

        const RenderState empty = extract_render_state(GpuState{});
        const ColorStateTraceSnapshot empty_trace =
            snapshot_color_state_trace(empty, resolve_pipeline_state(empty));
        CHECK(!empty_trace.has_cb_color_control && !empty_trace.has_cb_target_mask &&
              !empty_trace.has_cb_shader_mask && empty_trace.cb_target_mask == 0xFFFFFFFFu &&
              empty_trace.cb_shader_mask == 0xFFFFFFFFu && !empty_trace.has_depth_extent,
              "color-state snapshot distinguishes absent registers from effective write-all fallbacks");
    }

    // #919's real contract, preserved by #1724: a COLOR-DISABLED draw must still execute for its
    // depth/stencil side effect. #1724 changed only WHERE "color-disabled" comes from — the guest's
    // explicit CB_TARGET_MASK, never CB_COLOR_CONTROL.MODE. Presence still matters because zero is
    // also the historical value of an absent register in direct RenderState users. DCC_DECOMPRESS
    // remains owned by the helper-program path in gpu_execute.hpp.
    {
        GpuState absent_state;
        absent_state.cx[P::CB_TARGET_MASK] = 0xFFu;
        absent_state.cx[P::CB_SHADER_MASK] = 0xFFu;
        RenderState absent = extract_render_state(absent_state);
        ResolvedPipelineState absent_ps = resolve_pipeline_state(absent);
        CHECK(!absent.has_cb_color_control && absent_ps.color_write_mask == 0xFu &&
                  absent_ps.color1_write_mask == 0xFu,
              "absent CB_COLOR_CONTROL retains legacy color-write behavior");

        // The colour-disabled idiom this suite covers is CB_TARGET_MASK=0. It must resolve to no
        // colour write AND still carry its depth/stencil side effect — that is the contract #919
        // existed for, honoured by the mask derivation with no MODE involvement. It is the idiom
        // measured titles use for a prepass; it is not the only idiom hardware allows (see the
        // affected-draw counts in render_state.cpp).
        GpuState prepass_state;
        prepass_state.cx[P::CB_TARGET_MASK] = 0u;
        prepass_state.cx[P::CB_SHADER_MASK] = 0xFFu;
        prepass_state.cx[P::CB_COLOR_CONTROL] = 0x00CC0010u;   // MODE = NORMAL
        RenderState prepass = extract_render_state(prepass_state);
        prepass.z_write_enable = true;
        ResolvedPipelineState prepass_ps = resolve_pipeline_state(prepass);
        CHECK(prepass_ps.color_write_mask == 0 && prepass_ps.color1_write_mask == 0,
              "a zero CB_TARGET_MASK suppresses every MRT color-write mask");
        CHECK(prepass_ps.depth_write_enable && has_depth_stencil_side_effect(prepass_ps),
              "a color-disabled prepass still carries its depth/stencil side effect");

        // #1724: MODE=DISABLE must NOT override an explicit mask. Astro Bot programs exactly this
        // on 30 of 36 draws in submit 6179 — draw[70] carries target-mask=0x737 across three MRTs
        // with a 140,825-dword fragment shader at 4K — and the old override resolved all of them to
        // cwm=0, after which the executor's no-effect path dropped them. The MODE=NORMAL case above
        // uses the identical base state, so this pair discriminates the mode from the mask.
        RenderState disabled = absent;
        disabled.has_cb_color_control = true;
        disabled.cb_color_control =
            P::CB_COLOR_CONTROL_MODE_DISABLE << P::CB_COLOR_CONTROL_MODE_SHIFT;
        disabled.z_write_enable = true;
        ResolvedPipelineState disabled_ps = resolve_pipeline_state(disabled);
        // CB_TARGET_MASK/CB_SHADER_MASK are 8 bits here, so they describe MRT0 and MRT1 only;
        // slots 2..7 are legitimately zero and are not part of this contract.
        CHECK(disabled_ps.color_write_mask == 0xFu && disabled_ps.color1_write_mask == 0xFu &&
                  disabled_ps.color_targets[0].write_mask == 0xFu &&
                  disabled_ps.color_targets[1].write_mask == 0xFu,
              "CB MODE=DISABLE does not override an explicitly programmed write-all mask");
        // The escape hatch must actually restore the old behaviour, or it is worse than useless:
        // an agent would A/B it, see no change, and wrongly clear #1724 as the cause. The env var
        // is read once into a static, so this asserts the predicate the draw path consults rather
        // than re-entering resolve_pipeline_state with a changed environment.
        CHECK(!legacy_cb_disable_mask_enabled(),
              "the legacy CB_DISABLE override is OFF unless explicitly requested");

        // (No DS assertion here: depth_write_enable is set directly on this state and nothing in
        // the MODE path could clear it, so it would pass in both arms. The prepass DS check above
        // is a general invariant guard and passes in both arms too — neither is load-bearing for
        // #1724. What discriminates this fix is the write-mask CHECK immediately above and the
        // pixel-level pair in test_multidraw_render.cpp.)

        RenderState normal = absent;
        normal.has_cb_color_control = true;
        normal.cb_color_control =
            P::CB_COLOR_CONTROL_MODE_NORMAL << P::CB_COLOR_CONTROL_MODE_SHIFT;
        CHECK(resolve_pipeline_state(normal).color_write_mask == 0xFu,
              "explicit CB MODE=NORMAL retains ordinary color writes");

        RenderState dcc = absent;
        dcc.has_cb_color_control = true;
        dcc.cb_color_control =
            P::CB_COLOR_CONTROL_MODE_DCC_DECOMPRESS << P::CB_COLOR_CONTROL_MODE_SHIFT;
        CHECK(resolve_pipeline_state(dcc).color_write_mask == 0xFu,
              "DCC decompress keeps its helper-program handling outside state resolution");

        // #1588's A/B lever must be OFF by default and must not touch the resolved state until it
        // is asked to. Same reasoning as the #1724 hatch above: an agent who A/B's a lever that is
        // silently already on, or silently cannot turn on, draws the wrong conclusion either way.
        RenderState efc = absent;
        efc.has_cb_color_control = true;
        efc.cb_color_control =
            P::CB_COLOR_CONTROL_MODE_ELIMINATE_FAST_CLEAR << P::CB_COLOR_CONTROL_MODE_SHIFT;
        ResolvedPipelineState efc_ps = resolve_pipeline_state(efc);
        CHECK(!cb_eliminate_fast_clear_writes_no_color(),
              "the ELIMINATE_FAST_CLEAR colour-suppression lever is OFF unless explicitly requested");
        CHECK(efc_ps.color_write_mask == 0xFu && efc_ps.color1_write_mask == 0xFu &&
                  efc_ps.color_targets[0].write_mask == 0xFu,
              "ELIMINATE_FAST_CLEAR still writes colour with the lever off (the #1588 gap is "
              "reported, not silently changed)");

        // #1588 item 2: the unmodeled-mode report is COUNTABLE, not deduped per mode value. The old
        // assertion here checked `occurrence_count(..., "MODE=2 ") == 1` — i.e. the dedupe itself —
        // so a run in which one draw hit the path was indistinguishable from one in which hundreds
        // of thousands did, and #1588 had to be sized from a separate PROSPER_COLORSTATETRACE run.
        //
        // Deliberately NOT asserted here: what these modes do to the draw. prosper still executes
        // them as ordinary colour draws, that is the open defect (#1588, blocked on #1706), and
        // pinning it would make the eventual fix read as a regression. The old assertion's message
        // claimed "while retaining fallback behavior" while testing only the log, which is exactly
        // the vacuous half this replaces; the behavioural contract belongs with the fix.
        //
        // Mode 7 is untouched by every other check in this file, so its counter starts at zero and
        // pins the print schedule exactly: reports land at counts 1, 2 and 4, each carrying its own
        // running count, while the counter records all five occurrences.
        CHECK(unmodeled_cb_color_mode_count(7u) == 0u,
              "mode 7 is unused earlier in this process (precondition for the schedule assertion)");
        RenderState unsupported7 = absent;
        unsupported7.has_cb_color_control = true;
        unsupported7.cb_color_control = 7u << P::CB_COLOR_CONTROL_MODE_SHIFT;
        const std::string mode_diagnostics = capture_stderr([&] {
            for (int i = 0; i < 5; ++i) (void)resolve_pipeline_state(unsupported7);
        });
        CHECK(occurrence_count(mode_diagnostics, "MODE=7 ") == 3u &&
                  occurrence_count(mode_diagnostics, "count=1)") == 1u &&
                  occurrence_count(mode_diagnostics, "count=2)") == 1u &&
                  occurrence_count(mode_diagnostics, "count=4)") == 1u &&
                  unmodeled_cb_color_mode_count(7u) == 5u,
              "unmodeled-mode reports are power-of-two spaced with an exact running count, and the "
              "counter records every occurrence rather than the printed lines");

        // The counter is per-mode, not a single total: a report for one value must not advance
        // another's count, or a per-title census cannot attribute exposure to a mode. The second
        // clause is what makes this discriminating — a single shared counter would still satisfy
        // the mode-2 delta on its own — so keep the pair together if this is ever edited.
        //
        // All four unmodeled values are exercised. The predicate is exclusion-based, so 4 and 5 are
        // covered by construction, but the block this replaced exercised 2 and 5 and it costs one
        // loop to keep every value that reaches this path under test rather than reasoned about.
        const uint64_t before2 = unmodeled_cb_color_mode_count(2u);
        const uint64_t before4 = unmodeled_cb_color_mode_count(4u);
        const uint64_t before5 = unmodeled_cb_color_mode_count(5u);
        (void)capture_stderr([&] {
            for (uint32_t mode : {P::CB_COLOR_CONTROL_MODE_ELIMINATE_FAST_CLEAR, 4u, 5u}) {
                RenderState unmodeled = absent;
                unmodeled.has_cb_color_control = true;
                unmodeled.cb_color_control = mode << P::CB_COLOR_CONTROL_MODE_SHIFT;
                (void)resolve_pipeline_state(unmodeled);
                (void)resolve_pipeline_state(unmodeled);
            }
        });
        CHECK(unmodeled_cb_color_mode_count(2u) - before2 == 2u &&
                  unmodeled_cb_color_mode_count(4u) - before4 == 2u &&
                  unmodeled_cb_color_mode_count(5u) - before5 == 2u &&
                  unmodeled_cb_color_mode_count(7u) == 5u,
              "each unmodeled mode counts independently of the others");

        // The SCHEDULE must be per-mode too, not just the totals — otherwise one mode's traffic
        // moves another's print points and a busy title silences a rare mode entirely. Mode 7 sat at
        // 5; three more resolves reach 8 and must print exactly once. Six unmodeled resolves for
        // other modes happened in between, so a single shared schedule counter would be at 14 here
        // and print nothing. That is the arm this assertion exists for: without it, a shared
        // schedule counter passes the whole block, because mode 7 is resolved first and its early
        // ordinals coincide with the global ones.
        //
        // The `>= 6u` clause is the load-bearing one and is NOT redundant with the comment above it.
        // Moving the mode-2/4/5 block below this one is the single edit that would let a shared
        // counter run 5 -> 6, 7, 8, print `count=8)`, and leave this assertion **passing while no
        // longer discriminating** — every other edit class fails loudly. Prose does not survive a
        // reorder, so the dependency is asserted mechanically rather than described.
        const std::string mode7_resumed = capture_stderr([&] {
            for (int i = 0; i < 3; ++i) (void)resolve_pipeline_state(unsupported7);
        });
        CHECK(unmodeled_cb_color_mode_count(2u) + unmodeled_cb_color_mode_count(4u) +
                      unmodeled_cb_color_mode_count(5u) >= 6u &&
                  occurrence_count(mode7_resumed, "count=8)") == 1u &&
                  occurrence_count(mode7_resumed, "MODE=7 ") == 1u &&
                  unmodeled_cb_color_mode_count(7u) == 8u,
              "the power-of-two schedule is per-mode, not shared across modes");

        // The modeled modes must never reach the report — a false positive here would make a
        // per-title census unusable, since NORMAL is the overwhelming majority.
        //
        // #1724 moved DISABLE OUT of this set. prosper no longer models it as anything, so it is now
        // an unmodeled color-block operation and must be counted like one; the assertion below is
        // what keeps #1708's instrument honest in the branch #1706 needs measured.
        const uint64_t before0 = unmodeled_cb_color_mode_count(0u);
        const uint64_t before1 = unmodeled_cb_color_mode_count(1u);
        const uint64_t before3 = unmodeled_cb_color_mode_count(3u);
        const uint64_t before6 = unmodeled_cb_color_mode_count(6u);
        const std::string disable_diagnostics = capture_stderr([&] {
            RenderState disabled_mode = absent;
            disabled_mode.has_cb_color_control = true;
            disabled_mode.cb_color_control =
                P::CB_COLOR_CONTROL_MODE_DISABLE << P::CB_COLOR_CONTROL_MODE_SHIFT;
            (void)resolve_pipeline_state(disabled_mode);
        });
        CHECK(unmodeled_cb_color_mode_count(0u) == before0 + 1u,
              "#1724: DISABLE is counted as an unmodeled color-block operation");
        (void)disable_diagnostics;
        const std::string modeled_diagnostics = capture_stderr([&] {
            for (uint32_t mode : {P::CB_COLOR_CONTROL_MODE_NORMAL,
                                  P::CB_COLOR_CONTROL_MODE_RESOLVE,
                                  P::CB_COLOR_CONTROL_MODE_DCC_DECOMPRESS}) {
                RenderState modeled = absent;
                modeled.has_cb_color_control = true;
                modeled.cb_color_control = mode << P::CB_COLOR_CONTROL_MODE_SHIFT;
                (void)resolve_pipeline_state(modeled);
            }
        });
        // The four counter deltas are the real contract here: they are text-independent, so they
        // cannot go vacuous. The string clause is a second look at the same fact, and it CAN go
        // vacuous on its own — a message reworded to, say, "COLOR_MODE=%u" would keep the schedule
        // assertion's "MODE=7 " passing while silently dropping this anchor. That is acceptable only
        // because the deltas beside it do not depend on any text; do not let the string clause stand
        // alone if this CHECK is ever split.
        CHECK(modeled_diagnostics.find("CB_COLOR_CONTROL.MODE=") == std::string::npos &&
                  unmodeled_cb_color_mode_count(1u) == before1 &&
                  unmodeled_cb_color_mode_count(3u) == before3 &&
                  unmodeled_cb_color_mode_count(6u) == before6,
              "NORMAL, RESOLVE and DCC_DECOMPRESS are never reported or counted");

        // MODE=RESOLVE(3) is a modeled hardware MSAA resolve: resolve_pipeline_state flags cb_resolve so
        // the live backend copies color0->color1, and it is NOT warned as unmodeled. Would fail before the
        // resolve implementation (cb_resolve=false + a "MODE=3 " unmodeled warning).
        RenderState resolve_mode = absent;
        resolve_mode.has_cb_color_control = true;
        resolve_mode.cb_color_control =
            P::CB_COLOR_CONTROL_MODE_RESOLVE << P::CB_COLOR_CONTROL_MODE_SHIFT;
        const std::string resolve_diag = capture_stderr([&] {
            (void)resolve_pipeline_state(resolve_mode);
        });
        CHECK(resolve_pipeline_state(resolve_mode).cb_resolve &&
                  occurrence_count(resolve_diag, "MODE=3 ") == 0u,
              "CB_COLOR_CONTROL.MODE=RESOLVE flags cb_resolve and is not warned as unmodeled");
    }

    // #309: CB fast-clear word extraction + format-aware decode in resolve_pipeline_state.
    CHECK(rs.color0_has_clear, "color0_has_clear = true (CLEAR_WORD programmed)");
    CHECK(rs.color0_clear_word0 == 0x11223344u, "color0_clear_word0 preserved");
    {
        // PROSPER_CLEARLOG must report the words the guest actually programmed.
        //
        // This asserts the DIAGNOSTIC's output, not the extractor's fields, because the two can
        // disagree: the log used to sit ABOVE the two assignments that fill
        // `color0_clear_word0`/`_word1`, so it read `RenderState`'s member initializers and printed
        // `word0=0x00000000 word1=0x00000000` for every target in every title, while the fields
        // themselves were correct and the assertions above passed. A hypothesis on #2014 was
        // retired on that constant. The mutation this arm exists to catch is exactly that move:
        // put the `if (clearlog)` block back above the `rs.color0_clear_word0 = ...` assignments
        // in `extract_render_state` and this CHECK fails while every other CHECK in this file
        // still passes.
        //
        // The dedup set inside the diagnostic is keyed on (base, format, word0) and is a
        // function-local static, so this must be the first CLEARLOG-armed extraction of this
        // (base, format, word) triple in the process. Nothing else in this file arms the env.
#ifdef _WIN32
        _putenv_s("PROSPER_CLEARLOG", "1");
#else
        setenv("PROSPER_CLEARLOG", "1", 1);
#endif
        // Computed, not reused: `st` was extracted above, and the diagnostic lives inside the
        // computation, which a reused answer does not run again.
        const std::string clear_diag =
            capture_stderr([&] { (void)extract_render_state_uncached(st); });
#ifdef _WIN32
        _putenv_s("PROSPER_CLEARLOG", "");
#else
        unsetenv("PROSPER_CLEARLOG");
#endif
        CHECK(occurrence_count(clear_diag, "[clearlog]") == 1u,
              "PROSPER_CLEARLOG prints one line for this target");
        CHECK(clear_diag.find("word0=0x11223344") != std::string::npos,
              "PROSPER_CLEARLOG reports the programmed CLEAR_WORD0, not the unassigned default");
        CHECK(clear_diag.find("word0=0x00000000") == std::string::npos,
              "PROSPER_CLEARLOG does not report a zero word for a programmed fast-clear");
    }
    {
        // This target is ALT/BGRA + SRGB, so byte0=B, byte1=G, byte2=R, byte3=A, with RGB linearized.
        ResolvedPipelineState ps = resolve_pipeline_state(rs);
        CHECK(ps.color_write_mask == 0x3u,
              "MRT0 write mask intersects CB_TARGET_MASK with CB_SHADER_MASK");
        CHECK(ps.has_clear_color, "resolve decodes the fast-clear color");
        CHECK_NEAR(ps.clear_color[0], srgb2lin(0x22 / 255.0f), "clear R = byte2 (ALT swap), sRGB-linearized");
        CHECK_NEAR(ps.clear_color[1], srgb2lin(0x33 / 255.0f), "clear G = byte1, sRGB-linearized");
        CHECK_NEAR(ps.clear_color[2], srgb2lin(0x44 / 255.0f), "clear B = byte0 (ALT swap), sRGB-linearized");
        CHECK_NEAR(ps.clear_color[3], 0x11 / 255.0f,           "clear A = byte3, linear (no sRGB on alpha)");
        CHECK(ps.has_clear_color1 && ps.color1_write_mask == 0xFu && ps.blend1_enable,
              "MRT1 clear, write mask, and blend state resolve independently");
        CHECK_NEAR(ps.clear_color1[0], 1.0f, "MRT1 clear R decodes from its own clear word");
        CHECK_NEAR(ps.clear_color1[1], 0.0f, "MRT1 clear G decodes from its own clear word");
        CHECK_NEAR(ps.clear_color1[2], 0.0f, "MRT1 clear B decodes from its own clear word");
        CHECK_NEAR(ps.clear_color1[3], 1.0f, "MRT1 clear A decodes from its own clear word");
    }
    {
        // STD/RGBA + UNORM: byte0=R, byte1=G, byte2=B, byte3=A, no sRGB — exact byte/255.
        RenderState r2{};
        r2.color0_format = 0xAu; r2.color0_number_type = 0u; r2.color0_comp_swap = 0u;
        r2.color0_has_clear = true; r2.color0_clear_word0 = 0x11223344u;
        ResolvedPipelineState p2 = resolve_pipeline_state(r2);
        CHECK(p2.has_clear_color, "STD/UNORM fast-clear decodes");
        CHECK_NEAR(p2.clear_color[0], 0x44 / 255.0f, "STD clear R = byte0");
        CHECK_NEAR(p2.clear_color[1], 0x33 / 255.0f, "STD clear G = byte1");
        CHECK_NEAR(p2.clear_color[2], 0x22 / 255.0f, "STD clear B = byte2");
        CHECK_NEAR(p2.clear_color[3], 0x11 / 255.0f, "STD clear A = byte3");
    }
    {
        // No fast-clear programmed -> has_clear_color false, default opaque black (never blue) (#309).
        RenderState r3{}; r3.color0_format = 0xAu; r3.color0_has_clear = false;
        ResolvedPipelineState p3 = resolve_pipeline_state(r3);
        CHECK(!p3.has_clear_color, "no fast-clear -> has_clear_color false");
        CHECK(p3.clear_color[0] == 0.0f && p3.clear_color[1] == 0.0f &&
              p3.clear_color[2] == 0.0f && p3.clear_color[3] == 1.0f,
              "no fast-clear -> default opaque-black clear color {0,0,0,1}");
    }
    {
        // Unmapped format with a clear word set -> undecoded, falls back to black (not a bogus color).
        RenderState r4{}; r4.color0_format = 0xCu; r4.color0_has_clear = true; r4.color0_clear_word0 = 0x11223344u;
        ResolvedPipelineState p4 = resolve_pipeline_state(r4);
        CHECK(!p4.has_clear_color, "unmapped format fast-clear -> has_clear_color false (black fallback)");
    }

    // #377: DB_DEPTH_CONTROL.BACKFACE_ENABLE=0 -> front stencil state applies to BOTH faces. Back must
    // NOT read the (unprogrammed) _BF regs, which would give STENCILFUNC_BF=0 -> NEVER and drop back faces.
    {
        RenderState s{};
        s.stencil_enable    = true;
        s.db_depth_control  = (1u << 0) | (4u << 8);   // STENCIL_ENABLE | STENCILFUNC=GREATER(4), BACKFACE_ENABLE=0
        s.db_stencil_control = 0x2;                     // some front op; _BF fields left 0
        s.db_stencilrefmask  = 0x1234;                 // front ref/mask; _BF left 0
        ResolvedPipelineState p = resolve_pipeline_state(s);
        CHECK(p.stencil_compare_op[0] == 4u, "front stencil func = GREATER(4)");
        CHECK(p.stencil_compare_op[1] == p.stencil_compare_op[0],
              "BACKFACE_ENABLE=0: back stencil func mirrors front (not NEVER from unprogrammed _BF)");
        CHECK(p.stencil_ref[1] == p.stencil_ref[0] && p.stencil_compare_mask[1] == p.stencil_compare_mask[0],
              "BACKFACE_ENABLE=0: back ref/mask mirror front");
        s.db_depth_control |= (1u << 7);               // BACKFACE_ENABLE=1 -> back independent (from _BF=0 -> NEVER)
        ResolvedPipelineState p2 = resolve_pipeline_state(s);
        CHECK(p2.stencil_compare_op[1] != p2.stencil_compare_op[0],
              "BACKFACE_ENABLE=1: back stencil is independent from front (_BF sourced)");
    }

    {
        // The EXACT per-mode totals must be reportable, and must name every mode that actually
        // counted. `report_unmodeled_cb_color_mode` prints at powers of two, so the log alone gives
        // only a lower bound; three concurrent lanes quoted such bounds on #1706 in one night
        // because this accessor had no production caller. The atexit dump added with this test is
        // that caller; this arm covers its formatting without needing a process exit.
        //
        // Driven from the counters this file has already incremented above, so the expected values
        // are read from the same accessor rather than hardcoded -- a hardcoded count would break
        // whenever an unrelated case is added to this file, which is how a useful arm gets deleted.
        char summary[256] = {0};
        const bool any = prosper::gpu::unmodeled_cb_color_mode_summary(summary, sizeof summary);
        uint64_t counted = 0;
        for (uint32_t m = 0; m <= 7u; ++m) counted += prosper::gpu::unmodeled_cb_color_mode_count(m);
        // NOT a discriminating arm on this ordering, and saying so rather than leaving it to look
        // like one: the cases above have already incremented modes 2/4/5/7, so `counted` cannot be
        // zero here and the equality cannot fail. It is kept because it pins the direction.
        //
        // The two arms below cover the `!out || cap == 0` early return, which is a DIFFERENT false
        // branch from the `!total` one. `!total` is not reachable from a test in this process at
        // all: the counters are process-global and already non-zero by the time any arm runs, and
        // nothing resets them. It is covered by construction (the sum of all eight slots) rather
        // than by an arm, and this comment says so instead of letting the arms below look like they
        // reach it.
        CHECK(any && counted != 0,
              "unmodeled-mode summary reports content after this file's unmodeled-mode draws");
        CHECK(!prosper::gpu::unmodeled_cb_color_mode_summary(summary, 0),
              "unmodeled-mode summary declines a zero-capacity buffer");
        CHECK(!prosper::gpu::unmodeled_cb_color_mode_summary(nullptr, sizeof summary),
              "unmodeled-mode summary declines a null buffer");
        if (any) {
            bool all_named = true;
            for (uint32_t m = 0; m <= 7u; ++m) {
                const uint64_t n = prosper::gpu::unmodeled_cb_color_mode_count(m);
                if (!n) continue;
                char want[48];
                snprintf(want, sizeof want, "mode%u=%llu", m, (unsigned long long)n);
                if (!strstr(summary, want)) { all_named = false; break; }
            }
            CHECK(all_named,
                  "unmodeled-mode summary names every mode with a non-zero count, at its exact total");
            // A mode that counted ZERO must not appear: a row of zeroes would make a title that
            // decodes no unmodeled mode look like one that decodes several, destroying the control.
            bool no_zero_rows = true;
            for (uint32_t m = 0; m <= 7u; ++m) {
                if (prosper::gpu::unmodeled_cb_color_mode_count(m)) continue;
                char unwanted[48];
                snprintf(unwanted, sizeof unwanted, "mode%u=0 ", m);
                if (strstr(summary, unwanted)) { no_zero_rows = false; break; }
            }
            CHECK(no_zero_rows, "unmodeled-mode summary omits modes that never counted");
        }
    }

    EXPECT_EQ(fails, 0);
}

// #4457: an unproved colour extent says which check refused it, in check order, so a caller that
// pays for the unproved case (the ordered-DMA readback) can name the missing shape.
TEST(RenderState, ColorExtentRefusalNamesTheFirstFailingCheck) {
    ColorTargetState proved;
    proved.base = 0x100000;
    proved.format = 0xAu;   // COLOR_8_8_8_8
    proved.has_extent = true;
    proved.has_attrib3 = true;
    proved.width = 64;
    proved.height = 64;
    proved.resource_type = 1u;
    ColorExtentRefusal why = ColorExtentRefusal::Count;
    EXPECT_GT(color_target_physical_bytes(proved, &why), 0u);
    EXPECT_EQ(why, ColorExtentRefusal::None);

    const auto refusal = [&](auto mutate) {
        ColorTargetState target = proved;
        mutate(target);
        ColorExtentRefusal reason = ColorExtentRefusal::None;
        EXPECT_EQ(color_target_physical_bytes(target, &reason), 0u);
        EXPECT_EQ(color_target_physical_bytes(target), 0u);   // the reason is optional
        return reason;
    };
    using R = ColorExtentRefusal;
    EXPECT_EQ(refusal([](ColorTargetState& t) { t.base = 0; }), R::Unbound);
    EXPECT_EQ(refusal([](ColorTargetState& t) { t.has_extent = false; }), R::NoExtent);
    EXPECT_EQ(refusal([](ColorTargetState& t) { t.has_attrib3 = false; }), R::NoAttrib3);
    EXPECT_EQ(refusal([](ColorTargetState& t) { t.width = 16385; }), R::Dimensions);
    EXPECT_EQ(refusal([](ColorTargetState& t) { t.format = 0; }), R::Format);
    EXPECT_EQ(refusal([](ColorTargetState& t) { t.mip_level = 1; }), R::MipLevel);
    EXPECT_EQ(refusal([](ColorTargetState& t) { t.in_mip_tail = true; }), R::MipTail);
    EXPECT_EQ(refusal([](ColorTargetState& t) { t.resource_type = 2u; }), R::VolumeView);
    EXPECT_EQ(refusal([](ColorTargetState& t) { t.slice_max = 3; }), R::ArrayOrLayered);
    const auto volume = [](ColorTargetState& t) {
        t.resource_type = 2u;
        t.has_view = true;
        t.mip0_depth = 3u;   // four slices, all in view
        t.slice_max = 3u;
        t.color_sw_mode = 27u;   // SW_64KB_R_X, which has a volume layout
    };
    EXPECT_EQ(refusal([&](ColorTargetState& t) {
                  volume(t);
                  t.log2_samples = 1u;
              }),
              R::VolumeMsaa);
    EXPECT_EQ(refusal([&](ColorTargetState& t) {
                  volume(t);
                  t.color_sw_mode = 2u;
              }),
              R::VolumeTileMode);
    EXPECT_EQ(refusal([](ColorTargetState& t) { t.log2_samples = 4; }), R::Msaa);
    EXPECT_EQ(refusal([](ColorTargetState& t) { t.color_sw_mode = 2; }), R::TileMode);
    // Check order: the earlier refusal wins when two apply.
    EXPECT_EQ(refusal([](ColorTargetState& t) {
                  t.mip_level = 1;
                  t.color_sw_mode = 2;
              }),
              R::MipLevel);
    for (size_t r = 0; r < static_cast<size_t>(R::Count); ++r)
        EXPECT_STRNE(color_extent_refusal_name(static_cast<R>(r)), "?");
}

// Where a target's compression metadata lies, for each slot; nowhere while DCC is switched off.
TEST(RenderState, AColorTargetNamesItsCompressionMetadata) {
    namespace P = prosper::agc::Pm4;
    GpuState st;
    for (const uint32_t slot : {0u, 3u}) {
        st.cx[P::CB_COLOR0_BASE + slot * 0xfu] = 0x1000;
        st.cx[P::CB_COLOR0_INFO + slot * 0xfu] = P::CB_COLOR0_INFO_DCC_ENABLE_MASK
                                                 << P::CB_COLOR0_INFO_DCC_ENABLE_SHIFT;
        st.cx[P::CB_COLOR0_DCC_BASE + slot * 0xfu] = 0x51316700u + slot;
        st.cx[P::CB_COLOR0_DCC_BASE_EXT + slot] = 0x1u;
    }
    const RenderState on = extract_render_state(st);
    EXPECT_EQ(on.color_targets[0].dcc_base, 0x15131670000ull);
    EXPECT_EQ(on.color_targets[3].dcc_base, 0x15131670300ull);
    st.cx[P::CB_COLOR0_INFO] = 0;
    EXPECT_EQ(extract_render_state(st).color_targets[0].dcc_base, 0u);
}

// #4457: the footprint bound is the exact extent where one is proved, a block-class bound where
// only the sample count or swizzle mode lacks an exact size, and nothing for any other refusal.
TEST(RenderState, ColorFootprintBoundExtendsOnlyTheSizeRefusals) {
    ColorTargetState target;
    target.base = 0x100000;
    target.format = 0xAu;   // COLOR_8_8_8_8
    target.has_extent = true;
    target.has_attrib3 = true;
    target.width = 3840;
    target.height = 2160;
    target.resource_type = 1u;
    target.color_sw_mode = 27u;   // SW_64KB_R_X
    EXPECT_EQ(color_target_footprint_bound_bytes(target), color_target_physical_bytes(target));

    target.log2_samples = 2u;   // 4xaa: no exact size for R_X, so only the bound answers
    ColorExtentRefusal why = ColorExtentRefusal::None;
    EXPECT_EQ(color_target_physical_bytes(target, &why), 0u);
    EXPECT_EQ(why, ColorExtentRefusal::Msaa);
    EXPECT_GE(color_target_footprint_bound_bytes(target), uint64_t{60} * 34u * 65536u);

    ColorTargetState z = target;
    z.color_sw_mode = 24u;   // SW_64KB_Z_X 4xaa has an exact size, and the bound is that size
    EXPECT_GT(color_target_physical_bytes(z), 0u);
    EXPECT_EQ(color_target_footprint_bound_bytes(z), color_target_physical_bytes(z));

    ColorTargetState other = target;
    other.color_sw_mode = 26u;   // SW_64KB_D_X, single-sample: a tile-mode refusal, also bounded
    other.log2_samples = 0u;
    EXPECT_EQ(color_target_physical_bytes(other, &why), 0u);
    EXPECT_EQ(why, ColorExtentRefusal::TileMode);
    EXPECT_GE(color_target_footprint_bound_bytes(other), uint64_t{30} * 17u * 65536u);

    ColorTargetState mip = target;
    mip.mip_level = 1u;   // an earlier refusal: the bound must not paper over it
    EXPECT_EQ(color_target_footprint_bound_bytes(mip), 0u);
    // A level-0 view of a mip-chained allocation in an unmodelled mode: `base` is still the
    // allocation origin and level 0 sits above the smaller levels, so no level-0-sized bound from
    // `base` is safe (#4464 review).
    ColorTargetState chained = other;
    chained.max_mip = 1u;
    EXPECT_EQ(color_target_physical_bytes(chained, &why), 0u);
    EXPECT_EQ(why, ColorExtentRefusal::TileMode);
    EXPECT_EQ(color_target_footprint_bound_bytes(chained), 0u);
    ColorTargetState many_samples = target;
    many_samples.log2_samples = 31u;   // hand-built only: the live decode masks the field to 3 bits
    EXPECT_EQ(color_target_footprint_bound_bytes(many_samples), 0u);
    ColorTargetState layered = target;
    layered.slice_max = 1u;
    EXPECT_EQ(color_target_footprint_bound_bytes(layered), 0u);
    ColorTargetState unknown = target;
    unknown.color_sw_mode = 12u;   // VAR: no block class
    EXPECT_EQ(color_target_footprint_bound_bytes(unknown), 0u);
}

// A SRC1 factor makes MRT1 the second colour of target 0; the console then writes no other target.
TEST(RenderState, ASecondColorIsNoWriteToAnotherTarget) {
    RenderState state;
    state.cb_target_mask = state.cb_shader_mask = 0xfffu;
    state.color_src_blend = 1u;   // ONE
    state.color_dst_blend = 0xfu;   // SRC1_COLOR
    const auto masks = [&](bool blended) {
        state.blend_enable = blended;
        const ResolvedPipelineState ps = resolve_pipeline_state(state);
        EXPECT_EQ(ps.color1_write_mask, ps.color_targets[1].write_mask);
        EXPECT_EQ(blends_second_color(ps), blended);
        return std::array{ps.color_targets[0].write_mask, ps.color_targets[1].write_mask,
                          ps.color_targets[2].write_mask};
    };
    EXPECT_EQ(masks(false), (std::array{0xfu, 0xfu, 0xfu}));
    EXPECT_EQ(masks(true), (std::array{0xfu, 0u, 0u}));
}

TEST(RenderState, ASecondColorHasTheTypeOfTheFirst) {
    ResolvedPipelineState ps;
    ps.spi_shader_col_format = 0x77u;   // MRT0 and MRT1 as UINT16_ABGR
    ps.color_targets[0].format = 37u;   // R8G8B8A8_UNORM
    ps.color_targets[1].format = 41u;   // R8G8B8A8_UINT, left from an earlier draw
    EXPECT_EQ(fragment_export_formats(ps).uint_outputs, 2u) << "control: a target of its own";
    ps.color_targets[0].blend_enable = true;
    ps.color_targets[0].dst_alpha_blend_factor = 18u;   // ONE_MINUS_SRC1_ALPHA
    EXPECT_EQ(fragment_export_formats(ps).uint_outputs, 0u);
}
