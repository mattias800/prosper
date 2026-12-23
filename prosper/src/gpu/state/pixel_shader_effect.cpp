#include "gpu/state/pixel_shader_effect.hpp"

#include "gpu/pm4/command_processor.hpp"
#include "gpu/pm4/pm4_registers.hpp"

#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <iterator>

namespace prosper::gpu {
namespace P = prosper::agc::Pm4;

namespace {
// The DB_SHADER_CONTROL fields that only schedule the depth test or describe an export that the
// other fields must enable first. Every other set bit is a reason to run the bound program. A
// shader that writes memory asks for it with EXEC_ON_NOOP or EXEC_ON_HIER_FAIL.
constexpr uint32_t kAlphaToMaskDisable = 1u << 11u;
constexpr uint32_t kDepthBeforeShader = 1u << 12u;
constexpr uint32_t kDualQuadDisable = 1u << 15u;
constexpr uint32_t kFieldsWithoutEffect =
    (P::DB_SHADER_CONTROL_Z_ORDER_MASK << P::DB_SHADER_CONTROL_Z_ORDER_SHIFT) |
    (P::DB_SHADER_CONTROL_CONSERVATIVE_Z_EXPORT_MASK
     << P::DB_SHADER_CONTROL_CONSERVATIVE_Z_EXPORT_SHIFT) |
    kAlphaToMaskDisable | kDepthBeforeShader | kDualQuadDisable;
constexpr uint32_t kAlphaToMaskEnable = 1u;

// exp null, done, valid mask; s_endpgm
constexpr uint32_t kNullProgram[] = {0xf8001890u, 0x00000000u, 0xbf810000u};
} // namespace

bool pixel_shader_cannot_affect_draw(const GpuState& state, bool colour_discarded) {
    if (!colour_discarded) {
        const auto target_mask = state.cx.find(P::CB_TARGET_MASK);
        if (target_mask == state.cx.end()) return false;
        const auto shader_mask = state.cx.find(P::CB_SHADER_MASK);
        const uint32_t exported = shader_mask == state.cx.end() ? UINT32_MAX : shader_mask->second;
        if ((target_mask->second & exported) != 0) return false;
    }

    const auto control = state.cx.find(P::DB_SHADER_CONTROL);
    if (control == state.cx.end() || (control->second & ~kFieldsWithoutEffect) != 0) return false;

    // Alpha to coverage takes the exported alpha, so it narrows a depth write too.
    const auto alpha = state.cx.find(P::DB_ALPHA_TO_MASK);
    return alpha == state.cx.end() || (alpha->second & kAlphaToMaskEnable) == 0 ||
           (control->second & kAlphaToMaskDisable) != 0;
}

void report_unused_pixel_shader(uint64_t pixel_shader, uint64_t vertex_shader,
                                uint32_t db_shader_control) {
    // Runs on every such draw, so the common case is one relaxed load and no lock.
    static std::array<std::atomic<uint64_t>, 64> last_seen{};
    static std::atomic<uint32_t> lines{0};
    auto& slot = last_seen.at((pixel_shader >> 8u) % last_seen.size());
    if (slot.load(std::memory_order_relaxed) == pixel_shader) return;
    if (slot.exchange(pixel_shader, std::memory_order_relaxed) == pixel_shader) return;
    if (lines.load(std::memory_order_relaxed) >= 32 ||
        lines.fetch_add(1, std::memory_order_relaxed) >= 32)
        return;
    std::fprintf(stderr,
                 "[unused-ps] ps=0x%" PRIx64 " es=0x%" PRIx64 " db-shader-control=0x%x: the draw "
                 "writes no colour and the shader can change nothing else, so it is not run\n",
                 pixel_shader, vertex_shader, db_shader_control);
}

NullPixelShader null_pixel_shader() {
    return {uint64_t(uintptr_t(kNullProgram)), uint32_t(std::size(kNullProgram))};
}
} // namespace prosper::gpu
