#include "gpu/recompiler/rdna2_native_parameter_base.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace prosper::gpu {
struct NativeParameterBasePlan {
    std::vector<Rdna2Inst> loads;   // the moves of the parameter word into M0, in pc order
    std::vector<Rdna2Inst> original;
};

std::optional<uint32_t> pixel_parameter_sgpr(const PixelParameterLaunch& launch) {
    if (!launch.canonical() || !launch.available) return {};
    namespace P = prosper::agc::Pm4;
    const uint32_t count = ((launch.value >> P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_SHIFT) &
                            P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_MASK) |
                           (((launch.value >> P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_MSB_SHIFT) &
                             P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_MSB_MASK)
                            << 5u);
    // AMD RDNA2 ISA 70648 section 3.12.2: 0..32 user words, then the automatic PS word.
    // Later optional system words do not change this first system word's location.
    return count <= 32 ? std::optional<uint32_t>{count} : std::nullopt;
}

namespace {
bool native_fragment(const SpirvCompute& b) {
    return b.is_fragment && !b.is_compute && !b.is_vertex && !b.ngg_workgroup_shell &&
           !b.ngg_one_lane && b.guest_stage == GuestShaderStage::Fragment &&
           b.physical_domain == PhysicalExecutionDomain::Invocation;
}

bool overlaps(int base, uint32_t width, int word) {
    return width && base <= word && word - base < static_cast<int>(width);
}

uint32_t scalar_source_width(const Rdna2Inst& in, uint32_t source) {
    // ALU widths exclude memory operands. Use the legacy SMEM facts and the decoded
    // address/descriptor spans also charged by the existing descriptor-lifetime proof.
    // The wider MIMG/FLAT spans are conservative; no ADR 0038 step 8a facts are consumed.
    switch (in.fmt) {
        case Rdna2Format::SMEM: return rdna2_instruction_effects(in).ssrc_dwords[source];
        case Rdna2Format::MUBUF:
        case Rdna2Format::MTBUF: return source == 1 ? 4u : source == 2 ? 1u : 0u;
        case Rdna2Format::MIMG: return source == 1 ? 8u : source == 2 ? 4u : 0u;
        case Rdna2Format::FLAT: return source == 1 ? 2u : 0u;
        default: {
            const auto width = scalar_alu_source_words(in, source);
            return width == UINT32_MAX ? 0u : width;
        }
    }
}

bool reads_word(const Rdna2Inst& in, int word) {
    // ISA 70648 section 12.2: a non-null SDST supplies part of the wait threshold.
    // These SOPK forms have no explicit source operand in the decoded array.
    if (in.fmt == Rdna2Format::SOPK && in.opcode >= kSopkOpcodeWaitcntVscnt &&
        in.opcode <= kSopkOpcodeWaitcntLgkmcnt && in.dst.value == word)
        return true;
    if (overlaps(in.dst.value, scalar_implicit_destination_read_width(in), word)) return true;
    for (uint32_t k = 0; k < in.n_src; ++k) {
        const auto source = in.src[k];
        if ((source.kind == OperandKind::SGPR || source.kind == OperandKind::Special) &&
            overlaps(source.value, scalar_source_width(in, k), word))
            return true;
    }
    return false;
}

bool writes_word(const Rdna2Inst& in, int word) {
    bool found = false;
    for_each_scalar_write(in,
                          [&](int base, uint32_t width) { found |= overlaps(base, width, word); });
    return found;
}

bool parameter_load(const Rdna2Inst& in, int word) {
    return !in.synthetic_terminator && in.fmt == Rdna2Format::SOP1 &&
           in.opcode == kSop1OpcodeMovB32 && in.dst.value == 124 &&
           in.src[0].kind == OperandKind::SGPR && in.src[0].value == word;
}

bool replaces_entry_word(const Rdna2Inst& in, int word) {
    // Scalar loads overwrite their complete destination words independently of EXEC (70648
    // sections 3.3 and 7). This retires only the entry lifetime, never the load's input obligation.
    if (in.fmt == Rdna2Format::SMEM &&
        rdna2_instruction_effects(in).smem == Rdna2ScalarMemory::Load)
        return writes_word(in, word);
    // Conditional/partial scalar writes cannot establish this lifetime.
    return in.fmt == Rdna2Format::SOP1 &&
           (in.opcode == kSop1OpcodeMovB32 || in.opcode == kSop1OpcodeMovB64) &&
           overlaps(in.dst.value, in.opcode == kSop1OpcodeMovB64 ? 2u : 1u, word);
}

bool closed_control(const std::vector<Rdna2Inst>& instructions) {
    if (instructions.empty() || instructions.front().pc != 0 || !instructions.back().is_end ||
        !std::is_sorted(instructions.begin(), instructions.end(),
                        [](const auto& a, const auto& b) { return a.pc < b.pc; }))
        return false;
    std::set<uint32_t> pcs;
    for (const auto& in : instructions)
        if (in.synthetic_terminator || !in.len_dwords || !pcs.insert(in.pc).second) return false;
    for (const auto& in : instructions) {
        const auto& effects = rdna2_instruction_effects(in);
        if (effects.status == Rdna2EffectsStatus::Unknown ||
            effects.status == Rdna2EffectsStatus::Unmodeled ||
            effects.status == Rdna2EffectsStatus::Reserved ||
            effects.control >= Rdna2ControlFlow::Trap)
            return false;
        if (in.fmt != Rdna2Format::SOPP || !sopp_opcode_is_direct_branch(in.opcode)) continue;
        const int64_t target = int64_t(in.pc) + in.len_dwords + in.simm16;
        // A tail outside this original instruction inventory has no M0-use proof here.
        if (target < 0 || target > UINT32_MAX || !pcs.contains(static_cast<uint32_t>(target)))
            return false;
    }
    return true;
}

// Store/atomic SDATA is also a source encoded in dst, outside the explicit source array.
bool stores_scalar_data(const Rdna2Inst& in) {
    const auto smem = rdna2_instruction_effects(in).smem;
    return in.fmt == Rdna2Format::SMEM &&
           (smem == Rdna2ScalarMemory::Store || smem == Rdna2ScalarMemory::Atomic);
}

bool unsupported_m0_use(const Rdna2Inst& in) {
    if (reads_word(in, 124)) return true;
    if (in.fmt == Rdna2Format::VINTRP) return false;   // its caller asks for the parameter word
    // Keep numerical LDS/GDS and relative addressing outside this service. In particular,
    // untracking M0 must not turn its unknown numerical base into a default ADDTID base.
    if (in.fmt == Rdna2Format::DS || in.mubuf_lds || in.flat_lds) return true;
    if (stores_scalar_data(in)) return true;
    const auto& effects = rdna2_instruction_effects(in);
    if (effects.implicit_reads & kRdna2ImplicitM0) return true;
    // LDS_DIRECT is a dynamic operand spelling, rather than an unconditional VALU effect.
    // Unmodeled Special selectors cannot inherit interpolation-only M0 authority either.
    for (uint32_t k = 0; k < in.n_src; ++k)
        if (in.src[k].kind == OperandKind::Special && in.src[k].value >= 128 &&
            in.src[k].value != 253)
            return true;
    return false;
}
}   // namespace

namespace {
// What a register can hold at one point: the launch's parameter word, whose bits nobody here has,
// an ordinary number, or either, depending on the path.
enum Holds : uint8_t { kNothing = 0, kParameter = 1, kNumber = 2 };
struct Lifetimes {
    uint8_t m0 = kNothing, source = kNothing;   // unions of Holds
};

// A complete write on every execution. CMOV keeps the old word when SCC is clear, and an encoding
// not listed here is treated as if it might.
bool always_writes(const Rdna2Inst& in, int word) {
    if (!writes_word(in, word)) return false;
    if (replaces_entry_word(in, word)) return true;
    switch (in.fmt) {
        case Rdna2Format::SOP2: return true;
        case Rdna2Format::SOP1:
            return in.opcode != kSop1OpcodeCmovB32 && in.opcode != kSop1OpcodeCmovB64;
        case Rdna2Format::SOPK:
            return in.opcode == 0;   // s_movk_i32
        // v_readfirstlane_b32 and v_readlane_b32 ignore EXEC for their scalar result.
        case Rdna2Format::VOP1: return in.opcode == 0x02;
        case Rdna2Format::VOP3: return in.opcode == 0x360u || in.opcode == 0x182u;
        default: return false;
    }
}

// The state after `in`, or nothing when it observes the parameter word as a number or
// interpolates without it.
std::optional<Lifetimes> after(const Rdna2Inst& in, Lifetimes state, int word) {
    if (parameter_load(in, word)) {
        // One path with the parameter word and one with a number would need both lowerings.
        if (state.source != kParameter && state.source != kNumber) return {};
        state.m0 = state.source;
        return state;
    }
    if ((state.source & kParameter) && (reads_word(in, word) || stores_scalar_data(in))) return {};
    if ((state.m0 & kParameter) && unsupported_m0_use(in)) return {};
    if (in.fmt == Rdna2Format::VINTRP && (in.opcode > 2 || state.m0 != kParameter)) return {};
    const auto write = [&](uint8_t& holds, int reg) {
        if (always_writes(in, reg))
            holds = kNumber;
        else if (writes_word(in, reg))
            holds |= kNumber;
    };
    write(state.m0, 124);
    write(state.source, word);
    return state;
}
}   // namespace

std::shared_ptr<const NativeParameterBasePlan>
native_parameter_base_plan(const PixelParameterLaunch& launch,
                           const std::vector<Rdna2Inst>& instructions) {
    const auto word = pixel_parameter_sgpr(launch);
    if (!word || !closed_control(instructions)) return {};
    for (const auto& in : instructions)
        if (in.fmt == Rdna2Format::Unknown || rdna2_escapes_decoded_effects(in)) return {};
    const auto index_of = [&](int64_t pc) {
        return static_cast<size_t>(
            std::lower_bound(instructions.begin(), instructions.end(), pc,
                             [](const auto& in, int64_t at) { return int64_t(in.pc) < at; }) -
            instructions.begin());
    };
    std::vector<Lifetimes> before(instructions.size());
    // Hardware leaves M0 undefined at entry, so it is not the parameter word until it is loaded.
    before.front() = {kNumber, kParameter};
    std::vector<size_t> work{0};
    while (!work.empty()) {
        const size_t i = work.back();
        work.pop_back();
        const auto& in = instructions[i];
        const auto out = after(in, before[i], static_cast<int>(*word));
        if (!out) return {};
        const auto flow = [&](size_t next) {
            if (next >= instructions.size()) return;
            Lifetimes merged = before[next];
            merged.m0 |= out->m0;
            merged.source |= out->source;
            if (merged.m0 == before[next].m0 && merged.source == before[next].source) return;
            before[next] = merged;
            work.push_back(next);
        };
        if (in.is_end) continue;
        const bool branch = in.fmt == Rdna2Format::SOPP && sopp_opcode_is_direct_branch(in.opcode);
        if (branch) flow(index_of(int64_t(in.pc) + in.len_dwords + in.simm16));
        if (!branch || in.opcode != kSoppOpcodeBranch) flow(i + 1);
    }
    // Every state only grew, so the last visit of each instruction judged its final state.
    NativeParameterBasePlan plan{{}, instructions};
    bool interpolation = false;
    for (size_t i = 0; i < instructions.size(); ++i) {
        const auto& in = instructions[i];
        if (before[i].m0 == kNothing) {
            // Unreachable here, yet a region may still emit it.
            if (parameter_load(in, static_cast<int>(*word)) || in.fmt == Rdna2Format::VINTRP)
                return {};
            continue;
        }
        if (parameter_load(in, static_cast<int>(*word)) && before[i].source == kParameter)
            plan.loads.push_back(in);
        interpolation = interpolation || in.fmt == Rdna2Format::VINTRP;
    }
    if (plan.loads.empty() || !interpolation) return {};
    return std::make_shared<const NativeParameterBasePlan>(std::move(plan));
}

bool native_parameter_base_load(const NativeParameterBasePlan& plan, const Rdna2Inst& in) {
    return !in.synthetic_terminator &&
           std::find(plan.loads.begin(), plan.loads.end(), in) != plan.loads.end();
}

bool native_parameter_base_region(const NativeParameterBasePlan& plan,
                                  const std::vector<Rdna2Inst>& region) {
    if (!std::is_sorted(region.begin(), region.end(),
                        [](const auto& a, const auto& b) { return a.pc < b.pc; }))
        return false;
    for (const auto& in : region) {
        if (in.synthetic_terminator && in.is_end && in.fmt == Rdna2Format::SOPP && in.opcode == 1)
            continue;
        const auto original =
            std::lower_bound(plan.original.begin(), plan.original.end(), in.pc,
                             [](const auto& candidate, uint32_t pc) { return candidate.pc < pc; });
        if (original == plan.original.end() || in != *original) return false;
    }
    return true;
}

bool native_parameter_base_region(SpirvCompute& b, const std::vector<Rdna2Inst>& region) {
    if (!b.native_parameter_base) return true;
    if (native_fragment(b) && native_parameter_base_region(*b.native_parameter_base, region))
        return true;
    log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                             "native-parameter-base context differs from original program");
    return false;
}

bool emit_native_parameter_base_load(SpirvCompute& b, RegState& rs, const Rdna2Inst& in) {
    if (!b.native_parameter_base || !native_fragment(b) ||
        !native_parameter_base_load(*b.native_parameter_base, in))
        return false;
    // AMD 70648 sections 3.12.2 and 10.4.2: the automatic word selects the wave's parameter
    // block and primitive. The existing native VINTRP Input is that per-primitive service.
    // No numerical observer reaches this load's value in the admitted program (the plan's flow
    // analysis); never publish SGPR/M0 bits.
    rs.sreg.erase(124);
    rs.sreg_srt.erase(124);
    rs.sreg_entry_m0.erase(124);
    return true;
}
}   // namespace prosper::gpu
