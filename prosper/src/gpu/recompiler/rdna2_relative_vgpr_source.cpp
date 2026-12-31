// AMD ISA 70648 section 3.6.1: an out-of-range vector source reads current VGPR0.
#include "gpu/recompiler/rdna2_relative_vgpr_source.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_relative_index_values.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"
#include "gpu/recompiler/ir/ops/vector_relative.hpp"
#include <cstdint>
#include <optional>
#include <set>
#include <algorithm>
#include <bit>
#include <vector>

namespace prosper::gpu {
int allocated_vgpr_max(const std::vector<Rdna2Inst>& instructions, uint32_t allocation) {
    return allocation ? static_cast<int>(allocation - 1) : shader_max_vgpr(instructions);
}

void add_allocated_vgprs(std::set<int>& registers, uint32_t allocation) {
    for (uint32_t reg = 0; reg < allocation; ++reg) registers.insert(static_cast<int>(reg));
}
void add_allocated_relative_write(const Rdna2Inst& in, uint32_t allocation, std::set<int>& writes,
                                  std::set<int>& reads) {
    if (!allocation || in.fmt != Rdna2Format::VOP1 || in.opcode != kVop1OpcodeMovreldB32) return;
    for (int reg = in.dst.value; reg < static_cast<int>(allocation); ++reg) {
        writes.insert(reg);
        reads.insert(reg); // Every unselected destination keeps its current value.
    }
}

bool allocated_vgpr_inventory_fits(const std::vector<Rdna2Inst>& instructions,
                                   uint32_t allocation) {
    if (!allocation) return true;
    const auto fits = [allocation](int first, uint32_t count) {
        return !count || (first >= 0 && uint64_t(first) + count <= allocation);
    };
    for (const auto& in : instructions) {
        if (in.is_end) break;
        const bool relative_write =
            in.fmt == Rdna2Format::VOP1 && in.opcode == kVop1OpcodeMovreldB32;
        // VDST/SRC0 are unsigned selector bases, not ordinary physical operands. An
        // out-of-bank destination is a NOP; an out-of-bank source selects current VGPR0.
        if (relative_write && in.dst.value >= static_cast<int>(allocation)) continue;
        const bool relative_read = in.fmt == Rdna2Format::VOP1 && in.opcode == 0x43;
        if (!relative_write && !fits(in.dst.value, rdna2_vgpr_destination_span(in))) return false;
        for (uint32_t source = 0; source < in.n_src; ++source) {
            if (in.src[source].kind != OperandKind::VGPR || (relative_read && source == 0))
                continue;
            uint32_t span = vector_provenance_source_span(in, source);
            // Known VALU entries explicitly distinguish unused encoded fields from reads.
            if (rdna2_instruction_effects(in).describes_sources())
                span = rdna2_valu_vgpr_source_span(in, source);
            if (in.fmt == Rdna2Format::MIMG && source == 0) {
                // A store and a store at a mip take the address of the load of that shape, and so do
                // the atomics (0x0f swap to 0x1c dec), which read their data even without a result.
                Rdna2Inst load = in;
                if (in.opcode == 0x08u || in.opcode == 0x09u) load.opcode -= 0x08u;
                if (in.opcode >= 0x0fu && in.opcode <= 0x1cu) {
                    load.opcode = 0u;
                    if (!fits(in.dst.value, static_cast<uint32_t>(std::popcount(in.mimg_dmask))))
                        return false;
                }
                // Of a load's 16-bit coordinates a register holds two.
                const bool packed = in.mimg_a16 && load.opcode <= 0x01u && !in.mimg_nsa;
                if (packed) load.mimg_a16 = false;
                uint32_t addresses = rdna2_mimg_read_address_count(load);
                if (packed) addresses = (addresses + 1u) / 2u;
                // An unmodelled image-address shape cannot authenticate a complete bank.
                if (!addresses) return false;
                for (uint32_t i = 0; i < addresses; ++i)
                    if (!fits(rdna2_mimg_address_vgpr(in, i), 1)) return false;
            } else if (!fits(in.src[source].value, span))
                return false;
        }
    }
    return true;
}

bool allocated_relative_write_needs_dispatcher(const std::vector<Rdna2Inst>& instructions) {
    // Real guest barriers must first pass through the ordinary phase planner. Its zero-length
    // emitter markers are already synchronized and may enter a per-phase dispatcher.
    if (std::any_of(instructions.begin(), instructions.end(), [](const auto& in) {
            return in.fmt == Rdna2Format::SOPP && in.opcode == 0x0a && in.len_dwords;
        }))
        return false;
    return std::any_of(instructions.begin(), instructions.end(), [](const auto& in) {
        return in.fmt == Rdna2Format::VOP1 && in.opcode == kVop1OpcodeMovreldB32;
    });
}

// RSRC1.VGPRS, AMDGPU ABI, every stage: four VGPRs per Wave64 block, eight per Wave32.
static uint32_t rsrc1_vgprs(uint32_t rsrc1, uint32_t wave_size) {
    return ((rsrc1 & 63u) + 1u) * (wave_size == 64 ? 4u : 8u);
}

bool compute_vgpr_allocation_is_canonical(uint32_t words, uint32_t rsrc1, uint32_t wave_size) {
    if (!words) return true;
    if (rsrc1 == UINT32_MAX || (wave_size != 32 && wave_size != 64) || words > 256) return false;
    return words == rsrc1_vgprs(rsrc1, wave_size);
}

uint32_t compute_relative_allocation(const std::vector<Rdna2Inst>& instructions, uint32_t rsrc1,
                                     uint32_t wave_size) {
    const bool relative = std::any_of(instructions.begin(), instructions.end(), [](const auto& in) {
        return in.fmt == Rdna2Format::VOP1 &&
               (in.opcode == kVop1OpcodeMovrelsB32 || in.opcode == kVop1OpcodeMovreldB32);
    });
    // 0: the submission never wrote the register. The all-ones value and the default: not recorded.
    if (!relative || !rsrc1 || rsrc1 == UINT32_MAX || rsrc1 == kDefaultComputePgmRsrc1 ||
        (wave_size != 32 && wave_size != 64))
        return 0;
    const uint32_t words = rsrc1_vgprs(rsrc1, wave_size);
    return words <= 256 && allocated_vgpr_inventory_fits(instructions, words) ? words : 0;
}

uint32_t fragment_relative_read_allocation(const std::vector<Rdna2Inst>& instructions,
                                           const FragmentLaunchRsrc1& launch, uint32_t wave_size,
                                           const char** unbounded) {
    const auto uses = [&](uint32_t opcode) {
        return std::any_of(instructions.begin(), instructions.end(), [&](const auto& in) {
            return in.fmt == Rdna2Format::VOP1 && in.opcode == opcode;
        });
    };
    if (!uses(kVop1OpcodeMovrelsB32)) return 0;
    const uint32_t words = launch.available ? rsrc1_vgprs(launch.value, wave_size) : 0;
    const char* why = !words        ? "launch-word-unknown"
                      : words > 256 ? "allocation-over-256"
                      // It needs the dispatcher to carry the whole bank; pixel programs have none.
                      : uses(kVop1OpcodeMovreldB32) ? "relative-write"
                      : !allocated_vgpr_inventory_fits(instructions, words)
                          ? "register-past-allocation"
                          : nullptr;
    if (unbounded) *unbounded = why;
    return why ? 0 : words;
}

std::optional<std::set<int>> relative_vgpr_sources(const SpirvCompute& b, const RegState& rs,
                                                   const Rdna2Inst& in) {
    if (in.fmt != Rdna2Format::VOP1 || in.opcode != 0x43 || in.src[0].kind != OperandKind::VGPR ||
        in.src[0].value < 0 || in.src[0].value > 255)
        return std::nullopt;
    const auto m0 = rs.sreg.find(124);
    if (m0 == rs.sreg.end()) return std::nullopt;
    std::set<int> result;
    if (const auto known = b.relative_indices.find(in.pc); known != b.relative_indices.end()) {
        for (uint32_t offset = known->second.first; offset <= known->second.last; ++offset)
            result.insert(in.src[0].value + static_cast<int>(offset));
        return result;
    }
    const auto offsets = relative_index_values(b, rs, m0->second, rs.exec);
    const uint32_t limit = b.allocated_vgprs;
    if (offsets && !offsets->empty()) {
        for (uint32_t offset : *offsets) {
            const uint64_t reg = uint64_t(in.src[0].value) + offset;
            if (limit)
                result.insert(reg < limit ? static_cast<int>(reg) : 0);
            else if (reg <= 255)
                result.insert(static_cast<int>(reg));
            else
                return std::nullopt;
        }
    } else if (limit) {
        result.insert(0);   // Every index beyond the allocation selects this genuine source.
        for (uint32_t r = static_cast<uint32_t>(in.src[0].value); r < limit; ++r)
            result.insert(static_cast<int>(r));
    } else
        return std::nullopt;
    return result;
}

bool lower_allocated_movrels(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, uint32_t& result,
                             bool& ok) {
    const uint32_t limit = b.allocated_vgprs;
    if (!limit) return false;
    const auto m0 = rs.sreg.find(124);
    if (m0 == rs.sreg.end()) return false;
    const auto sources = relative_vgpr_sources(b, rs, in);
    if (!sources) {
        ok = false;
        return true;
    }
    // Strict attempts retain the ordinary reader's storage-domain checks too. WRITELANE
    // erases per-lane DATA even when old source marks still describe the earlier clean value.
    for (int reg : *sources) {
        (void)operand_bits(b, rs, in, {OperandKind::VGPR, reg}, &ok);
        if (!ok) return true;
    }
    const auto zero = rs.vreg.find(0);
    const uint32_t fallback = zero != rs.vreg.end() && zero->second ? zero->second : b.uconst(0);
    std::vector<ir::RelativeWord> words;
    const uint32_t base = static_cast<uint32_t>(in.src[0].value);
    for (const auto& [reg, value] : rs.vreg) {
        if (!value || reg < static_cast<int>(base) || reg >= static_cast<int>(limit)) continue;
        if (b.relative_indices.contains(in.pc) && !sources->contains(reg)) continue;
        words.push_back({uint32_t(reg) - base, value});
    }
    const uint32_t selected = ir::emit_movrels_b32(b, m0->second, words);
    result = base >= limit ? fallback
                           : b.sel(b.ucmp(Op_ULessThan, m0->second, b.uconst(limit - base)),
                                   selected, fallback);
    return true;
}
}   // namespace prosper::gpu
