// Whole-CFG use queries mechanically split from rdna2_emit_cfg.cpp.
#include "gpu/recompiler/instructions_in.hpp"
#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"
#include "gpu/recompiler/rdna2_cfg_branch_helpers.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
#include <vector>

namespace prosper::gpu {

// Complex CFG dispatch and the narrow loop structurizers persist B64 mask values, but not the
// separate one-word-validity state required by Wave32 aliases. Conservatively find any B32 mask
// copy that the region could create. The source set is deliberately path-insensitive: a pair made a
// mask on any path may reach a later copy on another dispatcher edge, and rejecting an impossible
// ordering is safer than silently restoring a stale Boolean.
bool has_unpersisted_b32_mask_lifetime(const std::vector<Rdna2Inst>& ins, uint32_t lo, uint32_t hi,
                                       const RegState& entry) {
    std::set<int> possible_mask_sources{106, 126};   // VCC_LO and EXEC_LO
    for (const auto& kv : entry.sreg_bool) possible_mask_sources.insert(kv.first);
    for (int reg : entry.sreg_bool_b32) possible_mask_sources.insert(reg);
    for (const auto& in : instructions_in(ins, lo, hi)) {
        if (in.is_end) continue;
        for_each_scalar_write(in, [&](int base, uint32_t) {
            if (scalar_write_is_b64_mask(in, base)) possible_mask_sources.insert(base);
        });
    }
    for (const auto& in : instructions_in(ins, lo, hi)) {
        if (in.is_end || in.fmt != Rdna2Format::SOP1) continue;
        if (in.opcode == 0x09 &&
            !(wqm_has_numeric_destination(in) && wqm_has_intrinsic_numeric_source(in)))
            return true;   // only mask-domain s_wqm_b32 requires the unpersisted width state
        if (in.opcode != 0x03 && in.opcode != 0x07) continue;
        const bool register_source =
            in.src[0].kind == OperandKind::SGPR || in.src[0].kind == OperandKind::Special;
        if ((register_source && possible_mask_sources.contains(in.src[0].value)) ||
            in.dst.value == 126)
            return true;
    }
    return false;
}

// Does [lo, hi) contain a `s_mov_b32 sX, m0` -- the instruction that starts an entry-M0 token
// lifetime (#3133)? A STATIC property of the decoded stream, so it can be asked before any block is
// emitted, which is what the loop emitters need: their header phis are built before the body runs,
// and a loop-carried token has no value to seed one with. Returns the destination register (>= 0)
// of the first such save, or -1.
int entry_m0_save_in_range(const std::vector<Rdna2Inst>& ins, uint32_t lo, uint32_t hi) {
    for (const auto& in : instructions_in(ins, lo, hi)) {
        if (in.fmt == Rdna2Format::SOP1 && in.opcode == 0x03 &&
            in.src[0].kind == OperandKind::Special && in.src[0].value == 124 && in.dst.value <= 105)
            return in.dst.value;
    }
    return -1;
}

bool separate_addtid_spills(const std::vector<Rdna2Inst>& ins, uint32_t wave_size) {
    std::set<uint32_t> offsets;
    for (const auto& in : ins) {
        if (in.fmt != Rdna2Format::DS) continue;
        if (in.opcode != kDsOpcodeWriteAddtidB32 && in.opcode != kDsOpcodeReadAddtidB32)
            return false;
        offsets.insert(in.literal);
    }
    uint32_t end = 0;
    for (const uint32_t offset : offsets) {
        if (offset < end) return false;
        end = offset + 4u * wave_size;
    }
    return !offsets.empty();
}

namespace {
bool is_branch(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOPP && in.opcode >= 0x02 && in.opcode <= 0x09 &&
           in.opcode != 0x03;
}
bool writes_m0(const Rdna2Inst& in) {
    bool written = false;
    for_each_scalar_write(in, [&](int base, uint32_t words) {
        written = written || (base <= 124 && 124 < base + static_cast<int>(words));
    });
    return written;
}
std::optional<uint32_t> moved_constant(const Rdna2Inst& in) {
    if (in.fmt == Rdna2Format::SOPK && in.opcode == 0x00)   // s_movk_i32
        return static_cast<uint32_t>(in.simm16);
    if (in.fmt != Rdna2Format::SOP1 || in.opcode != 0x03) return std::nullopt;   // s_mov_b32
    if (in.src[0].kind == OperandKind::InlineInt) return static_cast<uint32_t>(in.src[0].value);
    if (in.src[0].kind == OperandKind::Literal) return in.literal;
    return std::nullopt;
}
}   // namespace

std::set<uint32_t> addtid_spills_in_loops(const std::vector<Rdna2Inst>& ins) {
    std::set<uint32_t> offsets;
    for (const auto& branch : ins) {
        if (!is_branch(branch) || branch_target(branch) > branch.pc) continue;
        for (const auto& in : ins)
            if (in.pc >= branch_target(branch) && in.pc < branch.pc && in.fmt == Rdna2Format::DS &&
                in.opcode == kDsOpcodeWriteAddtidB32)
                offsets.insert(in.literal);
    }
    return offsets;
}

bool loop_surrounds(const std::vector<Rdna2Inst>& ins, uint32_t pc) {
    return std::ranges::any_of(ins, [&](const Rdna2Inst& in) {
        return is_branch(in) && in.pc >= pc && branch_target(in) < pc;
    });
}

std::optional<uint32_t> constant_m0_in(const std::vector<Rdna2Inst>& ins, uint32_t lo, uint32_t hi,
                                       std::optional<uint32_t> entry) {
    bool written = false;
    std::optional<uint32_t> value = entry;
    for (const auto& in : instructions_in(ins, lo, hi)) {
        if (!writes_m0(in)) continue;
        const auto constant = moved_constant(in);
        if (!constant || (written && constant != value)) return std::nullopt;
        value = constant;
        written = true;
    }
    return value;
}

bool copies_scalar_word(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOP1 && in.opcode == 0x03 && in.dst.kind == OperandKind::SGPR &&
           in.dst.value <= 105 && in.src[0].kind == OperandKind::SGPR && in.src[0].value <= 105;
}

}   // namespace prosper::gpu
