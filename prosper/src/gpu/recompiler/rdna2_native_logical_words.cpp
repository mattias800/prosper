#include "gpu/recompiler/rdna2_native_logical_words.hpp"
#include "gpu/recompiler/rdna2_native_copy_domain.hpp"
#include "gpu/recompiler/rdna2_native_entry_exec_words.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_native_launch.hpp"
#include "gpu/recompiler/rdna2_parked_mask_reloads.hpp"
#include "gpu/recompiler/rdna2_whole_lane_vgprs.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include <bitset>
#include <deque>
#include <map>
#include <optional>

namespace prosper::gpu {

// VOPC e64 can compare a complete 64-bit scalar mask as integer data. Generated Wave64 code
// uses `v_cmp_gt_u64 vcc,vcc,0` to broadcast (old VCC != 0) back into every active VCC lane.
// The per-invocation mask representation has no 64-bit scalar payload, but the comparison is
// exactly one guest-wave ANY vote. Keep the admission deliberately narrow: unsigned B64,
// architectural VCC destination, one proven mask source, literal zero, and predicates whose
// result is either ANY or !ANY. Other B64 arithmetic comparisons remain fail-visible.
namespace {
bool reads_exec(const Operand& operand) {
    return operand.kind == OperandKind::Special && operand.value == 126;
}
}   // namespace

int vopc_mask_zero_compare_source(const Rdna2Inst& in) {
    if (in.fmt != Rdna2Format::VOPC || vopc_is_cmpx(in.opcode) ||
        in.dst.kind != OperandKind::SGPR || in.dst.value != 106 || in.src_abs[0] || in.src_abs[1] ||
        in.src_neg[0] || in.src_neg[1])
        return -1;
    auto zero = [](const Operand& operand) {
        return operand.kind == OperandKind::InlineInt && operand.value == 0;
    };
    auto possible_mask = [](const Operand& operand) {
        return operand.kind == OperandKind::SGPR || operand.kind == OperandKind::Special;
    };
    const bool mask_first =
        in.opcode == 0xe2 || in.opcode == 0xe3 || in.opcode == 0xe4 || in.opcode == 0xe5;
    const bool mask_second =
        in.opcode == 0xe1 || in.opcode == 0xe2 || in.opcode == 0xe5 || in.opcode == 0xe6;
    if (mask_first && possible_mask(in.src[0]) && zero(in.src[1])) return in.src[0].value;
    if (mask_second && zero(in.src[0]) && possible_mask(in.src[1])) return in.src[1].value;
    // Whether every lane that runs is in the mask: how a program asks that its lanes agree.
    if (in.opcode != 0xe2 && in.opcode != 0xe5) return -1;
    if (possible_mask(in.src[0]) && reads_exec(in.src[1]) && !reads_exec(in.src[0]))
        return in.src[0].value;
    if (possible_mask(in.src[1]) && reads_exec(in.src[0]) && !reads_exec(in.src[1]))
        return in.src[1].value;
    return -1;
}

uint32_t vopc_mask_zero_compare_lanes(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in,
                                      uint32_t mask) {
    if (!reads_exec(in.src[0]) && !reads_exec(in.src[1])) return mask;
    return b.bsel(rs.exec, b.logical_not(mask), mask);
}
namespace {

bool ordinary_pair(const Operand& source) {
    return (source.kind == OperandKind::SGPR && source.value >= 0 && source.value <= 104) ||
           (source.kind == OperandKind::Special && (source.value == 106 || source.value == 107));
}

bool marked_source(const RegState& rs, const Operand& source) {
    if (!ordinary_pair(source)) return false;
    for (int word : {source.value, source.value + 1})
        if (rs.sreg_merge_placeholder.contains(word) || rs.sreg_memory_pattern.contains(word) ||
            rs.unavailable_saved_mask_words.contains(word))
            return true;
    return false;
}

std::array<uint32_t, 2> source_words(SpirvCompute& b, const RegState& rs, const Rdna2Inst& in,
                                     const Operand& source) {
    if (source.kind == OperandKind::InlineInt)
        return {b.uconst(static_cast<uint32_t>(source.value)),
                b.uconst(source.value < 0 ? UINT32_MAX : 0u)};
    if (source.kind == OperandKind::Literal && in.has_literal)
        return {b.uconst(in.literal), b.uconst(0)};
    if (!ordinary_pair(source)) return {};
    std::array<uint32_t, 2> result{};
    for (int half = 0; half < 2; ++half) {
        const int word = source.value + half;
        // A word that came from memory is exact as DATA; the result keeps that mark.
        if (rs.sreg_merge_placeholder.contains(word) ||
            rs.unavailable_saved_mask_words.contains(word) || sreg_word_may_be_fabricated(rs, word))
            return {};
        const auto current = rs.sreg.find(word);
        if (current != rs.sreg.end())
            result[half] = current->second;
        else {
            // A mask write ends the launch-input lifetime. Do not resurrect an older input if
            // an incomplete current mask happens to coexist with an entry map spelling.
            if (rs.sreg_bool.contains(source.value) ||
                ((source.value == 106 || source.value == 107) && rs.vcc))
                return {};
            const auto input = rs.sreg_input.find(word);
            if (input == rs.sreg_input.end()) return {};
            result[half] = input->second;
        }
    }
    return result;
}

uint32_t logical_word(SpirvCompute& b, uint32_t opcode, uint32_t a, uint32_t c) {
    const auto complement = [&](uint32_t value) {
        return b.ibin(Op_BitwiseXor, value, b.uconst(UINT32_MAX));
    };
    switch (opcode) {
        case 0x0f: return b.ibin(Op_BitwiseAnd, a, c);
        case 0x11: return b.ibin(Op_BitwiseOr, a, c);
        case 0x13: return b.ibin(Op_BitwiseXor, a, c);
        case 0x15: return b.ibin(Op_BitwiseAnd, a, complement(c));
        case 0x17: return b.ibin(Op_BitwiseOr, a, complement(c));
        case 0x19: return complement(b.ibin(Op_BitwiseAnd, a, c));
        case 0x1b: return complement(b.ibin(Op_BitwiseOr, a, c));
        case 0x1d: return complement(b.ibin(Op_BitwiseXor, a, c));
        default: return 0;
    }
}
}   // namespace

void seed_native_logical_entry_domains(const RegState& initial,
                                       const std::set<int>& direct_descriptor_sregs,
                                       std::set<int>& masks, std::set<int>& scalar_words) {
    for (const auto& mask : initial.sreg_bool)
        if (!initial.sreg_bool_b32.contains(mask.first) && mask.first <= 105)
            masks.insert(mask.first);
    if (initial.vcc) masks.insert(106);
    for (const auto& value : initial.sreg)
        if (value.first <= 124) scalar_words.insert(value.first);
    for (const auto& value : initial.sreg_input)
        if (value.first <= 124) scalar_words.insert(value.first);
    // Direct descriptors intentionally live outside RegState's ordinary scalar map, but their
    // entry words are real scalar data until shader code overwrites them. Seed the MUST facts
    // from the same resource-table ranges used by the emitter's direct-descriptor fallback.
    for (int reg : direct_descriptor_sregs)
        if (reg <= 124) scalar_words.insert(reg);
}

bool native_logical_data_word(const RegState& rs, int word, uint32_t& value) {
    // Ordinary DATA retains its existing MAY marks; only a missing physical mask word is a
    // transactional gap here. Native logical result authority checks those marks separately.
    if (rs.unavailable_saved_mask_words.contains(word)) return false;
    const auto current = rs.sreg.find(word);
    if (current != rs.sreg.end()) {
        value = current->second;
        return true;
    }
    // A current mask cannot resurrect a scalar launch spelling from an older generation.
    if (rs.sreg_bool.contains(word) || rs.sreg_bool.contains(word - 1) ||
        ((word == 106 || word == 107) && rs.vcc))
        return false;
    const auto input = rs.sreg_input.find(word);
    if (input == rs.sreg_input.end()) return false;
    value = input->second;
    return true;
}

bool fragment_logical_wants_words(const SpirvCompute& b, const Rdna2Inst& in) {
    return b.is_fragment && !b.is_fragment_packet() && uses_native_saved_mask_words(b) &&
           in.fmt == Rdna2Format::SOP2 && in.opcode >= kSop2OpcodeAndB64 && in.opcode <= 0x1d &&
           (in.opcode & 1u) && in.dst.kind == OperandKind::SGPR && in.dst.value <= 104 &&
           b.saved_mask_word_roots.contains(in.dst.value);
}
bool is_native_b64_logical(const SpirvCompute& b, const Rdna2Inst& in) {
    return b.is_compute && !b.is_fragment_packet() && b.wave_size == 64 &&
           b.native_subgroup_size == 64 && in.fmt == Rdna2Format::SOP2 && in.opcode >= 0x0f &&
           in.opcode <= 0x1d && (in.opcode & 1u) && in.dst.value >= 0 && in.dst.value <= 107;
}

void initialize_native_logical_uniform_entry_proof(SpirvCompute& b,
                                                   const std::vector<Rdna2Inst>& original,
                                                   const RegState* initial) {
    if (!native_compute_has_complete_entry(b) || !b.native_logical_uniform_launch ||
        b.ngg_workgroup_shell || !b.is_compute || b.native_subgroup_size != 64 || b.wave_size != 64)
        return;
    uint32_t reentry = UINT32_MAX;
    std::set<uint32_t> pcs;
    for (const auto& in : original) pcs.insert(in.pc);
    for (const auto& in : original) {
        if (in.fmt == Rdna2Format::Unknown || rdna2_escapes_decoded_effects(in)) return;
        if (in.fmt != Rdna2Format::SOPP ||
            !(in.opcode == 0x02 || (in.opcode >= 0x04 && in.opcode <= 0x09)))
            continue;
        const int64_t target = static_cast<int64_t>(in.pc) + in.len_dwords + in.simm16;
        if (target < 0 || target > UINT32_MAX || !pcs.contains(static_cast<uint32_t>(target)))
            return;
        if (target <= in.pc) reentry = std::min(reentry, static_cast<uint32_t>(target));
    }
    bool genuine_mov_entry = b.local_count == 64 && initial && !initial->exec_narrowed;
    bool scc_written = false;
    for (const auto& in : original) {
        if (in.pc >= reentry || in.is_end || in.fmt == Rdna2Format::EXP ||
            (rdna2_instruction_may_change_exec(in) && !exec_write_sets_full_mask(in)))
            break;
        if (in.fmt == Rdna2Format::SOPP) {
            if (in.opcode == 0x04 || in.opcode == 0x05) {
                if (!branch_is_workgroup_uniform(original, in.pc, UniformBranchCondition::Scc))
                    break;
            } else if (in.opcode == 0x06 || in.opcode == 0x07) {
                if (!branch_is_workgroup_uniform(original, in.pc, UniformBranchCondition::Vcc))
                    break;
            } else if (in.opcode != 0x00 && in.opcode != 0x02 && in.opcode != 0x0a &&
                       in.opcode != 0x0c && in.opcode != 0x20 && in.opcode != 0x21 &&
                       in.opcode != 0x22 && in.opcode != 0x23)
                break;
        }
        if (in.fmt == Rdna2Format::SOPK && in.opcode == kSopkOpcodeSetregB32) break;
        genuine_mov_entry &= native_uniform_mov_entry_sources(initial, in, scc_written);
        scc_written |= scalar_instruction_writes_scc(in);
        // Every preceding host case/selection is reached by either the entire launch workgroup
        // or none of it: each guest branch condition is proved launch-uniform by the shared
        // closed provenance walk. No initial partial/outer gate, reentry or EXEC mutation can
        // enter this prefix. This is not an SCC-spelling or subgroup-width assumption.
        if (is_native_b64_logical(b, in)) b.native_logical_uniform_entry_pcs.insert(in.pc);
        // Only canonical current EXEC is admitted here. Unlike the old Special-destination
        // bypass, this conditional producer requires genuine launch DATA for every preceding
        // scalar read, in addition to the original scalar-uniform control proof above.
        if (genuine_mov_entry && in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB64 &&
            in.src[0].kind == OperandKind::Special && in.src[0].value == 126 &&
            in.dst.kind == OperandKind::SGPR &&
            ((in.dst.value >= 0 && in.dst.value <= 104) || in.dst.value == 106 ||
             in.dst.value == 126))
            b.native_uniform_exec_mov_pcs.insert(in.pc);
    }
}

bool native_logical_producer_has_full_participation(const SpirvCompute& b, const Rdna2Inst& in) {
    if (!saved_mask_physical_launch_matches_original(b)) return false;
    if (saved_mask_producer_has_full_participation(b, in)) return true;
    if (!b.native_logical_uniform_entry_pcs.contains(in.pc) ||
        in.pc >= b.saved_mask_original_words.size())
        return false;
    auto original = rdna2_decode_one(b.saved_mask_original_words.data() + in.pc,
                                     b.saved_mask_original_words.size() - in.pc);
    original.pc = in.pc;
    return !in.synthetic_terminator && in == original;
}

bool native_logical_data_demanded(const SpirvCompute& b, const Rdna2Inst& in) {
    if (!b.native_logical_data_demand_pcs.contains(in.pc) ||
        in.pc >= b.saved_mask_original_words.size())
        return false;
    // In the #5175 retry, DATA read only by mask-half spills is not demanded from a producer that
    // cannot ballot it: those spills store the pair's Bool, and each proven reload publishes its
    // own word. A participating producer keeps supplying the words it always did.
    if (!b.native_logical_data_beyond_mask_spill_pcs.contains(in.pc) &&
        !native_logical_producer_has_full_participation(b, in)) {
        if (b.spilled_mask_bool_halves) return false;
        b.bool_halves_differ = true;
    }
    auto original = rdna2_decode_one(b.saved_mask_original_words.data() + in.pc,
                                     b.saved_mask_original_words.size() - in.pc);
    original.pc = in.pc;
    return !in.synthetic_terminator && in == original;
}

bool native_vcc_copy_entry_masks_match(const SpirvCompute& b, const RegState* initial) {
    return native_vcc_copy_execution_domain_matches(b) &&
           b.native_vcc_copy_entry_masks == copy_entry_masks(initial) &&
           b.native_vcc_copy_entry_b32_masks ==
               (initial ? initial->sreg_bool_b32 : std::unordered_set<int>{});
}

bool native_vcc_copy_execution_domain_matches(const SpirvCompute& b) {
    return b.native_vcc_copy_entry_domain == copy_entry_domain(b);
}

bool native_vcc_copy_is_bool_only(const SpirvCompute& b, const Rdna2Inst& in) {
    const bool proved_copy =
        (native_vcc_copy(b, in) && b.native_bool_only_vcc_copy_pcs.contains(in.pc)) ||
        (fragment_vcc_copy(b, in) && b.fragment_bool_only_vcc_copy_pcs.contains(in.pc)) ||
        (ngg_vcc_copy(b, in) && b.ngg_bool_only_vcc_copy_pcs.contains(in.pc));
    if (!proved_copy || b.native_vcc_copy_entry_domain != copy_entry_domain(b) ||
        in.pc >= b.saved_mask_original_words.size())
        return false;
    auto original = rdna2_decode_one(b.saved_mask_original_words.data() + in.pc,
                                     b.saved_mask_original_words.size() - in.pc);
    original.pc = in.pc;
    return !in.synthetic_terminator && in == original;
}

bool fragment_saved_mask_is_bool_only(const SpirvCompute& b, const Rdna2Inst& in, int root) {
    if (!fragment_copy_domain(b) || root < 0 || root > 104 ||
        !b.fragment_bool_only_saved_mask_pcs.contains(in.pc) ||
        !native_vcc_copy_execution_domain_matches(b) ||
        in.pc >= b.saved_mask_original_words.size() || !scalar_write_is_b64_mask(in, root))
        return false;
    auto original = rdna2_decode_one(b.saved_mask_original_words.data() + in.pc,
                                     b.saved_mask_original_words.size() - in.pc);
    original.pc = in.pc;
    return !in.synthetic_terminator && in == original;
}

std::array<uint32_t, 2> native_logical_result_words(SpirvCompute& b, const RegState& rs,
                                                    const Rdna2Inst& in, uint32_t result_mask) {
    const bool compute = is_native_b64_logical(b, in);
    if (!compute && !fragment_logical_wants_words(b, in)) return {};
    // Read both complete current operands before any destination expires an overlapping source.
    // CONFIDENCE: HIGH -- AMD 70648 section12.1 defines B64 logic on all64 source bits. Retained
    // DATA therefore needs no rendezvous with departed lanes, even in a partial host region.
    const auto a = source_words(b, rs, in, in.src[0]);
    const auto c = source_words(b, rs, in, in.src[1]);
    if (a[0] && a[1] && c[0] && c[1])
        return {logical_word(b, in.opcode, a[0], c[0]), logical_word(b, in.opcode, a[1], c[1])};
    if (!compute) return {};   // retain_saved_mask_words decides about a ballot
    // A Bool-only result is not scalar DATA. The sole ballot fallback requires the original
    // complete producer's participation proof; width, wave_ok and a register number are not it.
    if (!native_logical_data_demanded(b, in) ||
        !native_logical_producer_has_full_participation(b, in) || marked_source(rs, in.src[0]) ||
        marked_source(rs, in.src[1]))
        return {};
    return {b.native_wave_ballot_half(result_mask, 0), b.native_wave_ballot_half(result_mask, 1)};
}

void record_native_logical_word_gaps(const SpirvCompute& b, RegState& rs, const Rdna2Inst& in) {
    if (!is_native_b64_logical(b, in)) return;
    for (int word : {in.dst.value, in.dst.value + 1})
        if (!rs.sreg.contains(word) || sreg_word_may_be_fabricated(rs, word))
            rs.unavailable_saved_mask_words.insert(word);
}
}   // namespace prosper::gpu
