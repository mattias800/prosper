#include "gpu/recompiler/rdna2_native_logical_words.hpp"
#include "gpu/recompiler/rdna2_native_entry_exec_words.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_native_launch.hpp"
#include "gpu/recompiler/rdna2_parked_mask_reloads.hpp"
#include "gpu/recompiler/rdna2_whole_lane_vgprs.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_spilled_mask_halves.hpp"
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
    return -1;
}
namespace {
std::set<int> copy_entry_masks(const RegState* initial) {
    std::set<int> roots{126, 127};
    if (!initial) return roots;
    if (initial->vcc) {
        roots.insert(106);
        roots.insert(107);
    }
    for (const auto& [root, value] : initial->sreg_bool)
        if (value && root >= 0 && root < 128) roots.insert(root);
    return roots;
}

bool native_vcc_copy(const SpirvCompute& b, const Rdna2Inst& in) {
    return b.is_compute && !b.is_fragment_packet() && !b.ngg_workgroup_shell && !b.ngg_one_lane &&
           b.wave_size == 64 && b.native_subgroup_size == 64 && in.fmt == Rdna2Format::SOP1 &&
           in.opcode == kSop1OpcodeMovB64 && in.dst.kind == OperandKind::SGPR &&
           in.dst.value == 106 && in.src[0].kind == OperandKind::SGPR && in.src[0].value >= 0 &&
           in.src[0].value <= 104;
}

// CONFIDENCE: HIGH -- this fragment route preserves the same current B64 predicate.
// Its instruction-order MUST source and generation deadness do not authorize any physical
// words or a ballot after lanes left. Packet/portable and unrelated execution domains differ.
bool fragment_copy_domain(const SpirvCompute& b) {
    return b.is_fragment && !b.is_compute && !b.is_vertex && !b.ngg_workgroup_shell &&
           !b.ngg_one_lane && b.guest_stage == GuestShaderStage::Fragment &&
           b.physical_domain == PhysicalExecutionDomain::Invocation && b.wave_size == 64 &&
           !b.allow_b32_masks;
}

// CONFIDENCE: HIGH -- the native NGG shell already carries per-lane predicates. Preserving one
// current whole-mask generation is independent of physical producer participation.
// This grants no packed words, launch coverage or late ballot to the graphics shell.
bool ngg_copy_domain(const SpirvCompute& b) {
    return b.ngg_workgroup_shell && !b.ngg_one_lane && b.is_compute && !b.is_fragment &&
           !b.is_vertex && b.guest_stage == GuestShaderStage::Compute &&
           b.physical_domain == PhysicalExecutionDomain::Workgroup && b.wave_size == 64 &&
           b.native_subgroup_size == 64 && !b.allow_b32_masks;
}

bool closed_copy_domain(const SpirvCompute& b) {
    return fragment_copy_domain(b) || ngg_copy_domain(b);
}

bool ngg_vcc_copy(const SpirvCompute& b, const Rdna2Inst& in) {
    return ngg_copy_domain(b) && in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB64 &&
           in.dst.kind == OperandKind::SGPR && in.dst.value == 106 &&
           in.src[0].kind == OperandKind::SGPR && in.src[0].value >= 0 && in.src[0].value <= 104;
}

bool fragment_vcc_copy(const SpirvCompute& b, const Rdna2Inst& in) {
    return fragment_copy_domain(b) && in.fmt == Rdna2Format::SOP1 &&
           in.opcode == kSop1OpcodeMovB64 && in.dst.kind == OperandKind::SGPR &&
           in.dst.value == 106 && in.src[0].kind == OperandKind::SGPR && in.src[0].value >= 0 &&
           in.src[0].value <= 104;
}

std::array<uint32_t, 10> copy_entry_domain(const SpirvCompute& b) {
    return {static_cast<uint32_t>(b.guest_stage),
            static_cast<uint32_t>(b.physical_domain),
            b.wave_size,
            b.native_subgroup_size,
            b.is_compute,
            b.is_fragment,
            b.is_vertex,
            b.ngg_workgroup_shell,
            b.ngg_one_lane,
            b.allow_b32_masks};
}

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
    if (!ordinary_pair(source) || marked_source(rs, source)) return {};
    std::array<uint32_t, 2> result{};
    for (int half = 0; half < 2; ++half) {
        const int word = source.value + half;
        if (sreg_word_may_be_fabricated(rs, word)) return {};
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

void seed_native_logical_entry_marks(SpilledMaskHalves& marks, const RegState& initial) {
    for (const auto& [reg, source] : initial.vreg_source_marks) {
        if (source.placeholder || source.hard) {
            marks.relayed_vectors.insert(reg);
            if (!(source.placeholder && source.hard && source.arbitrary))
                marks.nonarbitrary_vectors.insert(reg);
        }
        if (source.memory) marks.memory_vectors.insert(reg);
    }
    marks.exec_known_full = initial.exec && !initial.exec_narrowed;
    marks.native_interpolation = initial.vector_native_interpolation;
    marks.relayed_words.insert(initial.sreg_merge_placeholder.begin(),
                               initial.sreg_merge_placeholder.end());
    marks.relayed_words.insert(initial.unavailable_saved_mask_words.begin(),
                               initial.unavailable_saved_mask_words.end());
    marks.memory_words.insert(initial.sreg_memory_pattern.begin(),
                              initial.sreg_memory_pattern.end());
    if (initial.scc_merge_placeholder) marks.relayed_words.insert(kRelayedScc);
}

void seed_native_logical_entry_domains(SpilledMaskHalves& marks, const RegState& initial,
                                       const std::set<int>& direct_descriptor_sregs,
                                       std::set<int>& masks, std::set<int>& scalar_words) {
    seed_native_logical_entry_marks(marks, initial);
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

namespace {
struct LogicalDataDemand {
    std::set<uint32_t> logical_data, native_copies, fragment_copies, fragment_survivors;
    // Logical results whose DATA something other than a mask-half spill reads.
    std::set<uint32_t> logical_data_beyond_mask_spills;
    // One instruction that reads the DATA of each logical in logical_data, for the refusal message.
    std::map<uint32_t, uint32_t> data_reader;
    std::set<uint32_t> fragment_saved_masks, ngg_copies;
    std::set<uint32_t> parked_masks;   // see SpirvCompute::fragment_parked_mask_pcs
    std::set<uint32_t> late_parked_masks;   // see SpirvCompute::fragment_late_parked_mask_pcs
    std::map<uint32_t, std::set<int>> kept_masks;   // see SpirvCompute::fragment_kept_mask_roots
    std::set<uint32_t> mask_compares;   // see SpirvCompute::fragment_mask_compare_pcs
    std::map<uint32_t, int> parked_reloads;   // see SpirvCompute::fragment_parked_reload_roots
};

// The program and the code its branches reach behind the first s_endpgm, where rdna2_walk stops: a
// pixel program's exit for a wave without live pixels is there. A stretch that does not decode, or
// that runs into code already listed, is left out, and a branch to it demands every word.
std::vector<Rdna2Inst> with_exits(std::span<const uint32_t> code, std::vector<Rdna2Inst> program) {
    if (program.empty() || !program.back().is_end) return program;
    std::set<uint32_t> known;
    for (const auto& in : program) known.insert(in.pc);
    for (size_t i = 0; i < program.size(); ++i) {
        const auto& branch = program[i];
        if (branch.fmt != Rdna2Format::SOPP ||
            !(branch.opcode == 0x02 || (branch.opcode >= 0x04 && branch.opcode <= 0x09)))
            continue;
        const int64_t target = int64_t{branch.pc} + branch.len_dwords + branch.simm16;
        if (target < 0 || known.contains(static_cast<uint32_t>(target))) continue;
        std::vector<Rdna2Inst> exit;
        for (auto at = static_cast<size_t>(target); at < code.size();) {
            Rdna2Inst in = rdna2_decode_one(code.data() + at, code.size() - at);
            in.pc = static_cast<uint32_t>(at);
            if (in.fmt == Rdna2Format::Unknown || !in.len_dwords || known.contains(in.pc)) break;
            exit.push_back(in);
            if (in.is_end) break;
            at += in.len_dwords;
        }
        if (exit.empty() || !exit.back().is_end) continue;
        for (const auto& in : exit) known.insert(in.pc);
        program.insert(program.end(), exit.begin(), exit.end());
    }
    return program;
}

// V_CMP_EQ_U64 and V_CMP_NE_U64, plain.
bool compares_equality_of_u64(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::VOPC && (in.opcode == 0xe2 || in.opcode == 0xe5) &&
           !in.has_sdwa && !in.has_dpp && !in.clamp && !in.omod && !in.src_abs[0] &&
           !in.src_abs[1] && !in.src_neg[0] && !in.src_neg[1];
}

LogicalDataDemand analyze_logical_data_demand(const SpirvCompute& b,
                                              const std::vector<Rdna2Inst>& instructions,
                                              const RegState* initial) {
    const std::vector<Rdna2Inst> original = with_exits(b.saved_mask_original_words, instructions);
    // Backward MAY liveness follows physical word generations. A later use after a definite
    // overwrite cannot certify an earlier Bool-only logical, and either branch/loop successor
    // can demand the current generation. The finite lattice has 128 bits per instruction, and one
    // for each of the first lanes that a pixel program parks masks in.
    constexpr size_t registers = 128, lanes = 128;
    using Words = std::bitset<registers + lanes>;
    LogicalDataDemand result;
    const size_t count = original.size();
    std::map<uint32_t, size_t> at_pc;
    for (size_t i = 0; i < count; ++i) at_pc.emplace(original[i].pc, i);
    std::vector<std::vector<size_t>> successors(count), predecessors(count);
    std::vector<Words> before(count), after(count), reads(count), kills(count);
    std::vector<bool> relays(count);
    const auto mark = [](Words& words, int base, uint32_t width) {
        for (uint32_t half = 0; half < width && half < 128; ++half) {
            const int word = base + static_cast<int>(half);
            if (word >= 0 && word < 128) words.set(word);
        }
    };
    // A CSELECT is a Bool relay only when both operands have that domain on every
    // incoming path. Mere pair width does not choose the emitter's mask-first route.
    // Seed the MUST lattice from the actual caller state, never from SGPR numbers.
    std::vector<Words> masks_before(count), masks_after(count);
    for (size_t i = 0; i < count; ++i) {
        const auto& in = original[i];
        const bool branch = in.fmt == Rdna2Format::SOPP &&
                            (in.opcode == 0x02 || (in.opcode >= 0x04 && in.opcode <= 0x09));
        if (branch) {
            const int64_t target = static_cast<int64_t>(in.pc) + in.len_dwords + in.simm16;
            if (target >= 0 && target <= UINT32_MAX &&
                at_pc.contains(static_cast<uint32_t>(target)))
                successors[i].push_back(at_pc.at(static_cast<uint32_t>(target)));
        }
        if (!in.is_end && (!branch || in.opcode != 0x02) && i + 1 < count)
            successors[i].push_back(i + 1);
        for (size_t next : successors[i]) predecessors[next].push_back(i);
    }
    std::vector<bool> reachable(count);
    std::deque<size_t> visit;
    if (count) {
        reachable[0] = true;
        visit.push_back(0);
    }
    while (!visit.empty()) {
        const size_t i = visit.front();
        visit.pop_front();
        for (size_t next : successors[i])
            if (!reachable[next]) {
                reachable[next] = true;
                visit.push_back(next);
            }
    }
    Words entry;
    entry.set(126);
    if (!closed_copy_domain(b)) entry.set(127);
    if (initial) {
        if (initial->vcc && (!closed_copy_domain(b) || !initial->sreg_bool_b32.contains(106))) {
            entry.set(106);
            if (!closed_copy_domain(b)) entry.set(107);
        }
        for (const auto& [root, value] : initial->sreg_bool)
            if (value && root >= 0 && root < 128 &&
                (!closed_copy_domain(b) || ((root <= 104 || root == 106 || root == 126) &&
                                            !initial->sreg_bool_b32.contains(root))))
                entry.set(root);
    }
    const auto mask_source = [&](const Words& masks, const Operand& source,
                                 const Rdna2Inst& owner) {
        if (source.kind == OperandKind::InlineInt) return true;
        // CONFIDENCE: HIGH -- the B64 logical emitter consumes an owned trailing literal as
        // a zero-extended constant mask. Numeric MOV/CSELECT literal routes do not create Bool.
        if (source.kind == OperandKind::Literal && owner.has_literal &&
            owner.fmt == Rdna2Format::SOP2 && owner.opcode >= 0x0f && owner.opcode <= 0x1d &&
            (owner.opcode & 1u))
            return true;
        // A closed B64 source must remain complete through every relay. A move/select
        // cannot turn an independent high word or B32 seed into a whole-mask root.
        if (closed_copy_domain(b) &&
            !((source.kind == OperandKind::SGPR && source.value >= 0 && source.value <= 104) ||
              ((source.kind == OperandKind::SGPR || source.kind == OperandKind::Special) &&
               (source.value == 106 || source.value == 126))))
            return false;
        return (source.kind == OperandKind::SGPR || source.kind == OperandKind::Special) &&
               source.value >= 0 && source.value < 128 && masks.test(source.value);
    };
    const auto saveexec = [](const Rdna2Inst& in) {
        return in.fmt == Rdna2Format::SOP1 && ((in.opcode >= kSop1OpcodeAndSaveexecB64 &&
                                                in.opcode <= kSop1OpcodeXnorSaveexecB64) ||
                                               in.opcode == kSop1OpcodeAndn1SaveexecB64 ||
                                               in.opcode == kSop1OpcodeOrn1SaveexecB64);
    };
    const ParkedMasks parked =
        fragment_copy_domain(b)
            ? parked_mask_reloads(original, successors)
            : ParkedMasks{std::vector<ParkedMaskReload>(count), std::vector<int>(count, -1)};
    const std::vector<ParkedMaskReload>& reloaded = parked.reloads;
    for (size_t i = 0; i < count; ++i)
        if (reachable[i]) masks_after[i].set(), masks_before[i].set();
    bool masks_changed = true;
    while (masks_changed) {
        masks_changed = false;
        for (size_t i = 0; i < count; ++i) {
            if (!reachable[i]) continue;
            Words incoming;
            incoming.set();
            if (i == 0) incoming &= entry;
            for (size_t previous : predecessors[i])
                if (reachable[previous]) incoming &= masks_after[previous];
            masks_before[i] = incoming;
            Words value = incoming;
            const auto& in = original[i];
            const bool copy_mask = in.fmt == Rdna2Format::SOP1 &&
                                   (in.opcode == kSop1OpcodeMovB64 || in.opcode == 0x08 ||
                                    in.opcode == 0x0a || in.opcode == kSop1OpcodeQuadmaskB64) &&
                                   mask_source(incoming, in.src[0], in);
            const bool select_mask = in.fmt == Rdna2Format::SOP2 && in.opcode == 0x0b &&
                                     mask_source(incoming, in.src[0], in) &&
                                     mask_source(incoming, in.src[1], in);
            // CONFIDENCE: HIGH -- the existing fragment SOP2 emitter computes these logical
            // results pointwise from genuine Bool operands. This is only the original MUST
            // transfer; generation DATA demand and current-source validation remain separate.
            const bool closed_logical =
                closed_copy_domain(b) && in.fmt == Rdna2Format::SOP2 && in.opcode >= 0x0f &&
                in.opcode <= 0x1d && (in.opcode & 1u) && in.dst.kind == OperandKind::SGPR &&
                ((in.dst.value >= 0 && in.dst.value <= 104) || in.dst.value == 106 ||
                 in.dst.value == 126) &&
                mask_source(incoming, in.src[0], in) && mask_source(incoming, in.src[1], in);
            const bool conditional =
                in.fmt == Rdna2Format::SOP1 &&
                (in.opcode == kSop1OpcodeCmovB32 || in.opcode == kSop1OpcodeCmovB64);
            // A conditional scalar replacement is not a definite DATA kill, but it cannot
            // prove the old mask survives on every path. Retire all overlapping mask roots.
            for_each_scalar_write(in, [&](int base, uint32_t width) {
                for (int root = std::max(0, base - 1);
                     root < base + static_cast<int>(width) && root < 128; ++root)
                    value.reset(root);
            });
            if (in.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(in.opcode) &&
                in.dst.kind != OperandKind::SGPR)
                for (int root : {105, 106, 107}) value.reset(root);
            if (in.fmt == Rdna2Format::Unknown || rdna2_escapes_decoded_effects(in)) value.reset();
            int root = -1;
            if (!conditional &&
                (copy_mask || select_mask || saveexec(in) ||
                 (!closed_copy_domain(b) && is_native_b64_logical(b, in)) || closed_logical))
                root = in.dst.value;
            if (in.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(in.opcode))
                root = in.dst.kind == OperandKind::SGPR ? in.dst.value : 106;
            if (vop3_writes_mask_sdst(in)) root = in.sdst.value;
            if (const ParkedMaskReload& pair = reloaded[i];
                pair.root >= 0 &&
                (pair.joined ? masks_before : masks_after)[pair.producer].test(pair.source))
                root = pair.root;
            if (root >= 0 && root < 128 &&
                (!closed_copy_domain(b) || root <= 104 || root == 106 || root == 126))
                value.set(root);
            if (root == 106 && !closed_copy_domain(b)) value.set(107);
            value.set(126);
            if (!closed_copy_domain(b)) value.set(127);
            if (value != masks_after[i]) {
                masks_after[i] = value;
                masks_changed = true;
            }
        }
    }
    // CONFIDENCE: HIGH -- parking half of a mask in a lane, or copying it to a pair that gets it back, reads no
    // word of it as such. The word is needed when the copy is read as a number; the lanes have bits
    // of their own to tell. copy_bit[i] is where instruction i puts the half.
    std::vector<int> lane_bit(count, -1);
    std::map<std::pair<int, int>, int> lane_slots;
    if (fragment_copy_domain(b)) {
        const std::set<int> whole = find_whole_lane_vgprs(original, b.wave_size);
        for (size_t i = 0; i < count; ++i) {
            const auto lane = fixed_lane(original[i]);
            if (!lane || !writes_lane(original[i]) || whole.contains(lane->first)) continue;
            if (lane_slots.size() < lanes)
                lane_slots.emplace(*lane, static_cast<int>(registers + lane_slots.size()));
        }
        for (size_t i = 0; i < count; ++i)
            if (const auto lane = fixed_lane(original[i]); lane && lane_slots.contains(*lane))
                lane_bit[i] = lane_slots.at(*lane);
    }
    std::set<int> reloaded_pairs;   // the registers that a reload gives a mask back in
    for (const ParkedMaskReload& pair : reloaded)
        if (pair.root >= 0) reloaded_pairs.insert(pair.root);
    const auto copy_bit = [&](size_t i) {
        if (writes_lane(original[i])) return lane_bit[i];
        return moves_word(original[i]) && reloaded_pairs.contains(original[i].dst.value & ~1)
                   ? original[i].dst.value
                   : -1;
    };
    const auto parks_mask = [&](size_t i) {
        const Operand& word = original[i].src[0];
        const size_t whole_at =
            parked.whole_before[i] < 0 ? i : static_cast<size_t>(parked.whole_before[i]);
        return copy_bit(i) >= 0 &&
               (word.kind == OperandKind::SGPR || word.kind == OperandKind::Special) &&
               word.value >= 0 && word.value < 128 && masks_before[whole_at].test(word.value & ~1);
    };
    std::vector<int> spill_read(count, -1);
    for (size_t i = 0; i < count; ++i) {
        const auto& in = original[i];
        if (rdna2_escapes_decoded_effects(in) || in.fmt == Rdna2Format::Unknown) {
            // An unresolved control/read footprint supplies no deadness proof.
            reads[i].set();
        }
        const bool branch = in.fmt == Rdna2Format::SOPP &&
                            (in.opcode == 0x02 || (in.opcode >= 0x04 && in.opcode <= 0x09));
        if (branch) {
            const int64_t target = static_cast<int64_t>(in.pc) + in.len_dwords + in.simm16;
            if (target < 0 || target > UINT32_MAX || !at_pc.contains(static_cast<uint32_t>(target)))
                reads[i].set();
        }
        // Conditional moves can preserve the old destination, so their writer spelling is
        // not a definite kill. All implicit sources are charged before writer retirement.
        const bool conditional =
            (in.fmt == Rdna2Format::SOP1 &&
             (in.opcode == kSop1OpcodeCmovB32 || in.opcode == kSop1OpcodeCmovB64)) ||
            (in.fmt == Rdna2Format::SOPK && in.opcode == 0x02);
        if (!conditional)
            for_each_scalar_write(in,
                                  [&](int base, uint32_t width) { mark(kills[i], base, width); });
        if (in.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(in.opcode) &&
            in.dst.kind != OperandKind::SGPR)
            mark(kills[i], 106, 2);
        const bool source_mask = mask_source(masks_before[i], in.src[0], in);
        const bool select_mask = in.fmt == Rdna2Format::SOP2 && in.opcode == 0x0b && source_mask &&
                                 mask_source(masks_before[i], in.src[1], in);
        const bool bool_logical = in.fmt == Rdna2Format::SOP2 && in.opcode >= 0x0f &&
                                  in.opcode <= 0x1d && (in.opcode & 1u);
        relays[i] = bool_logical || select_mask ||
                    (in.fmt == Rdna2Format::SOP1 && source_mask &&
                     (in.opcode == kSop1OpcodeMovB64 || in.opcode == 0x08 || in.opcode == 0x0a ||
                      in.opcode == kSop1OpcodeQuadmaskB64 || saveexec(in)));
        const bool mask_reduction =
            in.fmt == Rdna2Format::SOP1 && source_mask &&
            (in.opcode == kSop1OpcodeBcnt1I32B64 || in.opcode == kSop1OpcodeFf1I32B64);
        // CONFIDENCE: HIGH -- S_CMP_{EQ,LG}_U64 of two masks is a vote on the lanes where they differ
        // (SopcLowering::route_b64_mask_compare), which reads no word of either. Without the vote
        // the emitter asks for the words and refuses a mask that has none.
        const bool mask_compare = fragment_copy_domain(b) && in.fmt == Rdna2Format::SOPC &&
                                  (in.opcode == kSopcOpcodeCmpEqU64 || in.opcode == 0x13) &&
                                  source_mask && mask_source(masks_before[i], in.src[1], in);
        // V_CMP_{EQ,NE}_U64 of two masks asks the same question for every active lane.
        const bool lane_mask_compare = fragment_copy_domain(b) && compares_equality_of_u64(in) &&
                                       source_mask && mask_source(masks_before[i], in.src[1], in);
        // A pair that is not a mask on every path is two words to the logical, whatever becomes of
        // its result. A lane that holds half of a mask would otherwise not learn of this reader.
        if (bool_logical && (!lane_slots.empty() || !reloaded_pairs.empty()))
            for (uint32_t source = 0; source < in.n_src; ++source)
                if (const Operand& pair = in.src[source];
                    (pair.kind == OperandKind::SGPR || pair.kind == OperandKind::Special) &&
                    !mask_source(masks_before[i], pair, in))
                    mark(reads[i], pair.value, 2);
        // V_CMP_GT_U64 vcc, mask, 0 asks whether any lane is set (emit_vopc_mask_zero_compare), which
        // is a vote and reads no word either.
        const int zero_compared = vopc_mask_zero_compare_source(in);
        const bool any_lane_compare =
            zero_compared >= 0 &&
            (fragment_copy_domain(b) || (b.is_compute && !b.ngg_workgroup_shell)) &&
            mask_source(masks_before[i], in.src[in.src[0].kind == OperandKind::InlineInt], in);
        if (relays[i] || mask_reduction || mask_compare || lane_mask_compare || any_lane_compare)
            continue;
        // Canonical MBCNT halves consume the saved Bool view, just like the emitter's
        // mbcnt_source_bit route. Its accumulator remains numeric DATA. A mismatched half
        // or a source without an all-path mask root supplies no such exemption.
        const bool mbcnt =
            in.fmt == Rdna2Format::VOP3 && (in.opcode == 0x365 || in.opcode == 0x366);
        const int mbcnt_root = in.src[0].value - (in.opcode == 0x366 ? 1 : 0);
        const bool mbcnt_mask =
            mbcnt && mbcnt_root >= 0 && mbcnt_root < 128 && masks_before[i].test(mbcnt_root) &&
            (in.src[0].kind == OperandKind::SGPR ||
             (in.src[0].kind == OperandKind::Special && (mbcnt_root == 106 || mbcnt_root == 126)));
        // CONFIDENCE: HIGH -- the ordinary V_CNDMASK e64 emitter consumes source2 from
        // sreg_bool/VCC, not scalar DATA. Only its instruction-order MUST mask domain
        // supplies this exemption; data sources0/1 and unresolved physical generations
        // remain reads. VCC_HI's independent B32 route has no such Wave64 MUST fact here.
        const auto& condition = in.src[2];
        const bool cndmask_mask =
            in.fmt == Rdna2Format::VOP3 && in.opcode == 0x101 && in.n_src == 3 &&
            mask_source(masks_before[i], condition, in) &&
            ((condition.kind == OperandKind::SGPR && condition.value >= 0 &&
              condition.value <= 105) ||
             ((condition.kind == OperandKind::SGPR || condition.kind == OperandKind::Special) &&
              condition.value == 106));
        // CONFIDENCE: HIGH -- the carry-in of V_{ADD,SUB,SUBREV}_CO_CI e64 is the same kind of
        // operand: route_carry_in_out() takes source2 as a Bool and refuses an untracked one, so
        // no physical word of the pair is observed.
        const bool carry_mask =
            in.fmt == Rdna2Format::VOP3 && in.opcode >= 0x128 && in.opcode <= 0x12a &&
            in.n_src == 3 && mask_source(masks_before[i], condition, in) &&
            ((condition.kind == OperandKind::SGPR && condition.value >= 0 &&
              condition.value <= 104) ||
             ((condition.kind == OperandKind::SGPR || condition.kind == OperandKind::Special) &&
              condition.value == 106));
        // A constant-lane V_WRITELANE of either dword of a MUST saved-mask pair, in exact native
        // Wave64 compute. When its producer cannot supply physical words, emit_alu spills the pair's
        // Bool instead (MaskLo/MaskHi slots) and a reload proven to be that half publishes its own
        // ballot word, so such a spill alone does not demand the producer's DATA. Recorded here and
        // excluded only from the second liveness run below.
        const bool mask_half_spill =
            b.is_compute && !b.is_fragment_packet() && b.wave_size == 64 &&
            b.native_subgroup_size == 64 && !closed_copy_domain(b) && in.fmt == Rdna2Format::VOP3 &&
            in.opcode == 0x361 && in.src[0].kind == OperandKind::SGPR &&
            in.src[1].kind == OperandKind::InlineInt && in.src[1].value >= 0 &&
            in.src[1].value <= 63 &&
            ((in.src[0].value <= 104 && masks_before[i].test(in.src[0].value)) ||
             (in.src[0].value >= 1 && in.src[0].value <= 105 &&
              masks_before[i].test(in.src[0].value - 1)));
        if (mask_half_spill) spill_read[i] = in.src[0].value;
        if (lane_bit[i] >= 0 && writes_lane(in)) kills[i].set(static_cast<size_t>(lane_bit[i]));
        if (parks_mask(i)) continue;
        for (uint32_t source = 0; source < in.n_src; ++source) {
            if ((source == 0 && mbcnt_mask) || (source == 2 && (cndmask_mask || carry_mask)))
                continue;
            const auto& operand = in.src[source];
            if (operand.kind != OperandKind::SGPR &&
                !(operand.kind == OperandKind::Special && operand.value >= 106 &&
                  operand.value <= 127))
                continue;
            uint32_t width = scalar_alu_source_words(in, source);
            // The shared ALU table covers explicit arithmetic widths and dynamic SGPR ranges.
            // Memory operands are descriptors/addresses, not Bool masks. Unknown footprints
            // conservatively observe the remaining words rather than supplying a false kill.
            if (in.fmt == Rdna2Format::SMEM)
                width = source == 0 ? (in.opcode >= 0x08 ? 4u : 2u) : 1u;
            if (in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF)
                width = source == 1 ? 4u : 1u;
            if (in.fmt == Rdna2Format::MIMG) {
                if (source == 2 && !rdna2_mimg_reads_sampler(in)) continue;   // SSAMP is unused
                width = source == 1 ? rdna2_mimg_resource_words(in) : (source == 2 ? 4u : 1u);
            }
            if (width == UINT32_MAX) continue;   // the shared inventory says this field is not read
            if (!width) width = 128;
            mark(reads[i], operand.value, width);
        }
        mark(reads[i], in.dst.value, scalar_implicit_destination_read_width(in));
    }
    // CONFIDENCE: HIGH -- EXEC never has stored words in native Wave64 compute. operand_bits()
    // ballots the CURRENT EXEC Bool where EXEC_LO/HI is read, and a relay does the same for its
    // source. So a numeric read of EXEC demands nothing from the instructions that formed it.
    // Dawnwalker isolates the lowest active lane this way (vcc = -exec; exec &= vcc), far below
    // the logicals that built EXEC.
    const bool exec_is_read_in_place = b.is_compute && !b.is_fragment && !b.is_fragment_packet() &&
                                       !b.ngg_workgroup_shell && !b.ngg_one_lane &&
                                       b.wave_size == 64 && b.native_subgroup_size == 64;
    // CONFIDENCE: HIGH -- S_CBRANCH_VCCZ is taken when both VCC words are zero, so a reader reached
    // by the taken edge gets its zero from the branch and not from the instruction that wrote VCC.
    // Beast skips a block that loads a number into VCC_LO and multiplies by VCC_LO after it.
    // RegionEmitter supplies that zero (define_words_of_empty_vcc); a shape that does not still
    // has no word there and refuses the read.
    const auto taken_vccz_edge = [&](size_t from, size_t to) {
        const auto& in = original[from];
        return fragment_copy_domain(b) && in.fmt == Rdna2Format::SOPP && in.opcode == 0x06 &&
               successors[from].size() == 2 && successors[from][0] != successors[from][1] &&
               to == successors[from][0];
    };
    const auto liveness = [&](const std::vector<Words>& reads, std::vector<Words>& before,
                              std::vector<Words>& after) {
        std::deque<size_t> pending;
        std::vector<bool> queued(count, true);
        for (size_t i = count; i-- > 0;) pending.push_back(i);
        while (!pending.empty()) {
            const size_t i = pending.front();
            pending.pop_front();
            queued[i] = false;
            Words out;
            for (size_t next : successors[i]) {
                Words live = before[next];
                if (taken_vccz_edge(i, next)) {
                    live.reset(106);
                    live.reset(107);
                }
                out |= live;
            }
            if (exec_is_read_in_place) {
                out.reset(126);
                out.reset(127);
            }
            after[i] = out;
            Words value = (out & ~kills[i]) | reads[i];
            const auto& in = original[i];
            if (relays[i] && (out & kills[i]).any()) {
                if (saveexec(in))
                    mark(value, 126, 2);   // saved DATA is OLD EXEC, independent of the new source
                else
                    for (uint32_t source = 0; source < in.n_src; ++source) {
                        const auto& operand = in.src[source];
                        if (operand.kind == OperandKind::SGPR ||
                            operand.kind == OperandKind::Special)
                            mark(value, operand.value, 2);
                    }
            }
            if (lane_bit[i] >= 0 && reads_lane(in) && out.test(static_cast<size_t>(in.dst.value)))
                value.set(static_cast<size_t>(lane_bit[i]));
            if (parks_mask(i) && out.test(static_cast<size_t>(copy_bit(i))))
                value.set(static_cast<size_t>(in.src[0].value));
            if (value == before[i]) continue;
            before[i] = value;
            for (size_t previous : predecessors[i])
                if (!queued[previous]) {
                    queued[previous] = true;
                    pending.push_back(previous);
                }
        }
    };
    liveness(reads, before, after);
    // The same liveness with the mask-half spills' reads removed. A logical whose DATA is live only
    // here is demanded by something other than such a spill; one live only in the first run is
    // demanded solely by mask-half spills (native_logical_data_demanded).
    std::vector<Words> spill_free_reads = reads, spill_free_before(count), spill_free_after(count);
    bool any_mask_half_spill = false;
    for (size_t i = 0; i < count; ++i)
        if (spill_read[i] >= 0) {
            spill_free_reads[i].reset(static_cast<size_t>(spill_read[i]));
            any_mask_half_spill = true;
        }
    if (any_mask_half_spill)
        liveness(spill_free_reads, spill_free_before, spill_free_after);
    else
        spill_free_after = after;
    // Follow the words a logical writes forward, through mask relays, to the nearest real reader.
    const auto find_reader = [&](size_t producer) -> std::optional<uint32_t> {
        std::vector<Words> seen(count);
        std::deque<std::pair<size_t, Words>> walk;
        const auto push = [&](size_t from, const Words& words) {
            for (size_t next : successors[from])
                if (const Words fresh = words & ~seen[next]; fresh.any()) {
                    seen[next] |= fresh;
                    walk.emplace_back(next, fresh);
                }
        };
        push(producer, after[producer] & kills[producer]);
        while (!walk.empty()) {
            const auto [i, words] = walk.front();
            walk.pop_front();
            if ((words & reads[i]).any()) return original[i].pc;
            Words next = words & ~kills[i];
            if (relays[i]) {
                Words sources;
                if (saveexec(original[i]))
                    mark(sources, 126, 2);
                else
                    for (uint32_t source = 0; source < original[i].n_src; ++source)
                        if (const auto& operand = original[i].src[source];
                            operand.kind == OperandKind::SGPR ||
                            operand.kind == OperandKind::Special)
                            mark(sources, operand.value, 2);
                if ((sources & words).any()) next |= after[i] & kills[i];
            }
            if (lane_bit[i] >= 0 && reads_lane(original[i]) &&
                words.test(static_cast<size_t>(lane_bit[i])))
                next.set(static_cast<size_t>(original[i].dst.value));
            if (parks_mask(i) && words.test(static_cast<size_t>(original[i].src[0].value)))
                next.set(static_cast<size_t>(copy_bit(i)));
            push(i, next & after[i]);
        }
        return std::nullopt;
    };
    for (size_t i = 0; i < count; ++i) {
        // CONFIDENCE: HIGH -- this reuses the same original CFG's backward MAY DATA liveness
        // and instruction-order MUST mask domains. It withholds representation only; it grants
        // neither physical words nor a new mask fact. Unknown footprints already read all words.
        if (fragment_copy_domain(b) && reachable[i] && !(after[i] & kills[i]).any())
            for_each_scalar_write(original[i], [&](int root, uint32_t width) {
                if (width == 2 && root >= 0 && root <= 104 && masks_after[i].test(root) &&
                    scalar_write_is_b64_mask(original[i], root))
                    result.fragment_saved_masks.insert(original[i].pc);
            });
        const auto& in = original[i];
        if (reachable[i] && parks_mask(i) && !after[i].test(static_cast<size_t>(copy_bit(i)))) {
            result.parked_masks.insert(in.pc);
            if (const int whole = parked.whole_before[i]; whole >= 0) {
                result.late_parked_masks.insert(in.pc);
                result.kept_masks[original[static_cast<size_t>(whole)].pc].insert(in.src[0].value &
                                                                                  ~1);
            }
        }
        if (reachable[i] && fragment_copy_domain(b) &&
            (compares_equality_of_u64(in) || vopc_mask_zero_compare_source(in) >= 0) &&
            mask_source(masks_before[i], in.src[0], in) &&
            mask_source(masks_before[i], in.src[1], in))
            result.mask_compares.insert(in.pc);
        if (const int root = reloaded[i].root;
            reachable[i] && root >= 0 && masks_after[i].test(static_cast<size_t>(root)))
            result.parked_reloads.emplace(in.pc, root);
        if (reachable[i] && fragment_copy_domain(b) && in.fmt == Rdna2Format::SOP2 &&
            in.opcode == 0x15 && in.dst.kind == OperandKind::SGPR && in.dst.value >= 0 &&
            in.dst.value <= 104 && in.src[0].kind == OperandKind::SGPR &&
            in.src[0].value == in.dst.value && in.src[1].value == 106 &&
            mask_source(masks_before[i], in.src[0], in) &&
            mask_source(masks_before[i], in.src[1], in))
            result.fragment_survivors.insert(in.pc);
        if ((is_native_b64_logical(b, original[i]) ||
             native_entry_exec_word_move(b, original[i])) &&
            (after[i] & kills[i]).any()) {
            result.logical_data.insert(original[i].pc);
            if (const auto reader = find_reader(i)) result.data_reader[original[i].pc] = *reader;
            if ((spill_free_after[i] & kills[i]).any())
                result.logical_data_beyond_mask_spills.insert(original[i].pc);
        } else if (native_vcc_copy(b, original[i]) && relays[i] && !(after[i] & kills[i]).any())
            result.native_copies.insert(original[i].pc);
        else if (fragment_vcc_copy(b, original[i]) && relays[i] && !(after[i] & kills[i]).any())
            result.fragment_copies.insert(original[i].pc);
        else if (ngg_vcc_copy(b, original[i]) && relays[i] && !(after[i] & kills[i]).any())
            result.ngg_copies.insert(original[i].pc);
        else if (fragment_vcc_copy(b, original[i]) ||
                 (native_vcc_copy(b, original[i]) && relays[i]))
            if (const auto reader = find_reader(i)) result.data_reader[original[i].pc] = *reader;
    }
    return result;
}
}   // namespace

void initialize_native_logical_data_demand(SpirvCompute& b, const std::vector<Rdna2Inst>& original,
                                           const RegState* initial) {
    b.native_bool_only_vcc_copy_pcs.clear();
    b.fragment_bool_only_vcc_copy_pcs.clear();
    b.fragment_bool_only_saved_mask_pcs.clear();
    b.fragment_parked_mask_pcs.clear();
    b.fragment_kept_mask_roots.clear();
    b.fragment_late_parked_mask_pcs.clear();
    b.fragment_mask_compare_pcs.clear();
    b.fragment_parked_reload_roots.clear();
    b.ngg_bool_only_vcc_copy_pcs.clear();
    b.native_vcc_copy_entry_domain = copy_entry_domain(b);
    b.native_vcc_copy_entry_masks = copy_entry_masks(initial);
    b.native_vcc_copy_entry_b32_masks =
        initial ? initial->sreg_bool_b32 : std::unordered_set<int>{};
    const auto result = analyze_logical_data_demand(b, original, initial);
    b.native_logical_data_demand_pcs.insert(result.logical_data.begin(), result.logical_data.end());
    b.native_logical_data_beyond_mask_spill_pcs.insert(
        result.logical_data_beyond_mask_spills.begin(),
        result.logical_data_beyond_mask_spills.end());
    b.native_logical_data_readers = result.data_reader;
    b.native_bool_only_vcc_copy_pcs = result.native_copies;
    b.fragment_bool_only_vcc_copy_pcs = result.fragment_copies;
    b.fragment_bool_only_saved_mask_pcs = result.fragment_saved_masks;
    b.ngg_bool_only_vcc_copy_pcs = result.ngg_copies;
    b.fragment_parked_mask_pcs = result.parked_masks;
    b.fragment_kept_mask_roots = result.kept_masks;
    b.fragment_late_parked_mask_pcs = result.late_parked_masks;
    b.fragment_mask_compare_pcs = result.mask_compares;
    b.fragment_parked_reload_roots = result.parked_reloads;
}

bool retain_selected_compute_copies(SpirvCompute& b, const std::vector<Rdna2Inst>& original,
                                    const std::vector<Rdna2Inst>& selected,
                                    const RegState* original_entry) {
    if (!b.is_compute || b.is_fragment_packet() || b.ngg_workgroup_shell || selected.empty() ||
        original.empty() || selected.front().pc != original.front().pc ||
        !native_vcc_copy_entry_masks_match(b, original_entry))
        return false;
    // In program order, and only branches rewritten.
    auto at = original.begin();
    for (const auto& in : selected) {
        at = std::find_if(at, original.end(), [&](const auto& other) { return other.pc == in.pc; });
        if (at == original.end()) return false;
        const bool branch =
            at->fmt == Rdna2Format::SOPP && sopp_opcode_is_direct_branch(at->opcode);
        if (!branch && (in.synthetic_terminator || !(in == *at))) return false;
        ++at;
    }
    // CONFIDENCE: HIGH -- as for a pixel program below: a copy that no path of either program reads
    // as DATA is a copy of the predicate alone.
    const auto demand = analyze_logical_data_demand(b, selected, original_entry);
    std::erase_if(b.native_bool_only_vcc_copy_pcs,
                  [&](uint32_t pc) { return !demand.native_copies.contains(pc); });
    b.saved_mask_selected_program = selected;
    return true;
}

void retain_fragment_copy_demand_intersection(SpirvCompute& b,
                                              const std::vector<Rdna2Inst>& selected,
                                              const RegState* original_entry) {
    if (!fragment_copy_domain(b) || !native_vcc_copy_entry_masks_match(b, original_entry)) {
        b.fragment_bool_only_vcc_copy_pcs.clear();
        b.fragment_parked_mask_pcs.clear();
        b.fragment_kept_mask_roots.clear();
        b.fragment_late_parked_mask_pcs.clear();
        b.fragment_mask_compare_pcs.clear();
        b.fragment_parked_reload_roots.clear();
        return;
    }
    // Specialization removes setup, alternatives and some edges. Its current generation must
    // remain Bool-only under BOTH CFGs: SETPC/unknown original effects observe every word,
    // while the selected analysis also charges newly adjacent paths and removed DATA kills.
    // This helper can only retire original PCs. It neither reseeds entry facts nor grants words.
    const auto selected_demand = analyze_logical_data_demand(b, selected, original_entry);
    std::erase_if(b.fragment_bool_only_vcc_copy_pcs,
                  [&](uint32_t pc) { return !selected_demand.fragment_copies.contains(pc); });
    const auto parks_no_mask = [&](uint32_t pc) {
        return !selected_demand.parked_masks.contains(pc);
    };
    std::erase_if(b.fragment_parked_mask_pcs, parks_no_mask);
    std::erase_if(b.fragment_late_parked_mask_pcs, parks_no_mask);
    std::erase_if(b.fragment_mask_compare_pcs,
                  [&](uint32_t pc) { return !selected_demand.mask_compares.contains(pc); });
    std::erase_if(b.fragment_parked_reload_roots, [&](const auto& reload) {
        const auto selected_root = selected_demand.parked_reloads.find(reload.first);
        return selected_root == selected_demand.parked_reloads.end() ||
               selected_root->second != reload.second;
    });
}

std::set<uint32_t> fragment_survivor_mask_producers(const SpirvCompute& b,
                                                    const std::vector<Rdna2Inst>& instructions,
                                                    const RegState* entry) {
    return analyze_logical_data_demand(b, instructions, entry).fragment_survivors;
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
    if (b.spilled_mask_bool_halves &&
        !b.native_logical_data_beyond_mask_spill_pcs.contains(in.pc) &&
        !native_logical_producer_has_full_participation(b, in))
        return false;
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
        if (!rs.sreg.contains(word) || sreg_word_may_be_fabricated(rs, word) ||
            rs.sreg_memory_pattern.contains(word))
            rs.unavailable_saved_mask_words.insert(word);
}
}   // namespace prosper::gpu
