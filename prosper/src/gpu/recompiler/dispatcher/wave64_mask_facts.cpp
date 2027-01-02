// wave64_mask_facts.cpp -- the forward dataflow that decides, for each Wave64 block, which scalar
// pairs are live masks, which words are scalar data and what each spill slot holds.
//
// Prove the B64 mask domain separately at every Wave64 whole-mask comparison (mask-vs-zero,
// EXEC-vs-saved or saved-vs-saved): mask producers generate the fact, every overlapping half/pair
// scalar write kills it, and joins retain it only when all reachable predecessors agree.
// Architectural VCC lives in `state.vcc`, not in the saved-mask map, so this proof is also the
// lifetime tag that lets the dispatcher distinguish a live VCC mask from a physical VCC pair that
// has been recycled as scalar data. Domain conflicts at joins remain ambiguous until a definite
// overwrite and reject on their first read.
#include "gpu/recompiler/dispatcher/wave64_mask_facts.hpp"

#include "gpu/recompiler/dispatcher/service_recognizers.hpp"
#include "gpu/recompiler/ir/ops/vector_carry.hpp"
#include "gpu/recompiler/rdna2_active_vector_words.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_compute_quad_init.hpp"
#include "gpu/recompiler/rdna2_dpp_quad_or.hpp"
#include "gpu/recompiler/rdna2_guest_word_validity.hpp"
#include "gpu/recompiler/rdna2_native_logical_words.hpp"
#include "gpu/recompiler/rdna2_native_parameter_base.hpp"
#include "gpu/recompiler/rdna2_packet_raw_masks.hpp"
#include "gpu/recompiler/rdna2_portable_mask_dispatch.hpp"
#include "gpu/recompiler/rdna2_portable_mask_slots.hpp"
#include "gpu/recompiler/rdna2_saved_mask_words.hpp"
#include "gpu/recompiler/rdna2_spill_slot_domain.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"

#include <algorithm>
#include <iterator>
#include <utility>

namespace prosper::gpu::dispatcher {
namespace {

enum class ScalarSourceRead : uint8_t {
    None = 0,
    B32 = 1,
    Pair = 2,
    Quad = 4,
    Oct = 8,
};
ScalarSourceRead scalar_source_read(const Rdna2Inst& in, uint32_t source) {
    const uint32_t alu_words = scalar_alu_source_words(in, source);
    if (alu_words == UINT32_MAX) return ScalarSourceRead::None;
    if (alu_words) return static_cast<ScalarSourceRead>(alu_words);
    switch (in.fmt) {
        case Rdna2Format::SMEM:
            // Ordinary scalar memory uses a two-word base. S_BUFFER_* opcodes use a
            // complete four-word descriptor; SOFFSET remains one scalar dword.
            if (source == 1) return ScalarSourceRead::B32;
            return in.opcode >= 0x08 ? ScalarSourceRead::Quad : ScalarSourceRead::Pair;
        case Rdna2Format::MUBUF:
        case Rdna2Format::MTBUF:
            // The four-word V# starts at SRC1 while optional SOFFSET is one dword.
            return source == 1 ? ScalarSourceRead::Quad : ScalarSourceRead::B32;
        case Rdna2Format::MIMG: {
            // T# is eight words; the exact BVH form uses a four-word descriptor instead.
            // Storage/load/resinfo/BVH packets have no sampler, while sampled operations
            // consume the complete four-word S#.
            if (source == 1)
                return rdna2_mimg_is_bvh(in) ? ScalarSourceRead::Quad : ScalarSourceRead::Oct;
            const bool storage_only_op = in.opcode == 0x08 || in.opcode == 0x09 ||
                                         in.opcode == 0x0f ||
                                         rdna2_mimg_opcode_is_atomic(in.opcode);
            if (source == 2)
                return in.opcode == 0x00 || in.opcode == 0x01 || in.opcode == 0x0e ||
                               rdna2_mimg_is_bvh(in) || storage_only_op
                           ? ScalarSourceRead::None
                           : ScalarSourceRead::Quad;
            return ScalarSourceRead::B32;
        }
        default: return ScalarSourceRead::Pair;
    }
}

class Wave64MaskFlow {
public:
    Wave64MaskFlow(const SpirvCompute& builder, const DispatchRequest& r, const RegState& entry,
                   const ServiceRecognizers& rec, const ComputeDppQuadOrService& quad,
                   const PacketRawMasks& raw, DispatchPlan& p, const GuestWordValidity& words,
                   Wave64Solution& solution)
        : guest(words), b(builder), request(r), ins(r.ins), initial(entry), recognize(rec),
          quad_or(quad), packet_raw_masks(raw), plan(p), facts(solution) {}
    bool run();

private:
    void seed();
    void seed_unloaded_words(BlockTags& tags) const;
    // Moves the state across one instruction. The last pass records the per-pc facts.
    bool advance(Wave64BlockFacts& state, const Rdna2Inst& in, bool record_compare);
    bool advance_block(Wave64BlockFacts& state, uint32_t block, bool record_compare);
    bool join(Wave64BlockFacts& into, const Wave64BlockFacts& state) const;
    void join_words(BlockTags& met, const BlockTags& ours, const BlockTags& theirs) const;
    bool holds_word(const BlockTags& tags, int word) const;

    const GuestWordValidity& guest;
    const SpirvCompute& b;
    const DispatchRequest& request;
    const std::vector<Rdna2Inst>& ins;
    const RegState& initial;
    const ServiceRecognizers& recognize;
    const ComputeDppQuadOrService& quad_or;
    const PacketRawMasks& packet_raw_masks;
    DispatchPlan& plan;
    Wave64Solution& facts;
    DispatchTags& tags = plan.tags;
    PcValidity& proofs = plan.validity.at_pc;
    const DispatchShape& shape = plan.shape;
    const ServicePlan& services = plan.services;
    const DispatchBlocks& blocks = plan.blocks;
    const DispatchRegisters& registers = plan.registers;
    const SpillSlotContext slot_context{
        tags.spill_mask_keys, b.is_compute && b.wave_size == 64 && b.native_subgroup_size == 64,
        tags.readlane_half_for_pc, tags.writelane_alias_pcs,
        b.is_compute && uses_native_saved_mask_words(b)};
    // A mask counts as its two dwords as well (mask_gives_words). A pair that is a mask here and two
    // dwords there then has one form after the join, and a spilled half is a plain dword.
    const bool mask_words = mask_gives_words(b);
    const bool unloaded_words_flow =
        (b.is_compute || (b.is_fragment && mask_words)) && arbitrary_placeholder_retry_active();
    const bool track_spilled_halves =
        b.is_compute && b.wave_size == 64 && b.native_subgroup_size == 64 && !mask_words;
    std::unordered_map<uint32_t, uint32_t> instance_half_readlane_pcs;
};

bool Wave64MaskFlow::holds_word(const BlockTags& tags, int word) const {
    return tags.scalar_words.contains(word) ||
           (mask_words && (tags.mask_pairs.contains(word) || tags.mask_pairs.contains(word - 1)));
}

// Dwords of a mask pair are not listed: they come from the mask. So each pair has one form at a block
// entry, and what each side holds only ever shrinks.
void Wave64MaskFlow::join_words(BlockTags& met, const BlockTags& ours,
                                const BlockTags& theirs) const {
    const auto both_hold = [&](int word) {
        return holds_word(ours, word) && holds_word(theirs, word);
    };
    // A word that nothing reads as a number has no variable (one of a descriptor, say), and no mask can
    // be made of it (store_other_form).
    const auto has_dword = [&](int word) {
        return unloaded_words_flow || word > 105 || registers.sregs.contains(word);
    };
    const auto gives_mask = [&](const BlockTags& tags, int base) {
        return tags.mask_pairs.contains(base) || (has_dword(base) && has_dword(base + 1));
    };
    std::set<int> words;
    for (const BlockTags* side : {&ours, &theirs}) {
        words.insert(side->scalar_words.begin(), side->scalar_words.end());
        for (const int base : side->mask_pairs) {
            words.insert({base, base + 1});
            if (both_hold(base) && both_hold(base + 1) && gives_mask(ours, base) &&
                gives_mask(theirs, base))
                met.mask_pairs.insert(base);
        }
    }
    const auto is_word = [&](int word) {
        return both_hold(word) && (has_dword(word) || (ours.scalar_words.contains(word) &&
                                                       theirs.scalar_words.contains(word)));
    };
    // Nothing is ambiguous here: a word that one side lacks is absent, like any unwritten register.
    met.ambiguous_pairs.clear();
    met.scalar_words.clear();
    for (const int word : words)
        if (is_word(word) && !met.mask_pairs.contains(word) && !met.mask_pairs.contains(word - 1))
            met.scalar_words.insert(word);
}

// A register the hardware did not load holds some word. Its variable has one to stand for it, so a
// join with a path that wrote the register keeps that path's word. guest.defined() still says that
// the guest has none, and a reader that needs one is refused by the word's origins.
void Wave64MaskFlow::seed_unloaded_words(BlockTags& tags) const {
    if (!unloaded_words_flow || !initial.placeholder_origin_program || ins.empty()) return;
    const uint32_t entry_pc = ins.front().pc;
    const auto unloaded = [&](int word) {
        return placeholder_roots_are_unloaded(placeholder_roots_before(
            *initial.placeholder_origin_program, entry_pc, {{PlaceholderFile::Scalar, word}}));
    };
    for (int word = 0; word <= 105; ++word)
        if (!holds_word(tags, word) && !tags.mask_pairs.contains(word) &&
            !tags.mask_pairs.contains(word - 1) && unloaded(word))
            tags.scalar_words.insert(word);
}

void Wave64MaskFlow::seed() {
    seed_native_logical_entry_domains(initial, registers.direct_descriptor_sregs,
                                      facts.in.front().tags.mask_pairs,
                                      facts.in.front().tags.scalar_words);
    seed_unloaded_words(facts.in.front().tags);
    facts.in.front().halves.native_interpolation = initial.vector_native_interpolation;
    facts.in.front().tags.scalar_scc = initial.scc != 0;
    for (int reg : plan.entry_m0.inherited)
        if (reg <= 105) facts.in.front().m0_tokens.insert(reg);
    facts.reachable.front() = true;
    // Initial slots are untyped, which keeps main's behaviour for them. The terminal
    // load_state of a previous barrier phase loads BOTH variables of every slot, so map
    // membership is not what a slot last held, and the mask-half facts start over (#4607
    // review: seeding the Bool slots as masks refused an EXEC restored after a barrier).
    for (const auto* slots : {&initial.vgpr_lane_slots, &initial.vgpr_lane_mask_slots})
        for (const auto& [vgpr, lanes] : *slots)
            for (const auto& lane : lanes)
                facts.in.front().tags.slot_domains[{vgpr, lane.first}] = SpillSlotDomain::Other;
    if (shape.barrier_half_phase)
        request.barrier_halves->seed_entry(facts.in.front().tags.slot_domains);
}

// NOLINTNEXTLINE(readability-function-size): moved whole; plan step 9 replaces it.
bool Wave64MaskFlow::advance(Wave64BlockFacts& state, const Rdna2Inst& in, bool record_compare) {
    auto& masks = state.tags.mask_pairs;
    auto& ambiguous = state.tags.ambiguous_pairs;
    auto& scalar_words = state.tags.scalar_words;
    auto& m0_tokens = state.m0_tokens;
    auto& readlane_words = state.readlane_words;
    auto& halves = state.halves;
    auto& slot_domains = state.tags.slot_domains;
    bool& scalar_scc = state.tags.scalar_scc;
    const bool written_scc = guest.defined(in, kSccOperand);
    const bool definite_scc = scalar_scc && (unloaded_words_flow || written_scc);
    if (scalar_scc && !written_scc && rdna2_reads_scc_as_data(in.fmt, in.opcode) != Rdna2Answer::No)
        doubt_unwritten_word();
    const auto definite_mask_word = [&](int word) {
        const bool written = guest.defined(in, word);
        if (!written) doubt_unwritten_word();
        return written || unloaded_words_flow;
    };
    // That a variable holds a word does not make it one the guest wrote on every path. The retry
    // that lets such words through asks each reader for the word's origins instead.
    const auto definite_word = [&](int word) {
        if (!holds_word(state.tags, word)) return false;
        if (unloaded_words_flow || guest.defined(in, word)) return true;
        doubt_unwritten_word();
        return false;
    };
    auto source_is_scalar_word = [&](const Operand& source) {
        switch (source.kind) {
            case OperandKind::InlineInt:
            case OperandKind::InlineFloat:
            case OperandKind::Literal: return true;
            case OperandKind::SGPR: return definite_word(source.value);
            case OperandKind::Special:
                if (source.value == 125) return true;   // SGPR_NULL
                if (source.value == 253) return definite_scc;
                return source.value >= 106 && source.value <= 124 && definite_word(source.value);
            default: return false;
        }
    };
    auto reads_scc = [](const Rdna2Inst& candidate) {
        return rdna2_reads_scc_as_data(candidate.fmt, candidate.opcode) != Rdna2Answer::No;
    };
    const bool valid_scc_read = !reads_scc(in) || definite_scc;
    // What it computes from an SCC that is not the guest's is a value with that SCC's mark.
    const bool scc_value_read = !reads_scc(in) || scalar_scc;
    const bool b32_vcc_scalar_write = writes_vcc_word_as_scalar(in);
    const bool b32_vcc_scalar_result = b32_vcc_scalar_write && source_is_scalar_word(in.src[0]) &&
                                       source_is_scalar_word(in.src[1]);
    const int b32_vcc_sibling = in.dst.value == 106 ? 107 : 106;
    const bool b32_vcc_complete_scalar_pair =
        b32_vcc_scalar_result && definite_word(b32_vcc_sibling);
    if (record_compare && b32_vcc_scalar_write) {
        if (b32_vcc_scalar_result)
            proofs.vcc_b32_result.insert(in.pc);
        else
            proofs.vcc_b32_result.erase(in.pc);
        if (b32_vcc_complete_scalar_pair)
            proofs.vcc_b32_pair.insert(in.pc);
        else
            proofs.vcc_b32_pair.erase(in.pc);
    }
    // A block-entry join where the same physical pair is a mask on one predecessor and
    // scalar data on another has no runtime type tag. Reject the first observable read;
    // loading either the Bool's false placeholder or the scalar variable's zero placeholder
    // would silently choose one predecessor's domain for both paths.
    bool reads_ambiguous = false;
    // `s_mov_b32 m0, sN` over a token word reads no value (see wave64_m0_token_word_in).
    const bool m0_token_restore = in.fmt == Rdna2Format::SOP1 && in.opcode == 0x03 &&
                                  in.dst.value == 124 && in.src[0].kind == OperandKind::SGPR;
    // The save starts a token only while M0 itself is not scalar data, as in emit_alu.
    const bool m0_token_save = in.fmt == Rdna2Format::SOP1 && in.opcode == 0x03 &&
                               in.dst.value <= 105 && in.src[0].kind == OperandKind::Special &&
                               in.src[0].value == 124 && !scalar_words.contains(124);
    // A copy of a token reads no value either, and leaves the same token in its destination.
    const bool m0_token_copy = copies_scalar_word(in) && m0_tokens.contains(in.src[0].value);
    auto source_is_mask = [&](const Operand& source) {
        if (source.kind == OperandKind::InlineInt) return true;
        if (source.kind != OperandKind::SGPR && source.kind != OperandKind::Special) return false;
        if (source.value == 126 || source.value == 127) return true;
        // Two halves reloaded from spill lanes are a mask as well: the emitter joins them again.
        return masks.contains(source.value) || portable_mask_half_pair_at(b, in.pc, source.value);
    };
    // Packet WQM consumes an architectural full mask OR two MUST-defined scalar words.
    // Check the live domain before generic physical-word ambiguity handling. A destroyed
    // saved-mask pair is neither its old mask nor the caller's initial scalar words.
    // Portable compute takes the same operation; there an unproved source leaves it to emit_alu.
    const bool wqm_candidate =
        recognize.packet_wqm_candidate(in) || recognize.portable_wqm_candidate(in);
    const auto& wqm_source = in.src[0];
    const bool packet_wqm_mask_source =
        wqm_candidate &&
        (wqm_source.kind == OperandKind::SGPR || wqm_source.kind == OperandKind::Special) &&
        (wqm_source.value == 126 || masks.contains(wqm_source.value)) &&
        !ambiguous.contains(wqm_source.value);
    const bool packet_wqm_scalar_source = wqm_candidate && wqm_source.kind == OperandKind::SGPR &&
                                          definite_word(wqm_source.value) &&
                                          definite_word(wqm_source.value + 1);
    const bool packet_wqm_constant_source = wqm_candidate &&
                                            wqm_source.kind == OperandKind::InlineInt &&
                                            (wqm_source.value == 0 || wqm_source.value == -1);
    const bool packet_wqm =
        packet_wqm_mask_source || packet_wqm_scalar_source || packet_wqm_constant_source;
    if (record_compare && packet_wqm) proofs.portable_wqm.insert(in.pc);
    if (!packet_wqm && recognize.packet_wqm_candidate(in))
        return reject_cfg(b, in.pc, "packet-wqm-source-state-unavailable");
    if (const char* gap = packet_b64_mask_move_source_gap(b, in, masks, scalar_words, ambiguous))
        return reject_cfg(b, in.pc, gap);
    for (uint32_t source = 0; source < in.n_src; ++source) {
        const Operand& operand = in.src[source];
        if (operand.kind != OperandKind::SGPR && operand.kind != OperandKind::Special) continue;
        // The mask-only emitter for B64 logical operations consumes a proved Bool-domain
        // source directly. A fresh VCC pair can overlap the high word of an older odd-rooted
        // ambiguity without becoming scalar data; only the scalar-pair operand below needs
        // per-word resolution. MBCNT likewise consumes one proved mask half, not a scalar
        // pair beginning at its encoded SGPR.
        const bool b64_logical_mask_source = in.fmt == Rdna2Format::SOP2 && in.opcode >= 0x0f &&
                                             in.opcode <= 0x1d && (in.opcode & 1u) &&
                                             source_is_mask(operand);
        const int mbcnt_root = in.opcode == 0x366 ? operand.value - 1 : operand.value;
        const bool mbcnt_mask_source =
            in.fmt == Rdna2Format::VOP3 && source == 0 &&
            (in.opcode == 0x365 || in.opcode == 0x366) &&
            (operand.value == (in.opcode == 0x366 ? 127 : 126) ||
             operand.value == (in.opcode == 0x366 ? 107 : 106) || masks.contains(mbcnt_root));
        // This spill stores the mask that RegState kept, not a word of the broken pair.
        const bool late_parked = source == 0 && b.fragment_late_parked_mask_pcs.contains(in.pc);
        if (b64_logical_mask_source || mbcnt_mask_source || late_parked ||
            (source == 0 && packet_wqm_mask_source))
            continue;
        const ScalarSourceRead read = scalar_source_read(in, source);
        if (read == ScalarSourceRead::None) continue;
        // A write of a whole mask pair made both its words certain, whatever a neighbouring pair that
        // shares one of them held before. A one-word reload lists its pair too, with the other word
        // still open: there the emitter refuses the read, because it needs the role of both words.
        if (read == ScalarSourceRead::Pair && source_is_mask(operand)) continue;
        const int first = operand.value;
        const int last = first + static_cast<int>(read);
        for (int base : ambiguous) {
            const int overlap_first = std::max(first, base);
            const int overlap_last = std::min(last, base + 2);
            for (int word = overlap_first; word < overlap_last; ++word)
                if (!holds_word(state.tags, word) &&
                    !((m0_token_restore || m0_token_copy) && m0_tokens.contains(word)))
                    reads_ambiguous = true;
        }
    }
    const bool implicit_vcc_read =
        (in.fmt == Rdna2Format::SOPP && (in.opcode == 0x06 || in.opcode == 0x07)) ||
        (in.fmt == Rdna2Format::VOP2 &&
         (in.opcode == 0x01 || (in.opcode >= 0x28 && in.opcode <= 0x2a)));
    reads_ambiguous |= implicit_vcc_read && ambiguous.contains(106);
    const uint32_t implicit_scalar_words = scalar_implicit_destination_read_width(in);
    if (implicit_scalar_words) {
        const int first = in.dst.value;
        const int last = first + static_cast<int>(implicit_scalar_words);
        for (int word = first; word < last; ++word)
            for (int mask_base : ambiguous)
                if ((word == mask_base || word == mask_base + 1) && !holds_word(state.tags, word))
                    reads_ambiguous = true;
    }
    if (reads_ambiguous) return reject_cfg(b, in.pc, "wave64-ambiguous-mask-read");
    if (record_compare && in.fmt == Rdna2Format::VOP3 && in.opcode == 0x361 &&
        in.src[1].kind == OperandKind::InlineInt &&
        spill_source_is_scalar_data(in, masks, scalar_words, readlane_words,
                                    slot_context.physical_saved_words) &&
        !mask_words)
        proofs.scalar_data_writelane.insert(in.pc);

    const int reduction_source = recognize.wave64_mask_reduction_source(in);
    // EXEC needs no saved-mask lifetime: it is architectural state that always holds a
    // live mask, so it is exact wherever the source helper admits it.
    const bool exact_mask_reduction =
        reduction_source == 126 ||
        (reduction_source >= 0 && portable_mask_common_pair_is_proven(
                                      b, in, reduction_source, masks.contains(reduction_source)));
    if (record_compare && exact_mask_reduction) proofs.mask_reduction.insert(in.pc);
    const int mbcnt_root = recognize.wave64_mbcnt_mask_root(in);
    if (record_compare && mbcnt_root >= 0 && masks.contains(mbcnt_root))
        proofs.mbcnt_mask_root.emplace(in.pc, mbcnt_root);
    const int zero_compare_source = recognize.mask_zero_compare_candidate_source(in);
    if (record_compare && zero_compare_source >= 0 &&
        portable_mask_common_pair_is_proven(b, in, zero_compare_source,
                                            masks.contains(zero_compare_source)))
        proofs.mask_zero_compare.insert(in.pc);
    const int compare_source = recognize.exec_saved_mask_compare_source(in);
    if (record_compare && compare_source >= 0 &&
        portable_mask_common_pair_is_proven(b, in, compare_source, masks.contains(compare_source)))
        proofs.exec_saved_compare.insert(in.pc);
    const auto pair_compare = recognize.saved_mask_pair_compare_sources(in);
    if (record_compare && pair_compare[0] >= 0 &&
        portable_mask_common_pair_is_proven(b, in, pair_compare[0],
                                            masks.contains(pair_compare[0])) &&
        portable_mask_common_pair_is_proven(b, in, pair_compare[1],
                                            masks.contains(pair_compare[1])))
        proofs.saved_mask_pair_compare.insert(in.pc);
    const bool writes_exact_wave_scc =
        (zero_compare_source >= 0 &&
         portable_mask_common_pair_is_proven(b, in, zero_compare_source,
                                             masks.contains(zero_compare_source))) ||
        (compare_source >= 0 && portable_mask_common_pair_is_proven(
                                    b, in, compare_source, masks.contains(compare_source))) ||
        (pair_compare[0] >= 0 &&
         portable_mask_common_pair_is_proven(b, in, pair_compare[0],
                                             masks.contains(pair_compare[0])) &&
         portable_mask_common_pair_is_proven(b, in, pair_compare[1],
                                             masks.contains(pair_compare[1])));

    // The last lane of a mask: both its words are read as numbers (Sop1Lowering::route_bit_scan), and
    // the whole wave in one subgroup has them.
    const bool whole_wave_words = b.is_compute && b.wave_size == 64 && b.native_subgroup_size == 64;
    const bool scans_mask = whole_wave_words && in.fmt == Rdna2Format::SOP1 &&
                            in.opcode == kSop1OpcodeFlbitI32B64 &&
                            (in.src[0].value == 126 || masks.contains(in.src[0].value));
    // Retain computed DATA independently of relay marks. SCC and mask proofs still
    // require genuine sources.
    auto source_is_scalar_range = [&](const Operand& source, uint32_t width,
                                      bool value_only = false) {
        if (source.kind == OperandKind::InlineInt || source.kind == OperandKind::InlineFloat ||
            source.kind == OperandKind::Literal)
            return true;
        if (source.kind != OperandKind::SGPR && source.kind != OperandKind::Special) return false;
        if (source.kind == OperandKind::Special && source.value == 125) return true;   // SGPR_NULL
        if (is_window_base(source)) return width == 2;
        if (source.kind == OperandKind::Special && source.value == 253)
            return width == 1 && definite_scc;
        if (source.kind == OperandKind::Special && (source.value == 126 || source.value == 127))
            return (width == 1 || scans_mask) && whole_wave_words;
        if (scans_mask && width == 2) return true;
        for (uint32_t word = 0; word < std::max(width, 1u); ++word) {
            const int reg = source.value + static_cast<int>(word);
            if (value_only ? !holds_word(state.tags, reg) : !definite_word(reg)) return false;
        }
        return true;
    };
    bool scalar_sources = true, scalar_values = true;
    for (uint32_t source = 0; source < in.n_src; ++source) {
        const uint32_t width = scalar_alu_source_words(in, source);
        if (width != UINT32_MAX && !s_movrels_b32_result_is_scalar_data(in)) {
            scalar_sources &= source_is_scalar_range(in.src[source], width);
            scalar_values &= source_is_scalar_range(in.src[source], width, true);
        }
    }
    // The old destination of an in-place operation (s_mulk_i32, s_addk_i32) is a source like any.
    bool implicit_scalar_source = true, implicit_scalar_value = true;
    if (implicit_scalar_words) {
        implicit_scalar_source = implicit_scalar_value = in.dst.kind == OperandKind::SGPR;
        for (uint32_t word = 0; word < implicit_scalar_words; ++word) {
            const int reg = in.dst.value + static_cast<int>(word);
            implicit_scalar_source &= definite_word(reg);
            implicit_scalar_value &= holds_word(state.tags, reg);
        }
    }
    const bool scalar_alu_result = scalar_sources && implicit_scalar_source;
    // One bit of a mask changed: still a mask, and still words where it was both.
    const bool mask_bit_write =
        in.fmt == Rdna2Format::SOP1 && b.wave_size == 64 && scalar_sources &&
        (in.opcode == kSop1OpcodeBitset0B64 || in.opcode == kSop1OpcodeBitset1B64) &&
        in.dst.value <= 106 && masks.contains(in.dst.value);
    // WQM storage may be a placeholder, so only intrinsic DATA grants a numeric proof.
    const bool numeric_wqm =
        wqm_has_numeric_destination(in) && wqm_has_intrinsic_numeric_source(in);
    const bool vcc_pack_scalar_pair =
        b.is_compute && b.wave_size == 64 && in.fmt == Rdna2Format::SOP2 && in.opcode >= 0x32 &&
        in.opcode <= 0x34 && in.dst.value == 106 && scalar_alu_result && definite_word(107);
    if (record_compare && vcc_pack_scalar_pair) proofs.vcc_pack_pair.insert(in.pc);
    if (record_compare && in.fmt == Rdna2Format::SOP2 && in.opcode == kSop2OpcodeBfeU64 &&
        (in.dst.value == 106 || in.dst.value == 107)) {
        if (scalar_alu_result)
            proofs.vcc_bfe_u64_result.insert(in.pc);
        else
            proofs.vcc_bfe_u64_result.erase(in.pc);
    }

    const bool wave64_vcc_b32_mask_not =
        in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeNotB32 &&
        (in.dst.value == 106 || in.dst.value == 107) && in.src[0].value == in.dst.value &&
        masks.contains(106) && !holds_word(state.tags, in.src[0].value);
    const bool exact_quadmask = in.fmt == Rdna2Format::SOP1 &&
                                in.opcode == kSop1OpcodeQuadmaskB64 && b.wave_size == 64 &&
                                source_is_mask(in.src[0]) &&
                                (b.is_fragment || (b.is_compute && b.native_subgroup_size == 64));

    int mask_write =
        in.fmt == Rdna2Format::VOP2 && ir::find_vector_carry(in.fmt, in.opcode) ? 106 : -1;
    if (in.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(in.opcode)) {
        mask_write = in.dst.kind == OperandKind::SGPR && in.dst.value <= 105 ? in.dst.value : 106;
    } else if (in.fmt == Rdna2Format::SOP1 && in.dst.value <= 107) {
        if (packet_wqm || mask_bit_write)
            mask_write = in.dst.value;
        else if (wave64_vcc_b32_mask_not)
            mask_write = 106;
        else if (b.is_fragment_packet() && in.opcode == kSop1OpcodeMovB64 && in.dst.value == 106 &&
                 scalar_alu_result)
            mask_write = 106;   // complete numeric pair also defines the current VCC mask
        else if (!numeric_wqm && (in.opcode == 0x04 || in.opcode == 0x08 || in.opcode == 0x0a) &&
                 source_is_mask(in.src[0]))
            mask_write = in.dst.value;
        else if (track_spilled_halves && reassembles_spilled_mask_pair(halves, in))
            mask_write = in.dst.value;   // emit_alu reloads the low half's Bool slot
        else if ((in.opcode >= kSop1OpcodeAndSaveexecB64 &&
                  in.opcode <= kSop1OpcodeXnorSaveexecB64) ||
                 in.opcode == kSop1OpcodeAndn1SaveexecB64 ||
                 in.opcode == kSop1OpcodeOrn1SaveexecB64 || exact_quadmask)
            mask_write = in.dst.value;
    } else if (in.fmt == Rdna2Format::SOP2 && in.dst.value <= 107) {
        // With the dwords of a mask at hand (mask_words) two numbers in VCC stay numbers: a join has
        // one form for the pair, and a pixel shader cannot make the mask form of two loaded numbers.
        if (vcc_pack_scalar_pair || (b32_vcc_complete_scalar_pair && !mask_words))
            mask_write = 106;
        else if (in.opcode == kSop2OpcodeBfmB64)
            mask_write = in.dst.value;
        else if (in.opcode >= 0x0f && in.opcode <= 0x1d && (in.opcode & 1u) == 1)
            // Every B64 logical has a Bool-domain result. Exact native Wave64 additionally
            // materializes that result's ballot words below, but its mask lifetime remains
            // the primary classification here.
            mask_write = in.dst.value;
        else if (valid_scc_read && in.opcode == 0x0b && in.dst.value == 106 &&
                 !b.cselect_b64_low_only_pcs.contains(in.pc))
            // A complete scalar-data pair selected into VCC has a dual lifetime: emit_alu
            // derives its per-lane predicate even though neither input is a mask. The one
            // incomplete GTA form deliberately has no predicate and is excluded here.
            mask_write = 106;
        else if (valid_scc_read && in.opcode == 0x0b && source_is_mask(in.src[0]) &&
                 source_is_mask(in.src[1]))
            mask_write = in.dst.value;
    } else if (vop3_writes_mask_sdst(in) && in.sdst.value <= 107) {
        mask_write = in.sdst.value;
    }

    if (const auto parked = b.fragment_parked_reload_roots.find(in.pc);
        parked != b.fragment_parked_reload_roots.end())
        mask_write = parked->second;   // rdna2_parked_mask_reloads.hpp

    std::set<int> kept_words;   // the other half of a mask that loses one (take_mask_words)
    const auto erase_overlapping = [&](int base, uint32_t width) {
        std::vector<int> touched;   // only a pair that shares a word with the write can go
        if (mask_words)
            touched.assign(masks.lower_bound(base - 1),
                           masks.lower_bound(base + static_cast<int>(width)));
        retire_saved_mask_facts(b, masks, ambiguous, base, width);
        for (const int pair : touched)
            if (!masks.contains(pair)) {
                for (const int word : {pair, pair + 1})
                    if (scalar_words.contains(word) || definite_mask_word(word))
                        kept_words.insert(word);
                ambiguous.erase(pair);
            }
    };
    std::vector<std::pair<int, uint32_t>> scalar_writes;
    for_each_scalar_write(
        in,
        [&](int base, uint32_t width) {
            scalar_writes.emplace_back(base, width);
            erase_overlapping(base, width);
        },
        /*wave32_one_word_masks*/ false);
    for (const auto& [base, width] : scalar_writes)
        for (uint32_t word = 0; word < width; ++word)
            kept_words.erase(base + static_cast<int>(word));
    scalar_words.insert(kept_words.begin(), kept_words.end());
    // This exact B32 write resolves VCC_LO to scalar data while the whole-stream proof
    // guarantees the untouched high half cannot be observed before a complete replacement.
    // It is therefore safe to clear the pair-domain ambiguity for this path; a later join
    // with a mask path will recreate the ambiguity in the ordinary MUST merge below.
    if (b.is_compute && b.vcc_b32_low_only_pcs.contains(in.pc) && b32_vcc_scalar_result)
        ambiguous.erase(106);
    // Implicit VOPC and carry destinations are architectural VCC, absent from the explicit
    // scalar-writer inventory.
    if ((in.fmt == Rdna2Format::VOP2 && mask_write == 106) ||
        (in.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(in.opcode) &&
         !(in.dst.kind == OperandKind::SGPR && in.dst.value <= 105))) {
        if (in.fmt == Rdna2Format::VOP2) scalar_writes.emplace_back(106, 2);
        erase_overlapping(106, 2);
        // The writer replaces a complete Wave64 mask despite having no explicit scalar
        // destination in the generic write inventory. End both physical words' old
        // scalar lifetimes: retaining them can falsely classify a later one-word VCC_LO
        // overwrite as a complete scalar pair after a dispatcher reload.
        scalar_words.erase(106);
        scalar_words.erase(107);
    }
    if (mask_write >= 0) {
        masks.insert(mask_write);
        ambiguous.erase(mask_write);
        // Scalar copies need both original words; fresh masks need entry participation.
        const bool mov_dual_domain =
            saved_mask_mov_defines_words(b, in, scalar_alu_result, source_is_mask(in.src[0]));
        const bool cselect_scalar_branch =
            valid_scc_read && in.fmt == Rdna2Format::SOP2 && in.opcode == 0x0b &&
            in.dst.value == 106 && !b.cselect_b64_low_only_pcs.contains(in.pc) &&
            !(source_is_mask(in.src[0]) && source_is_mask(in.src[1])) && scalar_alu_result;
        const bool logical_native_ballot =
            saved_mask_logical_defines_words(b, in, scalar_alu_result);
        const bool quadmask_native_ballot = exact_quadmask;
        const bool dual_domain_scalar_write =
            mov_dual_domain || cselect_scalar_branch || logical_native_ballot ||
            saved_mask_write_retains_words(b, in, mask_write) || quadmask_native_ballot ||
            b32_vcc_complete_scalar_pair || vcc_pack_scalar_pair ||
            (mask_bit_write && scalar_alu_result) || packet_raw_masks.contains(in.pc);
        if (dual_domain_scalar_write && valid_scc_read) {
            for (const auto& [base, width] : scalar_writes)
                for (uint32_t word = 0; word < width; ++word)
                    scalar_words.insert(base + static_cast<int>(word));
        } else {
            for (const auto& [base, width] : scalar_writes)
                for (uint32_t word = 0; word < width; ++word)
                    scalar_words.erase(base + static_cast<int>(word));
        }
    } else if (scc_value_read &&
               ((in.fmt != Rdna2Format::SOP1 && in.fmt != Rdna2Format::SOP2 &&
                 in.fmt != Rdna2Format::SOPK) ||
                (scalar_values && implicit_scalar_value) || exact_mask_reduction)) {
        for (const auto& [base, width] : scalar_writes)
            for (uint32_t word = 0; word < width; ++word)
                scalar_words.insert(base + static_cast<int>(word));
    } else {
        for (const auto& [base, width] : scalar_writes)
            for (uint32_t word = 0; word < width; ++word)
                scalar_words.erase(base + static_cast<int>(word));
    }
    // B32 VCC logicals have a separate mask-domain lowering. If either input lacks a MUST
    // scalar word, the emitter may take that path and erase its uint result. Never publish
    // a scalar fact merely because the architectural destination is one dword: dispatcher
    // Function variables contain zero placeholders for absent domains.
    if (b32_vcc_scalar_write && !b32_vcc_scalar_result) scalar_words.erase(in.dst.value);

    // SCC needs genuine sources or an exact wave vote. Its persisted variable has no
    // runtime validity tag, so a placeholder on any edge still poisons the CFG MUST join.
    if (in.fmt == Rdna2Format::SOPC) {
        scalar_scc = scalar_sources;
    } else if (in.fmt == Rdna2Format::SOP2) {
        const bool preserves_scc = in.opcode == kSop2OpcodeCselectB32 || in.opcode == 0x0bu ||
                                   in.opcode == kSop2OpcodeBfmB32 ||
                                   in.opcode == kSop2OpcodeBfmB64 || in.opcode == 0x26u ||
                                   (in.opcode >= 0x32u && in.opcode <= 0x36u);
        if (in.opcode == 0x04u || in.opcode == 0x05u)
            scalar_scc = scalar_scc && scalar_sources;
        else if (in.opcode == kSop2OpcodeBfeU64)
            scalar_scc = scalar_sources && in.dst.value != 126 && in.dst.value != 127;
        else if (!preserves_scc)
            // A B64 logical's SCC is a wave reduction. Two numbers into a VCC half are not:
            // every stage takes the numeric route, whose SCC is result != 0 (#2790, #2801).
            scalar_scc = scalar_sources && (mask_write < 0 || b32_vcc_complete_scalar_pair);
    } else if (in.fmt == Rdna2Format::SOP1) {
        // The shared list, less S_BITREPLICATE (this transfer never carried it), plus the
        // relative read: rdna2_movrels.cpp lowers it without touching SCC, and leaving it
        // out poisoned the SCC of a compare that ran before it (#4559).
        const bool preserves_scc = (sop1_opcode_leaves_scc_unmodified(in.opcode) &&
                                    in.opcode != kSop1OpcodeBitreplicateB64B32) ||
                                   in.opcode == kSop1OpcodeMovrelsB32;
        const bool saveexec =
            (in.opcode >= kSop1OpcodeAndSaveexecB64 && in.opcode <= kSop1OpcodeXnorSaveexecB64) ||
            in.opcode == kSop1OpcodeAndn1SaveexecB64 || in.opcode == kSop1OpcodeOrn1SaveexecB64;
        if (packet_wqm || numeric_wqm)
            scalar_scc = true;
        else if (in.opcode == kSop1OpcodeNotB32 || in.opcode == kSop1OpcodeAbsI32 ||
                 in.opcode == kSop1OpcodeBcnt0I32B32 || in.opcode == kSop1OpcodeBcnt1I32B32)
            scalar_scc = scalar_alu_result && !wave64_vcc_b32_mask_not;
        else if (in.opcode == kSop1OpcodeBcnt0I32B64)
            scalar_scc = scalar_sources;
        else if (in.opcode == kSop1OpcodeBcnt1I32B64)
            scalar_scc = scalar_sources || exact_mask_reduction;
        else if (saveexec)
            scalar_scc = b.is_fragment && initial.reads_scc && source_is_mask(in.src[0]);
        else if (in.opcode == kSop1OpcodeQuadmaskB64)
            scalar_scc = exact_quadmask;
        else if (!preserves_scc)
            scalar_scc = false;
    } else if (in.fmt == Rdna2Format::SOPK) {
        const bool writes_scc =
            (in.opcode >= kSopkOpcodeCmpkFirst && in.opcode <= kSopkOpcodeCmpkLast) ||
            in.opcode == kSopkOpcodeAddkI32;
        const bool preserves_scc =
            in.opcode == kSopkOpcodeMovkI32 || in.opcode == kSopkOpcodeCmovkI32 ||
            in.opcode == kSopkOpcodeMulkI32 || in.opcode == kSopkOpcodeSetregB32 ||
            (in.opcode >= kSopkOpcodeWaitcntVscnt && in.opcode <= kSopkOpcodeWaitcntLgkmcnt);
        if (writes_scc)
            scalar_scc = implicit_scalar_source;
        else if (!preserves_scc)
            scalar_scc = false;
    }
    if (services.b64_mask_scc_vote_pcs.contains(in.pc) ||
        services.native_b32_mask_scc_vote_pcs.contains(in.pc) || writes_exact_wave_scc ||
        // Ballots give a compare of two masks its words, and route_b64_mask_logical votes.
        (mask_gives_words(b) &&
         ((in.fmt == Rdna2Format::SOP2 && sop2_is_b32_logical(in.opcode - 1u)) ||
          (in.fmt == Rdna2Format::SOPC && (in.opcode == 0x12u || in.opcode == 0x13u))) &&
         source_is_mask(in.src[0]) && source_is_mask(in.src[1])))
        scalar_scc = true;
    for (const auto& [base, width] : scalar_writes)
        for (uint32_t word = 0; word < width; ++word) {
            m0_tokens.erase(base + static_cast<int>(word));
            readlane_words.erase(base + static_cast<int>(word));
        }
    if (m0_token_save || m0_token_copy) m0_tokens.insert(in.dst.value);
    if (in.fmt == Rdna2Format::VOP3 && in.opcode == 0x360)
        for (const auto& [base, width] : scalar_writes)
            for (uint32_t word = 0; word < width; ++word)
                readlane_words.insert(base + static_cast<int>(word));
    std::vector<int> vector_writes;
    for_each_possible_vector_write(in, registers.max_observable_vgpr,
                                   [&](int reg) { vector_writes.push_back(reg); });
    if (!b.is_compute && std::ranges::any_of(scalar_writes, [](const auto& write) {
            return write.first <= 124 && write.first + static_cast<int>(write.second) > 124;
        }))
        state.tags.addtid_m0 = constant_m0_write(in);
    if (track_spilled_halves)
        advance_spilled_mask_halves(halves, in, masks, registers.static_mask_keys, scalar_writes,
                                    vector_writes, mask_write);
    // The #5175 retry spills a half of a saved-mask instance as the pair's Bool: the high
    // half is typed MaskHi, and a reload of either half from such a slot is a proven half
    // published on emit_alu's EXEC-half alias route (below).
    int half = track_spilled_halves ? spilled_slot_half(halves, in) : -1;
    if (half >= 0 && !b.spilled_mask_bool_halves) {
        b.bool_halves_differ = true;
        half = -1;
    }
    const int slot_vgpr = in.opcode == 0x361 ? in.dst.value : in.src[0].value;
    const auto slot = slot_domains.find({slot_vgpr, in.src[1].value});
    const bool proven_reload =
        half >= 0 && in.opcode == 0x360 && slot != slot_domains.end() &&
        slot->second == (half ? SpillSlotDomain::MaskHi : SpillSlotDomain::MaskLo);
    if (record_compare && proven_reload) instance_half_readlane_pcs[in.pc] = half;
    if (mask_words) {
        std::set<int> no_masks, no_pairs;
        std::set<int> words;
        if (in.fmt == Rdna2Format::VOP3 && (in.opcode == 0x360 || in.opcode == 0x361)) {
            words = scalar_words;   // the others do not ask
            for (const int pair : masks) words.insert({pair, pair + 1});
        }
        advance_spill_slot_domains(slot_domains, in, {no_masks, no_pairs, words, readlane_words},
                                   slot_context, vector_writes, nullptr);
        if (in.fmt == Rdna2Format::VOP3 && in.opcode == 0x360) {
            if (words.contains(in.dst.value))
                scalar_words.insert(in.dst.value);
            else
                scalar_words.erase(in.dst.value);
        }
    } else if (b.is_compute)
        advance_spill_slot_domains(
            slot_domains, in, {masks, ambiguous, scalar_words, readlane_words}, slot_context,
            vector_writes, record_compare ? &tags.mask_writelane_pcs : nullptr, proven_reload);
    else if (b.is_fragment)
        advance_pixel_spill_slot_domains(slot_domains, in, masks, scalar_words, vector_writes);
    if (half == 1 && in.opcode == 0x361 &&
        slot_domains[{in.dst.value, in.src[1].value}] == SpillSlotDomain::Other) {
        slot_domains[{in.dst.value, in.src[1].value}] = SpillSlotDomain::MaskHi;
        if (record_compare) tags.mask_writelane_pcs.insert(in.pc);
        if (record_compare) tags.high_half_writelane_pcs.insert(in.pc);
    }
    type_portable_mask_slot(b, in, slot_domains);
    // The emitter stores a proved half as a Bool. Without this pc in the list the slot gets only a
    // data variable, and the half is lost at the end of the block.
    if (record_compare && in.fmt == Rdna2Format::VOP3 && in.opcode == 0x361) {
        const auto stored = slot_domains.find({in.dst.value, in.src[1].value});
        if (stored != slot_domains.end() && is_mask_domain(stored->second))
            tags.mask_writelane_pcs.insert(in.pc);
    }
    if (record_compare && in.fmt == Rdna2Format::SOPP && (in.opcode == 0x04 || in.opcode == 0x05) &&
        scalar_scc && written_scc)
        proofs.scc_branch.insert(in.pc);
    return true;
}

bool Wave64MaskFlow::advance_block(Wave64BlockFacts& state, uint32_t block, bool record_compare) {
    const uint32_t lo = blocks.starts[block];
    const uint32_t hi = block + 1 < blocks.starts.size() ? blocks.starts[block + 1] : UINT32_MAX;
    for (auto in = std::ranges::lower_bound(ins, lo, {}, &Rdna2Inst::pc);
         in != ins.end() && in->pc < hi; ++in) {
        if (in->is_end) continue;
        if (!advance(state, *in, record_compare)) return false;
    }
    return true;
}

std::set<int> intersection(const std::set<int>& x, const std::set<int>& y) {
    std::set<int> out;
    std::set_intersection(x.begin(), x.end(), y.begin(), y.end(), std::inserter(out, out.end()));
    return out;
}

// Meets `state` into `into`; returns whether `into` changed.
bool Wave64MaskFlow::join(Wave64BlockFacts& into, const Wave64BlockFacts& state) const {
    Wave64BlockFacts joined;
    const BlockTags &ours = into.tags, &theirs = state.tags;
    BlockTags& met = joined.tags;
    met.mask_pairs = intersection(ours.mask_pairs, theirs.mask_pairs);
    met.ambiguous_pairs = ours.ambiguous_pairs;
    for (int base : ours.mask_pairs)
        if (!theirs.mask_pairs.contains(base)) met.ambiguous_pairs.insert(base);
    for (int base : theirs.mask_pairs)
        if (!ours.mask_pairs.contains(base)) met.ambiguous_pairs.insert(base);
    met.ambiguous_pairs.insert(theirs.ambiguous_pairs.begin(), theirs.ambiguous_pairs.end());
    for (int base : met.ambiguous_pairs) met.mask_pairs.erase(base);
    if (mask_words)
        join_words(met, ours, theirs);
    else
        met.scalar_words = intersection(ours.scalar_words, theirs.scalar_words);
    joined.m0_tokens = intersection(into.m0_tokens, state.m0_tokens);
    joined.readlane_words = into.readlane_words;
    joined.readlane_words.insert(state.readlane_words.begin(), state.readlane_words.end());
    joined.halves = into.halves;
    meet_spilled_mask_halves(joined.halves, state.halves);
    met.slot_domains = ours.slot_domains;
    meet_spill_slot_domains(met.slot_domains, theirs.slot_domains);
    met.scalar_scc = ours.scalar_scc && theirs.scalar_scc;
    if (ours.addtid_m0 == theirs.addtid_m0) met.addtid_m0 = ours.addtid_m0;
    if (joined == into) return false;
    into = std::move(joined);
    return true;
}

bool Wave64MaskFlow::run() {
    seed();
    // The earliest block first: it is visited once its other predecessors have been, and the
    // blocks behind it are not walked with facts that it is about to change.
    std::set<uint32_t> pending{0};
    while (!pending.empty()) {
        const uint32_t block = *pending.begin();
        pending.erase(pending.begin());
        Wave64BlockFacts state = facts.in[block];
        if (!advance_block(state, block, /*record_compare*/ false)) return false;
        for (uint32_t successor : blocks.successors[block]) {
            if (!facts.reachable[successor]) {
                facts.reachable[successor] = true;
                facts.in[successor] = state;
                if (mask_words) join_words(facts.in[successor].tags, state.tags, state.tags);
                pending.insert(successor);
            } else if (join(facts.in[successor], state)) {
                pending.insert(successor);
            }
        }
    }
    // No case runs before the first block, so it takes each pair in the form the launch has.
    if (mask_words) {
        const BlockTags& front = facts.in.front().tags;
        const bool same_form =
            std::ranges::all_of(front.mask_pairs,
                                [&](int base) {
                                    return base == 106 ? initial.vcc != 0
                                                       : initial.sreg_bool.contains(base);
                                }) &&
            std::ranges::all_of(front.scalar_words, [&](int word) {
                const bool in_mask = initial.sreg_bool.contains(word) ||
                                     initial.sreg_bool.contains(word - 1) ||
                                     ((word == 106 || word == 107) && initial.vcc != 0);
                return !in_mask || initial.sreg.contains(word);
            });
        if (!same_form) return reject_cfg(b, blocks.starts.front(), "mask-form-at-the-launch");
    }
    for (uint32_t block = 0; block < blocks.starts.size(); ++block) {
        if (!facts.reachable[block]) continue;
        Wave64BlockFacts state = facts.in[block];
        if (!advance_block(state, block, /*record_compare*/ true)) return false;
    }
    for (const auto& [pc, half] : instance_half_readlane_pcs)
        tags.readlane_half_for_pc.emplace(pc, half);
    return true;
}

}   // namespace

bool writes_vcc_word_as_scalar(const Rdna2Inst& in) {
    return is_wave64_vcc_lo_scalar_cselect(in) || is_wave64_vcc_lo_cselect_reading_vcc_hi(in) ||
           (in.fmt == Rdna2Format::SOP2 && (in.dst.value == 106 || in.dst.value == 107) &&
            in.opcode >= 0x0e && in.opcode <= 0x1c && (in.opcode & 1u) == 0);
}

bool solve_wave64_mask_facts(const SpirvCompute& b, const DispatchRequest& request,
                             const RegState& initial, const ServiceRecognizers& recognize,
                             const ComputeDppQuadOrService& quad_or,
                             const PacketRawMasks& packet_raw_masks, DispatchPlan& plan,
                             const GuestWordValidity* guest, Wave64Solution& solution) {
    const auto& ins = request.ins;
    solution.in.resize(plan.blocks.starts.size());
    solution.reachable.resize(plan.blocks.starts.size(), false);
    // Type spill reloads as emit_alu did. Wave64 reload destinations also have Bool variables,
    // whose presence alone cannot prove a slot's domain (rdna2_spill_slot_domain.hpp).
    plan.tags.spill_mask_keys = plan.registers.static_mask_keys;
    for (const auto& in : ins) {
        if (in.is_end) break;
        if (b.is_compute && b.wave_size == 64 && in.fmt == Rdna2Format::VOP3 &&
            in.opcode == 0x360 && in.dst.value <= 105)
            plan.tags.spill_mask_keys.insert(in.dst.value);
    }
    if ((!b.is_compute && !b.is_fragment) || b.wave_size != 64 || plan.blocks.starts.empty())
        return true;
    return Wave64MaskFlow(b, request, initial, recognize, quad_or, packet_raw_masks, plan, *guest,
                          solution)
        .run();
}

}   // namespace prosper::gpu::dispatcher
