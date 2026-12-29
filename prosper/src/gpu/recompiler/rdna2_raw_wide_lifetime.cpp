// rdna2_raw_wide_lifetime.cpp -- see rdna2_raw_wide_lifetime.hpp.
#include "gpu/recompiler/rdna2_raw_wide_lifetime.hpp"

namespace prosper::gpu {

bool RawWideLifetime::requires_backing() const {
    const auto blocked = [&](uint32_t pc, const char* kind) {
        backing_blocker_ = {pc, kind};
        return true;
    };
    if (first + static_cast<int>(words) > 106)
        return blocked(ins[start].pc, "destination-above-s105");
    std::vector<RawWideState> pending;
    VisitedLiveWords visited(ins.size());
    if (start + 1 < ins.size())
        pending.push_back({start + 1, static_cast<uint16_t>((1u << words) - 1u)});
    while (!pending.empty()) {
        const RawWideState state = pending.back();
        pending.pop_back();
        if (!state.live || state.index >= ins.size() || state.index == start) continue;
        if (!visited.insert(state.index, state.live)) continue;
        const Rdna2Inst& in = ins[state.index];
            // s_movrels_b32 is not in this set: reads_data below sees its source range.
        if (in.fmt == Rdna2Format::Unknown || !in.len_dwords ||
            rdna2_may_write_unnamed_register_or_leave_cfg(in))
            return blocked(in.pc, "unknown-or-indirect-control");
        if (in.is_end) continue;
        if (reads_data(in, state.live)) return blocked(in.pc, "data-read");
        const uint16_t live = kill_written_words(in, state.live);
        if (live && !enqueue_successors(in, state.index, live, pending))
            return blocked(in.pc, "unmodelled-control");
    }
    return false;
}

// NOLINTNEXTLINE(readability-function-size): moved whole, not grown.
bool RawWideLifetime::has_numeric_reader_or_uncertain_path() const {
    const auto blocked = [&](uint32_t pc, const char* kind) {
        numeric_blocker_ = {pc, kind};
        return true;
    };
        // Scalar data is MAY provenance (OR at joins). A separate MUST fact identifies exact
        // fresh mask roots used by the emitter's Bool consumers (AND at joins). A compare can
        // replace that Bool without proving that both physical scalar words were overwritten.
        // Keep the possible high-word numeric dependency alive for every ordinary data reader.
    struct State {
        size_t index;
        std::bitset<128> regs;
        bool scc;
        std::bitset<128> masks;
        std::bitset<ScalarSpillSlots::kMax> saved;   // MAY hold a derived word, as `regs`
    };
    if (start + 1 >= ins.size()) return false;
        // A destination that reaches past s105 loads VCC, M0 or EXEC themselves. Those are
        // read by instructions that never name them, and the walk below starts from an EXEC
        // that does not depend on the load; neither holds for such a load, so it is numeric
        // without a walk. requires_backing() already answers the same way.
    if (first + static_cast<int>(words) > 106)
        return blocked(ins[start].pc, "destination-above-s105");
    State initial{start + 1, {}, false, {}, {}};
    initial.masks = saved_exec_masks_at_load();
    initial.masks.set(126); // entry EXEC cannot depend on this subsequent, unreplayed load
    for (uint32_t word = 0; word < words; ++word)
        initial.regs.set(static_cast<size_t>(first) + word);
    std::vector<State> pending{initial};
    std::vector<std::array<std::bitset<128>, 2>> seen(ins.size());
    std::vector<std::array<std::bitset<128>, 2>> seen_masks(ins.size());
    std::vector<std::array<bool, 2>> seen_any(ins.size());
        // Both exist from the first save of a derived word.
    std::optional<ScalarSpillSlots> own_slots;
    std::optional<ScalarSpillSlots>& spill_slots = shared_slots_ ? *shared_slots_ : own_slots;
    std::vector<std::array<std::bitset<ScalarSpillSlots::kMax>, 2>> seen_saved;
    const auto mask_register = [](const Operand& operand) {
        if (operand.kind != OperandKind::SGPR && operand.kind != OperandKind::Special) return -1;
        return operand.value >= 0 &&
                       (operand.value <= 105 || operand.value == 106 || operand.value == 126)
                   ? operand.value
                   : -1;
    };
    const auto supported_compare = [](const Rdna2Inst& in) {
            // Match emit_alu's exact effective compare families. CMPX publishes EXEC only;
            // its SDST-shaped decoder field cannot manufacture a saved-mask lifetime.
        const uint32_t op = vopc_is_cmpx(in.opcode) ? in.opcode - 0x10u : in.opcode;
        return in.fmt == Rdna2Format::VOPC &&
               (op <= 0x0fu || (op >= 0x81u && op <= 0x86u) || op == 0x88u ||
                (op >= 0x89u && op <= 0x8fu) || (op >= 0xa1u && op <= 0xa6u) ||
                (op >= 0xa9u && op <= 0xaeu) || (op >= 0xc1u && op <= 0xc6u) ||
                (op >= 0xc8u && op <= 0xcfu) || (op >= 0xe1u && op <= 0xe6u) ||
                (op >= 0xe8u && op <= 0xefu));
    };
    // What an instruction does to a derived SCC. Replaces: SCC is rewritten, so it is derived
    // exactly when this instruction read something derived. Keeps: SCC is untouched. Unknown:
    // it may be either, and a taint has to survive that -- a write is assumed for what it
    // adds and not for what it would clear. The old rule cleared on "not known to keep",
    // which ended a compare-on-a-loaded-word at s_ff1_i32_b32, at the relative moves and at
    // two of the three SOP2 packs, all of which leave SCC alone.
    enum class SccEffect { Keeps, Replaces, Unknown };
    auto scc_effect = [](const Rdna2Inst& in) {
        if (in.fmt == Rdna2Format::SOPC) return SccEffect::Replaces;
        if (in.fmt == Rdna2Format::SOP1) {
            if (sop1_opcode_writes_scc(in.opcode)) return SccEffect::Replaces;
            return sop1_opcode_leaves_scc_unmodified(in.opcode) ? SccEffect::Keeps
                                                                : SccEffect::Unknown;
        }
        if (in.fmt == Rdna2Format::SOPK)
            return (in.opcode >= kSopkOpcodeCmpkFirst && in.opcode <= kSopkOpcodeCmpkLast) ||
                           in.opcode == kSopkOpcodeAddkI32
                       ? SccEffect::Replaces
                       : SccEffect::Keeps;
        if (in.fmt == Rdna2Format::SOP2) {
            // gfx10 SOP2: cselect reads SCC; BFM, MUL, the three packs and MUL_HI leave it.
            if (in.opcode == 0x0au || in.opcode == 0x0bu || in.opcode == kSop2OpcodeBfmB32 ||
                in.opcode == kSop2OpcodeBfmB64 || in.opcode == 0x26u ||
                (in.opcode >= 0x32u && in.opcode <= 0x36u))
                return SccEffect::Keeps;
            // add/sub/min/max, the logicals and shifts, BFE, ABSDIFF, LSHLn_ADD.
            if (in.opcode <= 0x09u || (in.opcode >= 0x0eu && in.opcode <= 0x23u) ||
                (in.opcode >= 0x27u && in.opcode <= 0x2au) || in.opcode == 0x2cu ||
                (in.opcode >= 0x2eu && in.opcode <= 0x31u))
                return SccEffect::Replaces;
            return SccEffect::Unknown;
        }
        return SccEffect::Keeps;
    };
    size_t processed = 0;
    while (!pending.empty()) {
        State state = pending.back();
        pending.pop_back();
        if ((!state.regs.any() && !state.scc && !state.saved.any()) || state.index >= ins.size())
            continue;
        // Control came back to the load itself. One descriptor is resolved per fetch PC, so
        // a load that can observe DIFFERENT bytes on a later execution cannot keep using the
        // first observation: that stays uncertain. A load that provably reads the same bytes
        // every time is handled below, once it has been walked like any other instruction.
        if (state.index == start && !replay_observes_same_bytes())
            return blocked(ins[start].pc, "load-re-executed");
        const size_t slot = state.scc ? 1u : 0u;
        if (seen_any[state.index][slot] && (state.regs & ~seen[state.index][slot]).none() &&
            (seen_saved.empty() || (state.saved & ~seen_saved[state.index][slot]).none()) &&
            (seen_masks[state.index][slot] & ~state.masks).none())
            continue;
        if (seen_any[state.index][slot])
            seen_masks[state.index][slot] &= state.masks;
        else
            seen_masks[state.index][slot] = state.masks;
        seen_any[state.index][slot] = true;
        seen[state.index][slot] |= state.regs;
        state.regs = seen[state.index][slot];
        if (!seen_saved.empty()) {
            seen_saved[state.index][slot] |= state.saved;
            state.saved = seen_saved[state.index][slot];
        }
        state.masks = seen_masks[state.index][slot];
        if (++processed > 32768) return blocked(ins[state.index].pc, "walk-budget");
        const Rdna2Inst& in = ins[state.index];
        if (in.fmt == Rdna2Format::Unknown || !in.len_dwords)
            return blocked(in.pc, "unknown-instruction");
        if (in.is_end) continue;
        // Indirect control, a subvector loop, or an M0-relative move. The range this used
        // to test for the last of those, 0x28..0x2a, is three B64 saveexec forms: they were
        // refused here for nothing, and the real relative moves were not refused at all.
        // s_movrels_b32 is not in this set either. It is an ordinary scalar derivation here:
        // source_width() gives it every register from its base up to s105, so a loaded word
        // in that range taints the destination, and a later numeric reader of the
        // destination stops the walk. It cannot end a derived SCC (scc_effect above), and its
        // index, M0, is never a derived word when control gets here: see
        // derived-value-enters-m0.
        if (rdna2_may_write_unnamed_register_or_leave_cfg(in))
            return blocked(in.pc, "unmodelled-control-or-relative-sgpr");

        if (state.scc && in.fmt == Rdna2Format::SOPP && (in.opcode == 0x04u || in.opcode == 0x05u))
            return blocked(in.pc, "scc-branch-on-derived-value");
        // Readers of VCC that never name it (#4527): the e32 select and carry-in forms and the
        // vccz/vccnz branches, the same list sgpr_dead_at_merge keeps. They consume the pair as
        // a lane mask, so they are harmless exactly when VCC IS one: a fresh compare into VCC,
        // or a transfer from an independent mask root, which is what masks[106] records. With
        // a derived word in the pair and no such fact, the "mask" is the load's own bytes --
        // `s_mov_b64 vcc, s[16:17]` straight after the load, then a select or a branch.
        //
        // Wave width does not enter into it. In Wave64 a fresh compare wrote both words. In
        // Wave32 it wrote only vcc_lo, a derived word may survive in vcc_hi, and these readers
        // do not look at vcc_hi there.
        if ((state.regs.test(106) || state.regs.test(107)) && !state.masks.test(106) &&
            ((in.fmt == Rdna2Format::VOP2 &&
              (in.opcode == 0x01u || (in.opcode >= 0x28u && in.opcode <= 0x2au))) ||
             (in.fmt == Rdna2Format::SOPP && (in.opcode == 0x06u || in.opcode == 0x07u))))
            return blocked(in.pc, "implicit-vcc-reader");
        if (in.fmt == Rdna2Format::SOPP && (in.opcode == 0x08u || in.opcode == 0x09u) &&
            !state.masks.test(126))
            return blocked(in.pc, "exec-branch-on-dependent-exec");
        const auto independent_mask = [&](const Operand& operand) {
            if (operand.kind == OperandKind::InlineInt)
                return operand.value == 0 || operand.value == -1;
            const int root = mask_register(operand);
            return root >= 0 && state.masks.test(static_cast<size_t>(root));
        };
        const bool mask_logical =
            in.fmt == Rdna2Format::SOP2 &&
            (in.opcode == 0x0fu || in.opcode == 0x11u || in.opcode == 0x13u || in.opcode == 0x15u ||
             in.opcode == 0x17u || in.opcode == 0x19u || in.opcode == 0x1bu || in.opcode == 0x1du);
        // The unary B64 mask transfers: S_MOV, S_NOT and S_WQM. From an independent mask each
        // produces an independent mask, and the emitter keeps all three in the Bool domain
        // (into VCC as well: all three update the VCC the branches read).
        // S_WQM is the one that matters: nearly every pixel shader opens with
        // `s_wqm_b64 exec, exec`, and while only S_MOV was listed, that instruction left EXEC
        // "dependent" for every load fetched ABOVE it -- the walk starts at the load with
        // EXEC independent, so a load below the prologue never saw it. For those early loads
        // no later compare counted as fresh and every consumer of a recycled pair was a
        // numeric reader (#4555: GTA V's V# loads at pc 4, above the prologue at pc 9).
        const bool mask_move = in.fmt == Rdna2Format::SOP1 &&
                               (in.opcode == kSop1OpcodeMovB64 || in.opcode == kSop1OpcodeNotB64 ||
                                in.opcode == kSop1OpcodeWqmB64);
        const bool mask_saveexec = in.fmt == Rdna2Format::SOP1 &&
                                   in.opcode >= kSop1OpcodeAndSaveexecB64 &&
                                   in.opcode <= kSop1OpcodeXnorSaveexecB64;
        const bool independent_transfer =
            mask_register(in.dst) >= 0 &&
            ((mask_logical && independent_mask(in.src[0]) && independent_mask(in.src[1])) ||
             (mask_move && independent_mask(in.src[0])) ||
             (mask_saveexec && independent_mask(in.src[0]) && state.masks.test(126)));
        const bool implicit_scc_read =
            state.scc &&
            ((in.fmt == Rdna2Format::SOP2 && (in.opcode == 0x04u || in.opcode == 0x05u ||
                                              in.opcode == 0x0au || in.opcode == 0x0bu)) ||
             (in.fmt == Rdna2Format::SOP1 &&
              (in.opcode == kSop1OpcodeCmovB32 || in.opcode == kSop1OpcodeCmovB64)) ||
             (in.fmt == Rdna2Format::SOPK && in.opcode == kSopkOpcodeCmovkI32));
        const uint32_t copy_words =
            in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB32   ? 1u
            : in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB64 ? 2u
                                                                            : 0u;
        const bool plain_copy =
            copy_words && in.dst.kind == OperandKind::SGPR &&
            (in.src[0].kind == OperandKind::SGPR || in.src[0].kind == OperandKind::Special);
        bool derived_read = implicit_scc_read;
        if (!plain_copy) {
            const uint32_t implicit = scalar_implicit_destination_read_width(in);
            for (uint32_t k = 0; k < implicit; ++k)
                if (in.dst.value >= 0 && in.dst.value + static_cast<int>(k) < 128 &&
                    state.regs.test(static_cast<size_t>(in.dst.value) + k))
                    derived_read = true;
            for (uint32_t source = 0; source < in.n_src; ++source) {
                const Operand& operand = in.src[source];
                // v_cndmask's condition was already exempt here when it is an independent
                // mask root. The carry-in of the three VOP3B add/sub-with-carry forms is the
                // same kind of operand: the emitter takes it as a Bool and refuses an
                // untracked one (rdna2_emit_alu.cpp), so from an independent root the Bool it
                // reads is the fresh compare's and no loaded word is observed.
                if (in.fmt == Rdna2Format::VOP3 && source == 2u &&
                    (in.opcode == 0x101u || (in.opcode >= 0x128u && in.opcode <= 0x12au)) &&
                    independent_mask(operand))
                    continue;
                if (operand.kind == OperandKind::Special && operand.value == 253) {
                    derived_read |= state.scc;
                    continue;
                }
                if ((operand.kind != OperandKind::SGPR &&
                     !(operand.kind == OperandKind::Special && operand.value >= 106 &&
                       operand.value <= 127)) ||
                    descriptor_source(in, source))
                    continue;
                for (uint32_t k = 0; k < source_width(in, source); ++k)
                    if (operand.value >= 0 && operand.value + static_cast<int>(k) < 128 &&
                        state.regs.test(static_cast<size_t>(operand.value) + k))
                        derived_read = true;
            }
        }
        // A save into a slot ends what the slot held; a reload gives the register the slot's word.
        bool reloads_derived = false;
        if (ScalarSpillSlots::is_save(in) && (derived_read || state.saved.any())) {
            if (!spill_slots) spill_slots.emplace(ins, width_);
            if (seen_saved.empty()) seen_saved.resize(ins.size());
            if (const auto saved_in = spill_slots->slot(in)) {
                state.saved.set(*saved_in, derived_read);
                derived_read = false;
            }
        } else if (ScalarSpillSlots::is_reload(in) && state.saved.any()) {
            const auto saved_in = spill_slots->slot(in);
            // A lane that this map does not know may be any of them.
            reloads_derived = !saved_in || state.saved.test(*saved_in);
        }
        const bool scalar_result = in.fmt == Rdna2Format::SOP1 || in.fmt == Rdna2Format::SOP2 ||
                                   in.fmt == Rdna2Format::SOPK;
        if (derived_read && !scalar_result && in.fmt != Rdna2Format::SOPC)
            return blocked(in.pc, "numeric-reader");
        if (derived_read && scalar_result &&
            (in.dst.kind != OperandKind::SGPR ||
             (in.fmt == Rdna2Format::SOPK && in.opcode == kSopkOpcodeSetregB32) ||
             rdna2_instruction_may_change_exec(in)) &&
            !independent_transfer)
            return blocked(in.pc, "derived-value-leaves-scalar-data");

        // Evaluate inputs before expiring overlapping roots. Both siblings are invalidated
        // conservatively: a saved Bool must never authorize a later physical data lifetime.
        const int compare_root = in.dst.value == 126 ? -1 : mask_register(in.dst);
        const bool fresh_compare = supported_compare(in) && !vopc_is_cmpx(in.opcode) &&
                                   compare_root >= 0 && !derived_read && state.masks.test(126);
        // The emitter narrows EXEC with CMPX's explicit comparison. Independent inputs
        // preserve an already independent EXEC, without overwriting SDST/VCC or proving
        // anything about their numeric high words.
        const bool independent_cmpx = supported_compare(in) && vopc_is_cmpx(in.opcode) &&
                                      !derived_read && state.masks.test(126);
        const bool fresh_exec =
            independent_cmpx ||
            (independent_transfer && (mask_saveexec || mask_register(in.dst) == 126));
        // The e32 add/sub-with-carry forms write their carry-out to VCC without naming it,
        // so no writer inventory reports it. The emitter builds it as it builds a compare
        // result, a Bool with the bit of an inactive lane written 0, out of the two operands,
        // the carry-in (the VCC it replaces) and EXEC. A derived operand has already stopped
        // the walk as a numeric reader, so VCC is kept as an independent root afterwards
        // only when it was one before and EXEC is one.
        // Only the compare was handled here, so a VCC that held a saved EXEC kept that fact
        // across a carry-out formed under an EXEC nothing vouched for (#4574); the pass that
        // seeds a load already ended the save there.
        const bool carry_out =
            in.fmt == Rdna2Format::VOP2 && in.opcode >= 0x28u && in.opcode <= 0x2au;
        const bool root_carry = carry_out && state.masks.test(126) && state.masks.test(106);
        for_each_scalar_write(in, [&](int base, uint32_t width) {
            for (uint32_t k = 0; k < width; ++k) {
                const int reg = base + static_cast<int>(k);
                if (reg >= 0 && reg < 128) state.masks.reset(static_cast<size_t>(reg));
                if (reg > 0 && reg <= 128) state.masks.reset(static_cast<size_t>(reg - 1));
            }
        });
        if ((in.fmt == Rdna2Format::VOPC && in.dst.value == 106 && !vopc_is_cmpx(in.opcode)) ||
            carry_out)
            state.masks.reset(106);
        if (rdna2_instruction_may_change_exec(in)) state.masks.reset(126);
        if (fresh_compare) state.masks.set(static_cast<size_t>(compare_root));
        if (root_carry) state.masks.set(106);
        if (independent_transfer) state.masks.set(static_cast<size_t>(mask_register(in.dst)));
        if (fresh_exec) state.masks.set(126);

        std::array<bool, 2> copied{};
        if (plain_copy)
            for (uint32_t k = 0; k < copy_words; ++k)
                copied[k] = (k == 0 && state.scc && in.src[0].kind == OperandKind::Special &&
                             in.src[0].value == 253) ||
                            (in.src[0].value >= 0 && in.src[0].value + static_cast<int>(k) < 128 &&
                             state.regs.test(static_cast<size_t>(in.src[0].value) + k));
        std::bitset<128> produced;
        const bool conditional_write =
            (in.fmt == Rdna2Format::SOP1 &&
             (in.opcode == kSop1OpcodeCmovB32 || in.opcode == kSop1OpcodeCmovB64)) ||
            (in.fmt == Rdna2Format::SOPK && in.opcode == kSopkOpcodeCmovkI32);
        const bool definite_scalar_write =
            !conditional_write &&
            (in.fmt == Rdna2Format::SOP1 || in.fmt == Rdna2Format::SOP2 ||
             in.fmt == Rdna2Format::SOPK || in.fmt == Rdna2Format::SMEM ||
             (in.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(in.opcode)) ||
             // The two lane reads write their SGPR whatever EXEC is. Only v_readlane was
             // listed, so a register v_readfirstlane had just replaced kept its old mark.
             (in.fmt == Rdna2Format::VOP1 && in.opcode == 0x02u) ||
             (in.fmt == Rdna2Format::VOP3 && in.opcode == 0x360u));
        for_each_scalar_write(
            in,
            [&](int base, uint32_t width) {
                for (uint32_t k = 0; k < width; ++k) {
                    const int reg = base + static_cast<int>(k);
                    if (reg < 0 || reg >= 128) continue;
                    if (definite_scalar_write) state.regs.reset(static_cast<size_t>(reg));
                    if (derived_read && scalar_result &&
                        (in.dst.kind == OperandKind::SGPR || independent_transfer) &&
                        base == in.dst.value)
                        produced.set(static_cast<size_t>(reg));
                }
            },
            /*wave32_one_word_masks*/ width_ != WaveWidth::Wave64);
        if (in.fmt == Rdna2Format::VOPC && in.dst.value == 106 && !vopc_is_cmpx(in.opcode)) {
            state.regs.reset(106);   // the guaranteed VCC low word at any width
            if (width_ == WaveWidth::Wave64) state.regs.reset(107);
        }
        state.regs |= produced;
        if (reloads_derived) {
            if (in.dst.value < 0 || in.dst.value > 105)
                return blocked(in.pc, "derived-value-leaves-scalar-data");
            state.regs.set(static_cast<size_t>(in.dst.value));
        }
        // The load itself, reached again round a back-edge, reading the same bytes as before
        // (checked on entry). It was processed like any other instruction on the way here:
        // its destination words were expired as a definite scalar write, and what it writes
        // now is the same observation this walk started from. Those words become derived
        // again and the walk runs to a fixed point -- MAY words only grow, and the MUST mask
        // roots have already been narrowed by everything executed on the way round, entry
        // EXEC included.
        // Every return to the load used to answer "uncertain". A per-light loop reloads its
        // V# from the resource table on each iteration and only ever hands it to
        // s_buffer_load as SBASE; that load then needed backing with no reader anywhere, as
        // soon as the cheaper walk above was unsure about one of its words.
        if (state.index == start)
            for (uint32_t word = 0; word < words; ++word)
                state.regs.set(static_cast<size_t>(first) + word);
        if (plain_copy)
            for (uint32_t k = 0; k < copy_words; ++k)
                if (copied[k] && in.dst.value >= 0 && in.dst.value + static_cast<int>(k) < 128)
                    state.regs.set(static_cast<size_t>(in.dst.value) + k);
        // M0 is read by instructions that never name it: the relative moves (s_movrels_b32
        // is walked through above, and v_movrels_b32 gets no special treatment here), the
        // LDS and append/consume forms, and s_sendmsg. A loaded word that reaches M0 is
        // consumed as a number by whichever of them runs next, and no operand scan can see
        // that, so it is counted here, where the word goes in.
        if (state.regs.test(124)) return blocked(in.pc, "derived-value-enters-m0");
        // EXEC is read by nearly everything and named by nothing: every lane write below
        // is predicated by it, and a compare run under it folds it into the mask it
        // produces. Every other way a derived word can reach EXEC is stopped above (the
        // scalar forms as derived-value-leaves-scalar-data, a v_cmpx on a derived operand as
        // numeric-reader), but a plain s_mov takes the copy path, where nothing is a reader.
        // It marked EXEC and went on, and the mark did nothing: the lanes written under
        // that EXEC were not readers, and a mask formed under it carried no mark at all, so
        // it could outlive the walk (#4574). So the copy itself is the numeric use, as it is
        // for M0.
        // A transfer from an independent root is not one. Its high word may still be the
        // load's on a 32-lane view, and the copy marks EXEC's accordingly, but what the
        // emitter installs is the root's Bool.
        if (plain_copy && !independent_transfer)
            for (uint32_t k = 0; k < copy_words; ++k)
                if (copied[k] && (in.dst.value + static_cast<int>(k) == 126 ||
                                  in.dst.value + static_cast<int>(k) == 127))
                    return blocked(in.pc, "derived-value-enters-exec");
        if (const SccEffect effect = scc_effect(in); effect == SccEffect::Replaces)
            state.scc = derived_read;
        else if (effect == SccEffect::Unknown)
            state.scc = state.scc || derived_read;
        if (!state.regs.any() && !state.scc && !state.saved.any()) continue;

        auto enqueue = [&](size_t next) {
            // MAY words grow and MUST mask roots shrink at joins, including backedges.
            // The finite worklist must converge within the cap above. A path back to the
            // load is followed like any other; the load re-derives its words above.
            pending.push_back({next, state.regs, state.scc, state.masks, state.saved});
        };
        if (in.fmt == Rdna2Format::SOPP && sopp_opcode_is_direct_branch(in.opcode)) {
            const int64_t target_pc = static_cast<int64_t>(in.pc) + in.len_dwords + in.simm16;
            if (target_pc < 0 || target_pc > UINT32_MAX)
                return blocked(in.pc, "branch-target-out-of-range");
            const auto target = by_pc.find(static_cast<uint32_t>(target_pc));
            if (target == by_pc.end()) {
                if (target_pc <= ins.back().pc)
                    return blocked(in.pc, "branch-target-mid-instruction");
            } else {
                enqueue(target->second);
            }
            if (in.opcode == kSoppOpcodeBranch) continue;
        } else if (in.fmt == Rdna2Format::SOPP && !sopp_is_noop(in) && in.opcode != 0x0au &&
                   in.opcode != 0x10u && in.opcode != 0x16u && in.opcode != 0x17u) {
            return blocked(in.pc, "unmodelled-control");
        }
        if (state.index + 1 < ins.size()) enqueue(state.index + 1);
    }
    return false;
}

bool RawWideLifetime::has_reader_after_bypassed_load(size_t entry) const {
    // CONFIDENCE: HIGH -- a read reached only by the bypass still sees its pre-load
    // definition. The CFG emitter writes Function storage only in executed writer blocks;
    // the structured emitter keeps the skipped edge's pre-branch state. Neither executes
    // this load on that edge. Refuse only when the same physical word can reach the reader
    // un-overwritten from BOTH the load and bypass paths; that is a real lifetime join.
    std::vector<uint16_t> loaded_live;
    if (!loaded_words_at_instructions(loaded_live)) return true;
    std::vector<RawWideState> pending{{entry, static_cast<uint16_t>((1u << words) - 1u)}};
    VisitedLiveWords visited(ins.size());
    while (!pending.empty()) {
        const RawWideState state = pending.back();
        pending.pop_back();
        if (!state.live || state.index >= ins.size()) continue;
        if (!visited.insert(state.index, state.live)) continue;
        if (visited.size() > 8192) return true;
        const Rdna2Inst& in = ins[state.index];
        if (in.fmt == Rdna2Format::Unknown || !in.len_dwords) return true;
        if (in.is_end) continue;
        const uint16_t joined_live = state.live & loaded_live[state.index];
        const uint32_t implicit = scalar_implicit_destination_read_width(in);
        if (implicit && overlaps(in.dst.value, implicit, joined_live)) return true;
        for (uint32_t source = 0; source < in.n_src; ++source) {
            const Operand& operand = in.src[source];
            if ((operand.kind == OperandKind::SGPR ||
                 (operand.kind == OperandKind::Special && operand.value >= 106 &&
                  operand.value <= 124)) &&
                overlaps(operand.value, source_width(in, source), joined_live))
                return true;
        }
        const uint16_t live = kill_written_words(in, state.live);
        if (live && !enqueue_successors(in, state.index, live, pending)) return true;
    }
    return false;
}

bool RawWideLifetime::loaded_words_at_instructions(std::vector<uint16_t>& live_at) const {
    live_at.assign(ins.size(), 0u);
    std::vector<RawWideState> pending;
    if (start + 1 < ins.size())
        pending.push_back({start + 1, static_cast<uint16_t>((1u << words) - 1u)});
    VisitedLiveWords visited(ins.size());
    while (!pending.empty()) {
        const RawWideState state = pending.back();
        pending.pop_back();
        if (!state.live || state.index >= ins.size() || state.index == start) continue;
        if (!visited.insert(state.index, state.live)) continue;
        if (visited.size() > 8192) return false;
        const Rdna2Inst& in = ins[state.index];
        if (in.fmt == Rdna2Format::Unknown || !in.len_dwords ||
            rdna2_may_write_unnamed_register_or_leave_cfg(in))
            return false;
        if (in.is_end) continue;
        live_at[state.index] |= state.live;
        const uint16_t live = kill_written_words(in, state.live);
        if (live && !enqueue_successors(in, state.index, live, pending)) return false;
    }
    return true;
}

bool RawWideLifetime::replay_observes_same_bytes() const {
    const Rdna2Inst& load = ins[start];
    if (load.src[1].kind != OperandKind::Special || load.src[1].value != 125 ||
        load.src[0].kind != OperandKind::SGPR || load.src[0].value < 0 ||
        load.src[0].value + 1 > 105)
        return false;
    for (const Rdna2Inst& in : ins) {
        if (in.fmt == Rdna2Format::Unknown || rdna2_may_write_guest_memory(in)) return false;
        if (rdna2_may_write_unnamed_register_or_leave_cfg(in)) return false;
        // An SMEM instruction that is not one of the ten plain loads has no entry in the
        // writer inventory at all (scalar_write_width answers 0), s_memtime's SDATA pair
        // included. None compiles today; refuse rather than rely on that.
        if (in.fmt == Rdna2Format::SMEM && !scalar_write_width(in)) return false;
        bool writes_base = false;
        for_each_scalar_write(in, [&](int base, uint32_t width) {
            if (base <= load.src[0].value + 1 && base + static_cast<int>(width) > load.src[0].value)
                writes_base = true;
        });
        if (writes_base) return false;
    }
    return true;
}

std::bitset<128> RawWideLifetime::saved_exec_masks_at_load() const {
    // Only actual mask saves, on every path that reaches this load from above, may seed its
    // Bool facts. Their value predates this load; no scalar bits, wave width or zero are
    // inferred.
    //
    // A MUST dataflow over the instructions before the load, run to a fixed point. It used
    // to be one forward pass that returned nothing at the first backward branch, so a loop
    // anywhere above a load cost it every seed; and it accepted a save only into s0..s104,
    // while compilers also park EXEC in VCC (`s_mov_b64 vcc, exec` ... `s_mov_b64 exec,
    // vcc` around a guarded sample). Both together kept a GTA V program on the owned-wave
    // path (#4555).
    //
    // The pass only sees instructions before the load, and ignores a branch that leaves
    // that range, as the sweep it replaces did. So a path that jumps over the load and
    // reaches it from below can arrive with a seeded pair holding something else. A seed
    // asserts one thing, that the pair does not depend on this load. On the first arrival
    // that holds outright: everything was written before the load ran. On a later arrival
    // it holds only as far as every value that depends on the load carries a mark while it
    // lives, because then a pair rewritten from such a value is a write the walk reaches,
    // and it drops the fact there. The one known way round that was a plain copy of loaded
    // words into EXEC: a compare run under that EXEC yields a mask with no mark, which
    // could be moved into a seeded pair after the walk had stopped and come back round a
    // loop as an independent EXEC (#4574). The walk now stops at that copy, and ends a
    // VCC-held root at a carry-out formed under an EXEC that is not one.
    std::vector<std::bitset<128>> incoming(start + 1);
    std::vector<bool> reached(start + 1);
    reached[0] = true;
    std::vector<size_t> pending{0};
    size_t steps = 0;
    while (!pending.empty()) {
        const size_t index = pending.back();
        pending.pop_back();
        if (index >= start) continue;   // the load is where the facts are read
        if (++steps > 65536) return {};
        const auto& in = ins[index];
        if (in.fmt == Rdna2Format::Unknown || !in.len_dwords ||
            rdna2_may_write_unnamed_register_or_leave_cfg(in))
            return {};
        auto masks = incoming[index];
        for_each_scalar_write(in, [&](int base, uint32_t width) {
            for (uint32_t k = 0; k < width; ++k) {
                const int reg = base + static_cast<int>(k);
                if (reg >= 0 && reg < 128) masks.reset(static_cast<size_t>(reg));
                if (reg > 0 && reg <= 128) masks.reset(static_cast<size_t>(reg - 1));
            }
        });
        // VCC has writers the explicit inventory does not report: a compare with the
        // implicit destination, and the carry-out of the e32 add/sub-with-carry forms.
        if ((in.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(in.opcode) && in.dst.value == 106) ||
            (in.fmt == Rdna2Format::VOP2 && in.opcode >= 0x28u && in.opcode <= 0x2au))
            masks.reset(106);
        if (in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB64 &&
            in.dst.kind == OperandKind::SGPR && in.dst.value >= 0 &&
            (in.dst.value <= 104 || in.dst.value == 106) &&
            in.src[0].kind == OperandKind::Special && in.src[0].value == 126)
            masks.set(static_cast<size_t>(in.dst.value));
        const auto enter = [&](size_t next) {
            if (next > start) return;
            const std::bitset<128> joined = reached[next] ? incoming[next] & masks : masks;
            if (reached[next] && joined == incoming[next]) return;
            incoming[next] = joined;
            reached[next] = true;
            pending.push_back(next);
        };
        if (in.is_end) continue;
        if (in.fmt == Rdna2Format::SOPP && sopp_opcode_is_direct_branch(in.opcode)) {
            const int64_t target_pc = static_cast<int64_t>(in.pc) + in.len_dwords + in.simm16;
            if (target_pc < 0 || target_pc > UINT32_MAX) return {};
            const auto target = by_pc.find(static_cast<uint32_t>(target_pc));
            if (target == by_pc.end()) {
                if (target_pc <= ins.back().pc) return {};
            } else {
                enter(target->second);
            }
            if (in.opcode == kSoppOpcodeBranch) continue;
        } else if (in.fmt == Rdna2Format::SOPP && !sopp_is_noop(in) && in.opcode != 0x0au &&
                   in.opcode != 0x10u && in.opcode != 0x16u && in.opcode != 0x17u)
            return {};
        enter(index + 1);
    }
    auto masks = reached[start] ? incoming[start] : std::bitset<128>{};
    // The load itself overwrites data and invalidates an overlapping saved pair.
    for_each_scalar_write(ins[start], [&](int base, uint32_t width) {
        for (uint32_t k = 0; k < width; ++k) {
            const int reg = base + static_cast<int>(k);
            if (reg >= 0 && reg < 128) masks.reset(static_cast<size_t>(reg));
            if (reg > 0 && reg <= 128) masks.reset(static_cast<size_t>(reg - 1));
        }
    });
    return masks;
}

bool RawWideLifetime::overlaps(int base, uint32_t width, uint16_t live) const {
    if (base < 0) return false;
    for (uint32_t word = 0; word < words; ++word) {
        const int reg = first + static_cast<int>(word);
        if ((live & (1u << word)) && base <= reg && reg < base + static_cast<int>(width))
            return true;
    }
    return false;
}

uint32_t RawWideLifetime::source_width(const Rdna2Inst& in, uint32_t source) const {
    if (in.fmt == Rdna2Format::MIMG) {
        if (source == 1) return 8;
        if (source == 2) return 4;
    }
    if ((in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF) && source == 1) return 4;
    if (in.fmt == Rdna2Format::SMEM && source == 0) return in.opcode >= 8u ? 4u : 2u;
    if (in.fmt == Rdna2Format::SOP1 || in.fmt == Rdna2Format::SOP2 || in.fmt == Rdna2Format::SOPC ||
        in.fmt == Rdna2Format::VOP3 || in.fmt == Rdna2Format::VOPC) {
        const uint32_t read =
            scalar_alu_source_words(in, source, width_ == WaveWidth::Wave32 ? 32u : 64u);
        return read == UINT32_MAX ? 0u : read;
    }
    return 1;
}

bool RawWideLifetime::reads_data(const Rdna2Inst& in, uint16_t live) const {
    const uint32_t implicit_width = scalar_implicit_destination_read_width(in);
    if (implicit_width && overlaps(in.dst.value, implicit_width, live)) return true;
    for (uint32_t source = 0; source < in.n_src; ++source) {
        const Operand& operand = in.src[source];
        if (operand.kind != OperandKind::SGPR &&
            !(operand.kind == OperandKind::Special && operand.value >= 106 && operand.value <= 124))
            continue;
        if (overlaps(operand.value, source_width(in, source), live) &&
            !descriptor_source(in, source))
            return true;
    }
    return false;
}

uint16_t RawWideLifetime::kill_written_words(const Rdna2Inst& in, uint16_t live) const {
    // The writer inventory reports MAY writes. A conditional move preserves the old
    // physical word when SCC=false, so it cannot end a MAY-loaded lifetime without a
    // separate predicate proof. Keep both B64 words live as well as the B32/MOVK word.
    if ((in.fmt == Rdna2Format::SOP1 &&
         (in.opcode == kSop1OpcodeCmovB32 || in.opcode == kSop1OpcodeCmovB64)) ||
        (in.fmt == Rdna2Format::SOPK && in.opcode == kSopkOpcodeCmovkI32))
        return live;
    for_each_scalar_write(
        in,
        [&](int base, uint32_t width) {
            if (base < 0) return;
            for (uint32_t word = 0; word < words; ++word)
                if (base <= first + static_cast<int>(word) &&
                    first + static_cast<int>(word) < base + static_cast<int>(width))
                    live &= static_cast<uint16_t>(~(1u << word));
        },
        /*wave32_one_word_masks*/ width_ != WaveWidth::Wave64);
    return live;
}

bool RawWideLifetime::enqueue_successors(const Rdna2Inst& in, size_t index, uint16_t live,
                                         std::vector<RawWideState>& pending) const {
    if (in.fmt == Rdna2Format::SOPP && sopp_opcode_is_direct_branch(in.opcode)) {
        const int64_t target_pc =
            static_cast<int64_t>(in.pc) + static_cast<int64_t>(in.len_dwords) + in.simm16;
        if (target_pc < 0 || target_pc > UINT32_MAX) return false;
        const auto target = by_pc.find(static_cast<uint32_t>(target_pc));
        if (target == by_pc.end()) {
            // A branch beyond the decoded program ends this path. A missing internal target
            // is unproven and cannot retain placeholder authority.
            if (target_pc <= ins.back().pc) return false;
        } else {
            pending.push_back({target->second, live});
        }
        if (in.opcode == kSoppOpcodeBranch) return true;
    } else if (in.fmt == Rdna2Format::SOPP && !sopp_is_noop(in) && in.opcode != 0x0au &&
               in.opcode != 0x10u && in.opcode != 0x16u && in.opcode != 0x17u) {
        // 0x10/0x16/0x17 have no register/control effect in the emitter. All other unknown
        // transfers might enter a reader outside this decoded path.
        return false;
    }
    if (index + 1 < ins.size()) pending.push_back({index + 1, live});
    return true;
}

}   // namespace prosper::gpu
