// Constant-lane V_WRITELANE spill slots across structured joins; see rdna2_lane_slot_carry.hpp.
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"
#include "gpu/recompiler/rdna2_lane_slot_carry.hpp"

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace prosper::gpu {
namespace {

constexpr uint32_t kOpWritelane = 0x361;
constexpr uint32_t kOpReadlane = 0x360;

bool constant_lane_writelane(const Rdna2Inst& in) {
    return !in.is_end && in.fmt == Rdna2Format::VOP3 && in.opcode == kOpWritelane &&
           in.src[1].kind == OperandKind::InlineInt && in.src[1].value >= 0 &&
           in.src[1].value <= 63;
}

// A source emit_alu always spills into the mask domain: EXEC or VCC, or a proven Wave64 half
// alias. An SGPR source is a mask only when it holds a saved mask at emission time, which no
// static scan can see; such a slot starts in the data domain and finish/patch handle a mismatch.
bool static_mask_source(const SpirvCompute& b, const Rdna2Inst& in) {
    const int source = in.src[0].value;
    return source == 106 || source == 107 || source == 126 || source == 127 ||
           b.wave64_mask_writelane_alias_pcs.contains(in.pc);
}

const uint32_t* find_slot(const std::unordered_map<int, std::unordered_map<int, uint32_t>>& slots,
                          int vgpr, int lane) {
    const auto v = slots.find(vgpr);
    if (v == slots.end()) return nullptr;
    const auto l = v->second.find(lane);
    return l == v->second.end() ? nullptr : &l->second;
}

void erase_slot(std::unordered_map<int, std::unordered_map<int, uint32_t>>& slots, int vgpr,
                int lane) {
    const auto v = slots.find(vgpr);
    if (v == slots.end()) return;
    v->second.erase(lane);
    if (v->second.empty()) slots.erase(v);
}

// The edge ended this spill array: an ordinary write tombstoned it, or an earlier merge left it as
// an EMPTY array (see join_lane_slots). Its lanes hold values no slot names on that edge.
bool array_ended(const LaneSlotEdge& edge, int vgpr) {
    if (edge.invalidated.contains(vgpr)) return true;
    const auto data = edge.data.find(vgpr);
    return data != edge.data.end() && data->second.empty() && !edge.mask.contains(vgpr);
}

void set_slot(RegState& rs, int vgpr, int lane, bool mask, uint32_t value) {
    auto& keep = mask ? rs.vgpr_lane_mask_slots : rs.vgpr_lane_slots;
    auto& drop = mask ? rs.vgpr_lane_slots : rs.vgpr_lane_mask_slots;
    keep[vgpr][lane] = value;
    erase_slot(drop, vgpr, lane);
    rs.invalidated_vgpr_lane_slots.erase(vgpr);
}

}  // namespace

std::set<std::pair<int, int>> lane_slots_written(const std::vector<Rdna2Inst>& ins, uint32_t lo,
                                                 uint32_t hi) {
    std::set<std::pair<int, int>> written;
    for (const auto& in : ins) {
        if (in.is_end) break;
        if (in.pc < lo || in.pc >= hi || !constant_lane_writelane(in)) continue;
        written.insert({in.dst.value, in.src[1].value});
    }
    return written;
}

LaneSlotEdge LaneSlotEdge::of(const RegState& rs, uint32_t block) {
    LaneSlotEdge edge{
        rs.vgpr_lane_slots, rs.vgpr_lane_mask_slots, rs.invalidated_vgpr_lane_slots, block,
        rs.lds_addtid,      rs.lds_addtid_marks,     rs.lost_vgpr_lane_spills,       {}};
    for (const auto& [reg, value] : rs.vreg)
        if (value) edge.vectors.insert(reg);
    return edge;
}

namespace {
void join_addtid_slots(SpirvCompute& b, RegState& rs, const LaneSlotEdge& first,
                       const LaneSlotEdge& second) {
    rs.lds_addtid.clear();
    rs.lds_addtid_marks.clear();
    // CONFIDENCE: HIGH -- a graphics ADDTID reload must select the value of its actual incoming
    // edge. A path that never spilled the slot leaves it as the wave found its memory: whatever an
    // earlier wave stored, like a VGPR the launch does not load. It enters as an arbitrary word,
    // which a reader has to be proved independent of or admitted for by its origin. That needs a
    // path that did not write another slot over this one; otherwise the slot is dropped, and a
    // later reload refuses in emit_alu.
    // Ordered keys keep phi emission deterministic despite the emitter's unordered slot maps.
    std::set<uint64_t> addtid_keys;
    for (const LaneSlotEdge* edge : {&first, &second})
        for (const auto& [key, value] : edge->addtid) addtid_keys.insert(key);
    const auto word = [&](const LaneSlotEdge& edge,
                          uint64_t key) -> std::optional<std::pair<uint32_t, ScalarSourceMarks>> {
        if (const auto held = edge.addtid.find(key); held != edge.addtid.end()) {
            const auto marks = edge.addtid_marks.find(key);
            if (!held->second || marks == edge.addtid_marks.end()) return std::nullopt;
            return std::pair{held->second, marks->second};
        }
        if (!addtid_never_spilled(b, key)) return std::nullopt;
        for (const auto& [other, value] : edge.addtid)
            if (addtid_slots_overlap(b, key, other)) return std::nullopt;
        return std::pair{b.uconst(0), unspilled_addtid_marks()};
    };
    for (uint64_t key : addtid_keys) {
        auto from_first = word(first, key);
        const auto from_second = word(second, key);
        if (!from_first || !from_second) {
            b.separate_addtid_spills = false;   // absent from here on, though spilled
            continue;
        }
        const uint32_t a = from_first->first, c = from_second->first;
        rs.lds_addtid[key] = a == c ? a : b.emit_phi_2way(b.t_u32, a, first.block, c, second.block);
        union_source_marks(from_first->second, from_second->second);
        rs.lds_addtid_marks[key] = std::move(from_first->second);
    }
}

// A loop header may use its seed proof before the back edge has been emitted. Refuse if the
// back edge would weaken it: that would make a later iteration consume an unproved word.
bool same_addtid_proof(const ScalarSourceMarks& a, const ScalarSourceMarks& c) {
    return a.placeholder == c.placeholder && a.hard == c.hard &&
           a.blanket_roots == c.blanket_roots && a.outside_exec == c.outside_exec &&
           a.scoped_complete_word == c.scoped_complete_word &&
           a.scoped_blanket_roots == c.scoped_blanket_roots && a.arbitrary == c.arbitrary &&
           a.spilled_exec == c.spilled_exec;
}
}   // namespace

void join_lane_slots(SpirvCompute& b, RegState& rs, const LaneSlotEdge& first,
                     const LaneSlotEdge& second, uint32_t branch_pc) {
    join_addtid_slots(b, rs, first, second);
    std::map<int, std::set<int>> lanes;   // ordered: deterministic phi emission
    for (const LaneSlotEdge* edge : {&first, &second})
        for (const auto* slots : {&edge->data, &edge->mask})
            for (const auto& [vgpr, by_lane] : *slots)
                if (by_lane.empty())
                    lanes[vgpr];
                else
                    for (const auto& kv : by_lane) lanes[vgpr].insert(kv.first);
    rs.vgpr_lane_slots.clear();
    rs.vgpr_lane_mask_slots.clear();
    rs.invalidated_vgpr_lane_slots = first.invalidated;
    rs.invalidated_vgpr_lane_slots.insert(second.invalidated.begin(), second.invalidated.end());
    rs.lost_vgpr_lane_spills = first.lost;
    rs.lost_vgpr_lane_spills.insert(second.lost.begin(), second.lost.end());
    for (const auto& [vgpr, lane_set] : lanes) {
        // An EMPTY spill array is how a merge says "a spill array whose lanes no slot names": the
        // VGPR's vector value is gone on the slot edge (V_WRITELANE erased it), and the slot values
        // are gone on the other. operand_bits refuses an ordinary read of a spill array and
        // V_READLANE refuses a missing lane, so every later read of it refuses.
        auto& data_lanes = rs.vgpr_lane_slots[vgpr];
        // One edge ended this spill array (an ordinary write, or an earlier such merge). Its lanes
        // hold vector data there, which no slot can stand for.
        if (array_ended(first, vgpr) || array_ended(second, vgpr)) {
            rs.invalidated_vgpr_lane_slots.erase(vgpr);
            continue;
        }
        for (int lane : lane_set) {
            const uint32_t* d1 = find_slot(first.data, vgpr, lane);
            const uint32_t* m1 = find_slot(first.mask, vgpr, lane);
            const uint32_t* d2 = find_slot(second.data, vgpr, lane);
            const uint32_t* m2 = find_slot(second.mask, vgpr, lane);
            if ((d1 && m2) || (m1 && d2)) {
                // Data on one edge and a mask on the other has no single phi type. The slot is
                // often dead here (an EXEC spill reusing a lane); drop it, so only a reload after
                // the merge refuses -- visibly, as "slot never written".
                log_recompile_diagnostic(b.diagnostic, "lane-slot-join", "consequent",
                                         "lane slot v%d[%d] is data on one edge and a mask on the "
                                         "other at the merge of branch pc=%u: dropped",
                                         vgpr, lane, branch_pc);
                continue;
            }
            const auto vector_there = [&](const LaneSlotEdge& edge) {
                return edge.vectors.contains(vgpr) && !edge.data.contains(vgpr) &&
                       !edge.mask.contains(vgpr);
            };
            if ((!d1 && !m1 && vector_there(first)) || (!d2 && !m2 && vector_there(second))) {
                // The lane of the vector is the guest's word there, and no slot has it.
                log_recompile_diagnostic(b.diagnostic, "lane-slot-join", "consequent",
                                         "lane slot v%d[%d] is a lane of a vector on one edge at "
                                         "the merge of branch pc=%u: dropped",
                                         vgpr, lane, branch_pc);
                continue;
            }
            const bool mask = m1 || m2;
            const uint32_t* v1 = mask ? m1 : d1;
            const uint32_t* v2 = mask ? m2 : d2;
            // An edge that never wrote the lane has nothing there that the guest could know.
            const uint32_t placeholder = mask ? b.bfalse() : b.uconst(0);
            const uint32_t a = v1 ? *v1 : placeholder;
            const uint32_t c = v2 ? *v2 : placeholder;
            const uint32_t joined = a == c ? a
                                           : b.emit_phi_2way(mask ? b.t_bool : b.t_u32, a,
                                                             first.block, c, second.block);
            if (mask)
                rs.vgpr_lane_mask_slots[vgpr][lane] = joined;
            else
                data_lanes[lane] = joined;
            // The placeholder is a FABRICATED word on its edge, exactly like an SGPR absent on one
            // edge (merge_edge_word_fabricated): a consumer that projects scalar data onto lanes
            // must refuse it (#4725). The edges' own marks were already joined.
            if (!v1 || !v2) {
                rs.lane_slot_merge_placeholder.insert({vgpr, lane});
                rs.lane_slot_loop_blanket.erase({vgpr, lane});
            }
        }
        // `data_lanes` stays even when empty: a reload of a dropped lane must find the array and
        // refuse ("slot never written"), not fall through to a shuffle of the VGPR's placeholder.
    }
}

namespace {
// Gives the slots that only the loop body spills the word they have before it. A surrounding loop
// has done this for its whole body, so a slot still absent there is one it could not name.
void seed_body_spills(SpirvCompute& b, RegState& rs, const std::vector<Rdna2Inst>& ins,
                      uint32_t header_pc, uint32_t backedge_pc) {
    if (!b.separate_addtid_spills || loop_surrounds(ins, header_pc)) return;
    std::optional<uint32_t> entry;
    if (const auto m0 = rs.sreg.find(124); m0 != rs.sreg.end())
        if (uint32_t value = 0; b.uconst_literal(m0->second, &value)) entry = value;
    const auto m0 = constant_m0_in(ins, header_pc, backedge_pc, entry);
    if (!m0) return;
    for (const auto& in : ins) {
        if (in.pc < header_pc || in.pc >= backedge_pc || in.fmt != Rdna2Format::DS ||
            in.opcode != kDsOpcodeWriteAddtidB32)
            continue;
        const uint64_t key = addtid_slot_key(b.uconst(*m0), in.literal);
        const bool overlapped = std::ranges::any_of(rs.lds_addtid, [&](const auto& slot) {
            return addtid_slots_overlap(b, key, slot.first);
        });
        if (overlapped) continue;   // held already, or spilled through another M0
        rs.lds_addtid[key] = b.uconst(0);
        rs.lds_addtid_marks[key] = unspilled_addtid_marks();
    }
}
// The slots a V_READLANE of the loop can read with the value they had at the header: no V_WRITELANE of
// the same iteration is on every way to it. Slots are only ever written, never forgotten, so an inner
// back edge adds nothing to what the ways into its loop agree on, and one pass in program order does.
std::set<std::pair<int, int>> slots_read_at_header(const std::vector<Rdna2Inst>& ins,
                                                   uint32_t header_pc, uint32_t backedge_pc) {
    using Slots = std::set<std::pair<int, int>>;
    std::map<uint32_t, Slots> written_at;
    const auto arrive = [&](uint32_t pc, const Slots& written) {
        const auto [there, first] = written_at.try_emplace(pc, written);
        if (!first)
            std::erase_if(there->second, [&](const auto& slot) { return !written.contains(slot); });
    };
    Slots result, written;
    bool falls_through = true;
    for (const auto& in : ins) {
        if (in.pc < header_pc) continue;
        if (in.is_end || in.pc >= backedge_pc) break;
        if (in.pc > header_pc && falls_through) arrive(in.pc, written);
        const auto here = written_at.find(in.pc);
        // Where no forward edge arrives, nothing is known to be written.
        written = here == written_at.end() ? Slots{} : here->second;
        falls_through = true;
        if (constant_lane_writelane(in)) written.insert({in.dst.value, in.src[1].value});
        if (in.fmt == Rdna2Format::VOP3 && in.opcode == kOpReadlane &&
            in.src[1].kind == OperandKind::InlineInt &&
            !written.contains({in.src[0].value, in.src[1].value}))
            result.insert({in.src[0].value, in.src[1].value});
        if (in.fmt != Rdna2Format::SOPP || !sopp_opcode_is_direct_branch(in.opcode)) continue;
        arrive(scalar_branch_target(in), written);
        falls_through = in.opcode != 0x02;   // s_branch
    }
    return result;
}
}   // namespace

void LaneSlotLoopCarry::open(SpirvCompute& b, RegState& rs, const std::vector<Rdna2Inst>& ins,
                             uint32_t header_pc, uint32_t backedge_pc, uint32_t preheader) {
    header_pc_ = header_pc;
    slots_.clear();
    addtid_slots_.clear();
    // CONFIDENCE: HIGH -- existing graphics spills are loop-carried SSA state, including on a
    // zero-trip exit. Ordered keys keep phi emission deterministic. A slot first written in the
    // body enters as what the wave found in its memory; where that is not known to be so, it has no
    // seed and cannot become available on the zero-trip edge.
    seed_body_spills(b, rs, ins, header_pc, backedge_pc);
    std::set<uint64_t> addtid_keys;
    for (const auto& [key, value] : rs.lds_addtid) addtid_keys.insert(key);
    for (uint64_t key : addtid_keys) {
        const auto marks = rs.lds_addtid_marks.find(key);
        if (marks == rs.lds_addtid_marks.end() || !rs.lds_addtid.at(key)) {
            rs.lds_addtid.erase(key);
            rs.lds_addtid_marks.erase(key);
            b.separate_addtid_spills = false;
            continue;
        }
        size_t patch = 0;
        const auto phi = b.emit_phi2(b.t_u32, rs.lds_addtid.at(key), preheader, patch);
        addtid_slots_.push_back({key, phi, patch, marks->second, {}});
        rs.lds_addtid[key] = phi;
    }
    std::map<std::pair<int, int>, bool> statically_mask;
    read_at_header_ = slots_read_at_header(ins, header_pc, backedge_pc);
    for (const auto& in : ins) {
        if (in.is_end) break;
        if (in.pc < header_pc || in.pc >= backedge_pc || !constant_lane_writelane(in)) continue;
        const std::pair<int, int> key{in.dst.value, in.src[1].value};
        const bool mask = static_mask_source(b, in);
        const auto [it, inserted] = statically_mask.emplace(key, mask);
        if (!inserted) it->second = it->second && mask;
    }
    ir::cfg::LaneSlotSet keys;
    for (const auto& entry : statically_mask) keys.insert(entry.first);
    if (placement_) {
        const ir::cfg::LoopPlacement* placed = placement_->loop_at(header_pc);
        ir::cfg::take_placed_if_equal(placed ? &placed->lane_slots : nullptr, header_pc, keys);
    }
    for (const auto& key : keys) {
        const auto guess = statically_mask.find(key);
        const bool mask_guess = guess != statically_mask.end() && guess->second;
        const auto [vgpr, lane] = key;
        const uint32_t* data = find_slot(rs.vgpr_lane_slots, vgpr, lane);
        const uint32_t* mask = find_slot(rs.vgpr_lane_mask_slots, vgpr, lane);
        const bool is_mask = mask ? true : (data ? false : mask_guess);
        const bool seeded = data || mask;
        const uint32_t seed = mask ? *mask : (data ? *data : (is_mask ? b.bfalse() : b.uconst(0)));
        size_t patch = 0;
        const uint32_t phi = b.emit_phi2(is_mask ? b.t_bool : b.t_u32, seed, preheader, patch);
        set_slot(rs, vgpr, lane, is_mask, phi);
        slots_.push_back({vgpr, lane, is_mask, phi, patch, phi, seed, seeded, false,
                          !seeded || preheader_marks_.contains(key), true});
    }
}

void LaneSlotLoopCarry::record_check(const RegState& rs) {
    addtid_check_.addtid = rs.lds_addtid;
    addtid_check_.addtid_marks = rs.lds_addtid_marks;
    for (Slot& slot : slots_) {
        const uint32_t* value = find_slot(slot.mask ? rs.vgpr_lane_mask_slots : rs.vgpr_lane_slots,
                                          slot.vgpr, slot.lane);
        // The condition region may itself end the lifetime or switch the domain; the exit then
        // carries no slot value this record can name.
        slot.at_check = value ? *value : 0u;
    }
}

bool LaneSlotLoopCarry::patch_backedge(SpirvCompute& b, const RegState& rs, uint32_t cont) {
    for (auto& slot : addtid_slots_) {
        const auto value = rs.lds_addtid.find(slot.key);
        const auto marks = rs.lds_addtid_marks.find(slot.key);
        auto meet = slot.seed_marks;
        if (marks != rs.lds_addtid_marks.end()) union_source_marks(meet, marks->second);
        if (value == rs.lds_addtid.end() || !value->second || marks == rs.lds_addtid_marks.end() ||
            !same_addtid_proof(meet, slot.seed_marks)) {
            log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                     "ADDTID loop back edge loses its header source proof "
                                     "(header pc=%u)",
                                     header_pc_);
            return false;
        }
        b.patch_phi(slot.patch, value->second, cont);
        slot.backedge_marks = marks->second;
    }
    for (Slot& slot : slots_) {
        const uint32_t* same = find_slot(slot.mask ? rs.vgpr_lane_mask_slots : rs.vgpr_lane_slots,
                                         slot.vgpr, slot.lane);
        if (same) {
            b.patch_phi(slot.patch, *same, cont);
            slot.backedge_marked = rs.lane_slot_merge_placeholder.contains({slot.vgpr, slot.lane});
            continue;
        }
        const bool other = find_slot(slot.mask ? rs.vgpr_lane_slots : rs.vgpr_lane_mask_slots,
                                     slot.vgpr, slot.lane) != nullptr;
        // Either the body ended the spill lifetime with an ordinary VGPR write, or it left the slot
        // in the other data/mask domain (a seeded slot that changed, or an unseeded one whose domain
        // the static scan could not predict). On the hardware the lane then holds a value no slot
        // names -- a V_READLANE of an ordinary VGPR lane is legitimate code -- so a later
        // iteration's reload must not see the seed. Refuse when a reload can see what the slot had at
        // the header; otherwise the phi is unobserved inside the loop, and the seed (which the preheader makes
        // dominate this block) closes it.
        if (read_at_header_.contains({slot.vgpr, slot.lane})) {
            log_recompile_diagnostic(
                b.diagnostic, "recompile-reject", "terminal",
                "lane slot v%d[%d] is reloaded in the loop but the body %s "
                "(header pc=%u)",
                slot.vgpr, slot.lane,
                other ? "leaves it in the other domain" : "ends its spill lifetime", header_pc_);
            return false;
        }
        b.patch_phi(slot.patch, slot.seed, cont);
        slot.uncarried = true;
    }
    return true;
}

LaneSlotLoopCarry::LaneSlotLoopCarry(const RegState& rs)
    : preheader_marks_(rs.lane_slot_merge_placeholder) {}

LaneSlotLoopCarry::LaneSlotLoopCarry(const RegState& rs, const ir::cfg::StatePlacement& placement)
    : preheader_marks_(rs.lane_slot_merge_placeholder), placement_(&placement) {}

void LaneSlotLoopCarry::refine_exit_marks(RegState& rs) const {
    for (const Slot& slot : slots_) {
        if (slot.uncarried || slot.at_check != slot.phi) continue;
        if (slot.seed_marked || slot.backedge_marked)
            rs.lane_slot_merge_placeholder.insert({slot.vgpr, slot.lane});
        else {
            rs.lane_slot_merge_placeholder.erase({slot.vgpr, slot.lane});
            rs.lane_slot_loop_blanket.erase({slot.vgpr, slot.lane});
        }
    }
}

bool LaneSlotLoopCarry::finish_exit(SpirvCompute& b, RegState& rs, bool body_edge,
                                    uint32_t check_end, uint32_t body_end) const {
    LaneSlotEdge check = addtid_check_;
    for (const auto& slot : addtid_slots_) {
        const auto value = check.addtid.find(slot.key);
        if (value != check.addtid.end() && value->second == slot.phi)
            union_source_marks(check.addtid_marks.at(slot.key), slot.backedge_marks);
    }
    if (body_edge) {
        LaneSlotEdge body;
        body.block = body_end;
        body.addtid = rs.lds_addtid;
        body.addtid_marks = rs.lds_addtid_marks;
        check.block = check_end;
        join_addtid_slots(b, rs, check, body);
    } else {
        rs.lds_addtid = std::move(check.addtid);
        rs.lds_addtid_marks = std::move(check.addtid_marks);
    }
    struct Exit {
        const Slot* slot;
        uint32_t value;
    };
    std::vector<Exit> exits;
    for (const Slot& slot : slots_) {
        if (slot.uncarried || !slot.at_check) continue;
        uint32_t value = slot.at_check;
        if (body_edge) {
            const uint32_t* from_body = find_slot(
                slot.mask ? rs.vgpr_lane_mask_slots : rs.vgpr_lane_slots, slot.vgpr, slot.lane);
            if (!from_body) {
                log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                         "lane slot v%d[%d] has no %s on the loop's break edge "
                                         "(header pc=%u)",
                                         slot.vgpr, slot.lane, slot.mask ? "mask" : "value",
                                         header_pc_);
                return false;
            }
            if (*from_body != value)
                value = b.emit_phi_2way(slot.mask ? b.t_bool : b.t_u32, value, check_end,
                                        *from_body, body_end);
        }
        exits.push_back({&slot, value});
    }
    for (const Exit& exit : exits)
        set_slot(rs, exit.slot->vgpr, exit.slot->lane, exit.slot->mask, exit.value);
    // A slot the condition region left unnamed, or the body left uncarried, has no value on the
    // exit edge that dominates the merge: on a zero-trip exit it still holds its pre-loop value,
    // after a trip it holds whatever the body left. Drop the lane but keep the spill array, EMPTY
    // if nothing else is left (the if-merge convention): erasing the array would let a later
    // V_READLANE shuffle the VGPR's tracked vector value, which is a placeholder on the zero-trip
    // path. operand_bits refuses an ordinary read of the array and V_READLANE the missing lane.
    for (const Slot& slot : slots_) {
        if (!slot.uncarried && slot.at_check) continue;
        erase_slot(rs.vgpr_lane_slots, slot.vgpr, slot.lane);
        erase_slot(rs.vgpr_lane_mask_slots, slot.vgpr, slot.lane);
        rs.vgpr_lane_slots.try_emplace(slot.vgpr);
    }
    return true;
}

}   // namespace prosper::gpu
