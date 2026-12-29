// exec_values.cpp -- EXEC value identities and their static relations; see exec_values.hpp and
// the "EXEC values" section of AGENTS.md.
#include "gpu/recompiler/ir/cfg/exec_values.hpp"

#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <iterator>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace prosper::gpu::ir::cfg {

int exec_mask_location(const Operand& operand) {
    if (operand.kind != OperandKind::SGPR && operand.kind != OperandKind::Special) return -1;
    if (operand.value == 126 || operand.value == 127) return kExecLocation;
    if (operand.value == 106 || operand.value == 107) return kVccLocation;
    if (operand.kind == OperandKind::SGPR && operand.value >= 0 && operand.value <= 105)
        return operand.value;
    return -1;
}

const char* exec_value_kind_name(ExecValue::Kind kind) {
    switch (kind) {
        case ExecValue::Kind::Entry: return "entry";
        case ExecValue::Kind::Write: return "write";
        case ExecValue::Kind::Phi: return "phi";
        case ExecValue::Kind::DispatchReload: return "reload";
    }
    return "?";
}

uint32_t ExecValues::representative(uint32_t value) const {
    for (int hop = 0; hop < 64 && value < values.size() && values[value].same_as != kNone; ++hop)
        value = values[value].same_as;
    return value;
}

bool ExecValues::within(uint32_t reader, uint32_t owner, std::vector<uint32_t>* path) const {
    if (reader >= values.size() || owner >= values.size()) return false;
    uint32_t current = representative(reader);
    const uint32_t target = representative(owner);
    for (int hop = 0; hop < 256; ++hop) {
        if (path) path->push_back(current);
        if (current == target) return true;
        if (current < whole_quads_of.size())
            for (uint32_t quads : whole_quads_of[current])
                if (representative(quads) == target) {
                    if (path) path->push_back(target);
                    return true;
                }
        const uint32_t parent = current < subset_of.size() ? subset_of[current] : kNone;
        if (parent == kNone) return false;
        current = representative(parent);
    }
    return false;
}

ExecComplement ExecValues::complement(uint32_t value) const {
    value = representative(value);
    return value < complement_in.size() ? complement_in[value] : ExecComplement{};
}

namespace {

using Kind = ExecValue::Kind;
using MaskState = std::map<int, uint32_t>;   // mask location -> value

// The wave-size-specific spelling of the mask operations. Each query answers with the 64-bit form's
// opcode, which the relation rules are written in, or 0 when `in` is not that operation on masks of
// this size.
class MaskForms {
public:
    explicit MaskForms(bool wave32) : wave32_(wave32) {}
    uint32_t dwords() const { return wave32_ ? 1u : 2u; }

    // The mask location an operand names, or -1.
    int location(const Operand& operand) const {
        const bool special =
            operand.kind == OperandKind::SGPR || operand.kind == OperandKind::Special;
        if (wave32_ && special && operand.value == 107) return 107;
        if (wave32_ && special && operand.value == 127) return -1;
        return exec_mask_location(operand);
    }
    // The bitwise operations the emitter lowers as lane masks (sop2_b64_routes.cpp).
    // CONFIDENCE: HIGH -- each 64-bit SOP2 opcode is its 32-bit form's plus one (ISA 70648 12.1).
    uint32_t logical(const Rdna2Inst& in) const {
        if (in.fmt != Rdna2Format::SOP2) return 0;
        const uint32_t wide = in.opcode + (wave32_ ? 1u : 0u);
        return wide >= 0x0f && wide <= 0x1d && (wide & 1u) ? wide : 0;
    }
    bool select(const Rdna2Inst& in) const {
        return in.fmt == Rdna2Format::SOP2 &&
               in.opcode == (wave32_ ? kSop2OpcodeCselectB32 : kSop2OpcodeCselectB64);
    }
    // CONFIDENCE: HIGH -- S_AND_SAVEEXEC_B32 .. S_XNOR_SAVEEXEC_B32 (0x3c..0x43) and
    // S_ANDN1/ORN1_SAVEEXEC_B32 (0x44, 0x45) repeat the 64-bit forms (0x24..0x2b, 0x37, 0x38) in
    // order (ISA 70648 12.3).
    uint32_t saveexec(const Rdna2Inst& in) const {
        if (in.fmt != Rdna2Format::SOP1) return 0;
        if (sop1_opcode_is_saveexec_b64(in.opcode)) return wave32_ ? 0 : in.opcode;
        if (!sop1_opcode_is_saveexec_b32(in.opcode)) return 0;
        // Without wave32_masks the caller did not say, and the relations stay unknown.
        if (!wave32_) return in.opcode;
        return in.opcode < 0x44 ? in.opcode - 0x3c + 0x24 : in.opcode - 0x44 + 0x37;
    }
    bool wqm(const Rdna2Inst& in) const {
        return in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeWqmB64 - (wave32_ ? 1u : 0u);
    }
    // S_BITSET0: D without one of its lanes.
    bool clears_lane(const Rdna2Inst& in) const {
        return in.fmt == Rdna2Format::SOP1 &&
               in.opcode == (wave32_ ? kSop1OpcodeBitset0B32 : kSop1OpcodeBitset0B64);
    }
    // S_FF1_I32, S_BCNT1_I32 and S_CMP_EQ/LG look at a whole mask and make a number or a flag.
    bool measures(const Rdna2Inst& in) const {
        if (in.fmt == Rdna2Format::SOPC)
            return wave32_ ? in.opcode <= 0x01 || in.opcode == 0x06 || in.opcode == 0x07
                           : in.opcode == 0x12 || in.opcode == 0x13;
        const uint32_t narrow = wave32_ ? 1u : 0u;
        return in.fmt == Rdna2Format::SOP1 && (in.opcode == kSop1OpcodeFf1I32B64 - narrow ||
                                               in.opcode == kSop1OpcodeBcnt1I32B64 - narrow);
    }
    // s_mov, and s_wqm of a mask whose quads are whole (Builder::whole_quads): the emitter moves the
    // mask's SPIR-V id.
    bool copy(const Rdna2Inst& in) const {
        return in.fmt == Rdna2Format::SOP1 &&
               (in.opcode == (wave32_ ? kSop1OpcodeMovB32 : kSop1OpcodeMovB64) || wqm(in));
    }

private:
    bool wave32_;
};

// A dword that holds one half of a mask, by the mask it is a half of: an SGPR, or one lane of a VGPR
// (v_writelane_b32 with a constant lane). A mask saved half by half is the same mask again in the
// pair both halves are read back into.
constexpr int kHalfLocations = 1024;
constexpr int kLaneStorage = 128;   // storage 0..127: the scalar registers; then 64 lanes per VGPR
constexpr int half_location(int storage, int half) {
    return kHalfLocations + storage * 2 + half;
}
constexpr int lane_storage(int vgpr, int lane) {
    return kLaneStorage + vgpr * 64 + lane;
}
void clobber_halves(MaskState& state, int storage, int count) {
    state.erase(state.lower_bound(half_location(storage, 0)),
                state.lower_bound(half_location(storage + count, 0)));
}

// A write to [base, base + width) ends every mask of `mask_dwords` it overlaps. EXEC is not cleared
// here: its writers define a new value.
void clobber(MaskState& state, int base, uint32_t width, uint32_t mask_dwords) {
    const int end = base + static_cast<int>(width);
    clobber_halves(state, base, static_cast<int>(width));
    for (auto it = state.begin(); it != state.end();) {
        if (it->first != kExecLocation && it->first < end &&
            it->first + static_cast<int>(mask_dwords) > base)
            it = state.erase(it);
        else
            ++it;
    }
}

uint32_t lookup(const MaskState& state, int location) {
    const auto found = location < 0 ? state.end() : state.find(location);
    return found == state.end() ? kNone : found->second;
}

// {half, mask}: what a scalar dword holds of a known mask; half is -1 when it holds none.
std::pair<int, uint32_t> half_in(const MaskState& state, const Operand& source) {
    const int pair = exec_mask_location(source);
    if (pair < 0) return {-1, kNone};
    for (const int half : {0, 1}) {
        const bool special = pair == kExecLocation || pair == kVccLocation;
        if (special && (source.value & 1) != half) continue;
        uint32_t mask = lookup(state, special ? pair : source.value - half);
        if (mask == kNone) mask = lookup(state, half_location(source.value, half));
        if (mask != kNone) return {half, mask};
    }
    return {-1, kNone};
}

// The half `storage` now holds; in a scalar register it may complete a pair.
void put_half(MaskState& state, int storage, int half, uint32_t mask) {
    state[half_location(storage, half)] = mask;
    if (storage >= kLaneStorage) return;
    const int pair = storage - half;
    if (pair < 0 || pair == kVccLocation - 1 || pair > kVccLocation) return;
    if (lookup(state, half_location(pair + 1 - half, 1 - half)) == mask) state[pair] = mask;
}

// The two mask operands a relation reads, from the solve's final pass.
class Builder {
public:
    Builder(const GuestCfg& cfg, std::span<const Rdna2Inst> ins, const ExecValueOptions& options)
        : cfg_(cfg), ins_(ins), options_(options), forms_(options.wave32_masks) {}
    ExecValues run();

private:
    uint32_t add(ExecValue value);
    uint32_t write_value(uint32_t block, uint32_t inst, int location);
    void set_same_as(uint32_t value, uint32_t source);
    uint32_t rep(uint32_t value) const { return out_.representative(value); }
    uint32_t pred_exec(uint32_t pred) const { return lookup(block_out_[pred], kExecLocation); }
    uint32_t common_ancestor(const std::vector<uint32_t>& values, uint32_t result) const;
    void relate_select(uint32_t inst, uint32_t result);
    bool forward_edge(uint32_t pred, uint32_t block) const {
        return rpo_index_[pred] < rpo_index_[block];
    }
    std::vector<uint32_t> exec_incoming(uint32_t block, bool forward_only) const;
    MaskState join(uint32_t block);
    void join_masks(uint32_t block, MaskState& state);
    void transfer(uint32_t block, uint32_t inst, MaskState& state);
    void move_half(const Rdna2Inst& in, MaskState& state) const;
    bool solve_pass();
    void subset(uint32_t value, uint32_t parent);
    void record_mask_subset(uint32_t result, uint32_t left, uint32_t right, uint32_t opcode,
                            uint32_t previous);
    uint32_t defined_at(uint32_t inst, int location) const;
    void relate_phi(uint32_t block);
    void relate_mask_phi(uint32_t block, int location, uint32_t phi);
    std::vector<uint32_t> mask_incoming(uint32_t block, int location, bool forward) const;
    bool whole_quads(uint32_t value) const;
    void relate_whole_quads(uint32_t result, uint32_t source);
    void relate_inst(uint32_t inst);
    bool relate_pass();
    void name_equal_phis();

    const GuestCfg& cfg_;
    std::span<const Rdna2Inst> ins_;
    ExecValueOptions options_;
    MaskForms forms_;
    ExecValues out_;
    uint32_t entry_ = kNone;
    bool changed_ = false;
    std::vector<uint32_t> phi_, reload_, rpo_index_;
    std::map<std::pair<uint32_t, int>, uint32_t> writes_;
    std::vector<MaskState> block_out_;
    std::vector<bool> has_out_;
    std::set<uint32_t> refused_;   // loop headers whose induction failed
    std::vector<std::pair<uint32_t, uint32_t>> assumed_;   // (header block, parent)
    struct AssumedMask {
        uint32_t phi, block;
        int location;
        uint32_t parent;
    };
    std::map<std::pair<uint32_t, int>, uint32_t> mask_phi_;   // ancestor_relations only
    std::vector<AssumedMask> assumed_masks_;
    std::set<uint32_t> refused_masks_;
};

uint32_t Builder::add(ExecValue value) {
    out_.values.push_back(value);
    changed_ = true;
    return static_cast<uint32_t>(out_.values.size() - 1);
}

uint32_t Builder::write_value(uint32_t block, uint32_t inst, int location) {
    const auto key = std::make_pair(inst, location);
    const auto found = writes_.find(key);
    if (found != writes_.end()) return found->second;
    const uint32_t value = add({Kind::Write, block, inst, location, kNone});
    writes_.emplace(key, value);
    return value;
}

void Builder::set_same_as(uint32_t value, uint32_t source) {
    // A copy of itself (s_wqm_b64 exec, exec through a loop) names no other value.
    if (source != kNone && rep(source) == value) source = kNone;
    if (out_.values[value].same_as == source) return;
    out_.values[value].same_as = source;
    changed_ = true;
}

// Whether every quad of the mask is all on or all off. CONFIDENCE: MED for the entry value: a pixel
// program starts without its helper lanes, but the emitter's per-invocation model has them on
// (rdna2_whole_quad_masks.hpp), and this pass states that model.
bool Builder::whole_quads(uint32_t value) const {
    value = rep(value);
    const ExecValue& at = out_.values[value];
    if (value == entry_) return true;
    if (at.kind != Kind::Write) return false;
    const Rdna2Inst& in = ins_[at.inst];
    if (forms_.wqm(in)) return true;
    return forms_.copy(in) && in.src[0].kind == OperandKind::InlineInt &&
           (in.src[0].value == 0 || in.src[0].value == -1);
}

std::vector<uint32_t> Builder::exec_incoming(uint32_t block, bool forward_only) const {
    std::vector<uint32_t> incoming;
    if (block == 0) incoming.push_back(entry_);
    for (uint32_t pred : cfg_.preds[block]) {
        if (!cfg_.reachable[pred] || !has_out_[pred]) continue;
        if (forward_only && !forward_edge(pred, block)) continue;
        incoming.push_back(pred_exec(pred));
    }
    return incoming;
}

// EXEC: the one reaching value, or the block's phi once two differ. Another mask location
// survives the join only when every known predecessor holds the same value there.
MaskState Builder::join(uint32_t block) {
    MaskState state;
    const auto incoming = exec_incoming(block, false);
    uint32_t exec = phi_[block];
    if (exec == kNone) {
        exec = incoming.empty() ? entry_ : rep(incoming.front());
        for (uint32_t value : incoming) {
            if (rep(value) == exec) continue;
            exec = phi_[block] = add({Kind::Phi, block, kNone, kExecLocation, kNone});
            break;
        }
    }
    if (block != 0) {
        bool first = true;
        for (uint32_t pred : cfg_.preds[block]) {
            if (!cfg_.reachable[pred] || !has_out_[pred]) continue;
            const MaskState& out = block_out_[pred];
            if (first) {
                state = out;
                first = false;
                continue;
            }
            if (options_.ancestor_relations) break;   // join_masks
            for (auto it = state.begin(); it != state.end();) {
                const uint32_t other = lookup(out, it->first);
                it = other != kNone && rep(other) == rep(it->second) ? std::next(it)
                                                                     : state.erase(it);
            }
        }
    }
    if (options_.ancestor_relations && block != 0) join_masks(block, state);
    if (options_.dispatch_reloads) {
        if (reload_[block] == kNone)
            reload_[block] = add({Kind::DispatchReload, block, kNone, kExecLocation, kNone});
        set_same_as(reload_[block], exec);
        exec = reload_[block];
    }
    state[kExecLocation] = exec;
    return state;
}

// Every location known on all predecessors keeps its value, or a phi of the different ones. Half a
// mask has no phi: the two halves would get one each and never be a mask again.
// `state` holds one predecessor's.
void Builder::join_masks(uint32_t block, MaskState& state) {
    for (auto it = state.begin(); it != state.end();) {
        const int location = it->first;
        bool known = true, same = true;
        for (uint32_t pred : cfg_.preds[block]) {
            if (!cfg_.reachable[pred] || !has_out_[pred]) continue;
            const uint32_t other = lookup(block_out_[pred], location);
            known = known && other != kNone;
            same = same && other != kNone && rep(other) == rep(it->second);
        }
        if (!known || (!same && location >= kHalfLocations)) {
            it = state.erase(it);
            continue;
        }
        const auto phi = mask_phi_.find({block, location});
        if (phi != mask_phi_.end())
            it->second = phi->second;
        else if (!same && location != kExecLocation)
            it->second = mask_phi_[{block, location}] =
                add({Kind::Phi, block, kNone, location, kNone});
        ++it;
    }
}

// s_mov_b32, v_readlane_b32 and v_writelane_b32 with a constant lane move one half of a mask; every
// other write of a VGPR ends what its lanes held.
void Builder::move_half(const Rdna2Inst& in, MaskState& state) const {
    const int lane = rdna2_constant_lane(in, 64);
    const bool writelane = lane >= 0 && in.opcode == 0x361;
    std::pair<int, uint32_t> moved{-1, kNone};
    if (writelane || (in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB32)) {
        moved = half_in(state, in.src[0]);
    } else if (lane >= 0 && in.src[0].kind == OperandKind::VGPR) {
        for (const int half : {0, 1}) {
            const uint32_t mask =
                lookup(state, half_location(lane_storage(in.src[0].value, lane), half));
            if (mask != kNone) moved = {half, mask};
        }
    }
    if (writelane) {
        const int storage = lane_storage(in.dst.value, lane);
        clobber_halves(state, storage, 1);
        if (moved.first >= 0) put_half(state, storage, moved.first, moved.second);
        return;
    }
    // A lane read decodes with a VGPR destination, but the register it writes is an SGPR.
    const bool scalar_result = lane >= 0 || in.fmt == Rdna2Format::SOP1;
    if (!scalar_result)
        for_each_possible_vector_write(
            in, 255, [&](int vgpr) { clobber_halves(state, lane_storage(vgpr, 0), 64); });
    for_each_scalar_write(
        in, [&](int base, uint32_t width) { clobber(state, base, width, forms_.dwords()); });
    if (moved.first >= 0 && in.dst.value >= 0 && in.dst.value <= kVccLocation + 1)
        put_half(state, in.dst.value, moved.first, moved.second);
}

void Builder::transfer(uint32_t block, uint32_t inst, MaskState& state) {
    const Rdna2Inst& in = ins_[inst];
    const uint32_t before = lookup(state, kExecLocation);
    out_.exec_before[inst] = before;
    auto& defined = out_.defined[inst];
    defined.clear();
    MaskOperands operands;
    const auto value_of = [&](const Operand& o) { return lookup(state, forms_.location(o)); };
    const auto define = [&](int location) {
        if (location != kExecLocation) clobber(state, location, forms_.dwords(), forms_.dwords());
        const uint32_t value = write_value(block, inst, location);
        state[location] = value;
        defined.emplace_back(location, value);
        return value;
    };
    const int dst = forms_.location(in.dst);
    if (in.fmt == Rdna2Format::VOPC) {
        const bool sgpr =
            in.dst.kind == OperandKind::SGPR &&
            (in.dst.value <= 105 || (options_.wave32_masks && in.dst.value == kVccLocation + 1));
        define(vopc_is_cmpx(in.opcode) ? kExecLocation : sgpr ? in.dst.value : kVccLocation);
    } else if (forms_.logical(in) && dst >= 0) {
        operands = {value_of(in.src[0]), value_of(in.src[1])};
        define(dst);
    } else if (options_.ancestor_relations && forms_.select(in) && dst >= 0) {
        operands = {value_of(in.src[0]), value_of(in.src[1])};
        define(dst);
    } else if (options_.ancestor_relations && forms_.clears_lane(in) && dst >= 0 &&
               dst != kExecLocation && value_of(in.dst) != kNone) {
        operands.left = value_of(in.dst);
        define(dst);
    } else if (forms_.saveexec(in)) {
        operands.left = value_of(in.src[0]);
        if (dst >= 0 && dst != kExecLocation) {   // D = old EXEC: the same value
            clobber(state, dst, forms_.dwords(), forms_.dwords());
            if (before != kNone) state[dst] = before;
        }
        define(kExecLocation);
    } else if (forms_.copy(in) && dst >= 0) {
        const uint32_t source = value_of(in.src[0]);
        const int from = forms_.location(in.src[0]);
        if (forms_.wqm(in) && source != kNone && !whole_quads(source)) {
            operands.left = source;
            set_same_as(define(dst), kNone);
        } else if (dst == kExecLocation) {
            const uint32_t value = define(kExecLocation);
            set_same_as(value, source);
            // CONFIDENCE: HIGH -- S_MOV_B64 copies the pair (ISA 70648 12.3), so after it EXEC and
            // the source pair hold the same lanes. A source holding no known mask names this
            // value from now on (the emitter's id for both is the source's).
            if (source == kNone && from >= 0 && from != kExecLocation && !forms_.wqm(in))
                state[from] = value;
        } else {
            clobber(state, dst, forms_.dwords(), forms_.dwords());
            if (source != kNone) state[dst] = source;
        }
    } else {
        if (options_.ancestor_relations && in.fmt == Rdna2Format::VOP3 && in.opcode == 0x101)
            operands.left = value_of(in.src[2]);   // v_cndmask_b32: the lanes that take src1
        if (options_.ancestor_relations && in.fmt == Rdna2Format::VOP2 && in.opcode == 0x01)
            operands.left = lookup(state, kVccLocation);
        if (options_.ancestor_relations && forms_.measures(in))
            operands.left = value_of(in.src[0]);
        if (options_.mask_halves) move_half(in, state);
        // A carry names no SGPR for the VCC it writes, so the list below leaves it out.
        if (writes_vcc_as_mask(in)) define(kVccLocation);
        bool exec_written = rdna2_instruction_may_change_exec(in);
        const auto written = [&](int base, uint32_t width) {
            if (!options_.mask_halves) clobber(state, base, width, forms_.dwords());   // move_half
            exec_written |= base <= 127 && base + static_cast<int>(width) > 126;
        };
        for_each_scalar_write(in, written, options_.wave32_masks);
        if (exec_written) define(kExecLocation);
    }
    out_.exec_after[inst] = lookup(state, kExecLocation);
    out_.operands[inst] = operands;
}

bool Builder::solve_pass() {
    changed_ = false;
    for (uint32_t block : cfg_.rpo) {
        MaskState state = join(block);
        const GuestBlock& b = cfg_.blocks[block];
        for (uint32_t inst = b.first; inst <= b.last && inst < ins_.size(); ++inst)
            transfer(block, inst, state);
        if (!has_out_[block] || block_out_[block] != state) {
            block_out_[block] = std::move(state);
            has_out_[block] = true;
            changed_ = true;
        }
    }
    return changed_;
}

void Builder::subset(uint32_t value, uint32_t parent) {
    if (value == kNone || parent == kNone) return;
    value = rep(value);
    if (rep(parent) != value) out_.subset_of[value] = parent;
}

// record_exec_mask_subset (rdna2_vector_word_marks.cpp), over static values: A&B is within the
// operand that was the previous EXEC (else the left one), A&~B within A, and A|B within the wider
// operand when one is proved within the other. A&~B with B within A is A's complement of B.
void Builder::record_mask_subset(uint32_t result, uint32_t left, uint32_t right, uint32_t opcode,
                                 uint32_t previous) {
    uint32_t parent = kNone;
    if (opcode == 0x0f)
        parent = right != kNone && previous != kNone && rep(right) == rep(previous) ? right : left;
    else if (opcode == 0x15)
        parent = left;
    else if (opcode == 0x11)
        parent = out_.within(left, right) ? right : out_.within(right, left) ? left : kNone;
    // A & B is within the narrower of two nested operands, and within either when one is unknown.
    if (options_.ancestor_relations && opcode == 0x0f) {
        if (parent == kNone) parent = right;
        if (out_.within(right, parent)) parent = right;
        if (out_.within(left, parent)) parent = left;
    }
    // CONFIDENCE: HIGH -- the union of two sets lies within whatever both lie within.
    if (options_.ancestor_relations && opcode == 0x11 && parent == kNone)
        parent = common_ancestor({left, right}, result);
    subset(result, parent);
    if (opcode != 0x15 || left == kNone || right == kNone) return;
    const uint32_t r = rep(result), a = rep(left), b = rep(right);
    if (r != a && r != b && a != b && out_.within(right, left))
        out_.complement_in[r] = {left, right};
}

uint32_t Builder::defined_at(uint32_t inst, int location) const {
    for (const auto& [where, value] : out_.defined[inst])
        if (where == location) return value;
    return kNone;
}

// merge_exec_arm's rule at every join: the phi is within an incoming value every other incoming
// value is within. CONFIDENCE: HIGH -- each lane takes one incoming value. The emitter applies it
// at one-armed if merges only; here it holds at every join, which the census counts as
// static-stronger. At a loop header the back edges are not known yet, so the phi is assumed
// within its forward value and the assumption is checked at the back edges once the body's
// relations exist (LoopExecSubset's induction); a failed check refuses that header.
// CONFIDENCE: MED for loops -- the induction is sound for the guest wave's EXEC at every loop. The
// emitter grants it only to admitted loops (the compute certificate and the checked fragment
// loops), because a compute SPIR-V loop is left per invocation, so its header value is not the
// guest wave's. A consumer (step 7b) must keep that admission; this pass does not model it.
void Builder::relate_phi(uint32_t block) {
    const uint32_t phi = phi_[block];
    const auto forward = exec_incoming(block, true);
    uint32_t parent = kNone;
    for (uint32_t candidate : forward) {
        bool all = true;
        for (uint32_t value : forward) all = all && out_.within(value, candidate);
        if (all) {
            parent = candidate;
            break;
        }
    }
    if (parent == kNone && options_.ancestor_relations) parent = common_ancestor(forward, phi);
    if (parent == kNone) return;
    const bool loop_header = forward.size() != exec_incoming(block, false).size();
    if (loop_header) {
        if (refused_.contains(block)) return;
        assumed_.emplace_back(block, parent);
    }
    subset(phi, parent);
}

std::vector<uint32_t> Builder::mask_incoming(uint32_t block, int location, bool forward) const {
    std::vector<uint32_t> incoming;
    for (uint32_t pred : cfg_.preds[block])
        if (cfg_.reachable[pred] && has_out_[pred] && forward_edge(pred, block) == forward)
            incoming.push_back(lookup(block_out_[pred], location));
    return incoming;
}

// relate_phi for a saved mask, with the same induction at a loop header.
void Builder::relate_mask_phi(uint32_t block, int location, uint32_t phi) {
    if (refused_masks_.contains(phi)) return;
    const uint32_t parent = common_ancestor(mask_incoming(block, location, true), phi);
    if (parent == kNone) return;
    if (!mask_incoming(block, location, false).empty())
        assumed_masks_.push_back({phi, block, location, parent});
    subset(phi, parent);
}

// The narrowest value every one of `values` is within, found without passing through `result`,
// whose own relation is being made: a value that reaches it only through an earlier instance of
// itself proves nothing.
uint32_t Builder::common_ancestor(const std::vector<uint32_t>& values, uint32_t result) const {
    if (values.empty()) return kNone;
    uint32_t candidate = values.front();
    for (int hop = 0; hop < 256 && candidate != kNone && rep(candidate) != rep(result); ++hop) {
        const bool all = std::all_of(values.begin(), values.end(),
                                     [&](uint32_t value) { return out_.within(value, candidate); });
        if (all) return candidate;
        candidate = out_.subset_of[rep(candidate)];
    }
    return kNone;
}

// CONFIDENCE: HIGH -- S_CSELECT_B64 (ISA 70648 12.1) copies one of its two operands whole, and an
// inline zero is the empty mask, which is within every other.
void Builder::relate_select(uint32_t inst, uint32_t result) {
    const auto empty = [](const Operand& o) {
        return o.kind == OperandKind::InlineInt && o.value == 0;
    };
    std::vector<uint32_t> values;
    for (const auto& [source, value] : {std::pair{&ins_[inst].src[0], out_.operands[inst].left},
                                        std::pair{&ins_[inst].src[1], out_.operands[inst].right}}) {
        if (empty(*source)) continue;
        if (value == kNone) return;
        values.push_back(value);
    }
    subset(result, common_ancestor(values, result));
}

// `source` is within `result`, and `result` within every mask of whole quads that holds `source`: a
// quad that `result` turns on has a lane there, so all of it is there. What s_wqm made of a mask
// that holds `source` is one of those: a pixel shader narrows its live mask at each discard and
// widens it again, and what it wrote before the second discard still covers every lane after it.
void Builder::relate_whole_quads(uint32_t result, uint32_t source) {
    for (uint32_t holder = rep(source), hop = 0; hop < 256; ++hop) {
        if (whole_quads(holder))
            subset(result, holder);
        else if (!out_.whole_quads_of[holder].empty())
            subset(result, out_.whole_quads_of[holder].front());
        if (out_.subset_of[rep(result)] != kNone) break;
        holder = out_.subset_of[holder];
        if (holder == kNone) break;
        holder = rep(holder);
    }
    out_.whole_quads_of[rep(source)].push_back(result);
}

void Builder::relate_inst(uint32_t inst) {
    const Rdna2Inst& in = ins_[inst];
    const uint32_t before = out_.exec_before[inst];
    const MaskOperands& ops = out_.operands[inst];
    if (forms_.wqm(in)) {
        if (ops.left != kNone && !out_.defined[inst].empty())
            relate_whole_quads(out_.defined[inst].front().second, ops.left);
        return;
    }
    if (in.fmt == Rdna2Format::VOPC) {
        // CONFIDENCE: HIGH -- V_CMPX: EXEC' = EXEC & cmp. Any other compare writes EXEC & cmp
        // (ISA 70648 3.9), whether or not EXEC is narrowed; the emitter records it only when it is.
        if (!out_.defined[inst].empty()) subset(out_.defined[inst].front().second, before);
        return;
    }
    if (options_.ancestor_relations && forms_.clears_lane(in)) {
        if (!out_.defined[inst].empty()) subset(out_.defined[inst].front().second, ops.left);
        return;
    }
    if (options_.ancestor_relations && forms_.select(in)) {
        if (!out_.defined[inst].empty()) relate_select(inst, out_.defined[inst].front().second);
        return;
    }
    if (options_.ancestor_relations && forms_.logical(in) &&
        forms_.location(in.dst) != kExecLocation) {
        if (!out_.defined[inst].empty())
            record_mask_subset(out_.defined[inst].front().second, ops.left, ops.right,
                               forms_.logical(in), before);
        return;
    }
    const uint32_t exec = defined_at(inst, kExecLocation);
    if (exec == kNone) return;
    if (forms_.logical(in) && forms_.location(in.dst) == kExecLocation) {
        if (const uint32_t op = forms_.logical(in); op == 0x0f || op == 0x11 || op == 0x15)
            record_mask_subset(exec, ops.left, ops.right, forms_.logical(in), before);
        return;
    }
    switch (forms_.saveexec(in)) {   // the emitter's mapping onto record_exec_mask_subset
        case 0x24: record_mask_subset(exec, before, ops.left, 0x0f, before); break;
        case 0x25: record_mask_subset(exec, before, ops.left, 0x11, before); break;
        case 0x27: record_mask_subset(exec, ops.left, before, 0x15, before); break;
        case 0x37: record_mask_subset(exec, before, ops.left, 0x15, before); break;
        default: break;
    }
}

bool Builder::relate_pass() {
    std::fill(out_.subset_of.begin(), out_.subset_of.end(), kNone);
    out_.whole_quads_of.assign(out_.values.size(), {});
    std::fill(out_.complement_in.begin(), out_.complement_in.end(), ExecComplement{});
    assumed_.clear();
    assumed_masks_.clear();
    for (uint32_t block : cfg_.rpo) {
        if (phi_[block] != kNone) relate_phi(block);
        for (auto it = mask_phi_.lower_bound({block, INT_MIN});
             it != mask_phi_.end() && it->first.first == block; ++it)
            if (out_.values[it->second].same_as == kNone)
                relate_mask_phi(block, it->first.second, it->second);
        const GuestBlock& b = cfg_.blocks[block];
        for (uint32_t inst = b.first; inst <= b.last && inst < ins_.size(); ++inst)
            relate_inst(inst);
    }
    bool held = true;
    for (const auto& [block, parent] : assumed_) {
        for (uint32_t pred : cfg_.preds[block]) {
            if (!cfg_.reachable[pred] || forward_edge(pred, block)) continue;
            if (out_.within(pred_exec(pred), parent)) continue;
            refused_.insert(block);
            held = false;
            break;
        }
    }
    for (const AssumedMask& assumed : assumed_masks_)
        for (uint32_t value : mask_incoming(assumed.block, assumed.location, false))
            if (!out_.within(value, assumed.parent) && refused_masks_.insert(assumed.phi).second)
                held = false;
    return held;
}

// CONFIDENCE: HIGH -- two values that merge in one block and are the same value on every way into it
// are one value there: a waterfall that keeps the lanes it still serves in a mask and copies it into
// EXEC at the end of each pass.
void Builder::name_equal_phis() {
    const auto same_everywhere = [&](uint32_t block, const auto& a, const auto& b) {
        return std::ranges::all_of(cfg_.preds[block], [&](uint32_t pred) {
            if (!cfg_.reachable[pred] || !has_out_[pred]) return true;
            const uint32_t left = a(pred), right = b(pred);
            return left != kNone && right != kNone && rep(left) == rep(right);
        });
    };
    for (const auto& [where, value] : mask_phi_) {
        const auto [block, location] = where;
        if (out_.values[value].same_as != kNone) continue;
        const auto mask = [&](uint32_t pred) { return lookup(block_out_[pred], location); };
        if (phi_[block] != kNone &&
            same_everywhere(block, mask, [&](uint32_t pred) { return pred_exec(pred); }))
            out_.values[value].same_as = phi_[block];
    }
}

ExecValues Builder::run() {
    const size_t blocks = cfg_.blocks.size();
    out_.exec_before.assign(ins_.size(), kNone);
    out_.exec_after.assign(ins_.size(), kNone);
    out_.defined.assign(ins_.size(), {});
    out_.operands.assign(ins_.size(), {});
    phi_.assign(blocks, kNone);
    reload_.assign(blocks, kNone);
    rpo_index_.assign(blocks, kNone);
    block_out_.assign(blocks, {});
    has_out_.assign(blocks, false);
    for (size_t i = 0; i < cfg_.rpo.size(); ++i) rpo_index_[cfg_.rpo[i]] = static_cast<uint32_t>(i);
    if (blocks == 0) return std::move(out_);
    entry_ = add({Kind::Entry, 0, kNone, kExecLocation, kNone});
    // Each pass can only add a phi or a reload link, or drop a mask location, so this converges;
    // the bound is a backstop.
    const size_t passes = (options_.ancestor_relations ? 64 : 4) * blocks + 8;
    for (size_t pass = 0; pass < passes && solve_pass(); ++pass) {}
    if (options_.ancestor_relations) name_equal_phis();
    out_.subset_of.assign(out_.values.size(), kNone);
    out_.complement_in.assign(out_.values.size(), {});
    // Each failed round refuses one more loop header.
    for (size_t round = 0; round <= blocks + mask_phi_.size() && !relate_pass(); ++round) {}
    for (const MaskState& state : block_out_) out_.vcc_out.push_back(lookup(state, kVccLocation));
    for (const auto& [where, value] : mask_phi_) {
        ExecValues::MaskPhi phi{where.first, value, {}};
        for (const uint32_t pred : cfg_.preds[where.first])
            if (cfg_.reachable[pred] && has_out_[pred])
                phi.incoming.emplace_back(pred, lookup(block_out_[pred], where.second));
        out_.mask_phis.push_back(std::move(phi));
    }
    return std::move(out_);
}

}   // namespace

ExecValues build_exec_values(const GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                             const ExecValueOptions& options) {
    return Builder(cfg, ins, options).run();
}

}   // namespace prosper::gpu::ir::cfg
