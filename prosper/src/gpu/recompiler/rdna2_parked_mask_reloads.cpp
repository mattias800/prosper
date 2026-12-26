#include "gpu/recompiler/rdna2_parked_mask_reloads.hpp"

#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <bitset>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <utility>

namespace prosper::gpu {
namespace {
constexpr int kVcc = 106, kExecLo = 126;
constexpr size_t kRegisters = 128;
using Slot = std::pair<int, int>;   // VGPR, lane

// What a word or a slot holds: nothing known, one word of the result of one instruction, or what one
// register held where paths meet in front of one instruction. There is never more than one instance of
// a name, because an instruction that runs again retires its names.
using Value = int32_t;
constexpr Value kUnseen = -2, kUnknown = -1;
constexpr Value kWordsPerResult = 16;
constexpr int kExecResult = 8;   // an instruction that changes EXEC by itself names the new one so

bool writes_exec(const Rdna2Inst& in) {
    return (in.fmt == Rdna2Format::SOP1 &&
            (sop1_opcode_writes_exec_b32(in.opcode) || sop1_opcode_writes_exec_b64(in.opcode))) ||
           (in.fmt == Rdna2Format::VOPC && vopc_is_cmpx(in.opcode));
}

// The first register of the result that step() names for an instruction.
int produced_at(const Rdna2Inst& in) {
    int root = -1;
    for_each_scalar_write(in, [&](int base, uint32_t) {
        if (root < 0) root = base;
    });
    return root < 0 && writes_vcc_as_mask(in) ? kVcc : root;
}

// Two moves that together write an aligned pair: without them no pair is completed by a move.
bool moves_both_halves(const std::vector<Rdna2Inst>& program) {
    std::bitset<kRegisters> moved;
    for (const Rdna2Inst& in : program)
        if (moves_word(in) &&
            (in.src[0].kind == OperandKind::SGPR || in.src[0].kind == OperandKind::Special)) {
            moved.set(static_cast<size_t>(in.dst.value));
            if (moved.test(static_cast<size_t>(in.dst.value ^ 1))) return true;
        }
    return false;
}

class Parking {
public:
    Parking(const std::vector<Rdna2Inst>& program, const std::vector<std::vector<size_t>>& edges)
        : program_(program), edges_(edges) {}

    std::vector<ParkedMaskReload> solve();

private:
    using State = std::vector<Value>;   // the registers, then the slots

    int slot_at(const std::optional<Slot>& slot) const {
        const auto found = slot ? slots_.find(*slot) : slots_.end();
        return found == slots_.end() ? -1 : found->second;
    }
    Value result(size_t i, int word) const {
        return static_cast<Value>(i) * kWordsPerResult + word;
    }
    Value joined(size_t i, size_t reg) const {
        return static_cast<Value>((program_.size() + 1) * kWordsPerResult + i * kRegisters + reg);
    }
    void step(size_t i, State& state) const;
    bool join(size_t next, const State& state, State& into) const;

    const std::vector<Rdna2Inst>& program_;
    const std::vector<std::vector<size_t>>& edges_;
    std::map<Slot, int> slots_;
};

void Parking::step(size_t i, State& state) const {
    const Rdna2Inst& in = program_[i];
    if (in.fmt == Rdna2Format::Unknown || rdna2_escapes_decoded_effects(in)) {
        std::ranges::fill(state, kUnknown);
        return;
    }
    const Operand& word = in.src[0];
    const bool names_register =
        (word.kind == OperandKind::SGPR || word.kind == OperandKind::Special) && word.value >= 0 &&
        word.value < kRegisters;
    // A half whose other half is gone is no longer half of a mask that is there to be copied.
    const auto pair = static_cast<size_t>(word.value & ~1);
    const bool whole = names_register && state[pair] >= 0 && state[pair + 1] == state[pair] + 1;
    const Value moved = whole ? state[static_cast<size_t>(word.value)] : kUnknown;
    if (moves_word(in)) {
        state[static_cast<size_t>(in.dst.value)] = moved;
        return;
    }
    if (writes_lane(in)) {
        const auto slot = fixed_lane(in);
        if (!slot) {
            for (const auto& [parked, at] : slots_)
                if (parked.first == in.dst.value) state[static_cast<size_t>(at)] = kUnknown;
        } else if (const int at = slot_at(slot); at >= 0) {
            state[static_cast<size_t>(at)] = moved;
        }
        return;
    }
    if (reads_lane(in)) {
        const int at = slot_at(fixed_lane(in));
        state[static_cast<size_t>(in.dst.value)] =
            at < 0 ? kUnknown : state[static_cast<size_t>(at)];
        return;
    }
    if (in.dst.kind == OperandKind::VGPR && !rdna2_lane_read_writes_sgpr(in)) {
        const int end = in.dst.value + static_cast<int>(rdna2_vgpr_write_count(in));
        for (const auto& [parked, at] : slots_)
            if (parked.first >= in.dst.value && parked.first < end)
                state[static_cast<size_t>(at)] = kUnknown;
    }
    for (Value& value : state)
        if (value >= 0 && value / kWordsPerResult == static_cast<Value>(i)) value = kUnknown;
    // Two scalar results of one instruction would need two names; only the first has one.
    bool named = false;
    const auto define = [&](int base, uint32_t width) {
        for (int word = 0; word < static_cast<int>(width); ++word)
            if (base + word >= 0 && base + word < kRegisters)
                state[static_cast<size_t>(base) + static_cast<size_t>(word)] =
                    named || word >= kWordsPerResult ? kUnknown : result(i, word);
        named = true;
    };
    for_each_scalar_write(in, define);
    if (writes_vcc_as_mask(in)) define(kVcc, 2);
    if (writes_exec(in))
        for (const int word : {0, 1})
            state[static_cast<size_t>(kExecLo) + static_cast<size_t>(word)] =
                result(i, kExecResult + word);
}

// Into the state in front of `next`. A register whose values differ gets a name of its own there.
bool Parking::join(size_t next, const State& state, State& into) const {
    if (into.empty()) into.assign(state.size(), kUnseen);
    const Value first = joined(next, 0);
    bool changed = false;
    for (size_t k = 0; k < state.size(); ++k) {
        const Value own = k < kRegisters ? joined(next, k) : kUnknown;
        // A name given here on an earlier pass of a loop is a value from before this one.
        const bool stale = state[k] >= first && state[k] < first + kRegisters && state[k] != own;
        const Value incoming = stale || (k < kRegisters && state[k] == kUnknown) ? own : state[k];
        const Value met = into[k] == kUnseen || into[k] == incoming ? incoming : own;
        changed |= met != into[k];
        into[k] = met;
    }
    return changed;
}

std::vector<ParkedMaskReload> Parking::solve() {
    const size_t count = program_.size();
    std::vector<ParkedMaskReload> reloads(count);
    std::set<Slot> read;
    for (const Rdna2Inst& in : program_)
        if (const auto slot = reads_lane(in) ? fixed_lane(in) : std::nullopt) read.insert(*slot);
    for (const Rdna2Inst& in : program_)
        if (const auto slot = writes_lane(in) ? fixed_lane(in) : std::nullopt;
            slot && read.contains(*slot))
            slots_.emplace(*slot, kRegisters + static_cast<int>(slots_.size()));
    if (slots_.empty() && !moves_both_halves(program_)) return reloads;

    const size_t width = kRegisters + slots_.size();
    std::vector<State> before(count);
    before[0].assign(width, kUnknown);
    before[0][kExecLo] = result(count, 0);   // the EXEC the program starts with
    before[0][kExecLo + 1] = result(count, 1);
    std::set<size_t> pending{0};
    while (!pending.empty()) {
        const size_t i = *pending.begin();
        pending.erase(pending.begin());
        State state = before[i];
        step(i, state);
        for (const size_t next : edges_[i])
            if (join(next, state, before[next])) pending.insert(next);
    }
    for (size_t i = 0; i < count; ++i) {
        if ((!reads_lane(program_[i]) && !moves_word(program_[i])) || before[i].empty()) continue;
        State state = before[i];
        step(i, state);
        const auto root = static_cast<size_t>(program_[i].dst.value & ~1);
        const Value low = state[root], high = state[root + 1];
        if (low < 0 || high != low + 1) continue;
        const auto pair = static_cast<int>(root);
        if (const Value first = joined(0, 0); low >= first) {
            const Value source = (low - first) % kRegisters;
            if (source % 2 == 0)
                reloads[i] = {pair, static_cast<size_t>((low - first) / kRegisters), source, true};
            continue;
        }
        const auto producer = static_cast<size_t>(low / kWordsPerResult);
        const int word = low % kWordsPerResult;
        if (producer == count)
            reloads[i] = {pair, 0, kExecLo, true};
        else if (word == kExecResult && writes_exec(program_[producer]))
            reloads[i] = {pair, producer, kExecLo};
        else if (word == 0)
            reloads[i] = {pair, producer, produced_at(program_[producer])};
    }
    return reloads;
}
}   // namespace

bool writes_lane(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::VOP3 && in.opcode == 0x361;
}
bool reads_lane(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::VOP3 && in.opcode == kVop3OpcodeReadlaneB32 &&
           in.src[0].kind == OperandKind::VGPR && in.dst.value >= 0 && in.dst.value <= 105;
}
bool moves_word(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB32 &&
           in.dst.kind == OperandKind::SGPR && in.dst.value >= 0 && in.dst.value <= 105;
}
std::optional<std::pair<int, int>> fixed_lane(const Rdna2Inst& in) {
    const Operand& lane = in.src[1];
    if ((!writes_lane(in) && !reads_lane(in)) || lane.kind != OperandKind::InlineInt ||
        lane.value < 0 || lane.value > 63)
        return std::nullopt;
    return std::pair{writes_lane(in) ? in.dst.value : in.src[0].value, lane.value};
}

std::vector<ParkedMaskReload> parked_mask_reloads(const std::vector<Rdna2Inst>& program,
                                                  const std::vector<std::vector<size_t>>& edges) {
    return program.empty() ? std::vector<ParkedMaskReload>{} : Parking(program, edges).solve();
}

}   // namespace prosper::gpu
