#include "gpu/recompiler/rdna2_lost_scalar_words.hpp"

#include "gpu/recompiler/rdna2_native_launch.hpp"
#include "gpu/recompiler/rdna2_saved_mask_words.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/spirv_operand_roles.hpp"

#include <algorithm>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace prosper::gpu {
namespace {
// Above every id a module can reach. Marker n stands for LostScalarWords::words[n], and no marker
// leaves settle_lost_scalar_words.
constexpr uint32_t kFirstMarker = 0x7f000000u;
constexpr uint32_t kMarkers = 0x00ffffffu;

bool is_marker(uint32_t word) {
    return word - kFirstMarker < kMarkers;
}

bool has_no_result(uint32_t op) {
    switch (op) {
        case 0:   // OpNop
        case 8:   // OpLine
        case 56:   // OpFunctionEnd
        case 62:   // OpStore
        case 63:   // OpCopyMemory
        case 64:   // OpCopyMemorySized
        case 99:   // OpImageWrite
        case 224:   // OpControlBarrier
        case 225:   // OpMemoryBarrier
        case 228:   // OpAtomicStore
        case 246:   // OpLoopMerge
        case 247:   // OpSelectionMerge
        case 249:   // OpBranch
        case 250:   // OpBranchConditional
        case 251:   // OpSwitch
        case 252:   // OpKill
        case 253:   // OpReturn
        case 254:   // OpReturnValue
        case 255:   // OpUnreachable
        case 317:   // OpNoLine
        case 319:   // OpAtomicFlagClear
        case 4416:   // OpTerminateInvocation
        case 5380:   // OpDemoteToHelperInvocation
            return true;
        default: return op >= 218 && op <= 221;   // OpEmitVertex and its family
    }
}

// An atomic or a call acts on its operands, whatever becomes of its result.
bool acts(uint32_t op) {
    return spirv_op_is_atomic(op) || op == 57 || has_no_result(op);
}

constexpr uint32_t kOutside = UINT32_MAX;

// The dispatchers' cases by position.
class CaseIndex {
public:
    struct Entry {
        size_t begin = 0, end = 0;
        uint32_t dispatcher = kOutside, number = 0;
    };

    CaseIndex(const LostScalarWords& lost, size_t origin) {
        for (uint32_t d = 0; d < lost.dispatchers.size(); ++d)
            for (uint32_t c = 0; c < lost.dispatchers[d].cases.size(); ++c) {
                const auto& one = lost.dispatchers[d].cases[c];
                if (one.end > one.begin)
                    entries_.push_back({origin + one.begin, origin + one.end, d, c});
            }
        std::ranges::sort(entries_, {}, &Entry::begin);
    }

    // The case at `at`. Positions are asked for in ascending order, from 0 on in every pass.
    Entry at(size_t at) {
        if (!at) next_ = 0;
        while (next_ < entries_.size() && entries_[next_].end <= at) ++next_;
        if (next_ < entries_.size() && entries_[next_].begin <= at) return entries_[next_];
        return {};
    }
    size_t first_of(uint32_t dispatcher) const {
        const auto it = std::ranges::find(entries_, dispatcher, &Entry::dispatcher);
        return it == entries_.end() ? 0 : it->begin;
    }

private:
    std::vector<Entry> entries_;
    size_t next_ = 0;
};

// Follows the markers through the function body. Phis of a loop take values from below them, so it
// goes over the code until nothing new is reached.
//
// A store to a function variable is no effect: the dispatcher keeps the guest's registers in them.
// A load in a case sees what the cases before it stored, along the guest's own edges; the
// dispatcher's loop would join every case with every other. Code outside the cases has no such
// edges, so a word stored there reaches every load, and a load there sees every store. After the
// dispatcher a load sees what the cases stored that end the wave.
class LostWordFlow {
public:
    LostWordFlow(const std::vector<uint32_t>& code, const LostScalarWords& lost, size_t origin)
        : code_(code), lost_(lost), origin_(origin), cases_(lost, origin) {
        for (const auto& dispatcher : lost.dispatchers) {
            at_entry_.emplace_back(dispatcher.cases.size());
            at_exit_.emplace_back();
            runs_.push_back(cases_that_run(dispatcher));
        }
        met_.resize(lost.words.size());
        std::iota(met_.begin(), met_.end(), 0);
        find_owners();
    }

    struct Effect {
        int marker;
        size_t at;
    };

    // The effects that depend on a marker, each with one of its markers.
    const std::vector<Effect>& run() {
        for (grew_ = true; grew_;) {
            grew_ = false;
            effects_.clear();
            CaseIndex::Entry here;
            for (size_t at = 0; at < code_.size(); at += code_[at] >> 16) {
                if (!(code_[at] >> 16)) return effects_;
                const auto now = cases_.at(at);
                if (now.begin != here.begin || now.dispatcher != here.dispatcher) {
                    leave(here);
                    here = now;
                    ends_ = false;
                    if (here.dispatcher != kOutside)
                        in_case_ = at_entry_[here.dispatcher][here.number];
                }
                visit(at, code_[at] >> 16, code_[at] & 0xffffu, here);
            }
            leave(here);
        }
        return effects_;
    }

    // Only the first marker of a value is followed. This names the ones it met: whoever settles a
    // marker settles them with it, instead of finding them one run at a time.
    int group(int marker) const {
        while (met_[marker] != marker) marker = met_[marker];
        return marker;
    }

private:
    using Variables = std::unordered_map<uint32_t, int>;   // a variable, and the marker it holds

    static constexpr uint32_t kVariable = 59, kLoad = 61, kStore = 62, kSelect = 169, kLabel = 248,
                              kSwitch = 251;
    static constexpr uint32_t kFunctionStorage = 7;

    // A case that no edge from the entry leads to never runs, so what it lost reaches nothing.
    static std::vector<bool> cases_that_run(const LostScalarWords::Dispatcher& dispatcher) {
        std::vector<bool> runs(dispatcher.cases.size());
        std::vector<uint32_t> pending{dispatcher.entry};
        while (!pending.empty()) {
            const uint32_t one = pending.back();
            pending.pop_back();
            if (one >= runs.size() || runs[one]) continue;
            runs[one] = true;
            const auto& next = dispatcher.cases[one].successors;
            pending.insert(pending.end(), next.begin(), next.end());
        }
        return runs;
    }

    // The variables a dispatcher's cases use are its registers: a store ahead of its first case
    // is their value at entry.
    void find_owners() {
        for (size_t at = 0; at < code_.size() && code_[at] >> 16; at += code_[at] >> 16) {
            const uint32_t op = code_[at] & 0xffffu, count = code_[at] >> 16;
            if (op == kVariable && count > 3 && code_[at + 3] == kFunctionStorage)
                owner_.emplace(code_[at + 2], kOutside);
            const uint32_t variable = op == kStore  ? code_[at + 1]
                                      : op == kLoad ? code_[at + 3]
                                                    : 0;
            const auto known = owner_.find(variable);
            const auto here = cases_.at(at);
            if (known != owner_.end() && known->second == kOutside) known->second = here.dispatcher;
        }
    }

    void join(Variables& into, uint32_t variable, int marker) {
        if (marker < 0) return;
        const auto [known, added] = into.emplace(variable, marker);
        grew_ |= added;
        meet(known->second, marker);
    }

    void leave(const CaseIndex::Entry& here) {
        if (here.dispatcher == kOutside || !runs_[here.dispatcher][here.number]) return;
        const auto& left = lost_.dispatchers[here.dispatcher].cases[here.number];
        for (const auto& [variable, marker] : left.dropped)
            if (is_marker(marker)) in_case_[variable] = from(marker);
        if (ends_)
            for (const auto& [variable, marker] : in_case_)
                join(at_exit_[here.dispatcher], variable, marker);
        for (uint32_t next : left.successors)
            if (next < at_entry_[here.dispatcher].size())
                for (const auto& [variable, marker] : in_case_)
                    if (std::ranges::find(left.settled, std::pair(next, variable)) ==
                        left.settled.end())
                        join(at_entry_[here.dispatcher][next], variable, marker);
    }

    void meet(int one, int other) {
        one = group(one);
        other = group(other);
        if (one != other) met_[std::max(one, other)] = std::min(one, other);
    }
    // The first of two markers, either of which may be missing.
    int both(int one, int other) {
        if (one >= 0 && other >= 0) meet(one, other);
        return one >= 0 ? one : other;
    }

    static int find(const Variables& words, uint32_t id) {
        const auto known = words.find(id);
        return known == words.end() ? -1 : known->second;
    }
    int from(uint32_t id) const {
        return is_marker(id) ? static_cast<int>(id - kFirstMarker) : find(reached_, id);
    }

    int source(size_t at, uint32_t count, uint32_t op) {
        const bool bare = has_no_result(op);
        int marker = -1;
        for (uint32_t i = bare ? 1 : 3; i < count; ++i) {
            if (!bare && !spirv_is_id_operand(op, i)) continue;
            marker = both(marker, from(code_[at + i]));
        }
        return marker;
    }

    // The marker in the value that the store at `at` writes. The code after a case stores
    // select(chosen, result, the variable itself): the last operand is what the cases left there,
    // which their own edges carry, and no new word.
    int stored(size_t at, const CaseIndex::Entry& here) {
        const uint32_t value = code_[at + 2];
        const auto select = here.dispatcher == kOutside ? selects_.find(value) : selects_.end();
        if (select == selects_.end()) return from(value);
        const auto kept = loads_.find(code_[select->second + 5]);
        if (kept == loads_.end() || kept->second != code_[at + 1]) return from(value);
        return both(from(code_[select->second + 3]), from(code_[select->second + 4]));
    }

    void store(size_t at, uint32_t variable, int marker, const CaseIndex::Entry& here) {
        join(stored_anywhere_, variable, marker);
        if (marker >= 0) last_lost_store_[variable] = at;
        if (here.dispatcher != kOutside) {
            ends_ |= variable == lost_.dispatchers[here.dispatcher].active;
            // A case stores its registers once, in its last block, so the store replaces.
            in_case_.erase(variable);
            if (marker >= 0) in_case_.emplace(variable, marker);
            return;
        }
        const uint32_t owner = owner_.at(variable);
        if (owner != kOutside && at < cases_.first_of(owner))
            join(at_entry_[owner][lost_.dispatchers[owner].entry], variable, marker);
        else
            join(stored_outside_, variable, marker);
    }

    const Variables& seen_outside(size_t at, uint32_t variable) const {
        const uint32_t owner = owner_.at(variable);
        if (owner == kOutside || at < origin_ + lost_.dispatchers[owner].end)
            return stored_anywhere_;
        return at_exit_[owner];
    }

    void visit(size_t at, uint32_t count, uint32_t op, const CaseIndex::Entry& here) {
        if (op == kLabel || op == kVariable) return;
        if (op == kStore && owner_.contains(code_[at + 1]))
            return store(at, code_[at + 1], stored(at, here), here);
        if (here.dispatcher == kOutside) {
            if (op == kLoad) loads_[code_[at + 2]] = code_[at + 3];
            if (op == kSelect && count == 6) selects_[code_[at + 2]] = at;
        }
        int marker = -1;
        if (op == kLoad && owner_.contains(code_[at + 3])) {
            const uint32_t variable = code_[at + 3];
            marker =
                find(here.dispatcher != kOutside ? in_case_ : seen_outside(at, variable), variable);
            marker = both(marker, find(stored_outside_, variable));
        } else {
            marker = source(at, count, op);
        }
        if (marker < 0) return;
        if (here.dispatcher != kOutside && !runs_[here.dispatcher][here.number]) return;
        if (acts(op))
            effects_.push_back({marker, op == kSwitch ? decided_at(at) : at});
        else
            join(reached_, code_[at + 2], marker);
    }

    // The switch over the cases stands before all of them. What picked the case is the branch that
    // stored the word it switches on.
    size_t decided_at(size_t at) const {
        const auto select = selects_.find(code_[at + 1]);
        if (select == selects_.end()) return at;
        for (const uint32_t operand : {3u, 4u, 5u}) {
            const auto load = loads_.find(code_[select->second + operand]);
            if (load == loads_.end()) continue;
            const auto stored = last_lost_store_.find(load->second);
            if (stored != last_lost_store_.end()) return stored->second;
        }
        return at;
    }

    const std::vector<uint32_t>& code_;
    const LostScalarWords& lost_;
    const size_t origin_;
    CaseIndex cases_;
    std::unordered_map<uint32_t, uint32_t> owner_;   // a function variable, and its dispatcher
    std::vector<std::vector<Variables>> at_entry_;   // by dispatcher and case
    std::vector<Variables> at_exit_;   // by dispatcher
    std::vector<std::vector<bool>> runs_;   // by dispatcher and case
    Variables in_case_, stored_anywhere_, stored_outside_;
    std::unordered_map<uint32_t, uint32_t> loads_;   // outside the cases: an id, and its variable
    std::unordered_map<uint32_t, size_t> selects_;   // outside the cases: an id, and its place
    std::unordered_map<uint32_t, size_t> last_lost_store_;   // a variable: where it got a marker
    std::unordered_map<uint32_t, int> reached_;   // an id, and the marker its value comes from
    bool ends_ = false;   // the current case ends the wave on some path
    bool grew_ = false;
    std::vector<int> met_;   // union-find over the markers
    std::vector<Effect> effects_;
};

// The guest instruction whose code is at `at`; common code after a case has none of its own.
uint32_t guest_pc_at(const SpirvCompute& b, size_t at) {
    uint32_t pc = 0;
    for (const auto& [offset, mark] : b.guest_pc_marks)
        if (b.function_var_insert + offset <= at) pc = mark;
    return pc;
}

// Puts the ballots of these words' lane masks where their edges asked for them.
void take_from_masks(SpirvCompute& b, std::vector<uint32_t> markers) {
    auto& words = b.lost_scalars.words;
    std::ranges::stable_sort(markers, {}, [&](uint32_t marker) { return words[marker].at; });
    const std::vector<uint32_t> before(
        b.code.begin() + static_cast<std::ptrdiff_t>(b.function_var_insert), b.code.end());
    b.code.resize(b.function_var_insert);
    std::unordered_map<uint32_t, uint32_t> values;
    std::vector<std::pair<size_t, size_t>> moves;   // what is at `first` or later moves by `second`
    size_t copied = 0;
    const auto copy_to = [&](size_t end) {
        b.code.insert(b.code.end(), before.begin() + static_cast<std::ptrdiff_t>(copied),
                      before.begin() + static_cast<std::ptrdiff_t>(end));
        copied = end;
    };
    for (const uint32_t marker : markers) {
        const auto& word = words[marker];
        copy_to(word.at);
        values[kFirstMarker + marker] =
            word.reg == kLostScc ? b.native_wave_any(word.mask)
                                 : b.native_wave_ballot_half(word.mask, word.high ? 1 : 0);
        moves.emplace_back(word.at, b.code.size() - b.function_var_insert - copied);
    }
    copy_to(before.size());
    for (uint32_t& word : b.code)
        if (is_marker(word))
            if (const auto value = values.find(word); value != values.end()) word = value->second;
    const auto moved = [&](size_t& at) {
        const auto next =
            std::ranges::upper_bound(moves, at, {}, &std::pair<size_t, size_t>::first);
        if (next != moves.begin()) at += std::prev(next)->second;
    };
    for (auto& word : words) moved(word.at);
    for (auto& mark : b.guest_pc_marks) moved(mark.first);
    for (auto& dispatcher : b.lost_scalars.dispatchers) {
        moved(dispatcher.end);
        for (auto& one : dispatcher.cases) {
            moved(one.begin);
            moved(one.end);
        }
    }
}

bool is_bool(const LostScalarWords::Word& word) {
    return word.reg == kLostScc || word.reg == kLostVccMask;
}

uint32_t new_marker(SpirvCompute& b, LostScalarWords::Word word) {
    auto& words = b.lost_scalars.words;
    if (!word.mask)
        for (size_t i = 0; i < words.size(); ++i)
            if (words[i].reg == word.reg && !words[i].mask)
                return kFirstMarker + static_cast<uint32_t>(i);
    // Its likely replacement, declared where a zero seed would declare it.
    (void)(is_bool(word) ? b.bfalse() : b.uconst(0));
    words.push_back(word);
    return kFirstMarker + static_cast<uint32_t>(words.size() - 1);
}

// Whether a ballot in the current block hears every lane of the wave. The same terms as the direct
// read of VCC as data (operand_bits), for the compute stage: every lane runs the block, except in a
// loop that they leave one by one.
bool all_lanes_vote(const SpirvCompute& b) {
    return b.is_compute && !b.lost_scalars.loops_lanes_leave && b.native_subgroup_size &&
           b.native_subgroup_size == b.wave_size &&
           (b.wave_size != 64 || saved_mask_physical_launch_matches_original(b));
}

// The lane mask whose bits are the register `reg`, all of them, or 0. `high`: its upper half is.
uint32_t mask_of_word(const SpirvCompute& b, const RegState& rs, int reg, bool& high) {
    if (!all_lanes_vote(b)) return 0;
    if (reg == 106 || reg == 107) {
        high = reg == 107;
        return high && b.wave_size != 64 ? 0 : rs.vcc;
    }
    if (!mask_gives_words(b)) return 0;
    for (const int half : {0, 1}) {
        const auto saved = rs.sreg_bool.find(reg - half);
        if (saved == rs.sreg_bool.end() || rs.sreg_bool_b32.contains(reg - half)) continue;
        high = half == 1;
        return saved->second;
    }
    return 0;
}
}   // namespace

bool scalar_word_lost(const RegState& rs, int reg) {
    return rs.sreg_written.contains(reg) && !rs.sreg.contains(reg) && !rs.sreg_input.contains(reg);
}

uint32_t lost_scalar_marker(SpirvCompute& b, int reg) {
    return new_marker(b, {.reg = reg});
}

uint32_t lost_scalar_edge_marker(SpirvCompute& b, const RegState& rs, int reg) {
    bool high = false;
    const uint32_t mask = mask_of_word(b, rs, reg, high);
    if (!mask) return lost_scalar_marker(b, reg);
    return new_marker(b, {reg, mask, b.code.size() - b.function_var_insert, high});
}

uint32_t lost_scc_marker(SpirvCompute& b, uint32_t mask) {
    if (!mask || !all_lanes_vote(b)) return new_marker(b, {.reg = kLostScc});
    return new_marker(b, {kLostScc, mask, b.code.size() - b.function_var_insert});
}

uint32_t lost_vcc_mask_marker(SpirvCompute& b) {
    return new_marker(b, {.reg = kLostVccMask});
}

bool settle_lost_scalar_words(SpirvCompute& b) {
    auto& lost = b.lost_scalars;
    if (lost.words.empty()) return true;
    for (;;) {
        LostWordFlow flow(b.code, lost, b.function_var_insert);
        const auto& effects = flow.run();
        if (effects.empty()) break;
        std::unordered_set<int> needed;
        for (const auto& [marker, at] : effects) {
            const auto& word = lost.words[static_cast<size_t>(marker)];
            if (!word.mask) {
                const std::string name = word.reg == kLostScc ? "scc"
                                         : word.reg == kLostVccMask
                                             ? "vcc"
                                             : "s" + std::to_string(word.reg);
                log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                         "reason=lost-scalar-word %s was written, its %s was not "
                                         "kept, and the effect at pc=%u depends on it",
                                         name.c_str(), is_bool(word) ? "value" : "dword",
                                         guest_pc_at(b, at));
                return false;
            }
            needed.insert(flow.group(marker));
        }
        std::vector<uint32_t> markers;
        for (uint32_t marker = 0; marker < lost.words.size(); ++marker)
            if (lost.words[marker].mask && needed.contains(flow.group(static_cast<int>(marker))))
                markers.push_back(marker);
        take_from_masks(b, markers);
        for (const uint32_t marker : markers) lost.words[marker].mask = 0;   // it is gone
    }
    for (uint32_t& word : b.code)
        if (is_marker(word))
            word = is_bool(lost.words[word - kFirstMarker]) ? b.bfalse() : b.uconst(0);
    lost = {};
    return true;
}
}   // namespace prosper::gpu
