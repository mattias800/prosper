#include "gpu/recompiler/rdna2_placeholder_trace_memo.hpp"

#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"

#include <algorithm>
#include <iterator>
#include <utility>

namespace prosper::gpu::detail {
namespace {

// A definition in 64 bits: no register or ADDTID offset needs 24.
uint64_t key(uint32_t at, bool block, PlaceholderWord word, PlaceholderOriginTrace::Lanes lanes) {
    const bool active = lanes == PlaceholderOriginTrace::Lanes::Active;
    return uint64_t{at} << 37u | uint64_t{active} << 36u | uint64_t{block} << 35u |
           uint64_t(word.file) << 32u |
           uint64_t(static_cast<uint32_t>(word.reg) & 0xffffffu) << 8u |
           (static_cast<uint32_t>(word.lane + 1) & 0xffu);
}

template <typename Map>
std::optional<bool> answer(const Map& map, uint32_t pc) {
    const auto at = map.find(pc);
    return at == map.end() ? std::nullopt : std::optional<bool>(at->second);
}

template <typename Map>
std::set<int> words_at(const Map& map, uint32_t pc) {
    const auto at = map.find(pc);
    return at == map.end() ? std::set<int>{} : at->second;
}

bool is_memory(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::DS || in.fmt == Rdna2Format::FLAT ||
           in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF ||
           in.fmt == Rdna2Format::MIMG || in.fmt == Rdna2Format::SMEM;
}

}   // namespace

PlaceholderTraceMemo::Told PlaceholderTraceMemo::told(const PlaceholderOriginProgram& program,
                                                      uint32_t pc) {
    Told result;
    if (!program.observations) return result;
    const auto& seen = *program.observations;
    result.native_input = seen.native_inputs.contains(pc);
    result.first_lane = seen.arbitrary_first_lanes.contains(pc);
    result.memory = answer(seen.arbitrary_memory_results, pc);
    result.resource = answer(seen.genuine_resources, pc);
    result.relative = words_at(seen.relative_words, pc);
    result.image = words_at(seen.image_addresses, pc);
    return result;
}

void PlaceholderTraceMemo::clear() {
    told_.clear();
    ids_.clear();
    places_.clear();
    definitions_.clear();
    order_ = 0;
}

void PlaceholderTraceMemo::refresh(const PlaceholderOriginTrace& trace) {
    const PlaceholderOriginProgram& program = trace.program;
    // Another attempt has to assume its loads for itself.
    if (const uint64_t epoch = memory_contract_epoch(); epoch != epoch_) {
        epoch_ = epoch;
        clear();
    }
    if (!program.observations || program.observations->changes.size() == changes_) return;
    const auto& changes = program.observations->changes;
    if (special_words_ != program.observations->supplied_special_words ||
        changes.size() < changes_) {
        clear();
        special_words_ = program.observations->supplied_special_words;
    }
    const auto fresh =
        changes.begin() + static_cast<std::ptrdiff_t>(std::min(changes_, changes.size()));
    std::vector<uint32_t> pcs(fresh, changes.end());
    changes_ = changes.size();
    if (std::ranges::find(pcs, PlaceholderOriginObservations::kAnyInstruction) != pcs.end()) {
        pcs.clear();
        for (const auto& [pc, heard] : told_) pcs.push_back(pc);
    }
    std::vector<uint32_t> outdated;
    for (const uint32_t pc : pcs) {
        const auto known = told_.find(pc);
        if (known == told_.end()) continue;
        Told now = told(program, pc);
        if (known->second.facts == now) continue;
        Heard& heard = known->second;   // stays where it is: expand() below meets this pc alone
        heard.facts = std::move(now);
        for (auto& [definition, step] : heard.made) {
            Step after = expand(trace, definition);
            if (!same_roots(step, after)) outdated.push_back(definition);
            for (const uint32_t from : after.from) definitions_[from].users.push_back(definition);
            step = std::move(after);
        }
    }
    forget(std::move(outdated));
}

bool PlaceholderTraceMemo::same_roots(const Step& one, const Step& other) const {
    const auto covered = [&](const Step& step, const Step& by) {
        return std::ranges::all_of(step.from, [&](uint32_t from) {
            const SharedRoots& roots = definitions_[from].roots;
            return (roots && roots->empty()) || std::ranges::find(by.from, from) != by.from.end();
        });
    };
    return one.own == other.own && covered(one, other) && covered(other, one);
}

void PlaceholderTraceMemo::forget(std::vector<uint32_t> definitions) {
    while (!definitions.empty()) {
        Definition& definition = definitions_[definitions.back()];
        definitions.pop_back();
        if (!definition.order) continue;
        const std::vector<uint32_t> users = std::exchange(definition, {}).users;
        definitions.insert(definitions.end(), users.begin(), users.end());
    }
}

uint32_t PlaceholderTraceMemo::id(uint32_t at, bool block, PlaceholderWord word, Lanes lanes) {
    const auto [found, fresh] =
        ids_.try_emplace(key(at, block, word, lanes), static_cast<uint32_t>(places_.size()));
    if (fresh) {
        places_.push_back({at, block, word, lanes});
        definitions_.emplace_back();
    }
    return found->second;
}

void PlaceholderTraceMemo::search(const PlaceholderOriginTrace& trace, Step& step, uint32_t block,
                                  uint32_t index, PlaceholderWord word, Lanes lanes) {
    const auto& shape = *trace.shape;
    const auto& writers = shape.writers(trace, word);
    const uint32_t first = shape.cfg.blocks[block].first;
    const auto next = std::lower_bound(writers.begin(), writers.end(), index);
    if (next != writers.begin() && *std::prev(next) >= first) {
        step.from.push_back(id(*std::prev(next), false, word, lanes));
        return;
    }
    if (first == 0) step.own.merge(trace.entry(word));
    for (const uint32_t last : trace.predecessors[first])
        step.from.push_back(id(shape.block_of[last], true, word, lanes));
}

void PlaceholderTraceMemo::ask(const PlaceholderOriginTrace& trace, Step& step, uint32_t index,
                               PlaceholderWord word, Lanes lanes) {
    search(trace, step, trace.shape->block_of[index], index, word, lanes);
    // A compiler does not read a constant lane it has not stored: prosper lost the store.
    if (word.file == PlaceholderFile::Spill && word.lane >= 0 &&
        !trace.shape->stored_before(trace, word, index))
        step.own.insert({PlaceholderOrigin::Spill, word});
}

PlaceholderTraceMemo::Step PlaceholderTraceMemo::expand(const PlaceholderOriginTrace& trace,
                                                        uint32_t definition) {
    const auto [index, block, word, lanes] = places_[definition];
    const auto& shape = *trace.shape;
    const auto& program = trace.program;
    Step step;
    if (block) {
        search(trace, step, index, shape.cfg.blocks[index].last + 1, word, lanes);
        return step;
    }
    const auto before = [&](PlaceholderWord input) { ask(trace, step, index, input, lanes); };
    const auto& in = program.instructions[index];
    const bool full_exec = trace.full_exec[index];
    if (word.file == PlaceholderFile::Spill &&
        !(in.fmt == Rdna2Format::VOP3 && in.opcode == 0x361u)) {
        // A lane picked at run time reads whatever the vector write left there, in any lane.
        if (word.lane < 0) {
            step.from.push_back(id(index, false, {PlaceholderFile::Vector, word.reg}, Lanes::All));
            return step;
        }
        // One numbered lane of an interpolated input is a word no program can know: which pixels
        // share a wave is the hardware's choice (leaves_unknowable_lanes in dispatcher/mask_storage.cpp).
        step.own.insert(
            {in.fmt == Rdna2Format::VINTRP ? PlaceholderOrigin::Unloaded : PlaceholderOrigin::Spill,
             word, in.pc});
        return step;
    }
    if (word.file == PlaceholderFile::AddtidSlot) {
        before({PlaceholderFile::Vector, in.src[1].value});
        if (!full_exec) before(word);   // the other lanes keep theirs
        return step;
    }
    if (trace.addtid_spills_only && word.file == PlaceholderFile::Vector &&
        in.fmt == Rdna2Format::DS && in.opcode == kDsOpcodeReadAddtidB32) {
        before({PlaceholderFile::AddtidSlot, static_cast<int>(in.literal)});
        if (lanes != Lanes::Active && !full_exec) before(word);
        return step;
    }
    // DS_SWIZZLE_B32 has no memory in it: each lane gets the word of another lane of the wave.
    if (in.fmt == Rdna2Format::DS && in.opcode == kDsOpcodeSwizzleB32 && !in.ds_gds &&
        word.file == PlaceholderFile::Vector && in.src[0].kind == OperandKind::VGPR) {
        search(trace, step, shape.block_of[index], index,
               {PlaceholderFile::Vector, in.src[0].value}, Lanes::All);
        if (lanes != Lanes::Active && !full_exec) before(word);
        return step;
    }
    // Nor has DS_BPERMUTE_B32, whose first operand picks the lane; in DS_PERMUTE_B32 the lane it came
    // from picked this one.
    if (in.fmt == Rdna2Format::DS && ds_opcode_is_lane_permute(in.opcode) && !in.ds_gds &&
        word.file == PlaceholderFile::Vector && in.src[0].kind == OperandKind::VGPR &&
        in.src[1].kind == OperandKind::VGPR) {
        if (in.opcode == kDsOpcodePermuteB32)
            search(trace, step, shape.block_of[index], index,
                   {PlaceholderFile::Vector, in.src[0].value}, Lanes::All);
        else
            before({PlaceholderFile::Vector, in.src[0].value});
        search(trace, step, shape.block_of[index], index,
               {PlaceholderFile::Vector, in.src[1].value}, Lanes::All);
        if (lanes != Lanes::Active && !full_exec) before(word);
        return step;
    }
    const auto [entry, unheard] = told_.try_emplace(in.pc);
    if (unheard) entry->second.facts = told(program, in.pc);
    const Told& known = entry->second.facts;
    step.told = true;
    const auto inputs = trace.sources(in, word);
    const bool supplied_scalar_load = in.fmt == Rdna2Format::SMEM && known.native_input;
    const auto proved = [&] {
        if (!program.observations) return false;
        return known.memory ? *known.memory : assume_memory_contract(in.pc);
    };
    if (is_memory(in) && !supplied_scalar_load && !proved())
        step.own.insert({PlaceholderOrigin::UnprovedMemoryResult, word, in.pc});
    // The legacy read inventory intentionally declines uninventoried image forms and
    // implicit LDS/GDS sources. Name that gap instead of inventing an unloaded root.
    if ((in.fmt == Rdna2Format::MIMG && trace.image_addresses(in).empty()) ||
        (in.fmt == Rdna2Format::DS && (in.ds_gds || inputs.empty())))
        step.own.insert({PlaceholderOrigin::UnmodelledTransfer, word, in.pc});
    for (const auto input : inputs) before(input);
    // Which lane V_READFIRSTLANE reads is EXEC's choice: an EXEC that nothing fixed gives a value
    // that nothing fixed, even when every lane's own value is known. The analysis has judged the
    // EXEC; without its word a value that prosper lost would look the same.
    if (word.file == PlaceholderFile::Scalar && in.fmt == Rdna2Format::VOP1 && in.opcode == 0x02u &&
        !full_exec && known.first_lane)
        step.own.insert({PlaceholderOrigin::Unloaded, word, in.pc});
    if (word.file == PlaceholderFile::Vector &&
        vector_write_depends_on_old_word(in, lanes == Lanes::Active || full_exec))
        before(word);
    if (word.file == PlaceholderFile::Spill &&
        (word.lane < 0 || in.src[1].kind != OperandKind::InlineInt))
        before(word);
    return step;
}

PlaceholderTraceMemo::SharedRoots
PlaceholderTraceMemo::merge(PlaceholderRoots own, const std::vector<SharedRoots>& inputs) const {
    // Most definitions pass on what one input has, so most results are that input's set.
    const auto largest = std::ranges::max_element(
        inputs, {}, [](const SharedRoots& roots) { return roots->size(); });
    if (largest == inputs.end())
        return own.empty() ? none_ : std::make_shared<const PlaceholderRoots>(std::move(own));
    for (const SharedRoots& roots : inputs)
        if (roots != *largest) own.insert(roots->begin(), roots->end());
    const PlaceholderRoots& most = **largest;
    if (std::ranges::all_of(own, [&](const auto& root) { return most.contains(root); }))
        return *largest;
    own.insert(most.begin(), most.end());
    return std::make_shared<const PlaceholderRoots>(std::move(own));
}

// `open` ends with the finished component; `first` is its oldest member.
void PlaceholderTraceMemo::complete(uint32_t first, std::vector<uint32_t>& open) {
    auto begin = open.end();   // from the back: `open` can hold the whole program in front of it
    while (*--begin != first) {}
    PlaceholderRoots own;
    std::vector<SharedRoots> inputs;
    for (auto member = begin; member != open.end(); ++member) {
        Definition& definition = definitions_[*member];
        own.merge(definition.own);
        for (const uint32_t from : definition.from)
            if (definitions_[from].roots) inputs.push_back(definitions_[from].roots);
    }
    std::ranges::sort(inputs);
    const auto repeated = std::ranges::unique(inputs);
    inputs.erase(repeated.begin(), repeated.end());
    const SharedRoots roots = merge(std::move(own), inputs);
    for (auto member = begin; member != open.end(); ++member) {
        Definition& definition = definitions_[*member];
        definition.roots = roots;
        definition.from = {};
        definition.own.clear();
    }
    open.erase(begin, open.end());
}

// Tarjan's algorithm with its own stack: a program's chain of definitions is thousands long.
bool PlaceholderTraceMemo::solve(const PlaceholderOriginTrace& trace, uint32_t definition,
                                 uint32_t budget) {
    if (definitions_[definition].roots) return true;
    struct Visit {
        uint32_t definition;
        size_t next = 0;
    };
    std::vector<Visit> path;
    std::vector<uint32_t> open;
    const auto enter = [&](uint32_t entered) {
        Step step = expand(trace, entered);   // may add definitions
        if (step.told)
            told_.at(trace.program.instructions[places_[entered].at].pc).made[entered] = step;
        Definition& fresh = definitions_[entered];
        fresh.own = std::move(step.own);
        fresh.from = std::move(step.from);
        for (const uint32_t from : fresh.from) definitions_[from].users.push_back(entered);
        fresh.order = fresh.low = ++order_;
        path.push_back({entered});
        open.push_back(entered);
        ++walked_;
    };
    const uint32_t started = order_;
    enter(definition);
    while (!path.empty()) {
        if (order_ - started > budget) return false;
        Visit& visit = path.back();
        const uint32_t current = visit.definition;
        if (visit.next < definitions_[current].from.size()) {
            const uint32_t from = definitions_[current].from[visit.next++];
            if (!definitions_[from].order)
                enter(from);
            else if (!definitions_[from].roots)
                definitions_[current].low =
                    std::min(definitions_[current].low, definitions_[from].order);
            continue;
        }
        path.pop_back();
        const uint32_t low = definitions_[current].low;
        if (low == definitions_[current].order)
            complete(current, open);
        else if (!path.empty())
            definitions_[path.back().definition].low =
                std::min(definitions_[path.back().definition].low, low);
    }
    return true;
}

PlaceholderTraceMemo::SharedRoots
PlaceholderTraceMemo::roots_before(const PlaceholderOriginTrace& trace, uint32_t index,
                                   PlaceholderWord word, Lanes lanes, uint32_t budget) {
    Step step;
    ask(trace, step, index, word, lanes);
    std::vector<SharedRoots> inputs;
    for (const uint32_t definition : step.from) {
        if (!solve(trace, definition, budget)) {
            clear();   // what the walk left open has no answer
            return nullptr;
        }
        inputs.push_back(definitions_[definition].roots);
    }
    return merge(std::move(step.own), inputs);
}

}   // namespace prosper::gpu::detail
