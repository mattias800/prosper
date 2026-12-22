// region_comparison.cpp -- see region_comparison.hpp.
#include "gpu/recompiler/dispatcher/shadow/region_comparison.hpp"

#include "gpu/recompiler/dispatcher/shadow/region_entry.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <utility>

namespace prosper::gpu::dispatcher::shadow {

using namespace ir::analysis;

namespace {

constexpr uint32_t kReadlane = 0x360, kWritelane = 0x361;

struct Loss {
    const char* reason;
    WordFactAblations ablate;
    bool listed = true;   // on ADR 0038's closed list
};

// The same losses, under the same names, as ir/analysis' word_fact_census: in a dispatcher program
// a dropped owner is the block relay's.
constexpr Loss kLosses[] = {
    {"relay coarsened to four flags", {.drop_owners_at_entries = true}},
    {"single-pass loop check", {.loop_written_hard = true}},
    {"two-sided owner needed", {.one_sided = true}},
    {"only by losing the owner of an all-lanes EXEC",
     {.drop_owners_at_entries = true, .full_exec_has_owner = true},
     false},
};

Validity read_validity(const WordFacts& facts, const FactState& state, LaneSet exec,
                       const WordRead& read) {
    SourceFacts source;
    add_source(source, facts.program(), facts.lanes(), state, read);
    return facts.lanes().validity({source.defined_in, source.no_hard_in, Domain::Data, false},
                                  exec);
}

// The read as a question about validity alone: what an access does with an arbitrary address, and
// that a descriptor's words are not read, are rules about the consumer.
WordRead bare(WordRead read, WordId word, bool half_replaced) {
    read.must_be_defined = read.resource = false;
    if (half_replaced) return {.word = word, .every_lane = read.every_lane, .any_domain = true};
    return read;
}

bool is_strict(const Rdna2Inst& in, const StepProgram& program, uint32_t inst, WordId word) {
    if (word < kVgprWords) return true;   // operand_bits refuses a word without a value
    if (in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF ||
        in.fmt == Rdna2Format::MIMG || in.fmt == Rdna2Format::FLAT || in.fmt == Rdna2Format::DS)
        return true;
    return std::ranges::any_of(program.writes_of(program.steps[inst]), [](const WordWrite& write) {
        return write.rule == WriteRule::LaneMask || write.rule == WriteRule::FirstLane;
    });
}

// The instruction a fact_origin line names, or kNone: "write 104 v_cmp_gt_f32 s58 ...".
uint32_t origin_inst(std::span<const Rdna2Inst> ins, const std::string& origin) {
    const size_t digit = origin.find_first_of("0123456789");
    if (origin.starts_with("launch") || digit == std::string::npos) return ir::cfg::kNone;
    const auto pc = static_cast<uint32_t>(std::strtoul(origin.c_str() + digit, nullptr, 10));
    const auto at = std::ranges::find(ins, pc, &Rdna2Inst::pc);
    return at == ins.end() ? ir::cfg::kNone : static_cast<uint32_t>(at - ins.begin());
}

ir::cfg::ExecValues dispatcher_exec_values(const ir::cfg::GuestCfg& cfg,
                                           std::span<const Rdna2Inst> ins) {
    return ir::cfg::build_exec_values(cfg, ins,
                                      {.dispatch_reloads = true, .ancestor_relations = true});
}

}   // namespace

RegionFacts::RegionFacts(const SpirvCompute& b, const DispatchRequest& request,
                         const RegState& initial, const DispatchPlan& plan)
    : ins(request.ins) {
    cfg = ir::cfg::build_guest_cfg(ins,
                                   {.split_at_services = true,
                                    .services = &plan.services.service_pcs,
                                    .linearized = plan.shape.graphics ? &request.safe : nullptr});
    if (cfg.blocks.size() != plan.blocks.starts.size()) return;   // plan_blocks kept its own graph
    values = dispatcher_exec_values(cfg, ins);
    options = region_options(initial, b.wave_size);
    const LaneSets lanes(cfg, ins, values, options.wave_size, options.entry_exec_full);
    entry = region_entry(initial, b.wave_size, plan.registers.direct_descriptor_sregs,
                         lanes.of(values.exec_before[cfg.blocks.front().first]))
                .fact();
    facts = solve({});
}

std::unique_ptr<WordFacts> RegionFacts::solve(const WordFactAblations& ablate) const {
    WordFactOptions with = options;
    with.ablations = ablate;
    return std::make_unique<WordFacts>(cfg, ins, values, entry, with);
}

// Which gap of the analysis the origin of a worse answer is, by the instruction it names.
FactGap RegionComparison::gap_at(const std::string& origin) const {
    const uint32_t inst = origin_inst(region_.ins, origin);
    if (inst == ir::cfg::kNone) return FactGap::None;
    const Rdna2Inst& in = region_.ins[inst];
    if (in.fmt == Rdna2Format::VOP3 && (in.opcode == kReadlane || in.opcode == kWritelane))
        return FactGap::SpillSlot;
    if (addtid_spill_word(in) >= 0) return FactGap::Addtid;
    // Every lane of the word is there: what cannot be read is one half of a lane mask.
    if (origin.find(" in=all/all ") != std::string::npos) return FactGap::MaskHalf;
    const uint32_t block = block_of(region_.cfg, inst);
    if (!origin.starts_with("write") || block == ir::cfg::kNone) return FactGap::None;
    const FactState after = facts_.facts_at(block, inst + 1);
    const StepProgram& program = facts_.program();
    const bool wrote_mask =
        std::ranges::any_of(program.writes_of(program.steps[inst]), [&](const WordWrite& write) {
            return facts_.fact(after, write.word).domain != Domain::Data;
        });
    return wrote_mask ? FactGap::MaskHalf : FactGap::None;
}

void RegionComparison::explain_better(FactCase& asked, const Question& question) {
    asked.compare = WordCompare::Unexplained;
    for (int i = 0; i < static_cast<int>(std::size(kLosses)); ++i) {
        auto& facts = ablated_[i];
        if (!facts) facts = region_.solve(kLosses[i].ablate);
        if (question(*facts) < asked.plan) continue;
        asked.reason = kLosses[i].reason;
        if (kLosses[i].listed) asked.compare = WordCompare::Refines;
        return;
    }
}

void RegionComparison::explain_worse(FactCase& asked, uint32_t inst, bool in_block) {
    asked.compare =
        asked.analysis == Validity::Hard ? WordCompare::Contradicts : WordCompare::Downgrade;
    // A Hard answer is traced through what is Hard: an Arbitrary source on the way is not why. A
    // block-entry question is about the value before the block's first instruction.
    asked.reason =
        fact_origin(facts_, region_.cfg, region_.ins, inst, false, in_block ? kNoWord : asked.word,
                    asked.analysis == Validity::Hard ? Validity::Arbitrary : Validity::Defined);
    asked.gap = gap_at(asked.reason);
}

void RegionComparison::compare(FactCase asked, uint32_t inst, bool in_block,
                               const Question& question) {
    asked.analysis = question(facts_);
    if (asked.analysis == asked.plan) {
        ++record_.equal;
        return;
    }
    const auto [at, fresh] = census_.seen_.try_emplace(
        {asked.field, asked.pc, asked.word, asked.pair, asked.plan, asked.analysis},
        census_.cases_.size());
    if (!fresh) return;
    if (asked.analysis < asked.plan)
        explain_better(asked, question);
    else
        explain_worse(asked, inst, in_block);
    census_.cases_.push_back(std::move(asked));
}

void RegionComparison::reader(uint32_t block, const EntryReader& reader) {
    const uint32_t first = region_.cfg.blocks[block].first;
    const WordRead read = bare(reader.read, reader.word, reader.half_replaced);
    const PlanAnswer plan = plan_answer(plan_, region_.options.wave_size, block, read);
    const Rdna2Inst& in = region_.ins[reader.inst];
    // Saving and restoring a token M0 reads no value (Wave64BlockFacts::m0_tokens).
    if (plan.field == FactField::EntryM0 && in.fmt == Rdna2Format::SOP1 && in.opcode == 0x03 &&
        (in.dst.value == kM0Word || in.src[0].value == kM0Word))
        return;
    const bool in_entry_exec =
        plan.defined_in_entry_exec &&
        facts_.lanes().within(facts_.exec_before(reader.inst), facts_.exec_before(first));
    FactCase asked;
    asked.field = plan.field;
    asked.block_pc = region_.ins[first].pc;
    asked.pc = in.pc;
    asked.word = reader.word;
    asked.pair = read.pair_hi != kNoWord;
    asked.plan = in_entry_exec ? Validity::Defined : plan.validity;
    asked.strict = is_strict(in, facts_.program(), reader.inst, reader.word) &&
                   (reader.word >= kVgprWords || !plan.marked);
    asked.must_be_defined = reader.read.must_be_defined;
    asked.resource = reader.read.resource;
    // The value is the one at the entry, the lanes are the reader's.
    compare(asked, first, false, [&](const WordFacts& facts) {
        return read_validity(facts, *facts.facts_at_entry(block), facts.exec_before(reader.inst),
                             read);
    });
}

void RegionComparison::block_entries() {
    for (uint32_t block : region_.cfg.rpo) {
        const FactState* entry = facts_.facts_at_entry(block);
        if (!entry || entry->empty() || !plan_knows_block(plan_, region_.options.wave_size, block))
            continue;
        for (const EntryReader& found : entry_readers(region_.cfg, facts_, block))
            reader(block, found);
    }
}

void RegionComparison::proof(FactField field, uint32_t inst, bool plan_proves, WordId word,
                             const Question& question) {
    FactCase asked;
    asked.field = field;
    asked.pc = asked.block_pc = region_.ins[inst].pc;
    asked.word = word;
    asked.plan = plan_proves ? Validity::Defined : Validity::Hard;
    asked.strict = asked.must_be_defined = true;
    // An Arbitrary scalar proves nothing here either.
    compare(asked, inst, word == kNoWord, [&](const WordFacts& facts) {
        return question(facts) == Validity::Defined ? Validity::Defined : Validity::Hard;
    });
}

void RegionComparison::pc_proofs() {
    const bool wave64 = region_.options.wave_size == 64;
    const auto& proofs = plan_.facts.emitter_proofs;
    const auto& masks = plan_.facts.wave64;
    const StepProgram& program = facts_.program();
    for (uint32_t block : region_.cfg.rpo) {
        if (!plan_knows_block(plan_, region_.options.wave_size, block)) continue;
        const auto& guest = region_.cfg.blocks[block];
        for (uint32_t inst = guest.first; inst <= guest.last; ++inst) {
            const Rdna2Inst& in = region_.ins[inst];
            const auto all_reads = [&, inst, block](const WordFacts& facts) {
                const FactState state = facts.facts_at(block, inst);
                Validity worst = Validity::Defined;
                for (const WordRead& read : program.reads_of(program.steps[inst]))
                    worst = join(worst, read_validity(facts, state, facts.exec_before(inst), read));
                return worst;
            };
            const auto and_word = [&, inst, block](WordId word) {
                return [&, inst, block, word](const WordFacts& facts) {
                    return join(all_reads(facts),
                                read_validity(facts, facts.facts_at(block, inst),
                                              facts.exec_before(inst), {.word = word}));
                };
            };
            const auto one_word = [&, inst, block](WordId word) {
                return [&, inst, block, word](const WordFacts& facts) {
                    return read_validity(facts, facts.facts_at(block, inst),
                                         facts.exec_before(inst), {.word = word});
                };
            };
            if (in.fmt == Rdna2Format::SOPP && (in.opcode == 0x04 || in.opcode == 0x05))
                proof(FactField::SccBranch, inst,
                      (wave64 ? masks.scalar_scc_branch_pcs
                              : plan_.facts.wave32_words.scalar_scc_branches)
                          .contains(in.pc),
                      kSccWord, one_word(kSccWord));
            if (!wave64) continue;
            if (writes_vcc_word_as_scalar(in)) {
                const WordId sibling = static_cast<WordId>(in.dst.value ^ 1);
                proof(FactField::VccScalarWrite, inst,
                      proofs.vcc_b32_scalar_result_pcs.contains(in.pc), kNoWord, all_reads);
                proof(FactField::VccScalarWrite, inst,
                      proofs.vcc_b32_scalar_pair_pcs.contains(in.pc), sibling, and_word(sibling));
            }
            if (proofs.vcc_pack_scalar_pair_pcs.contains(in.pc))
                proof(FactField::VccScalarWrite, inst, true, kVccWord + 1, and_word(kVccWord + 1));
            if (proofs.vcc_bfe_u64_scalar_result_pcs.contains(in.pc))
                proof(FactField::VccScalarWrite, inst, true, kNoWord, all_reads);
            if (masks.scalar_data_writelane_pcs.contains(in.pc))
                proof(FactField::WritelaneData, inst, true, scalar_word(in.src[0].value),
                      one_word(scalar_word(in.src[0].value)));
            if (masks.mask_zero_compare_pcs.contains(in.pc) ||
                masks.exec_saved_compare_pcs.contains(in.pc) ||
                masks.mask_reduction_pcs.contains(in.pc) ||
                masks.mbcnt_mask_root_for_pc.contains(in.pc) ||
                plan_.facts.saved_mask_pair_compare_pcs.contains(in.pc))
                proof(FactField::MaskRead, inst, true, kNoWord, all_reads);
        }
    }
}

}   // namespace prosper::gpu::dispatcher::shadow
