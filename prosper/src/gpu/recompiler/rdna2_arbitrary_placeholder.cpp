#include <cstdint>
#include "gpu/recompiler/ir/analysis/emission_facts.hpp"
#include "gpu/recompiler/rdna2_native_fragment_collectives.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include <vector>
#include <functional>
#include <string>
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_diagnostic_attempt.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/slow_translation_note.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder_observation.hpp"
#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <utility>

namespace prosper::gpu {
namespace {
// One pass over a program, without (strict) or with a value for the words that no path wrote.
struct Pass {
    bool refused = false;   // to its end, with nothing deferred: another time refuses as well
    bool eligible = false, doubted = false, native_collectives = false;
    std::vector<DeferredRecompileDiagnostic> diagnostics;
    std::optional<StructuredRefusal> structured;
};
struct FirstRound {
    Pass strict, allowing;
};
struct Attempt {
    bool allow = false, eligible = false;
    FirstRound* first = nullptr;
    // The marks refused a read whose word was not simply never written: they may only have forgotten
    // what the validity analysis, which the retry can ask, still proves.
    bool doubted = false;
    bool structured_first = false, deferred = false;   // defer_dispatcher_retry
    std::set<uint32_t> assumed;   // loads by pc
    std::map<uint32_t, bool> contracts;   // whether each emission of it had the contract

    std::optional<uint32_t> unproved() const {
        for (const uint32_t pc : assumed)
            if (const auto at = contracts.find(pc); at == contracts.end() || !at->second) return pc;
        return std::nullopt;
    }
};
thread_local Attempt* current = nullptr;
thread_local uint64_t contract_epoch = 0;
struct Scope {
    Attempt state;
    Attempt* previous = std::exchange(current, &state);
    Scope() { ++contract_epoch; }
    ~Scope() {
        current = previous;
        ++contract_epoch;
    }
};
} // namespace

bool placeholder_roots_are_unloaded(const PlaceholderRoots& roots) {
    return !roots.empty() && std::all_of(roots.begin(), roots.end(), [](const auto& root) {
        return root.origin == PlaceholderOrigin::Unloaded;
    });
}

bool arbitrary_placeholder_attempt_active() {
    return current != nullptr;
}

bool arbitrary_placeholder_retry_active() {
    return current && current->allow;
}

void doubt_unwritten_word() {
    if (current) current->doubted = true;
}

bool defer_dispatcher_retry(const StructuredRefusal& refusal) {
    if (!current || !current->structured_first ||
        !(current->allow || current->eligible || current->doubted))
        return false;
    (current->allow ? current->first->allowing : current->first->strict).structured = refusal;
    current->deferred = true;
    return true;
}

const StructuredRefusal* known_structured_refusal() {
    if (!current || current->structured_first) return nullptr;
    const Pass& pass = current->allow ? current->first->allowing : current->first->strict;
    return pass.structured ? &*pass.structured : nullptr;
}

bool defer_other_routes() {
    if (!current || !current->structured_first || current->allow || !current->eligible)
        return false;
    return current->deferred = true;
}

uint64_t memory_contract_epoch() {
    return contract_epoch;
}

bool assume_memory_contract(uint32_t pc) {
    if (!current) return false;
    current->assumed.insert(pc);
    return true;
}

void settle_memory_contract(uint32_t pc, bool holds) {
    if (!current) return;
    const auto [at, inserted] = current->contracts.emplace(pc, holds);
    if (!inserted) at->second = at->second && holds;
}

namespace {
void forget_memory_contracts() {
    ++contract_epoch;
    if (!current) return;
    current->assumed.clear();
    current->contracts.clear();
}
}   // namespace

MemoryContractScope::MemoryContractScope() {
    forget_memory_contracts();
}

MemoryContractScope::~MemoryContractScope() {
    forget_memory_contracts();
}

bool MemoryContractScope::holds(const RecompileDiagnosticContext& diagnostic) {
    const auto pc = current ? current->unproved() : std::nullopt;
    if (pc)
        log_recompile_diagnostic(diagnostic, "assumed-load-unproved", "alu",
                                 "pc=%u a word loaded here was admitted before the load was "
                                 "emitted, and its address or descriptor is not known",
                                 *pc);
    return !pc;
}

namespace {
// Compiles one pass, or repeats the refusal that the first round ended it with.
std::vector<uint32_t> run_pass(const std::function<std::vector<uint32_t>()>& compile,
                               Attempt& state, Pass& pass, RecompileDiagnosticAttempt& said,
                               bool& native_collectives) {
    if (!state.structured_first) {
        state.eligible = state.eligible || pass.eligible;
        state.doubted = state.doubted || pass.doubted;
        if (pass.refused) {
            native_collectives = pass.native_collectives;
            said.say_again(pass.diagnostics);
            return {};
        }
    }
    const bool deferred = std::exchange(state.deferred, false);
    auto module = recompile_native_fragment_collectives(compile, native_collectives);
    if (state.structured_first && module.empty())
        pass = {.refused = !state.deferred,
                .eligible = state.eligible,
                .doubted = state.doubted,
                .native_collectives = native_collectives,
                .diagnostics = said.records(),
                .structured = std::move(pass.structured)};
    state.deferred = state.deferred || deferred;
    return module;
}

// Without a module and with `deferred` set, nothing was said about the program: ask again without
// `structured_first`.
std::vector<uint32_t> attempt(const RecompileDiagnosticContext& diagnostic,
                              const std::function<std::vector<uint32_t>()>& compile,
                              bool structured_first, FirstRound& first, bool& deferred) {
    Scope scope;
    scope.state.structured_first = structured_first;
    scope.state.first = &first;
    const MissingRegisterReadSelection missing_reads;
    RecompileDiagnosticAttempt original;
    bool native_collectives = false;
    auto module = run_pass(compile, scope.state, first.strict, original, native_collectives);
    if (!module.empty() || !(scope.state.eligible || scope.state.doubted)) {
        original.commit();
        missing_reads.selected(diagnostic, module);
        return module;
    }
    scope.state.allow = true;
    forget_memory_contracts();
    RecompileDiagnosticAttempt retry;
    const ir::analysis::EmissionFacts facts;
    module = run_pass(compile, scope.state, first.allowing, retry, native_collectives);
    if (!module.empty() && !MemoryContractScope::holds(diagnostic)) module.clear();
    if (module.empty() && scope.state.deferred) {
        retry.discard();
        original.discard();
        deferred = true;
        return module;
    }
    if (module.empty()) {
        // The retry's own refusal explains a program only if the first attempt called for it.
        if (scope.state.eligible) {
            original.replace_with(retry);
        } else {
            original.note_failed_retry("arbitrary-placeholders", retry);
            retry.discard();
            original.commit();
        }
        return module;
    }
    original.replace_with(retry);
    const auto reads = arbitrary_placeholder_reads(module);
    report_translation(diagnostic.program_address, {.stage = diagnostic.stage,
                                                    .admits_placeholders = true,
                                                    .fresh_mask = reads.fresh_mask,
                                                    .loop_carry = reads.loop_carry});
    missing_reads.selected(diagnostic, module);
    return module;
}
}   // namespace

std::vector<uint32_t>
recompile_with_arbitrary_placeholders(const RecompileDiagnosticContext& diagnostic,
                                      const std::function<std::vector<uint32_t>()>& compile) {
    if (current) return compile();
    observe_arbitrary_placeholder_check();
    const SlowTranslationNote slow(diagnostic.program_address);
    FirstRound first;
    bool deferred = false;
    auto module = attempt(diagnostic, compile, true, first, deferred);
    return deferred ? attempt(diagnostic, compile, false, first, deferred) : module;
}

bool admit_arbitrary_placeholder_read(SpirvCompute& b, uint32_t pc, ArbitraryPlaceholderRead kind,
                                      const PlaceholderRoots& roots) {
    // Owned packets retain their independent genuine-entry/runtime-validity contract.
    if (!current || b.is_fragment_packet()) return false;
    if (!placeholder_roots_are_unloaded(roots)) {
        current->doubted = true;
        return false;
    }
    current->eligible = true;
    if (!current->allow) return false;
    const char* const name = kind == ArbitraryPlaceholderRead::FreshMask     ? "fresh-mask:"
                             : kind == ArbitraryPlaceholderRead::SpillReload ? "spill-reload:"
                                                                             : "loop-carry:";
    const std::string marker =
        std::string("Prosper.ArbitraryPlaceholderRead=") + name + std::to_string(pc);
    std::vector<uint32_t> words;
    b.pstr(words, marker.c_str());
    SpirvCompute::putv(b.debug, Op_ModuleProcessed, words);
    return true;
}
} // namespace prosper::gpu
