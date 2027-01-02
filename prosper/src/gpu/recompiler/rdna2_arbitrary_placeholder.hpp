// ADR 0038: retain old successful modules; retry refusals with explicitly unloaded roots.
#pragma once
#include "gpu/recompiler/rdna2_diagnostic_attempt.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace prosper::gpu {
struct RecompileDiagnosticContext;
struct Rdna2Inst;
struct RegState;
struct Operand;
enum class ArbitraryPlaceholderRead { FreshMask, LoopCarry, SpillReload };
struct ArbitraryPlaceholderReads {
    uint64_t fresh_mask = 0, loop_carry = 0, spill_reload = 0;
    uint64_t total() const { return fresh_mask + loop_carry + spill_reload; }
};
bool placeholder_roots_are_unloaded(const PlaceholderRoots&);
void append_unproved_loop_reads(PlaceholderRoots&, const SpirvCompute&, uint32_t header,
                                const std::vector<int>& words);
bool arbitrary_placeholder_attempt_active();
bool arbitrary_placeholder_retry_active();
// A refusal for a word that no path wrote: the retry, which gives such words a value, may pass it.
void doubt_unwritten_word();
// A refused compute program can go through the block dispatcher, whose module can be many times
// slower. Should it wait, because reading an unloaded word may let the structured form through? Asked
// only where that detour is next; true ends this pass without a module. The program comes back with
// the answer false when the structured form is refused either way.
// What is passed here is what the second time around needs of the structured refusal, and
// known_structured_refusal() then returns it: the same words through the same emitter refuse again.
struct StructuredRefusal {
    bool dispatcher_untried = false;
    std::vector<DeferredRecompileDiagnostic> diagnostics;
};
bool defer_dispatcher_retry(const StructuredRefusal& refusal = {});
const StructuredRefusal* known_structured_refusal();
// The same for a pixel program refused for a word that no path wrote: another layout of it cannot
// supply the word either, and the retry may. True ends this pass without a module.
bool defer_other_routes();
// A load round a back edge is asked about before it is emitted, so its contract is not known yet. The
// attempt may assume it holds: a module is returned only if every such load was then emitted under
// that contract, each time. False outside an attempt.
bool assume_memory_contract(uint32_t pc);
// Changes whenever the assumptions so far stop counting; one kept from before must be made again.
uint64_t memory_contract_epoch();
void settle_memory_contract(uint32_t pc, bool holds);
// One emission of a program that is emitted in several forms: what it assumed is its own to prove.
class MemoryContractScope {
public:
    MemoryContractScope();
    ~MemoryContractScope();
    MemoryContractScope(const MemoryContractScope&) = delete;
    MemoryContractScope& operator=(const MemoryContractScope&) = delete;
    // Whether every assumed load had its contract; says which had not.
    static bool holds(const RecompileDiagnosticContext&);
};
bool refuse_arbitrary_scalar_publication(SpirvCompute&, const RegState&, const Rdna2Inst&);
// In the retry: each scalar operand of `in` holds a number, though on some path nothing fixed which.
bool arbitrary_scalar_numbers(const SpirvCompute&, const RegState&, const Rdna2Inst&);
// In the retry: the scalar pair `in` turns into a lane mask holds two numbers, though on some path
// nothing fixed which. Any lanes they name are lanes the guest could have had. Compute only.
// A Wave32 mask is one word.
bool admit_arbitrary_scalar_mask(SpirvCompute&, const RegState&, const Rdna2Inst&, int words = 2);
bool refuse_arbitrary_placeholder_operand(SpirvCompute&, const RegState&, const Rdna2Inst&,
                                          const Operand&, bool* ok);
bool refuse_arbitrary_placeholder_export(SpirvCompute&, const RegState&, const Rdna2Inst&,
                                         bool& ok);
bool refuse_arbitrary_placeholder_old_destination(SpirvCompute&, const RegState&, const Rdna2Inst&,
                                                  bool& ok);
bool refuse_arbitrary_placeholder_relative_source(SpirvCompute&, const RegState&, const Rdna2Inst&,
                                                  bool& ok);
std::vector<uint32_t>
recompile_with_arbitrary_placeholders(const RecompileDiagnosticContext&,
                                      const std::function<std::vector<uint32_t>()>&);
bool admit_arbitrary_placeholder_read(SpirvCompute&, uint32_t pc, ArbitraryPlaceholderRead,
                                      const PlaceholderRoots&);
bool refuse_arbitrary_placeholder_lane_read(SpirvCompute&, const RegState&, const Rdna2Inst&,
                                            bool& ok);
uint32_t read_vector_for_arbitrary_retry(SpirvCompute&, RegState&, const Rdna2Inst&, int, bool&);
uint32_t read_mimg_source_for_arbitrary_retry(SpirvCompute&, RegState&, const Rdna2Inst&, int,
                                              bool&);
// Semantically inert metadata identifies only reads in the selected module, not failed attempts.
ArbitraryPlaceholderReads arbitrary_placeholder_reads(std::span<const uint32_t> module);
} // namespace prosper::gpu
