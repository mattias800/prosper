#pragma once

#include <cstdint>

namespace prosper::host {

// Native commitment/protection observation ONLY; the caller must first authenticate the exact
// section view and keep HLE-managed topology stable. Untracked native remap/protection mutations
// are outside that contract. No reads, commits, currentness, ordering or physical alias authority.
bool committed_section_range(uint64_t address, uint64_t bytes, uint64_t view_base);

// The same kind of observation: the run of alike committed, readable section pages around `at`.
bool readable_section_region(uint64_t at, uint64_t& begin, uint64_t& end);

// Whether pages in this state and with this protection (both as VirtualQuery gives them) may be read,
// or written.
bool region_allows(unsigned long state, unsigned long protection, bool write);

// Moves `at` past a run of pages, at most to `end`, when `protection` (what VirtualQuery said of
// them) closes them only over a kept compute result.
bool skip_kept_run(unsigned long protection, uint64_t& at, uint64_t end, bool write);

// Compute results that wait for a reader go home through a second view of this section, whose first
// byte is physical address `physical`. Without that view no result waits.
void back_guest_results_with(void* section, uint64_t physical, uint64_t bytes);

} // namespace prosper::host
