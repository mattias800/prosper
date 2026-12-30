#pragma once

namespace prosper::gpu {
struct SpirvCompute;
struct RegState;
struct Rdna2Inst;

// Complete native guest waves from authentic local/control words at original entry. Unknown
// indirect group counts remain unknown; current producer/source and immutable-program proofs
// are still required, independently of this conditional local-entry prerequisite.
bool native_compute_launches_full_waves(const SpirvCompute&);
// The host subgroup starts with exactly the lanes of the guest wave, which may be fewer than all.
bool native_compute_knows_entry_exec(const SpirvCompute&);
bool native_compute_has_complete_entry(const SpirvCompute&);   // the same, for Wave64 programs
// Authenticate the launch identity captured by the saved-mask original-body initializer.
// Fragments retain their separate exact-subgroup contract; compute tokens cannot become fragments.
bool saved_mask_physical_launch_matches_original(const SpirvCompute&);
// Direct native compute half reloads need this launch authority in addition to current slot identity.
bool native_mask_half_readlane_has_physical_launch(const SpirvCompute&, const Rdna2Inst&);
// Conservative original launch-DATA precondition for the uniform EXEC-to-MOV producer prefix.
// `scc_written`: an instruction before this one wrote SCC.
bool native_uniform_mov_entry_sources(const RegState*, const Rdna2Inst&, bool scc_written);
bool native_uniform_exec_mov_has_full_participation(const SpirvCompute&, const Rdna2Inst&);
}   // namespace prosper::gpu
