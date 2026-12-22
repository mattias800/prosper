# `gpu/recompiler/dispatcher` — a divergent CFG run as one loop around a switch

`emit_cfg_state_machine` handles the programs the structured emitters cannot: every lane keeps its
own guest block number, one switch case runs per loop iteration, and a lane that is not in the
selected case does nothing. The code is ordered plan → emission context → cases → services.

| part | files |
| --- | --- |
| entry: builds the plan, then emits the loop and hands back the terminal state | `emit_dispatcher.cpp` |
| the plan (`DispatchPlan`), plain data | `dispatch_plan.hpp`, `dispatch_shape`, `service_plan`, `dispatch_registers`, `dispatch_blocks`, `dispatch_groups`, `mask_storage` |
| validity facts inside the plan (`DispatchFacts`, `EntryM0Tokens`) | `dispatch_facts`, `wave64_mask_facts`, `entry_m0_tokens` |
| which instruction is a service | `service_recognizers` |
| emission context: Function variables, constants, `load_state` / `save_state` | `dispatch_emission.hpp`, `register_variables`, `dispatch_state` |
| which registers may have been written before a block (a read of the others is reported) | `written_words` |
| one switch case: body, service hand-off, exit | `dispatch_case.hpp`, `case_body`, `dispatch_cases`, `case_exit` |
| one unit per cross-lane service | `services/` |
| the trip-bound diagnostic | `trip_bound` |
| the step 9 shadow check: plan facts against the validity analysis; nothing in emission reads it | `shadow/` |

**The plan is the only input to emission.** `plan_facts` is the part step 9 of
`docs/architecture/IR_CONTROL_FLOW_PLAN.md` replaces. `emit_alu` reads some of its per-pc proofs off
the builder, so `plan_facts` copies `DispatchFacts::emitter_proofs` there, in one place and also
after a refusal: the structured emitter may still take the region and reads the mask-half entries. A few emissions still happen between plan steps, because their order
is part of the module: the merged-NGG entry VCC, and the declaration of the Workgroup scratch array.

**What the validity analysis answers** (`ir/analysis`, plan step 9). The question behind each fact,
asked of `WordFacts` for the region's own blocks and `shadow/region_entry`:

| field | question, or what it is instead |
| --- | --- |
| `scalar_words` without `halves.relayed_words`, `scalar_scc` without `kRelayedScc` | is the word Defined, with domain Data, at the block entry, in the reader's EXEC |
| `masks`; Wave32 `masks`, `pairs` | is the pair (the word) Defined and readable as a mask at the block entry. Also a tag, see below |
| `ambiguous`, `ambiguous_pairs` | only a tag, see below |
| `halves.relayed_vectors`, `nonarbitrary_vectors`, `active_vectors.current` | validity of the VGPR at the block entry: Defined, Defined in the entry EXEC, Arbitrary or Hard |
| `halves.defined_slots`, `lane_written_vgprs`, `memory_*` | validity (and `loaded`) of a spill slot: the analysis has no slots yet |
| `entry_m0.in`, `m0_tokens` | validity: Hard. That the save and the restore of the token read no value is a rule about those two instructions |
| `vcc_*_pcs`, `scalar_data_writelane_pcs`, `scalar_scc_branch_pcs` | are the sources (and the other VCC word) Defined and Data at the pc |
| `mask_zero_compare_pcs`, `exec_saved_compare_pcs`, `mask_reduction_pcs`, `saved_mask_pair_compare_pcs`, the keys of `mbcnt_mask_root_for_pc` | is the mask operand Defined and a mask at the pc |
| `halves.pair_def_pc`, `slots`, `sregs`, `slot_domains`, `wave64_mask_half_sreg_in`, `wave64_mask_readlane_half_for_pc`, the writelane alias sets, the values of `mbcnt_mask_root_for_pc`, `terminal_mask_half_slots` | not validity: which mask, which half, or which domain a place holds |
| `spill_mask_keys`, `readlane_words`, `active_vectors_after`, `reachable` | not validity: storage and bookkeeping of the plan |

**A tag the analysis cannot replace:** `masks` and `ambiguous` also say which Function variable
(Bool or uint) holds a pair. For the analysis two plain words are a mask as well, so a pair that is
a mask on one path and data on the other is Defined, and so are the words of a VCC that was written
as data but kept as a Bool. A switch-over must keep the tag, or the reload picks one path's variable
for both.

`shader_inspect --cfg-dispatch-facts` prints the comparison for one program, a case per reader.
`effect=admits` and `effect=refuses` are the ones a switch-over would feel; `gap` names what the
analysis does not model (spill slots, half a mask, `ds_read_addtid`). A case without a gap needs an
explanation before the switch-over. A region the plan refused is not compared.

**A service has a fixed shape**: `declare` (Function variables), `initialize`, `reset` at the top of
every iteration, `publish` in the case that selected it, and `emit_phase` after the switch, where
every lane arrives together. `CrossLaneServices` runs all of them in one fixed order. Phases reuse the
same Workgroup scratch array, so a new service states its slots in `ScratchLayout`. A block ends at
one service or one terminator, never both (`BlockEnd`).

**The order of `SpirvCompute` calls is a contract**, including calls inside argument lists: ids are
allocated in call order. `tests/gpu/recompiler/dispatcher/` pins the module digest of every service
kind across stages and wave widths, because the shader corpus reaches fewer than half of the kinds.

Register-level lowering does not live here (`ir/ops`, `ir/lower`, `rdna2_emit_alu.cpp`), and neither
does the choice between this route and the structured one (`emit_body`).
