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
| one switch case: body, service hand-off, exit | `dispatch_case.hpp`, `case_body`, `dispatch_cases`, `case_exit` |
| one unit per cross-lane service | `services/` |
| the trip-bound diagnostic | `trip_bound` |

**The plan is the only input to emission.** `plan_facts` is the part step 9 of
`docs/architecture/IR_CONTROL_FLOW_PLAN.md` replaces. `emit_alu` reads some of its per-pc proofs off
the builder, so `plan_facts` copies `DispatchFacts::emitter_proofs` there, in one place and also
after a refusal: the structured emitter may still take the region and reads the mask-half entries. A few emissions still happen between plan steps, because their order
is part of the module: the merged-NGG entry VCC, and the declaration of the Workgroup scratch array.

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
