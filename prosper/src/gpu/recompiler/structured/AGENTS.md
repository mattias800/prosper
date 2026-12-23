# `gpu/recompiler/structured` — how `emit_body` lays out control flow

`emit_body` (`rdna2_emit_cfg.cpp`) prepares the proofs of one instruction body and then tries the
routes in this folder. Each unit takes a `BodyRequest` (the arguments of the call) and emits into the
same builder and `RegState`.

| file | job |
| --- | --- |
| `body_request` | the arguments as one value; hands a whole body to the dispatcher, or back to `emit_body` in barrier phases |
| `barrier_phases` | a compute body split at its guest barriers, each phase emitted as its own region |
| `counted_loop` | a program whose one loop is a recognized counted loop: prelude, loop, postlude |
| `body_shape` | what the if and loop detectors found, and which layouts that allows; emits nothing |
| `body_route` | the choice for every other program: dispatcher, straight-line, or structured regions |
| `regions` | nested ifs and the walk between them; the if and if/else joins |
| `exec_loop` | one loop that leaves on EXEC, VCC or SCC |
| `loop_phis` | what both loop emitters share: the registers a loop writes, their header phis, and the check block's values |
| `loop_vcc_numbers` | a half of VCC that is a number on one edge of a loop header and a mask on another: its header phi has an invented zero, so the loop is refused if anything uses it (#2420) |
| `range_emitter` | the branch-free instructions between branches, and the position all units share |

**A route may only decline while it has emitted nothing.** `RouteResult::NotTaken` promises that. Once
words are written the only answers are `Emitted` and `Refused`: a half-written construct is invalid
SPIR-V that no later check catches.

**The order of `SpirvCompute` calls is a contract**, as in `dispatcher/`. `detect_*` and the cursors
decide the shape; `ir/cfg/state_placement` decides which registers a join merges. Step 11 of
`docs/architecture/IR_CONTROL_FLOW_PLAN.md` replaces these emitters.

The dispatcher is not here (`dispatcher/`), and neither is instruction lowering (`emit_alu`, `ir/`).
