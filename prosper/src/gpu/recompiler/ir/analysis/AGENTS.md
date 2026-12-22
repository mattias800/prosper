# `gpu/recompiler/ir/analysis` — one analysis of register validity

Step 8b of `docs/architecture/IR_CONTROL_FLOW_PLAN.md`; the design is
`docs/adr/0038-one-definedness-analysis.md`. For every state word and program point it answers: does
prosper hold the value hardware holds there (**Defined**), a value hardware could have held
(**Arbitrary**), or neither (**Hard**)? **Shadow only: nothing in emission reads it.** The unsafe
error here is a fact that claims too much, because a consumer would then accept a shader that reads
garbage. When a rule is in doubt, answer Hard.

It allocates no SPIR-V id and calls no `SpirvCompute`. Register state, admission and refusals stay
with the emitter; EXEC identities and their subset relations come from `ir/cfg/exec_values`.

| path | role |
| --- | --- |
| `word_fact.hpp` | the lattice: `Validity`, `Domain`, `WordFact`, their joins |
| `lane_sets.hpp/.cpp` | the order on lane sets: subset, meet, the partition rule, which names a block entry may use |
| `state_words.hpp` | the word numbering and the dense index over the words a program names |
| `steps.hpp` | `Step`: one instruction as reads and writes. The only thing the transfer sees |
| `step_scalar.cpp`, `step_vector.cpp`, `step_memory.cpp` | the builders, per format family; `step_builder.hpp` is their shared, internal half |
| `transfer.hpp/.cpp` | applies a `Step` to the facts |
| `joins.hpp/.cpp` | the facts at a block entry from its predecessors, with the EXEC-empty edge |
| `word_facts.hpp/.cpp` | the solver, and the queries (`facts_at`, `validity`) |

ISA knowledge belongs in the builders, read from `rdna2_instruction_effects`; do not add an opcode
list anywhere else. A row the table does not describe makes every word Hard.

## What is not obvious

- **A fact is two lane sets, not `{inside, outside, owner}`.** ADR 0038 sketches one owner with a
  validity on each side. Two such facts with nested owners and different outsides have two
  incomparable lower bounds, so their join is not unique. `defined_in` and `no_hard_in` carry the
  same information and join separately, each as a meet in a tree.
- **There is no `assumptions` field.** The solver iterates to a fixpoint, so nothing is ever
  assumed about a back edge.
- **A lane set is a name for one dynamic instance of an EXEC value.** Round a loop, a value the body
  defines names the previous iteration's lanes, so a block entry keeps a name only if its
  definition strictly dominates the block. The block's own EXEC may be named there when the fact
  covers EXEC on every incoming edge.
- **A scalar's fact reads "whenever this set is not empty".** `v_readfirstlane` under a narrowed
  EXEC produces one: with EXEC empty it returns lane 0. EXEC itself is the exception: it must be
  Defined outright to be written under, because where prosper's EXEC is empty and hardware's is
  not, hardware writes lanes prosper does not. `test_ir_word_facts_soundness` found that.
- **A 32-bit read of half a Wave64 lane mask is Hard**, as are `ds_read_addtid`, `v_movrels` and the
  derivative, A16 and BVH image addresses. These are gaps to fill, not properties of hardware.
- **Implicit-LOD samples are treated as lane-wise.** Their LOD depends on the quad's other lanes;
  that dependence is on filtering, and today's emitter ignores it too. `CONFIDENCE: MED`.
- **The EXEC relations of a loop assume the wave's EXEC.** A SPIR-V loop left per invocation has a
  different one (`relate_phi` in `ir/cfg/exec_values.cpp`). A consumer must keep that admission.

Tests: `tests/gpu/recompiler/ir/test_ir_word_facts*.cpp`. `_soundness` runs random programs lane by
lane against an independent oracle: extend it when you add a rule about EXEC, joins or loops.
