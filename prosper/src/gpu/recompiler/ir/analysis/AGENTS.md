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
| `word_fact_census.hpp/.cpp` | the shadow check: each question the emitter asks its own marks, answered again and compared |
| `word_fact_origin.hpp/.cpp` | where a fact went bad, for reading a census line |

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
- **Descriptors and base pointers are `resource` reads.** The emitter binds what the resource table
  resolved and never reads the words, so a bad one does not spoil a load at a Defined address
  (ADR 0027's provenance owns them). At an Arbitrary address the bound comes from the descriptor, so
  then it must be Defined (#5193).
- **A native V_INTERP_P1 is nothing when its P2 overwrites it unseen**; the lowering folds P1 into P2.
- **Gaps, all answered Hard or Arbitrary and never Defined:** `v_writelane`/`v_readlane` spill
  slots; a 32-bit read of half a Wave64 lane mask; `ds_read_addtid`; `v_movrels`; BVH, G16 and A16
  sample addresses; every opcode without a table row (`image_sample_cd*`); a word written as two
  SDWA halves; a word a loop writes in every lane that leaves it, once the loop is over. The last
  needs a set "S minus the header's EXEC", which `LaneSets` cannot name.
- **Implicit-LOD samples are treated as lane-wise.** Their LOD depends on the quad's other lanes;
  that dependence is on filtering, and today's emitter ignores it too. `CONFIDENCE: MED`.
- **The EXEC relations of a loop assume the wave's EXEC.** A SPIR-V loop left per invocation has a
  different one (`relate_phi` in `ir/cfg/exec_values.cpp`). A consumer must keep that admission.

## The census

`shader_inspect --cfg-word-facts` prints it for one program; `test_ir_word_fact_census` runs it over
the committed fixtures. A lower verdict than the old model's is `refines` only when taking away a
loss on ADR 0038's closed list explains it; otherwise it is `unexplained`, sometimes with a hint. Do
not widen that list or an ablation to make cases go away: an ablation that loses most facts
"explains" anything. `downgrade` and `contradicts` print the instruction where the fact went bad.
A consult in a phase resumed after a barrier has no launch state and is only counted.

Tests: `tests/gpu/recompiler/ir/test_ir_word_facts*.cpp`. `_soundness` runs random programs lane by
lane against an independent oracle: extend it when you add a rule about EXEC, joins or loops.
