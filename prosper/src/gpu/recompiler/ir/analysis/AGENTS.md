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
| `step_scalar.cpp`, `step_vector.cpp`, `step_memory.cpp`, `step_spill.cpp` | the builders, per format family and one for spills; `step_builder.hpp` is their shared, internal half |
| `spill_slots.hpp/.cpp` | which slots a program names: constant lanes, and the constant M0 an ADDTID address needs |
| `transfer.hpp/.cpp` | applies a `Step` to the facts |
| `joins.hpp/.cpp` | the facts at a block entry from its predecessors, with the EXEC-empty edge |
| `word_facts.hpp/.cpp` | the solver, and the queries (`facts_at`, `validity`) |
| `known_losses.hpp` | the closed list of what the older models lose, for both shadow comparisons |
| `branch_conditions.hpp/.cpp` | what the facts say of each condition a program branches on |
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
- **The lanes that left a loop are a set of their own** (`LaneSets::left_loop`): where the loop's
  EXEC only narrows, the entering EXEC minus the header's. A word every pass writes before a lane can
  leave is good in all the lanes that entered once EXEC is restored, and no EXEC value names those
  lanes meanwhile.
- **A spill slot is storage, named as an instruction names it.** One lane of a VGPR is a scalar
  word beside the VGPR's own word, and only the lanes some `v_readlane` reads are tracked. A write of
  the VGPR reaches them, but whether EXEC enables that one lane is not known, so the slot keeps what
  it had unless EXEC is every lane. A read takes the better of the slot and the whole VGPR: after
  two arms that partition EXEC only the VGPR's word knows the lane was written.
- **`Domain` is what prosper holds, not what the guest wrote.** The hardware has 64 bits; prosper has
  two dwords, or one Bool per lane, or both. A read of one dword needs the dword. The builders take
  the answer from the lowerings (`StepBuilder::hold_result`), and where a lowering keeps the dwords
  in some stages only, the answer is the Bool. In Wave64:

  | result | kept |
  | --- | --- |
  | anything written to EXEC | the Bool, always, and so in every copy of it |
  | `v_cmp*`, carries, `s_*_saveexec_b64`, `s_not_b64`, `s_wqm_b64` of a register | the Bool |
  | `s_and_b64` and the seven other two-source bitwise ops | the Bool. A native Wave64 compute module also keeps dwords of two data sources; the analysis does not say so |
  | `s_bfm_b64` | into VCC the Bool; into an SGPR pair both, when both sources are proved dwords |
  | `s_cselect_b64` | the Bool when both sources have one, else the dwords. An inline constant, EXEC, VCC and any pair marked `DataAndBool` have one; a literal has not |
  | `s_mov_b64` | what the source has; an inline constant is both |
  | `s_bfe_u64` into VCC; a 32-bit bitwise op into one half of VCC | the dwords when every source is proved, else the Bool |
  | `s_quadmask_b64` | as its source, though the lowering keeps both |
  | every other 64-bit result | the dwords |

  A source read from the first active lane of a VGPR that is known in EXEC's lanes only is Defined
  while EXEC is not empty, and it is marked for the lowerings. `s_bfm_b64` keeps dwords of unmarked
  sources only, so there "proved" is Defined in all lanes
  (`BfmB64ScalarData.AWidthKnownInTheCurrentExecOnlyKeepsNoDwords`). The two writes of VCC also take
  a proof about the block or the CFG that a marked source is scalar data; the analysis has none and
  claims the dword in the lanes in which the source is Defined, nothing in the others. Without such a
  proof the lowering keeps the Bool and refuses a read of the dword: a claim too many until the
  lowering asks these facts instead of its marks.

  Wave32 is not modelled: a one-dword lane mask counts as data there, although prosper often keeps
  it as a Bool too. `RegState::scc` is not either: after a 64-bit bitwise op it is empty, and the
  emitter refuses a read of it that no lane-mask test claims.
- **`WordFact::mask` says which mask a half belongs to.** Spills separate the halves, and a pair is
  a mask only from two halves of the same one. The names are SSA names with phis at joins.
- **`ds_*_addtid` is a slot in a graphics stage only.** There the emitter keeps the words privately
  and the address needs one constant M0. In compute it is LDS every lane and wave can reach, so it
  is an ordinary load whose contents the store answers for.
- **Gaps, all answered Hard or Arbitrary and never Defined:** an ADDTID slot under an M0 that is not
  constant; `v_movrels`; BVH, G16 and A16 sample addresses; every opcode without a table row; a word
  written as two SDWA halves; a Defined word written under an Arbitrary EXEC and read under the same
  one; `s_not_b64 exec, exec`, whose result `LaneSets` does not know to be the complement.
- **Implicit-LOD samples are treated as lane-wise.** Their LOD depends on the quad's other lanes;
  that dependence is on filtering, and today's emitter ignores it too. `CONFIDENCE: MED`.
- **The EXEC relations of a loop assume the wave's EXEC.** A SPIR-V loop left per invocation has a
  different one (`relate_phi` in `ir/cfg/exec_values.cpp`). A consumer must keep that admission.

## Branch conditions

Every fact assumes that prosper takes the path hardware takes, so a condition must be Defined, or
Arbitrary where that is allowed. The analysis does not check this: it is an obligation of whoever
admits on its answers (plan step 9), and `branch_conditions.hpp` states the question. An SCC read
from a lane counts as Defined below a branch that proves a lane on. What the emitter enforces today:

| condition | structured emitter | dispatcher |
| --- | --- | --- |
| SCC, compute and fragment | `scalar_condition_defined`: a value that is no placeholder; admits a loop's own SCC on its back-edge proof, and `unloaded` words on a retry. In Wave64 only with `track_scc_definition`, else presence | `scalar_scc_branches` (Wave32), `scalar_scc_branch_pcs` (Wave64): a MUST proof |
| SCC, vertex | presence (`rs.scc != 0`) | presence |
| VCCZ, VCCNZ | presence of the mask | presence of the mask |
| EXECZ, EXECNZ | nothing | presence |

For VCC and EXEC the definedness rests on the instruction that wrote the mask: a compare refuses a
Hard source (`fabricated-fresh-mask-source`) and admits an Arbitrary one. A vertex
stage branches on its own lane's bit, not the wave's (`graphics_branch_condition`), so a lane that
skips a region skips its scalar writes too: there no condition can be proved to be hardware's.

## The census

`shader_inspect --cfg-word-facts` prints it for one program; `test_ir_word_fact_census` runs it over
the committed fixtures. A lower verdict than the old model's is `refines` only when taking away one
known loss of the old model explains it; otherwise it is `unexplained`. The list is closed: the
losses ADR 0038 names, plus two added when the first census was reviewed:

- *an all-lanes EXEC given an owner and lost at a join*: the marks give a word written under a full
  EXEC that is not the entry's one an owner, and forget it at the next reload or join.
- *result the old model has no rule for*: only the opcodes in `old_model_has_no_rule`
  (`step_memory.cpp`). Each needs its own hand-checked program, named there.

An ablation must take away exactly its own loss. One that loses more "explains" anything: dropping
every owner once claimed all the `ds_add_rtn_u32` cases. The first match names the case, so the
narrowest comes first.
`downgrade` and `contradicts` print the instruction where the fact went bad. `branch` lines are the
conditions of the last program emitted that are not Defined.
The recompilers say what a program starts from (`word_census_seed`, and `seed_word_census` in
`dispatcher/shadow/region_entry.hpp` for a vertex program and for each phase after a guest barrier).
A question in a program without that is only counted, as `unseeded`; there should be none.

Tests: `tests/gpu/recompiler/ir/test_ir_word_facts*.cpp`. `_soundness` runs random programs lane by
lane against an independent oracle: extend it when you add a rule about EXEC, joins or loops.
