# `gpu/recompiler/ir/analysis` — one analysis of register validity

Step 8b of `docs/architecture/IR_CONTROL_FLOW_PLAN.md`; the design is
`docs/adr/0038-one-definedness-analysis.md`. For every state word and program point it answers: does
prosper hold the value hardware holds there (**Defined**), a value hardware could have held
(**Arbitrary**), or neither (**Hard**)? Emission asks it in one place, `emission_facts.hpp`
("Reads the retry would refuse" below); everything else is a shadow check. The unsafe error here is a
fact that claims too much, because a consumer would then accept a shader that reads garbage. When a
rule is in doubt, answer Hard.

It allocates no SPIR-V id and calls no `SpirvCompute`. Register state, admission and refusals stay
with the emitter; EXEC identities and their subset relations come from `ir/cfg/exec_values`.

| path | role |
| --- | --- |
| `word_fact.hpp` | the lattice: `Validity`, `Domain`, `WordFact`, their joins |
| `lane_sets.hpp/.cpp` | the order on lane sets: subset, meet, the partition rule, which names a block entry may use |
| `lane_flags.hpp/.cpp` | more subset relations, from a bool kept in a VGPR: it is zero in the lanes that skipped a branch, so testing it later selects only lanes that ran it |
| `state_words.hpp` | the word numbering and the dense index over the words a program names |
| `steps.hpp` | `Step`: one instruction as reads and writes. The only thing the transfer sees |
| `step_scalar.cpp`, `step_vector.cpp`, `step_memory.cpp`, `step_spill.cpp` | the builders, per format family and one for spills; `step_builder.hpp` is their shared, internal half |
| `spill_slots.hpp/.cpp` | which slots a program names: constant lanes, and the constant M0 an ADDTID address needs |
| `vgpr_halves.hpp/.cpp` | which half of a VGPR an instruction writes or reads |
| `transfer.hpp/.cpp` | applies a `Step` to the facts |
| `joins.hpp/.cpp` | the facts at a block entry from its predecessors, with the EXEC-empty edge |
| `word_facts.hpp/.cpp` | the solver, and the queries (`facts_at`, `validity`) |
| `known_losses.hpp` | the closed list of what the older model loses, for the shadow check |
| `branch_conditions.hpp/.cpp` | what the facts say of each condition a program branches on |
| `memory_writes.hpp/.cpp` | what the facts say of each word behind a store or atomic |
| `emission_facts.hpp/.cpp` | what the facts say of a register at the instruction being emitted, for a reader about to refuse it |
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
- **A fact can hold in several sets at once.** `inside` is a union: what the lanes of each named set
  hold, however many a word was written under. A join keeps the sets both ways have, plus the lanes a
  loop let go on the edge they left by. Two phis of the same values are the same set.
- **SCC can say that EXEC is empty.** After `s_andn2_b64` or `s_and_b64` SCC is "the mask is not zero",
  so the edge of an `s_cbranch_scc0/1` narrows EXEC like `s_cbranch_execz` does.
- **A use counts word by word** (`value_uses`). A 64-bit move, select or logical operation of which one
  half is used needs one half of its sources. The descriptor words of a store are uses too.
- **A scalar's fact reads "whenever this set is not empty".** `v_readfirstlane` under a narrowed
  EXEC produces one: with EXEC empty it returns lane 0. EXEC itself is the exception: it must be
  Defined outright to be written under, because where prosper's EXEC is empty and hardware's is
  not, hardware writes lanes prosper does not. `test_ir_word_facts_soundness` found that.
- **Descriptors and base pointers are `resource` reads.** The emitter binds what the resource table
  resolved and never reads the words, so a bad one does not spoil a load at a Defined address
  (ADR 0027's provenance owns them). At an Arbitrary address the bound comes from the descriptor, so
  then it must be Defined (#5193).
- **A native V_INTERP_P1 is nothing when its P2 overwrites it unseen**; the lowering folds P1 into P2.
- **A loop may narrow a mask it carries along with EXEC.** A waterfall takes the lanes it served out
  of both (`X = E op C`, `Y = W op C`) and restores EXEC from the mask. `LoopLeft` then measures the
  lanes that left against W on each edge, and a write under X also covers Y. A fact may name Y before
  the program computes it. `IrWordFactsSoundness.LanesThatLeftALoopThatNarrowsItsOwnMask` generates
  the shape and its near misses; random programs never reach it.
- **The lanes that left a loop are a set of their own** (`LaneSets::left_loops`): where the loop's
  EXEC only narrows, the entering EXEC minus the header's. A word every pass writes before a lane can
  leave is good in all the lanes that entered once EXEC is restored, and no EXEC value names those
  lanes meanwhile.
- **A spill slot is storage, named as an instruction names it.** One lane of a VGPR is a scalar
  word beside the VGPR's own word, and only the lanes some `v_readlane` reads are tracked. A write of
  the VGPR reaches them, but whether EXEC enables that one lane is not known, so the slot keeps what
  it had unless EXEC is every lane. A read takes the better of the slot and the whole VGPR: after
  two arms that partition EXEC only the VGPR's word knows the lane was written.
- **A VGPR some instruction writes one half of has a word per half beside its own.** Two SDWA writes
  then make a whole word, and an SDWA source reads its half alone. The VGPR's own word is raised to
  what both halves are; it is never lowered to them, because a join can lose a half's lanes.
- **Under an Arbitrary EXEC a Defined result is Defined in that EXEC's lanes, and nowhere else.** The
  EXEC prosper runs is one hardware may have had. Which lanes hold the new word depends on that
  choice, so a union of two arms, or any wider EXEC, is Arbitrary. A scalar cannot say this (its
  fact is about the whole word), so a lane mask computed under such an EXEC stays Arbitrary.
- **`WordFactOptions::guest_words` leaves `Domain` out.** Every result is then a dword, and a fact
  only says whether the guest's word has a value. The dispatcher asks that, and has its own tags for
  what is held; the census and the lowerings' questions need the domain.
- **A lane slot that a region only writes, or only carries, is followed on request**
  (`followed_slots`, `entry_slots`): the code after the region may read it.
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

  The domain of a Wave32 mask is not modelled: a one-dword lane mask counts as data there, although
  prosper often keeps it as a Bool too. Its lanes are (`ExecValueOptions::wave32_masks`). `RegState::scc` is not either: after a 64-bit bitwise op it is empty, and the
  emitter refuses a read of it that no lane-mask test claims.
- **`WordFact::mask` says which mask a half belongs to.** Spills separate the halves, and a pair is
  a mask only from two halves of the same one. The names are SSA names with phis at joins.
- **`ds_*_addtid` is a slot in a graphics stage only.** There the emitter keeps the words privately
  and the address needs one constant M0. In compute it is LDS every lane and wave can reach, so it
  is an ordinary load whose contents the store answers for.
- **Gaps, all answered Hard or Arbitrary and never Defined:** an ADDTID slot under an M0 that is not
  constant; `v_movrels` and `v_movreld` whose index has no bound (below); G16 and A16 addresses of samples and rays; every opcode without a table row; a
  16-bit source under DPP, read as the whole dword; a lane mask computed under an Arbitrary EXEC and read
  lane by lane under the same one (`v_cndmask`); a word both arms know under an Arbitrary EXEC, since
  a fact names one set of lanes; an EXEC restored from a saved word whose relation to the loop's EXEC
  `ir/cfg/exec_values` does not know. The census has an example of each.
- **Implicit-LOD samples are treated as lane-wise.** Their LOD depends on the quad's other lanes;
  that dependence is on filtering, and today's emitter ignores it too. `CONFIDENCE: MED`.
- **The EXEC relations of a loop assume the wave's EXEC.** A SPIR-V loop left per invocation has a
  different one (`relate_phi` in `ir/cfg/exec_values.cpp`). A consumer must keep that admission.

## Relative VGPR accesses

`index_ranges.hpp` says what M0 can be at a `v_movrels` or `v_movreld`: the constants a waterfall
picks from, or a loop counter between its start and the bound that a compare gives it, up or down. The access then reads or changes
only those registers, here (`WordFactOptions::relative_indices`) and in the select the emitter
builds. Without a bound a read answers for every VGPR of the program. A `v_movreld` leaves the lanes
outside EXEC as they were (`WriteRule::LaneMayWrite`). Registers past those the launch allocated do
not exist (`WordFactOptions::allocated_vgprs`): an access cannot reach them.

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
Hard source (`fabricated-fresh-mask-source`) and admits an Arbitrary one.

What step 10 has to ask, at every branch of a compute or fragment program:

| place | condition | question |
| --- | --- | --- |
| `structured/regions.cpp`: `branch_condition`, `emit_one_arm` | SCC | `kSccWord` over every lane, or in a set a dominating EXECZ proves not empty (`holds_outright`) |
| the same | VCCZ | `kVccWord` and, in Wave64, `kVccWord + 1` over every lane: the vote reads every bit, and a bit outside EXEC is known (zero) |
| the same | EXECZ | `kExecWord` over every lane. Nothing asks this today, not even presence |
| `structured/exec_loop.cpp`: `emit_loop_condition`, `continue_predicate` | EXEC, VCC, SCC | the same questions at the exit branch. The fixpoint covers every pass, so a loop needs no second check |
| `structured/counted_loop.cpp`, `structured/barrier_phases.cpp` (`open_guard`) | SCC | as in `regions.cpp` |
| `dispatcher/case_exit.cpp`: `branch_condition_available` | all | the same; `service_plan`'s votes read the same words |

Defined is admitted and Hard is refused. Arbitrary is hardware's own choice, and admitted only where
the emitter admits it today: a mask from a compare of Arbitrary words, and `unloaded` words of an
SCC (the 2026-10-26 decision on ADR 0038). Every invocation of a wave must then take the same one:
a voted mask bit is one value for the wave, a value each invocation computes for itself is not.

**A vertex branch** is taken on the lane's own bit, not the wave's (`graphics_branch_condition`), so
the question above is not enough there. The shell runs one lane of the wave and may assume:

- SCC: the wave's when the fact is Defined and no lane went into it. A compare of launch scalars or of
  loaded constants qualifies. After `v_readfirstlane`, `s_and_saveexec` or any mask operation, SCC
  is about this lane alone, and the fact does not say which of the two it is.
- VCCNZ or EXECNZ with the lane's bit set: hardware takes the same path, because the wave's vote
  includes this lane.
- The bit clear: nothing. Hardware may still run the region for another lane. Skipping it is right only
  if the region leaves nothing this lane reads later: VGPR writes are off for it below an EXEC
  branch, but not below a VCC branch, and scalar, SCC and EXEC writes reach it in both cases.

So step 10 can use the facts in a vertex program for words, and must keep the emitter's own proof of
the skipped region for branches.

## Reads the retry would refuse

The placeholder retry (ADR 0038) refuses a VGPR its marks call hard unless every root of the word is
unloaded. The marks forget owners the analysis keeps: a saved mask that goes through a loop's phi is
a new EXEC value to them, so what an earlier arm left untouched looks lost under `saved & ~EXEC`.
For a hard VGPR, `hard_read_proven` asks the facts first. The read is let through only when

- every way the instruction reads the register is Defined (sources, an accumulator's old word, a
  store's data);
- prosper holds an SSA value for it: a `missing` register is refused whatever the facts say;
- the program is a structured one whose start state the emitter stated. A dispatcher region is never
  answered, because its storage plan leaves out words it calls missing.

A fact is about the guest's word and the reader gets prosper's, so the facts are asked for with three
options that take away what the emitter does not keep: `lane_write_drops_vgpr` (`v_writelane_b32`
leaves a slot and no VGPR), `vcc_dwords_need_proof` (a logical op on one half of VCC and
`s_bfe_u64 vcc` leave the lane mask alone unless the emitter has a proof of its own; behind a loop
the dropped dword reads as zero) and `own_lane_readfirsts` (the reads for which each lane gets its own
value, `rdna2_readfirst_route.hpp`). Native compute gives the first active lane's, and those results
are proven from their source; `native_compute_takes_first_lane` is the one predicate for the lowering
and the facts. The shadow census still takes every one for the first active lane's. A new lowering that drops or changes a guest value needs such an option
before it is used there. `chosen_buffer_reads` names the loads whose buffer was chosen where the descriptor was loaded: they do
not depend on the descriptor words any more. The VCC one is needed today (`vcc_dword_carried` compiled and stored wrong
values without it); the other two are a second line, behind refusals of the retry that stop the
programs tried for them first. The program is solved the first time it is asked about, so a
compile that needs no retry pays nothing; in the retry it saves the root trace of each proven read,
which costs more. `shader_inspect --cfg-word-facts` traces them all the same, and prints the reads
that only the facts let through (`hard-read-proven`).

## Memory writes

A loaded word is Defined when its address is: the analysis takes memory for hardware's. That rests on
every write (`memory_writes.hpp`): a Hard address or Hard data puts a value in memory hardware could
not have put there, and the load that reads it back, in this program or a later one, does not know.
The emitter refuses neither today: a compute program that stores a Hard word, or stores at a Hard
address, compiles, whether to a buffer, an image or LDS. The emitter's marks cannot carry the
refusal. They call such a word Hard in 53 accepted programs of the corpus, most of them behind a
`ds_add_rtn_u32`, which the marks have no rule for; the analysis finds a Hard one in two programs.
Those two (`cs_7ec241ad`, `cs_cabab4fa`) are split at their barriers, where the facts at a phase's
entry come from the marks; one analysis over the whole program knows every one of the words.

So the refusal belongs to step 10, which has to ask `memory_write_inputs` at every store and atomic:
refuse Hard; admit Arbitrary data and lanes; admit an Arbitrary address where the access is bounded:
buffers and images by the device's robustness, LDS by `lds_index_inside_if_noted`, a FLAT form by
nothing. The two common phases of the dispatcher that write LDS (`services/lds_events.cpp`) do not
bound their index yet. What an atomic returns at an Arbitrary address is Hard already.

## The census

`shader_inspect --cfg-word-facts` prints it for one program; `test_ir_word_fact_census` runs it over
the committed fixtures. A lower verdict than the old model's is `refines` only when taking away one
known loss of the old model explains it; otherwise it is `unexplained`. The list is closed: the
losses ADR 0038 names, plus the ones added when a census was reviewed:

- *an all-lanes EXEC given an owner and lost at a join*: the marks give a word written under a full
  EXEC that is not the entry's one an owner, and forget it at the next reload or join.
- *result the old model has no rule for*: only the opcodes in `old_model_has_no_rule`
  (`step_memory.cpp`). Each needs its own hand-checked program, named there.
- *a VGPR is written one half at a time* (compute `cs_2a40fa6c3fcfdf093bbb7877`, pc 7 and 15, read at
  59), *written under an EXEC that is Arbitrary* (`cs_fbf45e6c16ed3425bd4720b6`) and *an inverted EXEC
  is not known to be the complement* (`cs_0a24279bcff804f0b22ff7f2`, pc 582): rules only the analysis
  has.
- *an all-lanes EXEC lost at a join, then an EXEC that is Arbitrary*: two of the losses in one
  program (`cs_0f9e6a2218e9421bbe0d007a`: v0 loaded at 394 under the EXEC of 390, lost at the join
  422, decides the `v_cmpx` at 424, and what is written below it is read at 449).

An ablation must take away exactly its own loss. One that loses more "explains" anything: dropping
every owner once claimed all the `ds_add_rtn_u32` cases. The first match names the case, so the
narrowest comes first.
`downgrade` and `contradicts` print the instruction where the fact went bad. `branch` lines are the
conditions of the last program emitted that are not Defined.
The recompilers say what a program starts from (`seed_word_launch`, and `seed_word_census` in
`dispatcher/region_entry.hpp` for a vertex program and for each phase after a guest barrier).
A question in a program without that is only counted, as `unseeded`; there should be none.

Tests: `tests/gpu/recompiler/ir/test_ir_word_facts*.cpp`. `_soundness` runs random programs lane by
lane against an independent oracle: extend it when you add a rule about EXEC, joins or loops.
