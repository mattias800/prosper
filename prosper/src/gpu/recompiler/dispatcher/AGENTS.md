# `gpu/recompiler/dispatcher` — a divergent CFG run block by block

`emit_cfg_state_machine` handles the programs the structured emitters cannot. Registers live in
Function variables, and each group of guest blocks stores which group comes next. The code is
ordered plan → emission context → cases → services. A region takes one of two forms:

- **Structured control flow** (`structured_groups`), when every lane of the host subgroup takes the
  same branch (`shape.direct_dispatch`): the groups run inside ordinary ifs and loops, nested by
  `ir/cfg/block_structure`. A branch tests the group number the case exit stored, so a guest loop is
  left by the same wave vote as in the other form.
- **A loop around a switch**, when lanes wait for each other after each case: every lane keeps its
  own group number, one case runs per iteration, and a lane that is not in the selected case does
  nothing.

`region_form` names the reason a region keeps the switch. `shader_inspect --dispatch-form` prints
it, and `PROSPER_DISPATCH_SWITCH=1` selects the switch everywhere, to compare the two in one binary.
**The form never decides whether a program compiles.** Both run `emit_group` over the same groups in
the same order, with the same plan and proofs; `test_region_form` holds them to that. So a region
with unreachable groups keeps the switch, which alone compiles those.
**`s_barrier` is a service** (`GuestBarrier`) when the group has more than one wave: the case parks
the wave, which takes no further case until every wave of the workgroup that has not ended is parked
too (`WaveVoteService::emit_phase`). That needs all invocations in one loop, so such a program always
keeps the switch.
**No form bounds a guest loop** unless `PROSPER_CFG_TRIP_BOUND` is armed, which selects the switch.

| part | files |
| --- | --- |
| entry: builds the plan, then emits the loop and hands back the terminal state | `emit_dispatcher.cpp` |
| the plan (`DispatchPlan`), plain data | `dispatch_plan.hpp`, `dispatch_shape`, `service_plan`, `dispatch_registers`, `dispatch_blocks`, `dispatch_groups`, `mask_storage`, `addtid_slots` |
| where values are and whether they are genuine (`DispatchTags`, `DispatchValidity`, `EntryM0Tokens`) | `dispatch_facts`, `wave64_mask_facts`, `entry_m0_tokens` |
| which instruction is a service | `service_recognizers` |
| emission context: Function variables, constants, `load_state` / `save_state` | `dispatch_emission.hpp`, `register_variables`, `dispatch_state` |
| which registers may have been written before a block (a read of the others is reported) | `written_words` |
| the structured form, and why a region keeps the switch | `structured_groups`, `region_form` |
| one group: body, service hand-off, exit | `dispatch_case.hpp`, `case_body`, `dispatch_cases`, `case_exit` |
| one unit per cross-lane service | `services/` |
| the trip-bound diagnostic | `trip_bound` |
| `DispatchValidity` answered by the validity analysis | `validity_source`, `guest_validity`, `region_facts`, `region_entry` |
| the step 9 shadow check: plan facts against the validity analysis; nothing in emission reads it | `shadow/` |

**The plan is the only input to emission.** `plan_facts` is the part step 9 of
`docs/architecture/IR_CONTROL_FLOW_PLAN.md` replaces. `emit_alu` reads some of its per-pc proofs off
the builder, so `plan_facts` copies those there, in one place and also after a refusal: the structured emitter may still take the region and reads the mask-half entries. A few emissions still happen between plan steps, because their order
is part of the module: the merged-NGG entry VCC, and the declaration of the Workgroup scratch array.

**Tags and validity are two types** (`dispatch_facts.hpp`). `DispatchTags` says where a value is, and
only the dispatcher can know that. `DispatchValidity` says whether the value is genuine, and is the
one place `load_state`, the services and the storage plan ask. A consumer that needs a value checks
both. The solvers mix the two while they run (`Wave64BlockFacts`, `Wave32DispatchWords`), and
`plan_facts` publishes them apart, so a consumer never sees a solver's state.

**One form per mask at a block entry.** A Wave64 mask pair is a Bool per lane or two dwords, and
`Wave64MaskFlow` refuses a read of a pair whose paths disagree. A compute program refused by every
other attempt gets one more, `mask_gives_words`: the wave holds all its lanes in every case, so a
ballot of the Bool is the guest's word at any point. There a pair that every path holds in either form
is a mask at the join (`join_words`), a case that leaves with the other form converts it
(`store_other_form`), and `take_mask_words` puts a half into its register just before an instruction
reads or overwrites it. A half that one path never wrote is an unwritten register, not a conflict.
`shader_fuzz --target compute-ballot64` runs random programs through that attempt alone.

**What the validity analysis answers** (`ir/analysis`, plan step 9). The question behind each part,
asked of `WordFacts` for the region's own blocks (`region_facts`) from `region_entry`:

| part | question, or what it is instead |
| --- | --- |
| `EntryValidity::missing_scalars` | is the word (SCC) Defined at the block entry, in the reader's EXEC |
| `missing_vectors`, `hard_vectors`, `exec_vectors` | validity of the VGPR at the block entry: Defined, Defined in the entry EXEC, Arbitrary or Hard |
| `exec_scalars`, `DispatchValidity::exec_scalars_after` | the scalar is Defined in the entry EXEC, or in the EXEC after the instruction: a `v_readfirstlane` result, which is some lane's word only while a lane is on |
| `PcValidity::first_lane_defined` | the same result where a branch above proved a lane on: any reader may have it |
| `PcValidity::first_lane_arbitrary` | the same result where nothing fixed EXEC: the origin trace then names the result unloaded, so a reader does not take it as lost |
| `mask_slots` (`rdna2_wave32_spill_words.hpp`), from the slot's `Domain::MaskLo` | the Wave32 slot holds a lane mask on every path, so its reload is a mask |
| `defined_slots`, `loaded_slots` | validity (and `loaded`) of a spill slot, which the analysis has as a word per lane some instruction names (`kLaneSlots`, `kAddtidSlots` in `ir/analysis/state_words.hpp`) |
| `PcValidity::addtid_reload`, `full_addtid_slots`, the slots in `exec_vectors` | validity of the ADDTID slot at the reload, or at the block entry. The analysis names a slot by its address and the emitter by its offset, so `GuestValidity` answers only where every access has one constant M0 |
| `loaded_vectors`, `loaded_scalars` | `WordFact::loaded` |
| `EntryM0Tokens::in`, `Wave64BlockFacts::m0_tokens` | validity: Hard. That the save and the restore of the token read no value is a rule about those two instructions |
| `PcValidity`: `vcc_*`, `scalar_data_writelane`, `scc_branch` | are the sources (and the other VCC word) Defined and Data at the pc |
| `PcValidity`: `mask_*`, `exec_saved_compare`, `saved_mask_pair_compare`, the keys of `mbcnt_mask_root` | is the mask operand Defined and a mask at the pc |
| `DispatchTags`, all of it; `readlane_words`; the instance facts in `SpilledMaskHalves` | not validity: which variable, which mask, which half, or which domain a place holds |

**A tag the analysis cannot replace:** `mask_pairs` and `ambiguous_pairs` say which Function variable
(Bool or uint) holds a pair. For the analysis two plain words are a mask as well, so a pair that is
a mask on one path and data on the other is Defined, and so are the words of a VCC that was written
as data but kept as a Bool. A switch-over must keep the tag, or the reload picks one path's variable
for both. `scalar_scc` is a tag for the same reason: a fragment's `s_and_b32` into VCC_LO may store
a wave vote in the SCC variable, whatever its sources are.

**Two implementations of `DispatchValidity`.** The validity analysis answers (plan step 9). The
solvers run for the tags alone, and ask `GuestWordValidity` where they need to know whether a word is
genuine; `GuestValidity` publishes the block entries from the same facts. The relay marks the solvers
used to carry beside their tags remain behind `ValiditySourceScope(ValiditySource::Plan)`, for the
census that compares the two (`shader_inspect --dispatch-validity=analysis` prints both) and as the
fallback of a region the analysis cannot take. These rules hold:

- A value is used only when its tag and its validity both allow it. A word that the guest defined
  and no variable holds is refused where a case reads it as a dword (`RegState::lost_scalars` and
  `lost_slots`, `defined-word-not-kept`), since the emitter would read zero. A mark there is not
  enough: the facts call every value computed from the word genuine.
- So the facts are about the guest's words alone (`WordFactOptions::guest_words`): that prosper holds
  a pair as one Bool per lane is the tags' answer. A lane slot no tag types is genuine all the same;
  only where it has both variables is it lost (`EntryValidity::untyped_slots`).
- In the retry of a refused compute program, scalar instructions that only update their own word, round
  a loop, are `s_nop`s before any of this looks at them (`unused_scalars.hpp`): what they read needs
  no type.
- In Wave32 only data slots are typed (`SpillWords`): a slot that also holds a mask, reloaded in
  another block, is refused. A lane slot that an ordinary write of its VGPR may have ended is gone at
  the block entry (`MaskStorage::ended_spills`) until that lane is written again, in every wave size;
  a read of it is refused.
- A phase hands its last state to the next as values, with no marks. What the analysis proved there
  goes along by id (`RegState::phase_end_proof`), so a later value in the same place has no proof.
- A fragment packet supplies VCC and SCC at its first instruction. No other region's launch does.
- A scalar fact confined to a lane set S means "whenever S is not empty". The word counts as defined
  for every lane, or behind an execz/execnz branch that proves a lane of S on.
- A mark of a register that the region does not name passes through every block, because the code
  after the region may read it.

- The address `s_getpc_b64` gives names a guest table. Only the instructions of the table's own read
  may form it again (`PcrelTables::address_pcs`); any other write there ends it.

Inside one switch case the emitter's own marks answer, under either source.

`shader_inspect --cfg-dispatch-facts` prints the comparison for one program, a case per reader.
`effect=admits` and `effect=refuses` are the ones a switch-over would feel; `gap` names what the
analysis answers conservatively (a lane chosen at run time, half a mask, `ds_read_addtid`). A case without a gap needs an
explanation before the switch-over. A region the plan refused is not compared.

**A service has a fixed shape**: `declare` (Function variables), `initialize`, `reset` at the top of
every iteration, `publish` in the case that selected it, and `emit_phase` after the switch, where
every lane arrives together. `CrossLaneServices` runs all of them in one fixed order. Phases reuse the
same Workgroup scratch array, so a new service states its slots in `ScratchLayout`. A block ends at
one service or one terminator, never both (`BlockEnd`). The structured form has no meeting point
after a case, so it runs a compute service's phase (`emit_subgroup_phase`) right after its group; a
graphics phase also reads lanes parked in another case, and such a region keeps the switch.

**The order of `SpirvCompute` calls is a contract**, including calls inside argument lists: ids are
allocated in call order. `tests/gpu/recompiler/dispatcher/` pins the module digest of every service
kind across stages and wave widths, because the shader corpus reaches fewer than half of the kinds.

Register-level lowering does not live here (`ir/ops`, `ir/lower`, `rdna2_emit_alu.cpp`), and neither
does the choice between this route and the structured one (`emit_body`).
