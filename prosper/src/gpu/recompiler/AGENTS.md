# `recompiler` — RDNA2 machine code → SPIR-V

`rdna2_native_entry_exec_words` retains numerical entry EXEC words for original native
Wave64 VCC copies whose source is that same entry mask on every CFG predecessor. It binds the
raw launch, original program and builder, follows aliases through the closed original CFG,
and reuses existing backward DATA demand. Complete groups and a closed 1D partial launch
supply their recorded entry bits; current participation never substitutes for those bits.
Existing full-participation emission keeps priority. Unknown profiles, changed code/context
and missing roots retain their separate boundaries. A native VCC mask read can project two
already genuine current scalar words after a numerical overwrite retired its previous predicate;
missing or fabricated words cannot borrow that projection. Each current word also needs one
original reaching expression from scalar inputs, pure ALU, an entry-only scalar load or the
authenticated entry mask. Vector publications, value cycles and multiple definitions remain
unproved; complete overwrites retire their old ancestry. PC0 retains both entry and original
backedge roots. Partial launches force a zero origin.

`pixel_parameter_launch` carries the producing PS RSRC2 word with independent knownness.
`rdna2_native_parameter_base` admits an interpolation-only entry service during guarded retries
on native fragments, preserving successful original modules byte-for-byte:
the first automatic scalar word follows the recorded user prefix, moves load it into M0, and only
native VINTRP consumes it. A flow analysis follows what M0 and that scalar word hold (the parameter
word or a number) over every decoded branch: M0 may be reused as a number and reloaded, and every
interpolation, load and numerical read must see one answer on all paths. Reading the parameter word
as a number, changed original code and unknown layouts remain outside this service. It publishes no SGPR/M0 bits and grants no mask
authority. The partial scalar inventory names loaded prefix words without declaring other words
unloaded; ADR 0038's real-input boundary remains separate.
Complete scalar loads also end the overwritten entry-word lifetime. Their own memory inputs and
numerical results retain the existing resource and placeholder guards; only legacy SMEM facts
identify the destination span.
SMEM store/atomic payloads stay outside the closed service; SOPK wait thresholds also charge
their encoded scalar source, independently of the explicit source array.
`rdna2_native_parameter_inventory` completes that plan's original SOURCE with the existing
bounded terminal-tail inventory. It adds no mask/entry fact or numerical M0 binding; every
retained instruction still passes the original closed-service checks.
Memory addresses and descriptor spans use legacy memory widths, separately from ALU widths.

A refused program gets a second compile of `reduced_program` (`unused_scalars`): loops that go round by a
flag in a VGPR branch on SCC instead (`direct_loops`), branches that an earlier
branch settles are taken at their word (`decided_branches`) and scalar instructions whose result nobody
reads are left out. Accepted modules never see it.

`rdna2_table_load_reach` answers which load a descriptor register comes from on every way to a read. A
load whose pointer or descriptor the program computed itself goes through the guest memory table:
`rdna2_address_loads` finds those loads and `ir/lower/guest_table_load` emits them (ADR 0042).

`rdna2_loop_vcc_carry` owns the VCC exit merge separately from numeric register PHIs. A mask
retired on both incoming paths has no mask view at the merge; scalar words retain their own
values and placeholder obligations. Mixed mask/DATA exits keep their existing refusal.

`rdna2_scalar_vcc_retirement` retires mask views overwritten by scalar DATA writes.
An independent Wave32 B32 neighbor survives; an overlapping pair or Wave64 view does not.
Retaining a neighbor neither projects the new DATA nor supplies a missing input.

`rdna2_cfg_readfirstlane` emits the existing common-phase gather and returns its builder IDs.
The dispatcher retains scalar-state publication, destination lifetimes and the final barrier.
Its borrowed column layout grants no source or launch authority.
After the original Wave32 routes refuse a missing scalar publication, a fresh attempt can use
this real gather. Successful original modules retain their bytes. The source's ordinary Hard
input checks and existing DATA/mask domains remain separate; a broadcast grants no mask proof.
Single-word destinations preserve adjacent Wave32 masks, while the MUST analysis expires any
overlapping pair. Owned64 retains its independent width and launch contract.

`rdna2_native_participation` retains genuine scalar branch conditions across instructions
whose canonical effects preserve SCC. This does not supply memory results or authenticate an
unknown condition; scalar writes still expire their destination facts independently.
Known vector-compare definitions also supply genuine Boolean results from complete genuine
operands. This is independent of integer-only constant truth evaluation; floating bits are never
compared as integers. Missing source words and physical producer scope retain their own guards.

Native compute SAVEEXEC destinations in VCC share producer-time physical-word retention with
ordinary saved SGPR masks. The existing original-launch and participation proofs still own
ballot authority; later scalar consumers retain the old EXEC words across one-word overwrites.
Implicit VOP2 carry writes expire the prior VCC DATA lifetime in both emission and dispatcher
MUST facts; opcode membership comes from the existing carry-family definitions.

`rdna2_arbitrary_placeholder_relative` guards each potentially selected VGPR at the legacy
MOVRELS bank reader during admission retries. `rdna2_relative_vgpr_source` shares selection with
the origin observer and implements the explicit complete-private-allocation contract: an
out-of-range source reads current VGPR0. Allocation and bounded-index queries supply no register
value; each candidate retains its own provenance. Without either bound, selection stays Hard.
Synthetic callers may declare an allocation matching RSRC1; legacy/live callers remain unknown
until their complete producing allocation, including absence of shared VGPRs, is authenticated.
Allocation admission counts semantic operands; conservative DS storage padding cannot reject
a valid bank. Real guest barriers retain phase planning before a relative-write dispatcher.

`rdna2_diagnostic_identity` keeps the primary refusal identity separate from the printed root
envelope. Bounded compile-case records retain that identity; complete terminal diagnostics retain
the roots. Neither changes compiler inputs or admission.

`rdna2_placeholder_origins` identifies typed roots of fabricated words.
CFG terminal records retain the emitter's current-PC cause at either wave width, so the existing
origin formatter can expose those roots. Reporting a root grants no admission or register value.
The launch snapshot distinguishes absent inputs from words hardware never loads; the backward
CFG slice follows joins and loops to those roots and keeps spill slots separate. Its query and
formatter supply attempt-local refusal details. Each queried placeholder word retains its own
lost-definition result; an unrelated unloaded operand cannot hide that gap.
Existing native Input and genuine resource publications terminate their semantic input edges;
an encoded interpolation parameter field is not automatically an ordinary VGPR read.
The slice reports a conservative union of possible roots. Existing bounded-index observations
limit relative banks; without a bound it visits the complete bank rather than only its base word.
`rdna2_legacy_vcc_writes` shares the existing implicit VALU VCC-writer condition between the
legacy loop liveness scan and diagnostic roots; it consumes no new effects-table fields.

`rdna2_missing_register_reads` records each read of a register the emitter holds no value for,
which emits 0, and reports those of the module the compiler returns. An emitter
that falls back to 0 for a missing SOURCE calls `note_missing_register_read` (a missing old
destination is not a read). A word that never becomes a number is left out: one that only names
resolved descriptors or base pointers, and PRIM_MASK in M0 while only V_INTERP reads it.
`ir/analysis/value_uses` answers that. It walks backwards from the real uses, and a scalar ALU
instruction is one only when its result is.
A graphics program that computes with a launch SYSTEM word is refused by name instead
(`refuse_launch_system_read`, #5543): PRIM_MASK, the first word after the pixel user SGPRs, and
s0-s7 of a merged vertex stage, of which the shell supplies s3 alone. The exception is s2, the
subgroup's counts, which still reads zero with the alarm.

`graphics_user_data_entry` loads the user SGPRs that a vertex or fragment program reads as values
from the draw's own constant buffer (`resources/graphics_user_data.hpp`), and only those (#5608).
A fragment's words carry the memory mark: they are no ballot of the wave, so they cannot be a lane
mask.

`rdna2_lost_scalar_words` handles the other kind of missing word: one an instruction has written and
no lowering kept (a wave mask held as a Bool, a result without a proof). A merge, a loop, a
dispatcher edge or a read that asks for it gets a marker, not 0. Before the module is finished the
markers are followed through the generated code. One that reaches an effect becomes the ballot of
the lane mask its edge held, or refuses the program (`lost-scalar-word`); the others become 0. No
lowering takes part, so a new one that drops a dword is covered. Code that supplies a scalar the
state does not hold asks `scalar_word_lost` first. A ballot needs every lane of the wave in its
block, so a loop that lanes leave one by one takes none. SCC has the same markers: a mask
operation leaves `rs.scc == 0`, a reader in the same block refuses that, and an if, a loop or a
dispatcher edge puts `lost_scc_marker` in its phi or variable, never false. VGPRs are not covered.

`rdna2_readfirst_route` says how each V_READFIRSTLANE_B32 of the returned module got its value: the
first active lane's (`wave`), or this lane's own where the active lanes agree (`equal-lanes`, proved
by `rdna2_lane_agreement`), where an index waterfall runs once per lane (`waterfall`), or with
neither (`own-lane`, which can be wrong and raises the `readfirstlane-own-lane` alarm). A lowering
of that instruction calls `note_readfirst`. The reports observe only. `LinearizedWaterfalls` in the
same file does not: it tells the lowering which reads must stay each lane's own.

`float_mode_support` owns the guest's launch FLOAT_MODE (#4059): what each device promises about
denormals and rounding, and which SPIR-V execution modes realize one mode there. `finish()`
declares them for the widths the module computes in (`spirv/float_mode.cpp`), in every stage. Nothing
is refused for a mode that cannot be declared; the program runs with the host's behaviour and raises
`float-mode-unrealized`. FP_DENORM 1 and 2 (inputs and outputs treated differently) and FP_ROUND 1
and 2 (toward an infinity) have no execution mode. Vulkan lets a device keep a subnormal OPERAND
under DenormFlushToZero and only requires flushed results; RADV flushes both.
A half RESULT (`pack_half_lo`: V_CVT_F16_F32 and the f16 arithmetic) is an OpFConvert, which obeys
these modes, where `shaderFloat16` is enabled. GLSL PackHalf2x16 rounds as the driver likes, and RADV
truncates; it remains for devices without the feature (the alarm says `shaderFloat16`) and for format
conversions (`pack_half_lo_unspecified`, `pack_half2x16`, `unpack_format_half`), which FLOAT_MODE does
not govern. V_CVT_PKRTZ_F16_F32 is integer code. An execution mode covers the whole module, so a
program with half arithmetic under FP_DENORM16 = 0 may also flush its format conversions; the alarm
names that. Without half arithmetic the module keeps 16-bit denormals whatever the mode says.
A stored module replayed on another device loses the modes that device lacks and is refused by name
when it needs `shaderFloat16` (`missing_float_feature`).

`rdna2_arbitrary_placeholder` implements the owner-approved ADR 0038 admission boundary.
The original compiler routes run first; only a refused program with an unloaded-only read retries.
Every admitted read must still have a nonempty, entirely unloaded typed root set. No value,
domain, physical mask word or runtime validity fact is supplied. Owned packets retain their
separate genuine-input contract. Inert module metadata identifies read sites in the selected
module for the observer; failed attempts publish no admission count. Unknown, missing launch,
spill and named trace-gap roots remain refused.
`rdna2_arbitrary_placeholder_scalar` guards the actual legacy lane-local READFIRST lowering
on retries, including straight-line operations before or after an admitted read. The existing
agreeing-source and fragment waterfall proofs remain; real dispatcher broadcasts bypass this
legacy site. A missing scalar publication stays Hard independently of the predicate's roots.
`rdna2_arbitrary_placeholder_inputs` checks actual ordinary operand reads and direct exports
on retries, including direct memory readers and READLANE spill sources. Missing launch/spill inputs stay Hard even when unrelated to the admitted predicate.
A zero fallback for a reaching computed definition names `lost-definition`; an unloaded input
does not authorize discarding that computation. Existing loop assumptions retain their own
back-edge check; no new value or validity fact is supplied.
The early DS readers use the same boundary, including ADDTID data, GDS/shuffle inputs and
implicit M0. A missing computed value stays Hard even when its original operands were genuine;
knowing the inputs does not supply a computation that the ordinary representation lost.
The same input boundary charges implicit old destinations through the existing
`vector_write_depends_on_old_word` predicate and write footprint. Full overwrites do not read
the old word; WRITELANE owns its separate slot-map update. No new transfer facts are inferred.
An inactive-only old destination may retain its existing SSA or a never-written placeholder;
missing computed backing and lane-slot representations keep the ordinary Hard read guard.
Wide scalar readers check both consumed words before their direct map lookups. Implicit SCC
readers use the canonical effects table. Retry entry SCC starts as storage only; the existing
condition tracking follows real writers and retains unloaded-only conditions at their read PCs.
If the retry still refuses, its actual later cause replaces the now-admitted unloaded refusal.
Its output-only observation port is declared here and implemented beside compiler callers in
`gpu/diagnostics`; the compiler includes neither that implementation nor performance observers.

`rdna2_parked_mask_reloads` says where a pixel program gets a lane mask back that it parked in
V_WRITELANE lanes, half by half, by naming the value every register and lane holds. The mask then
stays a Bool: nobody has to ask the subgroup for its 64 bits.

`rdna2_loop_exec_data` proves a preheader EXEC bound over the authentic native Wave64
SCC loop's original instructions. Saved pairs meet every CFG path and back edge; only header EXEC
is the induction hypothesis. Its DATA certificate leaves route admission and existing back-edge
checks unchanged, and supplies no physical mask words or source definedness.

`rdna2_current_word_roots` retains a producer's immutable current-EXEC root view within
canonical word marks. It leaves broader coverage and root obligations intact. Joins retain
only an identical generation view on both edges; lane selections and spills drop it. Buffer ADD/EXCHANGE returns include genuine
address, resource and old-VDATA fallback obligations. It grants no loop route or missing word.

`rdna2_uniform_counter_data` bounds the separate EXEC-exit case: a genuine literal-initialized
scalar counter caps the remaining lanes while condition-region DATA CMPX may remove lanes early.
It excludes surviving wave-scalar results, other EXEC changes and cross-lane producers.
The existing original-word mask proof still checks
every back edge; this boundary adds DATA ancestry only, never route admission or missing words.

Takes a guest shader's instruction bytes and emits a SPIR-V module.

`rdna2_native_image_results` records and consumes the exact result generations of the
established native Wave64 `0xa0` 2D sample lowering. Its complete-word proof requires the
actual source proof and genuine descriptors, and expires after one transfer. `0xa0` is also a
named read in the opcode and effects tables (`image_sample_a0`, #5518), so `record_vector_word_marks`
charges its address words itself; inactive lanes retain their marks.

`rdna2_saved_mask_phi` recognizes completed Bool PHIs whose incoming values are the saved
value and the PHI itself, or the same saved value twice. Both real predecessor branches must
reach that header. Native Wave64 EXEC restores, in compute and in a native fragment, retain this immutable ancestry without changing
the move, physical mask words, lifetime marks or existing route admission.

`rdna2_predicate_operand_roots` keeps each explicit vector operand's read dependencies separate
when a predicate combines different EXEC owners. It uses the legacy root reader supplied by its
caller; source definedness and prior observations remain the existing guard's responsibility.

`rdna2_cfg_local_index_waterfall` proves the closed register-only READFIRSTLANE/CMPX/M0
sequence whose existing waterfall route runs once per lane. It requires a saved cohort,
restored M0 and a dead scalar index; memory/cross-lane bodies need their own proof. Constant-lane
READLANE reloads of spilled scalars may stand between the latch and the EXEC restore. CMPX
preserves VCC. This certificate supplies no source word or general broadcast implementation.
The scalar scope consumer retains a complete current-cohort source only for that exact
fragment packet and its direct M0 copy; other hard scalar relays and expanded-EXEC reads
retain their refusals.

`rdna2_cfg_m0_retirement` checks a bounded straight-line suffix after a closed local-index
packet. It authenticates the decoded packet, including separately stored trailing literals,
and requires no M0 read before an independent overwrite. It consumes legacy effects only;
it supplies no source words or route permission and keeps general M0 liveness conservative.

`rdna2_relative_index_values` bounds U32 index expressions in an existing EXEC cohort; it
authenticates no register DATA. `rdna2_relative_bank_source` combines that range with the closed
fragment packet, current index/M0 generations and complete selected bank words. Its instruction
snapshot publishes only a cohort view after the ordinary writer retains global old-lane marks,
roots and MEMORY; no EXEC ancestry or global scalar authority is added.

- `fragment_entry_facts` / `raster_launch_facts` / `fragment_packet_resources` / `sopp_cfg` — plain data and
  direct-branch helpers the recompiler consumes. They live here, not in `gpu/state` or `gpu/execute`, because
  the recompiler is a pure function of its request (ADR 0006, spec GPU-1) and may include nothing from the
  code that calls it. `ratchet:recompiler-include` counts what is left.
- `rdna2_decode` — instruction decode: formats, opcodes, operands. Pure and side-effect free, which
  makes it the cheapest thing in the stack to unit-test.
- `rdna2_instruction_effects` — the ONE per-opcode table of what an instruction reads and writes
  (SCC read/write, SGPR destination and source widths, implicit VCC/EXEC/M0, EXEC-update kind),
  complete for SOP2/SOP1/SOPK/SOPC/SOPP with reserved encodings listed explicitly (#5146), and
  for every VOP1/VOP2/VOPC/VOP3 opcode its source widths and vector result: how many VGPRs VDST
  receives, whether the result is a 16-bit half, an accumulator or M0-relative, and whether each
  lane depends only on its own operands (`Rdna2LaneFlow`). The "complete word", "lane-mapped",
  "keeps the old VDST" and "cross-lane" questions every vector-word analysis asks come from it
  (#5143: v_add3_u32 was missing from three private copies). PS5 code uses gfx10.1-era VALU
  encodings gfx1030 dropped (v_madak_f32, v_mad_f32), so the VALU rows are llvm-mc gfx1030 UNION
  gfx1013. Ask it; do not add a private opcode list beside it. `test_rdna2_instruction_effects`
  fails when a decodable opcode has no entry. Other questions and formats are still answered by
  older helpers.
- `rdna2_cfg_scalar_merge` — scalar CFG merge-deadness, physical mask-write widths and VCC liveness scans.
  The control, ALU and memory sources retain the existing instruction proofs; the private routes
  header holds borrowed worklist variables. The CFG umbrella exports the public proof API.
- `rdna2_to_spirv` (+ `_internal`, `emit_alu`, `emit_cfg`, `alu_support`, `cfg_support`) — the
  translator: register state, control-flow structurization, and per-instruction lowering.
  The existing SOPP opcode switch lives in `ir/lower/sopp_case_routes`, borrowing the original
  emitter state and safe-branch set without changing branch or barrier admission.
- `spirv/texture_types` — sampled-image type construction and texture descriptor declarations.
  Their bodies compile in a source; defaults and the type-key accessor stay with `SpirvCompute`.
- `spirv/lds_gds_access` — internal GDS storage declarations, predicated LDS stores and the
  workgroup-scratch wave-append implementation. Their defaults stay on `SpirvCompute` declarations;
  the unchanged bodies compile in a source alongside the other DS/GDS definitions.
- `rdna2_cfg_counted_loop` — counted-loop shapes and their admission rules, shared by the
  structured emitter and IR region tree. `rdna2_cfg_branch_helpers` holds the common branch target,
  waterfall and bottom-tested SCC-condition helpers. Their bodies compile in sources;
  `rdna2_cfg_support.hpp` includes their declarations for existing callers.
- `rdna2_cfg_divergent_shapes` — divergent-loop shape data, candidate bounds, nesting/entry-edge
  validation and candidate ordering. Their non-template bodies compile in a source; the CFG umbrella
  includes their declarations for existing callers.

- `rdna2_cfg_loop_admission` — divergent-loop interior exits and final condition-shape admission.
  It returns the shared refusal records; its non-template bodies compile in a source, while
  `rdna2_cfg_support.hpp` exposes these declarations to existing callers.

- `rdna2_cfg_divergent_detector` — divergent-loop orchestration and bounded rejection reports,
  including their program/cause/pc/caller-role key. Defaults live in its header; the source owns
  the detector and reporter bodies. The CFG umbrella includes the API for existing callers.

- `rdna2_cfg_pcrel_tables` — embedded-table facts, scalar propagation and descriptor shape checks.
  `rdna2_cfg_pcrel_loads` holds the format-specific table-folding proofs. The original detector
  owns their borrowed closures; the CFG umbrella exports the public declarations.

- `rdna2_cfg_forward_admission` — forward-if shapes, branch classification, target resolution and
  region admission. `rdna2_cfg_forward_detector` owns the original detector closures; its private
  passes collect and validate regions. Their bodies compile in sources, and the CFG umbrella
  exposes the declarations to existing callers.

- `rdna2_cfg_uniform_branch` / `rdna2_cfg_uniform_inputs` — workgroup-uniform VCC/SCC branch proofs
  and their recursive operand/definition slices. The original closures retain their state and borrow
  through the private parts header; the CFG umbrella includes the public proof declarations.

- `rdna2_cfg_scalar_sources` — source-mark propagation and saved-mask snapshots. Its source-private
  word helper borrows the original mark state; the CFG umbrella exposes the declarations.
  `rdna2_cfg_scalar_source_reads` compiles the pure instruction-read predicates separately for
  standalone CPU proofs. Shared source widths stay in `rdna2_scalar_source_words`.
- `rdna2_scalar_exec_scopes` — bounded READFIRSTLANE/SALU generation views of existing vector
  EXEC proofs. Global marks remain in place; writes, joins and loop boundaries expire the views.
  Native READFIRSTLANE views additionally require an agreement proof for the original input;
  they do not supply cross-lane broadcast lowering or whole-wave DATA-to-mask authority.
- `rdna2_cfg_wave_uniform` — VCC-preserving instruction scans and the recursive proof that one
  guest wave agrees on an exit condition. Its private scalar/VGPR slices borrow the original
  recursion object. Workgroup branch admission additionally proves agreement across waves.

- `rdna2_cfg_barrier_phases` — existing barrier-phase recognition and terminal-SCC guard proof.
  The original recursive closure stays with the analysis; `rdna2_cfg_barrier_proof_parts` holds
  its delegated bodies and scalar-prefix check. The CFG umbrella exports the public declarations.


- `rdna2_cfg_trip_settings` — CFG trip-bound selector parsing, its parse counter and the per-thread
  operation pin. The bodies compile in a source; the CFG umbrella includes their declarations, while
  the public operation scope and witness-emission helpers retain their existing owners.
- `rdna2_cfg_must_dataflow` — the templated must-fact walk and full-EXEC-mask predicate used by
  workgroup branch proofs. The template stays in its responsibility header; the predicate compiles
  in a source. The CFG umbrella exposes these declarations to existing callers.


- `rdna2_reg_state` — the translator's register-state data and shared mark queries / mask-half
  expiry. `rdna2_to_spirv_internal.hpp` includes its declarations for existing callers;
  non-template helper bodies live in the source.

- `ngg_subgroup_shell` / `ngg_subgroup_abi` / `ngg_export_record` — the merged ES+GS NGG subgroup
  shell (#3135 P2): one Vulkan workgroup per guest subgroup, launch values and an export record
  buffer in descriptor set 2, GS_ALLOC_REQ captured into a per-subgroup header. `ngg_subgroup_abi`
  is the static admission over the linked program (launch SGPR/VGPR reads, EXEC, side effects,
  messages, export shapes), each refusal named; `ngg_export_record` is the record layout the
  pass-through draw consumes. Compile and offline execution only; nothing live dispatches it.
- `ngg_raster_commit` — that pass-through draw (#3135 P3): a vertex stage that reads the export
  record buffer, rejects malformed connectivity as degenerate primitives (and counts it), rotates
  corners for PROVOKING_VTX_LAST, takes the layer from the provoking vertex, and routes it through
  the vertex stage, a forwarding geometry stage, or the interpolation geometry stage. Offline only.
- `param_ps_routing` — the one PARAM-to-fragment-input routing rule every vertex-side commit stage
  publishes through, so the owned-wave and NGG commits cannot drift from each other.
- `rdna2_cfg_registers` — shared register storage/effect inventory extracted from the capped CFG
  file. Native VINTRP P2/MOV destinations participate in SSA joins; native P1 is a no-op. An explicit
  owned-packet caller also includes P1's partial write. Storage reload never grants per-lane entry validity.
- `rdna2_structured_saved_masks` — saved-predicate joins for structured one-arm and if/else regions.
  Both predecessors must supply the current Bool domain, or ordinary portable Wave64 must retain
  genuine current physical DATA pairs on both edges before scalar seeding. A missing view is not
  false DATA; other live mixed domains refuse, while complete replacements can retire a dead view.
- `rdna2_exec_skip_region` — the GUEST-level verdict on the region a forward `s_cbranch_execz` skips:
  scalar live-out, scalar memory effect, wave-level side effect, foreign exit (ADR 0028 route 2). The
  structured fragment emitter publishes a clean verdict as `Prosper.FragmentExecSkipVote=<id>` module
  metadata on the vote; `lower_fragment_votes` treats it only as an additional necessary condition,
  because effects such as `s_sendmsg` lower to nothing and the SPIR-V cannot show them.
- `rdna2_counted_loop_guard` — the counted-loop lowering's proof that a wave-empty
  `s_cbranch_execz` guard around or inside the loop may be linearized (the `s_and_saveexec` form
  and UE4's `s_mov sN, exec … v_cmpx` form). A shape it does not prove is left to `emit_alu`,
  which refuses the branch under narrowed EXEC.
- `rdna2_launch_vgprs` — the one inventory of VGPRs a wave starts with: pixel `SPI_PS_INPUT_ENA`/`ADDR`
  fields and compute `TIDIG_COMP_CNT` thread ids, each word marked supplied, partial (ANCILLARY,
  when `rdna2_launch_word_use` finds the program reading a bit nothing binds; the shell then prints one
  `[launch-input-unbound]` line for the program), unsupplied (hardware loads it, this backend has no value) or reserved. The
  shells retain their existing supplied/partial bindings and seeding; `shader_inspect
  --inputs` prints the same inventory. A new system-value binding changes this file and its shell
  together.
- `fragment_barycentrics` — which I/J words of that inventory come from BaryCoordKHR (#5519): only
  those the program can read other than through VINTRP (`InterpolationWordUse`), and only when the
  device published the extension and the guest primitive is a list or a strip. Without them the words
  stay unsupplied and the program is refused where it needs one. `rdna2_launch_word_lanes` decides
  whether a lane can still hold such a word when it is read; a program refused without a word that it
  only keeps is compiled once more with it (`recompile_fragment`).
- `rdna2_active_vector_words` — puts the dispatcher's proof that a vector word is genuine in every
  lane of the CURRENT EXEC (`EntryValidity::exec_vectors`, from the validity analysis) on the marks of
  a register file, at every case entry (#5173). Also the numbers of the slots `ds_write_addtid_b32`
  spills to.
- `rdna2_vector_word_marks` — emitter provenance for current vector generations. Complete arithmetic and buffer reads
  retains separate active-EXEC and inactive old-generation obligations; a scoped read does not
  authenticate the whole word, an expanded EXEC or memory initialization. A word written over an old
  one that is defined, or defined once a loop's proof holds, is missing in no lane: it owes that loop's
  roots, and keeps the active proof beside them. `rdna2_vector_word_trace` prints each step for
  `shader_inspect --trace-words`.
- `rdna2_smem_pointer_provenance` — the once-per-program SMEM pointer and raw-data provenance seed
  every compute and fragment shell runs before emission; it only fills `RegState` facts.
- `rdna2_dead_wave_masks` — the liveness proof that lets the CFG emitter elide a 64-bit VCC mask
  logical whose result no observable read can reach.
- `rdna2_spilled_mask_halves` — a CFG MUST fact the dispatcher's Wave64 mask analysis carries:
  which saved-mask instance each `v_writelane` slot and reloaded SGPR holds a half of, so a pair
  reassembled from both halves of one mask stays a mask across a block edge.
- `rdna2_mask_half_alias` — the companion MUST analysis for exact native Wave64: which physical
  half (LO/HI) of EXEC a spill slot or reloaded SGPR holds, so a reload can publish that ballot
  word as scalar data.
- `rdna2_spill_slot_domain` — whether each `v_writelane` slot holds data or a mask on every path,
  so the dispatcher types a `v_readlane` reload the way `emit_alu` did. The dispatcher's two
  Function variables per slot carry no runtime tag; without this a reload read the other domain's
  placeholder (#4600).
- `rdna2_loop_vcc_carry` — what the divergent-loop emitter does with VCC when a loop body recycles
  it as scalar scratch: the back-edge placeholder (only when VCC is provably dead at the header),
  the merge check, and the exit-state cleanup. Every refusal here logs a terminal reason.
- `rdna2_lane_slot_carry` — the STRUCTURED emitter's counterpart of the dispatcher's slot
  variables: `v_writelane` spill slots get loop-header phis, the exit edge's value at a loop merge,
  and phis at if merges. Without it a slot read in a loop saw its preheader value forever (Kena's
  spilled loop counter hung the GPU).
- `rdna2_recompile_fragment_packet` — an owned 64-slot guest-fragment executor in a physical
  64-worker compute workgroup. It directly uses the synchronized CFG services for whole-wave
  votes, saved-mask reductions, canonical-half mask MBCNT, READLANE and explicit logical-quad B64 WQM,
  alongside numeric source-word MBCNT at owned logical lane positions, then records raw EXP
  metadata/payload instead of killing physical workers or writing a framebuffer. It is NOT a
  raster fallback: missing
  slot/demanded-mask/scalar state, unsupported interpolation, FP arithmetic, image/memory effects and repeated exports
  refuse transactionally. `fragment_packet_contract` evaluates actual emitted uint sinks from
  project-owned packets; `spv_validate` emits this entry separately. No live DrawItem enters it.
  Quad consumers additionally require the supplied consecutive-logical-quad topology tag; it grants
  no raster packing/helper authority. B32 WQM and unsupported constant/forms remain named gaps.
- `raster_quad_collector` — an input-only fragment emitter and transactional raw-record decoder.
  Four unconditional QuadBroadcasts retain helpers before a nonhelper reserves a bounded scratch
  slot. These are host raster observations, not initialized guest registers or logical Wave64
  packets. The shipping renderer companion in `tests/fixtures/raster_quad_collection_gpu.h` owns
  the actual scratch pass; it declines unproved pre-raster effects, missing producing modules and
  unsupported domains. No framebuffer export, depth/blend commit or guest-wave packing is added.
- `fragment_resource_packet` — a separate owned-input packet compiler/transactional EXP consumer.
  `fragment_packet_resource_preflight` checks original read-PC/descriptor/parameter/M0 ownership
  and all-path counter-specific WAIT completion; `fragment_packet_resource_services` emits actual SMEM,
  P1/P2, explicit-LZ/L nearest sampling and integer finite F32 operations from those inputs.
  `fragment_packet_f32` preserves explicit input/output denorm and rounding modes in integer
  arithmetic; nonfinite/overflow and non-exact interpolation remain named runtime failures.
  All64 workers rendezvous and append sticky statuses; ANY failure prevents the consumer from
  publishing ANY raw EXP record. Integer packet ABI/native paths remain separate. Missing/partial
  VGPR columns activate the appended VGP1 per-logical-lane validity contract; full-dword masked
  writers establish scratch definitions, never launch input authority. Direct/implicit P2/wide
  image reads, EXEC-ignoring selected peers and even inactive enabled raw EXP payload must have
  genuine values. `fragment_packet_definedness` checks reads before overlapping writes and keeps
  the first failure; READLANE validity uses the existing uniform phase. Completed consumers must
  validate all64 records and the original-site whitelist before publishing any EXP. Fully supplied
  legacy packets keep their unextended wire format. This does not initialize inputs from host raster records,
  enable implicit/bias sampling, establish live resource epochs, or admit any real DrawItem.
  `fragment_packet_special_f32` supplies integer-backed RCP/SQRT/direct RSQ, choosing correctly
  rounded software results within the published approximation envelope, not AMD-unit bit identity.
  Opcode-specific sign-preserving denormal flushing is separate from ordinary mode controls.
  Retained producing PS RSRC2 must prove no handler, or disabled relevant floating exceptions and
  DEBUG; MODE/STATUS observation remains unsupported. NaN payloads and negative roots remain
  transactional named runtime failures, not guessed canonical values. This is not full special FP.
- `fragment_packet_vgpr_requirements` inventories exact immutable raw program storage/read facts,
  pinned by the existing ShaderCodeAnalysis owner and consumed by shipping draw preparation.
  A structural writer is not proof of a value on EXEC-off lanes; runtime validity and real entry
  mask/helper/system/composition/commit authority remain separate obligations. The CPU-only
  `PROSPER_VGPR_DEFINEDNESS_SPV_DIRECTORY` diagnostic retains actual emitted SOURCE for validation;
  unset writes no files and never changes guest lowering or admission.
- `fragment_packet_mask_requirements` is the same immutable analysis owner's instruction-order,
  all-path inventory of demanded initial EXEC/VCC/SCC. Kernel compilation and cached wave packing
  distinguish individual presence from raw storage; shipping preparation consumes the exact code
  facts without per-draw parsing. Complete original writers may make initial values unnecessary,
  never an actual supplied branch value or an internal zero placeholder. READLANE's selected peer,
  WQM/partial writes and the existing inactive raw EXP contract remain separate obligations.
- `rdna2_waitcnt` decodes the original RDNA2 split VM, EXP and six-bit LGKM fields. A zero
  threshold drains only its own pending set; a maximum grants no completion. Effects-only
  scalar-origin/mask inventory may preserve canonical partial WAITs without granting readiness,
  while execution still refuses intermediate thresholds until a count/order proof exists.
  Unmodeled bit7 is retained and named unsupported, not declared ISA-invalid.
- `fragment_packet_wave_data` separates cached original-program SOURCE/profile from dynamic owned
  logical64 wave regions. Checked per-workgroup bases load genuine scalar/M0/resource/VGPR words;
  all-wave status validation precedes any publication. Shared image bindings remain a bounded
  initial domain. Private readonly binding2 placement ownership guards mutable binding0 routes
  uniformly before guest/barriers/stores; that retained dispatcher authority is not a live P5 lease.
  It grants no raster scheduling, system-entry derivation or shipping admission.
- `fragment_draw_capacity` and `_emission` define a separate WAT2 immutable GPU-capacity/placement
  contract. It binds the complete collector shape before shader address generation; capacity and
  zero storage never authenticate guest entry state. The default WAT1 compiler/wire stay unchanged.
  `fragment_draw_gpu` emits count/indirect-dispatch and genuine-quad assembly; `_commit_gpu` checks
  every original worker status/site plus retained raster provenance and unique pixel indexing
  before publishing one device whole-draw gate. Replay writes through normal fixed-function
  attachments only after that gate. Its immutable original EXP inventory and explicit Architectural
  EXP14 policy must match emitted schema metadata; a raw12 or forged raw14 shape is not authority.
  Missing/inactive occupied exports refuse the whole draw before attachment mutation. Genuine
  helper/system/M0/coefficients/resources and observable
  cross-quad composition are separate future recipes, not padded values or waived requirements.
- `fragment_packet_exports` owns explicit architectural EXP observation/schema and transactional
  typed accumulation; `fragment_packet_exports_emit` emits EXP14 only when that immutable policy
  is selected. Original current EXEC, not host eligibility/final VM, authorizes payload reads.
  Unobserved sources remain optional/absent; compressed channels retain raw16 bits without guest
  format conversion. Last executed VM controls validity; DONE/control/null events remain visible.
  All existing default raw12 observations and inactive assertions remain unchanged. Completed
  resource and cached-wave consumers stage typed events until every status/wave succeeds. This
  is suitable input for a later ordered attachment transaction, NOT attachment/raster authority.
  `fragment_packet_export_timing` proves current EXEC and every enabled physical payload word
  stable through all forward paths until EXPCNT0 or ordinary END's implicit drain. Unsafe
  overwrites remain named gaps; DONE alone never drains. Eager private records do not claim bus
  timing, externally visible attachment writes or live resource epochs. RDNA2 STATUS.SKIP_EXPORT
  is VS-only; this PS contract does not invent a missing status input or infer a stored zero.
- `rdna2_mask_move` supplies the shared S_MOV_B64-to-EXEC lowering. Owned Wave64 packets consume
  two genuine instruction-order MUST scalar words at their logical lane position, independently
  of old EXEC, and preserve SCC. `rdna2_packet_raw_masks` materializes selected complete ordinary
  saved-SGPR masks through the uniform tagged workgroup phase before physical DATA reads/partial
  replacements; either physical overwrite expires the old complete alias. Actual absent sources
  remain named refusals; scalar initialization or the old complete Bool alias is not that proof. Native fragment lowering is
  separate and retains its existing exact-subgroup contract.
- `spirv_builder` — small hand-built SPIR-V modules. **These include shipped shaders**:
  `frontends/shared/live/live_compute.cpp`'s `prepare_compare_pipeline()` feeds
  `build_compute_compare_uvec4()` straight to `vkCreateShaderModule` on the live path. The GPU
  texture detiler also uses modules built here. Treating
  them as test fixtures is what let an invalid `OpAccessChain` reach real devices (#1711), and
  `tools/spv_validate` exists to stop exactly that — so a change here is a change to shipped
  shader code, not to a fixture. It is not a general emitter either.
- `gta5/`, `indirect/` — see their own AGENTS.md.
- `ir/` — the SSA IR of ADR 0012 and the instruction families already lowered through it (the scalar
  ALU first). New lowering work for a migrated family goes there, not into `rdna2_emit_alu.cpp`;
  `ir/HOW_TO_ADD_A_FAMILY.md` is the migration recipe.

**An unsupported op is a FATAL gap, not an acceptable skip.** Reject paths exist as a fail-visible
backstop for genuinely unknown encodings — mark `CONFIDENCE: LOW`, log loudly, file an issue with the
exact opcode — but every one hit on a live boot is the next thing to implement. A silently skipped
instruction drops real rendered content and reads as "handled".

**No title id in a condition, and no title-named module outside `gta5/`.** The architecture
ratchet (`CLAUDE.md` § *Architecture and performance ratchets*) counts `PPSA#####` outside comments
and caps `gta5/`'s size, so a lowering one title needs either generalises into the translator or
lands in `gta5/` with its measurement — and shrinking `gta5/` by generalising is the direction.
Compile cost is a frame-time cost: the recompiler's output must be cacheable by program bytes so
that, after warm-up, nothing here runs on the submit thread (P3). `rdna2_emit_alu.cpp` only
dispatches to the lowerings in `ir/lower/`; keep it that way. The CFG dispatcher
(`emit_cfg_state_machine`) is `dispatcher/`, with its own map.

## `SignedZeroInfNanPreserve`: a correctness contract, and a device gate

RDNA2 float arithmetic defines Inf, NaN and signed zero exactly. Vulkan does **not** promise that by
default: without `SPV_KHR_float_controls`' execution mode a driver may compile the module assuming
those values never occur. Guest shaders do rely on them — a compiler-generated `sign()` idiom
synthesises `+Inf` with integer shifts and multiplies by it — and on NVIDIA that multiply returned 0,
which blacked out a whole title's world while its UI stayed perfect (#3479). RADV preserves Inf, so
the same build was correct on Linux and the defect looked like a title quirk.

`declare_float_controls()` in `rdna2_to_spirv_internal.hpp` emits it from every `begin*()` — but only
on a device that has been **measured** to accept it. Declaring a capability the device does not
satisfy makes the module invalid rather than merely unoptimised, and a driver is free to honour an
invalid module: the first revision declared it unconditionally and CI's Vulkan validation scan
reported two VUIDs x475 across four binaries while every one of 464 tests passed (#3561). The verdict
is published by whoever owns a Vulkan device, through
`gpu/execute/float_controls_probe.hpp`; the emitter only reads it, and reads "no" until somebody has
asked a real device. Publishers are ANDed, and nothing is declared until one publishes — an offline
caller therefore emits the neutral form, which is legal everywhere.

Three things follow. **Do not add a new stage entry point without calling it** —
`tests/gpu/recompiler/test_float_controls.cpp` asserts the declaration for all four stages and is the
cheapest place to notice. **Do not re-derive the gate away from a device list**: "every device we run
on has the property" is the claim that failed, and no green test run can contradict a property
nothing queries. And **an execution test cannot guard any of this**: an `Inf * x` kernel passes on
RADV and on the lavapipe CI runs whether or not the mode is declared, because those implementations
preserve Inf anyway, so the guard is structural on purpose. The hand-built modules in
`spirv_builder` are prosper's own code rather than translated guest code and are deliberately outside
this contract.

`FloatTransportConfig` is a separate, immutable producing profile. Explicit nonfinite F32 transport
requires both enabled `shaderFloatControls2` and the SZI32 property; device owners publish only after
successful device creation. Cache keys, retained draws/failures and replay pass the actual profile,
never an ambient capability guess. Its per-instruction `FPFastMathMode None` covers only scalar
cross-float Bitcasts and floating fragment Input loads. It does not promise signaling-NaN payload
identity, arithmetic denorm/rounding behavior, or any uniform/frozen/address authority. The vote
parser accepts only this exact typed envelope and removes its old implicit finite-back premise for
decorated transport; `FPFastMathDefault`, other flags and unrelated decorated operations refuse.

## `PROSPER_CFG_TRIP_BOUND` — is this a non-terminating loop?

A guest program whose control flow neither structured emitter accepts is lowered by
`emit_cfg_state_machine` into ONE SPIR-V loop over a switch of dispatch ordinals. A recompiled loop
that never ends hangs the GPU into a driver reset, and from outside that is indistinguishable from a
slow shader or from a defect elsewhere in the submit. `PROSPER_CFG_TRIP_BOUND=N` caps that back edge
so the question becomes one run. It is a **diagnostic**: truncating guest control flow produces wrong
results by construction.

    PROSPER_CFG_TRIP_BOUND=4096            # required: the cap
    PROSPER_CFG_TRIP_BOUND_PROGRAM=0xADDR  # one program, so other shaders stay byte-identical
    PROSPER_CFG_TRIP_BOUND_PHASE=0         # REQUIRED -- nothing is emitted without it
    PROSPER_CFG_TRIP_BOUND_ORDINAL=45      # optional: cap ONE loop inside a multi-loop program

Three things about it are load-bearing and each has cost someone a run:

- **It covers the CFG dispatcher only.** The two structured loop emitters never call it, so a null
  result from a structurizer-accepted program means *not measured*, never *does not run away*.
- **The witness is COMPUTE-only; the cap is not.** The device-side hit record lives in the internal
  GDS buffer, which only the compute executor binds, prepares and reads back. A graphics program is
  still capped — and says so, once, on stderr — but publishes nothing, so on a draw you must confirm
  the draw still ran (`PROSPER_DRAW_PROGRAM_CENSUS`) before reading a surviving device as a hit.
- **A plain cap says "some loop here", not "this loop".** `_ORDINAL=K` counts only the traversals
  about to re-enter ordinal K, so one arm per candidate header localizes the runaway; read the
  ordinal → guest-pc map the arm prints, never map one by hand. Astro Bot's world-map pixel program
  `0x5008f1400` has four guest loops behind one dispatcher and this is how the runaway among them was
  named (#3193).

- **The selectors are sampled ONCE per shader-cache operation, not read per site.** They are part
  of the cache key — the cache is keyed on code BYTES and never on the address, so a bounded target
  and an unbounded non-target with identical bodies would collide on one entry. That only works if
  the key and the module agree about which settings were in force, and before #3714 the key sampled
  them in `gpu_executor.cpp` while the emitter re-read the environment from **three** further sites
  (all in `rdna2_emit_cfg.cpp` then). A change in between keys an entry under settings A while
  the module in it was built under B, for good, with nothing to report it. `TripBoundOperation` pins
  one owned value across both halves. Inside a submit the pinned value is sampled once per submit,
  and outside every submit each operation parses afresh — which is what keeps
  `test_cfg_trip_bound`'s arm/compile/disarm/compile working in one process.
  **`compute_trip_witness_active()` is a fourth reader and is deliberately NOT pinned**: its only
  callers are `gpu_executor.cpp:8573` and `:8880`, which ask at DISPATCH time — after the module
  exists — to decide whether to bind the GDS witness buffer. It is outside any operation, reads
  live, and is the ~283k-call residual #3714 left behind. So "the settings are pinned" is a
  statement about the key and the emitter, not about every reader in the tree.

- **Wave64 compute on a narrower host: `compute_wave_route.{hpp,cpp}` is the analysis, not an
  emitter** (ADR 0028, #4753). It inventories every cross-lane operation of a decoded compute program
  (readlane, readfirstlane, mbcnt, whole-wave vote branches, `s_bcnt1/s_ff1` over a mask, DPP,
  permlane, `ds_swizzle`, `ds_permute`, `ds_bpermute`, `ds_append`) with the control-flow context it sits in, and
  `select_compute_wave_route` turns that plus the host/launch facts into one of `native`,
  `width-independent`, `workgroup-exchange`, `needs-n-lanes` or `refused:<reason>`. The context comes
  from this directory's own region detectors (`detect_forward_ifs`, `detect_divergent_loops`), so
  "uniform" means what the compute emitter's `top_level_pc` means. **It describes a proof over the
  guest program, not what the emitter did**: most programs it calls `workgroup-exchange` already
  compile by default through the scratch votes and the exact guest-wave dispatcher
  (`emit_cfg_state_machine`), and a program it calls `needs-n-lanes` can still be compiled exactly by
  that dispatcher. The route's job today is the `route=` field of `[wave64-unsupported]`, so a refusal
  says which of those it is.

- **`PROSPER_WAVE64_EXCHANGE` (default OFF, a guest-behaviour selector, #4753) gives a module that
  needs a wider subgroup than the host has a second chance** through the exact dispatcher.
  `recompile_compute` compiles normally; when `ComputeShaderConfig::wave64_exchange_width` is set and
  the module's `Prosper.ComputeSubgroupMin` exceeds it, it recompiles with
  `force_exchange_dispatcher` and keeps that result only if it compiles AND no longer needs the wider
  subgroup, so a refusal is never swapped for an approximation. The retry module carries
  `Prosper.ComputeWave64Exchange=1`; the live frontend then applies the device limits only it knows
  (`frontends/shared/live/compute_wave_admission.hpp`). The width is part of the shader-cache key and
  is not serialized into captures, so a replay recompiles with the route off.

Every SPIR-V emitter path is `spirv-val`-gated in CI (`tools/spv_validate`) with one representative
module per path, not one per game shader.

Primary reference: *"RDNA 2" Instruction Set Architecture Reference Guide* (AMD doc 70648). PS5
extensions and AGC behaviour still require live title evidence.

`rdna2_spirv_compute.inl` holds the builder class under the existing internal umbrella. Its
state, value-operation, resource and workgroup/stage sections are class-scope includes, kept in
original member order. Nontrivial method bodies compile in the facility sources under `spirv/`;
include the umbrella rather than these declaration sections directly.
Direct section includes redirect through the umbrella; declaration/member scope guards keep
the original payload at its original class site.

`rdna2_scalar_source_words` consumes the canonical effects table for VOP3P as well as ordinary
VALU forms. A packed pair of halves is one physical scalar word; absent adjacent SGPRs do not
supply an operand or justify poisoning that word.

`shader_call_inline` replaces a compute program's calls (`s_swappc_b64` through a table of functions)
by the functions' own text, before translation; its header has the layout. `gpu/execute/shader_call_link`
reads the table.
`rdna2_placeholder_trace_memo` keeps origin traces while the emitter adds facts. A kept step belongs to the
facts it was made with; after a change only the steps whose own roots differ are forgotten.
`rdna2_placeholder_origin_memory` observes successful scalar-load publication as a supplied input.
Missing/fabricated scalar results cannot terminate a trace. It also retains the separate memory-result obligation in an origin
slice. An unloaded address does not authorize an atomic, cross-lane result or unproved read;
`unproved-memory-result` stays Hard. Read contracts observe the existing bounded/actual-address
lowering and conjoin observations across attempts.
A stack slot (`DS_*_ADDTID`) of a pixel program is such memory too: before its first spill it holds
what an earlier wave left, an `Unloaded` root. That is only true while no two slots share bytes and
nothing else writes the space, which `separate_addtid_spills` checks over the whole program.
`select_takes_known_word` is the one place an operand is judged by fewer lanes than EXEC:
`v_cndmask_b32` reads SRC1 only in the lanes its condition names.
`rdna2_arbitrary_placeholder_loop` retains existing strong address-read obligations: an unloaded
back edge cannot authorize an unbounded or writing address. The lane-local READFIRST fallback
also remains Hard as `unmodelled-scalar-publication`: a real whole-wave value is required, and no
broadcast is invented by the origin inventory. Compute on a host subgroup of the guest wave's size
has that value (`ir/lower/vop1_compute_readfirst`), except inside a linearized waterfall.
Those dependencies report `unproved-strong-read` and stay Hard.

`rdna2_cfg_descriptor_sregs` inventories direct entry descriptors separately from scalar SSA
storage. The dispatcher retains its existing per-path retirement; this helper grants no input.

The native fragment READFIRST retry now has a real current-EXEC broadcast in `spirv/`, selected
by `ir/lower/vop1_fragment_readfirst`. The module declares maximal reconvergence for ordinary
helper participation; its physical wave contract and ordinary Hard input guards stay separate.

`rdna2_native_fragment_collectives` isolates an explicit native collective attempt. It is made
after the ordinary Arbitrary retry still refuses a scalar publication, and for a module with a
READFIRST whose active lanes nothing shows to agree: that attempt's result then stands, module or
refusal. It changes no other successful module.
Its entry EXEC excludes helpers; full quads and maximal reconvergence make helper participation
explicit, and native WQM widens the existing mask without adding SCC or physical-word authority.

`fragment_wave_fold` recognises the guest's WaveActiveMin and WaveActiveBitOr (a fold over all lanes,
then reads of lanes 31 and 63, or 15 and 31) before a pixel program is decoded for emission, and turns the
two reads into one V_READFIRSTLANE that `spirv/fragment_readfirst` emits as a reduction over the active
lanes. A draw need not fill the wave, and then those two lanes do not exist here: a program that reads them
gets what is left there, and a loop over the lights of a pixel may never end.

`rdna2_proved_words` is where the structured emitter's own word marks meet the validity analysis: before
each instruction of the arbitrary-placeholder retry it clears the marks the analysis refutes. It never
adds one. `rdna2_readfirst_route` tells the analysis which form each V_READFIRSTLANE_B32 takes, and
`rdna2_populated_exec` which of them always find a lane on. A form the emitter changes has to change there.

`rdna2_whole_quad_masks` lowers S_WQM on a lane mask: the host's quad operations in a pixel shader, a
ballot in compute on a native wave. Portable compute knows one lane: the program is compiled again
through the dispatcher, whose common phase exchanges the lanes, and refused where that cannot hold it. Outside that attempt
a pixel module starts with its helper lanes on, so the usual `s_wqm_b64 exec, exec` stays a copy. In
a loop that lanes leave one by one only the collective attempt has an answer.

The Arbitrary old-destination guard separates active accumulator/partial-word reads from inactive
preservation for plain lane-mapped writes and native interpolation. Existing cohort marks retain
Hard outside lanes; a later expanded reader still requires the actual old input. Other memory
and cross-lane forms keep their existing guard.

`spirv/texture_heap.cpp` emits the reads of a texture heap: the slot buffer gives the image's number in
the array of its shape, and slot 0 is an image of zeros.

A wide descriptor load gives its key to every group of four words it loads, not only to the first
(`rdna2_table_load_reach`): the second half of an `s_load_dwordx8` is a descriptor of its own.
