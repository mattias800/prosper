# Shader inspect

`shader_inspect` decodes one raw RDNA2 shader. It is the fast offline path for mapping shader control
flow before changing the recompiler.

```bash
cmake --build build-linux -j8 --target shader_inspect
./build-linux/shader_inspect /tmp/shaders/exec_ps_7f123400.bin

# Run the complete stage translator too; PROSPER_DBG identifies a contextual rejection PC.
PROSPER_DBG=1 ./build-linux/shader_inspect /tmp/shaders/exec_vs_7f123400.bin --stage vertex
PROSPER_DBG=1 ./build-linux/shader_inspect /tmp/shaders/exec_cs_7f123400.bin --stage compute
```

`PROSPER_SHADER_DUMP=DIR` writes raw shaders that fail recompilation. To inspect a shader that succeeds,
run the title or replay with `PROSPER_SHADER_DUMP_SUCCESS=DIR`. Each unique successful graphics or compute shader
produces a pair such as:

```text
success_ps_at_00000005008f1400_35956264829da0c6_62ad8faab4566b7a.bin
success_ps_at_00000005008f1400_35956264829da0c6_62ad8faab4566b7a.spv
success_cs_at_0000000413dc6700_6f6a5fdd6e9f8d73_2339aa565126d182.bin
success_cs_at_0000000413dc6700_6f6a5fdd6e9f8d73_2339aa565126d182.spv
```

The field after the stage tag is the **guest code address** (#3196), so a program you identified by
address is one glob away — `ls DIR/success_*_at_00000005008efd00_*` — and
`PROSPER_SHADER_DUMP_PROGRAM=0x5008efd00` narrows the run to it so a 4K boot does not write thousands
of modules. A chained vertex program also writes a `_main_<main-addr>_<main-hash>.bin` holding its NGG
continuation, and either half's address selects the pair. See `tools/AGENTS.md` for the filter's full
contract, including why a malformed spec dumps everything rather than nothing.

For a large live compute program that reaches the backend but fails during Vulkan pipeline creation,
filter the backend trace by guest code address and dump only that exact translated module:

```sh
PROSPER_COMPUTELOG_CODE=0x50057b800 \
PROSPER_COMPUTELOG_SPIRV=~/prosper-shaders/target.spv \
  ./build-linux/prosper-app --dump <DUMP_ROOT>/PPSA21564-app0
spirv-val --target-env vulkan1.2 ~/prosper-shaders/target.spv
```

The destination directory must already exist. As with raw shader dumps, the resulting SPIR-V is
title-derived diagnostic data: keep it local and do not commit it.

`PROSPER_COMPUTELOG_RAW=PATH` is the other half of that pair, and it is the one `shader_inspect`
consumes: it writes the **guest RDNA2 bytes** of the same traced program, so "what did the guest
write" and "what did we emit" can be compared for one address in a single run.

```sh
PROSPER_COMPUTELOG_CODE=0x413dc6700 \
PROSPER_COMPUTELOG_RAW=~/work/target.bin \
PROSPER_COMPUTELOG_SPIRV=~/work/target.spv \
  ./build-linux/prosper-app <DUMP_ROOT>/<TITLE_ID>-app0
./build-linux/shader_inspect ~/work/target.bin        # guest ISA, with resolved branch targets
```

Reach for it whenever the question is about **control flow** — where the loops are, what a loop's
exits are, whether a branch is backward. `PROSPER_SHADER_DUMP_SUCCESS` also writes raw `.bin` files,
and since #3196 those filenames carry the code address too, so either route recovers a program by
address; this one is still the right choice when you want *one* live traced program and its emitted
SPIR-V written to exact paths you name. The program length is re-derived by decoding to the program's
own terminator rather than trusted, and a run prints what it wrote:

```text
[compute]   traced raw program=0x413dc6700 dwords=903 instructions=781 window=262144 path=... result=written
```

The first hash identifies the translated SPIR-V and the second identifies the exact raw RDNA2 stream.
Pass the `.bin` file to `shader_inspect`; use the adjacent `.spv` for SPIR-V disassembly or validation.
The dump directory is created automatically. `vs`, `ps`, and `cs` identify vertex, pixel, and compute stages.

Each instruction row includes its dword PC, encoded length, format/opcode, exact raw words, decoded
operands, and, for SOPP branches, the signed immediate and resolved target PC. The header also prints
the stage-agnostic `recompile_coverage` result. That coverage is intentionally compute-safe; a VCC
control-flow shape may remain listed there even when the vertex/fragment structurizer accepts it.
`--stage vertex|fragment|compute` additionally runs the complete stage translator, which exposes contextual
resource and structured-control-flow failures that per-instruction coverage cannot decide.

## `--cfg-regions`: the IR region tree against the structured detectors

```bash
./build-linux/shader_inspect ps_4f0c6ada077ed363b15bcf0a.bin --cfg-regions --stage fragment
cfg-regions stage=fragment category=agree-structured blocks=3 detector-ifs=1 tree-ifs=1 detector-loops=0 tree-loops=0
```

The shadow check of `docs/architecture/IR_CONTROL_FLOW_PLAN.md` steps 1 and 4
(`src/gpu/recompiler/ir/cfg/region_shadow.hpp`): the region tree's ifs and loops against
`detect_forward_ifs`, `detect_divergent_loops` and `detect_counted_loop`. Both sides get the same
stream and the same admission inputs (`safe_execz_branches`, `waterfall_branches`, and for fragment
the Wave64 mask tests), so a difference is a difference between the structurers, not between
stages. The category is `agree-structured`, `agree-linear` (no structured if), `agree-loops` (equal
divergent loops, and equal ifs around and inside them), `agree-counted` (equal counted loop; its
prelude and postlude are not compared), `agree-refused` (both refuse the program) or `disagree`,
which adds the first difference and the tree's refusal reason. Run it over a corpus with one call
per distinct program; it never recompiles.

## `--cfg-dispatch-blocks`: the CFG dispatcher's blocks against `build_guest_cfg`

```bash
./build-linux/shader_inspect cs_<key>.bin --inputs cs_<key>.inputs --cfg-dispatch-blocks
cfg-dispatch-blocks entry=0 verdict=equal blocks=31 cfg-blocks=31 services=4
cfg-dispatch-blocks-end regions=1
```

The step 5 census of `docs/architecture/IR_CONTROL_FLOW_PLAN.md`
(`src/gpu/recompiler/ir/cfg/dispatch_blocks.hpp`). It is a modifier: add it to a `--stage` or
`--inputs` recompile, which runs as usual, and after the recompile's own output it prints one line
per CFG dispatcher region the recompile built (a program can build several: barrier phases and
retries). `equal` means the dispatcher's block starts and successor lists equal the GuestCfg's
service split, so the dispatcher took them from the GuestCfg; `differ` adds the first difference,
and the dispatcher kept its own. `services` counts the GuestCfg blocks that end in a synchronized
service. The `cfg-dispatch-blocks-end` sentinel separates "no dispatcher region" from a run that
died before printing.

## `--cfg-services`: typed selected-service nodes, shadow only

```bash
./build-linux/shader_inspect cs_<key>.bin --inputs cs_<key>.inputs --cfg-services
```

The step 11 groundwork census observes the dispatcher's existing per-block service selections,
projects them onto service-split CFG block ends, and compares the resulting node walk with the
separate dispatch-group tail selections. `cfg-services` reports `equal` or `differ` per region
(pc, kind, group and order), plus blocks/groups reached, syntactic split candidates, selected
nodes/events, pending selections and auxiliary raw-mask sites. `cfg-services-kind` counts each
kind, including explicit zero observations. `cfg-services-end` reports equal/differ and
complete/partial region totals and separates no dispatcher region from a run that failed to print
its census.

The dispatcher still owns recognition, lifetime decisions and emission. A syntactic candidate can
be ordinary ALU rather than a selected service. A refusal before the end of case selection leaves
a partial region: only completed groups are compared; any selected pending tail is counted
separately. Early refusals before block discovery have no record. Auxiliary packet raw-mask
publication is reported separately from the 21 block-ending kinds. Nothing consumes the new data;
capture on/off must produce identical modules. The gtest over committed fixtures also exercises
independent missing/wrong/reordered event controls. See
`prosper/src/gpu/recompiler/ir/cfg/AGENTS.md` for the boundary.

`test_cfg_service_inspect` adds eleven project-owned witnesses for the kinds absent from the
recorded corpus. Their programs and GoogleTests live in `tests/gpu/recompiler/ir/`; this developer
adapter lives with the tools. Nine compute profiles and one native fragment profile use the normal
sidecar codecs. The owned-packet WQM witness has a fixed, versioned test profile with explicit
logical slots, masks and quad topology; its code must match exactly. It carries no live raster
packing authority. Table-less adapter calls report missing profile inputs, not missing opcodes.

```sh
cmake --build build-linux --target test_cfg_service_inspect test_ir_cfg_service_witnesses
build-linux/test_cfg_service_inspect --export-corpus <NEW_SOURCE>
python3 tools/shader_inspect/recompile_corpus.py harvest <NEW_CORPUS> --root <NEW_SOURCE>
build-linux/test_cfg_service_inspect <PROGRAM.bin> --inputs <PROGRAM.inputs> --cfg-services
python3 tools/shader_inspect/recompile_corpus.py compare <NEW_CORPUS> \
  --base <MAIN_ADAPTER> --candidate build-linux/test_cfg_service_inspect --out-dir <NEW_REPORT>
```

Build the same adapter source against each build's core. The gtests check instruction-effects-table
coverage, exact selected pc/kind/group against the independent dispatcher events, a missing actual
node control, and byte-identical modules with capture on/off. These are service-selection witnesses;
numeric and raster semantics have their separate tests.

## `--cfg-exec-values`: the static EXEC relations against the SPIR-V-id ones

```bash
./build-linux/shader_inspect cs_<key>.bin --inputs cs_<key>.inputs --cfg-exec-values
cfg-exec-values stronger site=within shape=reload:write>write count=2 example="pc=... reader=... owner=..."
cfg-exec-values-end programs=1 aliases=0 misses=0 within=40 within-equal=38 within-static-stronger=2 within-static-weaker=0 ...
```

The step 7a census of `docs/architecture/IR_CONTROL_FLOW_PLAN.md`
(`src/gpu/recompiler/ir/cfg/exec_value_census.hpp`). A modifier like `--cfg-dispatch-blocks`: every
`exec_within` answer and `exec_complement_in` read of the recompile is answered again from the
static relations of `exec_values.hpp` and counted as equal, static-stronger, static-weaker,
unmapped or cross-context. Each static-weaker comparison prints a `cfg-exec-values weaker` line
with both ids, the static values they were seen holding and the SPIR-V chain; a static-weaker line
is a defect of the static pass. `stronger` and `unmapped` lines give one example per proof shape or
unmapped side. The `cfg-exec-values-end` sentinel separates "nothing compared" from a run that
died before printing.

## `--cfg-word-facts`: the emitter's register marks against the one analysis

```bash
./build-linux/shader_inspect cs_<key>.bin --inputs cs_<key>.inputs --cfg-word-facts
cfg-word-facts case=contradicts site=fresh-mask pc=516 word=sources old=defined new=hard provisional=0 reason="write 104 v_cmp_gt_f32 s58 ... [514 513 ...]"
cfg-word-facts program route=dispatcher instructions=5012 blocks=241 facts-us=2310.4
cfg-word-facts-end programs=1 consulted=1 unseeded=0 misses=0 recompile-us=310022.1 fresh-mask-equal=61 ...
```

The step 8b census (`src/gpu/recompiler/ir/analysis/word_fact_census.hpp`). Each time the emitter
asks whether a VGPR word holds what hardware holds, `ir/analysis` answers too. `refines`: the new
answer is better, for a reason on the closed list in `ir/analysis/AGENTS.md`. `unexplained`: better
without one. `downgrade`: Arbitrary where the old model says Defined. `contradicts`: Hard where it
does not. `reason` then names where the fact went bad, with the pcs passed on the way back to it. `after=1` marks a question
asked once the instruction's own result was recorded; `provisional=1` an old answer that still
rests on a loop assumption. `unseeded` counts questions in a program whose
start state the census was not given; they are not compared, and there should be none. A `branch`
line is a branch condition the analysis does not call Defined, and `branch-defined`,
`branch-arbitrary` and `branch-hard` count all of them; a Hard one in an accepted program means the
other answers for it rest on a path hardware may not take. `--trace-words` shows the old model's side of the same program. A `write` line and
`write-<input>-<validity>` say the same of the words behind each store and atomic (`input`: `address`,
`data`, or `lanes` for EXEC). A `hard-read-proven` line is a VGPR read that would have refused the
program but for the facts (`ir/analysis/emission_facts.hpp`); the last line counts them.

## `--dispatch-form`: which form each dispatcher region took

```bash
./build-linux/shader_inspect cs_<key>.bin --inputs cs_<key>.inputs --dispatch-form
dispatch-form entry=0 form=structured groups=31 loops=2 ifs=9
dispatch-form-end regions=1 structured=1
```

A modifier for a `--stage` or `--inputs` recompile. A CFG dispatcher region becomes structured
control flow, or keeps the loop around a switch and says why: `synchronized` (the guest wave is not
one host subgroup), `subgroup-phase`, `exit-past-end`,
`dead-groups`, `nesting` with a detail, `trip-bound`, or
`requested` (`PROSPER_DISPATCH_SWITCH=1`, the comparison arm). The last line counts the regions by
reason (`src/gpu/recompiler/dispatcher/region_form.hpp`).

## `--missing-reads`: registers read as zero for want of a value

```
./build-linux/shader_inspect ps_<key>.bin --inputs ps_<key>.inputs --missing-reads
missing-reads reg=s30 pc=56 cause=launch-unknown launch=past-user-data
missing-reads-end stage=ps reads=1
```

One line for each register the replayed module reads as 0 because prosper holds no value for it, as
the `missing-register-read` alarm counts them. `launch=` is what the recorded launch registers put
in that SGPR. A refused program has no module, so it reports `reads=0`.

## `--readfirst`: how each v_readfirstlane_b32 got its value

```
./build-linux/shader_inspect cs_<key>.bin --inputs cs_<key>.inputs --readfirst
readfirst pc=36 s4=v2 route=wave
readfirst-end sites=1 wave=1 equal-lanes=0 waterfall=0 own-lane=0
```

A modifier for a `--stage` or `--inputs` recompile. `wave` is the first active lane's value. The
others are each lane's own: `equal-lanes` when the active lanes provably hold one value, `waterfall`
in an index waterfall that runs once per lane, and `own-lane` when neither holds and the result can
be wrong. `own-lane` is what the `readfirstlane-own-lane` alarm counts.

## `--float-mode`: the launch FLOAT_MODE and what it governs

```
./build-linux/shader_inspect ps_<key>.bin --inputs ps_<key>.inputs --float-mode
float-mode stage=fragment mode=0xc0 ieee=0 dx10-clamp=1 f32=41 f16=0 f64=0 minmax32=2 ...
```

Compiles nothing. `mode` is FLOAT_MODE (`unknown` in recordings that predate it), and the counts are
static instructions: float arithmetic per width, min/max, compares, `omod`, `clamp`, and
literals that are subnormal as F32.

## User SGPRs that a graphics program reads as values

```
inputs-user-data values=s0,s1,s2,s3 words=4 source=recorded-table
```

`--inputs` prints this line when a vertex or fragment program reads user SGPRs as values. The live
draw supplies them in one constant buffer of the table (`src/gpu/resources/graphics_user_data.hpp`).
`source=none` is a recording without that buffer, for example one made before it existed: the
replay compiles, and its module reads the words as 0. `--supply-user-data` then builds the buffer
from the launch registers of the recording (`source=recorded-registers`). A recorded count of zero
supplies nothing and prints `inputs-user-data-not-supplied`: a live vertex stage then uses the range
that its header declares, which a recording does not hold.

`--inputs` also prints one `inputs-resource` line per bound resource, with the instruction or the
register it is bound to. A load without a line had no resource in the live run. `--supply-live` adds
what a live run of this build would supply and an older recording lacks: a resource without bytes for
each register-offset table load that the recompiler can prove, and the user data address in `s0:s1`
of a merged-NGG wave.

## `--cfg-dispatch-facts`: the dispatcher's plan against the same analysis

```bash
./build-linux/shader_inspect cs_<key>.bin --inputs cs_<key>.inputs --cfg-dispatch-facts
cfg-dispatch-facts case=contradicts field=vector-word gap=mask-half pc=1872 entry=1828 word=v5 plan=defined analysis=hard effect=none resource=0 reason="write 301 s_and_b64 s20 ..."
cfg-dispatch-facts region pc=0 resumed=0 wave=64 blocks=76 status=compared equal=1203 facts-us=5310.0
cfg-dispatch-facts-end regions=1 compared=1 refused=0 equal=1203 cases=812
```

The step 9 shadow check (`src/gpu/recompiler/dispatcher/shadow/`). Each read of a value a dispatcher
block was entered with, and each per-pc proof of the plan, is answered by the plan and by
`ir/analysis`. `case` and `reason` read as for `--cfg-word-facts`; `field` is the part of the plan
(`dispatcher/AGENTS.md`); `gap` names a known hole of the analysis. `effect` says whether the reader
itself would be admitted or refused differently. `resumed=1` is a region that starts after a barrier
or a prefix. `untracked` regions are those the plan computes no word facts for.

## `--dispatch-validity=analysis`: compile with the analysis in place of the plan's marks

```bash
./build-linux/shader_inspect cs_<key>.bin --inputs cs_<key>.inputs --dispatch-validity=analysis
dispatch-validity source=plan status=ok reject="" regions=1 fallbacks=0 missing-reads=0 spirv_dwords=33492 solve-us=5729.3 analysis-us=0.0
dispatch-validity source=analysis status=ok reject="" regions=1 fallbacks=0 missing-reads=0 spirv_dwords=33475 solve-us=2441.4 analysis-us=511.7
dispatch-validity-end stage=cs same-verdict=1 same-module=0
```

Where `--cfg-dispatch-facts` compares facts, this compares results: the recorded compile runs twice,
once with each source of `DispatchValidity` (`dispatcher/AGENTS.md`). `solve-us` is the time in the
dispatcher's fact solvers over all attempts, and `analysis-us` the part of it spent in
`ir/analysis`. `fallbacks` counts regions the analysis had no graph for, which the plan answered
after all. `regions=0` means the program never reached the dispatcher.

## `--skippable-mimg`: which image instructions scalar branches can skip

```bash
./build-linux/shader_inspect ps_5007ae0000_b8e8f38ec3a5fc7f.bin --skippable-mimg
skippable-site pc=27 op=0x20 scalar-skippable=0
skippable-site pc=73 op=0x20 scalar-skippable=1
...
skippable-mimg-end instructions=256 sites=8 skippable=5
```

For each image instruction, the production answer of `program_may_skip_by_scalar_branch`
(`src/gpu/execute/skippable_instruction.hpp`), with out-of-line tail blocks appended as the live
table build does. That predicate gates binding a null image for a T# whose words are not a
descriptor (#4796), so this answers offline, from a refused-shader dump, whether a `[t8-dropped]`
site could ever take that route. It is how the #4801 review's question was measured: which of a
run's stale descriptor sites sit behind scalar branches and which behind mask branches.

## `--mimg-sites`: the MIMG census, for tools that must not carry their own decoder

```bash
./build-linux/shader_inspect exec_ps_7f123400.bin --mimg-sites
mimg-site pc=0042 op=0x20 dim=5
mimg-site pc=0061 op=0x00 dim=1
mimg-sites-end dwords=903 consumed=903 instructions=781 sites=2 endpgm=1
```

One line per image instruction — its dword PC, its 8-bit opcode with the split MSB already
reassembled, and its `DIM` — and nothing else: no coverage, no stage recompile, no resource-table
reasoning. The default listing is untouched; this replaces it, and combining it with `--stage` is a
usage error so the exit code stays unambiguous.

**Why it exists.** `tools/shader_conformance/scan.py` needs to know where the image instructions are
in a raw dump, and to do that it needs real instruction lengths — otherwise an operand or a trailing
literal dword whose top six bits alias the MIMG encoding reads as an instruction. It used to carry
its own Python port of `rdna2_decode_one`'s format and length dispatch for exactly that (#3040). The
port was correct, and that was never the problem: a copy of a decoding rule is the one nobody
updates when the decoder learns a new literal-forcing opcode or a wider NSA field, and it fails by
silently returning a plausible instruction stream. This flag deletes the copy (#3184).

`mimg-sites-end` is a **completion sentinel, not decoration**. A consumer must be able to tell "this
shader contains no image instruction" — the answer that certifies a clean conformance scan — from
"this process printed nothing because it died", and those two must never look alike. `scan.py`
refuses any census that arrives without it, and cross-checks its `sites=` count against the number
of `mimg-site` lines it parsed — so a line the consumer's parser stops matching is loud rather than
a quietly smaller census.

Exit is `0` whenever the file was read and walked; `2` for usage or I/O errors, including an empty
input or one that is not a whole number of dwords. A stream that stops short of `s_endpgm` is
reported as `endpgm=0` rather than as a failure — a census over a truncated dump is still an exact
census of what could be decoded.

## `--wave-reasons`: which shaders need the guest Wave64, and why

On the measured Windows/RTX4090 host, fragment subgroups are `32..32`. A source requiring Wave64
needs a correct lowering or is refused with a diagnostics alarm; host limits must be measured.

```sh
shader_inspect <raw-rdna2.bin> --wave-reasons
wave-reasons required-subgroup-size=64 reasons=0x2 names=wave-any reason-set-admissible=1 \
    internal-gds=0 subgroup-features=0x1 wave-width-independent=1
wave-reasons gate-undecided=fragment-policy,rewrite-certificate,pass-input-authority,host-subgroup-size-control,host-subgroup-features ...
wave-reasons-end file=... input=rdna2 dwords=12 recompiled=1 table_dependent=0 endpgm=1
```

### `reason-set-admissible` is NOT `admitted`, and the difference is most of the answer

This is a legacy source-classifier field, not the current renderer's rewrite certificate.
Live frontends explicitly request title-independent `ProvenVotes`; replay defaults to `Strict`.
The transformation must prove every vote safe, including helper values and execution/effect
obligations. Buffer predicates additionally need immutable pass inputs and an enabled deterministic
read contract. This tool evaluates none of those run-time authority conditions.

### `wave-width-independent` is a source property, not permission to rewrite

Whether the module answers the same over two 32-lane groups as over one 64-lane wave, decided per
module by `fragment_spirv_wave_width_independent` (`src/gpu/recompiler/rdna2_to_spirv.hpp`).
It is retained for source investigation and explicit diagnostic paths. Output independence alone
does not prove a collective can be deleted: derivatives, termination and memory ordering matter.

The reason set alone cannot answer this and neither can value reachability, which is the mistake
this field replaced: a vote used only as a branch condition never flows into a store, yet it
decides which store runs. Over 49 real fragment modules from four titles, value reachability
cleared 49 while control dependence cleared 1; the shipped predicate clears 38. Both
falsifications are in `RECOMPILER_REMAINING.md`'s *Ruled out* table.

`wave_width_independent.py` answers the same question over a directory of `.spv` dumps, and the
two implementations are cross-checked against each other on that corpus.

Module properties (`internal-gds`, `subgroup-features`) are reported separately from the
undecided run-time contracts. `capture_wave_census.py --title` attaches provenance only, not
admission authority. Actual admitted/refused counts come from live logs (`skip_survey.py`).

A module that needs no particular width reports `size=0 reasons=absent reason-set-admissible=0`.
`reasons=0x0` is never printed: a module either carries the marker or does not, and `absent` is
not none. A module that fails to recompile prints **no census row at all** -- only the sentinel,
with `recompiled=0`.

A SPIR-V input reports `recompiled=n/a` (nothing was recompiled -- the module was read) plus
`spirv-walk=ok|truncated`. That last field exists because a corrupt module reports `size=0
reasons=absent`, byte-identical to a genuine wave-free shader, so without it an unreadable dump
lands in the population that says #3464 does not affect it.

`wave_reason_census.py` tallies the mode over a directory and prints the reason-set histogram
plus the names of the dropped shaders. It exists because the *runtime* skip log answers this
only for whatever a route happened to reach, once per distinct shader, at whatever scene depth
the run stopped: two runtime counts taken that way, 43 and 86, differed by run length alone and
read as a regression until they were matched by frame.

`route_candidates.py census.csv` reads that census's `--csv` output and sorts the wide-wave shaders'
reason sets by which of ADR 0028's route-2 rewrites (uniform readlane, compaction ballot, uniform
vote) they could apply to; `scalar-reduce` (a WaveAny result reaching a scalar consumer) is covered
when a `wave-any` is present. It is an upper bound that admits nothing: a reason bit says the
operation is present, not that its operand is uniform, so each rewrite still needs its own proof.

### Measured limit: over a raw dump this mode is mostly blind, and says so

Run against a 3,453-shader dump of GTA V's pixel-shader database (2026-09-08):

```
files=3453  errors=0  unrecompiled(no resource table)=3430  analysed=23
```

**99.3% contributed no reason data.** A real pixel shader samples a texture, and the section
below explains why a table-less tool can never lower one. The 23 that were analysed are the
shaders that happen not to touch memory, which is not a random sample of anything -- a
texture-sampling lighting shader is exactly the kind that is missing.

This is reported rather than hidden: an unrecompilable shader is counted in its own column and
is **never** tallied as `requires nothing`, and the tally prints the caveat both above and below
its numbers. A census that silently equated "could not be analysed" with "needs no wide wave"
would have reported that GTA V has essentially no Wave64 problem, which is the opposite of the
truth.

### The way out: read the module gpu_replay compiled

`--wave-reasons` accepts **either** a raw RDNA2 stream **or** a SPIR-V module, detected by the
SPIR-V magic rather than by a flag or a file extension -- the magic is the format's own
self-identification, so a renamed or mislabelled file cannot be read as the wrong kind.

`gpu_replay` has the real resource table, and `--dump-shader DRAW:fs PATH` already writes the
recompiled module. So the census over memory-using shaders is a two-step pipeline with no new
analysis in it:

```sh
gpu_replay --dump-shader 18:fs fs.spv <capture>.prgcap   # real descriptors, real compile
shader_inspect fs.spv --wave-reasons                     # reads the module's own markers
```

The reasons then come from a real-table compile while this tool remains the single place that
formats them. A SPIR-V input reports `input=spirv` in the sentinel and leaves `table_dependent`
and `endpgm` at zero -- those describe an RDNA2 walk that did not happen.


## `--raw-wide-proof`: why a wide scalar load needs backing (#4422)

```
shader_inspect <raw-rdna2.bin> --raw-wide-proof [--wave64]
```

Prints one `raw-wide-load` row per `s_load_dwordx4/x8` with the three code-side proofs that
decide whether its loaded words may be used as numeric data:

- `needs-backing` — the load has a numeric reader, or it has a register SOFFSET in a program
  that may write guest memory, so it needs a current-byte backing snapshot.
- `entry-proven` — the entry-pointer and lifetime proof, evaluated on the same load with
  SOFFSET nulled, which is how the register proof evaluates it.
- `register-proven` — the register SOFFSET's reaching scalar definition is authenticated
  against the full stream.

A row with `needs-backing=1` also says **what** made the classifier call the load numeric
(#4499), as two `pc:kind` pairs appended after the nine fields above:

- `backing-blocker` — the first instruction that stopped the cheap walk asking "may the loaded
  words be replaced by a descriptor placeholder":
  - `data-read`: an ordinary scalar read of a word that walk still considers loaded;
  - `unknown-or-indirect-control`, `unmodelled-control`: the walk could not follow the program;
  - `destination-above-s105`: the load writes into VCC or above (reported at the load).
- `numeric-blocker` — the first instruction that stopped the walk asking "is there a numeric
  reader, or a path that cannot be followed":
  - `numeric-reader`: a non-scalar instruction reads a value derived from the load;
  - `derived-value-leaves-scalar-data`: a derived value reaches EXEC, a SETREG or a non-SGPR
    destination;
  - `derived-value-enters-m0`, `derived-value-enters-exec`: a derived word is moved into M0 or
    EXEC, which later instructions read without naming them (#4547, #4574);
  - `destination-above-s105`: the load itself writes VCC, M0 or EXEC (reported at the load);
  - `scc-branch-on-derived-value`, `exec-branch-on-dependent-exec`: control flow depends on it;
  - `load-re-executed`: control returned to the load and it could not be shown to read the same
    bytes again (reported at the load);
  - `register-offset-with-guest-memory-write`: no reader was found, but the load has a register
    offset in a program that may write guest memory (reported at the load);
  - `implicit-vcc-reader`: a select, carry-in or vccz/vccnz branch consumes VCC while it holds a
    derived word and is not known to be a fresh mask;
  - `unknown-instruction`, `unmodelled-control-or-relative-sgpr`, `unmodelled-control`,
    `branch-target-out-of-range`, `branch-target-mid-instruction`, `walk-budget`: the walk could
    not follow the program.

```
raw-wide-load pc=1 op=0x2 sbase=s28 soffset-kind=1 soffset=20 imm=0x0 needs-backing=1 entry-proven=0 register-proven=0 backing-blocker=7:data-read numeric-blocker=1:load-re-executed
```

Two flags may follow, each printed only when it holds:

- `owned-snapshot=1`: the draw or dispatch snapshots the loaded words at the load, because the
  program reuses the pointer pair later. The words are real data without any other proof.
- `needs-owned-waves=1`: no proof covers the load and the program has a `v_readfirstlane`, so its
  draws go to the owned-wave path, which refuses some draw states (#4580).

Read the two pcs in the listing before changing a proof: the same `needs-backing=1` has stood
for an over-wide operand (#4429), a compare whose mask width the walk cannot know, and a
descriptor load inside a loop (#4519) — three different repairs.

**`--wave64`** answers the second of those. By default the walks assume a compare into a register
pair may write only the low word, which is what happens at 32 lanes, so the high word of a pair
the shader recycles as a mask is taken to still hold what was loaded. At 64 lanes it writes both.
With the flag, `needs-backing` and the two blockers are the answer for a program known to run 64
lanes wide, and the sentinel line ends in `wave64=1`. The dump does not record the width: for a
fragment program it is the draw's `SPI_PS_IN_CONTROL.PS_W32_EN`, and the live path applies the
64-lane answer only to the question of whether a draw needs the owned-wave path (#4555). A load
that is flagged without the flag and clear with it is one of those. `entry-proven` and
`register-proven` do not take a width.

A `raw-wide-proof-end` line terminates the output. Unlike `--stage`, these proofs read code
only, so a raw dump answers them exactly. A row with `needs-backing=1 entry-proven=0` is a
load the recompiler is expected to refuse with `[smem-reject] reason=raw-wide-data-requires-backing`
unless another admission route applies (the tool has no resource table to evaluate those).

## `--stage` cannot prove a shader is unsupported (#1571)

**A table-less stage rejection is NOT evidence of a shader defect.** A raw dump carries instructions
but no descriptors, so the tool cannot recover the live `ShaderResourceTable`. By default the
recompiler then refuses — by design — to lower anything that resolves a
V#/T#/S# through that table: `MIMG`, `MUBUF` and `MTBUF` in every stage, and additionally `SMEM` in the
**vertex and fragment** stages, which gate scalar memory on `allow_smem = (rt != nullptr)`. Compute
passes `allow_smem = true`, so constant-buffer loads are fine there — but compute image and buffer ops
still need the table.

The gates live in `emit_alu` in `src/gpu/recompiler/rdna2_to_spirv.cpp` (MIMG rejects on `!allow_smem || !rt`,
SMEM on `!allow_smem`); the per-stage `allow_smem` values are set by `recompile_fragment_impl` and
`recompile_vertex_impl` (`rt != nullptr`) versus `recompile_compute` (`true`). Those functions are named
rather than cited by line because line numbers drift — grep the names.

When such an instruction is present the tool now reports:

```text
stage-recompile stage=fragment status=undetermined-no-resource-table spirv_dwords=0 table_dependent=17
stage-recompile NOTE: TOOL LIMITATION, NOT A SHADER DEFECT. ...
```

Treat `undetermined-no-resource-table` as "no verdict", never as a missing opcode. This mattered: on a
corpus of 114 shaders that had provably recompiled and rendered live, the pre-fix tool called **109 of
them `rejected`** — 33/35 compute, 27/29 fragment, 49/50 vertex. Agents acted on those false leads.

**And a reject that IS reported here can still name a different PC than the live one.** The missing
table is not only a missing descriptor set: with no launch state there are no seeded scalar inputs
either, so the Wave64 MUST dataflow starts with an empty `scalar_words` and `scalar_scc = false`, and
every proof that depends on a user-data SGPR fails offline that would hold live. Worked example
(#2790): Sonic Frontiers' `0x2005a0ca00` writes the same VCC pair twice, at pc64 (`886afd6b`) and
pc76 (`886a6bfd`) — **12 dwords / 9 instructions apart** in the same program (`pc` is a dword offset:
`rdna2_walk` does `i.pc = pc; pc += i.len_dwords`). It rejects **live at pc76** and **offline at
pc64**, because offline the *first* of the two already lacks its scalar sources. The offline PC was a
real reject of a real defect, and it was still the wrong PC to reason from: the two sites carry
different words and have different causes. Use the offline run to iterate quickly once you know the shape, and
take the PC itself from the live `[compute] skip unsupported program …` line.

**You can now supply the launch shape, and for any Wave64 MUST question you should.** Three
environment variables seed the `ComputeShaderConfig` the tool otherwise leaves empty:

```bash
PROSPER_SHADER_INSPECT_USER_SGPRS=14 \
PROSPER_SHADER_INSPECT_TGID=xy \
PROSPER_SHADER_INSPECT_LOCAL=16x3x1 \
PROSPER_DBG=1 ./build/shader_inspect exec_cs_2005717e00.bin --stage compute
```

`_USER_SGPRS=N` gives the launch `N` user SGPRs (`s0..sN-1`), `_TGID` enables the workgroup-id
registers that follow them (any subset of `xyz`), and `_LOCAL=XxYxZ` sets the workgroup dimensions —
the census line `local=16x3` is where those come from. Without them every SGPR the guest reads as
launch input is absent from the initial `RegState`, so `scalar_words` starts empty and an ordinary
`s_add_i32 vcc_lo, s14, 1` has a non-scalar source. Worked example (#2790): Sonic Frontiers'
`0x2005717e00` declines offline at **pc96** with a default config and at **pc481** — the live PC, 385
dwords later, and a completely different instruction — once `_USER_SGPRS=14 _TGID=xy` is supplied.
The first is a phantom the instrument manufactured. Bracket the value if you do not know it: the
right one is the smallest that makes the offline PC agree with the live `[compute] skip …` line.

**For a table-accurate verdict, use `gpu_replay`**, which has the real descriptors from a capture:

```bash
gpu_replay <capture>.prgcap --inspect-only                     # per-draw realize/fail status
gpu_replay <capture>.prgcap --dump-failed-shader FAILURE:STAGE out.bin   # a genuinely failed stage
```

`--stage vertex|fragment --synthetic-table` is an explicit offline compile probe. It fabricates
descriptors at consuming instruction PCs and immediate descriptor-load offsets to expose later
control-flow or ALU refusals. These descriptors can have the wrong class or shape; a successful
compile cannot establish live descriptor resolution, shader admission, or valid SPIR-V.

```bash
./build-linux/shader_inspect shader.bin --stage fragment --synthetic-table --spirv-out shader.spv
spirv-val --target-env vulkan1.1 shader.spv
```

The probe reports `status=ok-synthetic-table` or `status=rejected-synthetic-table`. `--spirv-out`
requires this mode and writes a module only after a successful compile; output errors exit `2`.
Check the exit code before using an existing output file: a refusal leaves it untouched.

Exit codes: `0` recompiled, `1` genuine defect (truncated stream, or a rejection attributable to the
shader), `2` usage/IO error, `3` undetermined because no resource table could be supplied. `3` is
deliberately non-zero — a table-less run is never reported as a pass. Synthetic probes exit `4`
when compilation succeeds and `5` when the translator refuses, keeping both results distinct from
a table-accurate verdict.

A refused compute, vertex/NGG or pixel program has a `<stem>.inputs` sidecar beside its `.bin`
(#4808, #4877). Compute schema 4 retains its producing config/table plus raw dispatch initiator,
packed FULL/PARTIAL thread registers and original direct dimensions with independent knownness.
Legacy compute schema 1 has no raw launch-state authority. Graphics schema 2
retains the actual compiler selector, exact source/chain spans, ABI/config/float arguments,
semantic-choice reads, trip settings, table presence/metadata and bounded owned buffer bytes.
Physical producing register availability is separate diagnostic evidence; absent unrelated draw
state does not invalidate compiler replay. Replay the producing decision instead of guessing:

```bash
./build-linux/shader_inspect refused_shaders_*/ps_<addr>_<hash>.bin \
    --inputs refused_shaders_*/ps_<addr>_<hash>.inputs
```

It prints `inputs-live`, `inputs-replay` (on the recorded inputs) and `inputs-tableless` (with the recorded graphics config but no resource/input mapping, or the historical
default compute config), then `inputs-verdict match|differs|incomplete`, exiting `0`, `6`
or `7`. `incomplete` means the compiler asked for something the sidecar does not hold,
or the live/replayed terminal refusal was not recorded. A precompile draw refusal retains an
unavailable selector and is INCOMPLETE. Exact-source mismatches also fail closed. A recording ends
where the live compile stopped, so a build that gets further reads settings it never reached: such a
record is replayed by setting name instead, and prints `inputs-assumed settings=recorded-by-name`.
A record holding two values for one setting stays INCOMPLETE. A genuinely absent table is a recorded argument, not missing authority.
Compute schemas 1/4 still need the same compiler-choice environment and trip settings as the run;
graphics schema 2 replays its recorded reads. Older bare dumps remain readable without a sidecar. An empty unrecorded reason never proves a
match. The counter belongs to the stage and code hash, so relocating a program or reusing a shader
address cannot move observations to another program. It distinguishes all recorded config and
resource metadata; buffer contents and host pointer values deliberately remain outside this
bounded descriptor-level counter. Repeats use owner-local counting; saturation stops input hashing.
When a shader contains the fully proven bounded scalar `s_setpc_b64` jump-table idiom, the header also
prints its constant-buffer selector, adjustment/clamp, complete target list, merge PC, and owning span.

`inputs-launch` lists the VGPRs the wave starts with, as `src/gpu/recompiler/rdna2_launch_vgprs`
derives them from the recorded launch registers (pixel `SPI_PS_INPUT_ENA`/`ADDR`, compute
`TIDIG_COMP_CNT`), so the inspector and the recompiler cannot disagree about the contract:

```
inputs-launch stage=ps ps_input_ena=0x1002 ps_input_addr=0x1002 interpolation_geometry=0 front_face=unavailable vgprs=v0:persp_center.0/unsupplied,v1:persp_center.1/unsupplied,v2:front_face.0/unsupplied
inputs-launch stage=cs tidig_comp_cnt=1 vgprs=v0:thread_id.x/supplied,v1:thread_id.y/supplied
```

`supplied` words are bound before emission; `unsupplied` ones are loaded by hardware but have no
value in this backend, and `reserved` ones are ADDR-only slots hardware leaves untouched.
`partial` identifies ANCILLARY when the program reads a bit the shell does not bind. Layer (bits
16..26) is always bound; the sample number (bits 8..11) is bound, as 0, for a draw whose raster state
has one sample per pixel -- `samples=1` on the same line, `unproved` otherwise (#5160, #5518). A
`fabricated-fresh-mask-source` refusal that traces back to an `unsupplied` word is the backend
lacking an input, not the guest reading garbage. Read `front_face=` before believing one: a
fragment compile-case sidecar older than schema 7 (#5072) cannot record the `SPI_BARYC_CNTL`
encoding, so its replay always reports FRONT_FACE `unavailable` even where the live draw had it
(#5146).

The input is bounded to 16 MiB and decoding stops at the first `s_endpgm` or unknown instruction.
Raw and SPIR-V dumps contain title-derived code, are local-only, and must not be committed.

### Where a register stopped being defined: `--trace-words`

Added to a `--stage` or `--inputs` recompile, it prints one stderr line per VGPR write: what is known
about each source, about the word being replaced, and about the result.

```
word pc=42 exec=%5 src v6=defined old v8=missing-everywhere -> v8=missing-outside-%5
```

A state is `defined`, `loop` (defined once a loop's proof holds), or `missing-`/`arbitrary-` with the
EXEC value outside which it is so. Start at the register a `fabricated-fresh-mask-source` or
`hard-placeholder-read` refusal names and read backwards to the write that first lost it. Every
recompile attempt prints its own lines.

SGPRs and SCC have lines of their own. A word can also be `mask` (one bit per lane, with no number to
read) or `absent`, and a `join` line names an SGPR that is known less well where two paths meet:

```
word pc=207 scalar src s107=loop src s10=defined -> s106=missing s107=loop
word join s107=loop -> s107=missing
```

Start there for a refusal whose root is an SGPR (`placeholder-roots=[origin=lost-definition word=s107`).

### Why the analysis does not know a register: `--why-word PC:vN|PC:sN`

Added to a `--stage` or `--inputs` recompile (repeatable), it asks the dispatcher's word analysis about one
register just before the instruction at `PC`. An answer other than `defined` names the word that was
lost first and the instructions it came through:

```
why-word pc=2541 word=v6 validity=defined
```

In a program with loops that answer can go round in circles: each register is lost because another
one is. `--why-lost` lists the registers in the order the solver gave them up. It starts from the best facts,
so **the first lines are the causes** and the rest follow from them:

```
why-lost 4/589 entry-pc=477 word=v47
```

`v47` is not known at the block that begins at `pc=477`, though it was at the end of a block before it (or
in an earlier round). At most 200 lines are printed; the second number is how many there are.

The analysis decides block entries; `--trace-words` shows what the emitter tracks inside a block. A
compute program gets an answer when it reaches the dispatcher, a pixel program when it reaches the
arbitrary-placeholder retry. A line's `written-pc=` is the first write that leaves the register unknown.

## Corpus gate: which real game shaders a recompiler change flips (#5146)

Run this before merging a recompiler change. It replays every refused program that live runs on
this machine have dumped (all titles, compute, fragment and vertex) through two `shader_inspect`
builds and lists the programs whose verdict or SPIR-V changed. A guard that refuses genuine
shaders shows up here as `newly-refused` or `refused-earlier` groups, before it merges.

```bash
# Once, and again whenever new runs have dumped refused shaders. It only reads the sources, and
# skips ctest's own dumps inside CMake build trees.
python3 recompile_corpus.py harvest ~/shader-corpus --root ~ --exclude ~/prosper-testdata

# Build only the shader_inspect target for each side, then:
python3 recompile_corpus.py compare ~/shader-corpus \
    --base <main-build>/shader_inspect --candidate <pr-build>/shader_inspect \
    --out-dir ~/shader-corpus-results/<pr>
```

`harvest` copies each `refused_shaders_*/<cs|ps|vs|vsmain>_*.bin` and its `.inputs` sidecar into
`~/shader-corpus/<stage>/`, deduplicated by the content of both files. `manifest.json` beside them
records each copy's source paths, dump dates, live reject text, sidecar schema and title id. The
title comes from the dump's path, then from the run's own files (`<id>-app0` in `run.log`,
frame-grab names and similar), then from the same code appearing in a titled dump. The corpus is
game content: keep it out of the repository.

`compare` exits 1 when anything changed and 2 when it could not run. It prints the corpus size,
then each change class, then the groups ranked by how many titles they touch:

- **`newly-refused` / `newly-accepted`**: the verdict flipped. A group is the refusing build's
  reject kind plus `mode=`/`reason=`, and the ISA mnemonic of the refused instruction. Counts are
  distinct programs, so a title that was run fifty times does not outweigh one run of another.
- **`refused-earlier` / `refused-later`**: both builds refuse, at a different PC. On input-free
  answers this is often the only sign of a new guard (see below).
- **`output-changed`**: both accept, with different SPIR-V. `accepted by both, SPIR-V: N not
  compared` counts pairs where a build wrote no module. That is not a change.

How each program is answered:

- **With its live inputs** (`--inputs`), when both builds can read the sidecar. This is the
  answer that counts. A build only reads the sidecar schemas it knows: graphics schema 3 dates from
  #4917, compute schema 4 from #4936, and builds older than those report `unreadable`.
  A pixel record made before #5072 that enables FRONT_FACE lost its encoding and is `incomplete` on
  its own. The runner passes `--assume-front-face` when the build has it: both builds then replay
  the record as signed-float, and the answer carries `assumed` (#5159). That is a valid comparison
  of two compilers, not evidence of what the live draw compiled. `--assume-single-sample` does the same
  for a record that loads ANCILLARY without its draw's sample count (#5518), and `--assume-barycentrics`
  for a pixel record whose device offered no BaryCoordKHR (#5519). The runner does not pass
  `--assume-float-mode`, which gives a graphics record from before #5315 the launch FLOAT_MODE 0xC0.
  Without it such a record is refused at the first OMOD or CEIL/FLOOR, which no live draw is.
- **Otherwise without inputs**: `--stage compute`, or the `--synthetic-table` probe for vertex and
  fragment. Every build can do this, but with no descriptor table both builds usually stop at the
  first image, buffer or scalar load. A later guard is then visible only as `refused-earlier`.
  Measured on Kena: 26 programs were refused live by `73413cb44` and not by `0a53e2a1f`. In the
  input-free comparison, 6 flipped verdict, 10 more showed as `refused-earlier`, and 10 showed no
  change.

So a comparison between two current builds is decided almost entirely by replay. A retrospective
against a build older than #4917/#4936 is mostly input-free. The report's first lines say which
mode decided how many programs.

SPIR-V is hashed for the vertex/fragment synthetic probe on every build, and for `--inputs` replays
on builds whose `--inputs` accepts `--spirv-out` (this change). Each step can also run alone:
`survey <corpus> --inspect <bin> --out X.json` answers every program with one build and prints what
that build still refuses, ranked by cause. Programs whose recording stops at the first `s_endpgm`
while a branch goes past it are counted apart: their refusal is a recording artefact (#5171).
`flips <corpus> A.json B.json` compares two such files. Use these to add a third build without
re-running the first two.
