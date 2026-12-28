# GPU replay

**Getting a capture:** either the env-driven `PROSPER_GPU_CAPTURE`/timeline flows below, or — the fastest
for a graphical bug or FPS drop you can *see* — press **F9** while a title runs in `prosper-app` to grab
the current frame into a replayable `.prgbundle` + screenshot (`PROSPER_CAPTURE_DIR`, default cwd; it seeds
the renderer-owned RTTs the frame samples, so deferred titles replay for real). Both files are named
`frame_grab_<titleId>_<YYYYMMDD>-<HHMMSS>-<mmm>[-<N>]`, sharing one stem claimed when F9 was pressed —
same stem means same capture, different stem means different capture — and the app logs each real path
once that file exists. Replay it with `--bundle <file>`; see `tools/AGENTS.md` (interactive frame grab).
A zero-byte `.prgbundle` is a grab that was interrupted, and `--bundle` rejects it saying exactly that.

## Windows

`gpu_replay` builds and runs on native Windows since #2331. It was Linux-only because MinGW's UCRT
headers have no `setenv`/`unsetenv` — a two-line shim, not a porting problem — and because the target
sat inside the CMake `if(UNIX)` block. The F9 / `PROSPER_GRAB_BUNDLE_*` capture half already worked
there, so a Windows investigation could produce a several-hundred-MiB `.prgbundle` and then have no
way to open it.

**Pass Windows-style paths and set `MSYS2_ARG_CONV_EXCL='*'` under Git Bash / MSYS.** Otherwise the
shell rewrites the arguments and the tool prints its usage block, which reads as a bad flag rather
than a mangled path:

```bash
MSYS2_ARG_CONV_EXCL='*' ./build/gpu_replay.exe \
  --bundle C:/path/to/frame_grab.prgbundle C:/path/to/out.bmp
```

The trailing output path is required even when you only want the inspection lines.

`gpu_replay` inspects, validates, graphs, and renders a local `.prgcap` without booting the guest.
Capsules contain title-derived shaders, resource bytes, addresses, ordered DMA endpoints, optional rendered RTT
pixels, and optional exact persistent Vulkan depth/stencil checkpoint planes.
They are gitignored local artifacts and must never be committed or shared as project fixtures.

Capture v68 appends exact-PC nested parent/child byte obligations after the unchanged official
v67 launch flags/raw RSRC1 evidence and v66 producing float-transport profile tails.
Producing launch context, profile and ownership remain separate inputs.
Materialization re-derives the complete original one-hop, width and no-writer proof, requires both
actually observed owned spans, and checks the saved parent pointer selects the saved child.
Stored modules pass the same check as raw recompilation. Older unmarked numeric nested captures
remain readable but cannot supply new runtime ownership. Live producer status, physical allocation
origins and native footprint certificates are not serialized or accepted from capture metadata.
Project-owned fixtures can be exported with
`test_graphics_raw_wide_upload --emit-nested-replay-fixtures <NEW_DIRECTORY>`; both raw stage substitutions must be checked together,
followed by ordinary strict SPIR-V validation and the same numeric pixel oracle as stored replay.

For a long scripted route, first set `PROSPER_CAPTURE_SCREENSHOT_AT_FRAME=N` to read back the Nth
successfully presented host frame without paying the cost of a command capture. The one-shot writes
`scheduled_frame_N.bmp` under `PROSPER_CAPTURE_DIR`; set `PROSPER_CAPTURE_SCREENSHOT=/path/out.bmp`
to choose an exact path. Use that visual checkpoint to select the nearby
`PROSPER_CAPTURE_BUNDLE_AT_PRESENT` value on the next run, then replay the resulting bundle normally.
The app logs both the guest-present count saved when it arms the screenshot and the count observed after
the readback finishes. Use the armed count, not the host frame number or later written count: swapchain
presents and guest VideoOut flips are separate clocks, and the guest can advance during readback.

For a title too slow for a frame number to mean anything, `PROSPER_CAPTURE_SCREENSHOT_EVERY_MS=N`
writes `screenshot_<elapsed>ms.bmp` under `PROSPER_CAPTURE_DIR` once per N milliseconds.

When the guest emits a deterministic phase line, a single run can bypass that calibration round trip:
set `PROSPER_CAPTURE_BUNDLE_AFTER_GUEST_LOG='exact complete line'` with
`PROSPER_CAPTURE_BUNDLE=/path/frame.prgbundle`. The exact, bounded, one-shot line match skips one completed
present and then records the following whole frame using the same persistent RTT/DS seeds as F9. The gate
does not accept substrings; CR, LF, and CRLF differ only as line terminators. Fragmented guest stdout via
`printf`, `puts`, `putchar`, `fputs`, `fwrite`, or fd writes is observed, and the match diagnostic names the
contributing adapter(s). Non-stdout output is ignored. Keep persistent targets enabled.

A marker that is only a *prefix* of the real line therefore never fires, and that is the common way to
lose a long route (#1684). Since that fix the process reports an armed-but-unfired gate on stderr **at
exit**: it names the marker, how many completed guest-stdout lines were compared, and the observed line
sharing the longest prefix with the marker, with non-printable bytes escaped so an invisible difference
is visible. Re-run with that quoted line verbatim. `no completed line reached the observer` is the other
outcome and means something different — the route never reached guest stdout, so the marker was never
tested. The same report covers an unreached `PROSPER_CAPTURE_BUNDLE_AT_PRESENT` (it states the present
count the run reached), an unobserved `PROSPER_CAPTURE_BUNDLE_TRIGGER_FILE`, a gate configured without
`PROSPER_CAPTURE_BUNDLE`, and a conflicting multi-gate configuration.

`PROSPER_CAPTURE_BUNDLE` **set on its own arms nothing** — it names only a destination — and since
#2565 that too is reported at exit rather than leaving a missing file as the whole story.

The capture tunables parse strictly, and a rejected value is never substituted in silence (#2565).
The entire value must be a number, with nothing around it: `PROSPER_CAPTURE_MAX_SUBMITS=40 ` (trailing
space) and `=4O` (letter O) are rejections, not forties.

* **`PROSPER_CAPTURE_MAX_SUBMITS`** is the one that **refuses**: a bad value ends the process at load
  with exit status 3 and a `[grab]` explanation. It cannot fall back, because its fallback is
  *uncapped* — the inverse of the request, on exactly the run the cap exists for. Leave the variable
  unset for an uncapped capture; `0` is refused because it would mean both things at once.
* **`PROSPER_CAPTURE_BUNDLE_MAX_MB`** (64..3072) and **`PROSPER_CAPTURE_FRAMES`** (1..240) keep their
  existing fallbacks and now print one `[grab]` line naming the variable, the rejected value with
  invisible bytes escaped, and the value actually in force. Reading "the budget default is in force"
  is how you learn that a raise you made after an aborted capture was discarded.

When neither a fixed present nor guest stdout is phase-stable, set
`PROSPER_CAPTURE_BUNDLE_TRIGGER_FILE=/path/capture.ready` with
`PROSPER_CAPTURE_BUNDLE=/path/frame.prgbundle`. Keep the trigger path absent at startup, watch
lightweight screenshots, then create a regular file there only after one proves the desired phase. The
next present observes that durable witness and arms the same complete-frame capture as F9. The trigger
file remains in place and can arm only once per process. Do not combine it with
`PROSPER_CAPTURE_BUNDLE_AT_PRESENT` or `PROSPER_CAPTURE_BUNDLE_AFTER_GUEST_LOG`: automatic gates are
mutually exclusive and all configured gates fail closed on a conflict. Treat the arm as valid only when
the log names the trigger and target, and treat the capture as complete only after
`[grab] frame-bundle written` and a nonzero bundle.

Normal capture preflights merged resource ranges and rejects plans above 512 MiB before allocating.
`PROSPER_GPU_CAPTURE_MAX_MB=1..3072` overrides that bound. If descriptor metadata is the evidence you
need, `PROSPER_GPU_CAPTURE_METADATA_ONLY=1` writes a thin capsule with shaders, operations, pipeline
state, and resource descriptors but no guest resource or RTT bytes. Thin capsules support
`--inspect-only`, `--validate`, and `--graph`; rendering exits with a concrete error.
These terminal reports normalize retained metadata and owned bytes without granting raw-stage or
logical-wave execution admission. `--validate` checks stored SPIR-V descriptor interfaces; it does
not certify executable raw provenance, and pending stages without stored modules are unavailable.
Combining a report with raw recompilation, overrides, predecessor replay or exports keeps strict
materialization and its existing refusal checks. `--graph-json` writes the same dependency report.
Inspection reports each descriptor's declared size, capture-planned footprint, and captured byte
count separately, so a thin capsule can still expose a pathological range. Capture v28+ retains the exact
planned span and reports the resolved `row-pitch` for linear sampled images; older captures derive the
guest pitch while retaining their historical tight byte span.

**A draw buffer with nothing mapped behind it is a placeholder, not a capture gap (#3807, capture
v74).** The live draw path asks one question of a non-image buffer with no host-owned bytes: is any
guest mapping there? When none is, it reads nothing and binds an all-zero buffer sized from the
shader's reflected requirement. UE4 titles bind exactly this as a whole-range V# (NUM_RECORDS
`0xffffffff`); *Kena* binds one at `0xf00000000000`, above the 47-bit user address space, and every
F9 grab used to abort on it with the 1 GiB per-resource ceiling. The capture now asks the renderer's
own gate (`src/gpu/capture/capture_source_gate.hpp`) and records such a binding with no blob and an
explicit mark; replay binds the same all-zero fallback **because the record says so**, not because the
replay process has nothing mapped there. The summary line counts them, `--list-resources` prints
`source unmapped live: all-zero fallback`, and `--dump-resource` on one says why there are no bytes.
A whole-range descriptor over a source that IS mapped keeps the per-resource ceiling and still fails
closed. Images, compute tables and owned fragment-wave tables never take this path. A capture with
no placeholder is still written as v71/v72, byte for byte.

The `vs=` and `fs=` summaries identify whether each recompiled shader is retained as `owned` or
`shared`; their size and hash always describe the accessor-selected words the renderer consumes.

## Verifying what reached the GPU — `PROSPER_BUFVERIFY`

`PROSPER_BUFLOG=1` prints the **source** words of every storage-buffer upload, which answers "what did
prosper believe it was uploading". It cannot answer "did that arrive", because it never looks at the
destination.

`PROSPER_BUFVERIFY=1` closes that half. Every uploaded storage buffer is recorded and, just before the
pass's command buffer is closed, re-read from its mapped device-visible allocation and compared byte
for byte against the words it was built from:

```
[bufverify] 91 buffer(s) re-read from device memory, 0 mismatched, 0 skipped (no host mapping)
[bufverify] MISMATCH set=0 binding=7 id=2079b49510 source_bytes=11520 device_bytes=11520
            first_differing_byte=6528 (vertex 204 at stride 32)
```

**What a zero from it does and does not retire.** The destination `range` is assigned the same byte
count the memcpy used, so a *short* upload is structurally inexpressible here — truncation is
`[buffer-truncated]`'s and BUFLOG's question, not this one. What this detects is the destination being
**clobbered between the memcpy and submission**: an overlapping arena slice, a stray write, a pooled
buffer handed out twice. End-of-pass placement is what makes that visible.

A mismatch can also be a false positive: the `#1268` dedup path deliberately tolerates cross-thread
guest writes to the source words, so a guest that rewrites them after the memcpy trips this without any
prosper defect being involved.

**`skipped (no host mapping)` is load-bearing.** A transient upload (neither arena nor pool) unmaps its
memory before returning and cannot be re-read. `PROSPER_NO_BACKEND_BUFFER_POOL=1` sends *every* upload
down that path, so that arm verifies nothing — and says so, loudly, rather than printing a
confident-looking zero.

### The control, and aiming it

This check exists to report a zero, and nothing in a normal run exercises its mismatch branch, so it
ships with a deliberate-corruption control. `PROSPER_BUFVERIFY_MUTATE=N` flips one byte of a device copy
and the next line must name that offset:

```
[bufverify] MUTATED device byte 6528 of set=0 binding=7 source_bytes=11520 -- the next line must
            report a mismatch at exactly that offset
```

`PROSPER_BUFVERIFY_MUTATE_BINDING` and `PROSPER_BUFVERIFY_MUTATE_MINBYTES` aim it. **Aim it at the
binding and size class whose zero you intend to quote.** The first version of this control always took
whichever buffer was recorded first — a 128-byte uniform buffer — and fired perfectly, which proves the
comparison runs and says nothing about the 7 KiB vertex buffer the null was about. A control drawn from
a different size class than the null tests the discriminator, not the domain.

If nothing matches the aim, the run prints `CONTROL DID NOT FIRE ... UNVALIDATED` instead of falling
silent, because silence there is indistinguishable from a clean verified run. All three values parse
strictly (decimal or `0x` hex); a malformed one disarms the control loudly rather than aiming it
somewhere unintended.

## The index bytes an indexed draw is about to bind — `PROSPER_INDEX_ECHO`

`PROSPER_INDEX_ECHO=1` prints, per indexed draw and immediately before `vkCmdBindIndexBuffer`, the index
bytes read back from the host-visible memory at exactly the `(buffer, offset)` pair about to be bound,
compared against the indices prosper decoded for that draw:

```
[index-echo] draw=28 icount=9 vcount=5 voff=0 inst=1 arena=1 ibuf=0x1b83a880 ioff=179804
             want_n=9 want_max=4 got_max=4 mismatched=0 got[0..7]=2,3,4,1,2,4,0,1
```

It answers **is this draw about to ask for vertices outside its own vertex buffer?** A wrong index slice,
a stale index-arena offset or a `vertexOffset` that pushes `gl_VertexIndex` past the bound range makes
every vertex load return 0 under robustness, which is indistinguishable at the pixel from wrong vertex
data — and an out-of-range storage read is `robustBufferAccess`, not a Vulkan error, so validation is
silent on it too. `PROSPER_BUFLOG` and `PROSPER_BUFVERIFY` both look at STORAGE buffers and cannot see
any of it (#3374).

**Scope, stated narrowly, because the obvious reading is stronger than the instrument.** This reads the
**host** mapping of the slice, not device memory. A clean result therefore retires *"prosper computed or
placed the wrong indices"* and says nothing about what the GPU read back. `mismatched` compares the arena
against the same vector the `memcpy` sourced from, so it cannot express a wrong **decode** either — only
a clobber between the copy and recording. The device-side question is `PROSPER_BUFFER_ECHO`'s, which
copies index slices back through the GPU — but its `echo_count` begins at `min(16, shared_buffers.size())`
and its index loop runs only while that is under 16, so at 16 or more storage uploads — every real frame —
it echoes **zero** index slices (#3376). That gap is why this host-side reading was needed.

`want_max` is the largest index prosper decoded and `got_max` the largest at the bound offset. The in-range
condition is `got_max + voff < vcount`, so read `voff` beside them — the printed comparison is the whole
story only when `voff` is 0. `mismatched` counts positions where the two disagree. A dedicated (non-arena) index buffer
unmaps its memory, so it prints `got=<dedicated buffer, unmapped>` rather than a silent zero — the
readback is only reported when there is something to read. Inert and byte-identical when unset.

## Draw-time resource provenance

Set `PROSPER_GPU_CAPTURE_RESOURCE_PROVENANCE=DRAW:vs|ps:BINDING` while taking a capsule with
`PROSPER_GPU_CAPTURE` or F9 to retain one resource at two independently observed times. `DRAW` is
the semantic draw ID printed as `draw[ID]` by `--inspect-only`, `vs`/`ps` selects the stage, and
`BINDING` is the binding printed in that stage's resource table. Numbers use the same strict base-0
syntax as the other diagnostic selectors, so decimal and `0x` hexadecimal are accepted but signs,
trailing text, and values outside their field widths are rejected.

The selector must match exactly one realized resource. A zero match, duplicate draw identity, or
duplicate binding fails the capture visibly instead of producing ambiguous evidence. With the
variable unset, capture performs no extra resource-table walk, allocation, or byte copy.

The first sample is taken at the selected draw's ordered realization point: earlier in-submit
producers have completed, while the renderer and later work have not run. The ordinary resource
blob is read independently after submit execution. Capture v45 records the descriptor identity,
requested span, each sample's readable byte count, payload, and content hash. This distinguishes
guest-authored zero bytes from an unreadable zero-filled suffix and answers whether a buffer was
already zero when the draw consumed it or changed later in the submit.

Capture v46 additionally retains the four raw stage USER_DATA dwords for an exactly attributable
direct V# plus each dword's last PM4 write order, direct/indirect path, queue, fold, and Jump depth.
The front half carries the exact SH origin it selected into the runtime resource table; capture does
not search other registers for a descriptor that happens to match the normalized output.
`--inspect-only` decodes the raw dwords independently and prints `raw-identity=full-match` when every
architecturally encoded field matches, or `raw-identity=mismatch` when it does not. Both outcomes are
valid captured evidence. Older capsules and indirect, transformed, ambiguous, or missing-provenance
paths print `raw-identity=unavailable reason=...`; they are never silently reconstructed from the
normalized output. A zero-record V# does not encode a byte size, and FORMAT=INVALID does not encode
the shader instruction's effective format, so compatibility/shader-derived values also remain
explicitly unavailable rather than being reported as raw proof.

`--inspect-only` prints one `resource-provenance` line with `realization-read`, `post-read`, both
hashes, and one of these verdicts:

- `short-read`: at least one sample did not read the complete requested span; do not compare its
  zero-filled suffix as guest data.
- `full-equal`: both complete samples have the same content hash.
- `full-changed`: both complete samples differ between draw realization and post-submit capture.

For example, `PROSPER_GPU_CAPTURE_RESOURCE_PROVENANCE=77:ps:32` audits fragment binding 32 of
semantic draw 77. The selector is observational: it never substitutes resource bytes or changes
what replay binds.

Build from `prosper/`, using the worktree-local Linux build:

```bash
cmake --build build-linux -j8 --target gpu_replay
```

Create a capsule with the native-speed workflow in
[`../gpu_timeline/README.md`](../gpu_timeline/README.md). Then use:

```bash
./build-linux/gpu_replay --inspect-only /tmp/submit.prgcap
./build-linux/gpu_replay --validate /tmp/submit.prgcap
./build-linux/gpu_replay --graph /tmp/submit.prgcap
./build-linux/gpu_replay --graph-json /tmp/graph.json /tmp/submit.prgcap
./build-linux/gpu_replay /tmp/submit.prgcap /tmp/replay.bmp
./build-linux/gpu_replay --prepend /tmp/producer.prgcap /tmp/consumer.prgcap /tmp/closure.bmp
./build-linux/gpu_replay --bundle /tmp/window.prgbundle /tmp/closure.bmp
./build-linux/gpu_replay --bundle /tmp/window.prgbundle --bundle-tail 2 /tmp/tail.bmp
# On a device without 64-lane fragment subgroups (NVIDIA), draw what prosper-app draws. The default
# is strict: a Wave64 pixel shader that needs a proof or a partly filled wave (ADR 0041) is refused.
./build-linux/gpu_replay --live-wave-policy --bundle /tmp/window.prgbundle /tmp/closure.bmp
./build-linux/gpu_replay --bundle /tmp/window.prgbundle \
  --bundle-intermediate-through-target 642x362 /tmp/closure.bmp
./build-linux/gpu_replay --bundle /tmp/window.prgbundle \
  --bundle-final-capsule /tmp/final-seeded.prgcap /tmp/closure.bmp
./build-linux/gpu_replay --bundle /tmp/window.prgbundle \
  --bundle-extract-submit 19046 /tmp/submit-19046.prgcap
./build-linux/gpu_replay --bundle /tmp/window.prgbundle --bundle-compact /tmp/compact.prgbundle
./build-linux/gpu_replay --bundle /tmp/window.prgbundle --bundle-zero-boundary /tmp/zero-ab.bmp
```

## Raw-vs-realized draw check — `raw=` on each `--inspect-only` draw line (#1256)

Each `draw[ID] item=I … vcount=N indices=M voffset=V modifier=D topo=T raw=…` line reports the **raw
draw-packet state** the guest submitted, decoded BEFORE realization. `raw=` is available in capture
v23+, while `voffset=` and `modifier=` are available in capture v27+:

```
draw[12] … vcount=6 indices=0 topo=3 raw=6              # healthy: realized == guest's DrawIndexAuto count
draw[12] … vcount=1024 indices=0 topo=3 raw=6 [INFLATED] # realized swept more than the guest asked for
```

- **non-indexed** (`indices=0`): the realized `vcount` MUST equal `raw` (the DrawIndexAuto count). `[INFLATED]`
  = realized > raw+1 (the GTA #1163 shared-vertex-pool signature); `[DIVERGENT]` = realized < raw. A realized
  `raw+1` is NOT flagged — a PS5 RectList draw legitimately synthesizes one extra procedural corner (3 -> 4).
- **indexed**: `raw=N(idx)`; the fetched index count (`indices=`) must equal `N`, else `[INDEX-COUNT-MISMATCH]`
  (also fires when an indexed draw fell back to non-indexed on an unreadable index buffer — a real signal).
- `raw=?` = a pre-v23 capture (the raw count was not retained). No flag is possible for those.
- `voffset=V` is the signed `GE_INDX_OFFSET` applied as Vulkan `firstVertex` for non-indexed draws or
  `vertexOffset` for indexed draws. Pre-v27 captures report zero because they did not retain it.
- `modifier=D` is the raw 64-bit `ShaderDrawModifier`, retained for offline decode diagnostics in v27+.
- Failed draws print a positive guest instance count as `instances=K` in capture v58+;
  `instances=?` means unavailable (including older captures and failures before realization).
  A known zero count is not distinguishable from unavailable in v58.

This makes a whole class of decode/realization-divergence bug — where prosper renders geometry the guest did
not ask for — visible **offline** from a capsule, without a live boot. It was added because #1163 (the black
menu wedges) could only be diagnosed by booting the game repeatedly with `PROSPER_DRAWLOG`; the capsule stored
only the realized `vcount=1024`, hiding that the guest's real count was 6.

## Interpolant linkage — `ps-inputs` on each `--inspect-only` draw line (#1486)

Each draw also reports the resolved `SPI_PS_INPUT_CNTL` linkage retained with the capture (v36+):

```text
  ps-inputs valid=ffffffff passthrough=00000000 effective-passthrough=00000000 0=param0 1=param1 2=param2 …
```

Each `N=…` entry names what pixel-shader input slot `N` actually consumes:

- `param<K>` — consumes producer PARAM export `K`.
- `param<K>/pass` — explicit parameter-cache pass-through of PARAM `K`.
- `default(xyz=…,w=…)` — `OFFSET=0x20`: the interpolator **synthesizes a constant** and consumes no
  producer export at all. `DEFAULT_VAL` selects 0.0 or 1.0 independently for xyz and for w.

Slots outside `valid` are omitted; a pre-v36 capture prints `ps-inputs none` rather than inventing a mapping.

This answers "is this varying carrying real vertex-stage data, or a hardware constant?" — a question the VS/FS
instruction streams cannot answer on their own, because a shader wired to `default` looks perfectly correct in
isolation while receiving no producer output. `PROSPER_INTERPLOG` reports the same linkage but only fires on
the **live executor** path, so offline capsule analysis previously had no way to see it. It was added while
localizing #1486's overexposed Dragon Quest VII composite, to decide whether the tonemapper's `ExposureScale`
varying reached the pixel shader from the vertex stage or was being replaced by a constant 1.0 (it reached it:
draw 90 reports `1=param1`, matching the VS's `PARAM1` export). The classifier lives in
`pixel_input_linkage.hpp` and mirrors `recompile_vertex_impl`'s own export predicates, so the diagnostic
cannot describe a mapping the lowering does not perform; `test_gpu_replay_pixel_inputs` pins every branch.

## Reading graph output

- `edge producer=P consumer=C` means operation `C` reads a range last written by earlier operation `P`.
- `external` means no earlier writer exists inside this capsule. Static assets are normally external.
- `consumers=N first=C` deduplicates one external address/range used by multiple operations.
- `future-writer=N` means the selected submit reads the range before rewriting it. This is a temporal
  version and the strongest signal that an earlier submit must join the replay closure.
- `future-writer=-1` means this capsule never writes the range. It may be static/CPU data or have a producer
  further back in GPU history. Cross-submit resolution is tracked by #595.
- `missing operation` is semantic work whose shader/resource contract could not be realized. A graph or replay
  containing one is explicitly partial; do not treat its rendered image as a faithful oracle.

The JSON contains `nodes`, `edges`, and deduplicated `external_leaves` with the same operation indices,
logical addresses, byte ranges, dimensions, bindings, stages, and future-writer identities.

## Pixel oracles

Renderer-invocation captures record an expected byte count/hash and replay exits nonzero on mismatch.
Timeline-selected captures occur before Vulkan and report `oracle=no`; they render normally but do not invent an
expected hash. `--allow-mismatch` is for an intentional differential such as `--draw N:M`.

A one-submit capture with no registered scanout, or whose draws do not write that scanout, also
reports `oracle=no`: the pixels presented after that submit may belong to an earlier submit. If
its draws wrote a colour target, default replay shows the last one after all captured operations
execute and names it on the output line. Its hash is useful for repeatable comparisons, but it is
not a presented-frame oracle.
If every draw is depth-only, replay says that no pixel image is available; use the operation and
depth diagnostics for that capsule. `--output-target-after` can select another colour target explicitly.

## Cross-title regression gate — `regress.py` (#1258)

`tools/gpu_replay/regress.py` replays a whole **corpus** of `.prgcap` capsules and diffs each one's rendered
output hash against a committed baseline. It runs in seconds (deterministic offline replay, no live game boot),
so a shared GPU/executor/recompiler change can be checked against many scenes across many titles **before** the
~18-minute live-boot snapshot suite — the fast pre-snapshot gate the GTA #1163 fix (#1255) lacked.

```bash
export PROSPER_GPU_REPLAY=build-linux/gpu_replay
python3 tools/gpu_replay/regress.py update <corpus-dir>   # record baseline hashes after an INTENDED change
python3 tools/gpu_replay/regress.py check  <corpus-dir>   # exit 1 if any capsule's hash CHANGED (a regression)
python3 tools/gpu_replay/regress.py list   <corpus-dir>   # just print each capsule's current hash
```

The corpus (`.prgcap` files) is **local and gitignored** — capsules are large and carry game imagery, exactly
like the game dumps. Only the small baseline (`regress-baseline.json`, basename → hash) is meant to be committed
and shared. `check` fails on a changed hash or a capsule that failed to replay; `new`/`missing` capsules are
reported informationally (pass `--strict` to also fail when a baselined capsule is missing from the corpus,
so a locally-deleted capsule can't silently shrink coverage). The child gpu_replay runs with `PROSPER_*`
scrubbed from its environment, so a diagnostic left in your shell can't perturb a hash into a false regression.

**Scope (important):** a replay hash validates the **translation** path (recompiler, AGC/PM4 decode,
render-state resolve, executor ordering, detile) — it is the right guard for changes to *that* code. It does
**not** exercise live GPU residency; a change to `live_gpu_targets`/residency can be hash-identical yet wrong
(the capture/replay blind spot, #1103). Use it to catch translation regressions fast, not as full coverage.

## Isolation and extraction

```bash
./build-linux/gpu_replay --draw 12:18 /tmp/submit.prgcap /tmp/pass.bmp
./build-linux/gpu_replay --draw 18 --draw-with-compute-prefix /tmp/submit.prgcap /tmp/draw.bmp
./build-linux/gpu_replay --through-operation 52 /tmp/submit.prgcap /tmp/prefix.bmp
./build-linux/gpu_replay --draw-steps /tmp/steps/s --draw-steps-target 3840x2160 \
  /tmp/submit.prgcap                              # visual bisection filmstrip (see below)
./build-linux/gpu_replay --warmup-repeats 2 /tmp/submit.prgcap /tmp/converged.bmp
./build-linux/gpu_replay --dump-resource 18:ps:34 /tmp/texture.bin /tmp/submit.prgcap
./build-linux/gpu_replay --override-resource 18:ps:34 ~/captures/texture.bin \
  --inspect-only ~/captures/submit.prgcap
./build-linux/gpu_replay --dump-rtt-seed 0x7f9f504b0000 /tmp/history.bmp \
  --inspect-only /tmp/submit.prgcap
./build-linux/gpu_replay --dump-shader 18:fs /tmp/fragment.spv /tmp/submit.prgcap
./build-linux/gpu_replay --dump-shader-raw 18:fs /tmp/fragment-rdna2.bin /tmp/submit.prgcap
./build-linux/gpu_replay --dump-compute 0 /tmp/compute.spv /tmp/submit.prgcap
./build-linux/gpu_replay --dump-compute-raw 0 /tmp/compute-rdna2.bin --inspect-only /tmp/submit.prgcap
./build-linux/gpu_replay --compute-only 0 /tmp/submit.prgcap
./build-linux/gpu_replay --compute-only 0 --override-compute-spv 0 /tmp/reduced.spv \
  /tmp/submit.prgcap
./build-linux/gpu_replay --dump-compute-resource 0:2 /tmp/storage.bin /tmp/submit.prgcap
./build-linux/gpu_replay --compute-only 0 --override-compute-resource 0:2 ~/captures/storage.bin \
  /tmp/submit.prgcap
./build-linux/gpu_replay --dump-post-compute-resource 12:14 ~/captures/storage-linear.bin \
  --require-post-change ~/captures/submit.prgcap
./build-linux/gpu_replay --dump-failed-shader 0:1 /tmp/failed-fragment.bin /tmp/submit.prgcap
```

### Three more silent wrong answers, all measured on one investigation (#2790, 2026-09-20)

- **`--override-resource` does nothing to a surface the frame PRODUCES, and says it did something.**
  It rewrites the capture's stored copy; the draw reads the in-frame result. Overriding one input
  with `0.0`, `0.5` and `1.0` returned byte-identical frames — which reads as "this input does not
  matter" and is really "the lever is dead". It prints `[resource-override] … original-hash=… →
  new-hash=…`, so the log looks like confirmation. **Always pair it with a control whose effect is
  not in doubt** (override the tonemap's HDR input with zeros; the frame must go black). Use it for
  surfaces the frame consumes without producing; for a mid-frame surface, bisect with
  `--output-target-after` instead.
- **`--output-target-after OP:ADDR` numbers `OP` by DRAW ORDINAL, and computes shift it.** The same
  frame reported `operation 27 draw=26` in one place and `operation 19 draw=19` in another, because
  two dispatches sit between. It **errors** when the named operation does not write that address
  (`does not write addr=…`), which is what catches an off-by-one — but a wrong-yet-valid ordinal
  dumps a real image of the wrong moment. Read the error, and cross-check against `item=` on the
  `--inspect-only` draw line.
- **`PROSPER_DEPTH_DUMP` and `PROSPER_STENCIL_DUMP` can produce nothing at all, silently.** They
  iterate `snapshot_persistent_ds_images`; when that returns success with an empty seed list the
  loop body never runs, so there is no output and no "snapshot failed" line either. An empty run
  directory is therefore not evidence that the frame has no depth. To read a depth surface in a
  bundle, use `--bundle-ds-summary` / `--bundle-find-ds ADDR` for its identity and write history,
  and de-tile a captured copy with `prosper::gpu::detile_surface` for its contents.

  A submit that creates a persistent depth image can also be inspected at ordered prefixes:
  extract it with `--bundle-extract-submit N PATH`, confirm its `DS-seeds` and `operation[N]`
  lines with `--inspect-only`, then run `PROSPER_DEPTH_DUMP=PREFIX gpu_replay
  --through-operation N PATH output.bmp` in a fresh process for each prefix. The dump is a
  quantized grayscale view; its log also reports the guest depth read/write bases, numeric
  min/max and nonzero counts. The printed depth bases and extent are correlation hints, not a
  persistent-DS identity: the key also includes stencil read/write bases, HTILE base, format and
  depth-view slice. When aliases or slices coexist, confirm the full key from `PROSPER_DSLOG`
  (including its new-entry slice line) and the captured DS seed/draw state; do not rely on the
  run-local `ds0` index.
  Require a later prefix known to change the depth plane as a positive control before treating
  an earlier unchanged plane as evidence that a draw missed. A depth-only submit may print `Vulkan render
  FAILED` and write zero *color* output because it has no presentation surface; the depth dump
  and pipeline/draw counters must be assessed separately. `--inspect-only` prints `zrange=` for
  each captured draw, so a clear strip and following caster can be checked against their actual
  viewport depth ranges rather than inferred from the clip-space shader output.

### Where a replay is known to differ from the live run

A replay executes the captured commands with the current renderer, in a process that has no guest:
no guest memory at guest addresses, and no guest mapping table. Most of the renderer never
notices. A few places do, and each produces a plausible frame rather than an error.

- **A target fast-cleared through DCC and then RENDERED to does not start from its clear colour**
  (#4627). The live renderer reads the metadata plane through its guest address; the replay
  cannot. The pass starts from the draw's own clear colour instead, which is how the renderer
  behaved before #4621. `PROSPER_DCCLOG=1` shows it: the live run logs the decode for that
  target, the replay does not. A target that is *sampled* after such a clear is fine, because the
  sampling descriptor carries the bytes.
- **Fixed, and worth recognising in an old log:** until #4619 every guest write revoked every
  retained depth image, because "can this write land in that plane?" is asked of the mapping
  table and a replay has none. `[ds] guest-write ... invalidated=N` under `PROSPER_DSLOG=1`, with
  N equal to the whole retained set on every line, is that artifact. The replay now compares
  guest addresses for every such question (`guest_addresses_name_memory`, set in `main`). The trade is
  stated plainly: a capture does not record which guest addresses share bytes, so a write that
  reaches a retained plane through an alias address no longer revokes it.
- **A volume target replays only from a v83 capture.** Until v83 a capture did not record the tiling
  of a 3D colour target, and the renderer refuses to keep a volume whose layout it cannot prove: a
  colour grading table or a fog volume then replays as whatever memory held when the frame was
  recorded. Set `PROSPER_GPU_REPLAY_LIVE_TARGETS=1` as well, and look at the result with
  `--dump-volume-target ADDR PATH` (tight rows, slice after slice; the line it prints names the extent
  and the VkFormat).
- **A layered NGG depth draw replays its slice 0 only** (#4778, instrument trap 293). The live
  executor expands such a draw into one replay per depth slice after the capture has recorded it,
  and the slice count is not serialized. So a replayed point-light shadow cube has five empty
  faces. Measure missing shadows live, not from a bundle.
- **A DMA copy out of a seeded CB_COLOR ALT (BGRA) target is not swapped into guest order**
  (#4686, review of #4695). The live renderer keeps an ALT target as canonical RGBA8 and hands a
  DMA read the guest's BGRA bytes. An RTT seed records the target's host format but not the
  guest's colour order (`guest_format` is set to the seed's own format), so in a replay the
  same copy returns the canonical bytes with R and B exchanged relative to the live run. Only a
  copy whose source is a seeded ALT target is affected; a target the replay renders itself keeps
  its CB format and is swapped as live. Closing it needs the seed to carry the guest format.

**Check a replayed target against its seed before trusting it.** A bundle's `rtt-seed` entries
are the live run's own copies of those targets, one frame old; `--dump-rtt-seed` reads them
without executing anything, and `--output-target-after OP:ADDR` gives the replay's version to
compare with.

### Two silent wrong answers when you bisect a MULTI-TARGET chain

Both of these return a plausible number rather than an error, which is what makes them expensive.
Measured on *Sonic Frontiers*' post-process submit, 2026-09-20 (#2790).

- **`--draw-steps` and `--draw 0:N` dump whichever render target the range ENDS on**, not a fixed
  surface. On a post-process chain that writes a bloom pyramid, a pair of 2x1 adaptation targets and
  then a 4K composite, sweeping `N` therefore reports a different *surface* at each step. The
  sequence looks like a bisection and is not one: a sweep over one such chain read 44.20%, 51.11%,
  0.06%, 100.00%, 54.55%, 44.03% non-black, where the 0.06% is a 960x540 intermediate and the
  100.00% is a 2x1 exposure value scaled up. **Use `--output-target-after OP:ADDR` against one fixed
  address** when you want one surface over time, and use the per-submit form
  (`--bundle-through-submit N` with an output bmp) when you want the composite.
- **`--dump-rtt-seed` writes a BMP, not raw floats.** The file begins `42 4d` (`BM`) and carries a
  54-byte header, so a 2x1 `rgba16f` seed lands as a 62-byte file of 8-bit BGR. Decoding it as
  `float16` yields numbers that look like plausible HDR values — it produced an apparent exposure of
  `21.03` here, which was the header. For raw texels use `--dump-resource DRAW:ps:BINDING`, and note
  that dumps the CAPTURE's copy, which is all zeros for a surface whose content lives in the seed
  (`nz=0` on the `--inspect-only` line tells you that before you spend the run).

## Per-draw "fragment funnel" — `PROSPER_DRAW_STATS` (first thing to run on a missing/wrong draw)

```bash
PROSPER_DRAW_STATS=1 ./build-linux/gpu_replay /tmp/submit.prgcap /tmp/out.bmp
# [draw-stats] draw=4 verts=1024 prims=341 after_clip=0   fs_inv=0      samples=0        GEOMETRY-VANISH(...)
# [draw-stats] draw=5 verts=1024 prims=341 after_clip=68  fs_inv=0      samples=12102811 passed-samples(...)
```

Wraps every realized draw in Vulkan pipeline-statistics + occlusion queries and prints one line per draw
showing **where its pixels vanished** — objective per-draw truth, no oracle needed. A GPU draw can only
disappear in four places, and this pinpoints which:

- `prims>0, after_clip=0` → **GEOMETRY-VANISH**: every primitive was clipped/degenerate/off-screen (a
  vertex-shader / vertex-fetch / transform problem — the geometry never reached the rasteriser).
- `after_clip>0, samples=0, fs_inv=0` → **NO-RASTER**: rasteriser produced no fragments (backface cull,
  empty scissor, zero-area).
- `after_clip>0, samples=0, fs_inv>0` → **TEST-KILLED**: fragments ran but the depth/stencil test rejected
  every sample.
- `samples>0` → **passed-samples**: colour and/or stencil was written (for a colour-write-disabled
  stencil-only draw `fs_inv` is 0 because the fragment shader is optimised out, but `samples` still counts —
  which is why `samples` is the ground truth for "survived", checked before `fs_inv`).

This is the fastest first-order triage for "why did this draw render nothing/wrong": it replaces manual
`--through-operation` bisection with a single glance. Localised GTA V's menu black-wedge defect (a stencil-
counting clip whose first mask draw came back `GEOMETRY-VANISH`) in one run. Requires the device to advertise
`pipelineStatisticsQuery`; inert (no output, no cost, byte-identical rendering) when the env var is unset.
Works on both `gpu_replay` and the live app because it lives in the shared render path. While it is set every
pass is submitted on its own, so it answers for every draw of a live frame; the line also names the draw's
colour target, its depth surface and its depth state (test/write/compare).

**When the depth test kills draws it should not, `PROSPER_DS_VALUES=0x<depth base>[,<seconds>]` finds who
ruined the depth.** Beside `PROSPER_DRAW_STATS` it reads the retained depth image back after each pass that
may write it and before each dispatch that reads it, and prints its range and how much of it is far or near.
`<seconds>` starts it late, because the readbacks slow the run a lot. Astro Bot's flicker was a single
`[ds-values] after a pass: ... min=0.5 max=0.5` line.

## Per-draw geometry probe — `PROSPER_GEOM_PROBE=N` (where did draw N's vertices actually land?)

```bash
PROSPER_GEOM_PROBE=4 ./build-linux/gpu_replay /tmp/submit.prgcap /tmp/out.bmp
# [geom-probe] draw=4 item=2 operation=19 reused stored VS with xfb in GS (1700 VS words, 676 GS words)
# [geom-probe] draw=4 verts=1024 finite=1024 on-screen=0 clipped=1024 (offscreen=1023 w<=0=1 nan/inf=0)
# [geom-probe]   clip-bbox x[-4.86,0] y[-1.14,3.81] z[0,0] w[0,1] -> ALL-VERTS-OUTSIDE-CLIP-CUBE(...)
# [geom-probe]   v0 = (-2.9, -0.771, 0, 1) ...
```

The natural follow-up when the fragment funnel reports **GEOMETRY-VANISH**: capture semantic draw N's **post-transform
clip-space vertex positions** via `VK_EXT_transform_feedback` and report where they landed — clip-space
bounding box, on-screen vs clipped counts, `w<=0` (behind-camera), NaN/inf, degenerate (all-collapsed), plus
the first few raw `vec4`s. This distinguishes the ways a `GEOMETRY-VANISH` can happen:

- all verts at one point → **DEGENERATE** (the vertex fetch returned constant/zero data);
- `w<=0` for all → **behind camera** (transform / w defect);
- spread but the bbox sits outside `[-1,1]` → **off-screen** (a transform/matrix defect shifting it away);
- NaN/inf → a numeric defect.

Read it **with** the funnel: the funnel owns the "does it rasterize" verdict (`after_clip`), the geom probe
owns *where the geometry is* — a large full-screen quad can have every vertex just outside the cube yet still
rasterize, so "all verts clipped" is not "renders nothing"; the bbox tells them apart.

Mechanics: on a capsule (stored SPIR-V) gpu_replay resolves semantic draw N to its compact item, then
decorates the **last pre-rasterization stage** for XFB. That is normally a recompiled raw RDNA2 VS. If explicit
fragment interpolation inserted Prosper's generated GS, gpu_replay rebuilds that GS with XFB output and
reuses the stored VS instead; Vulkan sources transform feedback only from the final such stage.
A v19+ capsule is sufficient for an ordinary vertex shader; v31+ additionally retains a separately-installed
NGG main stage and its graphics-LDS allocation, allowing linked prolog+main programs to be probed faithfully.
Existing guest geometry stages cannot yet be rebuilt and are rejected visibly. The live app follows the same
stage selection while recompiling fresh. Requires `VK_EXT_transform_feedback` (RADV, lavapipe). The captured
final `gl_Position` values are faithful; inert and byte-identical when the env var is unset.

**It refuses to arm rather than answering wrongly (#3248).** The decoration is emitted under the
recompiler's own gate, and several paths skip it — a hand-written fixture shader, a draw that reaches
the generated geometry stage without the flag, any module the probe did not itself cause to be
recompiled. Before the check, the probe armed regardless, transform feedback captured nothing, and the
readback printed *"transform feedback wrote 0 vertices (draw produced no primitives)"* — a **wrong**
answer, not a missing one, about a draw that did produce primitives. The backend now tests the module
it is about to hand Vulkan for `OpExecutionMode ... Xfb` and prints

```
[geom-probe] draw=N: REFUSING to arm -- the last pre-rasterization stage does not declare
OpExecutionMode Xfb, so transform feedback would capture nothing and the result would read as
'no primitives'. ...
```

So a `0 vertices` line now means the draw really emitted none. Note what the check reads: the SPIR-V
words, not the environment variable that was supposed to have produced them — the variable says what
was asked for, and the two diverged.

### Geometry-health line (`[geom-health]`, printed alongside the probe)

The probe also emits a one-line **geometry-health** verdict for draw N, computed from the same
transform-feedback data (consecutive triples are the actual rasterized triangles — TF decomposes
strips/fans). It surfaces the tells that localize a vertex-fetch / draw-range bug without hand-analysis:

```
# [geom-health] draw=12 verts=1023 unique-pos=12 (max-mult=918) triangles=341 degenerate=334(98%) real=7 duplicate-tri=326 -> DEGENERATE-HEAVY(...)
```

- **`unique-pos` / `max-mult`** — distinct post-transform positions and the multiplicity of the most-repeated
  one. Few unique + huge `max-mult` = most verts collapsed onto a point → the fetch/transform returned a
  constant, or the draw read **past its real vertex range** into zero/stale data.
- **`degenerate(%)`** — triangles with ~zero NDC area (collapsed/stitching).
- **`duplicate-tri`** — exact-repeat triangles (same three positions) = pure overdraw.
- **verdict**: `COLLAPSED` (<=2 distinct positions), `DEGENERATE-HEAVY` (>=80% zero-area — e.g. a shared vertex
  **pool** swept past a small draw's real count, or strip-stitching read as a list), `DUPLICATE-TRIANGLES`
  (exact repeats), or `ok`. Overdraw itself belongs to the funnel — read this **with** `PROSPER_DRAW_STATS`
  (occlusion `samples` > covered pixels). This is the exact signature that localized GTA V #1163's
  non-indexed vertex-count inflation (real count 6 rendered as 1024 → 98% degenerate, 12 unique positions).

`PROSPER_GEOM_PROBE_DUMP=path` additionally writes **every** post-transform vertex (`i,x,y,z,w` CSV, in
primitive-assembly order) for offline per-triangle analysis. Both are inert when unset.

## Shader I/O value tap — `PROSPER_SHADER_TAP=PC` (what did the shader compute at instruction PC?)

```bash
PROSPER_SHADER_TAP=60 PROSPER_GEOM_PROBE=4 ./build-linux/gpu_replay /tmp/submit.prgcap /tmp/out.bmp
# [geom-probe] draw=4 SHADER-TAP: values below are the tapped VGPR (dst+3) at that PC, not clip positions
# [geom-probe]   v0 = float(0, 2.04e-41, 0, 0) hex(00000000 000038bc 00000000 00000000)
```

The deepest probe: capture a **shader's intermediate value** — a `MUBUF` vertex-fetch result, a decoded
constant, a pre-transform coordinate — at the instruction whose PC you name (the same PC `shader_inspect`
prints). The recompiler snapshots that instruction's destination VGPR (and the next 3) as a vec4 and redirects
the vertex-position export to it, so the geometry-probe capture reads the value back per vertex. Output shows
both float and raw hex (intermediate values are frequently integers/bitfields — read the hex for those).

Workflow: `shader_inspect` the draw's VS (`--dump-shader-raw N:vs`) to find the PC whose value you want,
then `PROSPER_SHADER_TAP=<pc> PROSPER_GEOM_PROBE=N`. This answers "is prosper fetching the right vertex data /
computing the right intermediate?" without an oracle — it revealed GTA V #1163's mask draws fetch plausible
large-integer control coordinates (so the off-screen result is data-driven, not garbage). Vertex stage only; the
tapped draw's render is garbage in a tap run (position is redirected) but the captured values are exact; inert
and byte-identical when the env var is unset. Tap a PC in the shader's **straight-line region** (e.g. the
vertex-fetch/transform prologue) — a PC inside a loop or if-body defines the value in a block that doesn't
dominate the position export, so the shader fails to compile (fail-visible: the draw drops, no output line).

**The tapped PC must also come BEFORE the shader's `EXP POS0`**, which for an NGG VS is often well short of
the end of the program (#2064). The redirect is applied when the instruction at the tapped PC is walked, so a
PC *after* the position export leaves it unapplied — and until #2064 that degraded **silently**: the real clip
positions were exported while the probe header still announced "values below are the tapped VGPR". A
plausible, well-labelled, completely wrong answer.

It is now fail-visible. The recompiler prints, capped:

```
[shader-tap] NOT APPLIED at the position export: PROSPER_SHADER_TAP pc=439 was not reached before
EXP POS0 in this vertex shader, so the REAL clip position is exported.
```

Read that line together with the probe's `SHADER-TAP REQUESTED` header: the header says what was *asked
for*, and the **absence** of a NOT APPLIED line for the same shader is what says it was delivered. Note the
line is expected and harmless when the tapped PC belongs to another stage — `PROSPER_SHADER_TAP` is global, so
a PC tapped in the pixel shader is legitimately absent from every vertex shader. That is why this warns rather
than rejecting: refusing would drop every draw in the frame for a tap doing exactly what it was asked.

## Fragment I/O value tap — `PROSPER_FS_TAP=DRAW:PC` (what did the fragment shader compute at PC?)

```bash
PROSPER_FS_TAP=6:27 ./build-linux/gpu_replay /tmp/submit.prgcap /tmp/out.bmp
# [fs-tap] draw 6 FS re-recompiled with colour tap (1740 words)
# -> draw 6's pixels in out.bmp now show its sampled texel (the value at pc=27), not its real colour
```

The fragment-stage sibling of `PROSPER_SHADER_TAP`, for "why is this **pixel** the wrong colour?" — capture a
fragment shader's intermediate at instruction `PC` (the same PC `shader_inspect` prints) and **redirect the
MRT0 colour export to it**, so semantic draw `DRAW`'s pixels in the rendered frame *are* the value visualised. Unlike the
VS tap it needs no separate capture — the output BMP is the readout. Point `--dump-shader-raw DRAW:fs` +
`shader_inspect` at the FS to find the PC (an `image_sample`/MIMG result, a UV, a pre-blend colour), then
`PROSPER_FS_TAP=DRAW:PC`. gpu_replay re-recompiles only that draw's FS (needs a v36+ capsule with the raw FS
stream); the rest of the frame renders normally, so read the tapped draw's region.

Red, green and blue are the tapped register and the two after it. Alpha is always 1, so a draw that
blends by source alpha shows the value itself and not a mix with what was there.

Precision: the value goes through the colour attachment, so it inherits that target's format — values in [0,1]
(UVs, colours, factors, alpha) show directly; larger values clamp (8-bit targets) — read them as colour, not
exact floats. It confirmed GTA V #1163 draw 6 samples the correct artwork texture (so the colour path is fine;
the defect is the stencil masks). Fragment stage only; tap a straight-line PC (same loop/if caveat as the VS
tap); inert and byte-identical when the env var is unset. Regeneration requires v36+ pixel-stage ABI
state and passes the retained system-input mapping and re-derived interpolation layout to the current
fragment compiler. This does not recover other missing compilation inputs, including per-draw width.

## Offline recompiler A/B — `--recompile-raw` (does a recompiler change fix/regress this frame?)

```bash
./build-linux/gpu_replay ~/cap/frame.prgcap /tmp/stored.bmp                    # stored (capture-time) shaders
./build-linux/gpu_replay --recompile-raw ~/cap/frame.prgcap /tmp/current.bmp   # CURRENT recompiler
# [recompile-raw] substituted vs=1563 fs=1563 kept-stored vs=0 fs=0 of 1563 draws
# [recompile-raw] substituted compute=52 kept-stored=0 of 52 dispatches device-formats=0x3ff
```

A capsule stores already-recompiled SPIR-V, so recompiler changes are invisible to a default replay.
One such change needs a recompile: since 2026-12-28 a compute shader finds the texels of a tiled atomic
image in guest order (capture v84). An older capsule with such a dispatch needs `--recompile-raw`; the
replay warns about it.
`--recompile-raw` re-recompiles **every** retained raw VS/FS with the current recompiler and substitutes the
results — a v36+ capsule supplies raw graphics programs and the retained pixel-stage inputs for offline work
(compare the replay hashes / BMPs), instead of a multi-minute live route per experiment. This was the
iteration loop that localized #1394 for #1287. Items without a retained raw stream, or whose re-recompile
fails, keep their stored SPIR-V — the `[recompile-raw]` line counts them; a nonzero `kept-stored` means the
A/B is partial, never silent. Composes with `PROSPER_FS_TAP` (masked during the mass loop so the per-draw tap
block keeps exclusive ownership of its semantic draw). Interface hints are re-derived from the raw streams,
the same contract as the probes above.

**Guest compile width, requested override and effective subgroup width are distinct.** Capture v63+
retains each realized draw's actual compile-time `SPI_PS_IN_CONTROL.PS_W32_EN` and explicit
availability. Both `--recompile-raw` and `PROSPER_FS_TAP` choose the explicit diagnostic override
`PROSPER_GPU_REPLAY_FRAGMENT_WAVE_SIZE=32|64` first, otherwise the captured width, otherwise the
historical requested Wave64 default. Pre-v63 and externally supplied draws without provenance remain
unavailable; a stored SPIR-V width marker is never used to invent a guest launch ABI.
The override uses strict base-0 unsigned syntax;
signs, whitespace, suffixes, overflow and other widths are rejected with exit status 2, not silently
replaced. Each regeneration mode reports a per-draw `fragment-wave=32|64`,
`source=override|captured|legacy-default` and `captured-width=32|64|unavailable`, including opposing
overrides. This is the guest width requested of recompilation, not a guarantee of the resulting
effective SPIR-V/backend subgroup width or complete compilation-input fidelity. Failed-stage
fragment retries are separate: they use their captured v61+ PS width when available and ignore this
realized-draw override. A plain stored-SPIR-V replay does not regenerate or change shader width.

Capture v66 independently retains the producing host float-transport profile for realized draws,
compute configurations and failed compiler requests: `unknown`, `implicit`, or
`explicit-nonfinite32`. Raw, pixel-tap and failed-stage regeneration pass that retained choice and
report it; legacy captures remain unknown, never inferred from a stored SPIR-V capability or the
replay device. Explicit transport requires a producing device that enabled FloatControls2 and
supports F32 signed-zero/Inf/NaN preservation. It decorates only cross-float scalar Bitcasts and
floating fragment Input loads with per-instruction `None`, not arithmetic or global fast math.
Stored replay modules remain unchanged; execution checks their actual FloatControls2 capability
against the executing device's enabled profile. Unknown/implicit regeneration visibly retains
unverified nonfinite transport semantics. This host choice is distinct from the guest FLOAT_MODE
retained by v64 and from either guest or effective subgroup width. Signaling NaNs may quiet; no
arbitrary NaN-payload, uniformity, or complete guest floating arithmetic guarantee is implied.

Capture v39 extends the same loop to realized compute dispatches. It retains the bounded raw RDNA2 stream,
user SGPR push constants, launch/thread ABI, wave/TGID/LDS controls, and the capture host's optional typed-
storage capability mask. A rendering replay initializes Vulkan before recompilation and selects storage
formats and subgroup contracts from the replay device's actually enabled capabilities. Non-rendering
`--inspect-only`, `--validate`, and `--graph` invocations can rebuild without Vulkan using the recorded
capture-host policy; combine `--dump-compute` with `--inspect-only` for the same offline-only behavior. The
stored SPIR-V remains the default replay artifact. Capture-bound live translation deliberately stores its
portable module, so the stored/current A/B directly measures device-specific native-width paths without
making them mandatory for other replay hosts. Pre-v39 captures stay readable and report that their compute
modules were kept rather than inventing raw source or launch state.

Two render_runner provenance logs pair with it when a capsule replay disagrees with expectations
(both inert by default): `PROSPER_MIPLOG=1` prints each texture binding's mip-eligibility inputs
(extent, declared chain, format, RTT/DS identity, LOD clamps, filters — which #1272 gate leg starved a
chain), and `PROSPER_BUFLOG=1` prints each buffer binding's upload provenance (set/binding/word count/
identity/first floats, capped) — ground truth for "which bytes did the shader actually see" (the #1287
palette-UV audit).

`PROSPER_BUFLOG=1` answers the HOST half of that question. `PROSPER_BUFFER_ECHO=1` answers the
**device** half, and the difference is the whole point of it: immediately after
`vkCmdEndRenderPass` — transfer commands are not permitted inside a render pass instance — the
backend copies the first 64 bytes of every bound storage slice, and of every bound index buffer,
back through the GPU into a host-visible buffer poisoned with `0xCD`, in the same command buffer,
and prints them after the fence. It is armed only on a pass that flushes its own submission, so its
buffer cannot outlive the batch that references it. So a `[buffer-echo]` line is what the
shader's descriptors actually resolve to, not what the CPU believed it uploaded. It also prints one
`[desc-echo]` line per draw with `vkAllocateDescriptorSets`' result, the set handles, and every
binding's buffer/offset/range. Written for #2945, where `PROSPER_BUFLOG` and `--dump-resource` both
reported byte-identical inputs across runs that rendered and runs whose vertices collapsed, and this
was the instrument that moved the suspect off the upload path. Opt-in, bounded to 16 slices, and
inert by default.

A capsule does **not** round-trip the dead-varying bound (#2945). `consumed_mask` /
`consumed_known` are derived from the fragment program rather than serialized, so a stored capture
loads with them unset. `--recompile-raw` and the `PROSPER_GEOM_PROBE` rebuild both re-derive them
before recompiling; a plain replay of stored SPIR-V uses the modules exactly as captured, which is
the point of a plain replay. If you are comparing a replay's vertex interface against the live
renderer's, use one of the two that re-derive.

**The two graphics shader dumps produce opposite things, and the flag names have misled an
investigation before (#3372).** `--dump-shader DRAW:vs|fs PATH` writes **prosper's recompiled
SPIR-V**; `--dump-shader-raw DRAW:vs|vs-main|fs PATH` (capture v19+) writes **the guest's raw
RDNA2 words** that fed it, suitable for `shader_inspect`. The `-raw` suffix means the same thing
it does in the `--dump-compute` / `--dump-compute-raw` pair: the recompiler's input rather than
its output. `--dump-realized-shader` remains accepted as an alias for `--dump-shader-raw`.
`DRAW` is the semantic ID printed by `--inspect-only`, as it is for the probes above.

The VS/FS streams use the same content-addressed 64 KiB-per-stage,
64 MiB-total store as failed-shader diagnostics. Captures v1-v18 remain readable; because they did not retain
realized-stage source identities, this command reports the raw stream as unavailable instead of guessing.

`PROSPER_SHADER_DUMP_SUCCESS=DIR` is honoured **only in the modes that recompile**. A plain replay
runs the capsule's stored SPIR-V and recompiles nothing, so nothing calls the hook and the
directory stays empty — which reads as “that program never compiled”, the trap
`src/gpu/diagnostics/AGENTS.md` warns about. `--recompile-raw` and `--retry-failed-*` **do**
recompile, through `compute_recompile.hpp` → `gpu::recompile_compute_shader_cached`, which
calls the hook on every exit path, so the variable works under those. `gpu_replay` warns on
startup when the variable is set and the invocation will not reach it. For one shader by draw, use
the per-draw flags above.

Selected draw ranges and ordered prefixes write the BMP at the final selected draw target's extent when
the returned RGBA byte count confirms that native size. Presentation-scaled replays retain the capsule's
top-level extent, so a recorded native target cannot mislabel a deliberately scaled pixel buffer.

### Failed operations

Capture v7 and later retain bounded diagnostics for draws and dispatches that semantic PM4 ordering contains but the
executor cannot realize. `--inspect-only` prints the failure reason, decoded target/pipeline or compute-launch
state, every referenced stage address, resource-table presence/count, descriptor issues, recompile coverage,
and the first rejected opcode/format at its exact dword PC. It also prints the raw RDNA2 content hash, byte
count, and whether the retained stream reached `s_endpgm`.
Capture v58+ also retains positive `instances=` values for failed draws. This distinguishes,
for example, a four-vertex draw with 32 instances from a four-vertex draw with one instance;
it does not establish how the merged guest shader dispatches waves or workgroups.

`--dump-compute-raw N PATH` writes the **guest RDNA2 stream** of a *realized* compute — the input the
recompiler saw, where `--dump-compute` writes its output. Use it to ask whether the guest uses an
instruction the emitted SPIR-V does not contain:

```bash
gpu_replay --inspect-only --dump-compute-raw 29 /tmp/cs.bin /tmp/submit.prgcap
llvm-mc -arch=amdgcn -mcpu=gfx1030 -disassemble -show-encoding < <(hexdump-of /tmp/cs.bin)
```

`--inspect-only` also prints each image resource's guest `dim` and `srgb`, and a realized compute's
captured `native-storage-formats` mask. Compare those with the raw instruction's dimension when
investigating a native-storage refusal; width, height and depth alone do not identify the view type.

Two things to know. **Pass `--inspect-only`** unless you want a full Vulkan replay as well — the flag
does not by itself select a non-rendering mode. And its precondition is *weaker* than the `raw=` column
in `--inspect-only` output: that column reports whether the capture retained a raw stream for a
program, while this flag needs only a valid `raw_shader_index` for the selected compute, so `raw=no`
elsewhere does not mean the dump is unavailable. It fails closed — a capture with no retained stream
says so and exits 2 rather than writing a truncated file, and the `fclose` is checked, so a full disk
cannot produce a "dumped" line over an empty file.

`--dump-failed-shader FAILURE:STAGE PATH` writes that raw stream for `shader_inspect` or a focused recompiler
fixture. Both indices are the zero-based values printed by `--inspect-only`; they are not draw indices. Each raw
stage is fault-safely read once, content-deduplicated, capped at 64 KiB, and stopped at the first decoded
`s_endpgm`/unknown instruction or the cap. Total failed-stage data is capped at 64 MiB, diagnostics cannot
outnumber semantic operations, and every reference/hash is validated while reading. Captures v1-v6 remain
readable and print `failure-diagnostics: unavailable (capture predates v7)` rather than inventing evidence.
An indirect compute dispatch whose argument producer failed remains explicitly unrealized with an unknown/zero
launch, but current runtime capture enriches that failure from its retained register snapshot so the exact raw
compute program and descriptor metadata remain inspectable and dumpable. It does not invent the missing launch
specialization; failed-compute retry still requires a later capture whose dispatch arguments were resolved.

`--dump-failed-resource FAILURE:STAGE:BINDING PATH` writes one resource's captured bytes from a
failed stage, when the opt-in failed-input snapshot retained them. The selector names the zero-based
failure and stage plus the resource binding printed by `--inspect-only`. It exits 2 without touching
the output if the binding is absent, ambiguous, metadata-only, or extends past the readable blob prefix.
These are **capture-time input
bytes**, not a rendered result; this terminal command cannot be combined with replay or inspection.

`--retry-failed-stage FAILURE:STAGE` reruns one retained stage through the current recompiler with its exact
captured resource table. For split vertex programs, `--retry-failed-chain FAILURE` instead reconstructs the
first two retained vertex stages as one prolog/main chain and calls the production chain recompiler. Both modes
exit successfully only when SPIR-V is produced and avoid Vulkan rendering, so they are the fast feedback path
after a translator change. Chain retry requires the exact resource metadata added in capture v35 and rejects
older or incomplete resource diagnostics explicitly. Capture v60 additionally retains the failed
draw's vertex LDS allocation, pixel-input mapping, and position-capture selection; chain retry
prints `config=captured` when those inputs were available at the live compile. Older captures and
failures before that configuration was resolved still print `config=defaults`, so their refusal is
only an offline boundary. Even a captured-config retry proves compilation, not guest execution or
correct pixels. Capture v61 also retains the failed fragment stage's system-input mapping and PS
wave width. Standalone fragment retries reconstruct the interpolation layout from those settings
and v60's pixel-input mapping. They print `fragment-abi=captured` when this is available, or
`fragment-abi=unknown/defaults` for older captures and early failures. A captured ABI does not
prove that resource bytes were observed at the draw instant or that the resulting pixels are correct.
Failed compute retry additionally requires capture v42, which
retains the exact launch dimensions, user SGPR values, wave/LDS state, and subgroup/storage specialization used
by the rejected translator invocation. Older or incomplete failed-compute diagnostics are refused explicitly;
the tool never substitutes default compute ABI state.

Capture v8 adds persistent depth/stencil checkpoints. Each seed stores the renderer's complete guest cache
identity (depth/stencil read/write bases, HTILE base, extent, and D32/D32S8 format), independent depth/stencil
validity, and raw valid-plane bytes. Counts, extents, formats, duplicate identities, per-plane lengths, and a
1 GiB total are validated before allocation or Vulkan upload. Captures v1-v7 remain readable with zero DS
seeds. `--inspect-only` prints every seed's identity, validity, byte counts, and content hashes.

Compute selectors use the realized compute index printed by `--inspect-only`; v39 also prints `raw=yes` when
that dispatch has complete current-translator replay state. The resource selector is
`COMPUTE:BINDING`; it writes the captured pre-dispatch storage-buffer bytes, while `--dump-compute` writes
the exact specialized SPIR-V executed by replay (the rebuilt module when combined with `--recompile-raw`).
`--dump-post-compute-resource COMPUTE:BINDING PATH` instead executes the retained mixed-operation prefix
through exactly one selected realized dispatch, waits for its Vulkan writeback, and writes the selected
storage buffer as exact descriptor bytes or the selected storage image in descriptor-visible linear texel
order. It rejects an ambiguous operation selector, a failed prefix dispatch, or a selected dispatch that did
not execute exactly once. The diagnostic keeps the captured seed separate, snapshots the selected binding
immediately before its dispatch, and prints immediate-before to synchronous-after raw/backing and linear
hashes; R11G11B10F images also report finite, zero,
greater-than-one, infinity, NaN, range, and mean counts. `--require-post-change` makes an unchanged
descriptor-visible linear hash fail, while `--expect-post-hash HASH` requires an exact post-dispatch
raw/backing hash. Those gates prove the requested execution and observation lever moved; the output file
itself is always linearized, not tiled.
This mode initializes Vulkan and is not an inspect-only command.
`--dump-post-compute-resource-unverified COMPUTE:BINDING PATH.unverified` is a separate,
explicit diagnostic for a capture whose prefix has failed dispatches. It still requires the
selected dispatch to execute exactly once and succeed, but writes its linear output even when
earlier dispatches failed. The `.unverified` suffix is mandatory and the log prints the failed
prefix count. Its bytes can show where an offline replay diverges; they cannot establish that the
guest's complete preceding computation or the live presented frame was correct. The strict flag
above keeps refusing such a prefix.
`--compute-only N` retains just that realized dispatch and
its captured resources, making a driver or recompiler failure deterministic without running unrelated draws
or dispatches. `--override-compute-spv N PATH` replaces that dispatch's module after capture materialization;
the input must be a 20-byte-to-16-MiB SPIR-V binary with the standard magic word. Overrides intentionally
disable the capture pixel oracle and are for differential diagnosis, not correctness evidence.

Validated tiled 1D/2D storage upload/writeback runs by default. Setting
`PROSPER_DISABLE_COMPUTE_TILED_2D_STORAGE=1` restores the old skip for an explicit replay A/B. Use a bounded
capsule and the compute-only selector when localizing a host Vulkan compiler or execution failure. With
`PROSPER_COMPUTELOG=1`, replay identifies whether failure occurred while
creating the pipeline, submitting it, or waiting for the dispatch.

For a long live run, `PROSPER_COMPUTELOG_CODE=0x...` and
`PROSPER_COMPUTELOG_SIZE=N` restrict before/after hash diagnostics to dispatches matching the configured
program address and storage-buffer byte size. Either filter may be used alone.

`--dump-rtt-seed ADDR PATH` writes one serialized temporal color surface as an inspection BMP. RGBA8
seeds retain their bytes; RGBA16F seeds are clamped to 0..1 and converted to RGBA8 for viewing. The address
is the `guest_addr` printed by `--inspect-only`. This exposes the input to operation zero, not the surface after
the selected submit executes, and the inspection conversion is not a pixel oracle for HDR values.
`--dump-rtt-seed-raw ADDR PATH` writes the same seed's serialized texel bytes without BMP conversion or
channel loss. Its byte length and format are printed; interpret the bytes using that format and extent.
This is useful for alpha and HDR values that the BMP cannot preserve. It is still an input seed, not a
readback after any operation. It refuses combination with `--override-rtt-seed`, which would otherwise
replace the captured bytes before the dump.

For a normal live GPU-target path, `PROSPER_DUMP_PERSISTENT=ms:N` opens a three-callback
readback window. `PROSPER_DUMP_PERSISTENT_EXTENT=WxH` limits it to retained images of that size
and applies the selected-readback budget; it can be combined with
`PROSPER_DUMP_PERSISTENT_ADDRS=0x...`. An exact guest address can move between launches, so an
extent is the more reliable selector for a cross-run comparison. The converted BMP is an
inspection view; the log also reports raw nonzero bytes and the first nonzero texel.

Live `PROSPER_FS_SPV=PATH` can be restricted by `PROSPER_FS_SPV_MATCH=ORIGINAL.spv` (exact
recompiled words), and then by `PROSPER_FS_SPV_GUEST_ADDR=0x...`,
`PROSPER_FS_SPV_TARGET_ADDR=0x...`, or `PROSPER_FS_SPV_TARGET_DIM=WxH`. Each added selector
must match; malformed selectors disable the file override. A program may write several targets,
and a target may move between launches, so the `[fs-match]` application log and a visual control
are both needed before attributing an output change.

Live runs can narrow intermediate-target dumps with
`PROSPER_DUMP_RTGROUPS=<min-nonzero-bytes> PROSPER_DUMP_RTGROUPS_ADDR=0x...`; since #2680 the address is matched against **every MRT slot**, not only slot 0 (the report names which slot matched, and the dumped pixels remain slot 0's). Only a target whose guest base
matches the optional address filter is written. A sampled-texture filter A/B uses
`PROSPER_TESTTEX_FILTER=linear|point` together with `PROSPER_TESTTEX_DRAW=N` and/or
`PROSPER_TESTTEX_BINDING=B`. It changes only the matching descriptor's minification and magnification filters.
These environment variables are localization probes, not fixes, and their output must not replace an unmodified
regression oracle.

Every user-facing `DRAW` selector (`--draw`, `--dump-resource`, `--dump-shader`,
`--override-resource`, `--dump-shader-raw`, `PROSPER_GEOM_PROBE`, and `PROSPER_FS_TAP`) uses
the stable semantic draw ID
printed as `draw[ID]` by `--inspect-only`. The adjacent `item=I` is only the compact realized-vector offset;
it can differ after an unrealized draw and is never a selector. Mixed `operation[N]` ordinals remain a separate,
explicit namespace used by `--through-operation`. Replay restores serialized render-target seeds before
operation zero and uses owned resource memory; it must not dereference original guest mappings. Bundle
operation sources are semantic draw IDs and may contain holes; tooling resolves them through each realized
item's `draw_index`, never as offsets into the compact draw vector.

`--override-resource DRAW:vs|ps:BINDING PATH` replaces exactly one realized draw's captured
resource span in memory. The file must have exactly the selected resource's captured byte count.
The tool clones the selected stage table and owns the replacement separately, so other draws that
share a table or content-deduplicated backing remain unchanged. The replacement is owned by the
cloned table itself (`ShaderResourceTable::owned_diagnostic_data`), so it stays valid for as long as any
copy of that table does. It prints the draw, stage, binding, guest address, size, and stable
original/replacement hashes. Combine it with `--inspect-only` to prove the replacement was installed
without initializing Vulkan; the selected table's normal `hash=` field will equal the reported
`new-hash`. On a single capsule a rendering replay still enforces the capture's output oracle, so add
the explicit `--allow-mismatch` diagnostic option when an intentional input change is expected to
alter the final image.

### With `--bundle`

The override applies to the one submit that owns the selected draw; every other submit replays
untouched. The bundle path skips the output oracle automatically once an override is applied, because
the oracle describes the unmodified frame — without that, an override that genuinely changed the image
would exit 1 while one that changed nothing exited 0. `--allow-mismatch` now also takes effect here
(it was previously accepted and ignored on this path), so it can be used to waive the oracle without
an override.

The waiver deliberately does **not** cover an empty result: a replay that produced no image at all is a
genuine failure rather than an expected difference, so it still exits 1 and is not absorbed by the
override.

**`--override-submit N` should normally be passed.** Draw indices REPEAT across submits, so a bare
`DRAW:stage:BINDING` selector matches several; without the flag the FIRST match wins and the tool
reports how many others it saw. `--override-submit` names the submit, and a selector that fails to
resolve there is then an error rather than a silent skip.

The bundle path refuses two combinations, for two different reasons. `--bundle-ds-summary` and
`--bundle-find-ds` always return before any submit is replayed, as do `--bundle-compact` and
`--bundle-extract-submit` **when no output path is given** — there the override would be silently
ignored. (With an output path those two replay normally and the override is honoured.)
`--bundle-final-capsule` is refused on separate grounds: it exports a capsule later runs treat as an
oracle, and baking a deliberately falsified input into an oracle would corrupt every future
comparison against it.

**Read the warnings before comparing two arms.** An applied override is not the same as an override
that could have mattered, and three separate conditions make a comparison void while still printing a
confident `[resource-override]` line:

| warning | meaning |
| --- | --- |
| `... is a seeded RTT / seeded depth-stencil / renderer-produced target` | the renderer binds its own image for that address and may never read the overridden bytes. `renderer-produced` means an earlier submit in this same bundle wrote it |
| `the replay produced no IMAGE result` | the run produced no image in any channel. The per-submit `bundle-submit=… hash=` lines are still comparable |
| `the overridden draw is NOT in this submit's executed prefix` | `operation_limit` truncated it out |

Each of those makes an unchanged result **VOID, not negative**.

A separate `[gpureplay] note: submit N (draw M) emitted 0 output bytes of its own` is a **note, not a
verdict**. A submit with no image of its own can still reach the result through renderer-owned targets
a later submit samples — that is what a bundle is for — so it does not make a comparison void.

`--override-compute-resource N:BINDING PATH` provides the matching dispatch-scoped operation for
compute replay. The file must exactly match the selected captured span. The tool clones only compute
N's resource table, owns the replacement bytes, and reports the original/replacement hashes, so a
shared sibling dispatch remains untouched. Pair it with `--compute-only N` to reproduce a data-dependent
shader failure without executing unrelated operations; like a SPIR-V override, this is a diagnostic input
change and disables the capture pixel oracle.

`--draw-with-compute-prefix` retains every compute operation before the selected draw while discarding the
other graphics draws. This isolates geometry whose vertex/indirect buffers are produced earlier in the same
submit without losing those producers. Plain `--draw` intentionally remains the cheaper graphics-only path.

`--through-operation N` executes the inclusive mixed graphics/compute/DMA prefix `0..N`, preserving operation
order and all earlier work. Prefix output uses the last executed draw target's native dimensions. Use it with
a hash-verified seeded final capsule for fast composition bisection; unlike `--draw`, it does not discard
DMA copies, compute dispatches, or earlier draws.

`--output-target-after OP:ADDR` executes that same inclusive prefix, then reads back exactly the
render target written at guest address `ADDR` by semantic operation `OP`:

```bash
tools/gpu_replay --output-target-after 6:0x2011800000 capture.prgcap resolved.bmp
```

For a float target it also prints `non-finite texels: N of M` with the first of them. One NaN is
black on screen and a blur spreads it into a disc, so to find where black dots come from, walk the
operations back to the first target whose count is not zero.

The image is an RGBA8 picture of the target, available for **every** capture format (single-channel
formats render as gray, two-channel as R/G with B = 0; #3765). A picture clamps to 0..1, so for
values add `--native-texel X,Y` (repeatable). It prints the named texels of that same target in
its native type with raw bits, at any size, e.g. inside and outside a defect region on a 4K HDR
buffer. A point outside the extent is reported rather than dropped, and the flag without
`--output-target-after` is refused. Targets of at most 64 texels also get their first texels printed
this way automatically.

Selection is a write proof, not an address lookup. Ordinary draw attachments require a nonzero
effective write mask. A fixed-function `CB_COLOR_CONTROL.MODE=RESOLVE` instead names raw color1 as
its destination despite its zero shader mask; raw color0 is the resolve source and is rejected as
an output. The selector retains and verifies operation, semantic draw, attachment slot, address,
extent, and exact raw/backend Vulkan format at readback. It fails visibly and distinctly for an
invalid operation, a non-draw or unrealized operation, an address that operation did not write, an
incomplete target identity, or an unavailable/mismatched retained version. This is the appropriate
probe when `--through-operation` publishes a different last draw target than the intermediate
surface being investigated. With `--bundle`, the operation/address selector applies only to the
final submit left after `--bundle-tail` / `--bundle-through-submit`; retained predecessor submits
execute completely, while that final submit stops at the requested inclusive prefix. Existing
bundle intermediate/output selectors are mutually exclusive because they name a different output
policy.

**Always read `target=` before comparing two cutoffs.** Because prefix output follows the *last executed draw
target*, adjacent cutoffs can render two completely different buffers, and comparing them then looks like one
surface changing. The render summary names the surface it selected:

```text
[gpureplay] output=1920x1080 target=0000003083db0000 draw=88 bytes=8294400 hash=…
[gpureplay] output=3840x2160 target=00000030867e0000 draw=90 bytes=33177600 hash=…
```

Differing `target=` values mean the two images are **not like-for-like** and no conclusion may be drawn from
their difference. `target=capture` means the extent came from the capture's presentation metadata rather than
a draw, so no single draw target describes it. This exists because #1486's "exact corruption boundary" was
derived from exactly such a pair — a 1920x1080 post-process input versus the 3840x2160 graded scene — and the
resulting hypothesis shaped two sessions of work before the extents were noticed.

`--draw-steps PREFIX [--draw-steps-every N] [--draw-steps-target WxH]` is the **visual bisection** primitive —
the fastest way to localize a composition defect (a black quad, a lost layer, a wrong-blended overlay) to the
exact operation that introduces it, with **no oracle screenshot**. It renders the `--through-operation` prefix
for each operation-step and dumps a numbered BMP filmstrip (`PREFIX_op<N>.bmp`) plus a per-step log line:

```
[draw-step] op<=N WxH nonzero-px=… visible-px=… hash=… -> path
```

Scrub the filmstrip (or the log's `visible-px`/`hash` columns) to the first step where the defect appears, then
`--through-operation` / `--draw` around it for the precise draw and `--graph` + `--dump-resource` for what it
samples and why. `--draw-steps-every N` sets the step size (default auto ≈ total/30, a ~30-frame contact sheet);
narrow it to 1 near the divergence. `--draw-steps-target WxH` restricts dumps to steps whose prefix actually
renders that target (matched on the real pixel count) — use it to watch one surface, e.g. the `3840x2160`
scanout, build up instead of every intermediate render target. Prefer `visible-px` (RGB-nonzero pixels) over
`nonzero-px` as the on-screen-content signal: a fully-opaque black frame is ~25% `nonzero-px` from the alpha
channel alone, but `visible-px == 0`. Steps use mixed semantic **operation** indices (like `--graph`/
`--through-operation`), not realized `--draw` indices.

`--prepend` materializes and executes one earlier capsule in the same renderer instance before the consumer.
Its rendered targets take precedence over consumer RTT seeds at matching addresses; unrelated seeds are still
restored. The tool rejects a predecessor whose submit number is not earlier. A changed image proves that the
consumer sampled the retained producer output, but it does not prove faithful closure: graph the predecessor
and continue if it also has temporal leaves.

`--bundle` reconstructs each captured submit through the normal versioned validator, executes them in
ascending order through one renderer instance, and releases each materialized submit before the next.
The summary reports logical versus unique bytes, per-submit output hashes, and every temporal image leaf.
A bundle can carry a note saying that nothing ties its screenshot to one of its submits; the tool prints it
as a warning. A `gpu_replay` older than that note refuses such a file with `bundle manifest size mismatch`:

- `stop=included-producer` names the earlier bundled submit whose target matches the leaf's resource
  contract.
- `stop=initialized-seed` means serialized RTT pixels establish the version without another submit.
- `stop=configured-bound` means the earliest bundled submit still needs older history.
- `stop=unresolved-producer` means a later submit has no matching earlier bundled target; a contiguous
  bundle should not produce this and the capture/replay evidence is incomplete.

A successful replay with `configured-bound` is an explicitly partial closure, not a faithful pixel oracle.
Bundle files use `.prgbundle`, contain title-derived data, are gitignored, and must not be committed.

The dependency graph follows the renderer's resource contract rather than treating every overlapping byte
range as interchangeable. Reflected compute descriptors contribute only their proven read and/or write
access; legacy or unreflectable modules retain the conservative read/write fallback. Image producers match a
consumer's exact programmed guest base, while buffers and `DMA_DATA` retain byte-range overlap. A programmed
color attachment is a producer only when its resolved target write mask is non-zero. These rules keep bundle
closure from inventing temporal leaves for write-only compute outputs, neighboring image allocations, or
disabled MRT slots.

`--bundle-tail N` replays only the latest `N` manifests while retaining the bundle's exact shared resource
dictionary. Use it when lifetime evidence proves that earlier submits cannot be target producers; the first
replayed submit becomes the explicit configured boundary and its graph must still be inspected for leaves.

`--bundle-intermediate-through-target WxH` stops each non-final submit after its last realized draw to that
target extent. It avoids rendering later presentation/UI passes when timeline and dependency evidence proves
that only the named target family crosses submit boundaries. The final submit remains complete. Replay aborts
if an included temporal image leaf has another extent or an intermediate submit has no matching draw. This is
an evidence-gated optimization, not automatic dependency closure.

`--bundle-final-capsule PATH` snapshots the complete live color RTT and persistent Vulkan depth/stencil caches
before executing the final submit and writes them as seeds in a standalone current-version capsule. Capture v9
introduced the base-level depth of every 3D image resource; v11 also retains each image T#'s GFX10 DCC flags,
block-size fields, and metadata address. Version 12 captures the exact DCC control-surface bytes for the
validated single-sample/base-level SW_64KB_R_X layout; metadata-only and older capsules keep their absence
explicit. Version 13 tags every temporal color RTT seed as `rgba8` or `rgba16f`, preserving its native byte
width through standalone replay while reading v1..v12 seeds as the historical RGBA8 default.
Version 14 appends address-backed `DMA_DATA` records with exact source and destination identities, selector
domains, byte counts, PM4 order, and content-addressed endpoint blob references. A supported
memory-to-GDS record (`dstSel=1`, `srcSel=3`, address source) binds its destination to a complete pre-submit
64 KiB GDS snapshot even when that submit has no compute table; a later compute consumer aliases that same
owned instance. Metadata-only capsules retain the record with both payload backings explicitly unavailable.
Unknown selector directions remain fail-visible rather than replaying state that live execution rejected.
Guest-memory copies still invalidate renderer caches for the guest destination range; GDS offsets never do.
v1..v13 capsules remain readable and do not invent DMA operations.
Version 37 appends each realized compute module's required subgroup size. A non-zero value recreates the exact
`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` plus full-subgroups contract used by live rendering;
inspection reports it as `subgroup=32` or `subgroup=64`. This lets captures retain native-wave compute modules
instead of recompiling a different portable emulation solely because capture is armed. Older capsules default
to `subgroup=0`, and replay fails visibly when a host cannot satisfy a captured native contract. Native lowering
defaults to one guest wave per workgroup; `PROSPER_NATIVE_COMPUTE_MULTIWAVE=1` enables the exact experimental
multi-wave contract and records it the same way.
Version 38 extends the append-only RTT-seed format enum with native `r8` and `r32ui` surfaces. Capture now
validates every CPU mirror against the surface's current extent and bytes per pixel, materializes an
authoritative GPU-only target before export, and never labels an unsupported or stale scalar surface as
RGBA8. Version 37 and older capsules retain their existing enum values and byte layout.
`--inspect-only` reports the RTT format and the planned/captured byte counts, non-zero and unique-byte counts,
first control word, and content hash. A software DCC decode is still not inferred. The capsule's standalone
output must match the bundle's final hash before using it for fast `--draw`, operation-prefix, resource, or
shader experiments. Export validates every surface and fails when a required temporal color surface is absent;
it never substitutes zero pixels. The file is installed only after the source final submit renders, and embeds
that output byte count/hash as its replay oracle. A legacy pre-v7 manifest with unrealized operations is migrated explicitly to
`Unknown` failure diagnostics with the original operation kind/source/order, so the current writer remains strict.
The DS snapshot uses transfer barriers to return every image to depth/stencil-attachment layout before the final
bundle submit executes; equality therefore also checks that readback did not perturb the source run.

`--bundle-extract-submit N PATH` materializes one run-local submit manifest as a normal capsule and exits
without Vulkan when no image output is requested. Use it to inspect, graph, or validate the exact predecessor
whose frontier or cache behavior is in question.

`--bundle-find-ds ADDR` scans only the compact submit manifests and reports every submit whose depth/stencil
read or write bases match `ADDR`, including draw range, target extent, depth-test/write counts, clear count,
and compare-op bitmask. It does not reconstruct resource payloads or initialize Vulkan. Use it to establish a
guest DS surface's lifetime before expanding a replay window or changing cache behavior.

`--bundle-ds-summary` scans every depth/stencil-active draw and groups it by the renderer's current guest
identity tuple (depth read/write plus stencil read/write bases). It reports lifetime, target extents,
test/write/clear totals, mixed-identity passes, anonymous passes, and identity transitions for each color
target. The query is manifest-only and can be combined with `--bundle-tail N`. Use it before changing cache
identity or invalidation rules: a mixed pass proves the one-attachment backend is collapsing state, while a
stable identity with no clear keeps the investigation focused on backing-memory/HTILE lifetime.

`--legacy-htile-before-stencil` is an explicit migration diagnostic for the preserved pre-v6 Dead Cells
closure. Capture v5 did not serialize `DB_HTILE_DATA_BASE`; that run's allocations and later v6 captures
prove its HTILE block is exactly 64 KiB before stencil. The switch supplies only that missing cache identity
so compute-write invalidation can be A/B tested against the immutable closure. Current captures retain the
real register and must not use this layout inference.

`--bundle-compact PATH` writes a validated copy containing only resources and chunks reachable from retained
submit manifests. It is useful after a rolling semantic capture; with no image output argument, compaction
exits without initializing Vulkan. Combine it with `--bundle-tail N` to write a compact suffix bundle.

`--bundle-zero-boundary` is an A/B diagnostic. It supplies transparent RGBA pixels for unseeded temporal
image leaves at the oldest bundled submit, labels them `diagnostic-zero-seed`, and leaves the bundle unchanged.
It can disprove stale guest backing versus zero initialization as the cause of a mismatch, but it is not a
faithful replacement for the missing producer history.

## Current Dead Cells reference

The preserved #608 playable closure selects exactly 90 semantic draws with the 738x420 pass at draw 79..81. Its
retained submits 18,165..19,047 represent 158.94 GiB logically and 739 MiB uniquely, resolving all 1,764 temporal
image dependencies. Its original pre-#611/#615 replay hash was `5759c125812154dc`; absolute hashes from that old
renderer revision are historical, while source/capsule equality remains the checkpoint invariant.

On current code, normal #611 invalidation produces `fac9ca4cbbba8196` from both the full bundle and standalone
v8 capsule. With `PROSPER_DS_GUEST_WRITE_INVALIDATE=0`, the exact stale-depth A/B produces
`535256588b67a536` from both paths and byte-identical BMPs. The self-contained capsule holds 12 RTT surfaces,
one valid 642x362 D32S8 depth plane (929,616 bytes), the effective invalidation/legacy-HTILE settings, and its
33,177,600-byte output oracle; standalone replay takes about 3.3 seconds instead of roughly 24 minutes. A
tail-two negative control remains `71b84bdfae53933c` in both bundle and capsule because its two color frontiers
are explicitly bounded. This closes #569 without hiding an incomplete history boundary.

Manifest scanning shows the same 642x362 depth address in all 883 submits, always with LESS_OR_EQUAL
tests/writes and never a draw/register clear. Timeline-v5 backing hashes and writer provenance resolved the
hardware boundary: supported compute program `0x401aec200` fills the exact 32 KiB HTILE allocation with
`0xfffffff0` before the scene draw span. The live backend invalidates overlapping persistent DS entries on guest
GPU writeback (#611); capture v8 preserves the state exactly when an investigation deliberately disables that
invalidation.

For new routed captures, timeline v6 replaces that historical endpoint with 91..94 semantic draws, exactly
8 dispatches, and the 636x420 pass at draw 77..85. `gpu_timeline --signatures` derives the conjunction, and
`--select` proves it has no splash/menu/loading or adjacent-index matches before capture.

The #594/#595 gameplay capsule at submit 18,750 has two external 642x362 temporal versions. Timeline-v4
full-run aggregation shows that both surfaces begin around submit 17,400 in current runs and are rewritten
about 1,200-1,350 times before the selected submit. Their first observed graphics writers have programmed
clear state, color mode 0, target mask `0xf`, and color format 10. These are raw register observations, not
proof that hardware performed an implicit clear. Resource addresses, submit numbers, and semantic operation
ordinals vary between runs; recompute them and never hardcode them into renderer behavior.

A same-run depth-16 bundle for submits 18,735..18,750 resolved all 30 internal temporal edges and reported
exactly two 642x362 leaves at the configured lower bound. Content-defined dedup stored 2.883 GiB of logical
capsules in 166.3 MiB (5.8%). No initialized RTT seed appeared in that window, and even/odd depths alternate
between the dark and overbright failure. Supplying transparent zero to those two lower-bound leaves produces
the same final hash (`62a46f15efa52a26`) as unseeded replay, so stale guest backing versus transparent
initialization is not the cause in this window.

Bundle v2 stores exact resource versions in a global content-defined chunk dictionary. On a fixed 1,200-submit
full-state run it folded 122.97 GiB of logical capture data into 301.1 MiB in 169.4 seconds. Reuse is proven by
hash plus byte equality; mutable versions are never reused from address identity. Linux capture reads use
fault-safe `process_vm_readv` rather than per-page pipe probes.

A timing-independent semantic run retained a rolling 1,400-submit window and selected run-local submit 23,350.
The two 642x362 surfaces first appear one submit earlier. Compacting to that exact two-submit suffix stores
142.6 MiB; replay resolves both temporal edges with zero seeded, bounded, or unresolved leaves and finishes at
hash `112e7db0001791cc`. The image is the dark opening vignette with `HOLD Skip`, not playable gameplay, so
extent plus 80 draws is still too broad. #608 tracks a stable playable checkpoint and first bad composition.
