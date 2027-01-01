# `diagnostics` — observation only

`arbitrary_placeholder.cpp` implements the compiler-owned output observer port. It forwards
only selected-program/read-site counts to `diagnostics/perf/arbitrary_placeholder`; it returns
no value, changes no compiler fact and supplies no switch or guest input.
`missing_register_reads.cpp` does the same for reads of registers without a value,
`readfirst_sites.cpp` for `v_readfirstlane_b32` results that may differ between lanes, and
`float_mode.cpp` for launch FLOAT_MODEs the module could not declare.

**Nothing here is on a rendering path AT DEFAULT SETTINGS**, and that is the intended property:
with nothing armed, code in this folder can be removed or rate-limited without changing a single
rendered pixel.

**Four entries break the stronger form of that rule and you must know about them.**
`compute_parent_walk_suspicious()` in `compute_parent_walk.cpp` reaches the site in
`execute/gpu_executor.cpp` that prints `[compute-parent-walk] DIAGNOSTIC-ONLY skip suspicious`
and then **does not run the dispatch** — grep `DIAGNOSTIC-ONLY skip suspicious`, which is unique
in source. Do not extend it with the next word: the C++ literal is wrapped across two lines
there, so the longer form matches nothing. It is env-gated, so a default boot is unaffected, but an armed run is not
merely observing. `compute_parent_walk.hpp` states this boundary; do not read the folder name as a
guarantee.

`draw_program_skip` is the second, and it is deliberate rather than incidental: armed with
`PROSPER_SKIP_DRAW_PROGRAM=0xADDR`, the live renderer withholds every draw using that shader program
from the GPU. It is the graphics counterpart of `PROSPER_COMPUTE_SKIP_PROGRAM`, and it exists
because a draw that hangs the device cannot be studied any other way — the context is gone before
any other instrument reports. Unset, it costs one `empty()` test per draw and changes nothing.
`draw_program_skip.hpp` states the four limits a reader of a skipped run cannot see in the output;
read them before quoting a result. Its companion `PROSPER_DRAW_PROGRAM_CENSUS` is observation only.

`gpu_memory_budget` is the third, and it breaks a different half of the rule: it is **on by
default**, so unlike everything else here it executes on an ordinary boot with nothing armed, and
unlike everything else here it is wired into every shipped device allocation and free — the
renderer's included. It still changes no pixel: each wrapper is a pass-through plus a counter, and
the counters feed nothing but `fprintf`. That default is the entire point rather than an oversight:
it exists because this machine hard-froze five times under ordinary prosper GPU work and produced
three wrong published root causes, and a diagnostic that must be switched on is one nobody had
switched on for the run that mattered (#3533). `PROSPER_GPU_MEM_LOG=0` silences it.

The fourth default-path entry is `fence_build_journal`: it samples a label at packet build
time and retains diagnostic metadata. It does not validate or complete a guest fence.

The fifth is `dropped_image_descriptor`: default-on `[t8-dropped]` lines from the descriptor fold
(`resolve_dynamic_fetch_fold`) and `build_stage_table`'s texture publication. They print the words
of an image use the fold declined, once per (program, pc, reason), up to 64 sites a process. It
also hosts `fold_t8_decline_reason`, which is the fold's T# admission predicate itself, so the
reasons cannot drift from the decision. Editing it changes what the fold publishes. Printing
changes nothing the guest sees (#4700).

- `diagnostic_selectors` — choosing what to observe.
- `recent_guest_writes` — a ring of the last 65,536 guest writes prosper made, always on. It answers
  one question for a report about garbage in guest memory: did prosper write there, or the guest?
- `fence_build_journal` — default-on, bounded build-time label observations used by the command
  processor's diagnostics. It never rewrites a packet or completes a fence. Lookup requires a
  complete fault-safe eight-byte sample; unavailable and colliding replacements cannot expose
  a previous sample. Each direct-mapped slot has its own lock, with process-lifetime storage.
- `wait_producer_trace` — boot-pinned `PROSPER_WAIT_PRODUCER_TRACE` observes pending writers
  through modeled overlay and after-store notification. Known submit/queue fields come only from
  the real fold boundary; older deferred work and direct folds stay unknown. Immutable enqueue
  tags survive packet recycling and worker-context changes. Bounds are 4,096 tags, 64 labels and
  512 detail records with explicit truncation notices. This is not a queue scheduler or a proof
  of hardware visibility. Off, it takes cached guards plus one nullable pointer slot per write.
- `gpu_memory_budget` / `gpu_memory_budget_vk` — how many bytes prosper itself holds on each device
  heap, against that heap's size, with a peak. The split is deliberate: the first header is free of
  Vulkan types so it can be included anywhere, and the second carries the two wrappers every shipped
  call site uses, `allocate_device_memory` and `free_device_memory`. **Never call
  `vkAllocateMemory`/`vkFreeMemory` directly in shipped code** — an unwired allocation under-reports,
  and an unwired free never gives its bytes back, so the figure climbs and reads as a leak that is
  not there. `tools/vkmem_coverage.py` finds any site that has slipped past the wrappers and runs as
  the `vkmem_coverage` ctest case, because nothing in the compiler enforces the convention.
  Read the header's caveat before quoting a number: it sees **prosper's own allocations only**, not
  other processes, the compositor, or driver overhead, so on an integrated GPU — where the desktop
  shares these heaps — "prosper holds far less than the heap" is not evidence that an allocation will
  succeed. `VK_EXT_memory_budget` is the honest upgrade; since #3873 it is enabled when advertised
  and the texture-cache budget (`src/gpu/memory/`) reads it, but this instrument still counts only
  prosper's own allocations.
- `memory_placement_log` — `allocate_gpu_only_memory` / `allocate_gpu_only`, the call every
  GPU-only renderer allocation makes: gpu/memory/memory_type_select's candidates in order, retried
  on `VK_ERROR_OUT_OF_DEVICE_MEMORY` (#3897), plus default-on `[mem-placement]` lines — one per
  allocation class and memory type (so a class that later lands elsewhere is visible), a `FELL
  BACK` line when VRAM ran out, an `ALLOCATION FAILED` line when every type did — and the
  `gpu-memory-off-device` perf-alarm counter. The lines are observation; the choice and the retry
  are not. `NOT DEVICE_LOCAL` there is a discrete-GPU performance problem worth an issue. Its
  gated `PROSPER_GPU_MEM_FORCE_OOM` fails device-local attempts without calling the driver — like
  `draw_program_skip`, an armed run is not merely observing. Do not allocate a GPU-only resource
  any other way: a site that calls `allocate_device_memory` directly gets no fallback.
- `geometry_probe_arming` — whether `PROSPER_GEOM_PROBE` may answer at all: does the module the
  backend is about to hand Vulkan actually declare the transform-feedback capture? It is the
  worked example of the first standing caution below. Without it the probe armed on a shader it
  could not capture, read back a zero counter, and printed "the draw produced no primitives" — a
  wrong answer rather than a missing one, on a draw that did produce primitives (#3248). Note what
  it tests: the WORDS, not the environment variable that was supposed to have caused them. The env
  var says what was asked for; the two diverged.
- `gpu_breadcrumbs` / `gpu_breadcrumbs_vk` — `PROSPER_GPU_BREADCRUMBS`: where did the GPU STOP? A
  marker is written before and after every draw and dispatch (`VK_AMD_buffer_marker`, or
  `VK_NV_device_diagnostic_checkpoints`), and after a device loss the last markers that reached
  memory name the window of sites the GPU stopped inside, beside `VK_EXT_device_fault`'s own account.
  Off by default and free when off; **an unarmed run prints a one-line "not armed" hint on a loss**,
  not silence. The core is Vulkan-free and tested on synthetic streams; the emitter takes an
  injectable dispatch table because stock lavapipe exposes neither extension, so CI proves the
  emitter/resolver contract and **cannot** prove a real driver executes the writes before a hang.
  **A verdict is a WINDOW, not a culprit**: "started" and "finished" are different moments, ids are
  assigned in recording order (not submit order), and unmarked work (transfers, barriers, presents) is
  invisible. Read the header before quoting one. It exists because a loss names the submission that
  OBSERVES it, not the one that caused it (instrument trap 170).
- `gpu_labels_vk` — `PROSPER_GPU_LABELS`: a `VK_EXT_debug_utils` label around every draw and dispatch
  whose text is `format_breadcrumb_site`, **the same spelling a breadcrumb verdict uses**, so a
  RenderDoc/RGP marker can be matched to a `[gpu-breadcrumb]` line by eye. It is the command-label
  half of naming; `vk_object_names.hpp` is the object half and still names shader modules only. Off
  by default and free when off; an absent extension makes every call a no-op. Numbers and hashes only.
  Tested against recording entry points, so what is proved is what is recorded, not how a capture
  tool displays it.
- `compute_tree_watch`, `compute_parent_walk` — watching addresses and walking compute parentage.
  The address-list parser they share, `watch_list`, and the rate limiter `diag_ratelimit` live one
  layer down in `src/diagnostics/`, because the diagnostics layer uses them too.
- `compute_binding_watch` — stateless address-range matching and binding-row selection/dedup keys.
  The executor umbrella exports its value types and declarations; bodies compile once in the core.
  Environment parsing, reporting and process-lifetime dedup owners stay with their existing callers.
- `draw_program_skip` — naming a graphics shader program, to census it or to decline every draw
  that uses it.
- `refused_shader_dump` — on by default: each distinct refused shader (vertex, pixel or compute) is written once per run, with an index line naming its first unsupported instruction, into `refused_shaders_*/` under `PROSPER_CAPTURE_DIR`. Bounded and deduplicated by code hash, so it costs nothing on a clean run. `PROSPER_SHADER_DUMP` remains the unbounded opt-in.
- `compile_recording` — `PROSPER_RECORD_COMPILES=1` writes every program a run compiles, accepted or
  refused, with its compiler inputs into `recorded_compiles_*/`, in the refused dump's format. Harvest
  them (`tools/shader_inspect/recompile_corpus.py`) to check a recompiler change offline against the
  shaders titles draw with. Not for a run whose frame rate is quoted.
  A draw the **owned-wave gate** refuses is kept the same way (#4555). Nothing was recompiled for it, so the `first_bad_*` fields on its index line are only the generic coverage census and do not say why the draw was lost; the line ends in `refusal=<reason>`, which does, and the `[refused-shader]` line in the run log repeats it (#4580). That program is the one to run `shader_inspect --raw-wide-proof` on: the `dropped-draws` alarm files these drops under `shader-recompile/*`, and the first question is whether the program belongs on the owned-wave path at all.
- `refused_shader_inputs` — beside refused programs the dump writes `<stem>.inputs` (#4808, #4877).
  Compute schema 4 keeps the actual `ComputeShaderConfig`, resolved resource metadata, and bounded
  constant/vertex-buffer bytes, plus original dispatch initiator/packed thread-register/dimension
  knownness. Legacy compute schema 1 loads this raw launch state as unknown. Graphics schema 3
  records the actual direct-vertex, chained-vertex,
  fragment or NGG-shell compiler selector, exact input spans, ABI/config/float arguments, semantic
  choice reads and trip settings. The dumped code's association with a longer NGG compiler span is
  explicit. Physical producing GS/VS/PS register values have separate availability masks; they
  never manufacture shader entry SGPRs or draw admission. No producing draw means launch unavailable.
  A null table actually passed to the compiler is recorded as absent, not as missing capture authority.
  Owned compiler-readable bytes are capped at 256 KiB before graphics ownership copies; larger
  backing becomes opaque (`payload=omitted`). Only the first refusal's inputs are kept;
  `<stem>.input_sets` counts stage/code-hash input sets, including config and resource metadata,
  excluding buffer bytes and host addresses, bounded at 256+ with owner-local repeats. The index
  gains `inputs=<file>`. Replay with `shader_inspect <stem>.bin --inputs <stem>.inputs`: live,
  recorded replay and table-less answers precede `inputs-verdict match|differs|incomplete` (exit
  0/6/7). Missing required bytes, direct guest reads, source association, choices or terminal refusal
  evidence fail INCOMPLETE, never an empty-string match. Unconsumed physical draw state does not
  invalidate compiler replay. A draw refused before compilation has an explicit unavailable selector;
  it cannot be replayed as a fabricated invocation. Compute schemas 1/4 require the run's same
  compiler-choice environment/trip settings; graphics schemas 2/3 replay their recorded reads.
  Schema 3 keeps up to 512 bytes of terminal text outside the INCOMPLETE resource/config carrier;
  its 256-byte text ABI is unchanged. Legacy schema 2 remains readable, and an old truncated
  refusal stays INCOMPLETE. Longer new terminal text also remains explicitly INCOMPLETE. Older
  dumps have no sidecar. All guest bytes stay beside the private dump, never in the repository.
  A compute program that **recompiled cleanly and was then declined by the live backend** is kept too (#4808), with `refusal=backend-declined:<reason>` (the reason is the first decline's, `unrecorded` when the backend named none, e.g. a lost device). Those declines are the largest skip category, so they fill their own budget (`kBackendDeclinedDumpMaxPrograms`) and cannot use up the slots recompile refusals need, and a repeat is dropped from a per-thread key before the program is read.
- `shader_dump_filter` — `PROSPER_SHADER_DUMP_PROGRAM`, which narrows `PROSPER_SHADER_DUMP_SUCCESS`
  to named guest programs. It fails **open** where the skip selectors fail closed, and the header
  explains why: an empty dump directory reads as "that program never compiled".
- `link_list_census` — `PROSPER_DRAW_LINKSCAN`, a CPU-side census of the linked lists a graphics
  draw's scalar buffers contain, taken from the exact bytes prosper is about to upload. Observation
  only. It is the graphics counterpart of `PROSPER_COMPUTE_PARENTSCAN`, and the one thing to know
  before reading a result is the model it walks: **an out-of-range scalar buffer load returns
  architectural zero, and zero is a link, not an exit.** So an unpopulated (all-zero) pool is not an
  empty list — it is an infinite one, a self-loop at record 0 that no trip bound can end. The
  histogram is printed beside the walk because "the buffer is all zeros" and "the walk never
  terminates" are the cause and the symptom, and only the first is actionable.

Two standing cautions, both learned expensively:

- **Prefer instruments that detect their own invalidity.** A diagnostic that can fail silently will,
  and its silence reads as evidence.
- **A count is only as good as its population.** Know whether a diagnostic fires per dispatch, once
  per program, or only on some sub-population — several published figures were off by two orders of
  magnitude because the answer was assumed rather than read.

`draw_disposition`'s exit aggregate is a `RUN SNAPSHOT` with `quiescence=unverified` (#3973).
Its counters are loaded independently, and no reporting caller proves that CPU pass preparation
has stopped. In particular, prosper-app drains queue calls but leaves its guest thread unjoined.
A balanced snapshot does not prove completeness; `snapshot-delta` is an observed difference that
may include an in-flight pass or interleaved loads. Completed-pass `UNACCOUNTED` reports and the
`unaccounted-draws` performance alarm keep their existing accounting contract and are unchanged.

`lost_draw_programs` answers "which refused shader cost the draws?" at the end of every run, with no
switch: the `[lost-draws]` list, worst program first. `PROSPER_DROPPED_DRAW_CENSUS=1` prints the
same list during the run too, plus the per-target view. No list means that no draw was lost to a
refused shader. It does not cover draws lost over their resources or in the backend, and a crashed
run may end without it. The `dropped-draws` alarm counts every recorded reason, so ask that one whether a run
lost draws. `[draw-disposition] ... dropped=` starts at the renderer's pass loop; its
`lost-before-renderer=` is the count of frontend drops before that point.

`draw_constant_watch` (`PROSPER_WATCH_CONSTANTS`) logs chosen pixel shader constants each time they
change. Reach for it when a picture is black, faded or blown out and every pass before the last one
looks right: the game may be asking for exactly that.
If the constants are sane and a bundle replays correctly, `PROSPER_DUMP_DRAW_IMAGES=<w>x<h>x<d>:<ms>`
(`tests/fixtures/draw_image_dump.h`) writes the images the draw is really given: neither the bundle nor a
persistent dump shows a stale upload or a kept compute image that stands in for guest memory.

`vk_object_names.hpp` is the odd one out here and worth a line: it is not a census or a trace but a
naming shim, giving guest shader modules a `vkSetDebugUtilsObjectNameEXT` name so an external tool —
RenderDoc, RGP, the validation layer — identifies them by something a reader recognises instead of a
per-run handle. It lives in this folder because its audience is the same (somebody diagnosing a frame),
and it obeys the same two cautions: it resolves its entry point once, no-ops when the extension is
absent, and never propagates a failure, because a run that died for want of a debug name would be a
worse instrument than no names at all.

Refused compute inputs schema 9 retains an explicit private VGPR allocation separately from raw
RSRC1. Schema 8 and older remain unknown; neither serialization nor identity grants an allocation.

A refused pixel shader's `index.txt` line ends with `raster-state=[...]`, the draw's sample-related
registers (or `unwritten`). A graphics record whose compiler-choice trace this build does not read in
the recorded order is replayed again by setting name, and says so (`choices_diverged`); a trace with
two values for one setting stays incomplete.
