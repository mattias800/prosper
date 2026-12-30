# `prosper/tests/fixtures/` — shared harnesses and hand-built inputs

`native_parameter_load` observes the new scalar-memory lifetime of a former parameter entry word.
`native_fragment_buffers` supplies explicitly named readonly U32 storage to the fragment interpreter;
missing buffers remain poison, and declarations grant no data or resource ownership.

`native_parameter_tail` extends the native parameter fixture with the original saved-mask/SCC0
discard trailer. A genuine Input controls both colour and discard; an independent always-discard
module observes the attachment's clear value on the device.

`native_entry_exec_words` owns a counted-loop entry-mask witness, complete/partial raw
launches and word-level output expectations. Inactive guest lanes preserve distinct old
register data; absent workers retain the output sentinel.

`native_pixel_parameter` owns the LLVM-assembled entry/interpolation/reused-SGPR program.
`native_fragment_spirv_oracle` executes unmodified native fragment modules through the integer
VM with explicit location/builtin words and defined outputs. Its fixed READLANE witness declares
a complete active native subgroup; fixed-lane shuffle and ballot are supported. Other
collectives, partial or divergent subgroups and missing resources fail. It supplies no quad/raster packing authority.
The device witness uses real rasterized inputs.

`gta5_compute_cfg_fixture` keeps the complete frozen pc232 program and its separate, explicitly
owned 4,152-worker partial-launch contract. The launch words are authored fixture inputs; they
are not represented as recovered game packets or full-wave authority.

`allocated_movrels` owns explicit private-bank integer programs shared by interpreter and device
tests, including DS boundary operands and preserved relative-write padding across CFG reloads.

`loop_vcc_data_exit.hpp` supplies a structured scalar loop shared by the interpreter and native
Wave64 GPU witnesses. Both VCC halves are DATA at the exit; unknown-launch and missing-spill
mutations retain independent fresh-predicate obligations.

`arbitrary_placeholder.hpp` supplies synthetic integer programs and the explicit launch/output
contract shared by the public-compiler interpreter witnesses and the exact64 GPU arm. READFIRST
fixtures distinguish varying, agreeing and admission-independent scalar publications. Independent
ordinary data/export and conditional-definition fixtures cover missing inputs after admission.
Written and missing spill fixtures distinguish a tracked arbitrary value from an untracked slot.
ADDTID fixtures distinguish a provided LDS word from WRITELANE data lost by the ordinary VGPR
representation; the wrong zero fallback is observable in the interpreter and exact64 GPU arm.
Relative-bank fixtures keep unloaded alternatives beside a runtime-selected provided word;
the erased-word twin distinguishes lost computation from genuinely unloaded storage.
Partial-destination fixtures distinguish a provided old inactive word from a lost one, with a
full-overwrite control and repeated named-slot writes to keep the domains separate.
Wide-scalar and implicit-SCC fixtures feed EXEC directly, distinguishing absent real inputs from
supplied bits and genuinely unloaded roots without a later scalar-destination read.

Shared material that more than one test needs: the Vulkan/compute execution harnesses, and
hand-constructed binary inputs (a synthetic PRX, an ATRAC9 vector, captured GTA V shader words) that
would otherwise be pasted into each test that wants them. Nothing here is a test itself — every file
is consumed by tests in the sibling directories. Most helpers remain inline; renderer resource
validation compiles once in `render_resource_contracts.cpp` and links through `prosper_render_resources`.

Two kinds live here and they are worth telling apart:

- **Harnesses** — `render_runner.h`, `compute_runner.h`, `image_compute_runner.h`, `test_scratch.h`,
  `mapped_staging.h` (renderer-owned persistent mappings), `retained_depth_array_gpu.h` (a
  companion of `render_runner.h` that the live frontend also compiles: it gathers retained depth
  layers into one sampled array image on the GPU instead of reading them back), and its sibling
  `retained_depth_cube_gpu.h` (the same for a fully retained depth cube: six faces gathered,
  quantised to the cube lowering's stacked RGBA8 by a compute pass, and restacked on the GPU).
  These *do* things: bring up a device, record commands, read pixels back. The merged-NGG pair
  (#3135) is small and standalone: `ngg_subgroup_runner.h` dispatches the subgroup shell and reads
  its export buffer, `ngg_raster_runner.h` draws that buffer through the raster commit into a
  layered target. Those two are offline references; the SHIPPING half is `ngg_subgroup_gpu.h`, a
  same-TU companion of `render_runner.h` (like `owned_graphics_wave_gpu.h`) that expands a
  `BackendDraw::ngg_subgroup` into its pass-through run draws and records the fill, the shell
  dispatches and their barriers in the pass's own command buffer, with scratch from a retained ring.
  It also publishes the device's merged-NGG capabilities and drops, before a batch is split, the
  NGG draws that call cannot run (P5). `backend_color_formats.h` holds `render_runner.h`'s
  guest-to-host colour/texture format tables (host format, bytes per texel, numeric class); extend
  a format there, not inline in the runner.
  `render_resource_contracts.h` holds the frame-resource and attachment contracts; its source owns
  their shape, span and numeric-class validation. The renderer umbrella exports the same API.
- **Fixtures proper** — `at9_testvec.h`, `handmade_prx.h`, `synth_prx.h`, `spirv_*.h`, `test_data.h`,
  `gta5_*_fixture.hpp`. These are data, frozen at a known-good state so an assertion has something
  stable to compare against.

## `render_runner.h` is NOT test-only, and the directory name is the trap

It is the project's **offscreen Vulkan backend**, and the shipping frontend compiles it:
`frontends/shared/live/live_renderer.cpp` and `present/present_blit.cpp` include it. (This line used
to name `live_compute.cpp` as a third includer. It is not one — checked with the preprocessor, not
with grep: `-M` over that translation unit's own compile command lists no `render_runner.h`. The
compute backend is a separate Vulkan backend that shares the device, not this header.) `render_draw_pass_rgba` is therefore a live render path — a wrong failure path in it
silently drops real rendered content in a real game, and "it is under `tests/`" has misled reviewers
into treating changes here as test-only (#3210 had to say so explicitly in its own body).

Consequences for anything you change in it:

- **Dropping a pass or skipping a draw is a VISIBLE regression** when the condition can fire on a
  healthy device. Guard on the API's own `VkResult`, not on a heuristic, and say in the PR what a
  false trigger would cost.
- **It cannot depend on the app** — no capture singleton, no frontend state — because it is also
  compiled into Vulkan tests that link none of that.
- **It cannot depend on the HLE's locks either, and that one is easy to miss** (#2953). The live
  route reaches this backend only under `g_agc_state_mu` (`src/hle/graphics/hle_agc.cpp`, #278), so
  reading the live path alone makes the persistent caches look safely single-threaded. `gpu_replay`,
  `boot_trace` and every Vulkan test compile this header and link no HLE, so on them that invariant
  simply does not exist. Process-lifetime state declared here carries its own synchronisation:
  `render_draw_pass_rgba` holds `BackendPersistentResourceGuard` for its whole body, which covers
  every `static` that function owns. It does **not** cover the colour-target and depth/stencil
  caches' other entry points (`invalidate_persistent_color_target*`,
  `readback_persistent_color_target`, `snapshot_persistent_ds_images`, and the frontend's direct
  iteration of both), so do not add a new one without reading #3240.
- **A readback has TWO halves and they are independent** (#2944). Any device write the CPU then maps
  and reads needs `record_host_read_barrier()` — the availability operation into the host domain,
  which a fence wait does not perform — and, when the memory may be non-coherent,
  `invalidate_mapped_readback()`. Coherent memory still needs the first. Neither half can be checked
  by reading the pixels back: on every driver here the unsynchronized code returns correct bytes, so
  the guard is `host_read_barrier`, which asserts the barrier was RECORDED.
  Since #3249 the availability half lives in `src/gpu/execute/host_read_barrier.hpp` and is only
  **re-exported** into `prosper::test` here, because the live compute backend needs the identical
  rule for its dispatch results and two spellings of it is how the next site gets missed. The
  invalidate half stays in this header, with the allocator that can actually return non-coherent
  memory. Its counter is process-wide and shared with the compute guard,
  `live_compute_host_read_barrier`.
- **Two writes to the same image are not ordered by a barrier that names some other image** (#3248).
  Any `vkCmdPipelineBarrier` between them supplies the execution dependency, and an execution
  dependency is not enough for write-after-write: the first write also has to be made available.
  `record_transfer_write_after_write_barrier()` is that dependency. The mip-assembly path had a
  full-image clear followed by per-level copies with barriers only on the copy sources, which is
  the shape to look for whenever a path writes one destination from several commands.
  Unfalsifiable from output, and worse than the readback case: assembly clears to black on purpose,
  so a clear that lands after a copy produces exactly what a correct run produces for a level the
  guest never rendered. The guard is `mip_assembly_barrier`.
- **A diagnostic in here is a Vulkan API user like any other, and until #3248 no test ran one.**
  `PROSPER_GEOM_PROBE` and `PROSPER_DRAW_ISO` record real commands; because no ctest case armed
  them, `tools/vkval` could not see their misuse however it was configured, and both were misusing
  Vulkan *and* misreporting because of it. `render_diagnostic_paths` runs both once so the layer
  does see them. Arm a new env-gated render path there in the same change that adds it — and note
  the arming has to come from the ctest ENVIRONMENT, not `setenv()` inside the test, because these
  names are cached one-shot reads. `PROSPER_DRAW_ISO` is **improved, not fixed**: its re-render now
  records the same dynamic state as the pass it isolates, but still omits that pass's per-draw
  `vkCmdClearAttachments` depth/stencil clear, so a submit carrying a guest depth clear is isolated
  against different depth contents. The layer cannot see that half.

## Adding to it

`fragment_draw_backend_transaction.h`, `_collect_gpu.h`, `_compute_gpu.h`, `_storage_gpu.h` and
`_buffer_binding.h` are SHIPPING same-TU companions of the normal renderer, not a second renderer.
They retain the same uploaded geometry/index and dynamic raster state across collection/replay,
use completion-owned pooled private planes and the normal descriptor/command pools, and record
explicit recycle/clear/collector/compute/indirect/fragment dependencies. No per-draw CPU count,
readback, wait or module compile is permitted. WAT2 capacity is not guest entry authority. The
bounded first recipe is not Kena/general-helper completion; unsupported attachments, producer
effects and helper/input/resource recipes must remain named refusals before attachment mutation.
`fragment_draw_source.hpp` is separately CPU-test-only optional SOURCE retention, controlled by
`PROSPER_FRAGMENT_DRAW_SPV_DIRECTORY`; unset writes nothing and changes no lowering/admission.

`render_copy.h` copies guest memory into mapped memory, on several threads when that pays.

`submit_buffer_copies.h` (one copy of a large guest buffer per submit) and `depth_array_guest_scan.h`
(what a scan of a shadow array's guest layers found) are same-TU companions that keep guest-derived
data only while the submit's write journal proves its bytes unchanged.

`render_vk_context.h` and `render_host_buffer_pool.h` are mechanical same-TU companions at their
original declaration sites. Their explicit enabled-device facts and owner lifetimes remain shared
by the normal backend; neither is a new device, allocator policy or independent test context.

`render_volume_slots.h` is the SHIPPING contract of a layered colour pass with any number of
volume targets (#4643): which slots one layered framebuffer can hold together, the per-slot 2D-array
attachment views and slice bookkeeping, the upload of what memory holds into slices nobody drew yet,
and when a split of such a pass carries every slot on the GPU. `render_color_seeds.h` is the same
upload for the 2D slots. `render_pass_segments.h` is where a logical batch is cut into physical render-pass segments
(depth-feedback transitions, merged-NGG draws) and the per-segment contract; it was moved verbatim
out of `render_runner.h`, which includes both at their original points.

`raster_quad_collection_gpu.h` is a SHIPPING companion of `render_runner.h`, not a second device or
test-only renderer. Development activation `PROSPER_FRAGMENT_QUAD_COLLECT=1` is pinned at real
DrawItem realization. Only a refused exact-Wave64 draw can enter its scratch-only input pass;
native shader admission remains unchanged. It retains exact selected producers and raw PS analysis,
checks conservative VS/GS effect and interface contracts, and uses the normal submission completion
owner plus explicit fragment-write-to-host-read availability. Indeterminate completion retains GPU
owners and publishes no records. Complete records still have no guest input-initialization,
post-depth export-eligibility, append-order or guest Wave64 packing authority. The registered
`raster_quad_collection` case arms the actual shipping caller; `raster_quad_realization` is
device-free producing-ownership evidence only.
Required varying outputs need a matching interface and a direct whole-vector writer; the native
compiler may declare an unwritten consumed output. This necessary evidence is NOT an all-path
definition proof: branch-only stores never grant MUST-defined or guest-initialization authority.

Because the live renderer runs it, `render_runner.h` is where two of the known violations of
`CLAUDE.md`'s steady-state invariants live: the main render submit waits on its own fence
(`submit_and_wait()` → `wait_and_finish()`, P1; the staged replacement is #3948's
`submit_deferred()`), and a resident-buffer cache hit falls back to a full `memcmp` once its
write-watch disables itself (P5, #3155). Do not add a new caller of `submit_and_wait()` on a
per-frame path, and do not add full-buffer compares where a watch or generation can prove the
bytes unchanged. The file is far past the ratchet's 5,000-line cap — new code goes in a companion
header (as `retained_depth_array_gpu.h` does), not into it.

Prefer extending an existing harness over a second one that does nearly the same thing; the tests
that share `render_runner.h` share its device, caches and statistics, and a parallel copy would
diverge. Fixtures that only one test uses belong beside that test, not here.

## Retained buffer inputs

The [measurement and contract notes](../../docs/gpu/RENDERER_BUFFER_RESIDENCY_2026_09.md) retain
accepted mechanism evidence, adverse game comparisons and their limits.

Cross-call storage uploads own whole Vulkan buffers; they never retain a guest pointer or an arena
slice. Reuse compares the complete current materialized input against an owned CPU snapshot, never the
potentially uncached Vulkan mapping. The snapshot also supplies the exact device upload bytes. Refresh in place is permitted only
when the cache is the sole owner; recorded and in-flight passes hold shared completion leases,
including the existing indeterminate-completion retention path. The separate residency cap counts
Vulkan allocation and CPU snapshot bytes until the final owner releases them, including detached older versions. It adds to
the existing free host-buffer pool budget.

Admission currently requires every final shader in the pass to have complete buffer-write
provenance and no storage-buffer writer, including atomic writes. This whole-pass rule preserves the old
within-call alias memo: a writable later draw cannot reach retained input through a previous binding.
Small inputs, descriptor-table entries, GDS, zero identities and diagnostic mutation retain their
existing routes. Reflection observes writes; absence of a writable flag alone is not proof.

At capacity, new identities may rekey one of at most 32 inspected entries only when its device and exact
size match and no submission owns it. Otherwise the ordinary upload route handles the miss;
known capacity pressure does not evict unrelated entries or allocate new storage. Preflight uses
the pool capacity class plus snapshot size; actual driver allocation requirements are checked
after allocation and may still decline admission. Admitted-byte counters mean
new key payloads, including rekeyed allocations, and are not Vulkan allocation-byte counters.
The bounded search resumes from its previous cursor, so an incompatible old prefix cannot hide
later reusable entries forever. Inspection does not change LRU recency; the cursor is a key that
can safely disappear through rekey, source replacement or cache clearing.

In addition to bytes, admission limits all live retained owners to the smaller of 4096 and one
sixteenth of the device's advertised memory-allocation limit. Detached submission owners remain
counted until their actual Vulkan allocation is freed; explicit byte overrides retain this bound.
This limits the cache's added allocation population, not the whole device's independent allocators.
`PROSPER_BACKEND_BUFFER_RESIDENCY_OWNERS` can lower the allowance (0–4096, default 4096)
without relaxing the device fraction. Zero also bypasses the additional pass write proof;
nonzero controls retain it. Fixtures pin 4096 to isolate their synthetic device-limit tests.
Timing logs report sampled entry, owner and byte occupancy. Cleanup can change the two atomic
lifetime gauges between reads, so they are not a transactional accounting snapshot. Reading these
statistics never initializes Vulkan.

Only explicit direct guest views may use a cache-entry write watch; hosted, copied, padded and
descriptor-table data retain full comparison. Two exact equal validations precede promotion; arm
before the next authoritative comparison. Unknown or failed coverage falls back, and two dirty
queries disable watching for that entry until its source changes or it is rekeyed. Entry watches
never own or extend guest mapping lifetime; recorded GPU snapshots remain independent.
`PROSPER_NO_BACKEND_BUFFER_WRITE_WATCH` disables only watch validation, preserving residency for
comparable exact-validation controls. Watched bytes are a subset of reused bytes; watch time is
already included in resident time.

The combined residency budget defaults to zero on every platform. Explicit
`PROSPER_BACKEND_BUFFER_RANGE_RESIDENCY_MB` budgets can use
`PROSPER_BACKEND_BUFFER_RANGE_MIN_BYTES` to bypass small connected ranges and
`PROSPER_BACKEND_BUFFER_RANGE_RECLAIM` to reclaim one incompatible idle owner under pressure;
`PROSPER_NO_BACKEND_BUFFER_RANGE_RECLAIM` overrides the latter. Admission policy never grants
content authority. `PROSPER_BACKEND_BUFFER_RESIDENCY_MB` independently enables per-binding exact
snapshot residency on any platform, capped at 2048 MiB. Explicit zero and the existing disable
switches bypass retention. Inputs whose watches fail still use exact comparison; this fallback is
correct but can cost more than ordinary uploads.
Runtime cache fixtures explicitly select a nonzero budget so unsupported platforms exercise the
portable ownership and comparison contract too.

## Within-pass overlapping buffer uploads

Direct guest buffer views may share one arena upload for connected overlapping ranges with the
same address residue modulo the device's storage-buffer alignment. Each descriptor retains its
original exact range. Admission excludes owned/hosted/table/GDS/texture inputs and requires complete
negative buffer-write proof for all final shaders in the pass, including later draws and geometry.
The planner deduplicates exact spans before counting benefit, never bridges gaps, and caps each
union at the smaller of 64 MiB and the device range limit. Ordinary resource sharing and arenas
must be enabled; `PROSPER_BUFVERIFY` and `PROSPER_NO_BACKEND_BUFFER_RANGE_SHARE` decline this path.

Union uploads are lazy and owned only by existing per-pass arenas through submission completion.
A failed group allocation is not retried for each member; ordinary uploads handle the fallback.
There is no cross-call guest-pointer retention or implicit extension of guest mapping lifetime.
The unions actually used by resource setup are copied together before command recording. Their
guest views remain borrowed under the synchronous-call contract; only completed arena uploads enter
a deferred submission. The bounded copy cohort shares `PROSPER_RENDER_COPY_THREADS`, and partial
worker creation drains all work on the workers that did start plus the calling thread.
`PROSPER_NO_BACKEND_BUFFER_COPY_BATCH` restores immediate per-union copies as a measurement and
recovery control without disabling range sharing.
The range counters distinguish actual union copies from distinct resolved descriptor slices;
skipped draws can leave planned bytes unused, so bound bytes minus upload bytes remains signed.
Planning and shared write-proof time are nested in resource setup, outside per-binding copy time.

`allocated_movrels` declares a synthetic private VGPR allocation, runtime index, bank words and
expected OOB observations shared by compiler and GPU execution tests. It grants no launch value.

`render_topology.h` is the renderer's private same-TU topology-class companion.

`native_fragment_readfirst` and `native_fragment_lane_values` own explicit current-EXEC and
per-lane Input witnesses. The subgroup adapter also executes ballot in a complete cohort;
`native_readfirst_reference` supplies the independent device BroadcastFirst/reduction oracle.
`render_reconvergence_device` retains its queried feature in the actual device-create chain.
`render_reconvergence_shader` gates cold module creation on the enabled feature; cache hits
do not scan the module. Its bounded diagnostic state has one definition in its source.

The native fragment interpreter accepts an explicit helper inventory, quad-any and whole-wave
any votes, and terminates killed invocations. It still requires defined outputs from real pixels.
The device contract owns both feature structs through creation and records each enabled feature.

`native_fragment_any` owns complete-cohort Boolean vote synchronization for the fragment VM.

`inactive_old_word` owns LLVM-assembled masked-overwrite streams and their explicit launch layout.
`inactive_old_word_values` supplies complete native cohorts, real varying colours and per-lane
positions; the sink preserves an independently initialized value outside the writer.

`inactive_compute_word` owns the masked MOV and genuine future-memory backedge witness, with
independent scalar-buffer inputs and untouched output sentinels in the inactive half.
