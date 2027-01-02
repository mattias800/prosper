# `execute` — submission and execution

Where a decoded draw or dispatch becomes real GPU work.

Everything here runs per guest draw or dispatch, so `CLAUDE.md`'s steady-state invariants are
per-call budgets in this folder: no Vulkan object creation (P2), no shader compile after warm-up
(P3), no process-global lock (P4), and no work proportional to a guest resource's size when a
memo can prove it unchanged (P5) — `compute_program_facts` is the shape to copy. Classify a new
`PROSPER_*` lever as that section says: a cache-off control such as
`PROSPER_NO_COMPUTE_PROGRAM_FACTS_CACHE` must leave every result identical, and one that changes
what the guest sees is a *guest-behaviour selector* that needs an issue which will delete it.
`gpu_executor.cpp` is past the ratchet's 5,000-line cap; add a file beside it instead.

The existing immutable compiled-shader entry also owns its compute trip-witness analysis result.
Return that fact only with the exact selected module; replacement or transformation needs fresh
analysis. Dispatch-specific guest-GDS exclusion remains outside the cache. Cold compilation,
bypass and admission refusal still derive the result from emitted words, and early refusal clears
the output. `PROSPER_NO_COMPUTE_WITNESS_CACHE` restores analysis on requested warm results for
comparisons; `compute_witness_analyses` counts actual cache-entry-point parser invocations.

- `gpu_executor` — the executor: builds each stage's resource table, runs the scalar const-fold that
  recovers descriptors the shader header does not declare, and issues the work. Large; navigate it by
  symbol rather than by reading it.
- `draw_realization_pool` — the worker threads that realize draws in parallel, and the switches that
  turn them off. Which draws may be realized together is decided in `gpu_executor`: in an ordered
  submit only draws with nothing between them that writes guest memory.
- `translation_store`, `translation_key_bytes`, `translation_store_process` — translated shaders kept on
  disk, one file per title and build, so a second launch does not translate again (Sifu: 19.7 s → 0.7 s
  on the submit thread). An entry is found by the whole compile key; refusals are never kept; a run with
  a setting the translator reads keeps and reads nothing. `PROSPER_VERIFY_TRANSLATIONS=1` translates
  anyway and raises `stored-translation-differs` where the key did not say everything.
- `graphics_shader_compile` — the cache's actual direct/chained vertex and fragment compiler calls,
  moved out of the oversized executor without changing their inputs.
- `refused_graphics_compile` — cold producing-boundary observation for those calls and the NGG
  shell compiler. Exact source/config/table ownership and physical register knownness are captured
  before the actual call; warm cache hits do not copy registers or resources. The diagnostic never
  supplies inputs or authority to live compilation.
- `graphics_user_data` — gives a stage's table the draw's user SGPR words, for a program that reads
  one as a value. The question is answered once per program (or vertex chain), not per draw.
- `split_t8_proof` — whether the const-fold may publish an image descriptor assembled from two
  scalar loads: a must-dataflow over the program's CFG, so every path into the consumer has to
  deliver the same load words. `sopp_cfg` (now in `gpu/recompiler`) holds the direct-branch helpers the executor's CFG
  proofs share.
- `dcc_helper_program.hpp` / `efc_helper_program.hpp` — recognise AGC's metadata operations (DCC
  decompress, eliminate fast clear, htile decompress) by the helper program AGC binds for them,
  never by `CB_COLOR_CONTROL.MODE` alone: titles latch a utility MODE onto later ordinary draws that
  must still write. DCC uses exact observed programs. The rectangle behind eliminate and htile
  decompress also matches by family (AGC's exact position core plus an NGG prologue, and only on a
  DrawIndexAuto(3) RectList), because every title compiles its own prologue, and an unrecognised
  one paints the scanout black (#4610). The family can also match an ordinary position-only quad;
  each family match is logged once.
- `gpu_execute.hpp` — the shared contracts, including **`SrtUse`**: a descriptor use recovered by the
  const-fold, keyed by the `s_load` immediate byte offset. Read this before assuming prosper cannot
  see a descriptor channel.
- `draw_index_width` — the byte fingerprints for an unannounced 32-bit index buffer.
  `draw_index_source` owns the shared index-source rule and the indexed NGG fetch that consumes it.
  The executor umbrella exports both contracts.
- `diagnostics/compute_binding_watch` — the address-watch matcher and binding-row value contracts
  exported by the executor umbrella. Its stateless bodies compile separately from executor consumers.
- `ngg_subgroup_plan` — partitions a merged ES+GS NGG draw into guest subgroups and computes the
  launch SGPR s3 and VGPRs v0..v8 each wave receives (#3135 phase P1). Partition choices the public
  sources do not settle are an explicit, documented policy; anything unmodelled is a refusal.
- `ngg_subgroup_geometry` — what a merged-NGG draw's vertices alone decide: the runs of subgroups and
  the launch record of every lane. It names no program or address, so its cache serves every pass
  and frame that draws a mesh. The renderer hangs its GPU copy on the same records, so one bound
  covers both.
- `ngg_subgroup_draw` — the immutable description of one merged-NGG draw the backend runs (P4): the
  shell and pass-through stages compiled per wave count, and the geometry they run on. `build_ngg_subgroup_draw` is what a producer calls;
  the Vulkan half is `tests/fixtures/ngg_subgroup_gpu.h`.
- `layered_draw` — whether a draw's program picks the slice of its target. The per-vertex path cannot,
  so such a draw goes to the merged-NGG path without a per-vertex compile.
- `ngg_draw_admission` — which merged-NGG draws that path may run (P5): the register and
  draw-shape table every refusal is named in, and the device half (`ngg_device_refusal`) the
  producer, the backend and replay all ask. Vulkan-free; the backend publishes its capabilities.
- `ngg_draw_indices` — an indexed merged-NGG draw's index buffer (P6). It decodes the guest indices
  into the plan's input and refuses primitive restart wherever restart could fire. WHERE the indices
  are, and at what size, is the ordinary path's rule (`resolve_draw_index_source`, gpu_execute.hpp).
  Do not give this path its own rule.
- `ngg_live_draw` — the live producer (P5), called only where a linked vertex chain just failed the
  ordinary per-vertex compile. It owns the bounded compile cache, so no draw compiles once warm.
- `renderer_volume_publication` — writing a renderer-claimed volume back to guest memory so a
  compute binding can read guest bytes (#4625). The plan names every refusal before any readback.
  The live renderer registers the publisher, and compute asks through
  `compute_renderer_volume_refusal`. Only a claim that is actually released admits the binding.
  `VolumeGuestPages` knows which pages the game has written since the volume was rendered: those are
  no longer the volume's, and a publication leaves them alone (Little Nightmares III's logo).
- `null_texture` — what a texture read gets where its T# holds no texture: zeros, for a T# of zeros and for
  a slot the guest left unwritten. Both stage builders ask it. A store never gets one.
- `skippable_instruction` — whether scalar (wave-uniform) branch decisions alone can finish a
  program without executing one instruction: a reachability game where `s_cbranch_scc*` may take
  either edge and mask branches (`execz`, `vccz`, an alpha kill) must avoid it on both. Fail-closed on
  indirect control flow or an incomplete stream. The stage table asks it before refusing a T# whose
  words are not a descriptor (#4796); it answers "skippable as encoded", never "skipped by this draw",
  and it cannot tell a never-written slot from a table recycled under prosper (#2220).
- `srt_publication_dedupe.hpp` — which of those uses the graphics stage table publishes: once per
  key while the key resolves by `srt_offset`, once per consuming pc once it clashes. Getting this
  wrong leaves a consumer with no resource and refuses the whole program.
- `fragment_packet_analysis` aliases exact immutable ShaderCodeAnalysis-owned VGPR requirements
  into the producing collector capsule. `fragment_packet_preparation` consumes those code facts
  without warm per-draw reparse or added global lock: writer-only scratch is not an entry input,
  and absent analysis/replaced raw source never grants program authority. Runtime per-lane read
  validity is separate from real mask/helper/system/composition/commit inputs; preparation remains
  refused until those obligations have actual evidence, not host-raster zero defaults.
- `fragment_draw_plan` owns an immutable original-PS code/profile transaction plan and checked
  per-draw producing/user-prefix upload. It never derives initial masks from collected coverage.
  The first input/resource-free, packing-unobservable recipe requires an original dominating
  full EXEC definition; helper/system/M0/parameter/resource and attachment recipes remain named
  obligations. Architectural EXP policy is mandatory before live transaction admission. The normal
  renderer companions record collection, indirect assembly/original PS and whole-draw validation
  in one submission, then replay pure geometry in attachment order without a diagnostic readback.
- `fragment_draw_residency` tracks weak immutable analysis generations for those copied program
  and pipeline payloads. Live working sets stay resident without a shader-count admission cap;
  genuinely dead generations retire only on cold insertion, while completion leases retain their
  payloads. A cached payload must not strongly retain the source owner whose expiry it observes.
- `index_expand` — the guest's validated 16-bit index range widened to the 32-bit indices the
  backend uploads, and the maximum that sizes the vertex buffer. Two things about it are easy to
  get wrong and both are load-bearing. The maximum must be reduced from the **same** loaded values
  that are stored, because the guest may be rewriting the buffer concurrently and the caller sizes
  an allocation from the returned maximum. And the read must stop exactly at `count`: the range is
  validated only as `guest_readable(addr, n * esz)`, so a legitimate draw can end on a mapping
  edge, which `tests/gpu/execute/test_index_expand.cpp` drives against a `PROT_NONE` page.
  The AVX2 kernel beside it is **not** an optimization and **nothing in the emulator calls it** —
  the portable loop is already auto-vectorized, and given the same ISA the compiler produces a
  wider loop than the intrinsics do. It survives only so that `test_index_expand --bench` keeps
  the falsifying A/B executable; see `docs/games/OUTER_WILDS_STATUS.md` § Ruled out before spending any
  time here. `PROSPER_INDEX_EXPAND_STATS=1` reports the index volume that would have to be large
  for any of this to matter.
- `storing_draws` — a draw without targets whose vertex program stores to memory (*Ninja Gaiden 4* skins
  its characters so, #3500) becomes a dispatch: `recompiler/vertex_store_program` puts a prologue before
  the guest's program that makes its launch registers from the invocation. What it cannot convert is
  counted as a lost draw with the reason `stores-without-target:…`.
- `constant_store` — programs that only store one value into a buffer, which engines ship to clear them:
  recognized by what the instructions do, not by their bytes. What such a dispatch writes is known
  before it ran (`gpu/memory/known_fills`).
- `compute_program_facts` — what a compute dispatch needs to know about its PROGRAM (decoded
  stream, native-multiwave preference, GDS use), memoized per exact program bytes so a program
  dispatched thousands of times is analyzed once. Anything derived from the dispatch's resource
  table or registers does not belong here: the cache key is the program alone. The probe's
  reject-reason records are replayed on every hit, so adding a fact whose derivation has another
  side effect means capturing and replaying that too. `PROSPER_NO_COMPUTE_PROGRAM_FACTS_CACHE=1`
  restores per-dispatch derivation for A/B. Facts consumed only by some dispatches are computed on first use
  (`wave_ops()`, and `nested_wide_data()`, the raw nested wide-data inventory the live admission
  reads; `PROSPER_NO_NESTED_WIDE_FACTS_MEMO=1` re-derives that one per dispatch for A/B).
- **Device-resolved indirect dispatch (#3656)** — an eligible group-count-mode indirect dispatch is
  realized with an UNKNOWN launch (`resolve_compute_launch` returns zero groups/threads for an
  `indirect` dispatch) and reaches the backend as `ComputeItem::indirect_args_addr`; the backend, not
  the executor, reads the 12 bytes. Three things are easy to get wrong. (1) **Zero means unknown,
  never a dummy count**: every proof that consumes a thread extent refuses zero, and
  `gpu_indirect_dispatch_launch_free` is the executor-side list of everything that must be refused —
  a new launch-dependent token on `ComputeItem` belongs in it, and `test_indirect_dispatch_device_route`
  has one hand-built refusal arm per entry. (2) **Refusal falls back, it does not fail**: thread-
  dimension mode, an unaligned/unreadable range, capture armed, `PROSPER_MAX_DISPATCH_GROUPS`, a
  backend that did not call `set_submit_compute_indirect_dispatch(true)`, an aliasing resource, or a
  launch-dependent realization all take the unchanged ordered CPU copy. `PROSPER_NO_GPU_INDIRECT_DISPATCH`
  forces that for an A/B. (3) **The retained buffer is only authoritative inside an ordered submit**:
  the backend proves it from the in-submit write journal (`guest_gpu_writes_since`), which answers
  Unknown outside `execute_ordered_items`, so a test must run producer and consumer in one ordered
  submit. `indirect_dispatch_stats()` counts the two routes without a log.
- `graphics_pipeline_batch_vk` — the graphics pipelines a pass is missing, compiled side by side on the
  shared workers once all its draws are set up. The submit thread waits for them (#5777).
- `queue_submitter` — the thread that calls `vkQueueSubmit` for chained dispatches and draw batches, which
  nobody waits for. The driver needs about 40 us per submit, and Kena submits 150 times per frame. Code that
  uses the queue directly holds a `SharedQueueLock` (`queue_submitter_vk.hpp`): it waits until everything
  given to the thread before is on the queue. Fences of such work are asked through `fence_status()` and
  `wait_for_fence()`. A submit that fails for good stops all GPU work.
- `submitted_work` — waiting for draws and dispatches that the submit thread went on without, ahead of
  anything whose effect the guest may see.
- `gpu_dependency_graph` — ordering and dependencies between submitted work.
- `fragment_packet_preparation` — consumed producing-draw entry and bounded resource identity for
  the refused-draw raster collector. A canonical source-associated RSRC2 count proves only the
  consecutive PS user-SGPR prefix; missing physical words remain absent. The following system
  SGPRs and M0/parameter state are not seeded from physical USER_DATA. Owned buffer bytes do not prove a
  guest fetch/read-point, producer epoch or image/sampler capability. Preparation retains named
  unmet obligations and never grants kernel, guest-wave, helper or output-commit admission.
- `owned_graphics_waves` — the inputs and outputs of a draw whose waves prosper runs itself: which
  guest bytes each wave may read (raw wave windows), the invocations of each wave, and the exports
  that are committed after every wave has finished. `owned_graphics_wave_draw` decides which draws
  need it. The ordered executor finishes earlier producer work first. HLE origin observations retain
  original physical allocation bounds through retype, unmapping and reuse. An owner retains at most
  64 original intervals, captured before each actual producer write; further history is explicitly
  unknown for that owner. A different allocation birth does not imply disjointness.
  The live renderer excludes genuinely produced retained targets; never-produced empty cache
  entries impose no obligation. Missing layout/origin proof, pending work and failed current
  producer epochs refuse before named byte reads. Mapping leases protect topology, not guest CPU
  byte writes: submitted inputs must remain live and stable as with other draw inputs.
- `host_read_barrier` — the availability half of a GPU→CPU readback: the `HOST_READ`/`HOST_BIT`
  dependency that a fence wait does **not** perform (#2944/#3249). Header-only and deliberately
  backend-agnostic, because both Vulkan backends need it and they live in different trees — the
  offscreen render backend (`tests/fixtures/render_runner.h`, which re-exports it into
  `prosper::test`) and the live compute backend (`frontends/shared/live/live_compute.cpp`). The
  *other* half, `vkInvalidateMappedMemoryRanges`, is not here: it belongs with whichever allocator
  can hand out non-coherent memory, which today is only the render backend's.
- `mb3_freelist` — answers "is this guest pointer a free MallocBinned3 block". **Nothing in this
  folder calls it**: `gpu_executor.cpp` has no reference, and the callers are
  `src/gpu/pm4/command_processor.cpp`, `src/hle/graphics/hle_agc.cpp`,
  `src/hle/kernel/hle_kernel.cpp` and `src/host/image/exec_image_linux.cpp` — the last through the
  weak `prosper_mb3_is_pool_candidate`. Its placement here is therefore historical rather than a
  coupling claim, and it is a candidate for moving.

  Re-derive that list rather than trusting it, and grep the module's declared symbols rather than the
  substring `mb3_`:
  ```bash
  grep -rlE "$(grep -oE '\b(prosper_)?mb3[a-z0-9_]*' src/gpu/execute/mb3_freelist.hpp \
               | sort -u | paste -sd'|')" --include='*.cpp' src/ | grep -v mb3_freelist
  ```
  Two traps that grep avoids. `src/hle/dispatch/dispatch.cpp` looks like a caller under a loose
  `mb3_` pattern but is not one — its only token is `g_mb3_arm_hook`, the `PROSPER_MB3WATCH`
  write-watch hook, a different mechanism. And no reference COUNT is quoted here, because
  `command_processor.cpp` defines its own `mb3_freelist_guard` / `mb3_freelist_report` statics: a
  substring count says 21 where module references number 8, and three defensible counting rules give
  three different answers.

The const-fold is the part most often mistaken for absent. It resolves descriptors loaded with
`s_load_dwordx4/x8 sN, s[ptr:ptr+1], <imm>` from a user-data table and publishes them with
`srt_offset` = that immediate.

- `indirect_draw` — reads an indirect draw's arguments. Hardware puts the start vertex, start index
  and start instance ONLY into the user registers the packet names; the launch VGPRs count from zero
  and the program adds the registers itself. So nothing of them may reach the backend as a vertex
  offset. Direct draws are different: `GE_INDX_OFFSET` is part of the launch vertex id.
- `shader_call_link` — joins a compute program with the functions it calls through a table in guest
  memory (`recompiler/shader_call_inline`), and keeps the last joined programs.
- `texture_heap_use` — which image instructions read a texture heap (`resources/texture_heap`).
- `looped_descriptor_loads` — descriptor loads whose index another pass of their loop changes. The
  fold sees one pass, so the index it knows is not the table's only one.

**The fold walks a filtered program** (`shader_decode_cache`). A vector instruction it does not keep
does not exist for the fold: a fact about a VGPR is only right if every writer of that VGPR is kept.
The filter dropped `v5 += start vertex` before a `v_cndmask` into the address register, and the
fetch then used the draw's index instead of the program's (Resident Evil Requiem's text).
