# `frontends/shared/live/submit_renderer/` — the submit callback, in named pieces

`register_live_renderer` (in `../live_renderer.cpp`) installs one callback that turns each decoded
guest submit into GPU work. It grew into a single 12,000-line lambda; #3892 carves it along the
responsibilities it already had. This folder holds what has been carved out so far. The callback
itself still lives in `live_renderer.cpp`. Each registration references the same process-prelude
owner; the callback resolves its calling-thread owner inside its body and keeps the original lazy
reference binding sites.

- `callback_types.hpp` — the types, aliases and constants the callback used to declare locally
  (`RenderTiming`, `BuiltFrameResources`, the depth-snapshot records, `RC`, `RenderClock`, ...).
  Types only: state ownership belongs to the process-prelude or calling-thread owner.
- `callback_state.{hpp,cpp}` — the callback prelude's process-lifetime state, shared across
  registrations. Registration constructs empty slots, and native function-static guards initialize
  each value only when its original callback binding is first reached. Keep every binding in place
  and in order across the render-last and warmup returns; the RTT-log bounds are reached between
  those returns. The calling-thread owner separately keeps thread-local caches, pins, submit
  ordinals and timing populations.
- `callback_thread_state.{hpp,cpp}` — the 17 callback-prelude TLS payloads in one immobile native
  per-thread owner. Resolve it inside the callback, never at registration or through a captured
  registration-thread pointer. Empty optional slots preserve lazy construction; native TLS
  reference guards stay at each original binding, including the conditional census site between
  render-last and warmup returns. The immutable census-enable setting determines constructor
  reach; F8 only changes active/data. Keep the original member sequence and separately audit
  external destructor dependencies. GPU upload owners remain retained through completion;
  storage-image writebacks run inline after the wait on the binding thread.
- `synthetic_texture.{hpp,cpp}` — the `PROSPER_TESTTEX` pattern written over decoded texels.
- `volume_chain_levels.{hpp,cpp}` — packs a sampled 3D texture's smaller mip levels behind its
  decoded level zero, and says so in the log when a chain is sampled at level zero only.
- `integer_sampled_upload.{hpp,cpp}` — a pixel or vertex shader's unsigned integer texture: its
  Vulkan format, its level-zero read, its DCC clear value, and the one log line for a sampled
  image whose numeric class is not the one the shader declares.
- `sampled_metadata.{hpp,cpp}` — whether the compression metadata of a sampled image is one code all over,
  remembered for the draws of a span.
- `changing_textures.{hpp,cpp}` — which textures have new texels at every use (movie planes, simulated
  surfaces). The GPU copies or untiles those from the guest's own pages (`fixtures/guest_page_detile.h`)
  and the kept decode is left behind. `PROSPER_NO_CHANGING_TEXTURE_DETILE=1` is the A/B arm.
- `guest_reads.hpp` — `safe_span` / `safe_copy` / `safe_equal`, the bounds-checked guest reads.
  `safe_equal` optionally returns observations of its existing comparison calls. Its legacy matched
  prefix and equality result remain the cache authority; comparison argument extents include a
  differing chunk and are not physical read counts. Only the two direct image-validation branches
  publish this observation; depth/scratch validation and watch shortcuts keep their existing scope.
- `draw_resources.{hpp,cpp}` — `build_draw_frame_resources`: one draw's VS/PS resource tables to
  backend frame resources. Formerly the `build_R` lambda. It resolves buffer bindings and owns the
  per-resource loop, successful census/timing/emplace tail and first-rejection accounting.
- `image_resources.{hpp,cpp}` — `materialize_image_resource` resolves one image binding and returns
  plain Keep/Skip/Reject(reason). Its borrowed `ImageBindingContext` owns no values and is consumed
  synchronously. The original helper names remain local forwarders; their shared bodies are named
  functions here. Retained writebacks keep their explicit captures and native TLS references;
  neither context nor a local forwarder escapes. Inner-loop control stays verbatim inside the
  image function, while its caller handles the original resource-loop continuation.
  The private declaration's `PROSPER_DIAG_REF_OUTPUTS` contract preserves eight measured scalar
  associations with the caller's timing report. Its exact reference aliases, local aggregate and
  synchronous call must satisfy `tools/env/REFERENCE_OUTPUTS.md`; this does not infer general C++
  effects. The four reports that physically moved retain their baseline classifications by re-key.
- `image_resource_state.cpp` — the image materializer's mip-target consumption, texture-store slot
  selection and depth-snapshot reset helpers, over the original borrowed draw-resource context.
- `image_resource_bytes.cpp` — the image materializer's guest/host-backed resource and metadata
  copy, direct-source and tiled-staging helpers. The staging leases use the existing shared inline
  scratch pool; its ownership and the synchronous helper captures stay unchanged.
- `timing_report.{hpp,cpp}` — `report_render_timing_aggregates`: the `PROSPER_RENDER_TIMING`
  lifetime/window summaries; and `publish_renderer_timing_record`, the F8 capture's per-submit
  `RendererTimingRecord`.
- `backend_draws.{hpp,cpp}` — `build_backend_draws`: one `BackendDraw` per realized draw of a pass
  group (shaders or diagnostic overrides, `build_draw_frame_resources`, contract validation,
  poison mode, indices, per-draw census/skip diagnostics). Formerly `build_bds`. Also `clear_for`.
- `backend_timing.{hpp,cpp}` — `record_backend_timing_stats` (folds one backend call's counters
  into the submit's `RenderTiming`) and the `PROSPER_RTT_TIMING` record formatters.
- `per_target_passes.{hpp,cpp}` — `render_per_target_passes`: the `PROSPER_RTT` per-target pass
  loop (pass grouping, MRT, RTT publication, and choosing the present candidate among its passes).
  Retained clear and CPU seed selection follows resource preparation and its guest-write drain.
  Each pass owns copied clear values and immutable CPU pixel owners through rendering/diagnostics.
  It owns the callback's submission batch; when the executor marks the span
  `defer_batch_completion` (#3948 stage 2, a span followed by a dispatch) the batch is submitted
  without a wait and retired later by the executor, not at the end of the call.
- `mrt_slots.hpp` — the pass loop's MRT slot queries (`color_binding`, `active_format`,
  `active_color`, `active_color_count`), shared by the loop and the MRT census.
- `final_span_present.{hpp,cpp}` — `select_final_span_present`: at a submit's final render span,
  GPU-present the flipped front buffer (or its compute-scanout mirror) and name any decline, else
  choose the CPU fallback frame (a cached scanout target, the guest's own display buffer, or the
  retained frame) and report a present-extent shortfall. It orchestrates the pieces in
  `../../present/` over the renderer's state; the present decisions themselves live there.
- `single_framebuffer.{hpp,cpp}` — `render_single_framebuffer`: the non-`PROSPER_RTT` path, every
  draw into one framebuffer. The RTT store after it stays in the callback.
- `resolve_pass.{hpp,cpp}` — `resolve_pass`: one `CB_COLOR_CONTROL.MODE=RESOLVE` pass, a copy of
  colour0 into colour1's retained target. The pass loop's `continue` stays at the call site.
- `pass_diagnostics.{hpp,cpp}` — the pass loop's `PROSPER_*` diagnostic blocks (readback reasons,
  resource and draw-step hashes, pass/RT-group/persistent-target dumps, the pass logs, the MRT
  census, the `[mrt-alias]` mirror check, the `PROSPER_DSLOG` viewport-extent line) and the
  `PROSPER_PREFIX_INSPECT` publication `gpu_replay`'s prefix modes rely on.
- `callback_prelude.{hpp,cpp}` — per-callback setup work: `load_shader_overrides` (the REFVS /
  TESTPS / FS_SPV / SKIP_DRAW overrides, one `ShaderOverrides` value that `BackendDrawContext`
  refers to) and `materialize_dirty_dcc_clears`.
- `callback_diagnostics.{hpp,cpp}` — the callback's own diagnostics: submit-index logs, the
  diagnostic render-window selectors, the SPIR-V dump and the presented-frame dumps.

**Diagnostics keep their gate beside their report.** When a diagnostic block moves out, a gate
that is a `PROSPER_*` test moves with it, so `tools/env/check_diag_gates.py` still sees the gate
next to the report it arms (the scanner is per-file and lexical, and does not follow a gate across
a call unless an explicit supported reference-output contract declares the association). A gate
that is a value of the calling code (`rtt_log`, a hash extent) stays at the call
site, so a false gate builds no context and makes no call. When such a gate sits inside the region
being moved, end the region before it: the scanner does not follow `auto& x = ctx.x` (#3919), so
moving a `rtt_log` report makes its row vanish. That is why the single-framebuffer RTT store and
its `PROSPER_RTTLOG` report stay in the callback.

**How a piece talks to the callback.** Each extracted function takes a `*Context` struct of
references, one per callback object it touches. The callback builds it once per callback, so the
per-draw path copies nothing. The function binds each reference to the name the old code used,
and that is why the moved bodies are verbatim. Keep it that way: a context of references, built
once, bound by name. No `std::function`, no copies, and no per-draw allocation.

**Two traps when moving more code out.** A lambda inside the callback may name one of its
`static` or `static thread_local` objects without capturing it. That is legal because the object
has static storage. Once the object arrives as a context reference, the lambda can no longer see
it. If the lambda can run later (a stored writeback or a failure cleanup), bind that name with a
function-scope `static` / `static thread_local` reference, as `draw_resources.cpp`,
`backend_draws.cpp` and `per_target_passes.cpp` do. Do not edit the capture list. Second, a lambda
the callback also uses elsewhere cannot move with the code: turn it into a named function first
(as `build_backend_draws` and `record_backend_timing_stats` were), and leave a one-line forwarder
where the call sites expect the old name.

**When the static-reference binding is safe.** A function-scope `static T& x = ctx.x;` binds
**once, on the first call, forever**. A `static thread_local T& x = ctx.x;` binds once **per
thread**, on that thread's first call. So:

- Use a plain `static` reference only for an object that is the *same object on every call*: one
  of the callback's own process-lifetime statics (`g_rtt`, `skip_draws_env`). Never bind a
  per-call local, a per-submit object or a `thread_local` this way: every later call would reach
  the first call's object, and once that is gone, a dangling one.
- Use `static thread_local` for the callback's `static thread_local` objects. The reference is
  null (unbound) on a thread that has not run the binding function, so a deferred lambda that
  names it must run on the thread that bound it. The code it replaced already required that
  (storage-image writebacks run on the render thread); keep it that way.
- Anything else a deferred lambda needs must be captured by value, or captured by reference to an
  object that outlives the lambda. A `[&]` capture of a context *binding* (`auto& x = ctx.x`)
  reaches the callback's object, not the context struct (a reference captured by reference names
  the object it is bound to, CWG 2011), but never capture `ctx` itself in a
  lambda that can outlive the call: the context struct dies with the callback frame.

Where the next pieces go, and what remains in the callback, is tracked on #3892.

`rtt_dcc_capture` copies descriptor associations into seed values and restores them at replay
seed import. It retains origin history without claiming a readable live guest allocation.

`dcc_write_content` snapshots uniform-byte facts for complete known metadata planes at the
existing write-queue boundary. A missing, partial or nonuniform later write revokes the fact.
The queue retains no borrowed pointer and does not copy or scan unrelated output payloads.

`guest_layers` reads a stack of equal 2D layers (a texture, an array or cube faces) with all the
game's own levels. `texture_heap_contents` keeps the images of a texture heap in step with guest
memory through it; `texture_heap_binding` is how a draw or a dispatch gets at them and builds the
sampler. A heap is read once per span of unchanged guest memory, not once per draw.
