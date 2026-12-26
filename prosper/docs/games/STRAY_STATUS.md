---
kind: status
status: current
---

# Stray (`PPSA02101`) — status

Tracker: [#2883](https://github.com/mattias800/prosper/issues/2883). Engine: Unreal Engine 4.
Route: [`prosper/scripts/stray-PPSA02101/`](../../scripts/stray-PPSA02101/README.md).

**Rung 2, and the 3D scene renders.** `reach-first-map.pad` accepts the brightness-calibration screen
and reaches the first map (`hk_project_mainstart`). Since 2026-12-26 that map is drawn: two cats in
front of an overgrown wall, in fog, in the right colours, with no lost draws or dispatches. It was
black, and then falsely coloured, for two reasons, both general and neither in Stray's own shaders:

| symptom | cause |
| --- | --- |
| the whole scene black ([#2932](https://github.com/mattias800/prosper/issues/2932), [#3126](https://github.com/mattias800/prosper/issues/3126)) | A compute program writes the fog density into two volumes and draws then blend fog clouds into them. The renderer held no slice of those volumes yet and **cleared them to opaque black** instead of starting from what the program had just written: solid fog, everywhere, kept by the 90 % temporal history. A volume now starts from guest memory (`volume_target_contents.hpp`). |
| solarised colours that differed from run to run | The 32-slice colour grading table is one instanced draw whose program picks the slice. The per-vertex path cannot pick one and put all thirty-two in slice 0; the other thirty-one held whatever the memory had. Such a draw now always takes the merged-NGG path (`layered_draw.hpp`). |

Everything below that calls the scene black describes the state before that date.

## READ THIS BEFORE QUOTING A NUMBER FROM THIS DOC

**`max_nonblack = 0.1140` is the brightness-calibration screen, NOT the title screen.** The title
screen is **0.0069**. Both are held steady states and both look like "the run settled", so the two are
easy to confuse — and every live A/B in the section below was originally run against the wrong one.

| screen | `max_nonblack` | what it looks like |
| --- | --- | --- |
| brightness calibration | **0.1140** | **correct and complete** — three cat-head silhouettes at increasing brightness, the instruction text, the 16-step slider, `△ Defaults` / `✕ Accept` |
| title screen | **0.0069** | menu only — `START GAME` / `SETTINGS` / `CREDITS`, the version string and `✕ Select`, everything else black at 8× brightness |

The calibration screen rendering correctly is real, previously unrecorded progress: it is a full
screen of the title's own art and UI, drawn right.

**Reaching the title screen at all needs `PROSPER_NULL_PAGE=1`.** Without it a run either faults
(`rc=90`, a `[nullpage]` report) or survives and renders pure black after Accept. With it the route
still only lands roughly one run in three, so **repeat any A/B here** rather than trusting a single
arm.

**`reach-title-flip.pad` does not reach the title screen.** Measured over a 320 s run: 16 of 16
captured frames are the calibration screen at 0.1140. The route README's claim that it stops at the
title is wrong and needs correcting.

## Three routes, and which to use

| route | reaches | notes |
| --- | --- | --- |
| `reach-title-hold.pad` | the **title screen** (0.0069) | needs `PROSPER_NULL_PAGE=1`; lands about one run in three |
| `reach-title-flip.pad` | the **calibration** screen (0.1140), held | flip-anchored and deterministic — a stable oracle for that screen, and *not* a title route despite its name |
| `reach-first-map.pad` | past calibration to the first map load | |

`reach-title-flip.pad` was landed as a title route and is not one; the banner above records the
measurement. It is kept because holding calibration deterministically is genuinely useful — that
screen renders correctly — and because renaming a committed route would break every citation of it.

## Performance: this title is not GPU-bound

Measured 2026-08-29 with an F8 `.prperf` capture over a 5.02 s window at the title screen, read with
`tools/perf/performance_capture_report.py`:

| bucket | ms |
| --- | --- |
| `gpu-device` | 221.7 (≈ 4% of the window) |
| compute | 2023.8 |
| texture materialisation | 1137.4 |
| buffer copy | 602.0 |

One compute program, `0x3011300000`, accounts for ~605 ms of that at roughly 32 ms per dispatch at
3840×2160. So the cost is on the host side of the boundary, and pointing a GPU profiler at this title
answers a question it does not have. Detail on [#3126](https://github.com/mattias800/prosper/issues/3126).

### Inside the texture leaf (2026-09-04, `fc21d46ca`, 5.02 s at the title screen)

The 1110 ms above is **one class of reference and two surfaces**. Read from the same `.prperf` with
the frontend cache-outcome classes the report now prints:

| class | ms | note |
| --- | --- | --- |
| rtt | 77.3 | |
| compute | 59.9 | |
| persist_hit | 25.0 | |
| local | 17.1 | |
| persist_reuse / persist_miss | 0.0 / 0.0 | |
| **unclassified** | **930.8** | **84% of the leaf** |

The slowest single unclassified reference is 59.6 ms, and its identity is the whole story:
**3840×2160 RGBA16F, 63.8 MiB of tiled source, DCC on, a compute *and* a persistent candidate**, at
one of exactly **two alternating addresses** (`0x30784e0000` / `0x30d10f0000`) — a double-buffered 4K
HDR intermediate, re-decoded on every callback that samples it.

**Which cache state that is, derived rather than guessed.** The capture predates the
`persist_invalid` bucket, so the class is established by elimination from the witness's own fields
plus the code — and the next capture will confirm or refute it directly, which is why the bucket
exists:

| step | from | conclusion |
| --- | --- | --- |
| `persist_cand=1` | `texture_decode_cache_candidate` | no live colour or depth target, no captured host data, `cls == Texture`, format supported |
| `class=2` | the witness | `fr.is_storage_image` is `cls == StorageImage`, so false |
| `compute_cand=1` with `dcc=1` | `compute_image_candidate` requires `!compression_enabled \|\| persistent_dcc_uncompressed` | the DCC plane is all-`0xff`, so `compression_supported` holds |
| default launch | — | the cache is not disabled and its budget is non-zero |
| ⟹ | `persistent_texture_decode_cache_eligible` | **eligible** — the lookup really does run |
| `persist_miss = 0.00` over the whole window | the capture | not a miss, so the entry was FOUND |
| `persist_hit = 25.0` total, and this reference is unclassified | the capture | not a hit |

Eligible, found, and neither hit nor miss leaves exactly one state: **`resource_persistent_invalidation`**
— the entry exists and its guest bytes changed. The cache is not broken; the content genuinely is
new every frame, because a compute dispatch rewrites the surface. So no amount of cache tuning
removes this decode. Only not making the round trip does.

**Two thirds of that decode was the allocator and the kernel, not the decode.** Each reference built
two fresh value-initialised `std::vector<uint8_t>` intermediates — 66,846,720 tiled bytes and
66,355,200 linear — both past glibc's 32 MiB mmap threshold, so each was an `mmap`, 16,000 page
faults, a memset and a `munmap`, per reference. Measured standalone at this exact shape:

| | ms |
| --- | --- |
| fresh `traw`+`hlin`, copy + detile-equivalent traffic | 26.00 |
| **the two fresh zero-initialised allocations alone** | **17.84** |
| pooled `traw`+`hlin`, same copy and traffic | 6.00 |
| pooled linear only, tiled source read in place | 2.83 |

This is the same cost [#3149](https://github.com/mattias800/prosper/issues/3149) saw from outside as
`__memmove_avx512` at 14.5% self and `clear_highpages_kasan_tagged` / `map_anon_folio_pte_nopf` /
`zap_present_ptes` / `__free_one_page` under a 22.2% `do_syscall_64` — and attributed to the compute
path, because that is where it looked. It is the graphics frontend materializer.

Two more allocations of the same family sit on the same reference. The persistent cache re-stored a
fresh 63.8 MiB `source_prefix` on every invalidation (13.00 ms at this shape) — it now inherits the
allocation from the entry it replaces. The remaining one is **not** addressed:
`cached.pixels = std::move(texture_pixels)` steals the pooled `texstore` slot, so the next decode
allocates its 33 MiB output buffer fresh (~4.4 ms) — [#3310](https://github.com/mattias800/prosper/issues/3310).
Fixing it needs a decision about buffer ownership between `texstore` and the persistent cache, which
hands its buffer out as a `shared_ptr<const std::vector>` that never comes back.

### Measured on the fix, live, 2026-09-04 (#3309)

Same route and same F8 window, three arms on one binary. **The prediction was 660 ms and the
measurement is 497.7.**

| | baseline `fc21d46ca` | with #3309 | lever arm |
| --- | --- | --- | --- |
| rendered | 9.76 /s | **11.55 /s** | 10.15 /s |
| `build_resources` texture | 1110.1 ms | **497.7 ms** | 918.2 ms |
| ...of which `persist_invalid` | (no bucket yet) | 221.3 | 631.9 |
| ...of which unclassified `other` | +930.8 | +144.3 | — |
| renderer-resource | 1895.5 ms | 1384.1 ms | — |

The 63.8 MiB RGBA16F witness is **gone from the top**: the slowest unclassified reference is now
7.3 ms on a different, tiny surface (`0x30a0ac0000`, `fmt=7/1c`, `persist_cand=0`).

**The derivation above survives in direction and rank, not in magnitude, and the magnitudes are not
quotable.** It predicted `other` ≈ 0 with `persist_invalid` ≈ 900. What happened is `other` fell
930.8 → 144.3 and `persist_invalid` is the largest single class — but at 221.3, because the same
change that gave the residual a name also removed most of the cost the name was going to hold. A
prediction whose own fix invalidates its arithmetic is confirmed about *which* state, not about
*how much*.

**The lever arm's gap has a known cause, and how much of it that cause accounts for is NOT
established.** The arm returns the leaf to 918.2 rather than 1110.1. What is established, by reading
the code rather than by inference, is that at the time it ran **one of the four changes had no
off-switch** — the `source_prefix` inheritance — so it was necessarily still active in the "off"
arm, and *some* of the 191.9 ms gap is therefore it. What is **not** established is that all of it
is: the standalone figure predicts ~133 ms (13.00 ms per invalidation over ~14 references), the two
captures are separate runs, and `setup_resources` buffer copy also moved between them (512.6 → 596),
so run-to-run variance here is not zero. `PROSPER_NO_TEXTURE_PREFIX_INHERIT` exists to settle it in
one arm. Until that arm is run, the 918.2 is known to under-report #3309 by an unquantified amount —
which is a weaker and more useful statement than a number.

The disarmed arm, to be pasted rather than typed — `PROSPER_DECODE_SCRATCH_MB` is a budget, so a
malformed value keeps its 512 MiB default and leaves the pool **armed** while the run looks disarmed:

```
PROSPER_NO_DIRECT_TEXTURE_SOURCE=1 PROSPER_DECODE_SCRATCH_MB=0 PROSPER_NO_TEXTURE_PREFIX_INHERIT=1
```

**Compute rose 1981.5 → 2351.4 ms in the same window, and that is not a regression** — the window
is fixed at 5.02 s, so a pipeline that renders 18% more frames also issues more dispatches into it.
The bucket total is throughput, not cost. The discriminating pair is mean-ms-per-dispatch and
dispatch count, both of which the report already prints per program.

### The lever that is worth more than all of this

The witness says `compute_cand=1`: the surface is a **compute image candidate whose import misses
every frame**, so graphics falls through to the guest-byte decode. If that import hit, the 63.8 MiB
writeback → detile → convert disappears **on both sides of the boundary** — the graphics decode and
the compute writeback that feeds it. That is a bigger lever than every allocation above put
together. Both halves of that round trip are read together in
[#3307](https://github.com/mattias800/prosper/issues/3307): the compute side's re-tile into guest
memory, and the graphics side's read of those same bytes back out.

**WHY it misses is not established, and this paragraph used to say it was.** It read
*"`import_live_compute_storage_image` finds nothing under its key"* and *"it lives in the compute
cache's admission"*, which name one specific branch out of six — and nobody had measured which one
fires. The importer plus `borrow_cached_image_for_graphics` decline through: the consumer's own
precondition; no cache entry under the key; an entry whose export authority was never published or
was invalidated; an entry with no image; a published entry that no proof says still matches guest
memory; and a lease the renderer accepts and then rejects on format/extent/device. Every one of
those used to be the same bare `return false`.

`PROSPER_COMPUTE_BORROW_CENSUS=1` now partitions them (`[compute-borrow-census]`, four lines, every
256 submits and at exit), including the producer's own publish gate and — on a lookup miss — a scan
for a same-address entry that names the key field it disagreed on. **Read that before proposing a
fix here**; the branch it reports selects between fixes that have nothing to do with one another.

### The compute side of the same round trip (2026-09-04, `df1bbae32`)

#3309 found that two thirds of the *graphics* materializer's cost was the allocator rather than the
decode. **The compute half was still doing it**, at the same sizes and on the same surfaces.
`live_compute.cpp` gave every dispatch a fresh `make_unique_for_overwrite<uint8_t[]>` for its
full-surface intermediates — the linear buffer a tiled storage image is detiled into before it is
seeded, and the one a non-exact writeback is packed through. Stray's dominant storage geometry is
3840×2160 at 8 bytes per texel, so that is **63.3 MiB per allocation**, past glibc's 32 MiB mmap
threshold and therefore an `mmap`, 16,384 page faults as the detile touches it, and a `munmap`.

Measured on this machine, allocate-and-fill against fill-into-a-retained-buffer:

| extent | fresh alloc + fill | reused + fill | penalty |
| --- | --- | --- | --- |
| 4 MiB | 0.107 ms | 0.077 ms | 0.031 ms |
| 16 MiB | 0.644 ms | 0.459 ms | 0.185 ms |
| **33 MiB** | **7.371 ms** | **1.413 ms** | **5.958 ms** |
| **64 MiB** | **14.396 ms** | **3.117 ms** | **11.279 ms** |

The cliff between 16 and 33 MiB is glibc's dynamic `M_MMAP_THRESHOLD`, whose cap is 32 MiB: below it
the heap recycles the block, above it every allocation is a fresh mapping.

**This lands in `setup`, not in writeback**, which is why #3307's stage table does not show it: the
seed detile runs in the image-setup loop. On the dominant geometry the storage-gate census reports
`seed_skip=2469` of `evaluated=4879`, so roughly **half** of those bindings seed — and each seed is
one of these allocations. The fix is #3309's, reused: `DecodeScratchPool` from
`frontends/shared/live/decode_scratch.hpp`.

### What `layout_ms` and `watch_ms` actually are

`layout_ms` is the CPU re-tile running at memory-bandwidth speed, so it can only be reduced by
re-tiling **fewer** surfaces. `watch_ms` is **not** the page-index walk it was attributed to — and is
not yet attributed to anything else either; #3317's `mprotect` reading is a live hypothesis, not a
result. See `## Ruled out`, including which counter decides it.

### Measured on the phase timers, 2026-09-04 — setup exceeds writeback

`PROSPER_COMPUTE_PHASE_TIMING=1`, whole-run totals over **62,556 dispatches**:

| phase | total |
| --- | --- |
| **`setup_ms`** | **51,062.6 ms** |
| `writeback_ms` | 46,775.3 ms |
| ├ `writeback_images_ms` | 45,513.8 ms |
| `setup_buffers_ms` | 3,830.9 ms |
| `setup_validate_ms` | 628.9 ms |

**Setup is the larger half and had never been quoted**: #3307's stage table covers `writeback_*`
only. Roughly 46.6 s of setup is the image path — the seed detile and everything around it.

### The A/B on pooling is NULL, and why that is consistent

Three arms of #3317 against two of `origin/main`, same route, F8 at t=175 s:

| build | arms | rendered fps | mean |
| --- | --- | --- | --- |
| `origin/main` | 2 | 8.76, 9.75 | 9.25 |
| #3317 (pooled) | 3 | 8.96, 9.23, 10.06 | 9.42 |

Ranges overlap; the best branch arm beats every `main` arm and the worst loses to one. **Pooling the
allocation does not move the frame rate on this route.**

That is consistent with the benchmark rather than against it, and the reason is a number from the
same run: **the image-source snapshots average ~19.5 MiB** (13,001 of them, 247 GiB total), and the
write-watch registers **193,248 pages across 86 registrations — ~8.8 MiB each**. So the *typical*
surface here is well under glibc's 32 MiB `M_MMAP_THRESHOLD` cap, where the measured allocation
penalty is **0.185 ms at 16 MiB** rather than the 11.279 ms at 64 MiB. The dynamic threshold adapts
upward after the first free, so a repeated 19.5 MiB allocation comes from the arena; a 63.3 MiB one
never can.

**Separate what is established from what is not, because they are different halves of this
paragraph.**

*Established, and not in doubt:* the benchmark table is a direct measurement, and glibc's dynamic
`M_MMAP_THRESHOLD` is capped at 32 MiB by documented allocator behaviour. So **the pooling's value is
a step function of lease size** — large where a lease cannot come from the arena, small where it can.
That much is a finding.

*Not established:* where **this route's** leases fall relative to that step. The mean cannot say, and
that is the specific defect in the original argument — a mean is the wrong statistic when the cost
function has a **discontinuity inside the distribution**. 253,284.7 MiB over 13,001 snapshots is
equally consistent with ~3,000 allocations at 63.3 MiB (190 GiB, most of the volume and by the table
most of the *cost*) plus ~10,000 averaging 6.3 MiB. The mean reads 19.5 either way, so it cannot
distinguish the two populations and only one of them supports "the surfaces are mostly small".

**The null does not settle it either, and the reason is power rather than population.** The route's
census — `3840x2160 bpe=8 evaluated=4879 seed_skip=2469`, roughly 2,410 seeds at 63.3 MiB — predicts
**~27 s** at the table's 11.279 ms. That figure is a **whole-run** number built from a census on
`fc21d46ca` plus a 62,556-dispatch phase-timing run, while the A/B is a **5.02 s window at t=175 s**:
the two are not commensurable, and an earlier draft of this row wrongly argued "if the saving were
real the A/B could not have come back null". It could. `main` alone spans **11% at n=2** on this
route, and #3307's own conclusion is that **n<6 is unpublishable here** after a three-arm "+22%"
collapsed on the fourth arm.

So there are **four** candidates, not three, and the fourth is the most likely on these numbers:
1. the surfaces really are mostly small;
2. the micro-benchmark's tight-loop allocator behaviour does not reproduce in a live run;
3. the census and the phase-timing run are **different runs on different heads**;
4. **the saving is real and the A/B cannot see it** — the arms lack the resolving power for an effect
   of this size, which is a statement about the experiment rather than about the code.

Separating these needs a **size histogram** and an arm count that can resolve the effect, not another
mean. Do not generalise the null past this route, and do not quote the ~60x as measured.

`main` alone spans 11% across two arms, so **single-arm fps comparisons on this route are not
evidence**; the 2026-09-04 "#3309 gave +18%" figure was one arm each and has been retracted.

### The volume that is left: 247 GiB of image-source snapshots

From the same run:

```
compute_image_source snapshots=13001 253284.7 MiB storage_results=8109 181752.1 MiB
compute_snapshot_reason rmw=7945 181066.4 MiB changed=4846 70924.6 MiB
```

**176.8 GiB of it is `rmw`** — read-modify-write, storage images whose prior contents must be
brought in because the dispatch does not cover them. That is the same population as #3307's
`PARTIAL-COVERAGE` finding: 21 bindings that always seed, every one at a uniform **~0.75
poison-survival ratio**, i.e. a dispatch writing about a quarter of the surface forcing a
full-surface snapshot. At ~2,250 rendered frames that is ~5.8 snapshots and **~113 MiB per frame**,
about 1 GiB/s at 9 fps — so 30 fps would need ~3.4 GiB/s of snapshot traffic on top of everything
else.

**This is a volume problem, not a per-call cost problem**, which is exactly why pooling the
allocator made no difference. The uniformity of the 0.75 ratio across sizes from 32 K to 8.3 M
texels says it is structural (a quarter-resolution write), therefore predictable, therefore
narrowable. And it joins the lever in the section above: if
`import_live_compute_storage_image` hit, the RMW side would not need a host snapshot at all.

## The unresolved image ops — established on CALIBRATION

> **The five-op census below was read on the calibration screen**, like every other live census above
> § *The title screen's REAL numbers*. The resource-table finding it rests on is a statement about
> shader stages and holds regardless of screen; the count of five does not.

`[mimg-unresolved]` reports five image ops on one routed boot whose descriptor resolves to nothing;
every draw using those shaders is discarded. What is **established**: for the shader stages that were
dumped, the resource table is complete and correct — each declared read-only T# is present, the
SGPR-resident one under DIRECT (`sgpr_base`) provenance and the EUD-resident ones under INDIRECT
(`srt_offset = (offset_dw - num_user_sgprs) * 4`) provenance, which is exactly what the table shows.

What was **not** established at the time of that census is which stage the five failures belong to.
Every line reported `program=0x0`, because `recompile_fragment_impl` hardcoded a zero program address
([#3130](https://github.com/mattias800/prosper/issues/3130)) — so no fragment-shader recompile failure
on any title could be attributed to a shader. **That is fixed** (#3132): fragment diagnostics now carry
the real guest program address, which turns this from an inference into a lookup. The five failures
above predate the fix and were never re-attributed, so they remain unassigned to a stage — re-running
the census is what would assign them.

**Re-run 2026-09-03, on the TITLE SCREEN, and now attributed** (`origin/main` `fc21d46ca`,
`tools/screenshot`, `reach-title-hold.pad`, `PROSPER_NULL_PAGE=1`, 30 frames). Five sites again, and
`program=` is real this time:

| program | pc | op | srsrc | `written` | resource AT that key |
|---|---|---|---|---|---|
| `0x3013540000` (VS) | 32 | `0x00` IMAGE_LOAD | s8 | 0 | **`cbuf`** — plus two `vbuf`, all three at `sgpr_base 8` |
| `0x3013c60000` (PS) | 69 | `0x20` IMAGE_SAMPLE | s8 | 0 | none *that run* — see below: this stage declares image slots at dw 0, 8 **and** 16, samples all three, and which of them is intact varies per draw |
| `0x30be9c0000` (PS) | 47 | `0x20` IMAGE_SAMPLE | s0 | 0 | **`cbuf`** |
| `0x30131d0000` (CS) | 77 | `0x08` IMAGE_STORE | s0 | **1** | none at `srt=0x20` (the tag it carries) |
| `0x30131d0000` (CS) | 50 | `0x47` | s0 | 0 | **`cbuf`** |

Stage attribution: `0x30131d0000` is named by its own `[compute]` / `[compute-table]` lines; the other
three are read off the binding base, which `assign_convention_bindings` sets to 32 for a pixel stage and
2 otherwise (`kPsBindingBase`), with the two `VertexBuffer`s separating the vertex stage from compute.

Two things follow, and neither needs another run.

**`written=0` makes four of the printed fields vacuous — and `pc_res` is NOT one of them.**
`srt_tag`/`key_res` and `ud_alias`/`alias_res` are the `s_load`-tag/SRT-key and copy-alias routes, and
both only populate through a scalar write to the SRSRC range (`sreg_srt` and `sreg_ud_alias` are set by
`record_scalar_write`, which is also what inserts into `sreg_written`). So `written=0` forces all four
to null whatever is wrong, and that quadruple restates `written=0` rather than measuring anything.
**`pc_res` is a genuine measurement**: it is `by_fetch_pc(in.pc)`, a table lookup keyed by the
instruction, with no register-state guard at all — it is also the resolver's *first* route. Reading its
null as vacuous would be this section's own trap with the sign flipped, and § *MEASURED* below depends
on `pc_res=null` being real: that is precisely the ambiguity `PROSPER_DYNTRACE_FAIL=1` was run to
resolve. The route that *did* run and went unreported is
`by_sgpr_base(SRSRC)`. The pc=77 row is the internal control: it reports `written=1` and its
`srt_tag=0x20` field populates, because there its route ran.

**Three of those four had a resource at exactly the requested SGPR, of the wrong class, discarded in
silence.** `by_sgpr_base` is first-match-wins and class-blind, and the resolver took that hit and
nulled it on class afterwards. So "nothing is bound here" and "a ConstantBuffer is bound here" printed the same
line. The vertex row also settles that key collisions are ordinary rather than hypothetical on this
title: one `ConstantBuffer` and two `VertexBuffer`s share `sgpr_base 8`. Both the lookup and the
diagnostic are fixed in #3126's PR; the lookup fix **does not by itself resolve any of these five**,
because none of these tables holds an image-class resource at the requested key at all.

**One dispatch pair shows the classification itself is unstable.** Compute `0x30131d0000` publishes the
descriptor at `s0` as `class=2` (Texture, `[compute-table] … addr=0x30c5150000 size=16588800 sgpr=0
pc=50`) on one dispatch — where pc=50 resolves through `by_fetch_pc` — and as a `ConstantBuffer` on
another, where it does not. Every other producer of a compute resource sets `sgpr_base = 0xFFFFFFFF`,
and `build_shader_resources`' `sharp[3]` loop is class-static, so this came from one of the two loops
that classify a user-data slot by a four-dword V#-shape test on bytes that differ per dispatch — which
is consistent with this title's own `PROSPER_SHARPLOG` figure of **16 textures dropped "claimed by the
V# path"** (#3126, 2026-08-30). CONFIDENCE: MED on that attribution, HIGH that the class of one slot
changes within a single run.

This is deliberately **not** a re-assertion of the "present at the right SGPR and mis-classified as a
buffer" claim that #3126's 2026-08-30 thread retracted: that retraction was scoped to the three big
compute stages, whose tables were shown complete, and it stands. What is added here is a different
stage and a different kind of evidence — a class that changes between two dispatches of one program.
An earlier usage-driven fix attempt is also already recorded there as not firing; do not restart from
it without reading why.

**MEASURED, same route, `PROSPER_DYNTRACE_FAIL=1` — the five sites have no descriptor bytes to find, by
either route.** `resolve_dynamic_fetch` handles the direct case as well as the table one:
`untouched_seed_range(tbase, 8)` publishes a `SrtUse` with the live eight dwords and `use_pc`, which
becomes `fetch_pc` provenance — the resolver's *first* lookup. So `pc_res=null` could have meant "the
fold declined the bytes" or "it produced them and materialization dropped them", and `[dyntrace]`
separates those in one line:

```
MIMG pc=32 op=0x00 srsrc=s8  ssamp=s0   have_t8=0 seed_t8=0  key=0xffffffff  t8=<unknown>
MIMG pc=69 op=0x20 srsrc=s8  ssamp=s72  have_t8=0 seed_t8=0  key=0xffffffff  t8=<unknown>
MIMG pc=47 op=0x20 srsrc=s0  ssamp=s8   have_t8=0 seed_t8=0  key=0xffffffff  t8=<unknown>
MIMG pc=50 op=0x20 srsrc=s0  ssamp=s8   have_t8=0 seed_t8=0  key=0xffffffff  t8=<unknown>
MIMG pc=77 op=0x08 srsrc=s0  ssamp=s0   have_t8=1 seed_t8=0  key=0x20        t8=3096cb00 c0d00000 …
```

Every `written=0` site is `have_t8=0 seed_t8=0`: no traced T#, **and** the entry user-data bytes were not
a plausible T#. The `written=1` row is again the control — `have_t8=1`, `key=0x20`, real descriptor
words, the one site whose route ran.

**The zero is a measurement, not a silence, because both routes demonstrably fire elsewhere in the same
run**: 29 lines `have_t8=1 seed_t8=0` (traced), 21 `have_t8=0 seed_t8=1` (plausible seed), 9
`have_t8=0 seed_t8=0`. A working seed for contrast: `pc=82 srsrc=s0 seed_t8=1 → base=0x3072050000
240x1`. Without that population the null would be void rather than negative.

**No lookup route could have resolved these five** — which is why #3313's class-filtered lookup,
correctly, resolves none of them. Beyond that the attribution is **OPEN**, and two attributions have
already been proposed and withdrawn; read the next two paragraphs before proposing a third.

**Withdrawn 1 — "#305/#3137 user-data window family".** The `[resdump]`/`[udcand]` output of the same
run does not support it. #305's condition is a programmed block *larger* than the pipeline's user-SGPR
window; site 1 declares `range=[0,20)` and the failing `srsrc=s8` is user-data dword **0**, the very
first dword of that window (#305 measurement 4: user data begins at shader SGPR `s8`). `0x3013c60000`
declares `[0,30)` likewise. `[udcand]` reports **`FITS-BLOCK`**, not a misfit. The one real link is that
`0x0004dfac` appears three times in the block and #305 records that constant family — but it is a V#
`dword3` in this title, so its presence is what a V# looks like, not evidence of a window fault.

**Withdrawn 2 — "a texture descriptor is being consumed as a buffer".** The bytes at that offset are
**present, readable, and a well-formed V#** — which is the opposite of a misclassified T#:

```
[resdump] sgprs@0x8c: 2f65b3cc 00100030 00000010 0004dfac  40f1a5c0 00100020 00000003 0004dfac …
   dw0..3 as V#: base=0x302f65b3cc stride=16 num_records=16 size=256   -> V#-shape gate PASSES
   dw4..7 as V#: base=0x2040f1a5c0 stride=16 num_records=3  size=48    -> V#-shape gate PASSES
   dw0..7 as T#: base=0x302f65b3cc00 65x1 type=0                       -> bad-image-type
```

Two consecutive four-dword V#s, both with plausible PS5 guest VAs. So `seed_t8=0` is a *shape* verdict,
not a residency one, and the V#-shape gate is not misfiring on ambiguous bytes: it is claiming bytes
that really are a V#. `sharp[0]` declares one slot at `offset_dw 0` and `sharp[3]` two at 8 and 12,
which maps exactly onto this stage's `[b4 cbuf s8] [b2 cbuf s16] [b3 cbuf s20]` (VS `user_sgpr_base = 8`).

**And it is OBSERVED, not just derived — the same slot is dropped for both reasons in one run.**
`tex_drop` keys on the reason as well as the slot, so both buckets print:

```
[sharp] ud=0x21e0e55590 ro[0] offset_dw=0 size=0 DROPPED as texture: claimed by the V# path
[sharp] ud=0x21e0e55590 ro[0] offset_dw=0 size=0 DROPPED as texture: degenerate T# (bad-image-type)
        base=0x300ae8fb5400 13713x11172x1 type=0 fmt=0
        raw 0ae8fb54 00000030 0ae8fd64 00000030 00000000 00700000 00000000 00000000
```

Run-wide: **97 `claimed by the V# path`, 4 `degenerate T# (bad-image-type)`**. Read those counts
correctly, and note the two buckets do not even count the same thing: `tex_drop` dedupes on
`(user-data block, slot, WHY-STRING)`, and the `why` string is a fixed literal for the V# bucket but
**embeds the raw descriptor dwords** for the degenerate bucket. So 97 is a count of distinct
`(block, slot)` pairs — one block contributes one however many draws hit it — while 4 counts distinct
*payloads*, which may all belong to **one** block. Neither is a draw count, and no distribution over
blocks is derivable from the 4. What the second bucket does establish is the thing that matters:
where the V# path did *not* claim the slot, the texture decoder reached those bytes and rejected them
exactly as derived above. The prediction is measured.

**The discriminator between the two buckets is one half-word**, and it is derivable from the raw dwords:
`dw1`'s upper half is the V# `STRIDE` field. `0x00100030` → stride 16 → the read-only V# gate claims it;
`0x00000030` → stride 0 → `!d.stride` rejects, the slot falls through to the texture loop, `type=0`,
`bad-image-type`. Nothing else about the two buckets differs in kind.

**Three different contents at one declared slot in one run**, none of them an image:

| observed at user dwords 0..7 | as a V# | as two 64-bit pointers |
| --- | --- | --- |
| `2f65b3cc 00100030 00000010 0004dfac …` | base `0x302f65b3cc` stride 16, 16 records | not pointer-shaped |
| `0ae8fb54 00000030 0ae8fd64 00000030 …` | stride 0 → rejected | `0x300ae8fb54`, `0x300ae8fd64` (Δ `0x210`) |
| `2f70fbb8 00000030 2f70fdcc 00000030 …` | stride 0 → rejected | `0x302f70fbb8`, `0x302f70fdcc` (Δ `0x214`) |

Both `bad-image-type` samples are two clean, adjacent guest pointers plus a constant `0x00700000` at
dword 5, and **both lines carry the same `ud=`** — one block, two different payloads. That is the
load-bearing claim in this paragraph, so here are the two lines rather than a description of them:

```
[sharp]   ud=0x21e0e55590 ro[0] offset_dw=0 size=0 DROPPED as texture: degenerate T# (bad-image-type)
          base=0x300ae8fb5400 13713x11172x1 type=0 base_array=0 fmt=0
          raw 0ae8fb54 00000030 0ae8fd64 00000030 00000000 00700000 00000000 00000000
[sharp]   ud=0x21e0e55590 ro[0] offset_dw=0 size=0 DROPPED as texture: degenerate T# (bad-image-type)
          base=0x302f70fbb800 14129x15812x1 type=0 base_array=0 fmt=0
          raw 2f70fbb8 00000030 2f70fdcc 00000030 00000000 00700000 00000000 00000000
```

`grep 'degenerate T#' | grep -oE 'ud=0x[0-9a-f]+' | sort | uniq -c` over that run returns
`2  ud=0x21e0e55590` — the whole bucket, one block. So what these show is variation *between draws of
one block*, and it is derivable precisely because the dedupe key embeds the payload: the property that
makes the count useless is what makes the variation visible.

The **first** row of the table above is a different instrument — the `[resdump]` block quoted earlier
in this section, not a `tex_drop` line — so "a third draw" is an inference from two sources rather than
a reading of one, and it is not needed: the two lines above already establish per-draw variation on
their own. What is directly observed is that in none of the three payloads did the declared image slot
hold an image descriptor.

**Settled: the guest declares an eight-dword T# there.** `PROSPER_SHARPLOG=1` together with
`PROSPER_DYNTRACE_FAIL=1` — both are needed, because `[sharp]` keys on `ud=` and only `[resdump]` ties a
`ud` pointer to a code address, and the pointer differs between runs:

```
[sharp] ud=0x21e0e55590 nsgpr=32 base=8 eud_size_dw=0 srt_size_dw=0 counts: ro=1 rw=0 samp=0 cbuf=2 direct=11
[sharp]   ro[0]:   bits=0x0000 offset_dw=0  size=0        <- eight-dword T#
[sharp]   cbuf[0]: bits=0x8008 offset_dw=8  size=1
[sharp]   cbuf[1]: bits=0x800c offset_dw=12 size=1
[sharp]   direct[8]:  sgpr=16      (type 8  = vertex buffer)
[sharp]   direct[10]: sgpr=18      (type 10 = vertex attrib)
```

So the **declaration and the memory disagree at slot 0 and nowhere else**: an 8-dword read-only image is
declared at user dword 0, and what is there is two well-formed 4-dword V#s. That kills reading 2 above
(it is not a genuine V# slot prosper mis-declares).

**The seeding base is right, corroborated twice and independently of the disagreement.** The declared
layout occupies dwords 0..19 and `[resdump]` reports `user_data_range_end = 20` — exact. And
`direct[8]`/`direct[10]` at dwords 16 and 18 land on two mapped 64-bit guest pointers, the first of
which dereferences to a well-formed V#:

```
[direct-reject] type=8  sgpr=16 words=0a852a6c:00000030:a0eeabd0:00000022   (two pointer pairs)
[direct-deref]  type=8  sgpr=16 at=0x300a852a6c -> base=0x2120e82400 rd=1 size=192 stride=32 fmt=11
[direct-deref]  type=10 sgpr=18 at=0x22a0eeabd0 -> base=0x2020f80026e0 rd=0 size=65024 stride=4
```

An eight-dword shift of the window would have to put a cbuf V#'s leading dwords exactly where two
dereferenceable guest pointers are. So this is not a seeding fault.

The shader-SGPR half of the mapping (`user_sgpr_base = 8` for a non-PS stage, hardcoded in
`build_stage_table`) is corroborated separately, and cheaply: this stage declares **exactly one**
read-only image, at user dword 0, and has **exactly one** image op, naming `s8`. Under the +8 mapping
those are the same slot. If the mapping were wrong, that agreement would be a coincidence.

**Therefore the classification fix cannot fix this site — falsified from the bytes, no run needed.**
The direction #3126's thread has circled since 2026-08-30 is "let usage, or the declared width, beat the
V#-shape heuristic". Suppose it did, and slot 0 were never claimed as a V#. The read-only texture loop
would then decode those same eight dwords as a T#: `type = (t[3] >> 28) = (0x0004dfac >> 28) = 0`, and
`valid_image_type` admits only 8..15 (`agc_shader_layout.hpp:183`), so
`image_descriptor_reject_reason` returns **`bad-image-type`** and the slot is dropped anyway. Same
rejection, a different `continue`. **The defect is upstream of classification entirely.** A
classification change may still be right on its own merits for other titles; it is not this site's fix,
and an A/B of it here would come back "unchanged" for a reason that has nothing to do with the change.

**Instrument note, so nobody reads a signal into it.** The run reports 235,016 `[direct-reject]` against
235,008 `[direct-deref]`. That near-parity is structural, not a finding: the deref line is printed
*inside* the reject branch (`agc_shader_layout.cpp`, the `#2412` block) and only when `d.base` is
mapped, so derefs are a subset of rejects by construction and the 8-line difference is 8 slots whose
base was zero or unmapped. Both lines describe one event.

**Resolved on the `PROSPER_UDPROV` run: a declared descriptor slot is partially rewritten between the
pipeline bind and the draw, and whichever slot the sampled op needs is sometimes the mangled one.**

The pixel stage `0x3013c60000` makes this exact, because it has several image ops and its slots fail
*independently*. It declares four read-only slots:

```
[sharp] ud=0x21e0e52b48 nsgpr=32 base=0 eud_size_dw=28 counts: ro=4 rw=0 samp=4 cbuf=2 direct=11
[sharp]   ro[0]: offset_dw=0  size=0     ro[1]: offset_dw=8  size=0
[sharp]   ro[2]: offset_dw=16 size=0     ro[3]: offset_dw=32 size=0 (EUD)
```

In one run, exactly two of them are dropped, and exactly the two ops that sample those two slots fail —
a **1:1 correspondence, with the third op never appearing**:

| slot | outcome that run | op sampling it |
| --- | --- | --- |
| `ro[0]` dw0 | `DROPPED as texture: claimed by the V# path` | `pc=82 srsrc=s0` → `[mimg-unresolved]` |
| `ro[1]` dw8 | kept — `[b37 tex s8]` in both available lists | never fails |
| `ro[2]` dw16 | `DROPPED: degenerate T# (base-below-low-pointer-guard) base=0x9200` | `pc=89 srsrc=s16` → `[mimg-unresolved]` |

So "the descriptor is absent" was never the right description. **`ro[1]`'s eight dwords decode as a
perfectly ordinary render-target-sized texture** — `base=0x307c620000 1920x1080 type=9 (2D) fmt=36
tile_mode=27 base_level=0` — and its op resolves. The failures track the slot, not the shader.

**The provenance says what mangles a slot, and it lands MID-DESCRIPTOR.** The pixel stage's own block
is `base=0xc` (`SPI_SHADER_USER_DATA_PS_0`; `[udprov]` dumps all three candidate bases per stage, and
`0x8c` is the *GS* block, i.e. the vertex stage's — do not read the PS's failure off the `0x8c` rows):

```
base=0xc  dw0..dw3   @d564819 / q3, f2990      <- rewritten, next frame, different queue
          dw4..dw29  @d564801 / q1, f2989      <- same fold as the bind at i564796/q1,f2989
draw_order = 564827
```

`ro[0]` occupies dwords 0..7, so the split falls **four dwords into an eight-dword descriptor**. Its
surviving tail still looks like a T# tail (`00000000 00700000 006b0000 003070c0`, near-identical to the
intact `ro[1]`'s `00000000 00700000 006b0000 00307d62`), while its head is now a V#
(`base=0x20e0e42400 stride=16 num_records=8`) — which is precisely why that slot prints `claimed by the
V# path`. A producer rebinding an image slot would write all eight dwords; writing exactly the first
four is a **different producer with a different layout**, one for which dwords 0..3 are a four-dword
slot.

The vertex stage shows the same shape at its own boundary: `base=0x8c` splits at dword 8, exactly the
extent of its single declared `ro[0]`, `dw0..7 @d564823/q3,f2990` against `dw8..19 @d564799/q1,f2989`.

**This does not name a fix, and two obvious ones are already dead.** `RESOURCE_BINDING.md` § Ruled out
records that giving DcbFinal its own `GpuState` was tested and ruled out as a fix, and that re-seeding
the block from the `[udcand]` implied offset is falsified — and this run agrees with the second
independently: `[udmap] … specials raw=[0,20) seeded=0 implied=0`, i.e. the implied-seed search finds
no better offset. What is new is that the corruption is a **partial, mid-descriptor overwrite from the
following frame's fold**, which is a sharper statement than "the block is wrong".

**Update (#4540): the q3 "DcbFinal" fold was not a hardware queue.** It was prosper executing
`sceAgcCbBranch` (`w1KFAHVqpaU`) targets at the moment the guest *recorded* the branch, against
whatever pipeline the previous fold left bound. The firmware writes a 14-dword conditional
indirect-buffer packet (opcode `0x3F`) and submits nothing; prosper now does the same and runs the
target when the command processor reaches the packet inside the buffer that carries it. So there is
no separate ring whose ordering contract was unknown, and the split-register-file lever
(`PROSPER_AGC_SPLIT_FINAL_STATE`) is removed. On Kena (`PPSA01802`) refused programs went from
26/25/5 to 6/6/2 (vertex/fragment/compute, `prosper-app` default launch with `PROSPER_NULL_PAGE=1`,
240 s, no input; one control run on main, two runs with the change, and a third with the change read
11/12/4). That is the likely producer of the "following frame's fold" overwrite above; **not yet
re-measured on this title**.

**Two things here bear on #305 and belong in that issue, not this one.** First, the recorded frontier
signature — "the pipeline was bound in a `q1` (Dcb) fold *N*, while the … user-data block was written
in the following `q3` (DcbFinal) fold *N+1*" — reproduces here on a third title, and the decisive
measurement #305 names (queue identity beside `command_order`) is what produced these numbers. Second,
a **counter-example to a recorded observation**: #305 says the signature "appears in 8/12/28-dword
vertex windows and not in 30/32-dword" and that pixel stages in that run had 30-dword windows. This
pixel stage declares `[0,30)` and shows the split. Window fit does not predict the result here.
(The GS-versus-PS asymmetry is *not* a tension — that acceptance test is retired; see § Current
frontier.)

**What is still open** is reading 1 versus reading 3: the guest wrote V#s into a slot it declares as a
T# (a guest/driver-state question), or the image op sits on a path this binding never serves. Two
next steps, in order:

1. **Free — grep the run we already have.** `PROSPER_SHARPLOG`'s `tex_drop` names why a declared
   texture slot was dropped: `[sharp] ud=0x21e0e55590 ro[0] offset_dw=0 size=0 DROPPED as texture: …`.
   If it says `claimed by the V# path`, the chain is closed end to end from one log; if it says
   `degenerate T# (bad-image-type)`, the V# path never even claimed it and the paragraph above is
   already the whole story.
2. **One run — `PROSPER_UDPROV=1`** (with the same two switches). It records each SH register's
   last-write `command_order` and path into the per-draw snapshot, which answers the only question
   left: who last wrote user dwords 0..7 before this draw, and did a T# ever occupy them. Read dwords
   0..7 against 8..19 in the same snapshot; the second group is known-good, so it is a built-in
   control. **If dwords 0..7 come back with an OLDER `command_order` than 8..19, do not quietly
   resurrect #305's founding premise** — "the user-data block is a previous pipeline's leftover" is
   recorded as falsified in `RESOURCE_BINDING.md` § Ruled out, measured at 21 stages on other titles,
   so a contrary result here is a new finding that has to be argued against that measurement, not a
   return to it.

Note the scope: the `have_t8=0 seed_t8=0` result above covers all five sites, and the byte-level reading
was first established for site 1 only. The `PROSPER_UDPROV` run extends it to the pixel stage, and in
doing so shows the census row above is **run-specific**: on that run `0x3013c60000` fails at `pc=82
srsrc=s0` and `pc=89 srsrc=s16` and resolves `s8`, the exact complement of the earlier run. Read the
census as a sample of a varying state, not as a property of a shader.

Separately, four stages declare a *writable* 8-dword T# that reaches no resource table at all
([#3128](https://github.com/mattias800/prosper/issues/3128)); one of them has four image ops against a
completely empty table. Whether that is what its image ops want is untested — see Ruled out.

## The dropped-draw census — measured on CALIBRATION

> **VOID as title-screen evidence, and this warning covers BOTH censuses below it.** Every number in
> this section was read on the brightness-calibration screen (`max_nonblack` 0.1140), not on the
> title screen (0.0069). The section is kept because these numbers are cited elsewhere and need
> somewhere to point — **not** because anything in it survives as title-screen evidence. An earlier
> version of this banner claimed two *mechanism* findings did survive: that no `CB_TARGET_MASK`
> register is being lost (so this is not the *Oregon Trail* defect #1946), and that the
> colour-masked-off draws come from one shader. Both are marked VOID in `## Ruled out`, and the
> banner cannot exempt them: a trace that ran only on calibration says nothing about which registers
> reach the GPU on the title screen, mechanism or quantity. Every number here describes the wrong
> screen. Do not
> quote the 1024, the 7, the 32,649 or the 92% as facts about the title screen; § *The title
> screen's REAL numbers* has that screen's own census, and it disagrees.

`PROSPER_DROPPED_DRAW_CENSUS=1` on the **calibration** route, at 1024 discarded draws:

| reason | count | targets |
| --- | --- | --- |
| `no-effect(early)` | 1015 | `0x9fc0000000` (511), `0x9fc2000000` (504), two others |
| `shader-recompile` | 7 | `0x9fc2000000` (4), `0x9fc0000000` (3) |

So **on calibration** the unresolved image ops cost 7 draws, and nearly everything discarded is
dropped because every colour target's write mask is zero with no depth/stencil side effect. That
conclusion does **not** transfer: the same census on the title screen reads ~3800 `shader-recompile`
of 8192 discarded.

**But the dropped draws are not where the missing picture is either.** `PROSPER_COLORSTATETRACE=1`
over a shorter window traced **32,649** draws, and every single one carries a *decoded*
`CB_TARGET_MASK` — the presence flag is 1 on all of them, so no register is being lost, which is what
would have made this the *Oregon Trail* defect (#1946):

| `CB_TARGET_MASK` | draws |
| --- | --- |
| `0x0f` | 26,774 |
| `0xff` | 1,655 |
| `0x07` / `0x0c` | 884 / 838 |
| **`0x00`** | **2,498** |

Roughly **92% of draws write colour and execute**. The colour-masked-off draws all come from **one**
fragment shader, `0x3010660000`, which exports a full `0xf` colour mask and runs with
`DB_DEPTH_CONTROL` `0x70`/`0x62` — Z_WRITE off, no stencil — so under the RDNA rule (the masks are
upstream hardware gates that an export can narrow but not enable) they genuinely write nothing, and
`PROSPER_FORCE_COLORWRITE=1` admitting them makes the composite worse.

**So the title screen is missing content while the overwhelming majority of its draws execute** — but
see the frame dissection above before concluding, as I did at first, that the discarded draws
therefore do not matter. They are few and each one is full-screen. The one thread still worth pulling on the dropped side is whether `CB_TARGET_MASK=0` is
*stale* for that shader rather than current — #1706 established that prosper's decoded
`CB_COLOR_CONTROL.MODE` is not per-draw-trustworthy because a utility sequence's bits stay latched
onto later ordinary draws, and the same shape would explain one shader consistently reading zero.

## The title-screen frame, dissected offline

A **captured F9 bundle of the title screen already exists** and reproduces the defect deterministically
without booting the game — the fastest loop this title has. Its submit-14072 capsule inspects as:

```
submit=14072 3840x2160 draws=92 computes=53 operations=156 shaders=113 failed=11
```

**Eleven of 156 operations never realize** — ten draws and one dispatch — and every one of the
`shader-recompile` drops is a **full-screen 3840×2160 pass** with `CB_TARGET_MASK=0xf`, scissor
`0,0..3840,2160`, alternating between the two swap targets `0x9fc0000000` / `0x9fc2000000`. That is
why the count looked negligible and the picture is not: seven-to-eleven draws is nothing by count and
the whole composite by area. **Do not dismiss these by draw count** — that mistake is what sent this
investigation down the `no-effect` path.

`gpu_replay --retry-failed-stage <failure>:<stage>` with `PROSPER_DBG=1` names each cause exactly:

| failure | stage | reject |
| --- | --- | --- |
| 1, 2 | vertex `0x300f190000` | `v_mbcnt_lo/hi_u32_b32` cross-lane, rejected at **pc=4** -- see the correction below |
| 3 | fragment `0x30be800000` | MIMG `op=0x1`, `recompile-reject-mimg-address extra=1` at pc=134 |
| 6-9 | fragment `0x300c010000` | `s_mov_b32 s0, m0` — `scalar-data-reject pc=37 special=s124 tracked=0` |
| 10 | compute `0x300e390000` | **superseded — see the subsection below.** Recorded here as the same `s_mov_b32 sX, m0` at pc=157, behind a `nested-backedge-in-body` loop reject at pc=688. The live reject is at **pc=4**, and the pc157 save is its cause only at one remove (#3308) |

Two more fragment programs fail in other draws of the same frame: `0x300e500000` (`unsupported=29`,
first reject pc=20) and `0x3011560000` (`unsupported=1`, first reject pc=383).

The vertex one is the deepest, and **two things recorded here were wrong**; both were re-measured on
2026-09-01 against the same capsule (#3135).

`0x300f190000` contains **both** MBCNT forms: the canonical all-ones lane-id pair at pc 4/7 *and* four
general **SGPR-mask** MBCNTs at pc 277-286. The reject is at **pc=4**, not at 277-286 -- the all-ones
pair is lowerable on its own, and the presence of a non-all-ones form anywhere in the program is
exactly what sets `logical_mbcnt_invalid` and disqualifies the whole-program `ngg_logical_lane` model,
so the failure surfaces at an instruction that is not the cause. The reject line now names the
disqualifying pc (`mode=unsupported-in-stage reason=mbcnt-cross-lane stage=vertex form=all-ones
wave=none disqualified-by-general-mask-pc=277`).

**And MBCNT is not the frontier.** With the MBCNT satisfied by a throwaway probe, the live-config
`gpu_replay --retry-failed-stage 1:1` reject moves ten instructions, to `pc=14 ds_write_b32`
(`--retry-failed-chain 1`: `pc=116 ds_read2_b32`). The program is a **merged NGG ES+GS threadgroup**,
not a vertex shader: 288 instructions carrying LDS traffic at four offsets, three `s_barrier`s,
`s_bcnt1_i32_b64` x2, `s_pack_ll_b32_b16`, two `v_add_nc_u32_dpp row_shr` cross-wave scans,
`v_readlane_b32` x2, `s_sendmsg(MSG_GS_ALLOC_REQ)` and `exp prim`. It computes an NGG
vertex/primitive compaction: per-wave popcounts published to LDS, a DPP prefix sum across waves, and
`v_mbcnt` for the within-wave prefix. `rdna2_to_spirv.cpp` fails all of it closed on purpose -- its
comment says the wave approximations are "an exception for the one captured Astro wrapper, not a
property of the GS_ALLOC_REQ opcode". **The gap is a missing WAVE, not a missing lowering**: a Vulkan
vertex stage has neither shared memory nor any promise that a subgroup is the guest wave, so the
honest home for this program is a mesh shader. See `RECOMPILER_REMAINING.md` § Ruled out.

**Reproducing any of it takes seconds, not a boot:**

```bash
gpu_replay <capsule>.prgcap --inspect-only                     # the failure/operation list
PROSPER_DBG=1 gpu_replay <capsule>.prgcap --retry-failed-stage 6:1
gpu_replay <capsule>.prgcap --dump-failed-shader 1:1 vs.bin    # the raw guest program
```

### The compute program `0x300e390000`, decoded — and why its reject PC misleads twice

```
[compute] skip unsupported program 0x300e390000 reason=cfg-recompile-reject mode=unresolved-operand
          pc=4 words=d746000b,0401060e len=2 fmt=9 op=0x346
```

`d746000b 0401060e` is **`v_lshl_add_u32 v11, s14, 3, v0`** (llvm-mc; `gfx1010` and `gfx1030` agree —
VOP3A `VDST=11`, `SRC0=14` = s14, `SRC1=131` = inline constant 3, `SRC2=256` = v0, no
abs/neg/omod/clamp/op_sel). It is the kernel's own global-thread-index computation: workgroup-id X
times the workgroup width, plus the local invocation id, four dwords into the program.

**`op=0x346` is not a missing instruction.** prosper has lowered `v_lshl_add_u32` since long before
this title was tracked (`rdna2_emit_alu.cpp:4844`), and it is already on the B32 VOP3 source-width
allowlist (`rdna2_cfg_support.hpp:1304`). The line says so itself: `mode=unresolved-operand`, not
`unknown-encoding` — the field #2412 added precisely so a census can tell "implement this" from "the
operand did not resolve".

**The register is the whole story.** `s14` is both the compute stage's workgroup-id X *and* the
register this shader saves M0 into, at pc157 (`be8e037c`) and again at pc274. #3133's CFG-dispatcher
re-arm stamped its entry-M0 token on a **whole-stream** MAY set at **every** block entry — the
program's own entry block included, where nothing has executed and no save can have run. The read at
pc4 was therefore refused for a save 153 dwords *ahead* of it. #3308 replaces that with an
entry-rooted forward MAY dataflow; the reject then moves to pc145 and the emitted-word count from
3220 to 8931.

### What #3308 is worth on this screen — length-matched

12 frames per arm, same route and warmup, back to back. **Run lengths must match**: an earlier
unmatched pair (30 frames vs 12) produced *three* false readings from one comparison, in both
directions — a program that looked newly skipped was actually newly *fixed*, a program that looked
fixed was unchanged, and a `[mimg-unresolved]` "10 → 4" improvement was not one.

| | `origin/main` | with #3308 |
| --- | --- | --- |
| programs skipped | `0x300ba70000`, `0x300e390000`, `0x30131d0000` | `0x300e390000`, `0x30131d0000` |
| reject PCs | pc=3, pc=4, pc=50 | **pc=412**, pc=50 |
| `[mimg-unresolved]` | 8 | 8 |
| `max_nonblack` | 0.0052 | 0.0052 |

Two effects, both real: `0x300e390000` advances pc4 → pc412, and **`0x300ba70000` stops being skipped
altogether** — it was rejecting at pc=3, three dwords in, on the same entry-block token. Nothing
regresses. `0x30131d0000` is unchanged at pc=50 and is *not* a second program fixed.

**The screen does not change**, because the two programs that still drop take the picture with them.

**It still does not compile, and the remaining blocker is unrelated to either.** Live, with a native
64-wide subgroup adopted, the reject moves to **pc412** — `s_mov_b64 exec, s[74:75]`, where the pair
is a wave mask the guest spilled through a scalar copy and a `v_writelane`/`v_readlane` lane slot and
reassembled. That is the wave-model frontier, tracked as **#3311**, and it is the last recorded
blocker for this program. Title-screen visuals with #3308 are **unchanged at `max_nonblack` 0.0052**
against a 0.2824 oracle, so clearing this program's first link is not evidence about the background —
and clearing its second is not known to be either.

**The whole chain is reproducible offline, CPU-only — no boot, no GPU, seconds per iteration.** The
program's bytes sit in every checked-in Stray F9 bundle, and `tools/shader_inspect` runs the entire
compute translator on a raw dump:

```bash
PROSPER_DBG=1 ./build-linux/shader_inspect <prog>.bin --stage compute
```

Its default launch shape is deliberately empty, which moves the decline to sites the live translation
never reaches — on this program, to pc145 rather than pc412. Pass
`PROSPER_SHADER_INSPECT_WAVE_SIZE=64`, `PROSPER_SHADER_INSPECT_NATIVE_SUBGROUP=64`,
`PROSPER_SHADER_INSPECT_USER_SGPRS=14` and `PROSPER_SHADER_INSPECT_TGID=xyz`, and the tool then
reports `[subgroup-width] device=64 ... native_subgroup_size=64` and the **same reject PC and words as
the live boot**. Verified against a live run on 2026-09-04: with those four supplied it is a faithful
offline oracle for this dispatch; without them it names the wrong instruction.

## The scene targets are black AT SOURCE

The obvious next hypothesis after "most draws execute" is that the world renders into an offscreen
HDR target and the tonemap/composite that reads it is lost. **It is not.** Every render target the
title-screen frame samples can be dumped straight out of the capture — no boot, no guessing which
draw wrote what:

```bash
gpu_replay <capsule>.prgcap --dump-rtt-seed 0x3096fd0000 out.bin   # writes a BMP
```

| seeded target | format | brightest channel |
| --- | --- | --- |
| `0x3096fd0000` 3840×2160 | rgba16f | 5 |
| `0x30a4a20000` 3840×2160 | rgba16f | 0 |
| `0x3071dd0000` 1920×1080 | r11g11b10f | 6 |
| `0x300a790000` / `0x3025380000` 480×270 | r11g11b10f | 4 / 0 |
| `0x3092b10000` 3840×2160 | rgba8 | 0 |

Every HDR scene target is black at source, so the world's colour never exists to be lost downstream.
**This is not a composite defect.** The draws run and write nothing — the same family as *Grand Theft
Auto V* and *Sonic Frontiers*, not a missing pass.

**Two of the targets are traps rather than evidence.** `0x3094b60000` and `0x30a29e0000` score
`nonblack=0.2543, mean=63.8` — by far the brightest things in the frame — and both are a **white
quadrant covering the top-left 1920×1080**, i.e. prosper's own seed-miss fill. `0x30563d0000` carries
the seed-miss *gradient*. A brightness metric ranks all three above any real content in this frame,
which is the recorded hazard: open the image before believing the number.

## Measured on CALIBRATION, and only one row survives as title-screen evidence

(The one is the composite/tonemap row, which was established on the title-screen bundle. An earlier
version of this section counted two, by crediting the colour-write-mask row with a surviving
"mechanism" its own VOID marking denies.)

Every number in this table was read on the 0.1140 calibration screen. The table is kept because it is
cited, and annotated because three of its four rows were read as ruling out causes on the title
screen, which they cannot do. **The next section has the title screen's own numbers, and they
disagree.**

| candidate | measurement (calibration) | title-screen status |
| --- | --- | --- |
| dropped draws | 7 `shader-recompile`, ~30,000 draws executed | **FALSIFIED for the title screen** — ~3800 there, see below |
| skipped compute | `0x300ba70000` executed **7455**, skipped **2** (`PROSPER_COMPUTE_PROGRAM_CENSUS=1`) | superseded — on the title screen it was skipped outright at pc=3, and #3308 removes that skip |
| lost colour write masks | present and decoded on 32,649 of 32,649 traced draws | **VOID** — a trace run only on calibration says nothing about which registers reach the GPU on the title screen |
| composite / tonemap | the HDR sources are black before it runs | holds — established on the title-screen bundle |

## The title screen's REAL numbers (measured on a 0.0069 frame)

Everything above this section that quotes a live census was measured on calibration. Each such
section carries that warning **at its own head, above the first number it covers** — a retraction a
hundred lines below the number it retracts is one most readers never reach, and a banner placed
mid-section silently exempts whatever sits above it. These are the
title screen, `PROSPER_NULL_PAGE=1`, census read at the same cumulative total in every arm:

| | calibration (0.1140) | **title screen (0.0069)** |
| --- | --- | --- |
| draws discarded | 1024 | **8192** |
| `shader-recompile` | 7 | **~3800** |
| `no-effect` | 1015 | ~4400 |

Two targets take almost all of it — `x1260` and `x835` in one run. **That**, not the seven drops this
investigation spent hours on, is why the background is black.

`PROSPER_DBG=1` on the same route gives the remaining work list, in order of instances:

| reject | count | note |
| --- | --- | --- |
| `[vertex-recompile-reject] body or export lowering failed` | 15 | |
| MUBUF `unresolved-operand`, `fmt=12` | 14 | see below |
| MIMG `fmt=14` | 3 | #3134's family |
| `scalar-data-reject special=s124` | 4 | fixed by #3133 |

### The MUBUF class, decoded

```
sh=/77  pc=57 words=e00c2000,6a010000 op=0x3 src=0(k2),4(k1),106(k6)  stage=vertex
sh=/221 pc=66 words=e0042000,6b020900 op=0x1 src=0(k2),8(k1),107(k6)  stage=vertex
```

Both are `buffer_load_format_*` with `idxen` — **vertex attribute fetch** — in small vertex shaders,
with `VCC_LO`/`VCC_HI` as the soffset. The opcodes themselves are implemented (`0x0`-`0x3` are all
handled), so the reject is an operand, not a missing instruction.

**This paragraph used to end by proposing an `rt == nullptr` probe "answers it in one run". Do not
run it — § *Ruled out* already did, and killed it:** the disposition line reports `rt=1` with five
resources, and the `VCC_LO`/`VCC_HI` soffset is not it either (`operand_bits` has a vertex-stage
branch for exactly that, and the reject happens before the address is formed). The pointer outlived
the answer by sitting a hundred lines above the row that falsified it, which is the failure mode the
`## Ruled out` convention exists to prevent — so it is corrected here rather than only there.

**What actually fails is SRSRC provenance, and that is the frontier for this screen.** Both failing
stages build their own descriptor at runtime — `s_load_dwordx4 s[4:7], s[12:13], vcc_hi` with a
*register* offset, then a `s_and`/`s_or`/`s_cselect_b32 s7, …` patch of dword 3 — so there is no SRT
key and the SRSRC range is rewritten by the shader itself. See § *Ruled out* for the full
disassembly and why the direct-SGPR fallbacks are correctly suppressed.

**Why this is the thing to work on, with its denominators stated:** `shader-recompile` discards
**~3800 of 8192** discarded draws on the title screen against **7 of 1024** on calibration — roughly
**46%** against **0.7%**. That is not a difference of degree between the two screens; it is the
difference between them.

Note the two arms are read at **different** cumulative totals, 8192 and 1024, as the table's own first
row shows. An earlier draft claimed they were "measured at the same cumulative total in both arms":
this section's same-total rule governs the title-screen `PROSPER_NULL_PAGE=1` arms among themselves,
and calibration is a separate earlier reference. The contrast survives being stated honestly — it did
not need the false justification.

### What #3133 is worth here

Measured on this screen, census at the same total, two arms per build:

| build | `shader-recompile` @ 4096 discarded |
| --- | --- |
| baseline | 1026, 989 |
| with #3133 | **866, 886** |

A ~13% reduction, groups non-overlapping. The visible frame does not change — the remaining ~870
drops still discard the background.

## Ruled out

- **"The scene is lost in the final composition or in the tonemapper"** (2026-12-26): every pass up to
  the fog had the scene; the fog volume's transmittance was 0 in every cell because its extinction
  was 1.0/0.9, the renderer's own opaque-black clear. Found by following that value back through the
  replay's per-operation dumps.
- **"The wrong colours are a stale or wrongly decoded colour table"** (2026-12-26): the table was
  drawn every frame, but only its first slice. `gpu_replay --dump-volume-target` shows it in one look.

### The title screen's black composite — five falsified explanations, 2026-09-04

All five were formed against the evidence available at the time and all five died to a measurement
built to contradict them. Two were filed as issues and retracted (#3327, #3329). The instrument
throughout was RenderDoc's replay bindings (#3321), which read render-target *contents* headless.

- **"Five composite descriptors were collapsed onto a shared dedup key."** Predicted five null
  images; `PROSPER_TEXBIND=1` measured **0 nulls in 139,288** 4K bindings, with `borrowed_target=1`
  on the composite's inputs. Falsified.
- **"Five slots sharing one image view is anomalous."** It is ordinary **bindless filler**: draws
  with 32, 21 and 13 fragment inputs also resolve to one distinct view, **including bloom passes that
  render correctly**. #3327 retracted and closed as invalid. *"No engine would do that" is an
  argument from expectation* — the check that kills it is one script that scans the frame for the
  same shape on passes known to work.
- **"The tonemap's 1x1 exposure input being zero blacks the frame."** Two other draws (EID 2432,
  2460) sample **that same zero 1x1** and produce peak 0.0236. A zero there is not fatal. Falsified.
- **"A skipped compute program starves the scene."** `PROSPER_TABLESIZE=1` measured **5,102 compile
  attempts and 1 failure** for `0x300ba70000`. The claim of "7,839 skipped" came from joining two
  correct numbers — a dispatch count and a **deduplicated** skip line (`gpu_executor.cpp:2262`) —
  into an invented conclusion. #3329 retracted and closed as invalid.
- **"#3311 (`0x300e390000`, EXEC from a spilled wave mask) is the blocker."** That program is
  dispatched **zero times** on this route. Excluded — work on its mask model will not move the title
  screen.

### What the same series established (measured, not inferred)

`PixelHistory` at the frame's **brightest** pixel (1120,1912) — the centre pixel is legitimately dark
and misleads:

| stage | EID | `shaderOut` | stored |
| --- | ---: | --- | --- |
| scene | 3069 | `0.01101, 0.007385, 0.005688` | `0.01099` |
| tonemap | 3752 | **`0.001099`** | **`0`** |
| composite | 3788 | `0,0,0,1` | `0` |

**The shader is not producing black; the store is** — `0.001099 x 255 = 0.28` rounds to zero in
`R8G8B8A8_UNORM`. Two contributions, separated: a scene arriving ~40-100x low, and a tonemap removing
a further ~10x.

**A fix to the tonemap alone cannot work.** At 1:1 the brightest pixel reaches `0.011 x 255 = 2.8`,
i.e. 2/255. The scene's shortfall is the dominant term. Note also that the tonemap's 10x may be
correct behaviour: a scene at 1.0 through a 10x exposure reduction yields 0.1, a normal tonemapped
value.

**Instrument caveats that cost time here:** the skip line is deduplicated per program;
`PROSPER_COMPUTELOG_CODE` does not filter the `[compute] submit=` lines; `PROSPER_COMPUTELOG_RAW`
takes a **file** path and dumps a readable window, not the shader's span; `sh=<code[0]>/<dwords>` is
first-dword and span, not a hash; `PROSPER_RENDERDOC_AFTER_MS` is app-loop time and does not land on
the same guest state across runs.

- **"`import_live_compute_storage_image` finds nothing under its key, so the compute-image borrow
  fails in the cache's ADMISSION."** Not falsified — **withdrawn as unmeasured**, 2026-09-04. It was
  written into § *The lever that is worth more than all of this* as a statement of fact, and it is
  an inference: the importer and the borrow it calls have six independent decline branches and all
  six returned the same bare `false`, so no run could have distinguished them. This row exists
  because the sentence was already being quoted as the starting point for a fix, and a fix aimed at
  the admission gate would report "no change" for a reason unrelated to the change if the miss is
  really the export-authority or the write-proof branch. The instrument that decides it is
  `PROSPER_COMPUTE_BORROW_CENSUS=1`. #3307.
- **"`layout_ms` — 61% of compute-image writeback — can be cut by making the CPU re-tile faster."**
  Falsified by micro-benchmark on this machine, 2026-09-04. At Stray's dominant geometry
  (3840×2160, 8 bytes per texel, tile mode 27 = `SW_64KB_R_X`) `tile_surface` runs at **1.83 ms best
  / 2.21 ms mean**, while a single-threaded `memcpy` of the same 63.3 MiB is **2.75 ms** — i.e. the
  re-tile already moves 127 MiB of traffic (63.3 read + 63.8 written) faster than one core copies
  63. It is already threaded over block rows (7.77 ms at one thread, 1.69 ms at eight, so the
  parallelism is real and thread spawn is not the cost), and its bpe=8 AVX2 inner loop already
  stores the **longest contiguous run the swizzle permits**: in the 16-pipe R_X pattern for 8-byte
  elements, consecutive `x` differ only in address bit 3, so two texels are adjacent and `x+2` jumps
  to bit 5 — 16 bytes is the maximum, and the code stores 16. **`layout_ms` can only be reduced by
  re-tiling fewer surfaces, never by re-tiling faster.** #3307.
- **"`watch_ms` — 31% of compute-image writeback — is per-writeback write-watch *registration*, i.e.
  the per-page index walk."** Falsified, 2026-09-04, and **this is the only half of the original
  claim that is established.** The span `prepare_done → watch_done` contains only the (rare)
  poison-coverage scan and one `guest_write_watch_notify_host_write`, and that function's page loop —
  one `pages_by_addr.find` per 4 KiB, plus the hit vector and the generation bumps — was modelled
  exactly and costs **0.05 ms per 64 MiB when every page in the range is watched** and 0.0035 ms when
  none is, against a measured `watch_ms` mean of 0.33 ms. The walk cannot be it. #3307, #3317.
- **`watch_ms`'s actual contents are UNATTRIBUTED. Do not quote the `mprotect` reading — it was mine
  and it is not established.** #3317 recorded, as fact, that the stage is the `mprotect`
  `set_pages_armed` issues. The supporting numbers are real (one `mprotect` over 64 MiB costs 0.39 ms
  idle and 0.63 ms with twelve busy threads, which fits the 0.33 ms mean), but they were measured in
  a standalone benchmark and **nobody has yet measured whether that call happens in this span at
  all**.

  **This row postdates, and deliberately does not adopt, #3307's 2026-09-04 08:01 UTC comment**, which
  published the untruncated line — `18210 calls/429447.0 MiB`, `pages_hit=62103696`,
  `host_write=55651` — and concluded that the `watch_ms` attribution stands. Those numbers are real
  and they still do not isolate this span, for two reasons that are in the code rather than in the
  reading: the protection counter is **process-global** (`guest_write_watch.cpp:592`), so it cannot be
  attributed to any one span; and `pages_hit` counts **index hits, not protection changes**, because
  `protection_runs` skips any page whose protection already matches what is being asked
  (`guest_write_watch.cpp:749`) — so a notify over already-disarmed pages issues **zero** `mprotect`s
  while still incrementing `pages_hit`. A large global count is therefore consistent with this span
  issuing none. Two further notes for anyone re-aggregating that log: **`lock_contended` did not exist
  in the 08:01 run at all**, so candidate 2 below is not merely unmeasured there but unmeasurable from
  it; and the discriminator that *would* isolate the span is two lines — `pages_hit` is bumped at
  `guest_write_watch.cpp:1956` immediately before `set_pages_armed` at `:1957`, so a counter taken
  between them attributes the call to this span rather than to the process. The reconciliation is recorded here rather than left in the issue thread, because a
  correction that lives only in a comment is the failure `## Ruled out` exists to prevent. Three candidates remain live and the counters that separate them now exist on
  `PROSPER_RENDER_TIMING`'s `write_watch` line:
  1. `page_protect=<calls>/<MiB>` and `pages_hit` — the `mprotect` reading. A first live run's
     `faults=539` says protections *do* happen somewhere (a page cannot fault unless it was armed),
     but not that they happen here.
  2. `lock_contended` — the notification blocks on the one global state mutex, which
     `GuestWriteWatch::query()` holds while walking a whole registration. That run measured
     **89,938 queries over 193,248 watched pages**, so the mutex is genuinely busy. **A notification
     that merely waits reports the same `watch_ms` as one doing work**, and no other counter can
     tell them apart.
  3. The poison-coverage scan, which shares the span. This needs **no new instrument**: every
     `[compute-image-writeback]` record already prints `poison=`, so re-aggregating an existing
     `PROSPER_COMPUTE_IMAGE_TIMING` log by that field settles it. Do that first — it is free.
  **Read the whole `write_watch` line, never one field of it.** The first run of the new counters was
  read off a truncation in which `protect=0` — the *pre-existing* `create_protect_failures`, whose
  healthy value is zero — was taken for the new call counter (instrument trap 256). #3307, #3317.

- **"A recompile fix — resolving the unresolved image ops — restores the title-screen background."**
  **Falsified on the title screen, and this row exists because the measurement was recorded NOWHERE a
  hypothesis-former would look**: it lived only in a comment inside `rdna2_emit_alu.cpp` and in a
  2026-08-30 issue thread, so the next three sessions (including this one) re-entered the descriptor
  question without it. `PROSPER_MIMG_SOFT=1` writes a constant instead of failing the stage when an
  image op cannot resolve, which answers the only question that matters for the goal: *how much of the
  picture rides on this resolution failure*. On a **verified title-screen frame** the composite
  compiled, zero `shader-recompile` drops landed on either swap-chain buffer, and `max_nonblack` stayed
  **0.0069** — unchanged, still menu-only. Note the caveat and that it was cleared: the first run of
  this instrument was unsound (it sat after the once-per-`(program, pc, srsrc)` dedupe, so only the
  first compile of each site was softened, #3141 B3), and the result was **re-established on the fixed
  instrument**, same conclusion. The background's blocker is upstream — the scene targets are black at
  source, draws run and write nothing (§ *The scene targets are black AT SOURCE*), the same family as
  *Grand Theft Auto V* and *Sonic Frontiers*. **Descriptor forensics on the five image ops is a
  correctness matter, not the rung-3 blocker; do not spend a GPU run on it expecting a picture.**
  #3126, #3138, #3140, #3141.

- **"The five unresolved image ops are the #305/#3137 user-data window family"** and **"a texture
  descriptor is being consumed as a buffer at the SGPR the image op names."** Both proposed and
  **withdrawn on 2026-09-04**, within the hour, on the `PROSPER_DYNTRACE_FAIL=1` run's own
  `[resdump]`/`[udcand]` output. The failing `srsrc=s8` is user-data dword **0** of a declared
  `[0,20)` window with `[udcand]` reporting `FITS-BLOCK`, so #305's larger-block-than-window condition
  is absent; and the eight dwords there are present, readable, and **two well-formed V#s**
  (`base=0x302f65b3cc stride=16 num_records=16`, then `base=0x2040f1a5c0 stride=16 num_records=3`),
  whose T# reading is `type=0` → `bad-image-type`. So `seed_t8=0` is a **shape** verdict, not a
  residency one, and the V#-shape gate is claiming bytes that really are a V#. The shared `0x0004dfac`
  constant is a V# `dword3` in this title, which is why it resembles #305's signature without being it.
  What remains open is in § *The unresolved image ops* above. #3126, #3313.

- **"Making classification obey usage, or the guest's declared slot width, instead of the four-dword
  V#-shape heuristic will resolve `0x3013540000`'s image op."** **Falsified from the bytes, no run
  needed**, 2026-09-04 — and it is the direction #3126's thread has circled since 2026-08-30, so it is
  the most likely thing to be tried next. `PROSPER_SHARPLOG` confirms the guest declares slot 0 as an
  eight-dword T# (`ro[0]: offset_dw=0 size=0`), so the premise is right; the conclusion is not. With the
  V# claim suppressed, the read-only texture loop decodes those same eight dwords and gets
  `type = (0x0004dfac >> 28) = 0`, which `valid_image_type` (8..15, `agc_shader_layout.hpp:183`)
  rejects as **`bad-image-type`** — the slot is dropped either way, by a different `continue`. An A/B of
  that change on this title would report "unchanged" for a reason unrelated to the change. The defect is
  upstream of classification. #3126, #3313.

- **"The user-data seeding base is wrong for this stage."** Falsified on the same run. The declared
  layout occupies dwords 0..19 and `user_data_range_end = 20` exactly; `direct[8]`/`direct[10]` at
  dwords 16 and 18 land on two mapped 64-bit guest pointers, and the first dereferences to a well-formed
  V# (`base=0x2120e82400 stride=32 size=192`). An eight-dword shift would have to put a cbuf V#'s
  leading dwords precisely where two dereferenceable pointers are. Slot 0 is the only place declaration
  and memory disagree. #3126.
- **"Compute `0x300e390000` is skipped because the recompiler lacks `op=0x346`."** Falsified by
  reading the words the diagnostic prints: `d746000b,0401060e` is `v_lshl_add_u32`, whose emitter is
  `rdna2_emit_alu.cpp:4844` and has been there all along. The line already said `unresolved-operand`
  rather than `unknown-encoding`. The actual cause was an entry-M0 token stamped on an inbound launch
  register. **The transferable lesson is the one #2481/#2801 already record — a reject PC names where
  a fact was CONSUMED, not where it was lost** — and here the two are 153 dwords apart *in the wrong
  order*, the consumer coming first, which is why nobody looked past it. #3308.
- **"Clearing that program's reject renders the title-screen background."** Not established, and do
  not assume it: the fix moves the reject from pc4 to pc145 (a Wave64 mask-half spill), with pc412
  (`s_mov_b64 exec, s[74:75]`) behind that. The dispatch is still skipped. #3308.

- **"The surfaces prosper renders into read black because the live RTT cache does not treat them as
  authoritative, so the sampler falls through to zeroed guest memory."** Falsified (#3140) — 58,569
  sample HITs to 185 misses (an instrumented-run figure), and — the part that needs no run — the
  graphics RTT sampler path is **on by default**, so a black default frame is not explained by that
  path being off. The measurement, and why the original `PROSPER_RTT=1` arm did not mean what it was
  captioned as meaning, are recorded above in the sub-bullet under the staging-buffer entry;
  this row exists so the falsification is findable from the section people actually read before
  forming a hypothesis. Do not restart from the RTT cache. #3140, #3126.

- **"The title-screen vertex stages die because the recompiler cannot lower
  `buffer_load_format_* … idxen`, or because they arrive with no resource table."** Both falsified
  (#3137). The census line that raised them names an INSTRUCTION —
  `[recompile-reject] sh=…/77 mode=unresolved-operand pc=57 words=e00c2000,6a010000 … stage=vertex` —
  and that is not where the defect is. MUBUF `0x0`–`0x3` are implemented, and the disposition line
  from the same run says which arm fired: `[buf-op] … pc=57 MUBUF op=0x3 n=4 … rt=1
  reject-unresolved`. `rt=1` with five resources kills the no-resource-table candidate outright, and
  the `VCC_LO`/`VCC_HI` SOFFSET is not it either — `operand_bits` has a vertex-stage branch for
  exactly that, and the reject happens before the address is ever formed.
  What actually fails is SRSRC provenance. Disassembled (`llvm-mc -mcpu=gfx1030`), both failing
  stages build their own descriptor:
  `s_load_dwordx4 s[4:7], s[12:13], vcc_hi` with a register offset, then a `s_and`/`s_or`/
  `s_cselect_b32 s7, …` patch of dword 3. That leaves no SRT key and rewrites the SRSRC range, so the
  direct-SGPR fallbacks are correctly suppressed and only the const-fold's per-fetch entry could
  resolve it — and it has none.
  - **The const-fold is not the defect either; it is refusing correctly.** `PROSPER_DYNTRACE_FAIL=1`
    shows the whole chain hanging off `s_load_dwordx4 s[16:19], s[14:15]`, whose base reads
    `0x0004dfac00000001` — `addr … unreadable` — after which every scalar is `ok=0` and the fetch is
    "left unresolved (not folded to 0)".
  - **This is #305, on a third title — and note WHICH sites, because this file also withdraws a #305
    attribution ABOVE this row**, in this same section (§ *The title screen's black composite*) and
    again far earlier under § *Withdrawn 1*. Nothing below this row mentions #305 at all. That
    withdrawal covers the **five unresolved IMAGE ops** (read at user-data dword 0 of declared
    `[0,20)`/`[0,30)` windows, `[udcand]` reporting `FITS-BLOCK`, so the larger-block-than-window
    condition is absent there). This row covers the **VERTEX stages**, whose window is
    `USER_SGPR = 8` — and `RSRC2_GS` is the right register for a vertex stage on RDNA2, where vertex
    is merged into the GS hardware stage, so "GS" beside "VERTEX" is expected rather than a slip. Both cite the same `0x0004dfac` constant family, so the two are easy to
    confuse and the verdicts do not transfer in either direction: do not use the image withdrawal to
    dismiss this row, and do not use this row to revive the image attribution.
    `PROSPER_UDPROV=1` shows the draw's own bind writing twelve
    contiguous user dwords in one direct `SET_SH_REG`, while `RSRC2_GS.USER_SGPR = 8` equals the
    shader's `user_data_range_end = 8`. The two mapped 64-bit pointers the shader wants sit at dwords
    8 and 10, outside that window; dwords 6:7 hold the `num_records`/`dword3` tail of the preceding
    V# — the `0x0004dfac…` constant family `RESOURCE_BINDING.md` already names. Do not restart this
    from the recompiler. See `RESOURCE_BINDING.md` § Ruled out, and note the row there recording why
    the `[udcand]` "implied seed" offset is *not* a safe fix.

- **"Vertex `0x300f190000` is blocked on `v_mbcnt` having no vertex-stage lowering, so giving the
  vertex shell a general SGPR-mask MBCNT path recompiles it."** **Half falsified, and the surviving
  half is not implementable in the vertex shell.** With MBCNT satisfied by a throwaway probe the
  live-config reject moves ten instructions -- `--retry-failed-stage 1:1` to `pc=14 ds_write_b32`,
  `--retry-failed-chain 1` to `pc=116 ds_read2_b32`. The program is a merged **NGG ES+GS
  threadgroup**: LDS at four offsets, three `s_barrier`s, `s_bcnt1_i32_b64` x2,
  `s_pack_ll_b32_b16`, two `v_add_nc_u32_dpp row_shr` scans, `v_readlane_b32` x2,
  `s_sendmsg(MSG_GS_ALLOC_REQ)` and `exp prim` -- MBCNT is one of eight wave/workgroup primitives it
  needs, first only in program order. And a subgroup-based lowering would not be exact anyway: the
  vertex shell's guest lane is MODELLED as the flattened invocation index, and Vulkan does not
  promise a subgroup is that set of lanes. **The gap is a missing wave, not a missing lowering.**
  #3135, and `RECOMPILER_REMAINING.md` § Ruled out for the full argument.

- **"Modelling entry-M0 as a constant is fine, because the shader only saves and restores it."**
  Falsified for the general case, and the falsification is what shaped the fix. `0x300c010000`
  itself does only save and restore (dw37/38/88/92 and dw305/306/356/359, no VINTRP, no
  `s_sendmsg`, no `s_movrel`, and every DS op runs under an M0 the shader wrote to 0), so any
  consistent value round-trips there. But the arm applies to every shader, and a constant makes
  the destination an ordinary tracked scalar: one `s_mov_b32 s0, m0` in front of
  `v_add_nc_u32 v1, s0, v0` then defeats the guard that rejects the direct form, and the restore
  makes M0 itself *tracked*, silently defeating seven guards that require it untracked. Zero is
  additionally the worst constant available: the shader's own LDS base is `s_movk_i32 m0, 0`,
  `uconst` is interned, so post-restore ADDTID slot keys alias pre-restore ones exactly and the
  restore becomes a model-level no-op. The shipped model is an opaque token instead; see
  `docs/gpu/RECOMPILER_REMAINING.md` § Ruled out for the two ways a token-with-no-value is NOT
  self-containing (CFG merges and the dispatcher spill both fabricate a zero for it). #3133, #3136.

- **"The 4K title background is black because its asset never loads, or loads late."** Falsified, and
  by three sources that share no code. The pak read delivers the bytes: `PROSPER_APR_VERIFY`
  re-reads each guest destination through `process_vm_readv` immediately after the write and
  **`memcmp`s it against the source** — 21,499 of 21,499 writes byte-identical on the title route,
  with a mutation arm (`PROSPER_APR_VERIFY_SELFTEST`) proving the comparison can report a loss. A
  `dd`/`od` read of `hk_project-ps5.pak` outside the emulator agrees exactly with the in-memory
  read-back (25 of 64 non-zero dwords at texture offset 0). And the range is nonetheless **entirely
  zero when the shader samples it**: base `0x303cd10000`, BC1_SRGB 3840×2160, read by
  `0x300c150000`, `nonzero=0/512` at +65.7 s after its verified write.
  So the pak reader is not the place to look; something zeroes these ranges between load and use, and
  the row below names it. #3142.

- **"The range is zeroed some time during the ~65 s before the shader reads it."** Falsified, and the
  65 s was an artifact of when the *shader* happened to look rather than of when the data went away.
  `PROSPER_ZEROWATCH` polls each armed destination every 50 ms and reports the transition itself: the
  watched **256-byte window** is zero **0.5–2.3 s** after its load, and the defect therefore
  **reproduces in a 2-minute run** rather than the 7-minute title route — it happens during asset
  load, long before the title screen. **This row said "the data is gone", which is a claim about the
  whole range that the instrument never tested — read the CORRECTION bullet below before quoting
  it: on most of these destinations the payload is still there.**
  At the instant of the flip the mapping is *unchanged*: still `rw-s` on the dmem memfd at the same
  file offset, so it is neither unmapped nor re-pointed. And because that mapping is `MAP_SHARED` on a
  memfd, reading the mapping **is** reading the file — there is no "stale view" case, so the content
  itself was zeroed. #3142, #3145.
  - **CORRECTION (2026-09-02, #3142): "the data is gone" is a statement about ONE 256-byte window,
    and of the payload it is false in the common case.** `PROSPER_ZEROWATCH` arms on the *first*
    non-zero window of a payload -- window 0 in every case measured -- and its WENT-ZERO verdict
    reads that single window. It now profiles **16** windows across each destination at the instant
    of the flip and again at +10 s and +45 s, against the source's own per-window census so an
    always-empty window is not counted as a loss. That separates two populations the one-window
    verdict had merged. On a 120 s boot (`PROSPER_NULL_PAGE=1`, no input): **11 of 14** destinations
    still hold most of their payload 45 s after their own WENT-ZERO (`kept` 4-15 of 16 windows),
    **3 of 14** end genuinely all-zero, and one destination's zeroed window reads **non-zero again**
    at +10 s. So what the guest clears about a second after a load is, in the common case, the
    chunk's header; the asset body survives. The 2-minute reproduction and the 0.5-2.3 s figure are
    unaffected -- they are correct about window 0. What is withdrawn is the inference from them to
    "the range", which is what made this look like a memory-lifetime defect across the board. The
    fully-cleared minority is the class this issue's own subject case belongs to, and the log now
    separates it in one line instead of requiring a second instrument.
  - **No verbatim relocation: the payload has exactly ONE guest-visible copy while it is live, and
    none afterwards.** `PROSPER_ZEROWATCH_FIND=N` searches the whole guest address space
    (`[0x100000000, kGuestAutoMapLimit)`) for the payload's own bytes -- a control scan taken while
    the data is demonstrably present, then a second scan at the flip, so an empty second result is
    falsifiable rather than void. Control finds the payload at exactly one guest address, the
    destination itself; the post-flip scan finds it at no guest address at all. Run with a **16-byte**
    needle (`PROSPER_ZEROWATCH_FIND_PREFIX=16`), the length that survives Gen5 tiling, so this is not
    merely a statement about untiled copies. That length is derived from prosper's own swizzle
    tables rather than from a generic Z-order reading, because the generic reading gets it wrong:
    `src/gpu/texture/tile.cpp:149` puts an 8-byte element (BC1) in an **8x4** micro-tile, not 8x8
    (8x8 is the 4-byte case), and `tile.cpp:275`'s bit order for 8-byte elements
    (`x0 y0 y1 x1 x2 y2 x3 y3 x4`) puts a row's first four blocks at byte offsets 0, 8, **64**, 72 --
    so two consecutive blocks stay adjacent and the third is eight elements away, not four.
    **Two conditions on that survival, both real:** the 16-byte run must start on an EVEN block (an
    odd one spans elements 1 and 8, 56 bytes apart), which is why the needle offsets are 16-aligned;
    and 16-alignment relative to the destination is 16-alignment relative to the SURFACE only if the
    surface starts 16-aligned inside the buffer, which a file read cannot tell us. **What it cannot
    see at all:** a payload the guest decompressed or re-encoded is not the same bytes at any needle
    length, so the null means "no verbatim guest copy", never "the data does not exist". Scanning
    wider *does* find these payloads in prosper's own host-side buffers, which is exactly why the
    scan is bounded to guest space -- prosper holding a copy answers nothing about where the guest
    put it. #3142, #3243.
  - **These destinations are a recycled pool, which is why "was it reused?" has to be asked
    per-address.** Over one 90 s boot, **1,147 of 9,631** distinct APR destinations receive reads
    from two or more different file offsets. #3142.
  - **The writer is the guest's own libc, and that reclassifies the whole issue.** With #3147's
    re-baseline mode the write trace observes the window it previously could not, and attributes
    **64 of 64 events to `libc.prx`** — guest code — storing sequentially from the buffer base at a
    16-byte stride through a tight `0x3d71`–`0x3dd0` RIP loop, on one thread. The guest clears its own
    staging buffer about a second after loading it, which is ordinary engine behaviour. So this is
    **not** a memory-lifetime defect and never was: the pak reader delivers correctly, the guest
    disposes of its buffer correctly, and prosper's defect is that a shader still reads that address
    afterwards. The open question is now a descriptor one — why `0x300c150000`'s texture resolves to a
    staging buffer the engine has finished with — which also fits its `rtt=MISS`. #3142.

    **And it is NOT why the background is black** — established after the above and worth stating
    here, because the reclassification reads like a lead and is not one. The graphics RTT sampler
    resolves these surfaces correctly: a landed title-screen run measures **58,569 sample HITs against
    185 misses and 5 skips**, and all five skips are 32x32/64x64 3D textures.

    **And the evidence is stronger than the `PROSPER_RTT=1` arm it was first reported as.** That arm
    was read as switching the sampler path on, and it does not: `pertarget` is
    `getenv("PROSPER_RTT_PERTARGET") != nullptr || PROSPER_ENV_VALUE("PROSPER_RTT_SINGLE_TARGET") == nullptr`,
    so with neither variable set it is **true**, and `rtt_on = getenv("PROSPER_RTT") != nullptr ||
    pertarget` is true with it. The graphics RTT sampler path is therefore **ON BY DEFAULT**, and
    that is a property of the code needing no run: a black default frame is not explained by the
    path being off. That is what excludes the cache, and it is a stronger statement than "enabling
    the path changes nothing".

    `PROSPER_RTT` is read at **three** sites, though, and the other two are not `rtt_on`. Both
    `agc_shader_layout.cpp` and `gpu_executor.cpp` declare
    `rtt_bind = getenv("PROSPER_RTT") != nullptr || getenv("PROSPER_RTT_PERTARGET") != nullptr`
    — **no `PROSPER_RTT_SINGLE_TARGET` disjunct**, so `rtt_bind` is false by default and true under
    `PROSPER_RTT=1`, the opposite default from `rtt_on`. It decides whether an unmapped Gen5 image
    format is dropped or bound as RGBA8. So `PROSPER_RTT=1` is a real change, and the "renders no
    additional pixel" null spans a binding-policy difference rather than nothing at all — it
    measured something, just not what its caption said. Read the identifier, not the variable name:
    every error made on this question, this row's first version included, came from resolving the
    line that was expected to matter and reading past the ones beside it.

    So the composite reads black because its INPUTS are black at source (see the
    section of that name), not because a sample was served from cleared guest memory. The staging
    buffer being cleared is ordinary engine behaviour with no bearing on the picture. #3140 is
    falsified; do not restart from the RTT cache.

    One caveat on the counted run, since the counts came from `PROSPER_RTTLOG`: that variable is the
    final conjunct of **`live_gpu_targets`** (not of `timeline_capture_requested`, which is its own
    one-line predicate above it), so setting it changes what the run RETAINS rather than only what
    it prints. The HIT/miss ratio is therefore an instrumented-run figure. The default-configuration
    claim above does not depend on it.
  - Four mechanisms measured and excluded, each in the same runs: **`dmem_zero`'s hole punch** (all 20
    calls occur at startup, before every one of these writes); **a re-map of the VA** (one `[physmap]`
    per VA, created ~2 ms *before* its write, none after); **a second VA aliasing the phys** (none —
    each phys range is mapped exactly once); and **the renderer writing back**
    (`guest_memory_gpu_write` fires once per run, covering none of the zeroed ranges). A fifth:
    **the address being recycled for another asset** — `0x303cd10000` receives exactly one payload
    and is never written again, though 956 of 6,574 destinations in the run genuinely are reused, so
    this had to be checked per-address rather than assumed either way.
  - Corroborated on a second base: `0x302a300000` is sampled by five different shaders across
    **152 s** and reads zero every time, the earliest only 2.0 s after its byte-verified write. One
    address going quiet could be a descriptor pointing somewhere stale; two, with one of them read by
    five separate shaders, is the range.
  - What *used* to block naming the writer, kept because it explains why this took so long and what
    the attribution above depends on: `PROSPER_DMEM_WRITE_TRACE` records writer RIPs but was
    invalidated by a **host** write, and the APR load *is* a host write (all four host writers of
    guest memory in the tree are file reads), so it could never watch a range APR loads into — it
    reported `page-faults=0` because the watch died at the load, not because no guest write happened.
    **[#3147](https://github.com/mattias800/prosper/pull/3147) lifts that** with an opt-in
    re-baseline mode (`PROSPER_DMEM_WRITE_TRACE_REBASE=1`), which is what makes the `libc.prx`
    attribution above reproducible.
    A `SIGSEGV` trap hand-rolled to get the RIP directly killed the run at asset load and was removed
    rather than debugged — extending the existing trace's lifecycle was the route, not a second
    write-watch fighting the first.
  - Two traps came out of it and are recorded in `GAME_COMPAT_ORCHESTRATION.md`: **235**, log line
    order is not happens-before (the ordering above is a shared monotonic stamp, not line distance);
    **236**, a verifier that compares populations instead of content reports MATCH on entirely
    different bytes, and passes a mutation arm while doing so.

- **"prosper performs the APR read at command-RECORD time where real hardware performs it at SUBMIT,
  so the guest's own preparation of the destination lands on top of bytes that should not be there
  yet."** Falsified by the guest's own call order, and worth recording because the code comment in
  `apr_execute_read` ("prosper serves every read eagerly") invites exactly this hypothesis.
  `PROSPER_AMPRLOG` + `PROSPER_FILELOG` show `sceAmprAprCommandBufferReadFile` followed immediately,
  on the same guest thread with no intervening guest work, by `H896Pt-yB4I(CbSetEqueue)` and
  `sceKernelAprSubmitCommandBufferAndGetResult` (`-> token=0x209f (bound)`). Record and submit are
  microseconds apart while the clear is 0.5-2.3 s later, so deferring the read to submit cannot move
  it. #3142.

- **"The biggest dropped stage is the title-screen background."** Falsified: `0x3011560000` was the
  largest single loss on this route — one instruction discarding **1536 full-screen 3840×2160 draws
  per boot** — and fixing it (#3138) left `max_nonblack` unchanged at **0.0069**, a menu-only title
  screen. Draw-loss rank does not predict which draws carry the picture, so the next candidate should
  not be chosen by that rank alone. #3138.

One line per falsified hypothesis, the evidence, and the link. Do not restart these without
contradictory new evidence.

- **"The descriptor is at the right SGPR base and mis-classified as a buffer."** Falsified. A
  whole-table dump (SRSRC set + finished table + the guest's four raw sharp arrays, per stage) shows
  the tables for the dumped stages are complete: five declared T#s, five present. #3126.
- **"The table being consulted and the code being scanned belong to different stages."** Falsified by
  the same dump — same stage, and the join is exact once the sharp arrays are printed alongside. #3126.
- **"The lost `sreg_srt` tag explains the `srsrc=s8/s16` failures."** Void, not merely wrong: the
  diagnostic's own `written=0` says the shader never wrote those SGPRs, so nothing was `s_load`ed and
  no tag could be lost. The resolver correctly falls through to `by_sgpr_base`, which is what returns
  null. #3126.
- **"Admitting the dropped writable T#s (#3128) fixes the title screen."** One arm says no: admitting
  them as `StorageImage` left both `mimg-unresolved` (5) and `max_nonblack` (0.1097) exactly
  unchanged. That arm may have used a class/provenance the MIMG resolver does not match on, so the
  question is open — but do not assume the fix moves this title. #3128.
- **RETRACTED — "A wall-clock pad route reaches the title screen." (was: *Falsified*.)** The evidence
  was 0.1095 once, then 0.0063 / 0.0000 / 0.0063 on three unmodified reruns, read at the time as "the
  timed route works once by luck". Under the corrected number map that reading **inverts**: ~0.11 is
  the *calibration* screen and ~0.006 is the *title* screen, so **two** of the three "failures" (the
  0.0063 pair) are the runs that reached the title, the "lucky" 0.1095 sample is the one that did not,
  and 0.0000 is neither screen — a black frame is still a failure. Two of four, which is consistent
  with the "roughly one run in three" this doc records elsewhere; an earlier version of this row said
  three of four by counting the black frame as a success. This doc now commits a wall-clock
  route (`reach-title-hold.pad`, Cross at 150 s/160 s) as the title route for exactly that reason. The
  row is kept rather than deleted because the mistake it records — adopting a single sample as an A/B
  baseline — was real even though its conclusion was upside down. #3127.
- **"The unresolved image ops are what is missing from the title screen."** ~~Falsified by the
  dropped-draw census~~ — **this row was wrong and is retained as a warning.** The census reading (7
  of 1024 discarded draws are `shader-recompile`) is correct, and the inference from it is not: every
  one of those draws is a **full-screen 3840×2160 pass**. Draw *count* is not area, and the failing
  shaders are the composite. #3126.

**VOID, not falsified — every row below whose bullet begins `VOID`**, and only those. The scoping is
per-row and stated in the row itself, never positional: an earlier version of this paragraph said
"the next three rows", which silently changed meaning the moment a row was inserted, and did. Every one was measured
on a route that settles on the
**brightness-calibration** screen (`max_nonblack` 0.1140), not the title screen (0.0069). They are
correct statements about calibration and say nothing about the title screen, so they are neither
evidence nor falsifications for it. Re-run each with `PROSPER_NULL_PAGE=1` and a window that reaches
0.0069 before quoting any of them. #3126.

- **VOID — "prosper is losing `CB_TARGET_MASK` for the no-effect draws" (the #1946 shape).**
  `PROSPER_COLORSTATETRACE` reported the presence flag as 1 on 32,649 of 32,649 traced draws — on
  calibration. #3126.
- **VOID — "The dropped draws are where the missing picture is."** ~92% of draws carried a non-zero
  write mask and executed, and the colour-masked-off ones were a single fragment shader
  (`0x3010660000`) — on calibration. #3126.
- **VOID — "`no-effect(early)` is discarding content that should render."** One arm said no:
  `PROSPER_NO_EARLY_NO_EFFECT=1` moves the same draws to the late `no-effect` verdict with
  `max_nonblack` unchanged at 0.1140, and `PROSPER_FORCE_COLORWRITE=1` makes the composite **worse**
  (0.1140 → 0.0296). Neither lever admits content. That does not prove the masks were decoded
  correctly, only that admitting these draws wholesale is not the fix. #3126.
- **"The `srsrc=s0` failures are a size-0 slot wrongly claimed by the V# path."** Falsified by a
  built arm: making a guest-declared 8-dword slot decline the V# claim when its eight dwords decode
  as a valid T# changed nothing — on the draw that recompiles, those eight dwords are **residue**
  (`degenerate T#`), so the guard correctly falls through and the slot is still claimed. The real
  shape is #1590's: the T# is absent on the draw that happens to compile the shader. #3126.
- **"The world renders into an HDR target that the composite then loses."** Falsified: every seeded
  scene target in the title-screen frame is black at source (brightest channel 0-6 across five HDR
  targets). #3126.
- **"A skipped compute dispatch collapses the composite" (the charter's LUT/exposure shape).**
  **Falsified on the title screen, 2026-09-04** — this row was VOID for the right reason (the census
  had only been read on **calibration**), and the missing arm has now been run.

  Title route, steady state confirmed by capture provenance and by eye (29/30 `composited`, menu over
  black): **65,536 dispatch decisions across 21 programs**, and exactly **one** program ever skips —

  ```
  program=0x300ba70000 executed=15103 skipped=1 groups=640x1x1 local=64x1 threads=40960x1
  ```

  One skip in 15,104. Nothing is being systematically dropped. The dispatch shape points the same way
  — `640x1x1` groups of `64x1` is a **1-D** launch of 40,960 threads, not the ~`480x270` a
  full-screen 4K pass would take — but treat it as corroboration rather than a second proof: the
  census stores the shape with `if (gx) { entry.gx = gx; … }`, which **overwrites**, so the printed
  grid is the program's *last observed* launch and not necessarily the skipped one. The 1-in-15,104
  ratio carries the row on its own.

  **A draft of this row called the following a free cross-check and leaned on it. It is withdrawn as
  an argument and kept only as an observation, because it proves something much weaker than it
  appears to.** At 32,768 decisions the title run reports `executed=7455 skipped=1` against the
  calibration figure of `executed=7455 skipped=2` — matching **to the digit**. Two different screens
  running two different workloads do not produce byte-identical per-program counters by coincidence;
  an exact match means the interval measured is **common to both**, i.e. shared boot code before
  either screen's behaviour begins. Read that way it is a useful signature — the runs are still in
  common code at that ordinal — and not evidence about the screens at all.

  Three separate faults in the draft, each enough on its own:
  - **32,768 is the MIDPOINT of the title run's 65,536**, so it read that arm halfway — trap 257,
    whose remedy is "take the census from the block printed at exit". The draft cited trap 257
    approvingly elsewhere in the same change.
  - **The calibration figure carries no cumulative total in this doc**, so "the same total the
    calibration arm used" is not in the record. If that figure was calibration's *exit*, the
    comparison is a whole run against half a run.
  - **§ *The title screen's REAL numbers* governs the DRAWS-DISCARDED census, not compute decisions**,
    so invoking its same-total methodology here is a cross-census substitution.

  **None of this touches the falsification**, which rests on the title run's own **last census block**
  alone: 65,536 decisions, 21 programs, one skip in 15,104. Note "last block", not "exit block" —
  a draft said the latter and **there is no exit block**: the census emits only at powers of two
  (no `atexit`, no separate report), so decisions after 65,536 are unreported. The ratio is far too
  extreme for an unmeasured tail to threaten, but the instrument does not have the property the
  phrase claimed. Giving this census an at-exit flush is the natural follow-up, and it is also the
  other half of trap 257's own remedy — *"take the census from the block printed at exit"* — which is
  currently **not available for this instrument**. #3126, #2932.
- **MIMG `SRSRC` is not a user-SGPR index.** It names any SGPR, so a scan that treats every SRSRC as
  a user-data slot reports mostly false positives — scratch registers the shader loaded a descriptor
  into. An earlier list of "bases missing from the table" derived that way is discarded. #3126.
- **"Widening `rdna2_mimg_zero_mip_shape()` to recognize the rejected `IMAGE_LOAD_MIP` NSA packet
  (#3134) closes the reject, the same way it did for GTA V's `IMAGE_STORE_MIP` NSA sibling."**
  Half right, half falsified. Fragment `0x30be800000`'s reject at pc=134
  (`words=f004070a,00080500,0000052a`) is byte-verified against llvm-mc gfx1030's
  `image_load_mip v[5:7], [v0, v42, v5], s[32:39] dmask:0x7 dim:SQ_RSRC_IMG_2D`, and widening the
  shape function to admit it (UNORM=0/GLC=0, dmask=0x7, matching the plain-assembly encoding rather
  than GTA V's UNORM=1/GLC=1/dmask∈{1,0xf}) does make `rdna2_mimg_zero_mip_shape()` correctly report
  `shape=1`/`mip_vgpr=5`. **But the resource this instruction addresses is not eligible for the
  "prove the mip is zero and discard it" fast path at all**: on the live `s14072.prgcap` capture it
  declares **six real mip levels**, is **in the mip tail**, and the guest's mip VGPR is **not
  provably zero** (`[mimg-mip] shape=1 proven_zero_mip=0 img_dim=1/1 mips=6 mip_tail=1
  dataformat=7(Uint16) ncomp=2`) — a small `R16G16_UINT` pyramid, most plausibly a UE4-style
  auto-exposure luminance chain the guest computes itself via its own mip-level writes, not a
  downsampled color texture. This is the same underlying gap #2818 found on *Sonic Frontiers*'
  compute-side `IMAGE_LOAD_MIP` (12-mip 2D_ARRAY, not in the mip tail) — prosper's graphics texture
  path only ever *generates* a mip chain by blitting level 0 (`tests/fixtures/render_runner.h`,
  gated to `VK_FORMAT_R8G8B8A8_UNORM`), never uploads the guest's own per-level bytes, and an integer
  format like this one cannot even use that generation path (no meaningful linear-filtered downsample
  of texel IDs, and Vulkan does not expose `SAMPLED_IMAGE_FILTER_LINEAR` on pure-integer formats
  regardless). So the emitter's `res->declared_mip_levels != 1u` / `!res->proven_zero_mip` gates are
  correctly still rejecting it after the shape widening — reading `Lod=0` or a blit-synthesized
  chain would both render a wrong image, which per #2818's own rule is worse than the current
  visible reject. The shape widening landed anyway (decode-level groundwork, tested against the
  exact captured bytes) because it makes the CPU-side zero-mip proof accurate for this encoding and
  may unblock some OTHER draw that shares it but addresses a genuinely single-mip resource; it does
  **not** close #3134 on its own. Full detail: `docs/gpu/RECOMPILER_REMAINING.md` § Ruled out. #3134,
  #2818.
- **"The three-dword `IMAGE_LOAD_MIP` is an exotic packet that needs its own lowering."** Falsified.
  NSA is an address ENCODING, not a different operation, and the defect was the emitter's
  expected-address-count rule: `rdna2_mimg_dynamic_mip_shape` derived the mip register as
  `VADDR + n`, which is only true for the consecutive form, so it declined every NSA packet rather
  than name the wrong VGPR. Assembled by hand through llvm-mc gfx1030, the NSA and consecutive forms
  carry the SAME address vector (`[x, y, mip]` at 2D, `[x, y, slice, mip]` at 2D_ARRAY); the
  emitter's own coordinate gather already read NSA generically. It is now read as an encoding and
  lowers through the #3048 dynamic-LOD path, with an executed arm that puts the mip in v7 while v2 —
  the register the old arithmetic would have named — holds zero. The second half of the same fix:
  `shader_resource_mip_chain_plan` refused any resource whose SELECTED level is packed in the shared
  mip tail, which refused this resource's whole class rather than a corner (32x32 at four bytes per
  texel is smaller than one 64 KiB macroblock, so all six levels are in the tail); it is now admitted
  after proving the plan's in-block coordinates equal the ones `agc_shader_layout` published. #3134.
- **STILL OPEN, and this is what now holds fragment `0x30be800000`:** both halves above are
  compute-path facts, and this is a FRAGMENT stage. The graphics texture path uploads exactly one
  level (its chain is *generated* by a `vkCmdBlitImage` cascade, gated to `VK_FORMAT_R8G8B8A8_UNORM`)
  and has no native sampled decode for `R16G16_UINT` at all — `backend_color_format` falls through to
  `VK_FORMAT_R8G8B8A8_UNORM` for it, so an integer fetch on this resource would read converted texels
  even at level zero. The reject line now says which of the two it is: `[mimg-mip] … dyn_shape=1
  nsa=1 materialized_mips=1 compute=0`. The disassembly is unambiguous that the level is genuinely
  dynamic — `v_min_i32 / v_max_i32` clamp a log2-derived LOD into `v5`, and the x/y coordinates are
  shifted right by that same `v5` — so `Lod=0` remains the wrong answer. #3134, #2818.
- **"The scanout buffer and the render targets are two virtual mappings of ONE physical allocation,
  so the VA-keyed present match is the whole defect."** Falsified across **every colour slot**, and
  the run that falsified it also **corrected the premise the hypothesis was built on**.

  **The scanout buffers are render targets.** Both flipped VAs appear in the colour-target census as
  4K slot-0 persistent colour attachments, throughout the failing run (title route, steady state
  confirmed by eye: menu over black at 8x brightness):

  | flipped VA | physical | size | census lines (passes) |
  | --- | --- | --- | --- |
  | `0x9fc0000000` | `0x230000` | 3840x2160 | 946 |
  | `0x9fc2000000` | `0x2210000` | 3840x2160 | 976 |

  A draft of this row carried a fourth column of `no-effect(early)` drops "measured on the title route
  where this diagnostic had never been run". **Both halves were wrong**, and the correction is worth
  more than the column was. § *The title screen's REAL numbers* already records this census on this
  screen (8192 discarded, `no-effect` ~4400) and states the methodology: *census read at the same
  cumulative total in every arm*. `report_dropped_draw_target` emits only at power-of-two totals, so
  the draft's reading at 4,096 was a **snapshot one emission earlier**, not a run total — and its
  1,143 + 1,154 = 2,297 is almost exactly half of ~4,400, which is what that same measurement looks
  like one emission back. It was also unit-mismatched against the census column beside it: passes
  against draws. Use the existing table; do not quote the withdrawn one.

  **Read the census column precisely.** The line is printed after the empty-draw early-out, so it
  means *this VA was bound as slot 0 of a pass carrying at least one draw*. It does **not** mean a
  draw's output reached memory — masks, discards and store behaviour are all downstream. So the
  correct statement is "the scanout buffers are attachments of passes that carry draws", not "prosper
  renders into them".

  So the framing this row originally supported — *"prosper renders into `0x30…` while the guest flips
  `0x9fc…`, ~450 GiB apart, so no VA-keyed lookup can connect them"* — **is withdrawn**. Those VAs
  are not a region the renderer never touches.

  **But do not swap it for the opposite error.** "The present path can therefore see them" is *also*
  unmeasured. `guest_scanout_publishable` tests `renderer_owns_target` (a `g_rtt` hit on the flipped
  VA) **first**, short-circuiting ahead of `guest_authored`, so a decline of `SkipNotAuthored` is
  itself evidence that `g_rtt` did **not** hold the VA at that flip. The census (pass-render time) and
  the publish check (flip time) are different moments and must not be read as one. The probe now
  prints `rtt_owns=` and the decision name beside the physical address so this becomes a measurement.

  **TWO STATES, and this row previously blurred them — the same mistake this file's own banner warns
  about for `max_nonblack`.** They are different failure states and their evidence does not transfer:

  | state | what reaches the screen | source of the `authored=0` / `SkipNotAuthored` evidence |
  | --- | --- | --- |
  | **title screen** (measured here) | a menu frame exists, so something published | a *different run*, days and several merges earlier |
  | **main menu / first map** | nothing (`fresh=0 retained=0`) | that run |

  The right-hand column deliberately says *run*, not *regime*. The two sets of facts were collected
  days and several merges apart, so code state, route and `PROSPER_RENDER_SCALE` explain the
  difference as readily as the screen does, and nothing here separates them. One run collecting the
  census and those counters together settles it; until then, cite the run.

  The guest-scanout fallback's stage-1 gate declines for **four** reasons, and only two of them
  (`SkipPublishedGpu`, `SkipRendererSource`) mean something else published; the other two are
  `SkipNoPresentContract` and `SkipScaledPresent`. All four print nothing, so they are
  indistinguishable in a log. `guest_scanout_present.hpp` says so itself, and records the precedent:
  Bendy's (PPSA27616) zero-line control is reported as **"never reached"** rather than as a decline,
  because the instrument cannot tell those apart today.

  So: measured, **0** `[rtt] GUEST SCANOUT` lines across a full title-route run that reached and held
  the failing steady state — and that is honestly reported as **never reached**, not as evidence of
  what published. A draft of this row inferred "the menu therefore publishes" from the zero count;
  that inference is withdrawn, having violated a precedent written into the header it reasoned about.
  **The publishing claim rests on the frame instead** — and it rests on the frame's RECORDED SOURCE,
  not on the image. `tools/screenshot` captures through `present_snapshot`, which **falls back to the
  guest's own display buffer** when the renderer published nothing (`videoout_present.cpp:187-196`,
  returning `RawScanout`), and saves it by default (`render_first` defaults to 0). So a menu-bearing
  PNG on its own proves nothing: the guest composites its menu into `0x9fc0000000` itself, and that
  image would look identical.

  The discriminator is recorded per capture, so no re-run is needed. Across both title-route runs the
  manifest reports **29 of 30 captures as `composited`** (`CaptureSource::Rendered`) with only index 0
  — the all-black first frame — as `raw_scanout`. The steady-state menu frame examined by eye is
  `composited`. **That** is the evidence a frame was published: prosper composited it, rather than the
  tool echoing back guest memory.

  (Do not cite `present_readback` here, as a draft of this row did. `tools/screenshot` never calls it
  — `screenshot.cpp:5`'s comment says otherwise and is stale — and it carries the same fallback
  hazard at `videoout_present.cpp:132-138` regardless.)

  Do not substitute the renderer's own `frame_%04d.bmp` for this without collecting it: that dump is
  fed by `selected_pixels` (`live_renderer.cpp:10160` → `:10184`), so it would prove
  `have_selected_pixels` — stage 1's second input — which is a *stronger* statement about the gate but
  a different artifact, and it was not produced by these runs. An RTT dump would be weaker than
  either: it would show only that the menu was drawn somewhere.

  Two things survive this correction intact. `rtt_owns=` **cannot be collected on the title route**
  (the report sits inside the stage-1 `Publish` branch). And the forward direction holds: any
  `authored=` or `rtt_owns=` datum necessarily came from a moment where stage 1 returned `Publish`.

  What does **not** follow is that the older `authored=0` / `px_front=none` facts differ from today's
  run *because of regime*. Those runs are days and several merges apart, so code state, route and
  `PROSPER_RENDER_SCALE` are equally live explanations. Attach the run, not just the regime — and the
  cheap way to settle it is one run collecting the census and those counters together:

  ```
  PROSPER_PASS_LOG=<window> PROSPER_TARGET_PHYS=1     # census + px_front/px_vo/px_last in ONE run
  ```

  **Do not reach for `PROSPER_RTTLOG` to get the present counters.** It is in the list at
  `live_renderer.cpp:1674-1679` that disables `live_gpu_targets`, so it measures a differently
  configured renderer. The counters do not need it: `px_front`/`px_vo`/`px_last` come from
  `present_source_name()` printed under `g_pass_log_window`, i.e. `PROSPER_PASS_LOG`, which is **not**
  in that list.

  **The alias hypothesis is dead**, now over the population rather than one slot: **55,868
  resolutions, 0 unresolved, 82 distinct targets** across slots 0-6. Excluding the scanout buffers
  themselves, targets whose *physical extent* overlaps either scanout buffer: **0**; nearest is
  **390 MB** away. The slot coverage was added after review and earned its keep — **24% of
  resolutions (13,669) are in slots 1-6**, and since `is_live_render_target` consults `g_rtt`, which
  is populated for every slot, an alias there would have been exactly the proposed link, in exactly
  the region a slot-0 census cannot see. (One gap remains in "population": a *declined* MRT1 base
  never sets `persistent_id1`, so it cannot reach the census.)

  **What is left is a three-way question, and this file already answers part of it.** The two
  tempting branches are "only the UI is ever drawn there" and "the scene is drawn and then wiped".
  Neither is the branch already measured above: the scene **reaches** the target and is **stored as
  black by magnitude** — PixelHistory has tonemap `shaderOut 0.001099` storing `0`, because
  `0.001099 x 255 = 0.28` rounds to zero in `R8G8B8A8_UNORM`, and § *This is not a composite defect*
  records that the draws run and write nothing. An A/B between the first two branches would exclude
  the answer already in hand. The open part is why the value arriving at the store is that small, not
  where the picture goes.

  The strangest remaining fact, with its regime attached: **in the non-publishing regime**
  `select_present_source` returns `None` (`px_front=none px_vo=none px_last=none`, `fresh=0
  retained=0`) for buffers that — on the title route at least — are attachments of drawing passes.
  Whether that also holds of the flipped buffer *in that regime* is untested, because the census and
  those counters have not yet been collected in one run. That is the cheap next measurement.

  This also dissolves a puzzle instead of deepening it: if prosper renders into a `VkImage` keyed by
  the scanout VA, guest memory at that VA need never be written, which is consistent with
  `videoout_buffer_authored_locked` reporting `authored=0` with nothing wrong at that point at all.

  **Caveats.** `guest_write_watch_va_to_phys` returns the FIRST range containing the address without
  checking it is large enough — fine for a probe, not for a production caller. And `authored=0` has
  four causes, of which **two** are a blind instrument rather than an absent write
  (`!buffer_digest_valid[slot]`, i.e. no baseline seeded; and a write covering none of the digest's
  sample points), so `buffer_digest_valid` alone does not separate them. #2932, #3126.
