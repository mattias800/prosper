---
kind: status
status: current
---

# Sonic Frontiers (`PPSA03831`) — status

Tracker: [#1891](https://github.com/mattias800/prosper/issues/1891). Engine: **Hedgehog Engine 2
(Needle renderer)**, SurfRide UI, statically linked CRIWARE middleware — determined from the eboot's
own embedded shader source paths (`Library\hedgehog\…`, `Library\needle\…`) and the dump's
`NeedleShader.pac` / `raw/hedgehog/` asset trees, not assumed from the publisher. *Sonic Origins*
(#1871) and *Sonic Racing: CrossWorlds* (#1895) share parts of the same stack.

## Current state — rung 3, the stage renders (2026-12-27)

The first Cyber Space stage renders in full colour: Sonic, terrain, shadows, rings, sky and HUD, on the
routed `prosper-app` run. Two defects had hidden it:

- **AGC's context-state operation was a no-op.** The game brackets its clear helper with "push and
  clear" and "pop" (NID `qj7QZpgr9Uw`). Ignored, the helper's registers, `DEPTH_CLEAR_ENABLE` among
  them, leaked into every later draw. The washed-out world of September was visible because of that
  leak, not because its depth was right.
- **A depth clear wrote the rectangle's own depth.** The helper draws at depth 0.5 with
  `DB_DEPTH_CLEAR` = 0. prosper stored 0.5, and the reverse-Z world behind it failed its depth test. A
  clear draw now writes the register (`src/gpu/state/depth_stencil_clear.hpp`).

Not yet done: a comparison against the PS5 reference pictures, and play beyond the start of the stage.
The sections below are the history of the black world.

## September 2026 — gameplay world visible, shader failures remain

On 2026-09-19 the project owner confirmed that **Sonic's world is visible with #3731**, although
some shaders still fail. This supersedes the black-world state described below; it does not claim
complete rendering or an FPS improvement. The remaining shader work is tracked in #2790.

The publication fix also affects Sonic after graphics creates its persistent target: later CPU
compute results must replace its contents, not re-authorize the previous device image. The claim
that Sonic's path was untouched because it never had a device image was false. The author's earlier
non-black percentages were not isolated by fresh save state, so they are not retained as comparable
measurements; see the [handoff correction](https://github.com/mattias800/prosper/pull/3731#issuecomment-5743648998).

This correct path may upload a full CPU snapshot where the stale-image path previously skipped it
(33,177,600 bytes for a 3840×2160 RGBA8 target). That is required publication work, not a measured
frame-time or FPS regression. Keeping it on the GPU is a separate optimization with the same
content-authority contract.

### Scalar-seeded fragment loop masks (2026-09-22, #3767)

The retained 929-dword fragment program that declined at `s_andn2_b64` pc328 now recompiles
with its captured 19 resources, and the resulting module passes `spirv-val`. A fresh routed live
run also admits the pair in the structured loop and reports **guest wave64**; this live diagnostic,
unlike the retry tool's wave-size default, establishes which mode that draw actually uses.

The repair preserves the real scalar definition: pc2's `s_load_dwordx8 s[80:87]` supplies both
words of s[84:85]. A static proof checks the pair's physical reads/writes and follows mask aliases
through control-flow joins before projecting the loaded bits into the existing Boolean loop PHIs.
Raw descriptor uses before the loop remain scalar. Unknown lifetimes, observable omitted bits,
partial writes, and scalar reductions still decline; the general compute projection gate is unchanged.
The earlier compile-only undefined-entry fixture remains a negative case, not the repair's witness.

Terminating GPU fixtures cover both nested backedges and a zero-iteration path with different low
and high seed words. Breaking either backedge's Boolean carry separately fails the pixel assertion.
The zero-iteration fixture also exposed an existing all-ones MBCNT defect: counting participating
invocations disagreed with physical lane position at edge pixels. The literal-mask path now uses
the existing calculation from lane position, independently of whether wave operations are enabled.

**This is not a claim that the world renders correctly.** The first live capture still shows a broad
cyan surface obscuring most of the scene. Restoring this producer does not establish that its
earlier rejection caused the final image defect. The comparison artifacts and compiled modules are
retained in the private `sonic-astra-20260922` evidence checkpoint; #2790 remains open.

### Earlier black-world baseline


A committed input route (`scripts/sonic-frontiers-PPSA03831/reach-gameplay.pad`) takes the title
from boot to **`GameModeStage` running a Cyber Space stage (`w6d01`)** with real GPU work: the
guest streams all one hundred `w6d01_trr_s00..s99` terrain sectors plus `w6d01_gedit`, loads
`ui_gamemodestage*.pac`, streams `sound/cyber_sound/bgm_cyber.awb`, and its submitted draw rate
rises from **48 draws/flip on the title screen to a sustained 449 draws/flip** in the stage.

The gameplay HUD composites correctly at 3840x2160 — ring counter, the five Red Star Ring slots,
the boost gauge, and **a stage timer that advances monotonically with the guest's flips**
(00:52.39 -> 00:56.76 across one 55-sample capture; 01:02.36 -> 01:05.83 across a second run).
A running stage clock is the discriminator this title offers and a menu cannot fake it: no
aggregate frame metric was used to make the call. Checked-in capture:
`assets/screenshots/sonic-frontiers-cyberspace-hud.webp` (direct unmodified `tools/screenshot` frame,
3840x2160, route arm, stage clock at 00:55.89).

**In that earlier capture the display remained black behind the HUD (#2790)**, and 16 of the
stage's 32 compute programs were rejected. Those historical counts are not a current census.
Subsequent shader support and correct compute-result publication changed the visible result;
remaining rejects still need to be resolved without treating every black pixel as a shader defect.

## Compute writeback profile (2026-09-07, #3407)

A fresh run on `1ddde6da386f` used the committed route, F8 at 300 seconds, F9 at 330,
and capture-gated phase/image timing across all programs. Its completed F8 has 322 renderer
records, 662 compute records, 20/21 pre/post samples and zero dropped records. All 542 phase
rows and 284 completed image-writeback rows lie within that capture interval. Compute records
also include CPU fast paths and early declines; phase rows are not a complete dispatch census.

Image layout took 505.709 ms in completed rows. Four 3840×2160 groups account for 443.212 ms:
`111503adecbc99bf` binding 7 (Uint8×4, tile 27), `57b6ed05eb1201e0` binding 7
(Uint32, tile 24), `58b3e5c2529091f0` binding 5 and `e3c2229a45c7807c` binding 9
(Unorm8×4, tile 27). These are exact 33,177,600-byte linear transfers into 33,423,360-byte
guest surfaces. The separate buffer program `dd5611041d9f7392` has 96 Vulkan phase rows
with 655.31 ms buffer setup and 573.74 ms buffer writeback; existing timers do not separate
its comparison, copying and cache/watch costs.

This is a diagnostic profile, not a quiet baseline or a claimed saving. Concurrent 199 Hz
`cpu/cycles/P` profiling spans roughly 285–306.5 seconds and records 11,021 samples.
Whole-record `perf script` loses hot user call chains; decoding the main thread separately
recovers copy, comparison and compute tiling callers. Those optimized callers do not always
separate setup from writeback. The subsequent F9 retains the known black world and HUD at
00:33.23; it is not proof of correct world rendering or replay equivalence.

The subsequent same-binary pair on `4a333768c936` confirms actual GPU retile of the
one-layer array output, but does **not** establish a meaningful net win. Treatment ran first;
both arms used fresh state, the committed route, F8 at 300 seconds and F9 at 330. Each has
31 selected `e3c2229a45c7807c` dispatches and one CPU poison-verification row. The other
30 treatment writebacks report `gpu-retile=1 dim=5 layers=1 texel-depth=1`.
CPU-control → GPU-treatment means are 7.414 → 7.698 ms total per selected dispatch,
4.027 → 3.600 ms writeback, and 0.372 → 0.810 ms in the post-shader GPU interval.
Across the four measured 4K groups, weighting both arms by the control's group counts gives
6.385 → 6.344 ms/dispatch (about 0.65% lower), with CPU savings largely offset by GPU/wait/setup.
Both screenshots retain the known black world and HUD; newly rendered FPS remains unavailable.
The next iteration removes the separate full-output GPU clear and uses shifts for power-of-two
addressing.

The revised single-pass pair on `e45e19f7be8f` has 33 CPU-control and 32 GPU-treatment
selected dispatches, complete GPU timestamps and zero poison rows in both arms. Every treatment
row confirms GPU retile. With the control's counts weighting the same four 4K groups, total
cost is 5.859 → 5.700 ms/dispatch (2.71% lower) and writeback is 4.119 → 3.601 ms (12.58% lower).
Wait rises 1.299 → 1.627 ms and the GPU post-shader interval rises 0.359 → 0.675 ms, so much of
the CPU saving is offset elsewhere. The selected program's total is 6.606 → 6.492 ms; binding-9
image writeback is 2.514 → 1.984 ms. This is a modest observed compute gain in one same-binary
pair, not a stable general speedup or newly rendered-FPS claim. Both screenshots show the known
black world/HUD at 00:35.18 / 00:37.58. Both main audio streams have zero pre-F9 consumption-demand
shortfalls, without proving audible continuity or physical hardware XRUN behavior. #3439.

## Packed render-target GPU conversion (2026-09-07, #3437)

The selected sampled input is now verified against the live imported image: binding 10 of
`0x200599c900` / hash `0xe3c2229a45c7807c` requests packed 10-bit UNORM, while 200 selected
available imports reported a same-device 3840×2160 RGBA8 UNORM color target with transfer-source
usage. Other declarations occur at the same code address; this is the exact packed-input population.
The compute backend now copies that authoritative image through an integer quantization shader into
the requested packed image, within the existing submission. It preserves filtering after 10-bit RGB /
2-bit alpha quantization, source pins and layouts; incompatible views retain the CPU fallback.

An exploratory same-binary comparison on `a4e3757b5115` used fresh saves/caches, the committed
route and immediate presentation. Only `PROSPER_NO_GPU_PACKED_RTT=1` differed in the normalized
launch environment. F8 at 300 seconds recorded 26 CPU-fallback / 27 GPU-converted target dispatches,
all successful, all with GPU timestamps and complete capture footers. Their mean total cost was
**14.502 / 6.717 ms per dispatch** (53.7% lower in this pair), including setup, dispatch/wait,
writeback and cleanup. Setup was 8.923 / 1.059 ms; GPU preparation was 0.500 / 0.693 ms,
including the new conversion. Writeback still cost 3.836 / 3.616 ms, while cleanup rose from
0.009 to 0.575 ms. The standalone shader interval excludes the conversion and is not its cost.

Guest presentations were 5.19 / 5.39 per second, host presentations 5.19 / 5.19, and CPU use
1.91 / 1.61 cores. Newly rendered-frame rates were unavailable; this is not an FPS improvement
claim. Extra compositor screenshots/focus changes investigated the user-reported menu defect before
the timing windows (last baseline intervention about 217 seconds). They did not overlap F8, but
subsequent effects are unproven: the pair is exploratory and whole-prefix audio comparison is excluded.
The later F9s show the known black Cyber Space world with visible HUD at 00:26.95 / 00:27.33;
HUD colors/icon poses differ at these different guest instants, so they are not pixel-equivalence proof.
The blank modal, absent menu clouds and wrong title artwork remain open in #2206; cutscene
corruption remains in #3436. Independent execution tests cover exact values and filtered precision.

## Mapped GPU detile inputs (2026-09-07, #3434)

A same-binary native `prosper-app` comparison on `f0fb9f112998` used the committed
`reach-gameplay.pad` route, fresh saves/caches, immediate presentation and serial 380-second
runs. Both arms kept GPU detiling enabled; only `PROSPER_NO_GPU_DETILE_INPUT_REUSE=1` differed.
F8 captured at 300 seconds, before F9 at 330 seconds. The complete captures had no dropped
renderer/compute records. The input mapping now returns to the bounded renderer staging pool
only after the last submission owner releases it; every upload recopies all six source faces.

The other-texture bucket fell from **881.231 ms / 214 references = 4.118 ms/reference** to
**206.440 ms / 233 = 0.886 ms/reference**, a **78.5% reduction in this component per reference**. The captures
recorded 162 and 175 GPU detile uploads, with zero and 175 input reuses respectively. This is
one comparison, not an aggregate FPS result: newly rendered-frame counts were unavailable.
Guest/host presentations were 4.99 and 5.79 per second, and CPU use was 1.88 and 2.03 cores.
Compute cost per record stayed near 1.95 ms; the expensive packed-10-bit sampled-input program
(`0xe3c2229a45c7807c`) still cost 14.30 / 14.58 ms per dispatch. Its conversion/writeback work
remains in #3407.

Both F9 screenshots show the known black Cyber Space world with intact HUD (timers 26.68 and
29.95); they are different guest instants and do not establish a rendered-gameplay milestone.
Before F9, the last cumulative SDL input-demand snapshots showed 1 / 0 shortfall callbacks out
of 15,421 active callbacks in each arm. These are not hardware underruns or evidence of an
audible fix. The separately reproduced opening-cutscene corruption is tracked in #3436.

## Intro audio and retained color targets (2026-09-07, #3411 / #3415)

AudioOut2 now owns a separate float buffer for every port/channel and consumes each submitted grain
once. The guest shares a scratch address between its MAIN and auxiliary outputs; copying only at
Push lost MAIN audio, and repeating the last saved grain produced buzzing. The listener confirmed
recognizable Sonic ring audio after the fix. Severe delivery gaps remain; see `AUDIO.md` for the
submission measurements and regression tests.

One-layer `img_dim=5` color samples now pass all four retained-target gates: later-consumer
inspection, lazy readback suppression, frontend target selection, and backend borrowing. Multi-layer,
MSAA, storage, and incompatible extents remain excluded. The sampled view follows SPIR-V reflection;
this title's depth-one descriptors ordinarily compile to non-arrayed base-slice images. No mutable
UNORM/UINT reinterpretation from the #3407 WIP branch is enabled.

Two 105-second windowed immediate-present runs used separate fresh save directories, audio-flow and
readback-reason diagnostics, and no concurrent builds. The baseline at `46f9853e` presented **470**
frames; the changed binary presented **1,086** (**2.31×**). Their last cumulative readback reports
showed `same_batch_cpu=6247/128061MB` and `same_batch_cpu=0/0MB`, respectively (the diagnostic's MB
unit is MiB, and reports are periodic, not final totals). These counters do not include every
compute-side rematerialization. Fresh MAIN submissions increased from roughly 35–40 to 80–92 per
second, still below the required 188. The listener confirmed correct colors and audio in the faster
run; smooth audio is not yet established.

`mrt_binding` and `texture_sample_render` pass. The latter checks exact CPU-reference pixels for 2D
and arrayed views of a retained single-layer image, including feedback copies; its Vulkan validation
messenger was active and reported no errors or warnings.

## What stood between the title screen and gameplay: a twelve-page boot notice queue

A no-input arm never leaves the title screen because a **modal notice queue** opens over it and
stays. Its pages are the game's own post-update notices — "Extras", "Update notification",
"Game update", "Update Details", "Update", "Additional options", "Action Marks", "New Game+" — each
a blue header band over a full-width body panel. Measured behaviour, all from live captures:

| Question | Answer, and how it was measured |
| --- | --- |
| How many pages? | **Twelve.** Confirms 40 flips apart: presses 1-12 each advance one page and press 13 activates a main-menu entry. |
| What advances it? | **Face buttons only.** A single-button sweep (triangle, square, circle, options, touchpad, l1, r1, right, left, down, up, cross, 60 flips apart) advanced the panel on every face button and on **none** of the four d-pad directions — `right`, `left`, `down` and `up` left the header on "Update Details" for 240 flips, then `cross` advanced it. |
| Where is the cursor afterwards? | On **"Extras"**, the last of the six main-menu entries, so five `up` reach "New Game" whether or not the list wraps. |
| Is the queue route-stable? | **Yes, and independently of save state.** This row used to say "only against an isolated save area"; that is withdrawn. A `boot_trace` arm of the committed route reaches `GameModeStage` **with an existing save present**, so twelve confirms consumed twelve pages with that save in place. The page count is the whole of the queue-length story and it is speed-independent — one page per face press (row above) — so this **falsifies** that story rather than leaving it unseparated — the page count, not the wider question of whether save state matters, which the 2×2 above does not settle. ([#2790](https://github.com/mattias800/prosper/issues/2790), PR #3049.) |

This is why 405 dense confirms (one every 20 flips) got no further than six did: the pages are
consumed one per press with an animation between them, so spacing, not volume, is what clears the
queue. It is also why the earlier reading of this panel as "renders almost no text" (#2206) is
incomplete — see below.

## Route

`scripts/sonic-frontiers-PPSA03831/reach-gameplay.pad`, flip-anchored, with a header explaining
every window.

**If a run parks in the "Extras" menu it desynced — that is not a render or input wall.** Measured
2026-08-27: one live-renderer arm sat there for its whole length (24/24 frames with content,
`pixel-distinct=24`, guest healthy) and never reached the stage. It is the same end state the
Ruled-out rows below record for **two** distinct causes, both ending in a confirm activating
"Extras": a `--warmup-seconds` window, and flip/wall-clock desync under host load. My failing arm used
**no** `--warmup-seconds`, so that cause is excluded there and host load is the remaining candidate.
Check `uptime` and which of the two applies before diagnosing anything.

**Save data was never shown to explain this**, although one arm made it look that way. The
queue-length *mechanism* is separately falsified (see the notice-queue table above); that is a
statement about the mechanism, not about whether the save matters. The 2×2, with arm counts, because
the asymmetry is the whole point:

| frontend | save state | reaches `GameModeStage` |
| --- | --- | --- |
| `boot_trace` | existing save present | **yes** — `ui_gamemodestage` markers, and 189 log lines naming `w6d01_trr` terrain sectors (arm count not recorded) |
| `boot_trace` | empty `PROSPER_SAVE0` root | **yes** (arm count not recorded) |
| live renderer | existing save present | no — parked in Extras (**n=1**, no `--warmup-seconds`) |
| live renderer | save moved aside, and `PROSPER_SAVE0` | yes (two arms) |

Two limits on what that table can carry. The cells that do the overturning have **no recorded arm
count**, so a table whose only counted cell is the `n=1` it overturns is weak evidence for a positive
claim. And `boot_trace` reaching `GameModeStage` is not the same as *the authored route* having run —
this document's own step table has the path passing `GameModeOpening` and `raw/event/scene/ev0020*`
at f2600, and neither arm was checked for those markers. A `PROSPER_FILELOG` arm with
`PROSPER_PAD_SCRIPT_LOG=1` would settle it by grep and has not been run.

What the table does support is the **negative**: the single renderer failure sits inside this title's
own 1.5–3.4 flips/s spread, so "save present" and "slow arm" were never separated on that frontend.
That is enough to withdraw the precondition and not enough to assert its opposite — **do not treat an
empty save root as a precondition of this route, and do not treat it as established that the save is
irrelevant.**

**`boot_trace` is the fast loop** — **17–30 flips/s**, against the live arm's 1.5–3.4, so `f2900` is
~100–200 s rather than 14–32 minutes. Today's arm measured ~17 and ~30 is recorded elsewhere in this
document, so treat the range as 17–30 rather than either endpoint. The nearest independent figures
are **two `tools/screenshot` arms with Vulkan rendering suppressed** (the `--warmup-seconds` row
below): 6,994 flips / 420 s = 16.7/s and 1,669 / 90 s = 18.5/s. Those land in the same band, but they
are a *different frontend* and n=2 — corroboration that a non-rendering arm runs at roughly this
rate, not a second measurement of `boot_trace`. The nine-arm row below is about `boot_trace`
desynchronising under host load and publishes no flip rate at all; do not read it as supporting this
number.

```bash
PROSPER_PAD_SCRIPT=@scripts/sonic-frontiers-PPSA03831/reach-gameplay.pad \
PROSPER_PAD_SCRIPT_LOG=1 PROSPER_FILELOG=1 \
  timeout --foreground -s TERM -k 5s 220 ./build-linux/boot_trace <DUMP_ROOT>/PPSA03831-app0
```

Both switches are required, and omitting either fails in a different direction. Measured across five
arms of this route:

| switches | `.pac` lines | route position | mode markers |
| --- | --- | --- | --- |
| neither | 48 | — | — |
| `PROSPER_PAD_SCRIPT_LOG` only | 52 | present | **absent** |
| both | **1140** | present | **present** |

`PROSPER_FILELOG` is what makes the mode markers appear. Note a bare arm still prints ~48 lines
containing `.pac` — but they are `[apr] WARNING:` duplicate-asset notices, not `[file] open` records,
so a grep for `.pac` returns hits while no game mode is nameable. That is exactly enough to look like
file logging is already on. `PROSPER_PAD_SCRIPT_LOG`
is what gives the route's position in its own anchor units. **Both of this document's `boot_trace`
errors came from missing one of them:** the row retracted below was written from an arm with
*neither*, whose absent flip counter became "boot_trace has no flip counter"; and a later arm with
`PAD_SCRIPT_LOG` but no `FILELOG` showed no mode markers and nearly became "the stage was never
reached".

**On a live renderer arm, budget generously:** single-run rates of 1.5, 2.8 and 3.4 flips/s across
three arms of this route, so `f2900` landed between ~14 and ~32 minutes and one arm missed it inside
a 1400 s timeout. `--render-every 6` moves it ~1.5x (2.84 → 4.27) in one matched pair.

The shape:

| Flips | Input | Reaches |
| --- | --- | --- |
| f1100-f1540 | 12 x `cross`, 40 apart | clears the boot notice queue |
| f1700-f1940 | 5 x `up`, 60 apart | main-menu cursor "Extras" -> "New Game" |
| f2100 | `cross` | confirmation dialog |
| f2300 | `cross` | answers it |
| f2600 | `cross` | `GameModeOpening` + `raw/event/scene/ev0020*` |
| f2900 | `cross` | `GameModeStage` + `w6d01` terrain + `gedit` + stage HUD pack |
| f3300+ | held `cross` | skips the in-engine opening into the stage |
| f5200+ | `left-stick-up` blocks | forward motion under player control |

**The sampling window has to span the whole run, and the defaults do not.** `--seconds` is the
*interval between samples*, not a start delay; the loop runs `while (saved < count)`; and `--timeout`
defaults to a hard **900 s** (`tools/screenshot/screenshot.cpp`). A live arm on this title runs at
1.5–3.4 flips/s, so `f2900` is 850–1,930 s and the `f5200` gameplay block is 1,530–3,470 s — a
`--seconds 3 --count 55` plan samples for 165 s and exits before the route's first input is due.
Sample sparsely across a long timeout instead: 55 samples 70 s apart covers 3,850 s.

**No `--warmup-seconds` on this route.** It suppresses Vulkan rendering, which moves the guest's flip
rate off wall clock and fires every window at the wrong guest state (see the Ruled out row). It is
also not a way to skip the wait: there is no capture-delay flag that leaves rendering live, so the
window has to be long rather than late.

```bash
PROSPER_GUEST_ARGS=-force-gfx-direct PROSPER_RENDER=1 \
PROSPER_PAD_SCRIPT=@prosper/scripts/sonic-frontiers-PPSA03831/reach-gameplay.pad \
PROSPER_SAVE0=~/frontiers-work/save/run1 \
  ./build/screenshot <DUMP_ROOT>/PPSA03831-app0 \
  --seconds 70 --count 55 --timeout 4200 --out ~/frontiers-work/shots/run1
```

**Reproduction:** the file-oracle result reproduced on four CPU-only `boot_trace` arms and the live
HUD-with-running-clock result on two `tools/screenshot` arms. The route itself is flip-anchored, so the same
windows drive a CPU-only arm at ~30 flips/s and a live 3840x2160 arm at ~3 flips/s unchanged — that
is why it needs no per-host tuning, and also why `--warmup-seconds` breaks it: moving the flip rate
relative to wall clock moves every window off the guest state it was authored for.

## History: the world was black in the stage — 16 of 32 compute programs never execute (#2790)

The gameplay HUD is correct and complete; behind it the frame is black. The cause is upstream of the
composite: with `PROSPER_COMPUTE_PROGRAM_CENSUS=1` in the stage the final census block reads

```
[compute-census] 131072 dispatch decisions over 32 program(s)
```

and **sixteen programs are listed with `executed=0`** — the census prints per-program detail only for
programs that skipped at least once (#2745), so sixteen of the thirty-two never ran at all. Three of
them dispatch **2880 threads wide**, the exact width of this title's scene target, so they are
screen-space passes over the frame the player is supposed to see.

The reject classes, and their share of the sixteen:

| Reject | Programs | Encoding |
| --- | --- | --- |
| `unresolved-operand`, SOP2 reading **SCC** (`ssrc0=253`) | 5 | `886a6bfd` `fmt=0 op=0x10` |
| `unresolved-operand`, SOPP `s_cbranch_execz` | 2 | `bf880027` `fmt=4 op=0x8` |
| `unresolved-operand`, SOP2 | 2 | `856a802b` / `856a802f` `fmt=0 op=0xa` |
| `unresolved-operand`, MIMG | 2 | `f0040308,00000101` `op=0x1 dim=1`; `f0380328,00091103` `op=0xe dim=5` |
| `unresolved-operand`, SOP1 writing `dst=126` (EXEC_LO) | 1 | `befe3bff,00000000` `fmt=1 op=0x3b` |
| `unresolved-operand`, VOP1 with SDWA | 1 | `7e2c0ef9,00061216` `fmt=7 op=0x7` |
| `compute-cfg-reject reason=exact-wave-dispatcher-unsafe guest-barrier=1` | 2 | — |
| `unrecorded` | 1 | — |

The SCC group is not an unknown encoding: `rdna2_emit_alu.cpp:764-792` deliberately **poisons** the
tracked SCC when a wave-mask op writes `SCC = (mask != 0)`, because that is a cross-lane reduction
the per-invocation model cannot form, "so a later consumer … rejects instead of misreading". The
poison is the right default; the cost here is five whole programs, and the `s_cbranch_execz` pair
looks like the same family reached through EXECZ. So the largest single lever is plausibly
**wave-level SCC/EXECZ semantics for compute** rather than sixteen unrelated gaps.
`CONFIDENCE: MED` on that grouping — the SOP2 operand decode and the family argument are inference;
the census numbers and encodings are measured.

### What the presented frame looks like, and what it rules out

- Almost every published frame is `guest_scanout` — prosper composited nothing for that flip and
  republished the guest's own display buffer, which holds only the HUD. In the stage window:
  3 composited of 55 samples, 2 of 50, and 3 of 100 across three arms.
- The guest-composited HUD spans `x[64..3776] y[59..2090]` of 3840x2160 — full frame, correctly
  placed, about 1% of pixels non-black.
- The frames prosper *does* composite are confined to the top-left **2880x1620**, exactly 75% of each
  axis and unscaled, and contain a flat blue-grey gradient — sky and fog with no geometry. 2880x1620
  is Hedgehog Engine 2 dynamic resolution at 75%.
  **The reading attached to that measurement — "what a scene target looks like when its shading
  passes never ran" — is superseded (2026-09-17).** The measurement stands; the inference does not.
  The world *is* shaded, into `0x2049a00000`, and dumping that surface from an F9 bundle shows a
  fully textured Cyber Space level (#3711). Whatever those three composited samples caught, it was
  not an unshaded scene target. See *The first failing boundary* below.
- **The present path is not broken in general.** In the same arms prosper composites the in-engine
  *cutscene* correctly at full width (`x[0..3839] y[272..1887]`, letterboxed). Only the stage fails.
- **It is not a `--warmup-seconds` artifact.** The control arm used `--warmup-seconds 90`, so the
  renderer was live continuously from flip 1517 — before `GameModeStage` loaded at flip ~2900 — and
  produced the same HUD-over-black frames from flip 3429 to 4325 and the same 2880-wide rect.

This is the frontier for this title, and it is plausibly a **Hedgehog Engine 2** finding rather than
a Frontiers one: *Sonic Origins* (#1871) and *Sonic Racing: CrossWorlds* (#1895) share the Needle
stack, and CrossWorlds' "the composite then goes uniform" (#2013) deserves a census taken the same
way before it is treated as unrelated.

### The first failing boundary, from captured commands (2026-09-17)

The census above says *which* programs never run. It does not say which missing program the picture
depends on, and a census cannot: sixteen absences look alike. Reading the in-stage F9 bundle as a
producer/consumer graph rather than as a list does answer it, and the break is a single edge.

| # | step | evidence | state |
| --- | --- | --- | --- |
| 1 | **162 draws** render the world into `0x2049a00000` | draw-target census of the in-stage submit | **correct** — dumped, a fully textured Cyber Space level (#3711) |
| 2 | bloom/downsample pyramid produced | rgba16f 3840 → 1920 → … → 60 seeds present | correct — but **not the pyramid step 3 reads**. That one is the 2048² mip chain at `0x2026900000`, matched here by SHAPE rather than by address, and it is 32 MiB of zeros. #2790. |
| 3 | ~~**compute `0x2005713000` writes `0x2037960000`**~~ — **the direction is backwards (2026-09-17)**: it **reads** it | the same binding table, read correctly: `class=2` is **Texture**, not a write. `--inspect-only` prints these as `CS TEX b=10 addr=0000002037960000` (the field is `%016llx`, no `0x`), against `CS STORAGE b=4 addr=0000002026900000` for what it does write | ~~never runs~~ — it **did not** run when this row was written (`exact-wave-dispatcher-unsafe guest-barrier=1`); #3713 fixed that and it now executes. `0x2005713000` is a six-level downsampler: it consumes `0x2037960000` through 16 `IMAGE_LOAD`s and writes a mip chain at `0x2026900000`, `0x2026100000`, `0x2025f00000`, `0x2025e80000`, `0x2025e60000`, `0x2025e50000` — **all six zero**. #2790. |
| 4 | **`draw[186]` and `draw[188]` read `0x2037960000`**, write `0x204f9a0000` | their resource lists, both `addr=0x2037960000 declared=33177600` | ~~consumes a surface nothing produced~~ — **stale for the same reason as row 3 (2026-09-17)**. The surface is produced, and it is not empty: `--dump-compute-resource` returns `nz=3,628,800`, and a concurrent lane's retained log shows `[compute-image] code=0x20002fe800 binding=7 class=storage addr=0x2037960000` writing it. What is wrong with it is its **values**, not its existence — it holds exactly two, `0.0` (56.57%) and `0.5` (43.43%). |
| 5 | `0x204f9a0000` is the near-black image | dumped: the same foliage silhouettes as `0x2049a00000`, peak 255, **0.889%** of pixels above threshold 8 | that 0.889% measures **this surface**, not the presented frame, and is not comparable with the 0.933%/0.963% frame figures quoted elsewhere in this doc — see the threshold-spread caveat below |

~~The confirmation that makes edge 3→4 an observation rather than an inference~~ — **this
inference is withdrawn (2026-09-17).** It is true that **`0x2037960000` has
no `rtt-seed` in the capture**, while every other 4K surface in the frame does —
`0x200e230000`, `0x20121f0000`, `0x202b800000`, `0x2049a00000`, `0x204b9e0000`, `0x204f9a0000`,
`0x2068790000`. What does **not** follow is "a surface with no seed is one nothing in the frame
wrote": absence of an `rtt-seed` says the surface is not a renderer-owned render target, not that it
is unwritten. It is captured by another path and carries content — `nz=3,628,800` — and a compute
program writes it. Do not re-derive the missing-producer reading from the seed list.

~~**Read that absence the right way round.**~~ — **withdrawn with the rows above (2026-09-17).**
This paragraph read the missing seed as evidence that `0x2037960000`'s only producer was declined.
The surface is written and carries content, so the premise is gone. **The general caveat it carried
still stands and is the part to keep:** a capture omits *skipped* operations, so "operation X is
absent from the bundle, therefore X is not needed" is never sound on this title — verify replay
coverage first. Apply that to operations, not to this surface.

Step 5 also disposes of "the world does not draw". `0x204f9a0000` holds the scene geometry at
essentially zero luminance, which is the signature of the scene being combined with a **missing
full-screen term**, not of the scene failing to render.

Two claims that were made here earlier and are corrected:

- `0x2005713000` was described as "the final composite that writes the display buffer". The surface
  at issue, `0x2037960000`, is **not** a registered scanout — and note it is this program's **input**,
  not its write target (see the corrected row 3 above; `class=2` is a sampled texture). The registered scanouts are `0x200a160000`
  and `0x200c140000` (3840×2160, both via `RegisterBuffers2`); `0x2037960000` is a 4K intermediate
  the final draws consume. So the break is **upstream of the display path** — consistent with
  `guest_scanout` being correct for this title (40/40 samples), and with nothing in presentation
  needing to change.
- "All three scene-target-width kernels are blocked" — see the `## Ruled out` row. Clearing them
  (#3706 / #3709) left the composite unchanged at ~0.94% non-black with an identical bbox, which is
  what falsified the scene-width explanation and pointed at the edge above.

~~Root cause: **#3713**~~ — **this line was wrong and is superseded (2026-09-17).** #3713 was a real
blocker: wave64 barrier semantics in the CFG dispatcher (`rdna2_emit_cfg.cpp:7215-7225`), where the
barrier is not top level and there is a nested wave forward if. It has been **fixed**, both programs
execute on a live routed run (0 skips, 0 `compute-cfg-reject`), and **the frame is unchanged** at
0.933% non-black. So #3713 was necessary and is not the root cause of the black world. See
`## Ruled out` and the live measurements on #2790.

### The DS `st64` gap — necessary, and **not** sufficient (#3713)

`ds_write2st64_b32` (DS `0x0f`) and `ds_read2st64_b32` (DS `0x38`) were missing from the DS opcode
allowlist, so both rejected. `tools/shader_inspect` generic coverage over every dumped stage shader
in this scene reports `DS op=0xf` as the **only** unsupported instruction in `0x2005712000` (the
exposure reduction) and `0x2005713000` (step 3 above), 7 uses each, and `0x200581bb00` uses it 22
times plus 2 `st64` reads. Implementing both takes those programs from `unsupported=7 first=DS/0xf`
to `unsupported=0 first=none` (ALU 421→428, exactly +7).

**It does not make them run.** A valid in-stage census afterwards —
`262144 dispatch decisions over 32 program(s)`, 300 stage markers — still reports both programs
`executed=0 skipped=5170`, with the skip list unchanged at 11 and the remaining reject
`compute-cfg-reject reason=exact-wave-dispatcher-unsafe guest-barrier=1`. Two independent blockers
sat on the same programs; this closed the first. Anyone fixing #3713 needs this as well, which is
why it landed separately rather than waiting.

## Rung 2 — title screen and main menu (still current, still checked in)

A default launch reaches the whole 4K opening sequence, the auto-save notice screen, the title
screen and the main menu. Checked-in captures, all direct unmodified `tools/screenshot` frames from
a no-input arm at 3840×2160:

| Screen | Asset |
| --- | --- |
| SEGA logo | `assets/screenshots/sonic-frontiers-sega-logo.webp` |
| Cyber Space opening | `assets/screenshots/sonic-frontiers-opening-sequence.webp` |
| Sonic Team logo | `assets/screenshots/sonic-frontiers-sonic-team-logo.webp` |
| Middleware credits | `assets/screenshots/sonic-frontiers-middleware-credits.webp` |
| Auto-save notice | `assets/screenshots/sonic-frontiers-autosave-notice.webp` |
| **Title screen** | `assets/screenshots/sonic-frontiers-title-screen.webp` |
| **Main menu** | `assets/screenshots/sonic-frontiers-main-menu.webp` |

## What reaching rung 2 took: one unregistered NID

The title stalled after `raw/ui/ui_gamemodeinitialize.pac` for four investigation sessions, with the
symptom migrating from "the guest stopped submitting" to "prosper stopped publishing" to "the guest
composites nothing over an empty scene". The proximate cause was upstream of all three:

**`sceSaveDataTransferringMountPs4` (`RjMlsR8EXrw`, `libSceSaveData`) was not registered**, so it
reached `prosper_on_unimpl`'s `return 0` — which for this contract *is* `SCE_OK`. That is the FALSE
SUCCESS class (#2081). Frontiers zeroes a 32-byte mount-point result, calls this to look for a PS4
save to import (the main menu's own "Carry over from PlayStation®4" entry), is told the mount
succeeded, then formats `"<mountPoint>/gamedata"` out of the still-empty result and opens
**`/gamedata`** at filesystem root. That open fails `ENOENT`; the title retries once per frame,
forever, and `GameModeInitialize` never hands off to `GameModeTitle`.

Fixed by answering from local inventory: prosper has no PS4 save-data area and no local dump carries
one, so the honest answer is `SCE_SAVE_DATA_ERROR_NOT_FOUND` with the result untouched — the same
answer its already-registered sibling `sceSaveDataTransferringMount` (`WAzWTZm1H+I`) gives, whose
comment records the *identical* downstream signature on Dragon Quest VII (a `/GameSaveData245.dat`
open at filesystem root). Two titles, two sibling NIDs, one defect.

### The measured A/B

Two 60 s CPU-only `boot_trace` arms, same host, same session, binaries differing by exactly this
commit (`PROSPER_NO_COMPUTE=1 PROSPER_FILELOG=1 PROSPER_PROGRESS=5 PROSPER_PROGRESS_UNIMPL=1`):

| | before | after |
| --- | --- | --- |
| `/gamedata` open attempts | ~1,450 (every frame to the end of the arm) | **0** |
| dispatcher hits on `RjMlsR8EXrw` | 1,319 | **0** (registered) |
| distinct unimplemented NIDs | 4 | 3 (the `libSceJson2` trio, #1967) |
| last content opened | `/gamedata` (ENOENT, forever) | `ui_gamemodetitle_en.pac`, `bgm.awb` |
| `draws_cum` at t=60 s | 53,459 | **94,842** |

## Reproduction — title screen only (no input)

```bash
PROSPER_GUEST_ARGS=-force-gfx-direct PROSPER_RENDER=1 \
timeout --foreground -s TERM -k 5s 340s \
  ./build/screenshot <DUMP_ROOT>/PPSA03831-app0 \
  --seconds 20 --count 15 --timeout 320 --out ~/frontiers-work/shots \
  --manifest ~/frontiers-work/manifest.json
```

**Sample past 50 s.** The renderer publishes nothing for the first ~946 present callbacks and a
*successful* frame prints no log line, so a short arm reads as rung 0 (instrument trap 87). The
title screen lands around **t = 200 s** and the main menu around **t = 220 s** on this host.

For anything that does not need pixels, a CPU-only `boot_trace` arm with `PROSPER_NO_COMPUTE=1
PROSPER_FILELOG=1` reaches `ui_gamemodetitle_en.pac` in about 25 s and is the fast iteration loop —
the guest's file sequence is the progression oracle for this title.

**Save state changes the route.** The mounted `/savedata0` area is `PROSPER_SAVE0` — **not**
`PROSPER_SAVEDATA_DIR`, which controls only the save-data-*memory* store. Frontiers writes
`option/`, `arcade/` and `challenge/` there on first boot and reads them on every later boot, so a
run inherits whatever an earlier run left. Since #2734 that root is namespaced by title id, so it is
no longer shared with *other titles* — but it is still shared with every earlier run of Frontiers
itself, including a peer lane's. Pass `PROSPER_SAVE0=<private dir>` for a first-boot arm; both routes
reach the title screen (measured), but they are not the same route.

### The errno is `CONFIDENCE: MED`, and two other titles disagree with the guess — a lead, not a finding

Frontiers gates on the **sign** alone (`test eax,eax; js` at all five call sites), so `NOT_FOUND`
(`0x809F0008`) is sufficient for everything this title does and the rung-2 result does not rest on
it. But the corpus says something about the *precise* code that nobody should have to re-derive:

**Two independent titles have a dedicated arm for `0x809F000F` and none for `0x809F0008`.** Of the
five local titles that call `sceSaveDataTransferringMountPs4`, three const-compare the result —
PPSA03839 against `0x809F0003` (a retry loop), and **PPSA07809 and PPSA08804 against `0x809F000F`**.
PPSA08804's compare is inside its error arm *past* the branch, at `+0x4e41a32`. When this was
written that made it invisible to `nid_gate_scan`, which stopped at the first branch and bucketed the
site as a plain non-zero test; the scan now follows both arms and reports it as `const` (PR #2637),
so it no longer has to be taken on the hand-read. `--no-follow-arms` reproduces the older reading.

`0x809F000F` appears nowhere in prosper, and the PS5 3.20 library dump carries names and NIDs only —
no constants — so what it means is unresolved. Start from this rather than from
`0x809F0008` if a title ever turns out to need the exact code. (Review of PR #2208.)

## Known defects on the title screen

- The title-screen heading renders the string **"Try Again"** where the SONIC FRONTIERS logo
  belongs, in large blue type. The surrounding menu strings are correct and legible ("New Game",
  "Language", "Carry over from PlayStation®4", "Copyright", "User manual", "Extras"), and the
  version string `1.41` draws, so this is a wrong string/asset selection rather than a text-render
  failure.
- Shortly after the main menu a full-width panel with a blue header band slides over the title
  screen and stays. Its body renders almost no text — a handful of glyph marks and a diamond
  cursor — over a correct SurfRide background. No input was driven in either arm.

Both are filed as [#2206](https://github.com/mattias800/prosper/issues/2206).

## The Cyber Space stage's compute frontier (2026-08-21)

The route on [PR #2791](https://github.com/mattias800/prosper/pull/2791) reaches `GameModeStage` on
Cyber Space `w6d01`; the HUD composites and the world behind it is black. `#2790` measured the cause
as compute programs that never execute, and the census is the instrument:

```bash
PROSPER_GUEST_ARGS=-force-gfx-direct PROSPER_COMPUTE_TRANSLATE_ONLY=1 \
PROSPER_COMPUTE_PROGRAM_CENSUS=1 \
PROSPER_DBG_PROGRAM=0x2005714000,0x2005717e00,0x200571bd00 \
PROSPER_PAD_SCRIPT=@<route>/reach-gameplay.pad PROSPER_SAVE0=<private dir> \
  ./build/boot_trace <DUMP_ROOT>/PPSA03831-app0
```

**Guest program addresses are run-local — re-derive them from the `[compute-census]` per-program
lines of the run you are in, not from this document.** And **read the program count on the census
line first**: this route desynchronises when the host is busy, and an arm that stayed in the menus
reports `over 5 program(s)` at the same denominator as one that reached the stage reports
`over 30 program(s)`. Nothing else in the block distinguishes them. Check `uptime` first — on a
shared machine the load that breaks the route is not yours and is not visible from the arm. `PROSPER_DBG_PROGRAM` then narrows the
verbose recompiler stream to those addresses; `PROSPER_DBG=1` is ~1.5 GB here and desyncs the pad
script before it reaches the stage.

At `262144 dispatch decisions over 32 program(s)`, **14 programs are listed and every one is
`executed=0`** (the census prints per-program detail only for programs that skipped at least once,
#2745). Three of them dispatch at the display width — `240x135x1` groups of `16x1`, `16x2` and
`16x3`, i.e. 3840x135, 3840x270 and 3840x405 threads — and are the screen-space passes the world
depends on.

**All three reach the CFG dispatcher's body.** #2790's handoff named two levers,
`s_cbranch_execz` and `image_load_mip`; both were reject PCs printed by the *straight-line* emitter,
which these programs only reach after two earlier routes decline. The first decline is ordinary
route selection (`backward else`, `role=route-decline`); the second was a real defect in the Wave64
MUST dataflow, fixed by adding V_LSHL_ADD_U32 to `scalar_alu_source_words`' B32 list. With that in
place the `wave64-ambiguous-mask-read` decline does not occur anywhere in the run, all three programs
reach the CFG dispatcher's body, and all three stop at:

```text
[mimg-mip] program=0x2005714000 image_load_mip declined pc=33 shape=0 proven_zero_mip=0
           img_dim=5/1 samples=1 mips=12 mip_tail=0 compressed=0 array_in_gfx=0
           addr=0x2026900000 2048x2048x1 dataformat=1 ncomp=2 tile=27 dmask=0x3 unorm=0 glc=0
           layer_stride=0
```

`IMAGE_LOAD_MIP` where the *resource* declares `2D_ARRAY` with a **12-level mip chain** while the
*instruction* addresses it `dim:2D`, and the mip operand is not one of the recognised provably-zero
shapes. `rdna2_emit_alu.cpp` only ever specialises this op away after proving the mip is zero and
the resource is single-level; a 12-mip resource has no such proof, so it declines. Tracked as
[#2818](https://github.com/mattias800/prosper/issues/2818).

### `image_get_resinfo` on a 2D_ARRAY T# no longer declines (2026-08-29)

Separate from the three scene-width kernels above, one stage program (`0x200581bb00`, `1x1x6` groups
of `256x1`) declined at **pc=31** on `image_get_resinfo` with `dim=5` (2D_ARRAY), `dmask=0x3`. The
SPIR-V lowering had already been widened for the arrayed form by #325 — `image_get_resinfo` branches
on `tex_is_arrayed(binding)`, asks for the ivec3 query and reports its third component as the layer
count, which is exactly what GET_RESINFO's third result means for a 2D_ARRAY T#. What still declined
were the two *gates* in front of it: `emit_alu`'s dim dispatch and the coverage predicate — the same
lag #2265 records for the atomic coverage predicate.

Measured on the route, `boot_trace` + `PROSPER_COMPUTE_TRANSLATE_ONLY=1`, compared at the same census
denominator (1,048,576 dispatch decisions over 32 programs):

| | reject site | opcode |
| --- | --- | --- |
| before | pc=**31** | `fmt=14 op=0xe` — `image_get_resinfo` dim=5 |
| after | pc=**130** | `fmt=4 op=0x5` — `s_cbranch_scc1` |

`op=0xe dim=5` goes from one occurrence to **none** anywhere in the run, and the program advances 99
instructions to an unrelated gap.

**No program leaves the skip list and no image change is claimed** — 14 listed before and after. This
closes one gap on one program's path; that program is still blocked further along, and the three
scene-width kernels above are untouched by it.

CUBE (`dim=3`) is deliberately still declined — two other stage programs issue it (`0xf0380118`,
`dmask=0x1`), and admitting it would need the stacked-face lowering (#273) to promise what
GET_RESINFO's third result means for a cube, which this did not establish.

### `image_load_mip` is the FIRST blocker of at least two, not the only one (2026-08-21)

**This section used to say "All three now block on exactly one instruction", and #2818's summary
still says `IMAGE_LOAD_MIP` is "the single remaining blocker for all three". That is falsified.**
Behind the MIMG decline, all three programs stop again on **`s_getpc_b64`**.

The A/B is one variable in one binary: a **measurement-only** build (never merged, and it must never
be) that accepts the declining `IMAGE_LOAD_MIP` as an ordinary LOD-0 `OpImageFetch`, discarding the
guest's mip operand. That result is knowingly WRONG whenever the guest asks for a level other than
zero — it exists only to answer "is anything behind this reject", and it is the cheapest instrument
that can answer it, because the recompiler aborts at its first fatal site and therefore reports
exactly one.

| program | reject on master | reject with `IMAGE_LOAD_MIP` accepted |
| --- | --- | --- |
| `0x2005714000` | `pc=33 words=f0040308 fmt=14 op=0x1` (`image_load_mip`) | `pc=517 words=be801f00 fmt=1 op=0x1f` (`s_getpc_b64`) |
| `0x2005717e00` | `pc=81 words=f0040308 fmt=14 op=0x1` | `pc=527 words=be801f00 fmt=1 op=0x1f` |
| `0x200571bd00` | `pc=81 words=f0040308 fmt=14 op=0x1` | `pc=527 words=be801f00 fmt=1 op=0x1f` |

**The census does not move**: 13 programs listed and every one `executed=0`, at
`65536 dispatch decisions over 30 program(s)`, in both arms, with the three scene-width programs'
skip counts unchanged (39 / 40 / 335 against 39 / 40 / 317). So this is the fourth measured instance
of "a decline was cleared and nothing about the frame or the census changed", and the first where
the reason is visibly that another decline was waiting one route further in.

`s_getpc_b64` is rejected by `rdna2_emit_alu.cpp:1062` unless the PC-relative embedded-table
pre-pass (`detect_pcrel_tables`, `rdna2_cfg_support.hpp`) folded a table load from this shader — the
same family as R-Type Delta's #2783. **That half is now fixed** ([#2859](https://github.com/mattias800/prosper/issues/2859)):
the pre-pass recognised an untyped (`MUBUF`) and a scalar (`SMEM`) consumer but not a **typed**
one, and Frontiers' consumer is `tbuffer_load_format_x v10, v10, s[0:3], 0 offen` at BUF_FMT 22
(`32_FLOAT`) — a one-component 32-bit typed format, which performs no conversion at all, so the
existing constant-lookup fold was already exactly right for its *values*.

The format was only half the proof, and the other half is the more interesting one because it is the
one that would have been silently wrong. A FORMAT load also applies the descriptor's **DST_SEL**
channel routing, which a raw `buffer_load_dword*` ignores — and Frontiers' own table descriptor
carries word3 `0x10005004`, i.e. `DST_SEL = (X, 0, 0, 0)`. Its actual load writes only X and X is
identity, so the live case is unaffected; a four-component typed fetch through that same descriptor
would not have been. The typed fold therefore requires identity routing for the channels the opcode
writes, as well as a conversion-free format. (Whether a typed fetch really does honour DST_SEL is
`CONFIDENCE: MED` and prosper says it two different ways — see #2869 — but the obligation is
fail-closed under either reading, so the guard is right regardless.)

The declining `[mimg-mip]` line's sample above prints `dataformat=1 ncomp=2`: that `1` is prosper's
own `DataFormat` ordinal (`Float32`), **not** the guest `IMG_FMT 64` named in the paragraph below it.
The two numberings collide constantly and the field is labelled to keep them apart.

### The blocker list for these three programs is exactly two, and one of them is now closed

`tools/shader_inspect` on the `PROSPER_SHADER_DUMP` bytes answers "how many blockers" directly, and
nobody had pointed it at these programs. Its generic-coverage enumeration lists every instruction
the per-instruction emitter refuses:

```text
$ shader_inspect exec_cs_2005714000.bin
generic-coverage total=437 alu=420 exp=0 table=3 unsupported=14 first=MIMG/0x1
generic-unsupported pc=0033 fmt=MIMG op=0x1        <- image_load_mip (#2818)
generic-unsupported pc=0344 fmt=SOPP op=0x8        <- s_cbranch_execz, lowered by the CFG dispatcher
   ... eleven more SOPP branches ...
generic-unsupported pc=0517 fmt=SOP1 op=0x1f       <- s_getpc_b64 (#2859)
generic-unsupported pc=0536 fmt=SOP1 op=0x1f
```

All three programs give the same two non-branch families and nothing else. **Read that enumeration
before costing out any single reject** — it is a static per-instruction pass, so it over-reports
(the `SOPP` branches are fine, and it does not run `detect_pcrel_tables`, so it still lists a
`s_getpc_b64` whose table the real pipeline folds), but it bounds the problem from above, which one
terminal reject line can never do.

And the pair is now measured to be the *whole* list. With #2859's fold in place **and** the same
measurement-only LOD-0 build, in a routed `boot_trace` arm at
`65536 dispatch decisions over 30 program(s)`, all three programs **disappear from the census skip
list entirely** — 13 listed before, 10 after, and the three that left are exactly
`0x2005714000` / `0x2005717e00` / `0x200571bd00`. The census lists only programs that skipped at
least once, so leaving it means they recompiled and executed.

So `IMAGE_LOAD_MIP` really is the last blocker for these three now — which is what #2818 claimed
before it was true, and for a different reason.

**How to rebuild the measurement arm** (it is deliberately not in the tree — it renders wrong
content whenever the guest asks for a level other than zero, and a screenshot from it would be
believed): in `rdna2_emit_alu.cpp`, immediately before the `is_zero_mip_load && (...)` decline,
accept the instruction when an env switch is set and `res->sample_count == 1 &&
!res->compression_enabled`. Execution then falls through to the ordinary `image_fetch_2d` at LOD 0.
Run it only under `PROSPER_COMPUTE_TRANSLATE_ONLY=1`, where nothing is submitted.

**The generalisable rule, and it cost this lane its first two hours: a terminal reject line is a
lower bound of one.** It names the site the recompiler stopped at, which is the first fatal one on
whatever route it took — never how many more are behind it. Before costing out a fix for a named
blocker, spend one arm proving there is nothing behind it.

### Where the guest's mip levels actually are

The `[mimg-mip]` line now carries the resource's identity, and with `PROSPER_TDUMP=1` the picture is
unambiguous. The declining resource is **2048x2048, `IMG_FMT 64` (32_32_FLOAT -> RG32F),
`type=13` (2D_ARRAY) with `depth=1`, `tile_mode=27` (SW_64KB_R_X), `BASE_LEVEL=0`, `LAST_LEVEL=11`,
`MAX_MIP=11`** — a complete 12-level pyramid of a 2048x2048 two-channel float surface, which is
exactly 12 levels for a 2048-wide chain.

And the guest binds **thirteen** descriptors to one such allocation:

```text
[tdump] t=2025e500 c4000000 01ffc1ff d1b0022c 00000000 007000b0 ... mips=0..0  max_mip=11 depth=1
[tdump] t=2025e500 c4000000 01ffc1ff d1b1122c 00000000 007000b0 ... mips=1..1  max_mip=11 depth=1
        ... one per level ...
[tdump] t=2025e500 c4000000 01ffc1ff d1bbb22c 00000000 007000b0 ... mips=11..11 max_mip=11 depth=1
[tdump] t=2025e500 c4000000 01ffc1ff d1bb022c 00000000 007000b0 ... mips=0..11 max_mip=11 depth=1
```

Twelve **single-level** views, one per level, plus one **whole-chain** view. That is a pyramid the
guest builds itself: each level is written through its own single-level descriptor and the finished
pyramid is read back through the chain descriptor at a runtime LOD.

**So the guest's mip levels are ordinary guest memory**, at the byte offsets
`tiled_mip_level_layout` already computes — and prosper's existing single-level path places each of
them correctly *today*, one descriptor at a time (`image_base_level_view` applies `BASE_LEVEL`'s
`mip_offset`, and SW_64KB_R_X is one of the tile modes it supports, tail included). What prosper
cannot do is view them together. That matters for whoever takes #2818, because it says the faithful
implementation **uploads real guest bytes** rather than synthesizing levels, and the machinery to
locate each one is already written and already exercised by the guest's own twelve descriptors.

**What the renderer can and cannot do with mips today**, because getting this wrong sends the next
investigation to the wrong file:

* The **graphics** path does build chains, gated to plain-2D (`img_dim == 1`), depth-1, non-storage,
  non-RTT, RGBA8 sampled textures declaring `declared_mip_levels > 1`
  (`tests/fixtures/render_runner.h:6044-6055` — that file is the live offscreen Vulkan backend,
  included by `frontends/shared/live/live_renderer.cpp:39`). `tests/gpu/test_texture_mip_render.cpp`
  is a registered ctest asserting a declared 3-level chain samples level 2.
* The **compute** path did not: its single `VkImageCreateInfo` for guest images set
  `ici.mipLevels = 1` unconditionally. **Fixed by #3048** — see the next section; the sentence is
  kept because everything else in this bullet list is still current.
* **And the graphics chain is GENERATED, not uploaded.** Staging carries level 0 only; levels
  1..N-1 come from a linear-filtered `vkCmdBlitImage` cascade at upload time
  (`render_runner.h:6257-6259`, `:7245`).

Frontiers' resource misses that gate on two counts at once — it is `img_dim=5` (2D_ARRAY) and it is
a compute binding. But the third bullet is the one that matters most for whoever takes #2818:
widening the gate would produce levels **synthesized by downsampling level 0**, not the guest's own
mip data. That would render, and it would be wrong, in the exact way the "no plausible constants"
rule exists to prevent.

**The census did not move when the MUST defect was fixed** — 14 programs, all `executed=0`, before
and after at the same denominator — and neither did the composite. Both were measured, not assumed.

### Compute images now carry the declared chain, and the LOD operand is emitted (#3048)

Both halves of #3048 landed together, because neither works alone: emitting a `Lod` against a
one-level image fetches a level that does not exist, and materializing levels nobody addresses
changes nothing.

* **One derivation, two consumers.** `src/gpu/resources/mip_chain_plan.{hpp,cpp}` answers "how many
  levels does this resource's compute image have, and where does each level's guest data live".
  `live_compute`'s image creation and the recompiler's MIMG lowering both call
  `shader_resource_compute_mip_chain_levels`, so they cannot disagree — the drift that #2265
  recorded (three copies of one predicate) is what this shape exists to prevent.
* **Real guest bytes, not a generated cascade.** Each level is detiled from the guest's own
  `tiled_mip_level_layout` offset, tail levels included, straight into the staging buffer. The
  graphics path's blit cascade is deliberately not reused here: this section's own analysis is why.
* **The provenance the placement needs is now carried.** `ShaderResource` gained the allocation's
  level-zero element extent, its bytes-per-block, its effective `MAX_MIP` and the view's
  `BASE_LEVEL` (`mip_chain_*`), because `gpu_addr`/`width`/`height` have already been shifted onto
  the selected level and nothing downstream could recover the rest. Captures serialize them at
  format v57; a pre-v57 file reads as "not modelled" and fails closed to one level.
  **`gpu_replay` gets the chain too, from capsules taken since #3202** — and needed no new format
  version to do it. A tiled chain stores level zero *last*, so the rest of the allocation lies
  below the address the descriptor names; the capture writer now extends that resource's captured
  range down to the allocation base, and the resource's already-serialized blob offset is then the
  count of owned bytes preceding `gpu_addr`. Replay publishes it as
  `ShaderResource::host_data_prefix_bytes`, and the one derivation both consumers read accepts a
  host-backed resource **only** when its span covers the whole allocation. A capsule taken before
  that change does not, so it still replays with a single-level image and still refuses
  `IMAGE_LOAD_MIP` — visibly, which is the required behaviour: a capture that cannot express the
  chain must decline rather than fetch levels it does not own. Re-grab the frame rather than
  re-reading an old bundle.
* **Reject-by-default.** Linear chains, a selected level packed in the tail, layered or volume
  views, DCC, block-compressed and converting formats, a shifted `BASE_LEVEL`, and a `host_data`
  backing that does not cover the whole allocation all keep the historical single-level image.
  (That last term was an outright refusal of every `host_data` resource until #3202; it is now a
  coverage test, and everything that owns only the selected level — a `--override-resource`
  replacement, a compute-internal snapshot, a synthetic fixture, a pre-#3202 capsule — still fails
  it.) A binding whose shape cannot carry the chain
  (imported/renderer-owned surfaces above all) is declined **fail-visibly** rather than silently
  built with fewer levels than its compiled module addresses. **That decline is wider than it
  needs to be** — it does not depend on the module actually issuing `IMAGE_LOAD_MIP`, because the
  backend cannot see which ops a compiled module contains, so a sampling-only use of such a
  resource on an RTT-aliased binding would be dropped for nothing. It reports as
  `[compute-mip-chain] declined …` on a geometric schedule (`skip_image` alone warns once per
  address for the whole process while the dispatch is dropped every frame, which reads as a
  one-off when it is not).
* **The LOD is clamped** to the materialized level count. Half of that is certain and half is
  inference, and the code says so at the site (`CONFIDENCE: MED`): an out-of-range `Lod` operand is
  UNDEFINED in SPIR-V, so *some* clamp is mandatory whatever the hardware does — but *saturating to
  the last level* is read from doc 70648's BASE_LEVEL/LAST_LEVEL fields, whose MIMG section does not
  spell out the out-of-range behaviour, and no capture here exercises one. Returning zeros is the
  other candidate.

**Not yet measured on this title.** The change is covered by a registered execution test — a real
tiled nine-level guest chain, dispatched through the production compute backend, asserting the
result is *level one's own texels* — but no routed arm has been run since, so nothing here claims
the Cyber Space world renders. Two things are worth measuring next, in this order: whether the three
scene-width programs now leave the census skip list on a **default** build (they did on the
measurement-only LOD-0 build, which is a weaker statement), and only then the composite's non-black
percentage and bounding box. The `## Ruled out` row above — "fixing a recompiler decline that
unblocks these programs will change the frame" — is **not established**, and has now failed four
times; do not assume the fifth.

## Ruled out

One line per falsified hypothesis with the evidence that killed it. Read this before forming a new
one. Twelve rows were established on #1968 / #2023 and are copied here so they survive those issues
being closed; the rest are this document's own. **Do not restate the row count in this paragraph** —
a stated total is stale as soon as the next lane appends, and every lane that adds a row would have
to remember to update it. The last one did not (review of #2820).

- **"The saturated band and the black world come from skipped compute programs or the post-process
  chain (#2790)."** False (2026-12-27). Replaying the scene submit alone gave the correct picture;
  replaying the depth-clear submit before it made it black. The cause is the clear value, above.
- **Private completion writes for SDK < 13 make this title die at start ([#2223](https://github.com/mattias800/prosper/issues/2223))** —
  not with the contract as it is now ([#2220](https://github.com/mattias800/prosper/issues/2220)). The
  earlier version died in 3 of 12 starts against 0 of 12. On 2026-12-23, one binary with the rule
  switched: 0 of 12 starts with it, 0 of 9 without. One 800 s run of each arm reached Cyber Space, with
  the same 22 refused programs and the same missing world. Twelve clean starts do not exclude a rare
  fault. The table is in `ARCRUNNER_STATUS.md`, section 2026-12-23.
- **Switching Stage 2 deferred waits ON alone repairs the current missing-world state** —
  falsified by the 2026-10-04 single OFF→ON pair: 1600 s per arm, same shipping `525cb71c0`
  normal app, visible native Wayland/full cadence. Eight native 3840×2160 images were manually
  inspected: both flip-2000 menus show readable New Game, and flip-4000/4600/5200 HUD clocks
  advance 00:29→00:59→01:29 with rings 000/999, five stars and boost. Both still lack recognizable
  Sonic or terrain: black upper field, tan lower gradient and sparse glowing line fragments;
  world qualification remains **HOLD**. All exits were 0 and owned cleanup was empty.
  Capture-free stationary OFF/ON rates **1.618456 / 1.601637**, and moving-common rates
  **1.509879 / 1.533889 guest flips/s**, are diagnostic only. Stationary-bound host I/O `some`
  context was **1.29% / 2.38%**, including capture/excluded periods, with no named build/compiler
  samples. Equal guest state, causality, an async-only regression and a performance benefit are
  unestablished; freshly rendered FPS is **NO_DATA** without complete producer/delivery lineage.
  Stage 2 remains **default OFF**; three-pair replication and the original 14 current visible
  guards remain incomplete. [Current qualification evidence](https://github.com/mattias800/prosper/issues/3948#issuecomment-5977560549).

- **"In retained D14, binding 6 is pink, or the normalized colour fetch contradicts the
  retained attribute specifications and stored programs."** False within the retained capture
  (2026-10-03, [#3948](https://github.com/mattias800/prosper/issues/3948)). In submit 184554,
  draw 14, VS binding 7 holds `0xff643eef` at all four vertices: RGBA `(239, 62, 100, 255)`;
  binding 6 holds `0xff000000`, with zero additive RGB. Their record offsets are respectively
  12 and 16 bytes at stride 36. The requested offsets, UNORM8x4 format and identity swizzle
  agree with the retained specifications and stored VS/FS: binding 7 supplies the colour
  multiplier, while binding 6 supplies zero additive RGB. No fetch-decoding mismatch is
  demonstrated in these normalized inputs/programs. This does **not** establish the original
  SGPR descriptor-read values, that the retained raw code produced the stored program, the
  uploaded GPU byte version, or that D14 wrote the pictured rings: the screenshot join remains
  `unknown_source`. No corresponding same-state ON input is retained, so the OFF/ON cause
  remains unknown; this is not a rendering, performance or default-setting acceptance.
- **"Every flip goes through the GPU-present CPU fallback because of the 4K scanout's format, its
  HDR/buffer attributes, or a flip-source mismatch."** False (#3915). The renderer's decline reason,
  now named, was `no-render-target` on every flip: the renderer holds no target at either display
  buffer, because program `0x20002fe800` writes both (`0x200a160000`, `0x200c140000`) as tile-27
  RGBA8_UINT **compute storage images**, not as colour targets (`PROSPER_GUEST_WRITE_WATCH` names
  `compute-writeback(image-guest-bytes)` as their only writer). The fix mirrors that dispatch's own
  result into a GPU image and presents it (`frontends/shared/present/compute_scanout.hpp`);
  `PROSPER_COMPUTE_SCANOUT_VERIFY=1` compared 91 sampled flips across menus and gameplay against the
  CPU fallback's frame and all were byte-identical.
- **"The menus' two dropped draws per flip sample a depth layer that was rendered at another shape,
  invalidated, or written by a pass that does not register it."** False (#3893). Every refusal of
  the `0x2048a00000` 1024x1024x4 Float32 array now prints every retained DS identity at that base
  (any extent or format, plus rebased planes inside the 4 x 4 MiB span): there is exactly **one**,
  slice 0, D32, and nothing else for the whole title/menu phase. `PROSPER_DS_SLICE_CENSUS=1` agrees
  (slice 0 only, every pass claims a valid depth write; the instrument keys by slice, so it could
  have shown others). Cascades 1-3 are simply never attached by any DS pass, and their guest bytes
  read all-zero on every sample over 90 s. The fix reads never-named layers from guest memory
  instead of dropping the draw; the draw is a 3840x2160 pass (`color0=0x2017f20000`) binding the
  array ~43 times, and no visible change was found in the menu frames.
- **"#3731 leaves Sonic untouched because its compute target has no device image."** False:
  `render_draw_pass_rgba` creates a persistent target when the HUD blend pass renders to that base,
  so later publications encounter an existing image. The stale-image restoration defect therefore
  affects Sonic too. The owner confirms the world is visible with the fix, with shader failures
  still present; the earlier uncontrolled non-black percentages are not a comparable measurement
  ([#3731](https://github.com/mattias800/prosper/pull/3731)).
- **"The ~2 draws per flip dropped on the title and menus (#3893) come from one of the volume-authority
  sites #3889 instrumented."** False: with per-site drop reasons (#3891 phase 3), 6,864 of 6,864
  drops on the `reach-gameplay.pad` route are `render-array-reject/depth-unavailable` — a Float32
  depth array at `0x2048a00000` whose retained layers are "missing or invalid"
  (`read_persistent_ds_depth_array`), exactly 2.00 per flip until gameplay starts. The 64
  `[render-array-reject]` lines that say so print in the first seconds and are then suppressed,
  which is why a run tail never showed them ([#3893](https://github.com/mattias800/prosper/issues/3893)).
- **"The menu and title screens are slow because of the depth-stage texture-reference cost"
  (73-117 us/ref in the pre-#3882 census).** Gone: re-measured at 0.8-1.0 us/ref after #3882. The
  menu cost was ONE 3840x2160 RGBA16F texture (`0x20121f0000`), an identity-only dim-5 RTT shell that
  renderer authority kept out of the decode cache, so it was re-decoded on every submit (~2.4 ms, ~250
  refs per 5 s). Now retained behind exact validation, and the menu runs at the guest's 30 flips/s cap
  (#3873; `RENDERER_ARCHITECTURE_GAPS_2026_09_25.md` § Ruled out).

| Hypothesis | Verdict and evidence |
| --- | --- |
| The dropped first writer of the HDR buffer (`draw[0]` of submit 138828) is held by a missing opcode, or by the `s_cbranch_vccz` its static scan reports | **Both false.** The inspect header's `first-reject pc=175 fmt=4 op=0x6` is the conservative static scan; in a **fragment** shell a VCC forward-if is not rejected at all (it lowers through `fragment_wave_any`), only the compute shell rejects it. The live terminal reason, reproduced on current main, is `mode=unresolved-operand pc=328 words=8ac47e54` = `s_andn2_b64 s[68:69], s[84:85], EXEC`, and the opcode **is** implemented — what fails is operand resolution. `[graphics-cfg] ... cf_rejected=0` shows the graphics **dispatcher** was not the path taken, so the emission had no scalar-word MUST filter (`rdna2_emit_cfg.cpp:3995-4005`) — which is the operative fact. **It did NOT fall to the straight-line emitter**, and an earlier revision of this row said so wrongly: in the code that name means the `Fs.empty() && Ls.empty()` path (`rdna2_emit_cfg.cpp:7323-7327`), and the `no_placeholders=0` quoted alongside it rules that out, because none of the five sites that clear `scalar_presence_has_no_placeholders` lies on it. `cf_rejected=0` with an `s_cbranch_execnz` in the stream in fact proves the backedge WAS claimed, so the divergent-loop emitter was running. See `RECOMPILER_REMAINING.md` § Ruled out for why widening the compute gate is **not justified by current evidence** — which is not the same as its being demonstrated harmful; the reaching definitions of `s[84:85]` have not been traced yet and they decide it. #2790. |
| `0x2017620000` is a hierarchical luminance reduction whose initial write is the dropped `draw[0]`, so the exposure is computed from stale data | **Falsified — the chain does not exist.** It was inferred from shared addresses and shrinking scissors. Reading what each stage actually fetches: draws 21/23/25 write `0x2017620000` from `0x20171a0000`, a *different* source, and never consume draw 0's output; the reduction is a ping-pong seeded from the HDR at draw 19. The real dependency is one step earlier and more direct — `draw[0]` writes `0x2017620000`, and `draw[1]` fetches it (`PS TEX b=42`, fetch pc=0x15) to write `0x200e230000`, the 4K HDR whose band is the defect. Shared guest addresses and shrinking scissors do not establish a reduction chain; read the bindings. #2790. |
| #3713 (wave64 barrier semantics blocking `0x2005713000`) is the root cause of the black world | **Falsified by fixing it.** The proof was implemented and both `0x2005712000` and `0x2005713000` execute on a **live routed run** with the real renderer — 0 `[compute] skip`, 0 `[compute-cfg-reject]`, 0 device losses — while the frame stays a HUD over black. The verdict rests on those counters against an unchanged picture, **not** on a percentage: the non-black figures quoted across this investigation (0.889%, 0.933%, 0.963%, 0.970%) come from different luminance thresholds and capture paths and are not comparable to each other. Every one of them reads as unchanged. The census skip list went 11 → 9. #3713 is necessary and not sufficient, exactly as the DS `st64` gap was. Do not re-derive it as the cause. #3713 / #3717. |
| The 2048² pyramid at `0x2026900000` is empty because prosper drops `0x2005713000`'s stores (skipped dispatch, lost writeback, or a bad storage view) | **Falsified on the retained bundle, offline.** Prime the destination and re-run the dispatch — `--override-compute-resource 1:4` with 32 MiB of `0x7e`, then `--dump-post-compute-resource 1:4` — and it reports `changed=yes` with 599,040 dwords overwritten, every one to `0x00000000`. The stores execute and land. Positive control on the same path: forcing the **source** to a uniform `1.0f` returns `1.0f` over 2,396,160 dwords, and `0.5f` returns `0.5f` over the region the 1.0f arm wrote, texel for texel (the 0x7e arm's 599,040 dwords is a smaller, strict subset — the shader reads back its own earlier levels, so priming the destination perturbs its input). prosper's load → reduce → store path for this dispatch works; the dispatch is a faithful consumer. #2790. |
| `0x2037960000` is a surface nothing produced (inferred from it having no `rtt-seed`) | **Falsified.** No `rtt-seed` means it is not a renderer-owned render target, not that it is unwritten. It is captured (`captured == footprint`) and carries `nz=3,628,800`, and a concurrent lane's retained log shows `[compute-image] code=0x20002fe800 binding=7 class=storage addr=0x2037960000`. The defect is its **values**, not its absence: over 8,355,840 texels it holds exactly two, `0.0` (56.57%) and `0.5` (43.43%), and a reduction over 56% zeros is what makes every pyramid level zero. The next thing to instrument is `0x20002fe800`. #2790. |
| `[seed-skip-verify]` lines in retained Sonic logs describe a shipped mechanism | **TRUE — and this row previously said the opposite, which was wrong twice over.** `git log -S` settles it: `81a319220` (2026-07-21) added the diagnostic and it shipped on `main` with three emit sites until `389c62dcd` (#3475, 2026-09-08) removed them and flipped `tests/gpu/execute/test_storage_seed_proof_reuse.py:20` from collecting those proofs to forbidding them. So logs from that ~7-week window — which is exactly when `SONIC_FRONTIERS_STATUS.md:878`, `GOLLUM_STATUS.md:16` and `SYBERIA_STATUS.md:23` recorded it — are trustworthy; the mechanism is simply **gone from current `main`** and cannot be re-observed. The two errors worth not repeating: a `git grep` filtered to `*.cpp`/`*.hpp` missed the Python test, and grepping the CURRENT tree was used to conclude a thing had NEVER existed, which no grep of a working tree can establish — that is a `git log -S` question. #2790. |
| The dropped 960x540 draw to `0x20171a0000` is the missing full-screen term | **Not supported by the one experiment that can see it.** Its fragment shader declines on a dynamic `image_load_mip` gated `b.is_compute`; widening that gate behind a throwaway diagnostic made the draw recompile (`[mimg-mip]` declines 1 → 0) and the frame moved **0.933% → 0.929%**, i.e. not at all. Caveat that keeps this OPEN rather than falsified: the diagnostic samples level 0 where the guest asks for level N, so the draw's output is wrong by construction — read the consumer's `nz=` before concluding. **A consumer reading was taken on 2026-09-21 and the conclusion drawn from it is WITHDRAWN (same day).** The observation stands: the surface has exactly one consumer in the submit — `draw[70]`, a 1920x1080 three-vertex pass, binding `PS TEX b=38` — printed as `temporal-RTT-seed` with `captured=4718592 nz=0`. What was inferred from it does not: that the pass reads its own previous output, that it is a history buffer, and that a single-frame arm therefore cannot fill it. **Neither field supports any of that.** `gpu_replay.cpp:578` computes `temporal-RTT-seed` as a pure ADDRESS-MEMBERSHIP test — `any_of(seeds, seed.guest_addr == r.gpu_addr)` — so it says the resource's guest address matches a recorded RTT seed and nothing whatever about previous-frame consumption by the guest; the word "temporal" names the replay's seeding mechanism, not the title's algorithm. And `nz` at `gpu_replay.cpp:555-558` counts non-zero bytes of `r.host_data`, the CAPTURED payload on that table entry — not the image the runtime consumer selects at execution, which a same-frame producer may supersede. This was a game-algorithm claim inferred from a replay-plumbing flag. **To establish the dependency, use command order, resource and subresource identity, and version selection at the consumer** — determine what the producer writes, whether the consumer should observe that same-frame write or an earlier version, what replay actually supplies there, and whether a live producer would supersede the seed. Only if genuine history is demonstrated does a consecutive-frame arm follow. Note also that the 0.933% → 0.929% evidence above predates the world rendering at all; re-measure against a current head before quoting it. #2790. |
| Removing the `b.is_compute` gate on the dynamic-mip lowering is the fix | **No — and it would be the bad kind of fix.** `upload_guest_mip_chain_levels` and the whole materialisation path live in `frontends/shared/live/live_compute.cpp`; the graphics path's `renderer_mip_chain_layout` assembles chains from **renderer-owned render targets**, opt-in per address via a selector, and has no guest-memory chain upload. Dropping the gate lets a fragment stage sample levels nothing uploaded — silent wrong pixels in place of a visible reject. The work is the materialisation, not the gate. #2790. |
| The present/composition path is why the stage shows a HUD over black | **Falsified as THE cause, and that is the whole claim.** 40/40 published frames in the stage window are `guest_scanout`, which `guest_scanout_present.hpp:8-17` documents as the correct source for this title — its final composite is not a draw — and an upstream break fully accounts for the picture. (That break was described here as “the consumed 4K surface `0x2037960000` is never produced”; **corrected 2026-09-17** — it is produced, by compute `0x20002fe800`, and carries content. The break is that it holds only two values, `0.0` and `0.5`. The row's verdict is unaffected: the break is still upstream of presentation.) What this row does **not** assert is that presentation is defect-free; it asserts that nothing in presentation needs to change for the world to appear, so do not replace the guest-scanout route to display an intermediate target. #2790. |
| `0x2005713000` writes the display buffer, so forcing its target on screen would show the world | **Falsified, twice over — and note the premise is wrong a third way (2026-09-17): `0x2037960000` is this program's INPUT, not its write target** (`class=2`, a sampled texture; see the corrected row 3 above). It is not a registered scanout — the registered scanouts are `0x200a160000` and `0x200c140000`, both via `RegisterBuffers2` (`[videoout] scanout buffer[N]`, ungated). `0x2037960000` is a 4K intermediate that `draw[186]`/`draw[188]` read. The program is still the right root cause; the "final composite that writes the display buffer" wording was too strong and is retracted. #2790 / #3713. |
| `0x2037960000` is absent from the capture, so the pass that would write it is unnecessary | **Still not a safe inference — but the verdict below is withdrawn (2026-09-17).** This row used to read "Backwards: the missing `rtt-seed` is evidence that the surface's only producer was declined". That conclusion is dead: the surface IS produced (compute `0x20002fe800`, storage binding 7) and carries `nz=3,628,800`, so a missing `rtt-seed` means only that it is not a renderer-owned render target. What survives, and is the reason to keep the row, is the general caution it was built on: **a capture omits *skipped* operations, so "absent from the bundle" never establishes "not needed"** — apply that to operations, not to this surface. #2790. |
| The DS `st64` recompiler gap is what keeps `0x2005712000` / `0x2005713000` from executing | **Falsified as sufficient; confirmed as necessary.** Implementing `ds_write2st64_b32` (0x0f) and `ds_read2st64_b32` (0x38) takes both programs from `unsupported=7 first=DS/0xf` to `unsupported=0 first=none` (ALU 421→428, exactly +7), and a valid in-stage census afterwards (`262144 dispatch decisions over 32 program(s)`, 300 stage markers) still reports them `executed=0 skipped=5170`, skip list unchanged at 11, remaining reject `exact-wave-dispatcher-unsafe guest-barrier=1`. Two independent blockers on the same programs. #3713. |
| An unsupported opcode reported by a static coverage tool is the reason a program is skipped at runtime | **Not by itself, and this title is the counter-example.** Static coverage answers "does the recompiler emit every instruction"; the live skip decision also runs a CFG/dispatcher admission test that static coverage never reaches. Both programs above read `unsupported=0` and are still declined. Quote the live `[compute] skip` / `[compute-cfg-reject]` line, not the static tool, when naming why a dispatch did not run. #3713. |
| Enabling the initial #3439 GPU-retile implementation establishes a GPU writeback comparison | **Falsified on `8e02a1963c68`.** The same-binary control recorded 33 selected `e3c2229a45c7807c` binding-9 CPU writebacks; the enabled arm recorded 31, all still `gpu-retile=0`, with no poison-verification rows. The positive-use assertion rejected the treatment, so these runs establish no speedup. Unit coverage had used plain 2D descriptors only; added one-layer array cases fail 240 path-use assertions before the admission correction while retaining exact output bytes. Require actual GPU use alongside byte equivalence. #3407 / #3439. |
| Still-owned matching detile inputs or varying input shape explain the zero-reuse window observed after #3437 | **Falsified for the diagnostic run on `5cdd7ecb`.** All 175 F8-window uploads use the same device, 12,582,992-byte size and storage-buffer usage. Every acquisition reports zero matching idle/live blocks; every completed input is explicitly discarded for budget. The cache retains 268,423,456 requested bytes against its 268,435,456-byte limit, leaving only 12,000 bytes free. All 39,701 pool events reconcile with independently reconstructed idle/live ownership. Logging under the mutex makes this a structural witness, not a timing comparison or retroactive proof for the earlier uninstrumented arms. #3407. |
| The packed GPU conversion in #3437 or mapped detile inputs in #3434 first introduced the black title-menu background | **Falsified as first introduction.** Retained user F9 `frame_grab_PPSA03831_20260907-153044-350`, written at guest present 1285 on source `0927f6d3a8a8` (tree-identical to pre-#3434 main `92f0e7368e48`) with `PROSPER_NO_GPU_DETILE=1`, already shows black behind the menu and incorrect TIME UP artwork. New #3437 compositor screenshots after route f1700/f1940 show the same visible failure class at different selections. The earlier run was excluded from the cutscene comparison for capturing a menu; that does not invalidate this menu evidence. This establishes prior occurrence, not unchanged frequency or a shared root cause. #2206 remains open. |
| The mapped GPU detile input reuse in #3434 introduced the alternating opening-cutscene corruption | **Falsified as an introducing change.** The retained pre-PR main binary (source `0927f6d3a8a8`, tree identical to main `92f0e7368e48`) renders a normal stone-tower frame at guest flip 2810 and green/red UI artwork at 2812 without F9. A same-binary, same-route control with only `PROSPER_NO_GPU_DETILE=1` changed also reaches the cutscene and renders green corruption at 2812. This excludes GPU detiling as necessary for the green flicker; the sampled CPU-detile frames did not reproduce the separate red artwork and do not exonerate that symptom. These are sampled readback snapshots (15 main / 19 CPU-control deliveries), not complete or timing-neutral frame sequences. Root cause remains open in #3436. |
| Making `gpu_replay` materialize the declared mip chain needs a new capture-format version, because the placement the reader must know is not in the file | **Falsified.** The placement *is* in the file, and had been since before v57: `collect_intervals` anchors a resource's captured range at an interval whose `begin` may sit below `gpu_addr`, and `assign_blob_range` already serializes `blob_offset = gpu_addr - interval.begin` — which is exactly the count of owned bytes preceding the descriptor's address, because a blob's byte *i* is the guest byte at `blob.guest_addr + i` by construction. Only the *writer* had to change (own the allocation, not the selected level); the reader publishes an existing serialized number as `host_data_prefix_bytes`. Pre-#3202 capsules fail closed on the same number without a version gate. #3202 |
| All three scene-target-width kernels are blocked by `s_cbranch_execz` — a stronger claim than #2790's census, which records it for two of the three | **Partly falsified — two of the three moved, one never did.** The `V_LSHL_ADD_U32` allowlist entry the census predates has landed, and re-measuring on `33417dca` shows `0x2005717e00` and `0x200571bd00` no longer rejecting on `s_cbranch_execz` at pc=28 but on `image_load_mip` at **pc=81** — "a reject PC names where a fact was consumed, not where it was lost", exactly as that commit predicted. `0x2005714000` did **not** move: the census already recorded it at pc=33 `image_load_mip`, byte-identical. So all three of THESE THREE kernels now stop on the SAME instruction — which narrows this particular group to one unimplemented operation, and is **not** a claim that the title's world needs only that: `image_load_mip` is the first blocker of at least two (see the section above, and #2859 for the `s_getpc_b64` half that has since landed). Their `[mimg-mip]` profiles are identical too — `img_dim=5/1 mips=12 addr=0x2026900000 2048x2048`. Note `image_get_resinfo` at pc=73 belongs to `0x2005a13f00` / `0x2006e24000`, **not** to any of these three; an earlier revision of this row mis-attributed it by pairing separately-collected program and reject lists. #2790, #3048 |
| `boot_trace` cannot position a flip-anchored route because it prints no flip counter | **NOT a falsification — this row was wrong and is retracted.** It was written from a 180 s arm that produced 155 lines with no flip marker, but the arm simply had no counter switch enabled. Two exist, both in `src/hle` and so linked into `boot_trace`: `PROSPER_PAD_SCRIPT_LOG=1` prints `[pad-script] elapsed=… frame=<flips since first poll> read=… buttons=…`, i.e. the route's own flip position per input (`hle_pad.cpp`, `docs/subsystems/INPUT_REPLAY.md`), and `PROSPER_PROGRESS=<secs>` prints `flips=` from `prosper_vo_flip_count()`. Structurally it could not have been true either: `fN` anchors are resolved by `pad_frame_now()` reading that same counter in every frontend. Kept as a row because the mistake is the reusable part — **a null from an instrument whose switch was never thrown is not evidence**, and this document already says four times over that the CPU-only `boot_trace` arm IS the fast loop and does reach the stage. The operational note I attached to it does **not** stand either: I saw one `boot_trace` survive a plain `timeout`, but the tree says the opposite (`hle_agc.cpp` — "a `timeout`-bounded diagnostic run dies on SIGTERM") and this document's own recipe uses `timeout --foreground -s TERM -k 5s`. I first attributed that to the missing `--foreground` flag; **that explanation is backwards** — GNU `timeout` *without* `--foreground` signals the whole process group, which is the more lethal configuration, so omitting it cannot explain a survivor. The observation stands unexplained; use the established recipe and do not build on it. ([#2790](https://github.com/mattias800/prosper/issues/2790), and PR #3049 which retracted this row.) |
| The unregistered `libSceFont` surface is why some of this title's text or UI fails to draw | **Falsified, by counting.** This dump names `libSceFont` and `libSceFontFt` only as `_stub_weak` entries in its dynamic library table, and its eboot and every `sce_module/*.prx` import **zero** of the 156 NIDs those two libraries export. Positive control on the same sweep in the same run: *Metaphor* 25, *Astro Bot* 54. Confirmed by the authoritative instrument too — `self_dump --import-slots` reports 0 import slots here against 25 / 54 there. A library named in a binary is not a library called from it. #2951 |
| The stall after `ui_gamemodeinitialize.pac` is a rendering, present or publish defect | **Falsified.** It was one unregistered Sony import. With `RjMlsR8EXrw` registered and nothing else changed, the same binary reaches the title screen and the main menu — while the renderer, present path and publish gate are byte-identical. (This PR.) |
| The guest stops submitting GPU work after the opening logo | **Falsified.** A same-process A/B across the freeze recorded 11 `agc_driver_submit_dcb`, 4 draws, 7 dispatches and 1 flip per frame *after* it, against 15/1/3/1 during the intro. (#1968.) |
| The SONIC TEAM logo movie never signals completion and UI init waits on it | **Falsified.** `PROSPER_DENY_SUBSTR=.usm` makes the open fail and the guest reaches the *identical* terminal state — 177 file opens against the control's 178, the difference being exactly the denied movie. (#1968.) |
| The stall is prosper's Videodec2 HLE, or the AvPlayer consumer-driven-EOF defect (#1973) | **Falsified — neither path is reachable here.** The eboot's 39 `DT_NEEDED` entries name no `libSceVideodec2`, `libSceAvPlayer` or `libSceAjm`, and neither do the three `sce_module/` PRXs; decode is CRI Sofdec2, statically linked. (#1968.) |
| Some guest thread is blocked on an unposted wait | **Falsified.** `guest_bt --all` over all 60 guest threads found every one parked in an ordinary idle wait, with the main thread in the engine's own frame limiter. (#1968.) |
| The guest polls a Sony service that never changes / waits on a Sony answer | **Falsified at the service layer.** A 154-handler sweep over a 15-flip window recorded exactly four calls per frame: `sceUserServiceGetEvent`, `sceSystemServiceGetStatus`, `sceSaveDataUmount2`, `agc_dcb_set_flip`. The wait was not a *poll* — it was an ENOENT retry the service layer cannot see. (#2023.) |
| The guest is blocked on an **unimplemented** NID | **Falsified as stated, and it was the right question asked with a blind instrument.** The `PROSPER_PROGRESS_UNIMPL` arm that returned "3 distinct, 5 calls, none polled" ran a route on which the guest had **no save data**, and Frontiers only reaches the PS4-transfer probe after reading `/savedata0/optiondata`. Re-run against a populated save area, the same instrument reports a fourth NID called **1,319 times**. A per-title save area is part of the route (see *Reproduction*); a census taken on one route does not bound the other. (#2023, this PR.) |
| #657's skipped `64x64x6` layered-image dispatch contributes | **Falsified.** It fires exactly twice, ~20,000 submits before the wall, and never again. Still a real gap; not this. |
| #1967 (`libSceJson2`) is the proximate cause | **Falsified.** Three one-shot calls early in boot; no json2 handler is entered during the stalled window. Still a real latent defect. |
| The declined ordered-DMA submit of #1982 | **Falsified.** `grep -cE 'ordered DMA submit (rejected\|not executed)'` = 0 across every arm of this title. |
| Same defect as Little Nightmares III (#1962) | **Falsified — the opposite shape.** Here `present_count` climbed while `frame_seq` froze and submits kept arriving; there both froze together. |
| `pixel_crc32=666f7b3f` links this to #1962 / #1982 | **No — it is just "black 3840×2160"** and recurs on unrelated titles. Never group by a black-frame hash. |
| The frame going black shortly *before* the publish wall shares the wall's cause | **Falsified.** With the publish wall removed (#1990) the black survived unchanged; the last publishable frame was already black. Two defects. |
| A no-input arm sits on the title screen because prosper stalls, or because the menu is unreachable | **Falsified.** A twelve-page modal notice queue is open over the menu. Twelve confirms clear it and the thirteenth activates a menu entry; the same binary then reaches `GameModeStage`. Nothing in the emulator was changed. (This document.) |
| `IMAGE_LOAD_MIP` is blocked because the compute backend cannot materialise the guest's mip chain (#2818's stated cause) | **Half falsified — and the surviving half is NOT what the issue says.** The EMITTER's reason for declining was wrong and is fixed (PR #3706); the backend still cannot materialise a chain for THIS resource's shape. Live routed in-stage census 2026-09-17 (`262144 dispatch decisions over 32 program(s)`, 650 stage markers, host quiet at load 0.87 / io 2.9%): all three scene-width kernels report `dyn_shape=1 nsa=0 materialized_mips=12 compute=1` — the address encoding IS recognised and the chain PLAN resolves twelve levels — and the lowering declined anyway. **`materialized_mips` is the PLAN's level count, not a promise the backend will build it:** `compute_binding_mip_chain_materializable` (`live_compute.cpp:12869-12879`) applies a SECOND, independent test the emitter never consults, and it still refuses `img_dim != 1`. This resource is `img_dim=5`, so the dispatch remains declined downstream at `[compute-mip-chain]` (`live_compute.cpp:6766`, whose own diagnostic says "this dispatch is dropped every frame"). Reading `materialized_mips=12` as "the backend materialises it" is the mistake this row exists to stop — it is "a terminal reject line is a lower bound of one", one layer down. **That backend gate is now widened to admit a one-layer 2D_ARRAY (PR #3709), so BOTH blockers are on `main`.** It was not a widening of what the backend can build: `chain_binding_shape`, the image-creation guard, never tested `img_dim` at all — it tests `sampled_layers == 1 && bi.array_layers == 1 && volume_texels == width*height` — so it already accepted a one-layer array and was unreachable only because the dispatch predicate refused first. **The layer bound comes from the PLAN, not from that guard**: every layer term the guard tests derives from the same `r->depth` the plan already pinned, so do not remove `mip_chain_plan.cpp:86`'s `depth != 1` check believing the creation guard covers it. **Neither PR is measured end-to-end** — no routed census has been run against a build carrying both, so "the three scene-width kernels now dispatch" is an expectation, not a result, and the composite baseline is unchanged at 1.003% non-black.** The real blocker was one unprinted gate term, `res->unnormalized` (S# WORD0[15] FORCE_UNNORMALIZED), a **sampler** bit gating an operation that binds no sampler and addresses texels by integer coordinate. The sibling zero-mip path never consulted it, so the two `IMAGE_LOAD_MIP` routes disagreed. Fixed in PR #3706, which also extends `[mimg-mip]` with `ord2d`/`res_unnorm`/`depth_cmp`/`dim_is_2d` so the line can no longer report "declined" while every field it prints looks satisfied. Note `res_unnorm` is the RESOURCE's field; the pre-existing `unorm=` is the INSTRUCTION's `mimg_unorm` and is a different thing. #2818 |
| The title-screen heading's wrong artwork is the persistent-colour-target borrow path serving a retained render target | **Falsified.** `PROSPER_MIPLOG=1` on the replayed title-screen capsule reports that binding as `1024x1024x1 dim=5 declared_mips=1 fmt=37 **rtt=0** ds=0 rgba=1` — no `persistent_render_target_id`, so `find_persistent_color_target` is never consulted. That lookup is also extent-exact (its cache key is `{id,width,height,format}`, `render_runner.h:2570`), so it would have missed a 504x204 target on a 1024x1024 query anyway. With `rtt=0` the sampler falls back to `tex_rgba`, i.e. **guest memory bytes**. #2206 |
| Address aliasing between a sampled texture and a UI render target is itself the #2206 defect | **Falsified — aliasing is the NORMAL mechanism here.** In one title-screen submit, six of eight UI elements sample a texture at the same guest address as a render target prosper holds, and all six render correctly *because their extents agree*: `0x2061750000` 384x60, `0x2085410000` 244x36, `0x2085db0000` 384x60, `0x208d360000` 1028x36, `0x208d3f0000` 384x60, `0x208d450000` 384x60. Exactly two **disagree**, and exactly those two are wrong: `0x20869e0000` (T# 1024x1024 vs target 504x204, content "Try Again", and the only non-identity swizzle in the submit, `swz=6547` = Z,Y,X,W, which is what turns the target's `(64,128,160)` blue into the frame's `(160,128,64)` gold) and `0x20853d0000` (T# 512x256 vs target 132x36, content "Loading"). Both wrong elements hold a transient string from a *different* screen. So the discriminator is the extent disagreement, not the aliasing — and the six matching elements are a built-in control a fix must not regress. #2206, #3436 |
| A retained F9 `.prgbundle` can be used to debug the stage's skipped compute programs offline | **Falsified.** A capture records what RAN, and these programs are precisely the ones that did not. Replaying the 2026-09-14 black-world gameplay bundle (1.4 GB) with `--recompile-raw` on a build carrying an extended `[mimg-mip]` diagnostic runs to its `closure` line and prints **zero** `[mimg-mip]` lines; most submits report `operations=0/0`. The offline bundle loop IS excellent for this title's *rendered-frame* defects — it gives #2206 a deterministic seconds-long repro where the routed run takes ~5 minutes and desyncs under load — but the compute census requires a routed arm. #2790, #2818 |
| A routed census arm is safe to start whenever CPU is free | **Falsified, and the failure is silent.** An arm taken at load 28 returned `131072 dispatch decisions over 5 program(s)` with **0** stage markers — never left the menus. In the same sample `/proc/pressure/cpu` read `some avg10=0.00` while `/proc/pressure/io` read `some avg10=90`: the load average was **entirely I/O wait** (another lane was running 24 concurrent `ld` processes; prosper's test binaries are 100-125 MB each). This boot's progression is paced by **asset loading**, which is I/O, while the route is flip-anchored — so free CPU is not sufficient. Check `/proc/pressure/io`, not `uptime` or CPU. #2790 |
| The black world is explained by the three scene-width compute passes not executing | **FALSIFIED — and this is the strongest of the five instances, because the census DID move this time.** With BOTH #2818 blockers merged (#3706, the recompiler declining on a sampler bit that cannot describe a no-sampler op; #3709, the backend refusing a one-layer 2D_ARRAY chain), a routed in-stage census on a quiet box (`262144 dispatch decisions over 32 program(s)`, 300 stage markers, io 11-14%) shows `0x2005714000`, `0x2005717e00` and `0x200571bd00` — **all three 2880-thread-wide screen-space passes** — with **zero mentions in the run log**, i.e. no longer skipping at all, with `[mimg-mip]` 0 and `[compute-mip-chain]` 0. Programs at `executed=0` fell 16 -> 14 -> **11**. A live 40-sample `tools/screenshot` arm on the same build (2,399 s, guest flip 23,143, no warmup, io 4% at start) then measured the composite: **38 of 40 in-stage samples at 0.880-1.096% non-black with bbox `x[64..3776] y[59..2090]` on EVERY one** — identical to the pre-fix baseline of 1.003% / the same bbox. The guest is genuinely playing (rings climb to 043/999, stage clock 09:53.04). The previous four instances could be explained by "another decline was waiting behind it"; **this one cannot, because for these three there is no decline left.** So whatever keeps the world black is among the remaining 11 programs or is not a compute-execution problem at all. The outcome was predicted publicly on #2818 before the arm ran. #2790, #2818 |
| The Cyber Space world is not rendered (#2790's premise, and this document's own wording) | **FALSIFIED — prosper renders it correctly; it never reaches the guest's display buffer.** An F9 bundle captured in-stage on 2026-09-17 (1.66 GB, quiet box, io 2%) replays to the same HUD-over-black frame offline (0.954% non-black, bbox `x[64..3776] y[59..2090]`), so the defect is reproducible without a route. Its largest submit carries **189 draws, 167 of them targeting 3840x2160**, plus a full rgba16f downsample pyramid (3840->1920->960->480->240->120->60) — an ordinary HDR post chain. Dumping the frame's 4K render targets (`--dump-rtt-seed`) finds **four with substantial content, every one bounded to exactly `x[0..2879] y[0..1619]`** — the 2880x1620 75% dynamic-resolution rect this document already identified: `0x200e230000` 53.9% non-black (mean lum 125.3), `0x202b800000` 56.3%, `0x204b9e0000` 52.0%, `0x2049a00000` 39.6%. **`0x2049a00000` is a fully textured, correctly lit Cyber Space level** — checkered ground, the orange checkered wall, palm trees, flowers, red dash panels, rails (`assets/screenshots/sonic-frontiers-cyberspace-world-in-target.webp`). So the renderer is not the frontier: the frontier is why that content does not reach the display buffer the guest composites and prosper publishes. Note `guest_scanout` is **correct** for this title (40/40 samples; `guest_scanout_present.hpp:8-17` — its final composite is not a draw, so prosper has no present source of its own), so the present path is exonerated too. **Instrument note:** replaying an EXTRACTED submit standalone reports `Vulkan render FAILED` and writes 0 bytes — that is the absent guest presentation surface (`test_draw_program_skip_render.cpp:114-118`), apparatus rather than defect; use the full-bundle replay. #2790, #1891 |
| The panel over the menu "renders almost none of its text" (#2206) | **Incomplete rather than wrong.** With any face button pressed, the same panel renders its header *and* body correctly — "Extras: The acquired additional content will be accessible from the Extras menu.", "Update Details: The following content has been added in the update: -Action Chain Challenge -New Koco -Birthday Decorations -Status map -New Game+". The blank panel is the *no-input* state of a queue nobody had advanced. |
| The title heading permanently draws "Try Again" instead of the logo (#2206) | **State-dependent, not permanent.** With the notice queue cleared, the SONIC FRONTIERS logo renders correctly at 3840x2160. In the same frames the six main-menu entries do *not* render their text, while the original rung-2 capture rendered the entries and got the heading wrong — the two are anti-correlated, which points at string/element resolution rather than at the text renderer. |
| The d-pad can drive the boot notice queue | **Falsified.** A twelve-button sweep advanced the panel on every face button and on none of `up`, `down`, `left`, `right`. A route that used directional windows there would silently deliver nothing. |
| Pressing confirm often enough clears the notice queue | **Falsified.** 405 confirms at 20-flip spacing reached exactly the same state as 6 did; 12 confirms at 40-flip spacing cleared it. Presses landing inside a page's transition animation are discarded, so spacing decides the outcome and volume does not. |
| The black world in the stage is an artifact of `--warmup-seconds` skipping the renderer past the stage's setup | **Falsified by a control arm.** With `--warmup-seconds 90` the renderer is live continuously from flip 1517, before `GameModeStage` loads at flip ~2900, and the same HUD-over-black frames appear from flip 3429 to 4325 with the same 2880-wide composited rect. (#2790.) |
| The black world is a compositing/present defect | **Falsified as the primary cause.** Sixteen of the stage's thirty-two compute programs have `executed=0`, three of them 2880-thread-wide screen-space passes; and the same build composites the in-engine cutscene correctly at full width. The composite is downstream of a scene target that was never shaded. (#2790.) |
| The three scene-target-width stage programs are blocked by `s_cbranch_execz` and `image_load_mip`, the encodings their reject lines name | **Half falsified.** Both were reported by the straight-line emitter, two routes downstream of the decline that mattered. Live, with `PROSPER_DBG_PROGRAM` on each address, the CFG dispatcher declined `wave64-ambiguous-mask-read` at pc481 / pc481 / pc471 — one missing entry in `scalar_alu_source_words`, which charged `v_lshl_add_u32 v7, v6, 2, vcc_lo` (a 32-bit read of VCC_LO used as scalar scratch) the whole VCC pair. With it fixed that decline occurs **0** times, all three reach the dispatcher body, and all three converge on `image_load_mip`. **`s_cbranch_execz` is dead as a lever here** — the dispatcher lowers it fine. See `RECOMPILER_REMAINING.md` § Ruled out. (This row said "`image_load_mip` **alone**"; the row below falsifies the *alone*, not the rest of it — `s_getpc_b64` is waiting behind the MIMG site.) |
| Fixing a recompiler decline that unblocks these programs will change the frame | **Not established, and twice now it has not.** #2758 took `executed=0` to `executed=6` with no image change; #2801 cleared five SCC-site declines with no image change; this change cleared three dispatcher declines with **no census change at all** (14 listed, all `executed=0`, both arms at `262144 dispatch decisions over 32 program(s)`) and no composite change. A fourth instance is the row below: accepting `image_load_mip` moves the reject on and changes neither the census nor the frame, because another decline is waiting behind it. Measure the composite separately — non-black percentage and bounding box — before claiming anything about the world. |
| `IMAGE_LOAD_MIP` is the single remaining blocker for the three scene-width stage programs (#2818, and this document's own earlier wording) | **Falsified by a one-variable A/B.** A measurement-only build that accepts the declining `IMAGE_LOAD_MIP` at LOD 0 moves all three programs' terminal reject from the MIMG site to **`s_getpc_b64`** (`be801f00`, SOP1 op 0x1f) at pc 517 / 527 / 527, and leaves the census byte-for-byte where it was — 13 listed, all `executed=0`, at `65536 dispatch decisions over 30 program(s)`. `image_load_mip` is the first of two blockers, and the second — the PC-relative embedded-table fold refusing a TYPED consumer — is fixed by this PR (#2859). With both cleared the three programs leave the census skip list entirely, so the pair is the complete list. **A terminal reject line is a lower bound of one**: the recompiler aborts at its first fatal site, so it can never say how many are behind it; `tools/shader_inspect`'s generic-coverage enumeration bounds it from above in one command. (#2859, this document.) |
| A live `tools/screenshot` arm may use `--warmup-seconds` to reach the stage faster on this route | **Falsified in two arms, and the failure is silent.** `--warmup-seconds` suppresses Vulkan rendering, which raises the guest's flip rate to ~17-18/s (6,994 flips in 420 s on one arm, 1,669 in 90 s on another) against ~3.2-3.5/s once the renderer is live — but the boot's own progression is paced by asset loading and movie playback in WALL CLOCK, not by flips, so a flip-anchored route fires its windows against a guest that is nowhere near the state they were authored for. At `--warmup-seconds 90` the five `up` presses at f1700-f1940 were delivered ~50 s BEFORE the main menu existed, and the arm then activated "Extras" with the f2100 confirm and sat in the notices list for the rest of the run (open the frames: sample 7 is the title screen with the cursor still on "Extras", sample 24 is the "Update Details" notice page). At `--warmup-seconds 420` the same route produced **40 identical all-black 3840x2160 frames, one distinct frame in 3,752 publications, and 5 compute programs seen** — which reads exactly like "this title renders nothing", and is apparatus. Run the live arm with **no warmup**; the CPU-only `boot_trace` arm is the fast loop and it does reach the stage. (This document.) |
| A routed `boot_trace` arm on this title reaches `GameModeStage` reliably, so its census can be read without checking | **Falsified — it desynchronises under HOST LOAD, and the failure is silent.** Measured across nine routed arms on one host, same route: the ones taken while the machine was quiet reached the stage (`65536 dispatch decisions over 30 program(s)`); the ones taken while other agents were building and linking on the same box did not (`over 5 program(s)` at the same denominator, having sat in the menus for the whole run). `uptime` read a load average of **28** during the failing streak. This is the same mechanism as the `--warmup-seconds` row above — the route's windows are anchored on display flips while the boot's own progression is paced by asset loading and movie playback in wall clock, so anything that moves the flip rate relative to wall clock moves the inputs off their targets. On a shared machine that is **not observable from inside the arm**, so: check `uptime` before starting, and **read the program count on the census line before believing anything in the block.** 5 means the arm never left the menus and every number under it is about a different part of the game; 30 means it is in the stage. A census quoted without that number is worthless. (This document.) |
| The intro's 3.3 fps is GPU-bound | **No.** `gpu-device` is 272.1 ms of a **5020 ms** F8 window (5.4%), the main thread is 2.1% on `drm_syncobj_array_wait_timeout`, and process CPU is 1.01 of 32 cores. An independent 4760 ms window taken after #3406 reads 287 ms (6.0%), so the verdict does not rest on one capture. **Do not pair 272 ms with the 4760 ms window** — that is two captures spliced, and it does not divide to 5.4%. The GPU is idle waiting for the host. #3405 |
| `seed_reprove` re-proving costs the frame | **No.** A/B with `PROSPER_SEED_REPROVE=0`, same route and capture window: guest flips **3.39/s in both arms**, and the hot compute program's setup was 982.7 ms vs 980.7 ms. Its `[seed-skip-verify]` lines name 4K textures and the same code address, which is what made it the obvious suspect. #3405 |
| The per-dispatch `linear_seed` allocation is the cost | **No.** Implemented (a `thread_local` vector reused across dispatches, removing the allocation entirely), measured, and **reverted**: flips 3.36/3.19/3.39 against a 3.39 baseline, and every symbol in the perf profile unchanged within noise. `linear_seed` is only reached on the `atomic_image` and `zero_padded_tail` branches and nothing established the hot program takes either, which is what makes the null decisive rather than merely negative. **Scope:** the reuse's effect was not independently counted, so this kills the named allocation and **not** the broader per-dispatch-staging class — #3406 then found that class real in a different form (the mapping, not the allocation). #3405 |
| The compute image cache is thrashing | **No.** `PROSPER_COMPUTE_IMAGE_CACHE_MB=8192` left the hot program's setup at 1011-1110 ms against 1147 ms; the limit is honoured uncapped (`persistent_compute_image_limit`, `live_compute.cpp:1171`), so that was a real arm. Uploads were already being skipped: `upload-skipped=1` on all 19 persistent 33 MB storage images. **No eviction count was read, so the sweep bounds the effect rather than proving the cache healthy** — the structural reason it cannot be thrashing is the `not_native_exact` row in this same section: these planes never reach the cache gate at all, because `live_compute.cpp:7293` skips the whole guest-source block for a renderer-owned surface. #3405 |
| The compute memory pool is too small | **No.** `PROSPER_COMPUTE_MEMORY_POOL_MB=8192` left setup at **1130 ms against a 1147 ms baseline**; the limit is honoured uncapped (`compute_memory_pool_limit`, `live_compute.cpp:1328`). *(An earlier wording quoted "flips 3.99/s" for this arm with no paired control. It has no baseline in this document and the nearest one — 3.39/s, two rows up — is from a different capture, which makes a null read as an 18% win. Use the setup pair, which is controlled.)* Note the field `allocation-reused` in `[compute-image]` is `bi.forced_seed_allocation_reused`, a seed flag — **not** a pool hit rate; reading it as one produced a wrong conclusion first time round, and nothing currently reports the pool's real hit rate. #3405 |
| Staging is write-combined, so the copies are slow | **No — but this is a code-reading result, not a measurement.** `host_memory_type` (`live_compute.cpp:3233`) tries `HOST_VISIBLE\|HOST_COHERENT\|HOST_CACHED` first and only falls back if the device exposes no such type, and `persistent_ds_transfer_buffer` (`tests/fixtures/render_runner.h:4330`) deliberately selects it for readbacks, its own comment recording ~236 MB/s measured there. No run is quoted confirming the selected `memoryTypeIndex`'s flags on this device; on RADV/STRIX_HALO the fallback is unlikely to bite, but one line of "the selected type reported `HOST_CACHED`" would make this a measurement. #3405 |
| `upload_mapping.unmap()` costs the frame | **No.** A dedicated sub-timer on `upload_mapping.unmap()` recorded **zero** records above 0.5 ms across a full run. **The sub-timer's own record count was not retained**, so what this establishes is "no unmap teardown exceeded 0.5 ms in that run", not "the timer fired N times and none exceeded" — the two read identically here. Re-run with the count if you need the stronger form. #3405 |
| `not_native_exact` publishes starve the FMV planes' cache | **No.** Instrumenting the refused triples shows every refusal is a tiny surface — 956 x `2x2`, 34 x `1x1`, a few `128x32`/`64x64`. None are the 4K planes. The planes are uncached for a different reason: they are renderer-sourced, so `live_compute.cpp:7293` skips the whole guest-source block that would have built a cache key. #3407 |
| Repeated renderer-publication pointers prove a consumer conversion cache can eliminate 66% of the intro conversions | **Falsified by the implemented cache in WIP commit `c232a2c7e`.** The original 441-conversion/148-pointer census counted allocator address reuse, not shared immutable publications. Holding the publication `shared_ptr` and checking both identities recorded 380 conversions over 181 pointers with **0% cache hits**: `cached-pub[n]` always matched `now-pub[n-1]`, never the current publication, while `content-valid=1`. A consumer pointer cache cannot exploit that workload. This is historical evidence about that WIP, not a current-main import or readback census; remeasure those paths after #3420. #3407 |
| Seeding renderer color targets from compute storage writeback | **CONFIRMED & LANDED.** In submit 216110, compute[1] writes the scene composite to storage binding 5 (`0x2008180000`, 3840x2160 RGBA8). Because `0x2008180000` had never previously been drawn by graphics, `persistent_color_target_cache()` had no entry, and the guest GPU write drain invalidated any cached seed. Draw 1 (HUD blend) then found no entry in `g_rtt`, causing `render_runner.h` to set `att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR`, clearing the buffer before blending HUD icons. Publishing linear un-tiled pixels from storage image writeback into `g_rtt` allows Draw 1 to seed and set `loadOp = VK_ATTACHMENT_LOAD_OP_LOAD`. In offline submit 216110 replay this moved non-black pixels from 1.13% to 94.04%; in live gameplay the world remains black until the 16 skipped compute passes execute. #2790, #3723 |
| Admitting the layered compute dispatches this backend skips will change the frame | **Not established, and it did not.** The `layered image deferred to #657` skip refused two bindings in the Cyber Space frame, and three dispatches behind them reported `result=failed` (`0x2005a11600`, `0x200581bb00`, `0x2005a13f00`). Admitting the cube-sampled and query-only-1D shapes takes the same F9 bundle from 2 skipped bindings / 38 of 41 `result=ok` to **1 skipped / 40 of 41 ok** -- and every one of the **46 per-submit output hashes is byte-identical to `origin/main`**, 41 of them full 3840x2160x4 colour readbacks. So the admission is real and the picture is unmoved: this is the fifth time an unblocked compute program has left this frame unchanged, and it removes compute admission from the suspect list for the remaining world defect rather than advancing it. Scope: one frame, replayed. The remaining skip (`0x200581bb00`, a cube bound as 2D-array STORAGE) is deliberately still refused -- its writeback would publish one of six faces, which is worse than a loud skip (#3742) -- (**since 2026-12-26 it is admitted**, bound as all six faces, and it runs) and none of this clears the other programs still `executed=0` for different reasons. #657, #2790 |
| The bloom/downsample mip chain is what blows the frame out | **No, and it is cheaply falsified.** The 2026-09-20 offline replay leaves all six bloom levels (`0x2026900000` .. `0x2025e50000`) at `stop=unresolved-producer producer=0`, i.e. **zero** — and the replayed frame still shows the identical three-band structure as the live grab. Row-luminance, top to bottom: live `[8, 9, 11, 148, 250, 254, 255, 255, 251, 192, 157, 121, 111]`, replay `[7, 5, 2, 16, 191, 246, 255, 241, 181, 152, 121, 115, 109]`. **Scope, stated precisely because the arms are not identical:** this establishes that a saturated band arises with the bloom chain at zero, so bloom is **not necessary** for the defect and is not where to start. It does not prove bloom contributes nothing to the live frame, whose near-white is 42.31% against the replay's 27.69% — six producers differ between the arms, so some of that gap may be bloom. What is excluded is bloom as *the* cause. Recorded because the blurred edges of the white band make bloom the obvious first guess, and because the falsifying arm is a by-product of the replay's closure rather than a deliberate lever — if you want the stronger result, override the six levels explicitly on a live run. #2790 |
| The F9 bundle cannot reproduce this frame's composite, so the defect must be chased live | **Half true, and the useful half is the other one.** The replay's absolute values do differ from the live grab (78.00%/27.69% non-black/near-white against 84.31%/42.31%), because six producers are unresolved. But it reproduces the **defect's structure** exactly — same three bands, same saturated middle — so it IS the fast loop for this bug. Extracting the one submit is a faithful standalone repro: `gpu_replay --bundle <f> --bundle-extract-submit 138828 s.prgcap` then replaying `s.prgcap` scores **44.03%/15.62%**, identical to `--bundle-through-submit 138828`. Use the bundle for cause, the live grab for absolute numbers. #2790 |
| The blow-out is a global exposure error, so the whole frame is uniformly bright | **No — it enters at ONE submit and is banded.** A through-submit sweep is clean: near-white is **0.00%** through 138818, 138820 and 138824, **15.62%** at 138828, **27.69%** at 138830. And the frame is three bands, not a uniform lift: black top ~28% where the oracle has sky and palm trees, a saturated band with **soft blurred edges** through the middle, flat grey-blue bottom ~25% where the oracle has textured grass, and a **correct HUD** (ring counter, timer, speedometer) over all of it. Submit 138828 is the post-process chain: a bloom pyramid at draws 7-17 (1920 -> 60 -> 1920) and an adaptation path whose 2x1 `rgba16f` targets (`0x2063780000`, `0x2059ac0000`) are written by draws 26-27 and read by draw[25] as `b=35`. **Not yet established which draw in 138828 introduces it** — note that `--draw-steps` and `--draw 0:N` both dump whichever target that range ends on, so neither is a valid composite-over-time bisect; `--output-target-after OP:ADDR` against one fixed address is. #2790 |


### Void, not falsified — do not cite these as settled

- **Pooling the readback destination buffer is worth doing.** Implemented, measured and reverted —
  but the A/B does **not** settle it, and it is recorded here so nobody re-runs the same
  three-per-arm shape expecting it to. What is solid is the bisection: a colour-target readback
  splits into setup **121.6 ms (18.4%)** and the `output.assign` copy **537.7 ms (81.6%)**, so
  pooling attacks the smaller share. What is not solid is the comparison. One arm read flips
  4.59/4.79/5.03 (median 4.79) with `readback` 1195 ms; the other read 5.04/4.98/4.98 (median 4.98)
  with `readback` 1261 ms — so **the two instruments disagree, and the verdict does not depend on
  which arm is which**: whichever way round they are read, the flip median favours one arm and the
  component timer the other, with only the signs swapping. (The run logs are not attached and the
  triples are unlabelled in #3407, so do not "correct" the order and conclude you have overturned
  this.) n=3 per arm, and no pooled-buffer reuse counter was read. It was reverted on the component
  timer plus the 18.4% ceiling, which is a judgement call and **not** evidence. What would settle
  it: the pooled-deleter design in #3407, which makes the destination storage stable enough to drop
  the `assign` memset and copy in parallel — i.e. it attacks the 81.6%. Take both or neither.
  #3407
- **"The orange SEGA logo, yellow menus and yellow FMV on main (#4686) come from #4656's R8Unorm
  mirror, #4291's BGRA handoffs, or the compute-scanout GPU present path."** All three falsified on
  the flip-30 SEGA-logo frame of `scripts/sonic-frontiers/reach-title.pad` (visible `prosper-app`,
  same binary, mean RGB of the saturated pixels). Control: (135, 66, 20). #4291 handling forced off:
  (135, 66, 20). `PROSPER_NO_COMPUTE_SCANOUT_PRESENT=1` (CPU fallback): (135, 66, 20). #4656 was
  also already excluded by date: a 2026-10-04 capture from `525cb71c0`, which predates it, has the
  swap. Bracket: `64eb1f724` (2026-10-02) is blue, `525cb71c0` is swapped. The cause is #4290
  (`a546107fb`): turning off only its storage-store DST_SEL routing gives (20, 66, 135), the
  2026-08-27 capture to the byte. The routing itself is correct (see
  `docs/gpu/RECOMPILER_REMAINING.md`); the scanout readers were not. The 2026-10-04 row above
  that describes a "tan lower gradient" was taken with this swap present. #4686
