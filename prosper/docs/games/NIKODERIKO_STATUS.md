---
kind: status
status: current
---

# Nikoderiko: The Magical World (`PPSA23760`) — status and evidence

Unreal Engine 4. **Rung 2 — title screen, with its 3D world** (2026-12-31, default launch, 4K, no
dropped draws; ten launches of 45 to 100 s all ran to their end). The world was missing because its draws carry a clip
distance, which prosper refused in merged-NGG programs; it flashed black for single frames until a
metadata clear of the depth buffer counted in every frame (`GTA5_STATUS.md` § HTILE). The render-thread
fault of [#4802](https://github.com/mattias800/prosper/issues/4802) no longer appears. Next: past the
MY.GAMES EULA into the game. Tracked on [#1885](https://github.com/mattias800/prosper/issues/1885).

**What follows describes the title before that and is kept for its evidence.** The world was black
then; [#1607](https://github.com/mattias800/prosper/issues/1607) and
[#305](https://github.com/mattias800/prosper/issues/305) are the issues it speaks of.

Read `## Ruled out` before forming a hypothesis. This issue's original premise was falsified and the
issue was retitled; so was #305's.

## Where it actually stands

**The blocker is #305, in graphics register state — not the recompiler and not descriptor
provenance.** For 11 of 13 traced vertex stages, the dword pair that *both* the AGC header
(`direct_resource_offset`) *and* the shader's own `SBASE` name as the descriptor-table pointer is not
a mapped guest address, under every canonicalization the scalar fold tries. The shader dereferences a
V# `num_records`/`dword3` tail as a pointer — the `0x0004dfac…` / `0x0001d22c…` constant family — the
const-fold correctly refuses to invent a descriptor, and the draw is skipped fail-visibly.

The condition that discriminates the #305 signature is stage-agnostic: **the required user-data
block is larger than the bound pipeline's user-SGPR window** (`SPI_SHADER_PGM_RSRC2_{GS,PS}.USER_SGPR`,
which equals the shader's own `user_data_range_end`). The early sample looked vertex/GS-specific
because every sampled pixel stage with declared pointers had a 30-dword window, equal to the largest
observed write. The later failure-replay inventory contains vertex stages with 30/32-dword windows
whose pointers remain readable and smaller 8/12/28-dword vertex windows that show the signature.
Window fit, not stage identity, predicts it. Full measurement, instruments and the complete
falsification list are in [`RESOURCE_BINDING.md`](../gpu/RESOURCE_BINDING.md) § `Ruled out`.

Submit provenance is no longer the missing instrument. `PROSPER_UDPROV` records order, direct versus
indirect path, submit origin, fold and Jump depth for every SH write and carries them into draw
snapshots; `PROSPER_SUBMITORDER` separately records pre-mutex call order and submit-thread identity.
The trace localizes the mismatch (the bound program came from a q1/Dcb fold and the larger write from
the following q3/DcbFinal fold), but does not by itself establish a cross-queue root cause. Giving
DcbFinal a separate register file was tested as a default-off A/B and did not restore the world or
collapse rejects.

**Update (#4540): the q3 "DcbFinal" fold was not a hardware queue.** It was prosper executing
`sceAgcCbBranch` (`w1KFAHVqpaU`) targets at the moment the guest *recorded* the branch, against
whatever pipeline the previous fold left bound. The firmware writes a 14-dword conditional
indirect-buffer packet (opcode `0x3F`) and submits nothing; prosper now does the same and runs the
target when the command processor reaches the packet inside the buffer that carries it. So there is
no separate ring whose ordering contract was unknown, and the split-register-file lever
(`PROSPER_AGC_SPLIT_FINAL_STATE`) is removed. On Kena (`PPSA01802`) refused programs went from
26/25/5 to 6/6/2 (vertex/fragment/compute, `prosper-app` default launch with `PROSPER_NULL_PAGE=1`,
240 s, no input; one control run on main, two runs with the change, and a third with the change read
11/12/4). **Not yet re-measured on this title**, so whether it restores the world is open.

**Nikoderiko is the loud reproduction #305 has been missing.** On DOLL / Dragon Quest VII
(`PPSA17942`) the same defect costs 0–33 UI draws per 7-minute run; here it costs the world — 25
distinct dropped `(es, ps)` pipelines. Fix #305 against this title.

Baseline reject inventory on unmodified `0502aaf1`, 440 s boot with `PROSPER_DBG=1
PROSPER_DYNTRACE_FAIL=1`, title screen held from t=112 s: 172 `[recompile-reject]`, 207
`[exec-recompile-reject]`, 25 distinct dropped `(es, ps)` pipelines, 20 / 15 distinct failing VS / PS
programs, 95 `[vertex-recompile-reject]`, 90 + 7 `[mubuf-unresolved]`, 75 `[mimg-unresolved]`, 70
`[compute-struct-reject]`.

## Ruled out

One line per dead hypothesis, the evidence that killed it, and where that evidence lives. Do not
re-derive these without contradictory new evidence.

| Hypothesis | Verdict and evidence | Source |
|---|---|---|
| The #2741 compute class — `VCC_LO`/`M0` recycled as ordinary scalar data — is what drops this title's 3D world, the way it drops UE volumetric fog in *Plucky Squire*, *Dragon Quest VII*, *The Pathless* and *Little Nightmares III* | **Falsified.** A 441 s `tools/screenshot` arm on `9ea76a52` (55/55 samples at 3840x2160, `stop=request-satisfied guest=running status=ok`) with `PROSPER_COMPUTE_PROGRAM_CENSUS=1` reports **65,536 dispatch decisions over 17 programs and ZERO programs that never execute**. The single program that skips at all, `0x300edc0000`, **executed 2,621 times against 8 skips** — the self-recovering descriptor transient of #1581 — and rejects on `image_store … dim:SQ_RSRC_IMG_2D` against `addr=0xdcd000000000 size=0`, not on anything in the `VCC`/`M0` family. No froxel-shaped resource is bound by any program. The zero is a *measured* zero, not a silent instrument: the census header printed on every block, and the same binary and harness reported 16 rejected programs on `PPSA05143` and reproduced #2741's two on `PPSA15319` at the exact pcs and words. Scope: this is a zero for the phase this route reaches (title + EULA); a froxel pass is a 3D-scene pass. | #2747 |
| The 8-SGPR `SRSRC` range is **computed inside the shader**, so `sreg_range_written` is set, the user-data fallback is skipped, and descriptor provenance is defeated | **Falsified — this was #1607's founding premise and its original title.** Of the 27 failing stages dumped, replayed with `PROSPER_DYNTRACE_FAIL=1` and disassembled with `shader_inspect`, **every failing *vertex* stage** uses the **canonical bindless-dynamic vertex fetch** (the pixel-stage failures in this title are a separate matter — see the pixel-stage row below): an ordinary descriptor-table read whose index is wave-uniform (`(s18 << 4) & 0x1f0`) and whose base is a user-data pointer — the exact shape `resolve_dynamic_fetch` was written for, plus the AGC format-patch tail. `sreg_range_written` is the *symptom* of that legitimate reload. **The recompiler's three-step ladder is not the defect.** | #1607 |
| A wrong **seeding origin** for the user-data window | **Falsified.** `user_data_range_start` is `0` for every shader and `user_data_range_end` equals (last declared direct offset + 2), so the metadata is self-consistent with seeding at `SPI_SHADER_USER_DATA_GS_0 + 0`, which is what the executor does. The hypothesis that Nikoderiko was the first live `range_start != 0` shader was falsified by printing the raw field — that was the point of printing it. | #1607 |
| **Header decode** is wrong | **Falsified.** The shader's own `SBASE` register equals the header's declared direct offset in all ten stages disassembled (e.g. `0x300e710000` reads `s[14:15]` = dword 6; the header says `[10]=6`). | #1607 |
| The defect is specific to **vertex/GS**, so GS-versus-PS asymmetry is an acceptance test | **Falsified as a stage property.** The original #1607 sample did find every traced PS direct pointer readable, but all such PS windows were 30 dwords, equal to the largest observed write. A later failure-replay inventory found the #305 signature in 8/12/28-dword vertex windows and not in 30/32-dword vertex windows. Pixel stages were unaffected in that run because their windows fit, not because they were pixel stages. Their separate all-zero T# / unresolved-MIMG failures remain separate. | #305 |
| This is a general **UE4** defect | **Does not hold as stated.** Same build, same recipe: The Pathless `PPSA01826` has **13 of 13** declared direct pointers readable with `implied=0` everywhere, 0 `mubuf-unresolved` and 2 `mimg-unresolved`; its own rejects are missing opcodes (`fmt=14 op=0x68` ×6, `op=0x47`, `fmt=0 op=0x25`, `fmt=7 op=0x1`) — a different problem. The Plucky Squire `PPSA15319` shows 0 failed stage builds. **ArcRunner `PPSA21406` is inconclusive, not negative** — 175 s produced one presented frame and a 153-line log, so it never reached content that could exercise the path; do not read that row either way. The confirmed set is **Nikoderiko + DOLL**. | #1607 |
| Its 35.9 decoded draws/frame (peak 53) is #1641's "implausibly few" signature | **Falsified — that run was parked on a 2D UI screen.** A working title's *own menus* decode 7–13 draws/frame, so 53 for a title/EULA screen is normal. The 31→53 rise lands exactly when the rich screen appears: samples 10–11 carry 160,300 and 161,248 distinct colours while samples 3–9 are uniformly black. Testing this title against that signature needs a route into a 3D scene. | #1641, PR #1645 |
| The EULA route is a prosper defect | **No — it is route work.** `left-stick-down` reaches the guest and the document visibly advances (distinct-colour counts move 24,765 → 23,258 → 23,328 → 23,361 → 23,344; t=186 s shows a different paragraph than t=120 s), but ~20 presses at the default `PROSPER_PAD_HOLD` (300 ms) advance only about two paragraphs, `Apply` stays greyed out, and `cross` does nothing while it is disabled (byte-identical samples across the press window). A working route needs a much longer scroll phase or a raised `PROSPER_PAD_HOLD`. | #1607 |

## Instrument warnings

* **Diagnostics serialize draw realization** (`parallel_draw_diagnostic_active`), so a `PROSPER_DBG`
  boot reaches the title screen at ~112 s rather than ~90 s. **A 200 s window is not enough** — it
  times out in the pre-title load with *zero* rejects logged and looks deceptively as though the issue
  were fixed. Budget ~440 s.
* The first `[udmap]` probe tested only the raw 64-bit pointer value, so tagged-but-valid pointers read
  as `UNMAPPED`. It was corrected to use the fold's own 48-/40-bit canonicalization **before any number
  from it was trusted**. `UNMAPPED` now means the fold could not reach that address either.
* `[udmap]` is emitted only during failure replay. Every row therefore describes a stage that already
  failed; a readable pointer means that stage failed for another reason, not that it is a passing
  population sample. See instrument trap 24 in `GAME_COMPAT_ORCHESTRATION.md`.
* `PROSPER_PAD_SCRIPT` timings anchor to the **first pad poll**, not process start. Nikoderiko polls
  the pad during its logo sequence, so script time ≈ wall time here — do not assume that on another
  title.

## Reproduction

```bash
PROSPER_NO_FRAME_DUMPS=1 PROSPER_GUEST_ARGS=-force-gfx-direct PROSPER_RENDER=1 \
PROSPER_DBG=1 PROSPER_DYNTRACE_FAIL=1 PROSPER_UDPROV=1 \
  ./build-linux/screenshot <DUMP_ROOT>/PPSA23760-app0 --seconds 8 --count 55 --out <OUT> --timeout 460
```

Then grep `[udcand]`, `[udmap]`, `[udprov]` and `[dynfail] replaying VS`. The instruments
(`PROSPER_UDPROV`, `PROSPER_BINDTRACE`, `PROSPER_UD_TAIL_ALIGN`) are
on PR #1639 — reuse them rather than rebuilding the measurement.
