---
kind: adr
status: accepted
date: 2026-12-27
---

# ADR 0041: Run a refused Wave64 pixel shader as partly filled waves

## Context

PS5 pixel shaders are compiled for waves of 64 pixels. NVIDIA runs 32 at a time. ADR 0028 route 2
runs such a program only when every subgroup vote is proved independent of the width; the rest are
refused and their draws are dropped.

Extending the proof one shape at a time is slow. *Dragon Quest VII Reimagined* (`PPSA17942`) still
loses the waves and sun glints of its title sea to three programs with votes inside loops (#5604), and
*Kena* (`PPSA01802`) has 21 refused modules, 11 of them of that kind (#5639).

A general route existed and worked. #3794 ran each narrower host subgroup as a guest wave whose upper
lanes are empty. *Grand Theft Auto V* went from 188 refused programs to 0 and its world appeared
(`GTA5_STATUS.md`). #3822 added four titles, each with a before/after on one binary; six of six
snapshot guards passed. #4010 replaced a list of title ids with proofs, and this route went with the
list. The issue behind it (#3990) said not to enable the route globally "unchanged", because replacing
a vote with a pixel's own condition can split a quad and break derivatives. This route does not replace
a vote: the host subgroup takes the vote, and it holds whole quads.

ADR 0028 rejected "approximate narrow-subgroup votes by default" as wrong whenever the two 32-lane
halves disagree. That assumes that one given set of 64 pixels is the wave. The next section is why it
is not.

## Decision

1. **A new route in ADR 0028, `partial-wave`.** A guest Wave64 fragment program may run with each host
   subgroup of 64 lanes or fewer acting as one complete guest wave whose other lanes are empty.
2. **Order.** Native first, then proof, then this route, then refusal. A host with 64-lane fragment
   subgroups never takes it, so AMD is unchanged.
3. **Only operations that are exact on such a wave:** the lane id, votes, ballots, `MBCNT` and scalar
   reductions (`kFragmentWavePartialWaveExactReasons`). DPP rows, `PERMLANE`, `READLANE` by index and
   shuffles stay refused, because they can name a lane the subgroup does not have.
4. **No title, shader or vendor is named.** Every program is judged by the operations it uses.
5. **Logged.** One `[wave64-route] route=partial-wave` line per program and a counter per use.
6. **On by default** in the live frontends. `PROSPER_NO_PARTIAL_WAVE_FRAGMENT=1` turns it off for an
   A/B on one binary (a selector, #3464). Rule `GPU-5` lists this route as exact.
7. Offline replay keeps the strict contract unless `gpu_replay --live-wave-policy` asks for the live one.

## Why this is correct

- **The game does not choose which pixels share a wave.** The console's rasterizer does, from the
  shape and order of the triangles, and it starts waves that are not full whenever a triangle does not
  fill one. A pixel shader that gave wrong results on a partly filled wave would be wrong on the PS5.
- **A 32-lane host subgroup is such a wave:** whole 2x2 quads, at most 64 pixels, the rest empty. Two of
  them that disagree are two waves with different answers, which the PS5 produces all the time.
- The native 64-lane route depends on the same argument. Nobody has compared how RADV and the PS5 group
  pixels, and nothing in prosper relies on them matching.

**This is an argument, not a measurement.** What is tested is the lowering:
`test_fragment_partial_wave_exec` runs a lane id, ballot, `MBCNT` and vote program on the host's own
subgroups and checks properties that hold for any grouping.

## Known limits

- A shader whose output does depend on the grouping looks different, as it would between two PS5
  frames that group differently. One that writes a record per wave writes about twice as many.
- A mask built from a constant (`s_mov_b64 exec, -1`) reads as zero for empty lanes, where hardware
  reads one. The native route has this for waves that are not full; here it applies to every wave.
- Vulkan allows a subgroup to hold pixels of more than one draw, and to split after a per-pixel branch
  unless the module asks for maximal reconvergence. Both hold for the native route today.

## Consequences

- Refused draws return on NVIDIA in every title at once. Proofs (ADR 0039, ADR 0040) remain useful:
  they remove the vote altogether. They are no longer what stands between a player and the picture, so
  ADR 0040 is built only if a measurement asks for it.
- A wrong lowering now shows as a wrong picture instead of a missing draw. The route line names each
  program that could be involved.

## Evidence

Windows, RTX 4090 (32-lane subgroups), `prosper-app`, one binary, 2026-12-27, one run per arm on a busy
PC:

| title | route off | route on |
| --- | --- | --- |
| *Dragon Quest VII* title | 3 programs refused, 4,425 draws dropped, no waves or glints | 0 dropped, the sea is complete; 13 fps in both |
| *Kena* title | 24 refused, 8,608 draws dropped, black behind the menu | 0 dropped, the 3D forest is drawn; about 1 fps in both |
| *Evergate* menu | 6 refused, 85,438 draws dropped, plain blue background | 0 dropped, sky, clouds and tree are drawn |
| *Blasphemous 2* to first gameplay | 5 refused, 11,469 draws dropped | 0 dropped, no visible difference; 36-38 against 32-35 fps |

*Kena*'s green glow, black spots and missing ambient light in these runs were not this route's doing:
a refused compute program, unflushed subnormals and a shared-memory race (`KENA_STATUS.md`).

## Alternatives considered

- **Keep extending the proof.** Sound, but each refused shape is its own project, and loops need two new
  rules before the first of the programs above runs.
- **Join two 32-lane subgroups into one 64-lane wave.** Fragment subgroups cannot exchange data. The
  owned-wave route of #4384 re-runs the shader as compute; it is far larger and slower, and by the
  argument above it gives no better answer.
- **Per-title lists, as before #4010.** Rejected by the owner; not needed either, since the argument
  does not mention the title.

## Approval

**Accepted by the project owner on 2026-12-27.** Asked whether to turn the route on by default, after
seeing the comparison pictures and an explanation of the limits above: "yes, that is a yes".
