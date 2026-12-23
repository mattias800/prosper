---
kind: adr
status: proposed
date: 2026-12-23
---

# ADR 0040: Let a quad decide together when a skipped region samples with derivatives

## Context

ADR 0028 route 2 runs a guest Wave64 fragment program on a 32-lane host only when every subgroup vote
is proved independent of the width. ADR 0039 lets a pixel follow its own branch: `Any(P)` becomes
the pixel's own `P`. That splits quads, so ADR 0039 decision 2 refuses implicit-LOD samples and quad
operations in such a region. They need all four pixels of the quad.

**Census** (#5639), one run each on Windows, RTX 4090, `prosper-app`: *Blasphemous 2* (`PPSA13579`) and
*Kena* (`PPSA01802`). With #5645 and ADR 0039's reads in place, *Blasphemous 2* still has five refused
programs. In four of them this is the only obstacle left, and in one *Kena* program too. A
throwaway change to the proof showed that nothing else blocks these five. It did not show that
running them is right, which is what the rule below is for.

## Decision

1. **A third certificate, the quad vote.** For one subgroup vote, `Any(P)` may become
   `Q` = "`P` is true in at least one of the four pixels of my quad", computed with quad operations. All
   four pixels get the same `Q`, so the quad enters the region whole or stays out whole.
2. **A region certified by `Q` may contain implicit-LOD samples and quad operations**, besides what
   ADR 0039 allows. Explicit derivative instructions follow the same rule.
3. **`Q` is used only where the whole quad arrives together.** Every branch around the vote, and every
   branch between the vote and such an instruction, must have a condition that is the same for the
   whole wave, or be a vote that itself uses `Q`. A pixel's own `P` around it refuses the vote.
4. **A pixel with `Q` false needs the same proof as before**: every live value at the merge is the same
   on every path when that pixel's own `P` is false.
5. **A pixel can be inside a `Q` region with its own `P` false.** So the proof of a nested vote must not
   assume that the outer `P` is true, as it may for a per-pixel vote.
6. **Still refused**: writes, atomics, exits and loops in any region, and any read in the else side of a
   two-sided choice that a pixel can newly take.
7. The per-pixel vote stays the first choice. `Q` is tried only for a vote the other certificates refuse.

## Why this is correct

The reference is the same program with its vote left alone on a host with 64-lane fragments.

- **`Q` true.** A quad never spans two waves, so a true `P` in the quad means the wave's vote is true.
  The reference enters the region with all its pixels, so all four pixels do exactly what they do
  there, derivatives included. This also covers a pixel whose own `P` is false.
- **`Q` false.** All four own `P`s are false. If the wave's vote is true the quad skips a region that the
  reference runs. Decision 4 shows that no live value changes. Skipping only removes reads.
- So no pixel runs a read, a sample or a derivative that the reference would not run.
- **Helper pixels** take part in `Q` and enter with their quad. The reference counts them in its vote
  too. Leaving them out could make a helper with `P` true skip a value that a neighbour's derivative
  needs later.

## Consequences

- Up to five more programs are admitted in the two titles above. A real implementation has to confirm it.
- Only programs that are refused today are affected. Hosts with native 64-lane fragments do not take
  this path. AMD is unchanged.
- A device must support quad operations in fragment subgroups. Without them the vote stays refused.
- Enforcement: each of decisions 2 to 6 gets a test with an arm that breaks it. One GPU test samples a
  mipmapped texture behind a quad vote whose `P` differs inside a quad, and compares the pixels with
  the same shader without the branch. Before merge, *Blasphemous 2* and one guarded title run on NVIDIA.

This adds to ADR 0039 decision 2 for the quad vote only. The per-pixel and TRUE certificates do not
change.

## Alternatives considered

- **Allow implicit-LOD samples under the per-pixel vote.** Rejected: pixels at the edge of the mask
  would get undefined derivatives, seen as wrong mip levels or noise along edges.
- **Compute the LOD before the branch and sample with it explicitly.** Rejected for now: the coordinates
  are often computed inside the region, and an explicit LOD loses anisotropic filtering.
- **Keep refusing.** Rejected: the draws are missing from the picture.

## Approval

Proposed. On 2026-12-23 the project owner answered the question whether to draft this change with "we
must absolutely have rules that allow us to implement prosper". That asks for the draft; it does not
accept this text.
