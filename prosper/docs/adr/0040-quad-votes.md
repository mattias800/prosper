---
kind: adr
status: proposed
date: 2026-12-23
---

# ADR 0040: Let a quad decide together when a skipped region samples with derivatives

## Context

ADR 0028 route 2 runs a guest Wave64 fragment program on a 32-lane host only when every subgroup vote
is proved independent of the width. ADR 0039 lets a pixel follow its own branch: `Any(P)` becomes the
pixel's own `P`. That splits quads, so ADR 0039 decision 2 refuses implicit-LOD samples and quad
operations in such a region. They need all four pixels of the quad.

**Census** (#5639), one run each on Windows, RTX 4090, `prosper-app`: *Blasphemous 2* (`PPSA13579`)
and *Kena* (`PPSA01802`). With #5645 and ADR 0039's reads in place, five refused programs remain in
*Blasphemous 2*. In four of them this is the only obstacle left, and in one *Kena* program too. The
counts come from running a throwaway change to the proof on the dumped modules, not from a new game
run. It showed that nothing else in the proof blocks these five. It did not show that running them is
right, which is what the rule below is for.

## Decision

1. **A third certificate, the quad vote.** For one subgroup vote, `Any(P)` may become `Q` = "`P` is
   true in at least one of the four pixels of my quad", computed with quad operations. All four pixels
   get the same `Q`, so the quad enters the region whole or stays out whole.
2. **A region certified by `Q` may contain implicit-LOD samples and quad operations**, besides what
   ADR 0039 allows. Explicit derivative instructions follow the same rule.
3. **`Q` is used only where the whole quad arrives together.** Every branch around the vote, and every
   branch between the vote and such an instruction, must have a condition that is the same for the
   whole wave, or be a vote that itself uses `Q`. A pixel's own `P` around it refuses the vote. `Q` is
   also refused when a kill, demote, terminate or early return can run before the vote or before such
   an instruction, because it can remove a pixel from the quad.
4. **The module must keep quads together after they split.** A finished per-pixel branch in front of
   the vote or such an instruction can leave a quad apart. So a module that uses `Q` declares
   `MaximallyReconvergesKHR`, and `QuadDerivativesKHR` so that derivatives are taken over the quad. A
   device without either keeps the vote refused.
5. **A pixel with `Q` false needs the same proof as before**: every live value at the merge is the
   same on every path when that pixel's own `P` is false. A value is live when any pixel of the quad
   can use it, also through a neighbour's derivative. A later rule that narrows liveness must keep
   this.
6. **A pixel can be inside a `Q` region with its own `P` false.** So the proof of a nested vote must
   not assume that the outer `P` is true, as it may for a per-pixel vote.
7. **Still refused**: writes, atomics, exits and loops in any region, and any read in the else side of
   a two-sided choice that a pixel can newly take.
8. The per-pixel vote stays the first choice. `Q` is tried only for a vote the other certificates
   refuse.

## Why this is correct

The reference is the guest's own 64-lane wave, with its helper pixels counted in the vote. It is not
`subgroupAny` on a 64-lane host: Vulkan lets a driver leave helpers out of that.

- **`Q` true.** A quad never spans two waves, so a true `P` in the quad means the wave's vote is true.
  The reference enters the region with all its pixels, so all four pixels do exactly what they do
  there, derivatives included. Decisions 3 and 4 make sure all four are present. This also covers a
  pixel whose own `P` is false.
- **`Q` false.** All four own `P`s are false. If the wave's vote is true the quad skips a region that
  the reference runs. Decision 5 shows that no live value changes in any of the four, so no later
  derivative changes either. Skipping only removes reads.
- So no pixel runs a read, a sample or a derivative that the reference would not run.
- **Helper pixels** take part in `Q` and enter with their quad. The reference counts them too. Leaving
  them out could make a helper with `P` true skip a value that a neighbour's derivative needs later.

## Consequences

- Up to five more programs are admitted in the two titles above. A real implementation has to confirm
  it.
- Only programs that are refused today are affected. Hosts with native 64-lane fragments do not take
  this path. AMD is unchanged.
- A device must support quad operations in fragment subgroups and both modes in decision 4. Without
  them the vote stays refused.
- Enforcement: each of decisions 2 to 7 gets a test with an arm that breaks it, including a kill
  before the vote and a finished per-pixel branch between two quad votes. One GPU test samples a
  mipmapped texture behind a quad vote whose `P` differs inside a quad, and compares the pixels with
  the same shader without the branch. Before merge, *Blasphemous 2* and one guarded title run on
  NVIDIA.

This adds to ADR 0039 decision 2 for the quad vote only. The per-pixel and TRUE certificates do not
change.

## Alternatives considered

- **Allow implicit-LOD samples under the per-pixel vote.** Rejected: pixels at the edge of the mask
  would get undefined derivatives, seen as wrong mip levels or noise along edges.
- **Compute the LOD before the branch and sample with it explicitly.** Rejected for now: the
  coordinates are often computed inside the region, and an explicit LOD loses anisotropic filtering.
- **Keep refusing.** Rejected: the draws are missing from the picture.

## Approval

Proposed. On 2026-12-23 the project owner answered the question whether to draft this change with "we
must absolutely have rules that allow us to implement prosper". That asks for the draft; it does not
accept this text.
