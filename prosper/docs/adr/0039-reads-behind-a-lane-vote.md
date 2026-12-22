---
kind: adr
status: accepted
date: 2026-12-22
---

# ADR 0039: Allow reads in a skipped region when each pixel follows its own branch

## Context

ADR 0028 route 2 runs a guest Wave64 fragment program on a 32-lane host only when every subgroup vote
is proved independent of the width. For a skip around masked-off work, the merged certificate
replaces `Any(P)` with TRUE. Every pixel then runs the region, so the certificate has to rule out
memory reads there. ADR 0037 decision 4 records that as the working default (option A) and leaves a
narrow option B open, in which reads would run for pixels the console had masked off.

Issue #5580 adds a second certificate: `Any(P)` becomes the pixel's own `P`. A pixel with `P` true
agrees with its wave. A pixel with `P` false may skip, once every live value at the merge is proved
the same on every path. It never enters the region.

**Census**, Evergate (`PPSA01885`), Windows, RTX 4090, `prosper-app`, 185 s on a route that reaches the
first tutorial room, #5577 branch: five fragment programs were still refused. One has no reads in any
region. For three, the only thing left is reads in a skipped region: one buffer read in two programs,
and 21 and 4 buffer reads and explicit-LOD samples in the third. The fifth is a dispatcher
(`OpSwitch` in a loop) and is not covered here. This is one title. The run used the #5577 branch before
it merged as `4c475c201`. A second run with the #5580 certificate (PR #5586 at `323dafc81`, 229 s) admitted
the program without reads and still refused the other four.

## Decision

1. **A one-arm skip certified by the per-pixel rule may contain reads**: loads from read-only buffers
   and images, and samples with an explicit LOD. A pixel whose own `P` is false does not run them, so
   no read runs that the console would have skipped.
   This includes the guest's scalar loads. The console runs those for the whole wave, so a skipping
   pixel now misses one that its wave performed. That is allowed only because the same proof covers
   it: a loaded value that is still live at the merge differs between the two paths and refuses the
   vote, so a skipping pixel can only miss a value it never uses.
2. **Still refused in any region**: writes, atomics, exits, loops, derivatives, implicit-LOD samples
   and quad operations. The region becomes per-pixel control flow, where derivatives are undefined.
3. **Still refused in either side of a two-sided choice that is not itself inside such a skip**. Pixels
   that are off can newly take the else side, so a read there would be an extra read.
4. **A two-sided choice inside a certified skip may contain reads** when only pixels with the mask on
   can reach it, because each of them then takes the same side as on the console.
5. **The TRUE certificate does not change.** It still admits no reads, so ADR 0037's option B, extra
   reads for masked-off pixels, stays unadopted.

This amends ADR 0037 decision 4 for the per-pixel certificate only. It changes no accepted text.

## Consequences

- The three Evergate programs above are expected to be admitted. A throwaway prototype proved their
  skips; the real implementation has to confirm it.
- Only programs that are refused today are affected. Hosts with native 64-lane fragments do not take
  this path.
- Enforcement: each condition above gets a test with an arm that breaks it, plus a run of Evergate and
  a guarded title on NVIDIA before merge.

## Alternatives considered

- **Option B of ADR 0037** (run the reads for masked-off pixels and prove the results unused). Rejected
  for these programs: it needs range and definedness proofs for each read, and does extra GPU work.
- **Keep refusing.** Rejected: the draws are missing from the picture, and the proof needs no new
  assumption about reads.

## Approval

**Accepted by the project owner on 2026-12-22**, in answer to whether the rule change in PR #5583 was
approved: "yes, of course". The note on scalar loads in decision 1 and the second run in the context
were added when the acceptance was recorded; neither changes what is allowed.
It unblocks admitting reads under decisions 1 and 4.
