---
kind: status
status: current
---

# Little Nightmares II (`PPSA02154`) — status

Tracker: [#2884](https://github.com/mattias800/prosper/issues/2884). Engine: Unreal Engine 4.
Requested SDK: 8. The tracker holds the rung.

## Where it stands

A 160 s default run reaches the title screen, and its 3D scene is drawn. No draw is lost, and the GPU
survives.

Two compute programs are still refused, `0x500c550000` and `0x500c580000`, about 1,000 dispatches each
in such a run. They trace rays through a two-level tree and follow 64-bit guest addresses that they read
from it (`global_load` through a loaded pointer, an instance record picked at run time). That needs
guest addresses translated on the GPU (ADR 0033, `docs/gpu/FLAT_LOAD_DESIGN.md`).

In one of six runs `0x417e5fc00`, which copies vertices for the trees, was given a buffer in memory that
the guest had not mapped, and was dropped from then on. `[compute]   buffer setup failed` names the
address when it happens again.

The lost GPU of earlier runs came from the programs that build those trees. Each of these fed a tree
walk with links that nothing had written, or with unsorted keys:

- the two sorts and the table one of them reads were refused;
- small memory writes in front of a dispatch were not applied in a submit that only computes, so a sort
  ran with the parameters of another ([#2220](https://github.com/mattias800/prosper/issues/2220));
- `0x417e7c800`, the first pass over a tree of one geometry, was dropped because a descriptor table of
  one record did not count as a single descriptor;
- `0x417e64800`, which refits the boxes, was refused.

`PROSPER_CFG_TRIP_BOUND=100000 PROSPER_CFG_TRIP_BOUND_PHASE=0 PROSPER_CFG_TRIP_BOUND_PROGRAM=0x417e64800`
stops the refit from hanging the GPU while the passes before it are being worked on.

## Ruled out

| Hypothesis | Evidence |
| --- | --- |
| The program that reports the lost GPU (`0x417e80f00`) hangs | It is the first one submitted after the reset. The 2 s fence belongs to `0x417e6ec00`, in three of three runs. |
| Compiling the bitonic sort is enough to keep the GPU | Falsified by a run with it compiled: the walk over the large tree hung, 2044 ms, right after the radix sort was refused. |
| The missing descriptors cause the lost GPU | A run with those refusals gone and the sorts still refused lost the GPU at the same dispatch. |

That unsorted keys make the walk endless comes from a model of the link and walk programs (0 endless
walks for sorted keys, 67 to 97 of 2,962 for unsorted ones), not from a capture of their buffers.
