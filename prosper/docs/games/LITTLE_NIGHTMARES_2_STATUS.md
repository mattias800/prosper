---
kind: status
status: current
---

# Little Nightmares II (`PPSA02154`) — status

Tracker: [#2884](https://github.com/mattias800/prosper/issues/2884). Engine: Unreal Engine 4.
Requested SDK: 8. The tracker holds the rung.

## Where it stops

A default launch loses the GPU late in a 160 s run, and every sampled frame before that is black. The work that hangs
is always compute program `0x417e6ec00`, which walks a tree (LBVH) from each leaf to the root.
prosper refuses the programs that sort the keys of its two trees. Over unsorted keys the parent links contain
cycles, so the walk never ends.

Each of the two sorts alone is enough to hang the walk:

| Tree | Sort program | State |
| --- | --- | --- |
| small (47 groups) | `0x417e69c00`, bitonic | Refused. A test build that compiles it got past the point where the run hung before. |
| large (365 groups, 23,333 records) | `0x417e8bf00`, radix (8-bit digits, 64-bit keys) | **Refused** at pc 64, `s_cbranch_vccz`. |

`0x417e60600` fills the 2,048-word table that `0x417e8bf00` reads, and is refused too (`v_movrels` in
a waterfall loop). `0x417e8bf00` also waits in a loop for the counts of earlier workgroups, so admit
the two together: without that table, or without progress in the earlier groups, the sort itself
could spin.

About 45 more programs are refused with `no image` / `no buffer for computed descriptor`. The guest
reuses descriptor memory as soon as a completion write lands, and prosper publishes those writes
while it still reads the submit. The contract that prevents this is armed only for SDK 13 and later
([#2220](https://github.com/mattias800/prosper/issues/2220)). With `PROSPER_POST_SUBMIT_VISIBILITY=1`,
and nothing else changed, those refusals are gone.

## Ruled out

| Hypothesis | Evidence |
| --- | --- |
| The program that reports the lost GPU (`0x417e80f00`) hangs | It is the first one submitted after the reset. The 2 s fence belongs to `0x417e6ec00`, in three of three runs. |
| Compiling the bitonic sort is enough to keep the GPU | Falsified by a run with it compiled: the walk over the large tree hung, 2044 ms, right after the radix sort was refused. |
| The missing descriptors cause the lost GPU | A run with those refusals gone and the sorts still refused lost the GPU at the same dispatch. |

That unsorted keys make the walk endless comes from a model of the link and walk programs (0 endless
walks for sorted keys, 67 to 97 of 2,962 for unsorted ones), not from a capture of their buffers. A
wrong translation of those two programs is not excluded.
