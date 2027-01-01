---
kind: adr
status: accepted
date: 2026-12-28
---

# ADR 0042: Shaders read guest memory through a page table when no window covers the address

## Context

A `global_load` reads a 64-bit guest address. prosper binds the memory behind it as a buffer when it
can prove which allocation the address is in (`docs/gpu/FLAT_LOAD_DESIGN.md`). That needs a base that is
a launch argument or a constant.

Programs that walk a pointer structure have none. *Little Nightmares II* `0x500c550000` and
`0x500c580000` and *Little Nightmares III* `0x4186c2200`, `0x4186c8a00` and `0x5010f70000` build and
walk ray-tracing trees: they read node addresses out of an instance buffer, or compute them as
`node << 3`. They are refused, and so is every dispatch whose indirect arguments they write: about 4,300
dispatches in 150 seconds of *Little Nightmares III*.

The addresses are data. No proof will name the allocation.

## Decision

A module may declare the *guest memory table*: read access to all guest direct memory by address.

- **Bindings.** One storage buffer, the directory, names for each 16 KiB guest page the block of physical
  memory it shows and the page in that block. One array of storage buffers holds the 64 MiB blocks that
  some page shows, in the steps that `GuestMemoryImport` already imports. A load looks up its page, picks
  the block and reads the dword (`gpu/memory/guest_memory_table.hpp`).
- **Physical blocks, not mappings.** *Little Nightmares III* maps its memory in about 5,000 pieces that
  are not adjacent physically. An element per mapping would not fit in any descriptor array; an element
  per block is bounded by the console's memory. The array length is part of the module, so it is rounded
  up to a power of two of at least 256.
- **Misses.** An address that is not mapped direct memory gives zero, and the shader notes the address and
  its pc in a third buffer. The host reports the first 32 (`[guest-table-miss]`). There is one note, so of
  many lanes that miss one is named, and its address and pc may come from two of them. When there is no
  table at all, `[guest-table]` says why.
- **Ray tests.** `image_bvh_intersect_ray` and the 64-bit form read their node the same way when the BVH
  descriptor is only known to the shader. The descriptor's box growth, sorting and triangle mode are then
  read from its words.
- **Use.** Only a load that has no proven window uses the table. A proven window stays cheaper: no lookup,
  and the resource is known to the dependency tracking.
- **Ordering.** Before such a dispatch, results that prosper still keeps on the GPU side go home, and
  earlier work has completed. What it can read is unknown, so everything counts as read. Since 2026-12-31
  the GPU copies them (`plan_all_guest_results_home`), ahead of the dispatch in the same submit. On the CPU
  those copies took 40 % of *Metal Gear Solid Delta*'s time: its language menu went from 4.2 to 7.8 fps.
- **Its own outputs.** A program may load what it stored. So every guest buffer that it writes must be
  bound in place too; when one works on a copy, the dispatch is declined. Storage images are not
  checked: they reach guest memory only after the dispatch.
- **Stale inputs.** For the tracking of failed producers such a program has read everything.
- **Loads only**, until 2026-12-31: see "Stores by address" below; 32-bit atomics since 2027-01-01.
- **Devices.** The table needs memory import (ADR 0033). A device without it keeps refusing the program,
  with that reason.

The table is rebuilt when the list of mappings changes, and not per dispatch. Captures leave it out: it is
all of guest memory. A recorded refusal is replayed against a made-up table of one page, which gives the
same module.

### Draws, and reads through a loaded descriptor (2026-12-29)

- **Draws use the same table.** Vertex and pixel programs of *Onimusha* and *Resident Evil Village* load
  by address too. The pass takes the directory and the blocks as ordinary read-only buffers
  (`GuestBlock`, `submit_renderer/draw_resources.cpp`), and results that prosper keeps go home before the
  draw. A draw does not report a
  missed address: the note is a shader write, and a pass that writes nothing is what may read in place.
  A draw through the merged geometry pipeline is still refused, and a capture has no table, so a
  replay leaves such a draw out.
- **A descriptor that the shader chose.** *Onimusha* keeps its descriptors in one buffer and computes which
  to load. The front end then cannot name the memory of the reads behind it. When every way to a buffer
  read brings a descriptor from a wide scalar buffer load, the shader takes base, stride and record count from the
  descriptor's own words and reads through the table. The bound of the descriptor still holds: a read past
  the last record gives zero. Buffers only: an image would need its pixels, not its address.
- **Pointers and descriptors that the program computes (2026-12-30).** `address_loads`
  (`recompiler/rdna2_address_loads`) finds every load whose pointer or descriptor is a number of the
  program's own: moved, spilled to a lane, or put together from parts. Scalar loads, scalar buffer loads
  and `buffer_load_dword*` with such an address go through the table too. A load that supplies part of the
  address must bring what memory holds, or the program is refused: a placeholder there would make a
  plausible, wrong address. Draws get their user registers as numbers for this. Left out: tables inside the
  program itself (`s_getpc_b64`), typed atomics, and texture descriptors.
- **Typed loads (2026-12-31).** `buffer_load_format_*` through such a descriptor needs the format, which is
  in the descriptor too: `ir/lower/loaded_buffer_format` decodes FORMAT and DST_SEL when the shader runs, with
  constant tables made from `rdna2_buffer_format`. A format that function does not translate is
  noted (`GuestTableNote::UnknownFormat`) and reads as zero. *Grand Theft Auto V*'s Fidelity mode needs it.
- **Memory in pieces.** Where a buffer's range is mapped in several physical runs, no single import shows it
  as the guest does. A sparse buffer now does, bound page by page
  (`gpu/memory/guest_memory_mirror_vk.hpp`). It serves windows with a known address; the table does not
  need it.

### Stores by address (2026-12-31)

*Little Nightmares III*, *Metal Gear Solid Δ* and *Uncharted* store through descriptors whose record count
or address only the GPU knows. Such dispatches were dropped.

- **Which stores.** `buffer_store_dword*` through a descriptor that is a number of the program's own, and
  32-bit flat and global stores. The bound of the descriptor holds, inactive lanes store nothing, and an
  address without memory is noted like a missed load. Narrower stores stay refused. 32-bit integer
  buffer atomics through such a descriptor work the same way since 2027-01-01 (*Ninja Gaiden 4* counts
  its visible clusters so); 64-bit, float and conditional ones, and flat atomics, stay refused.
- **What was written.** A dispatch's table has a fourth buffer with a bit for each 4 KiB of the blocks.
  A store sets the bit of its page. When the dispatch has completed, the host announces the marked pages
  under every guest address that shows them (`take_guest_table_writes`), as for any other GPU write.
- **Cost.** The host reads the bits, so the dispatch is waited for. Its other rules are those of a
  dispatch that loads by address.
- **Compute only.** A draw's table has no such buffer, and a draw that stores by address stays refused.
- **Scratch and shared memory behind a flat address.** Unreal's ray traversal keeps its stack in shared
  memory and, for long rays, in scratch. It pushes with one `flat_store_dword`, whose high dword picks the
  window: `0x80000000` for shared memory, `0x70000000` for scratch. It pops with `ds_read_b32` or with
  `scratch_load_dword` at a computed offset. Both windows are served in the shader itself, before the table.
  A lane's scratch is an array of its own, 4 KiB where offsets are computed
  (`StaticScratchLayout::dynamic`).

## Alternatives

- **`buffer_device_address`.** The guest address would still have to be translated: the host cannot place
  an import at a chosen device address. It would replace the descriptor array, not the table, and needs
  another SPIR-V addressing model in every such module.
- **A sparse buffer over the guest's address range.** Works on RADV (a probe bound direct memory at 4 KiB
  granularity). A storage buffer reaches 4 GiB and guest direct memory is spread over far more address
  space, so an array and a lookup are needed all the same. It also adds a queue bind per mapping change.
- **Read the memory on the CPU ahead of the dispatch.** The addresses come from buffers that the GPU wrote
  earlier in the same submit.

## Consequences

- One load costs two table reads and a non-uniform buffer index. The compute programs run a few times a
  frame; a pixel program pays it per pixel.
- Importing a step pins its 64 MiB. Only steps with a mapping are imported, up to three quarters of the
  driver's system heap. *Uncharted* maps more than 10 GiB, and past the limit a program that uses addresses
  cannot run at all; `[guest-import]` says so.
- Dependency tracking treats the dispatch as reading everything. If a title runs many of them, that drain
  is the first cost to look at.
