# Compute in the graphics card's own memory

Issue #5718. Code: `frontends/shared/live/dispatch_device_buffers.hpp`,
`discrete_compute_memory.hpp`, `gpu_retile.hpp`, `gpu_detile_seed.hpp`.

A discrete GPU reaches host memory over PCIe. Bulk copies there are fast; a shader that reads and
writes it word by word is not. So on a discrete GPU a compute shader works on copies in the card's
own memory, and one bulk copy each way moves the bytes. An integrated GPU shares its memory with
the host and keeps the direct binding.

`PROSPER_NO_COMPUTE_DEVICE_BUFFERS=1` is the control arm (guest-visible results are identical). It
puts the shader's buffers, the input of untiling and the row-major input of tiling back in host
memory. The output of tiling and untiling stays in device memory (#5613).

## Rules

- **Buffers.** A cached host buffer keeps a lasting copy with a flag that says whether it matches.
  Other buffers share one block that every dispatch refills. A cached read-only buffer larger
  than `kOnceBytes` gets a copy only when it is used again with its bytes unchanged.
- **One dispatch sees one buffer.** All windows of a cached buffer that the dispatch writes are in
  the same place: the device copy, or host memory when the buffer is larger than `kWritableBytes`.
- **Tiling and untiling** read and write device memory. The tiled bytes go home in one copy.
- **The row-major result stays on the card** when no CPU reads it. `host_reads_row_major_result`
  decides that while the dispatch is recorded. A new CPU reader of `layout_source` has to be added
  there, or it finds a null pointer. The hand-over to the renderer shares one function with it
  (`renderer_takes_cpu_snapshot`) for that reason.
- **A buffer result that repeats is not copied home.** The previous result is kept on the card from
  1 MiB up (8 MiB where the comparison would cross the bus). After one unchanged result the next one
  gets no copy: the comparison writes the 16-byte words that changed to the host buffer as well. So
  the host buffer has to hold the previous result at that point. An unchanged source does not prove
  that: a dispatch that only reads the buffer may have uploaded newer guest bytes in between.
  `result_current` in the buffer cache does.
  `PROSPER_COPY_UNCHANGED_COMPUTE_RESULTS=1` is the control arm.
- **A dispatch that would change nothing is not run** (`dispatch_repeats.hpp`). A shader is a function
  of its program, its constants and the buffers it reaches. When a run left every output as it was, a
  later one with the same program, constants, group counts and buffer contents would do so too. Outputs
  count as contents, so a shader that adds to its output never qualifies. A buffer that the cache keeps
  (from 1 MiB) is compared by `CachedComputeBuffer::generation`, a number that is replaced whenever its
  bytes may have changed; smaller ones by their bytes, up to 1 MiB per dispatch. Everyone who writes to
  a cached buffer has to give it a new number. A skipped dispatch still announces its outputs as
  written and unchanged. Dispatches with images, loads by address, group counts read by the GPU, GDS or
  buffers bound over guest memory always run. `PROSPER_RUN_REPEATED_DISPATCHES=1` is the control arm.
- **An image copied to another by way of a buffer** (`bridged_image_copy.hpp`) uses a buffer on the
  card. An RTX 4090 needs 5.2 ms to write a 3200x1800 stencil plane to host memory and 0.06 ms to
  its own; a depth plane differs far less (0.88 and 0.69 ms).
- **The GPU copies from and to guest memory itself** where the driver imports it (ADR 0033, "Across a
  bus"). The block that a dispatch refills is then filled from the guest's pages, and an output goes
  back there, all in the dispatch's own commands. The CPU neither copies nor waits, so the dispatch can
  be left running. `take_windows_worth_copying` decides per range: outputs up to 32 MiB that usually
  change, and inputs that an earlier dispatch is still writing. Other inputs stay in the buffer cache,
  which knows when there is nothing to copy. The decision comes before the import, which locks memory.
- **A range may be several runs of physical memory.** The guest maps large buffers in pieces that lie
  apart in physical memory, and no shader can be given that. A copy can go run by run
  (`GuestMemoryImport::copy_window`, `for_window_runs`), so such a buffer always gets a place in the
  shared block, before all others. A range that shows one page twice is left to the CPU: which of the
  two copies back would last is not defined. `PROSPER_COPY_SCATTERED_RESULTS_BY_CPU=1` is the control
  arm.
- **Whether an output usually changes** is what `ResultHistory` remembers. A copy by the GPU does not
  tell, and everything made from those bytes is then made again. So a range goes through the CPU until
  a result has changed something, and then one time in 64.
- **Memory pressure.** Device copies are dropped before an allocation is given up.

## Ruled out

- **"A sparse buffer puts scattered guest memory together on NVIDIA as well"**, as
  `guest_memory_mirror_vk.hpp` does on Linux. The driver of an RTX 4090 allows only memory type 1
  (the card's own) for sparse buffers, and imported guest memory has type 2 or 3 (separate probe
  program, 2026-12-31). Hence one copy per run.
- **"Let the GPU copy every output into guest memory."** Kena became 9 to 11% faster, but Dragon Quest
  VII 15 to 17% slower (30.4 to 25.3 and 25.5 to 21.6 fps). Most of its results repeat, and nobody
  noticed any more.

- **"Copies for read-only buffers are enough."** They gave no measurable gain on Kena. The costly
  shaders also write.
- **"Bind device memory that the host can map, and save the copy."** The CPU comparison of a result
  then reads over PCIe and took 44-75 ms per result.
- **"Tiling is slow because it reads host memory word by word."** Half true. The tiling pass of the
  largest Kena program halved in device memory (9.45 to 4.63 ms, 7 and 6 samples), but the time
  spent on storage copies did not fall (496 against 502 ms for the same 804 dispatches), because
  the row-major result now crossed the bus as an extra copy. The gain came once that copy was
  skipped.
