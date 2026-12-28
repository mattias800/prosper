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
- **An image copied to another by way of a buffer** (`bridged_image_copy.hpp`) uses a buffer on the
  card. An RTX 4090 needs 5.2 ms to write a 3200x1800 stencil plane to host memory and 0.06 ms to
  its own; a depth plane differs far less (0.88 and 0.69 ms).
- **Memory pressure.** Device copies are dropped before an allocation is given up.

## Ruled out

- **"Copies for read-only buffers are enough."** They gave no measurable gain on Kena. The costly
  shaders also write.
- **"Bind device memory that the host can map, and save the copy."** The CPU comparison of a result
  then reads over PCIe and took 44-75 ms per result.
- **"Tiling is slow because it reads host memory word by word."** Half true. The tiling pass of the
  largest Kena program halved in device memory (9.45 to 4.63 ms, 7 and 6 samples), but the time
  spent on storage copies did not fall (496 against 502 ms for the same 804 dispatches), because
  the row-major result now crossed the bus as an extra copy. The gain came once that copy was
  skipped.
