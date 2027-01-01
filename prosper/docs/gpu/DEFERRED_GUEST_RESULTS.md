# Compute results that stay with the GPU

A compute dispatch writes guest memory. prosper used to copy every result back to guest memory as
soon as the dispatch had finished. Almost nobody reads those copies. This page describes the rule
that replaced the copy, why it is safe, and what is left.

Code: `src/host/memory/deferred_guest_result.{hpp,cpp}` (which bytes live where),
`src/host/platform/hidden_pages.{hpp,cpp}` and `hidden_pages_win.cpp` (what the operating system does
for it),
`defer_retiled_result` in `frontends/shared/live/live_compute.cpp` (the producer),
`frontends/shared/compute/kept_guest_inputs.hpp` and `frontends/shared/live/guest_source_read.hpp`
(the consumers).

## What was measured

`PROSPER_GPU_RESULT_READ_CENSUS=1` guards each written range and records who touches each page before
the next result replaces it. It reads a result from a side thread as a self-test, so a census that
cannot see readers says so.

| Title, run | Written back | Read by nobody | Read only by prosper | Read by guest code |
| --- | --- | --- | --- | --- |
| Kena, boot to title, 170 s | 23.0 GiB | 64 % | 36 % | under 0.1 % |
| GTA V, prologue in Performance mode, 420 s | 39.6 GiB | 98 % | 2 % | under 0.1 % |
| Dead Cells, boot and menu, 200 s | 16 MiB | 99 % | - | under 1 % |

The percentages are of the bytes whose range was written again before the run ended. The guest
stored into 7 MiB (Kena) and 8 MiB (GTA V) of them. In GTA V the largest range is a 31.9 MiB image,
written 267 times and never read.

## The rule

1. The dispatch's fence signals. The result is in mapped host memory, in guest layout.
2. Instead of the copy, every guest page of the range is made inaccessible (`PROT_NONE`,
   `PAGE_NOACCESS`), through
   every guest mapping of the same physical memory. The mapped buffer is kept alive.
3. The first load or store of a hidden page faults. The handler copies the touched part (64 KiB, then
   doubling to 4 MiB for a reader that goes on) and opens those pages.
4. If the next result for the range arrives first, the old one is dropped without a copy.

Bytes beside the result on a partly covered page are never touched: such pages are written at once.

## Who may read what, and when

- **Guest code and prosper's own code** may load and store any guest address at any time, on any
  thread. The fault makes it good. The copy goes through a second way to the memory (`pwrite` on
  the backing file, on Windows another view of the section), so no guest mapping
  opens before the bytes are there and no thread can see half a copy.
- **The kernel** answers `EFAULT` for a hidden page instead of faulting (Windows:
  `ERROR_NOACCESS`). Code that passes a guest
  buffer to a system call holds a `GuestBufferInKernel` for the call. It brings the bytes home and
  makes results that arrive during the call go the eager way. Where the kernel stores into the
  buffer, `KernelWritesGuestBuffer` also tells the write watch. All such calls are listed below.
- **A permission question** (`guest_readable`, `guest_writable`) is answered from the guest's own
  protection, not from the hidden page's. That takes two questions, one to the operating system and
  one to the kept results, and a page may open or close between them. Both events advance the mapping
  generation, so "no" is only believed when the generation did not move meanwhile.
- **GPU capture, frame bundles and snapshot seeds** read guest memory with ordinary loads or through
  `guest_memory_copy`, which brings bytes home first. They see the same bytes as before.

## System calls on guest buffers

Every place where prosper lets the host kernel, or a library that may call it, work on a guest
buffer. A new one belongs in this table.

| Call | Where | Covered by |
| --- | --- | --- |
| `read`, `pread`, also for asynchronous reads | `read_full`, `hle_file.cpp` | `KernelWritesGuestBuffer` |
| `readv`, `preadv` | `hle_file.cpp` | one `GuestBufferInKernel` per buffer, watch told beside it |
| `write`, `pwrite`, `writev`, `pwritev` | `write_full` and `iovec_in_kernel`, `hle_file.cpp` | `GuestBufferInKernel` |
| `fread` | `hle_file.cpp`; `sceSaveDataLoadIcon`, `savedata.cpp` | `KernelWritesGuestBuffer` |
| `fwrite` | `hle_file.cpp`; `sceSaveDataSaveIcon`, `savedata.cpp` | `GuestBufferInKernel` |
| `getentropy` (random device) | `device_fill_guest`, `hle_file.cpp` | `KernelWritesGuestBuffer` |
| `process_vm_writev`: APR reads, APR address writes | `hle_file.cpp`, `hle_kernel_mem.cpp` | `KernelWritesGuestBuffer` |
| `process_vm_readv`, `process_vm_writev` | `guest_memory_copy.cpp` | brought home; held open for a second try if the copy fails |
| `process_vm_readv` in diagnostics | GPU timeline, memory search, APR and audio dumps | `GuestBufferInKernel`, or brought home |
| `pwrite` of a GPU write behind the views | `hle_kernel_mem.cpp` | brought home; results arrive on the same thread |
| `mprotect`, `VirtualProtect` | the protection functions of `hle_kernel_mem.cpp` | `GuestBufferInKernel` |
| `ReadFile`, `WriteFile` on Windows | `hle_file.cpp` | as the POSIX call they stand for |
| `futex` wait on a guest word | `sceKernelWaitOnAddress` | `call_with_results_home`: brought home and asked again on `EFAULT` |
| `write` to the probe pipe | `guest_readable` | the kept results are asked too |
| `fwrite` of guest data in dumps | texture, AJM, PCM and video dumps | `GuestBufferInKernel` |

Not covered, because nothing but a diagnostic is lost: dumps of shader code (no compute result lands
there), the crash handler's probes, and `printf` with a very long `%s`, where some C libraries hand
the string to the kernel in one piece. (`puts` measures its text first, which opens every page.)

Looked at and found without a guest buffer: `stat`, `readlink`, `getdents64`, `getcwd`, sockets (not
implemented), clocks, `ioctl` and entropy for `sceRandomGetRandomNumber`: they use prosper's own
buffers, and prosper copies path names before it opens them. FFmpeg, the ATRAC9 decoder and SDL take
guest data with ordinary loads in this process, which may fault.

A call that was forgotten is announced: when a file call returns `EFAULT`, or the guest
asks for `errno` and finds it, while results are kept, prosper prints a `[guest-results]` line at once. The line may also mean that the
guest passed a bad pointer. A forgotten call whose failure the guest reads another way, for example
from `ferror`, is not announced.

## Ordering

- A result is registered before the submit thread goes on to labels or end-of-pipe writes, and those
  land when all earlier GPU work is complete. So when the guest sees "done", the bytes are either
  home or one plain copy away. Only a guest that reads ahead of "done" can find a result that is
  still being made; see *Dispatches that nobody waits for*.
- The fault handler takes one lock, and nothing under that lock allocates, prints, or touches guest
  memory. A guest thread can fault while it holds any host lock, malloc's included, so the handler
  may need none of those. All tables have a fixed size and live in static storage. When a table is
  full, the result is written back at once.
- The lock holds signals back on its thread, so no handler can run on top of the holder. A wait is
  bounded, and one that takes longer than 2 s is announced (`gpu_completion.cpp`).
- The write watch's lock and HLE's mapping lock are taken before this one, never after.
- Several threads may read one hidden page at once. One opens it, the others find it open and try
  again. A thread that keeps faulting on one address is only taken for a crash when no page changed
  its protection between the faults.
- The handler calls no Vulkan. Buffers whose last byte went home are released later, on the thread
  that owns the compute device.
- Unmap, remap and protection changes bring the range home before they take effect. When the host
  refuses an unmap or a replacement, the views are entered again. Physical memory
  that is released and zeroed drops its result. A mapping made later brings home what it shows.
- **Write watches** protect the same pages. While a page is hidden, the watch's wish (read-only or
  not) is only recorded; opening the page applies it. So a watched page comes back read-only and the
  next guest store is still seen. A kept result counts as a device write, a fault for a read does not
  count as a write.

- **Hidden pages and the GPU.** Page protection means nothing to the GPU. Where guest memory is
  imported (ADR 0033), a dispatch that works on it in place first needs the kept bytes there: the CPU
  brings them home, or the GPU copies them (next section).

## Dispatches that nobody waits for

A dispatch whose results stay with the GPU, or are written in place, is submitted and the submit
thread goes on (`PROSPER_NO_COMPUTE_CHAINING=1` waits for each one, as before; #3948).

- Every such dispatch has a number. Its last command writes the number into a word that the CPU can
  read (`src/host/memory/gpu_completion.hpp`). Waiting is reading that word, so a fault handler may
  do it: no Vulkan, no lock of the driver.
- The next work on the queue is ordered by a barrier at the end of each dispatch, so the GPU waits
  for nobody and the CPU does not have to know what depends on what.
- The CPU waits where it reads: a kept result (`GuestResultView::wait`), guest memory that is
  written in place (`guest_readable`, `await_pending_gpu_writes`), and everything outstanding ahead of
  a DMA copy or a resource write that lands on the submit thread (`retire_submitted_work`). A draw
  needs no such wait: the queue puts it behind the dispatches, and what the CPU reads for it is waited
  for as above. `guest_mapped_readable` is the question without the wait, for
  a range that only the GPU will read.
- **The GPU brings a kept result home** when a later dispatch works on those pages in place
  (`gpu_home_copies.hpp`). The copies are planned and recorded first. Then all pages are promised in
  one step (`promise_guest_results_home`) and the dispatch is submitted at once: from the promise on,
  whoever touches one of the pages holds the handler's lock and waits for that dispatch, so nothing in
  between may need that lock. If the submit fails, the CPU does the copies. The pages stay closed
  until somebody touches them, who then finds the memory as it is. If the dispatch also writes there,
  the kept bytes no longer count as the contents, and a lookup does not find them.
- A wait gives up after 12 s and says so. The GPU has hung by then, and the waiting thread may be the
  one that would have noticed; other threads wait 20 s for the handler's lock.
- **The smallest mip levels are stored in place** (`tail_store_in_place.hpp`). They share one 64 KiB
  block, so a kept result for one of them would cover the bytes of the others. The GPU writes the
  texels of the level into the guest's block and nothing else, and reads such a level from there too.
  Only where guest memory is imported; elsewhere the CPU stores it.
- **A volume that the renderer drew goes home on the GPU, too** (`volume_store_in_place.hpp`), when a
  reader needs its bytes: image, buffer, re-tiling shader, guest memory. Where later data owns a part,
  only the volume's own parts are copied.
- **On shared memory the GPU stores every whole result in place** (`prepare_tiled_store`,
  `prepare_linear_store`; `PROSPER_NO_TILED_STORE_IN_PLACE=1` keeps results aside as before). There the
  window onto guest memory is as fast as any other, so nothing is kept, hidden or copied home. A
  discrete GPU keeps results aside: its window goes over the bus.
  - No protected page shows who touches such a result. Inside prosper every reader therefore asks
    `guest_readable` or calls `await_pending_gpu_writes`, and the guest waits for its label, as it does
    on the console.
  - No CPU copy of such a result is taken: the bytes may not be there yet, and the old ones would later
    pass for the result.
  - An image whose export rested on its hidden pages gets a write watch from its next store on, once a
    draw of a later submission asked for it in vain (`wanted_by_later_submissions`).
  - `[guest-reads]` at exit names the source lines that waited, longest first. A caller that only asks
    whether memory is mapped belongs on `guest_mapped_readable`: one such question held up Kena's draw
    workers for 3 ms per frame.
  - A reader of compression metadata need not wait while the GPU clears it: `known_fills` has the value
    that the dispatch stores, and the metadata of an image that a dispatch stored into is reset by the
    GPU as well (`metadata_reset_in_place.hpp`). `PROSPER_NO_KNOWN_FILLS=1` reads it back as before.
  - A `DMA_DATA` copy waits for what writes its source and what uses its destination
    (`retire_work_before_copy`), and for drawing only if a render target holds the source.
- Buffers, images and kept results that a dispatch uses live until it is complete. At most 16 are
  outstanding.
- A dispatch is waited for as before when the CPU has to read or compare its result, when it writes
  a buffer by way of a copy in card memory that the GPU cannot bring to guest memory itself
  (`COMPUTE_IN_CARD_MEMORY.md`), or when its workgroup counts come from the GPU.
- The exit line `[compute-waits] N dispatches were not waited for. Waits later on: ...` names what was waited
  for after all, and `[kept-result-copied]` names the bindings whose kept bytes the CPU had to copy.

## Labels and drawing that nobody waits for

The guest learns that work is done from labels, end-of-pipe writes and flips. The submit thread used
to wait for the GPU before it queued one. Now the write waits instead (#3948).

- **A queued write remembers the number of the last work submitted before its submit ended**
  (`PendingMemoryWrite::after`). The thread that lands writes sleeps until the GPU has reached it.
  Writes still land one at a time and in order. A write that lands at once, on the submit thread
  (`lands_at_once`), waits there as before.
- **Drawing has numbers too.** The last command of a batch writes the next number, like a dispatch
  does. Up to 4 batches run beside each other (`kMaxDeferredBackendSubmissions`). A batch that could
  not get a number is waited for before anything else happens.
- **What earlier batches use stays alive.** Their pipelines, targets, textures and layouts are thrown
  out of a cache only when it is full, and the batches are finished first (`may_evict`).
- **A small drawn target goes to guest memory on the GPU** (`small_target_written_by_gpu`), one copy
  per texel, where guest memory is imported. The CPU does it, with a wait, elsewhere, and where it
  has the texels already.
- **Another thread that lands labels is no reason to finish the GPU's work.** Ahead of resource writes
  the submit thread waits for a write that is landing, and for the GPU only when a resource write is
  queued that can land now (`renderer_write_can_land`). One that shares its bytes with a queued label
  lands together with the label. Kena clears every label with a 4-byte fill right before the packet
  that sets it, about 50,000 times in 100 s, and used to finish all GPU work for each run of them.
- **A store by the CPU into guest memory waits for the GPU work that uses the same memory in place, and
  for nothing else** (`retire_work_that_uses`): a fill program that prosper runs itself, a
  `WRITE_DATA` or `DMA_DATA` that lands, a layer that goes home. Every window onto guest memory is noted
  by its physical pages (`src/gpu/memory/in_place_use.hpp`). The work that binds it has no number yet, so
  the note gets one between two ordered operations (`settle_in_place_use`), where everything recorded is
  submitted. A store that meets a use without a number finishes all work, as does one into memory that
  is not direct memory.
- **Known limit:** a shader of the next submit that reads a label itself, or bytes of a `WRITE_DATA`
  that overlaps one, can still see the old value, because the write lands when the GPU is done and not
  before the next submit starts. Label waits and DMA sources do see it. The submit thread waits for the
  GPU less often than it did, so an earlier submit's label is more often still queued at that point.
- Work that was numbered but never ran counts as done only after everything before it
  (`gpu_work_never_ran`).
- Control arms: `PROSPER_WAIT_AT_SUBMIT_END=1` (all of this off), `PROSPER_SMALL_TARGETS_BY_CPU=1`,
  `PROSPER_WAIT_AT_PARSER_STALLS=1` for the dispatches ahead of a parser stall, and
  `PROSPER_WAIT_BEFORE_PRIVATE_WRITES=1` for writes that land together with a label, and
  `PROSPER_CPU_STORES_WAIT_FOR_ALL=1` for stores by the CPU.

Measured on Windows (RTX 4090, `prosper-app`, `--present-mode immediate`), `PROSPER_WAIT_AT_SUBMIT_END`
off against on, switched every 3 s within one run, flips per second new / old, median of the pairs:

| Run | New / old | New faster in |
| --- | --- | --- |
| Kena, menu and first scene | 1.03, 1.07 | 5 of 5, 5 of 7 pairs |
| The same, prosper held to 8 of the 24 processor threads | 1.11, 1.04 | 6 of 6, 4 of 7 pairs |
| Dragon Quest VII, gameplay | 1.00 | 10 of 21 pairs |

Flips show as many pictures as before (0.99 to 1.00 per flip in both arms). The waits before
layers went home came to less than 1 ms per run.

`PROSPER_WAIT_BEFORE_PRIVATE_WRITES` off against on, measured the same way: Kena 1.11 and 1.03 (ahead in
5 of 7 and 6 of 7 pairs), Dragon Quest VII 1.00 (6 of 16). Kena's submit thread waited 85 instead of
330 ms per 3 s in the menu, and about 250 instead of 430 ms in the first scene. What remains is ahead of
4-byte `DMA_DATA` fills and 256-byte `WRITE_DATA` packets that do land there, which the CPU stores
(`[submitted-work]`, "writes of the command stream").

## A run of dispatches that write one image

A kept result still costs a copy of the whole image out of card memory, however little the dispatch
stored. Kena loads its first level with 338 dispatches in a row that each store about 0.02 % of one
256 MiB volume (#5775). So when the next dispatch writes the same image again, the image is left in the
compute image cache, and only the last one of the run writes it to guest memory.

- **The executor decides** (`src/gpu/execute/result_handover.hpp`), because it knows what comes next. It
  prepares the next dispatch before the current one has run, and compares the two. They must be the next
  operation of the stream, one program compiled to one module, with the image under the same descriptor.
  No other resource of either may overlap the image, and nothing that the preparation read may be
  something the current dispatch writes. Any other pair is prepared again in its turn, as before.
- The two share a `ResultHandover`. The first sets `left` when it has kept an image from guest memory.
  The second sets `taken` when it has reached the GPU, and answers for the image from there on.
- **When the second one cannot take the image** it is refused before it reaches the GPU. The executor
  then runs the first one again with no group at all, which writes the image to guest memory and does
  nothing else, and gives the second one another turn.
- Until the image is taken, its cache entry is pinned and marked `newer_than_guest_memory`. What the
  entry knows about its contents describes guest memory, so the last dispatch may still find that its
  result is what guest memory holds already, and copy nothing.
- Between two dispatches of a run guest memory holds the older image. The guest cannot tell: nothing
  has said that the first one is done.
- Images from 1 MiB, outside a mip tail. A compressed image (Kena's volume is one) is left only while its
  control bytes all say "not compressed" already, because a write to guest memory sets them to that.
  Not while a frame is being captured.
- If that write fails too, the result is lost and reported like that of any dispatch that failed. The
  image is dropped at the next dispatch, which starts from guest memory.
- The exit line is `[compute-left]`. `PROSPER_WRITE_BACK_EVERY_DISPATCH=1` is the control arm.

## Lifetime and memory

The buffer that holds the only copy belongs to the result until its last byte has gone home or has
been replaced. Results may hold 1 GiB of host memory; above that the oldest go home first. When the
backing file refuses bytes (the machine is out of memory), prosper says so at once. A lost
device does not matter: finished results are in mapped memory, which stays readable. Before the
device is destroyed all results are brought home and no more are taken.

## Hosts and GPUs

| Host | What happens |
| --- | --- |
| Linux | As above |
| Windows | As above, while the fault helper runs (`src/host/platform/off_stack_faults.hpp`): it keeps the exception frame off the guest's red zone. Without it, or on private memory that stands in for the section, results are written back at once. If the helper dies, all pages open and no result is kept any more. A fault costs 30 to 120 µs, because the debugger stops the whole process |
| macOS | Written back at once: no second way to the memory has been tested there |

On a **discrete GPU** the retile shader writes device memory and one `vkCmdCopyBuffer` moves the
result to the mapped buffer (#5618). That copy still happens for every result; only the CPU copy
after it is deferred. Dropping it too means a fault must wait for a Vulkan copy. That is a separate
step: the handler would hand the request to the submit thread and wait, which is only allowed when
the faulting thread is not that thread and holds none of its locks.

## Why page protection and not protection keys

The census uses protection keys because they tell threads apart. The product does not: keys need
hardware that not every host has, new threads and signal handlers have their own rights, and
`process_vm_readv` ignores them, so a missed reader would get old bytes silently. With `PROT_NONE` a
missed reader fails loudly.

## Consumers

`find_deferred_guest_result` answers when one result covers the whole asked range and nobody has
opened any of it. It gives a pointer to the bytes and a version number that is never used twice. The
bytes are in guest layout, so another format or tiling of the same memory reads them exactly as it
would read guest memory.

- **Reading.** A dispatch's image inputs and a texture's guest bytes come from the kept result.
  Nothing is copied home for prosper itself.
- **Knowing that nothing changed.** A cached compute image or decoded texture remembers the version
  it was made from. While the range still answers with that version, the pixels are exactly current:
  no byte compare, no snapshot copy and no write watch. As soon as somebody opens a page the version
  is gone, and the next use fills the image again. The error is always an extra upload, never old
  pixels.
- **The number decides alone.** The write journal and the write watch know guest addresses. The same
  memory can be written through another address, and then both still say "unchanged". So while a range
  answers with a version, a cached picture with another version is old, whatever they say.
- **The same bytes under a new name.** Two passes often take turns on one memory range, so a texture
  reads the same bytes every frame while the number changes every time. An image therefore keeps hold
  of the result it was filled from and compares before it is filled again (16 MiB: about 1.5 ms
  against 20 ms for the upload). A dispatch that writes the image drops that hold.
- **Partial overlap.** A range that only partly belongs to one result gets no answer. The reader loads
  guest memory and the fault does the rest. The exit line counts these.
- **Mip chains** of sampled images are read through the guest's addresses, because the further levels
  lie beside the described one.

A store by prosper that replaces every byte of a range announces that
(`guest_write_watch_notify_host_overwrite`), so the old result is forgotten instead of being copied
home first.

## Linear images

A linear storage image's result waits for its reader too. It needs no tiling shader, only a copy from
the finished image into the buffer that waits (`record_linear_result`). An array, an image with a
guest row pitch of its own, or one below 17 pages is still written back at once.
`PROSPER_NO_GPU_LINEAR_RESULT=1` is the control arm.

## Exit line

`[guest-results]` is printed at every exit: bytes written back at once, bytes kept, bytes never read,
bytes still kept, the most host memory held, and bytes copied on demand per reader. A second line
gives the number, size and time of the page protection calls (including the write watch's, which go
the same way while results are kept), the faults, and the lookups that met
only part of a result.

`PROSPER_NO_DEFERRED_GUEST_RESULTS=1` writes everything back at once. It is the control arm for
measurements, and #5651 says when it is removed.

## What it saves

Time was measured with both arms in one process, switching every 4 guest flips, because the machine
was busy and separate runs differed by up to 1.9x in work this change does not touch. The first flip
after a switch is left out, and so are flips of level loading. AMD integrated GPU, `prosper-app`,
compute time per flip in ms, mean:

| Scene | Flips on / off | Writeback on / off | GPU wait on / off | All compute on / off | 95 % interval of the difference |
| --- | --- | --- | --- | --- | --- |
| Kena, title screen | 27 / 29 | 64 / 167 | 133 / 144 | 441 / 635 | -432 to -33 |
| GTA V, prologue gameplay | 22 / 24 | 26 / 51 | 120 / 118 | 219 / 246 | -55 to -2 |

Kena's medians are 403 and 524 ms of compute and 1078 and 1206 ms of wall time per flip. The means of
the wall time say little, because single flips take many seconds. Page protection took 9 ms per flip
with the rule on and 24 ms with it off, the write watch's own changes included. A second run gave
348 and 456 ms of compute (41 / 42 flips, interval -163 to -48).

Bytes over a whole run with the rule on (Kena 150 s, GTA V 262 s):

| Title | Copied at once | Kept | Of those never read | Copied home on demand | Page protection |
| --- | --- | --- | --- | --- | --- |
| Kena | 5.4 GiB | 9.9 GiB | 9.5 GiB | 25 MiB | 18,542 calls, 741 ms, 31 faults |
| GTA V | 4.0 GiB | 13.7 GiB | 13.4 GiB | 120 MiB | 1,692 calls, 115 ms, 90 faults |

On Windows (RTX 4090), one Kena run to the title screen kept 26.1 GiB of 33.2 GiB, and 23.8 GiB of
that was never read. 1.4 GiB went home on demand, nearly all of it for draws, in 1,110 faults.

## Ruled out

- **"Page tracking alone makes kept results pay on Windows"**: falsified. In the first run the submit
  thread read 24,367 of 24,372 MiB home at once. The compute cache took a full private copy of every
  exportable result, a workaround from before Windows could track pages. It now does so only without
  the fault helper.

- **"Taking the waits for labels away is enough"**: falsified for Kena (#3948). With one drawing batch at
  a time the submit thread waited for that batch instead, and the frame rate stayed the same.

- **"The GPU should store `DMA_DATA` fills and `WRITE_DATA` itself, so that nobody waits ahead of
  them"** (#3948): not worth it. With that wait left out altogether (unsafe, only to find the ceiling;
  same method as above) Kena ran 1.04 and 1.00 times as fast, ahead in 4 of 6 and 3 of 7 pairs, and
  Dragon Quest VII 1.00. The time goes into preparing draws and dispatches on the CPU (#5785).

- **"The guest needs the bytes back after a dispatch"**: falsified for Kena and GTA V by the census
  above; guest code read under 0.1 % of them.
- **"Kept memory is slow to read"** (suspected when image setup got slower with kept results):
  falsified by a benchmark on an AMD integrated GPU. A read of 16 MiB takes 1.7–2.4 ms from a reused
  result buffer and 2.1–4.1 ms from guest pages. The real cause was the new name for equal bytes, see
  Consumers.
- **"The memory pool is too small for kept results, and that makes image setup slower"**: not
  supported. Kena's title screen does push the pool over its 640 MiB: 2.3 allocations per flip are
  freed. Letting the pool keep as much more as kept results ever held brought that to 0.9, but setup
  with the rule on stayed the same relative to off (0.95 before, 0.93 after), for about 450 MiB more
  memory. An earlier run did show slower setup with the rule on (287 against 240 ms); it did not
  come back, and its cause is not known.
- **"Separate runs of the two arms show the gain"**: falsified on a shared machine. Three Kena pairs
  gave 1474/1469, 1140/1223 and 1765/1149 ms per flip (on/off). In the last one, programs that write
  no image were 1.9 times slower too.
