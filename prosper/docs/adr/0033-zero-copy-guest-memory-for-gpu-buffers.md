---
kind: adr
status: proposed
date: 2026-10-07
---

# ADR 0033: Read guest buffers in place on the GPU instead of copying them

## Context

The PS5 GPU reads buffers straight out of unified memory. prosper's Vulkan renderer cannot: every
buffer a draw or dispatch reads is first copied by the CPU into Vulkan-owned memory, and a cached
copy is re-validated by reading the guest bytes again. Vulkan has two standard ways to avoid that
copy, and prosper uses neither: a grep of `src/`, `frontends/` and `tests/` for
`external_memory_host`, `HostPointer`, `minImportedHostPointerAlignment` and
`BufferDeviceAddress` finds nothing (`origin/main` at `5fee2f98d`).

**How a buffer reaches the GPU today.**
- The live frontend "borrows" guest memory where it can: `draw_resources.cpp:221-224`
  (`frontends/shared/live/submit_renderer/`) hands the backend a view whose words *are* the guest
  VA (`direct_guest_buffer_addr`, documented at `tests/fixtures/render_runner.h:164-166`). Where it
  cannot, it copies into a vector and counts `Transfer::DrawBufferStage` (`draw_resources.cpp:242`,
  `:254`). "Borrowed" removes only the frontend copy.
- The backend then copies again. A shareable read-only buffer of 4 KiB or more goes to the
  resident buffer cache (`render_runner.h:11702-11716`); anything else is `parallel_render_memcpy`'d
  into a host-visible arena slice (`render_runner.h:11724-11748`), the time charged to
  `res_buffer_copy_ms` (`render_runner.h:1398`).
- A resident hit is validated by write-watch where one is armed, otherwise by a full `memcmp`
  against a retained CPU snapshot. The watch arms only after two equal validations and disables
  itself after two dirty queries (`render_runner.h:4968-4999`) -- the `PERF-P5` violation #3155
  records. `docs/gpu/RENDERER_ARCHITECTURE_GAPS_2026_09_25.md` § 3 counts the hit path as `2 x
  bytes` read plus a second full CPU copy of every resident buffer.
- On Windows there is no write-watch at all (`GuestWriteWatch::create` returns empty; ADR 0032),
  so every validation is the compare.

**What it costs, measured.** *Blue Prince*'s collapsed regime (#2215, charter § F9/F8): with the
backend sub-buckets live, `setup_resources 801.9ms [buffer=673.4 (copy=539.2) ...]` -- buffer work
~84% and the copy alone ~67% of resource setup. *GTA V*, 2026-09-23 profile (gaps doc § 3): renderer
upload batches 2.84 GB and exact source validation 1.63 GB in 30 s; `__memmove_avx512` 11.63%
self. *Black Flag*, Windows/NVIDIA, one ~110 s run (#4681): 5.21 GB of renderer compares and
66.07 GB of compute-cache compares, of which 5 renderer compares found a change. The always-on
`host-copy-per-flip` and `host-copy-pressure` alarms (`src/diagnostics/perf/perf_alarm_rules.cpp`
around `:560-590`) already name `draw-buffer-stage` as a cause.

**What other implementations do** (reference designs, verification-only; nothing is ported).
- KytyPS5 (`038d2257de85`) keeps guest buffers in Vulkan buffers and publishes each page's buffer
  device address in a device-side page table (`src/graphics/host_gpu/renderer/cache/bufferCache.cpp:69-81`,
  `cache/streamBuffer.cpp:92`, `:113`), bound as a `BdaPagetable` descriptor
  (`renderer/pipeline/descriptors.cpp:1137-1144`).
- shadPS4 (`afde63182a38`) has the same shape: a device-local BDA page table
  (`src/video_core/buffer_cache/buffer_cache.cpp:81-87`, `:330`) read by recompiled shaders
  (`src/shader_recompiler/backend/spirv/spirv_emit_context.cpp:1207`). A grep of its current
  `src/video_core` finds no host-pointer import. (Unverified, from memory: an earlier shadPS4
  imported guest memory with `VK_EXT_external_memory_host` and later dropped it; DXVK and
  vkd3d-proton use BDA for their own buffers but do not import application memory.)
  Both reference designs therefore copy into device memory and use BDA for *addressing*, not for
  avoiding the copy. Agreement of two secondary implementations is evidence class (3): a reason to
  test, not a result.

**Constraints any zero-copy path has to meet.**
- *Alignment.* `VkImportMemoryHostPointerInfoEXT` needs pointer and size aligned to
  `minImportedHostPointerAlignment` (commonly 4 KiB; reported larger on some drivers -- query it).
  A guest buffer is not page-aligned, so an import covers the enclosing pages and binds at an offset.
- *Which memory imports.* Windows guest direct memory is a sparse-file section mapped as views
  (`src/hle/memory/hle_kernel_mem.cpp:4966-4985`, `:5244`, `:5522`; ADR 0032), and #4681 found
  100% of compared bytes in section views. Whether NVIDIA and AMD Windows drivers import a
  section-view pointer is not established; `vkGetMemoryHostPointerPropertiesEXT` answers it per
  pointer and must be asked, not assumed.
- *Linux/AMD cannot import guest direct memory as host memory -- this is known, not open.* RADV
  implements `VK_EXT_external_memory_host` through amdgpu userptr. The chain, read at source on
  2026-10-07: RADV's `radv_amdgpu_winsys_bo_from_ptr` calls `ac_drm_create_bo_from_user_mem`
  (Mesa `be847f9`, `src/amd/vulkan/winsys/amdgpu/radv_amdgpu_bo.c:815`), which on a non-virtio
  device calls libdrm's `amdgpu_create_bo_from_user_mem` (`src/amd/common/ac_linux_drm.c:950-960`);
  libdrm (`b97cbde`, `amdgpu/amdgpu_bo.c:591-592`) always sets `AMDGPU_GEM_USERPTR_ANONONLY`, and
  the kernel's `amdgpu_ttm_tt_get_user_pages` (`drivers/gpu/drm/amd/amdgpu/amdgpu_ttm.c`, Linux
  master) returns `-EPERM` when that flag is set and the VMA has a `vm_file`. This is read, not
  measured: Migration step 1 confirms it with a host-pointer probe on a memfd mapping.
  prosper's Linux guest direct memory is a memfd (`hle_kernel_mem.cpp:1552`,
  `prosper_memfd_create("prosper-dmem")`) mapped `MAP_SHARED` (`:1617`, `:1681-1707`), so every
  guest mapping has a `vm_file` and a host-pointer import would be refused for essentially every
  guest buffer. Two independent secondary implementations hit the same wall and moved to udmabuf
  (evidence class 3/4 only): AnyPS5 PR #943 (<https://github.com/boykopovar/AnyPS5/pull/943>) and a
  shadPS4 fork issue (<https://github.com/kaaburgh/shadPS4/issues/9>).
  The Linux/AMD route is therefore different: create a `udmabuf` over the existing memfd and import
  it as a dma-buf (`VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf`). Its own
  constraints are **unverified** and must be checked before relying on it: udmabuf requires the
  memfd to be sealed with `F_SEAL_SHRINK`, ranges are page-granular, and the process needs access
  to `/dev/udmabuf`. **Absent that route, Linux/AMD gets only Stage B plus the page-tracking half
  of this ADR**, not the copy removal.
- *macOS/MoltenVK.* `minImportedHostPointerAlignment` follows the host page size, 16 KiB on Apple
  silicon. macOS is out of scope for this ADR; Stage A stays off there.
- *Aliasing.* One physical guest page can appear at several VAs (section views, ADR 0032). An import
  is per VA; a write through one alias must invalidate every alias's consumer.
- *Coherence.* Imported memory is host-coherent only if the chosen type says so; a GPU read of
  host memory crosses PCIe on every access, so a buffer read many times per frame can be slower
  in place than copied once to device-local memory.
- *Lifetime.* Unmapping or remapping guest memory under an import that a submitted command still
  reads is a use-after-free on the GPU. Import lifetime must follow the guest mapping and the
  pipelined retirement of ADR 0009 (`PERF-P8`).
- *Dirty signal.* Deciding "copy again" or "still valid" without a compare needs page tracking:
  `PERF-P9` (ADR 0010) and, on Windows, ADR 0032.

## Decision

1. **Staged, measured, and switchable.** Each stage lands behind a guest-invisible
   host-capability switch, default off, and is promoted only by a same-binary A/B
   (`.claude/skills/perf-change/`) on the reference workloads (ADR 0016) plus *Black Flag* on
   Windows/NVIDIA. A stage that does not move `res_buffer_copy_ms`, the transfer counters or frame
   time is recorded in `## Ruled out` and removed.
2. **Stage A -- host-pointer import for buffers the GPU reads.** Where the device exposes
   `VK_EXT_external_memory_host` and `vkGetMemoryHostPointerPropertiesEXT` accepts the pointer, a
   read-only guest buffer range is imported (page-rounded, cached per host page run) and bound at
   its offset instead of copied. Anything the query rejects keeps today's copy, counted. On
   Linux/AMD the import is the udmabuf/dma-buf route in Context, not a host pointer; until that
   route's constraints are verified, Stage A is off there.
3. **Device-local copies only where measured cheaper.** Once Stage A is promoted, the default is read in place for
   buffers read about once per upload; a buffer whose reads per change exceed a measured threshold
   is copied once to device-local memory and kept there until page tracking says a page changed.
   The threshold is a measurement per vendor, not a constant chosen in review.
4. **One coherence model, tied to page tracking.** Every GPU-visible copy or import of guest memory
   registers its page run with the guest memory tracker (ADR 0010/0032). A tracked write
   invalidates every alias's consumer; a retained CPU snapshot exists only where tracking is
   unavailable, and that fallback is counted.
5. **Lifetime follows the guest mapping and stream order.** An import is released only after the
   last submit that references it retires (ADR 0009); a guest unmap or remap of an imported range
   waits for, or defers behind, that retirement and never frees memory a queued command reads.
6. **Stage B -- buffer device address where provenance is proven.** The recompiler may address a
   buffer by `VK_KHR_buffer_device_address` only when the descriptor's guest VA is proven to lie in
   one imported or resident range for the whole draw -- the descriptor-provenance proof of ADR 0027
   (`GPU-4`); otherwise it keeps a descriptor binding. This does not compete with ADR 0030: the
   descriptor heap remains where descriptors live, and BDA is used only for raw buffer accesses
   whose range is proven in bounds; every other access goes through the heap.
   BDA is an addressing change that removes descriptor churn; it does not by itself remove a copy.
7. **Spec rule.** This ADR adds `PERF-P14` (`docs/spec/performance.md`), proposed.

## What the probe showed, and what exists (2026-12-24)

Measured on Linux with RADV on an integrated GPU (Strix Halo):

- **The udmabuf route works.** A dma-buf over the sealed memfd imports as a coherent, host-cached
  memory type. A shader reads it at about 90 GB/s and writes it at 24-32 GB/s, the same as ordinary
  memory there. Making a 64 MiB export takes about 3 ms, importing it nothing measurable.
  `mprotect` on guest views and several views of one page do not disturb it.
- **Exported Vulkan memory mapped as guest memory works as well** and stays the fallback design for
  a system without `/dev/udmabuf`. It was not chosen because it moves the whole guest memory backend
  onto driver allocations.

What is built is stage A for compute buffers, **reads and writes**, on devices that share memory with
the CPU (`src/gpu/memory/guest_memory_import_vk.hpp`, `src/host/memory/direct_memory_export.cpp`):

- Imports are kept for the life of the device, in 64 MiB steps of *physical* direct memory, so one
  import serves every view of it and a guest unmap does not end it. Released direct memory that was
  exported is cleared in place instead of being cut out of the file; the pages stay the same pages.
- A GPU write lands in the guest's pages while the dispatch runs, as on the console. The notices a
  copied-back result gives (write watches, the GPU write journal, provenance) are given when the
  dispatch is complete. This answers the ordering question below.
- What is lost is "this result did not change": it came from comparing copies. Every range a shader
  can write now counts as written.
- On a discrete GPU no shader binds guest memory: item 3 needs a measurement there.
  `PROSPER_GUEST_MEMORY_IMPORT=1` turns that on for the measurement, `PROSPER_NO_GUEST_MEMORY_IMPORT=1`
  turns the import off anywhere.

*Silent Hill 2*, same route and 150 s: time in buffers fell from 41 s to 11 s and the run completed
31% more dispatches (43,045 to 56,615).

Still copied: atomic images, buffers that end past mapped memory, images (all of them), and every
buffer a draw reads.

### Across a bus (2026-12-28)

A discrete GPU imports guest memory for **copies**: the commands of a dispatch copy a range from the
guest's pages to the card and an output back. That is item 3's "resident copy", filled by the GPU.
Which ranges, and what it gained: `docs/gpu/COMPUTE_IN_CARD_MEMORY.md`. On by default on Windows. On
Linux `PROSPER_GUEST_MEMORY_COPIES=1` turns it on; nobody has measured a discrete GPU there.

Windows has no dma-buf. There, on discrete GPUs only, the address of prosper's view of the section is imported with
`VK_EXT_external_memory_host`. Measured on an RTX 4090 in a separate program: a view of a sparse temporary
file is accepted, importing 64 MiB takes about 37 ms and 4 GiB in 64 steps worked, copies run at 11 to
15 GB/s, other views see the bytes, and `VirtualProtect` on other views does not matter. An import
locks its pages in memory. AMD and Intel drivers on Windows were not tried; one that refuses keeps the
copies by the CPU.

## Consequences

- The largest measured CPU cost in the collapsed *Blue Prince* regime, and the `memcpy`/`memcmp`
  share in *GTA V*, become removable rather than optimisable, and the retained CPU snapshot per
  resident buffer goes away where tracking exists.
- Harder: lifetime now spans guest memory management and the GPU timeline; alias invalidation
  must be complete; driver import support becomes a per-host capability probed at startup.
- GPU-side cost moves: reads of host memory are PCIe-bound. Item 3 exists because this can make
  a frame slower, and only the A/B can say which way it goes on a given title.
- Enforced by the `host-copy-pressure` / `host-copy-per-flip` alarms and the transfer counters
  (fewer bytes is the visible effect), the ratchet's `vk-object` rule (imports are cached, never
  per draw, `PERF-P2`), and review of lifetime against ADR 0009, which no text scan can see.

## Alternatives considered

- **Status quo: copy, and compare to validate.** Measured above as the dominant setup cost in
  three titles; `PERF-P5` is already recorded as violated by it.
- **Bigger resident caches.** A larger cache raises the hit rate but every hit still pays a full
  compare without tracking (gaps doc § 3), and memory grows with the guest's working set.
- **Persistently mapped staging with diff-copies.** Cheaper than a fresh copy, but still a copy
  plus a compare; it is the fallback this ADR keeps where import is refused, not the target.
- **Invert ownership: back guest direct memory with exported Vulkan memory.** Allocate
  host-visible device memory, export it (`VK_KHR_external_memory_fd` / `_win32`), and map that
  handle into the guest address space, so the GPU already owns every guest page and nothing is
  imported. It sidesteps the userptr refusal on Linux/AMD and the section-view question on Windows
  with one design, at the cost of rebuilding the guest memory backend (aliasing, ADR 0032 page
  tracking and host-visible heap size limits all move onto driver allocations). Not chosen yet:
  Migration step 1 measures both this and the udmabuf route before Stage A picks one, and adopting
  it would be its own ADR on the guest memory backend.
- **BDA first, as KytyPS5 and shadPS4 do.** Both still copy into device memory; adopting BDA alone
  changes addressing and leaves the measured copy in place, so it is Stage B, not Stage A.

## Migration order

1. Probe and count: report `VK_EXT_external_memory_host`, `minImportedHostPointerAlignment` and
   per-pointer `vkGetMemoryHostPointerPropertiesEXT` acceptance for the bytes `DrawBufferStage` and
   `res_buffer_copy_ms` cover, on Linux/AMD (udmabuf route) and Windows/NVIDIA, plus an exported-Vulkan-memory mapping probe for the alternative above. No behaviour change.
2. Page tracking that validates without a compare (ADR 0010, ADR 0032) where it is missing.
3. Stage A behind its switch for read-only graphics buffers; A/B; then compute read-only buffers.
4. Device-local promotion by measured reads-per-change (item 3).
5. Stage B in the recompiler, after the descriptor-provenance proof of ADR 0027 (`GPU-4`) exists.
6. Delete each switch once its default is settled, with the verdict recorded.

### Step 3 for draws (2026-12-27)

A pass that writes no guest buffer binds large read-only buffers over the guest's pages on unified-memory GPUs
(`tests/fixtures/draw_guest_memory.h`; `PROSPER_NO_IN_PLACE_DRAW_BUFFERS=1` is the comparison arm). In *Kena*'s
cave (680 s) about half of the large buffers qualify and 268 GB fewer are copied. The rate did not change
(4.9 fps in both arms): finding the window cost what the copies had. The windows are now remembered until a
mapping changes or a compute result is hidden. The other half cannot be bound because their address range is
not one physical run (the `[host-buffers] not in place` line counts them).

Update, 2026-12-29: on a device with sparse buffers such a range is bound too, page by page, so the shader
sees the pieces in the guest's order (`gpu/memory/guest_memory_mirror_vk.hpp`;
`PROSPER_NO_GUEST_MEMORY_MIRROR=1` is the comparison arm). A changed mapping gives a new buffer.

## Open questions

- Do NVIDIA and AMD Windows drivers accept pointers into `MapViewOfFile` section views? If not,
  Stage A on Windows needs guest direct memory backed differently, which is its own ADR.
- Does write-protect page tracking (`mprotect` on Linux) interact badly with pinned or imported
  pages -- e.g. a driver MMU-notifier registration invalidating and revalidating the import on
  every arm? Low confidence that it costs anything; step 3's A/B measures it.
- How are GPU *writes* into imported guest memory ordered against guest CPU reads (writeback
  today goes through `guest_write_watch_notify_gpu_write`, `src/gpu/execute/gpu_executor.cpp:12567`)?
  This ADR covers reads only.
- Is `VkPhysicalDeviceVulkan12Features::bufferDeviceAddress` available on every supported target,
  including lavapipe in CI?

## Approval

The project owner accepts or rejects this ADR. Acceptance moves `PERF-P14` to `accepted` and
unblocks migration steps 3-5; step 1 is measurement only and may land while this is proposed.
