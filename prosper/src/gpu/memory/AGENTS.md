# `memory` — how much device memory a renderer cache may hold

Pure residency *policy*: functions that take a device's heap figures (size, the driver's
`VK_EXT_memory_budget` budget and usage, prosper's own per-heap count) and answer "how many bytes may
this cache keep resident?". Nothing here allocates, frees or calls Vulkan, so the policy is testable
with plain numbers (`tests/gpu/memory/`) and the renderer owns only the plumbing — querying the
driver, choosing the heap, applying the answer (`tests/fixtures/render_runner.h`).

Boundary: *counting* what prosper holds is `../diagnostics/gpu_memory_budget` (observation, on by
default, changes no pixel); *deciding* what a cache may hold is here, and it does change behaviour.
Keep the two apart so the instrument stays a pure observer.

`guest_readable` is the odd one out: the question every layer asks before it reads guest memory, and
the place where such a read waits for the GPU. It is a declaration only, here because the recompiler and
the packet reader ask it too; `../execute/submitted_work.cpp` answers.

`texture_cache_budget` is the persistent texture-image cache's budget (#3873). Its header states the
whole formula and why unified-memory devices are capped at the pre-#3873 rule; read it before
changing a constant, and change the unit test's hand-computed expectations with it.

`memory_type_select` is the other policy here: WHICH Vulkan memory type an allocation takes (#3888),
and in what order to try the rest when the driver runs out (#3897). Anything only the GPU touches
(render targets, depth, sampled/storage images, GPU-only buffers) prefers a `DEVICE_LOCAL` type and
falls back to any compatible one; memory the CPU maps keeps its explicit flags. AMD device-coherent
types are never candidates. Do not add another "first compatible type" loop beside a renderer
allocation: that rule puts images in system memory on a driver that lists a host type first,
silently. It is header-only because its inputs are Vulkan structs; it still makes no Vulkan call —
`allocate_with_memory_type_fallback` takes the allocator as a parameter, and the Vulkan binding,
logging and alarm counting live in `../diagnostics/memory_placement_log.hpp`.

`spill_recovery` is the counterpart for retained resources that the #3897 fallback placed in system
memory (#3905): how many spilled bytes a cache may drop now so they are re-created device-local on
next use — rate-limited, gated on live `VK_EXT_memory_budget` headroom, and backed off when what was
dropped comes back spilled. `memory_type_select`'s `allocate_releasing_pool_on_oom` is the pool side
of the same story (#3902): a pool frees its idle cache and retries the same type before the fallback
moves on.
`idle_memory_release` lets the renderer ask compute for what lies idle on the same card in that case.

`memory_pool_recency` is what a full pool gives up: the size unused for longest. Turning the new
size away instead kept a dead scene's sizes and re-allocated every live one per draw.

`in_place_use` remembers which submitted work uses which guest memory in place, so that a CPU store
waits for that work only. Every window of `guest_memory_import_vk` is noted there by itself; a cache of
windows has to note each reuse.

`known_fills` is for a reader that would wait for a fill: it knows the value the GPU is still storing.
`guest_bytes_after_gpu` is `guest_readable` for such readers. Compression metadata is the use.

`guest_memory_import_vk` is the one file here that does call Vulkan (header-only, like the other
`*_vk` headers, because the core library does not link it): the guest's direct memory as buffers the
GPU works on in place, or on a discrete GPU copies from and to (ADR 0033; `copies_only`). It answers "can this range be bound as it is, and where"; the
caller still owns what a copy would have done on the side, which is telling everyone who holds a copy
of the bytes that they changed. The pages come from `src/host/memory/direct_memory_export`, and they
stay the guest's pages because releasing direct memory clears exported pages instead of cutting them
out of the file. Do not punch holes into the backing file anywhere else.

`guest_memory_mirror_vk` is the same for a range the guest mapped in several pieces of direct memory:
one sparse buffer with the guest's page layout, bound to the blocks that the import made. A piece that
the guest maps elsewhere later is bound anew before the next use, and the CPU waits for that bind only.
Without it such a range was copied for every draw, or a dispatch that stores there was skipped.

`guest_memory_table` is all of direct memory for one shader (ADR 0042): a directory from guest page to
physical block and page, and the blocks as one array of buffers. It is for loads, and in a dispatch for
stores, whose address is itself data; an access with a known allocation keeps its own window. A store marks
its page in a fourth buffer, and `take_guest_table_writes` announces those pages when the dispatch is done.
The shader half is
`../recompiler/ir/lower/guest_table_load.cpp`, and the layout struct is shared by both.

`device_memory_recycler` is the layer below every pool and cache: GPU-only memory that anyone frees is
kept for a few seconds (a sixteenth of the heap, at most 2 GiB) and handed out again, because the driver
clears new memory and takes up to 70 ms for it. It works under `allocate_device_memory()`, on the
renderer's device only, and the live budgets here do not count what is idle. Before adding another pool, read `[device-memory]` at the end of a run log:
it says who still asks the driver for memory, and how long that took.
