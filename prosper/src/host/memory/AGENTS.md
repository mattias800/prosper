# `src/host/memory` — what the HOST knows about the guest's address space

This folder holds the host-side view of guest memory: which ranges are mapped and readable, which
pages are being watched for writes, how to look through the whole space for something, and — on
Windows — where the host's OWN memory sits relative to the guest's range. It is
deliberately *below* `src/hle/memory`, which is the opposite direction — that folder implements the
guest-facing `sceKernel*` memory API and decides what gets mapped; this one answers questions about
whatever ended up mapped, without any opinion on why.

- **`guest_memory_map.hpp`** — the readable/writable range caches every consumer consults before
  dereferencing a guest pointer, plus the mapping *generation* counter that invalidates them. The
  generation is the load-bearing part: every change to guest page protection, from anywhere in the
  tree, must advance it or a cache serves a stale answer about a page that has since been revoked.
- **`guest_memory_query.{hpp,cpp}`** — uncached, exact-cover writable VMA queries where the host
  supports them. It reports unavailable separately from non-writable; cache policy and mapping
  generations remain with its consumers.
- **`guest_memory_topology.hpp`** — leased observations of HLE-tracked mappings and direct-memory
  physical aliases, including exact byte offsets across protection splits. Mapping identity does
  not prove byte currentness; a consumer must establish its producer ordering separately.
- **`guest_write_watch.{hpp,cpp}`** — write-protection-based dirty tracking for guest pages, and the
  direct-memory write trace that attributes a guest write to the module and RIP that made it. Host
  writes into guest memory (file reads, DMA-shaped producers) must bracket themselves with the
  notify/notify-done pair here, or they either fault or leave a range recorded as in flight forever.

  Its one state mutex is held by paths a running title enters thousands of times a second, so the
  file keeps **lookup indexes beside the authoritative containers** — a per-chunk occupancy count
  over `pages_by_addr`, registration ids bucketed by the chunks they span, and each page's list of
  the registrations that reference it. Two rules keep those from becoming a correctness surface.
  **An index may only narrow the candidate set; the original predicate still decides** — the
  half-open overlap test, the armed/generation comparison. And **a page's state change is PUSHED to
  its registrations** through `mark_page_changed_locked` rather than pulled by each query, which
  means every transition that can make a registration read Dirty has to route through it. Adding a
  new one and forgetting that is silent by nature, so `PROSPER_WATCH_QUERY_AUDIT=1` re-derives every
  fast answer from the walk it replaced and reports disagreement; `guest_write_watch_index` builds a
  desynchronized state by hand to prove the audit fires rather than trusting its zero.
- **`deferred_guest_result.{hpp,cpp}`** - compute results whose bytes still are in the GPU's buffer
  while their guest pages are hidden. Contract and lock order: `docs/gpu/DEFERRED_GUEST_RESULTS.md`.
  Code that hands a guest buffer to a system call holds a `GuestBufferInKernel`; code that stores
  into guest memory announces it to the write watch, which also settles kept results.
- **`gpu_completion.{hpp,cpp}`** - which dispatch the GPU has completed, for whoever has to wait for one
  without calling Vulkan (the fault handler among them), and the guest memory that outstanding
  dispatches write in place. The same document says who waits when.
- **`kernel_guest_buffer.hpp`** - `KernelWritesGuestBuffer` for a system call that stores into a guest
  buffer: both owners of page protection at once.
- **`guest_page_probe.{hpp,cpp}`** - whether the guest may read a page, asked of the operating system
  without a fault, and the rule for a "no" while kept results open and close pages.
- **`gpu_result_read_census.{hpp,cpp}`** - the diagnostic that measured who reads compute results.
- **`guest_memory_copy.{hpp,cpp}`** — the one way to copy bytes between a guest address and a host
  buffer without faulting (#3734): an all-or-nothing form for marshalling structures and an exact
  readable-prefix form for best-effort consumers, with one NULL / wrap / zero-length / errno policy.
  Subsystem helpers (`svc_copy_bytes`, `audio_read_bytes`, …) forward here; new code calls it
  directly rather than open-coding `process_vm_readv` or `ReadProcessMemory`.
- **`guest_memory_search.{hpp,cpp}`** — "where else in the guest's address space do these exact bytes
  appear?". Used when an address stops holding what it held and the question becomes whether the
  guest *moved* the data or *consumed* it, which need opposite fixes. Its pure half owns the chunking
  and overlap and is unit-tested; only the `/proc/self/maps` enumeration is POSIX-specific.

- **`host_address_layout.{hpp,cpp}`** — where the HOST's own memory sits relative to the guest's
  range, which on Windows is something prosper has to arrange (#4426). Two halves: the boot-time
  reservation that steers the process's later allocations — guest thread stacks above all — to
  4 GiB and up (best effort; the header lists what it cannot move), and "what is in this part of
  the guest's range?", the query behind the report a huge guest reservation now makes when it
  cannot be placed. That query counts every allocation, the guest's own included. The third piece
  is not code: an
  executable that boots a guest must be linked through `prosper_hosts_a_guest()` in
  `prosper/CMakeLists.txt`, or Windows scatters its stacks and heaps across the guest's range and
  neither half here can undo that.

**What belongs here:** anything that reads or classifies guest memory from the host side and has no
guest-facing ABI of its own. **What does not:** the allocators and mappers themselves
(`src/hle/memory`), the fault handler and image mapping (`src/host/image`), and anything that
interprets guest memory as a *resource* — a texture, a descriptor, a command buffer — which is
`src/gpu`'s job.

The recurring hazard in this folder is that its instruments are consulted to publish **negatives**
("nothing wrote it", "it is not there"), and a negative from a half-armed or narrowly-scoped
instrument is indistinguishable from a real one. So every result type here carries its own scope —
what was actually looked at, what could not be read, whether a cap or budget cut the search short —
and callers are expected to print it beside the verdict rather than quoting the verdict alone.
