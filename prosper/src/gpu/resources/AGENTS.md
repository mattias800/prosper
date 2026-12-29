# `resources` — what a shader actually binds

Turns descriptors into resolved, bindable resources, and answers questions about their provenance.

- `shader_resources` — `ShaderResource` / `ShaderResourceTable`. The table exposes **five** lookups
  (`by_srt_offset`, `by_sgpr_base`, `by_sgpr_base_cls`, `by_fetch_pc`, `by_binding`, all declared
  together in `shader_resources.hpp`); the recompiler uses four of them — by fetch PC, by
  SRT byte offset (`by_srt_offset`), and by SGPR base in both the class-qualified
  (`by_sgpr_base_cls`) and bare (`by_sgpr_base`) forms.
  A resource carrying `srt=0xffffffff sgpr=0xffffffff` is unreachable by the three **key-based**
  lookups however correct its address and size are — which is the usual ending of a "the
  descriptor is right but nothing binds" investigation.
  It is **not** unreachable in general, and getting that wrong sends you hunting a binding that is
  in fact resolving: `by_fetch_pc` consults neither field, so a resource with both sentinels plus a
  valid fetch PC still resolves — the header defines four such shapes, and the recompiler retrieves
  them live — `grep -rn by_fetch_pc src/gpu/recompiler/` finds the call sites, including the
  `by_fetch_pc(153u)` selected-descriptor lookup. `by_binding` matches anything in the table at
  all.
- `mip_chain_plan` — where every level of a declared mip chain lives, and how many of them a
  compute image materializes. `ShaderResource` describes the SELECTED level (`image_base_level_view`
  shifts `gpu_addr`/`width`/`height` onto it), so the other levels have no placement anywhere else;
  this is the one derivation that recovers them. It is deliberately read by **both** the backend
  that creates the image and the recompiler that lowers `IMAGE_LOAD_MIP` — if those two ever answer
  the level count differently, a shader fetches a level that was never created.
- `volume_chain_upload` — reading a 3D texture that has mip levels. `volume_source_bytes` and
  `detile_volume_source` answer "how many guest bytes, and which ones, are level zero?" for every 3D
  layout, so a reader should use them and not `tiled_volume_bytes` directly: a chain interleaves all
  its levels in every slab. `upload_volume_chain_levels` fills the smaller levels.
- `atomic_image_staging` — where a shader finds a texel of an R32_UINT storage image in its guest bytes
  (`atomic_image_guest_layout`), and the two byte counts such an image has when it has to be staged as a
  linear atomic SSBO instead, and the reason they differ. `linear_bytes` is the tightly packed extent the
  shader indexes; `slice_bytes`/`guest_bytes` are what the guest surface physically occupies once
  tile or row-pitch padding is counted. Every guest-side question — the readability probe, the
  source pointer's bound, the write-back notification — must be asked with the PHYSICAL one, because
  the per-layer detile steps `slice_bytes` per layer. Asking with the logical extent under-bounds
  rather than failing, which is why the split is named here instead of living as a local expression.
- `gpu_resources` — the resolved resource layer over guest memory.
- `graphics_user_data` — the constant buffer with a graphics draw's user SGPR words, and how to
  recognise it. It has host bytes and no guest address, and no guest instruction resolves to it.
- `compressed_source_authority` — who is authoritative for a compressed surface's bytes.
- `metadata_kind_correlation` — correlating a surface's metadata kind with how it is used.
- `descriptor_decline` — the front end's last reason per (program, pc) for publishing no table entry,
  for images and buffers. The recompiler's refusal text reads it: `unresolved=[no image for computed
  descriptor s24 (front end: bad-image-type, words ...)]` separates words that were never known from
  words that are no descriptor. The second kind usually means that the guest reused the memory while
  prosper still read it (#2220). `loaded-through-null-pointer` names the first cause, however many
  loads later the descriptor is used. `no record of this use` means that the fold did not reach the
  instruction, or that the compile is an offline replay. A linked vertex program is folded from a host
  copy; its records are filed under the guest address (`DescriptorDeclineAlias`). No admission may read
  any of this.

The lookup contract is the thing to understand first: most "the descriptor is right but nothing
binds" investigations end at a resource whose key does not match the key its consumer looks up.

Storage-image access flags are observations, not proof of complete write coverage. Reflection's
`storage_image_writes_complete` additionally requires every `OpImageWrite` origin to resolve to a
storage descriptor and vetoes every `OpImageTexelPointer`. Consumers may omit outputs only with
that module-wide proof plus the whole alias group's read-only access. Copied or otherwise untracked
image objects must not turn a missed store into read-only authority. Cache the proof with the exact
module report; do not derive it from descriptor decorations alone.

Storage-buffer negative-write proof is separate: `storage_buffer_writes_complete` requires known
pointer destinations for stores, copies and atomics. Unknown pointer or extended-instruction effects
decline the proof. Known GLSL arithmetic has no writes; Modf and Frexp output pointers must resolve.
A complete report still requires consumers to combine every alias/stage's writable and atomic flags
before treating an upload as read-only. Unresolved writes must not silently become cache authority.

`fold_control_plan` holds code-only control metadata for the scalar descriptor fold: block boundaries,
exclusive-predecessor snapshot slots, EXEC-write classification and mip-operand shape. Its owner is the executor's exact-byte-validated decoded
shader cache. Register values, descriptors, guest reads and snapshot values remain invocation-local;
a plan must never become proof that resource contents are unchanged.

`fold_reader` is the resource-fold workbench seam. Ordinary live reads preserve repeated consumption;
partially OOB scalar-buffer loads snapshot an in-range prefix. The ordered direct-graphics nested
wide reader retains one exact-PC parent/child observation shared by folding and emitted resources.
Its mapping lease protects topology, while producer completion and retained physical-allocation
origin checks separately establish visibility and isolation. Offline readers
match ordered logical requests and must never dereference captured guest addresses.

`texture_heap` is a guest array of T#s too long for a binding per element (`texture_table` is the short
form). It gives each heap a region of one slot buffer; compiled modules hold the region's number.
