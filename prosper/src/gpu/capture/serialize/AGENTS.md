# `capture/serialize` — the `.prgcap` / `.prgbundle` file format

Turning a collected capture into bytes and back. Its sibling `capture/` decides *what* to record;
this folder decides only how that is written down and read again, and the boundary is the version
contract: a change here is a change to a format that already-written captures are in.

- `fold_capture_codec` — independent versioned `.prfold` format with bounded field-wise encoding
  and code/file integrity checks. Its schema is separate from frame and bundle versions.
- `fragment_compile_case_codec` — the independent bounded `.prfc` compiler-input format,
  validating owned backing references and atomic publication without serializing host pointers.
- `capture_codecs` — the `Writer`/`Reader` byte cursors, and one `write_*`/`read_*` pair per field
  group (pipeline, colour target, scissor, logic op, resource, table). A header because both entry
  points use them, and the only place a field's on-disk shape is spelled.
- `ngg_subgroup_codec` — the v72 record of a realized merged-NGG draw description (#3135 P5).
- `capture_serialize` — `serialize_gpu_capture`.
- `capture_deserialize` — `deserialize_gpu_capture`, plus the legacy-alias restoration older
  versions need.

**The two entry points are one contract read from opposite ends, so they change together.** A field
written and not read is silent data loss; read and not written is a parse that succeeds on garbage.
Neither shows up as a build failure, and both survive a round-trip test that only exercises the
version it was written for.

**A version bump is append-only.** `kVersion` lives in `capture/gpu_capture_internal.hpp` with the
per-version notes; older captures must keep loading, which is why the reader carries restoration
paths the writer has no counterpart for. Adding a field means writing it at the end and reading it
behind a version check — never reordering, because the cursors are positional and a reordered field
mis-parses every prior capture without erroring.

The size limits (`kMax*`, also in `gpu_capture_internal.hpp`) are the bound on untrusted input:
these files parse bytes that came off disk, and every count read from a header is checked against
one before it is used to size an allocation.

`rtt_dcc_codec` owns the v79 RTT-association tail, including count/field validation. Older
records leave the association unavailable; the original seed payload layout stays intact.

`compute_vgpr_codec` owns the v80 complete private-allocation tail for successful and failed
compute inputs. Old records retain unknown allocation even when their raw RSRC1 word is present.

`pixel_parameter_codec` owns the v81 PS parameter-launch tail and the v82 barycentrics tail, each
for draws and failed draws.
PRFC schema 9 carries the same explicit compile input. Unknown profiles preserve the older
wire version; old records never infer parameter authority from raw register observations.
PRFC schema 10 adds the proved single-sample raster state (#5518); it is written only when proved, so
other cases keep their bytes. A capture has no field for it: `capture_deserialize` derives it from the
draw's recorded `PA_SC_AA_CONFIG`.
PRFC schema 13 adds what an exported stencil value means for the draw, written only when the draw
enables one.
PRFC schema 12 adds the BaryCoordKHR service (#5519), written only when the draw was offered one.
PRFC schema 11 adds `float_mode_support`, the FLOAT_MODE declarations the producing device took
(#4059); it is written only when nonzero, and an older case replays with none.

`volume_layout_codec` owns the v83 tail: tiling, level and mip-tail placement of every 3D colour
target, of draws and failed draws. An older capture leaves the layout unknown, and the renderer then
refuses to keep that volume.
