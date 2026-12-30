# `pm4` — the guest command stream

Decodes the PM4 packet stream the guest submits, and maintains the register state it writes.

- `pm4_decode` — packet-level decode: types, opcodes, payload extents.
- `pm4_registers` — the register namespace and offsets the packets address.
- `command_processor` — walks a submission, applies register writes, and emits the draws and
  dispatches the rest of the stack consumes.
- `submit_scheduler` — which queue's packets run next. A submission that meets a wait nobody has
  satisfied yet is parked there with everything behind it on the same queue, and the other queues go
  on; without it a wait for a later submission was passed at once and its reader saw old memory.
  Submissions keep their order within a queue. A wait that nothing satisfies is passed after a limit
  and says so (`waited ... nothing wrote it`). `PROSPER_QUEUELOG=1` prints the queues' packets,
  `PROSPER_NO_SUBMIT_PARKING=1` is the control arm (#5671).
- `vgt_shader_stages.hpp` — decodes VGT_SHADER_STAGES_EN's routing fields (GS_EN, PRIMGEN_EN, the
  wave-32 bits) and names a draw's NGG shape (`merged-gs`, `ngg-vs`, `legacy`).
- `fold_bind_census` — `PROSPER_BINDTRACE`: which registers and draws each top-level command stream holds.
- `cond_indirect_buffer` — what a Jump-style segment does when the command processor reaches it:
  sceAgcCbBranch's conditional packet resolved to its then/else Jump, and the fail-visible guards
  (size, depth, mapped) a segment passes before it runs. Split out because `command_processor.cpp`
  is past the ratchet's line cap.
- `pending_write_snapshot` — nonblocking observations of that processor's completion queue for
  bounded performance capture; it does not alter visibility, execute writes or wait for them.
- `pending_memory_view` — byte-range overlays and physical-alias geometry for captured private
  writes; it neither publishes labels nor invents unresolved timestamp values.
- `pending_memory_queue` — owns captured payloads, indexes private byte intervals and selects
  renderer-visible resource fragments. The processor supplies synchronization and applies effects.
  Flips wait in it until no write is left: a flip completes at a vertical blank, after the labels
  the stream stores behind its packet, and guests reuse a frame's memory once they see the flip.
- `wait_regmem_sample` — retains the exact value used by a wait predicate so later diagnostic
  reads cannot be presented as that decision's sample; queue policy stays in the processor.

This is the **entry point of the whole stack**: everything downstream is a consequence of what is
decoded here, so a decode error does not look like a decode error — it looks like a missing draw, a
wrong extent, or a resource bound from the wrong address.

**A builder's dword count is an ABI contract with the guest's own reservations.** See
`docs/gpu/AGC_PACKET_SIZES.md` before changing any packet's size; getting it wrong desynchronises the
stream rather than failing locally.

`indirect_draw_registers.hpp` names the user registers in which an indirect draw's program finds its
start vertex, start index and start instance: from the packet's dwords, or from the shader's draw
modifier for the wrapped form. `execute/indirect_draw` puts the values there.
`indirect_draw_series.hpp` turns one multi-draw packet into its draws: a stride, and a count that the packet
has or that memory holds when the command processor gets there.
