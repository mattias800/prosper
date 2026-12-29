// buffer_case_routes.hpp — MUBUF and MTBUF: descriptor resolution and admission.
//
// Moved out of emit_alu. BufferOpcodeCaseRoutes says what the opcode asks for, this decides which
// resource it gets and refuses what nothing models, and BufferAccessRoutes emits the access.
#pragma once

#include "gpu/recompiler/ir/lower/lowering_context.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <cstdint>
#include <cstdio>
#include <optional>

namespace prosper::gpu::ir {

// Per-instruction buffer-op disposition (PROSPER_DBG). A buffer op whose V# decodes to
// NUM_RECORDS=0 — or that matches one of the no-backing markers below — is folded away:
// loads become a constant, stores are dropped, and no backing buffer is declared. That is
// architecturally correct for an empty descriptor. It is also, in the emitted SPIR-V,
// INDISTINGUISHABLE from an instruction that never reached the emitter at all: both leave
// no access chain, no load, no trace of any kind. Those two have completely different
// causes, and offline dissection of a program whose buffer traffic has vanished cannot
// separate them without this line (#2709 built an argument for a whole new memory model
// on exactly that ambiguity, and was wrong).
//
// Reported from a scope guard rather than at each decision site so EVERY exit path emits
// exactly one line. A path nobody classified prints `unclassified` rather than printing
// nothing — so a census can detect its own incompleteness instead of silently
// under-counting, which a per-site call cannot do. The three pre-switch rejects above are
// deliberately outside it: they set ok=false, and a rejected program is already reported
// by the recompile-reject census -- as is the switch's own `default:` arm, which is
// also above this point. That is FOUR uncovered rejects, not three, and the `default:`
// one matters most to a census: an unmodelled buffer opcode is literally the "never
// reached the emitter" case this line exists to identify. So the tempting identity
// "instructions in the stream == lines emitted" holds only for a program with none of
// the four; it happened to hold for 0x413dc6700 (41 == 41) and that is not a guarantee.
// Hoisting the guard above the switch is not the fix: n/is_store/is_atomic are unset
// there, so it would print `n=0 store=0 atomic=0`, which is less honest than no line.
//
// `rt=` is on the line because `unclassified` alone does not mean "instrument hole".
// recompile_coverage() translates on a table-less compute shell, so every buffer op it
// sees takes a no-table path and prints `unclassified` for a reason that has nothing to
// do with coverage. `rt=0` marks those. A hole is `rt=1 ... unclassified`.
// `descriptor-resolved` IS NOT A SUCCESS CLAIM, and the name is the fix. It is set the
// moment a V# resolves -- before the format decode runs -- and it reaches the line only
// when no later path classified the outcome. It used to read `resolved`, and four reject
// paths returned past it without touching it, so a refused buffer instruction printed the
// same word as an emitted one (#3579). That is the one distinction this census exists to
// make, inverted. They are named now (`reject-unknown-format`, `reject-badfmt`,
// `reject-unaligned`, `reject-subword-int-store`, `reject-mtbuf-unknown-format`), and the
// word stays deliberately narrow so a FIFTH reject path added later degrades to something
// TRUE -- "a descriptor was resolved for this op" -- instead of to a false success.
struct BufOpDisposition {
    bool on;
    const SpirvCompute& b;
    const Rdna2Inst& in;
    const uint32_t& n;
    const bool& is_store;
    const bool& is_atomic;
    const ShaderResourceTable* rt;
    const char* how = "unclassified";
    // The resolved descriptor's DST_SEL word, or UINT32_MAX when this op never reached a
    // resolved V# (#2869). It is on this line rather than behind its own switch so a
    // census of routed descriptors carries its own denominator: every MUBUF FORMAT fetch
    // that resolves prints a selector, so "no title routes a channel" is distinguishable
    // from "the instrument never ran", which a log of the non-identity case alone is not.
    uint32_t dst_sel_word = 0xFFFFFFFFu;
    ~BufOpDisposition() {
        if (!on) return;
        char sel[16] = "none";
        if (dst_sel_word != 0xFFFFFFFFu)
            std::snprintf(sel, sizeof(sel), "0x%03x", dst_sel_word & 0xfffu);
        std::fprintf(
            stderr,
            "[buf-op] program=0x%llx pc=%u %s op=0x%x n=%u store=%d atomic=%d rt=%d dstsel=%s %s\n",
            (unsigned long long)b.diagnostic.program_address, in.pc,
            in.fmt == Rdna2Format::MUBUF ? "MUBUF" : "MTBUF", in.opcode, n, (int)is_store,
            (int)is_atomic, (int)(rt != nullptr), sel, how);
    }
};

struct BufferCaseRoutes : LoweringContext {
    bool allow_smem;
    const ShaderResourceTable* rt;

    // The opcode's request (BufferOpcodeCaseRoutes).
    uint32_t n = 0;
    bool is_format = false, is_store = false, is_atomic = false;
    bool is_atomic_x2 = false, is_atomic_fminmax = false, atomic_fmin = false;
    uint32_t atomic_op = 0;   // SPIR-V atomic RMW opcode for is_atomic (set by the switch)
    uint32_t atomic_x2_record_count = 0;
    bool raw_subword = false, raw_signed = false;
    uint32_t raw_bits = 32;
    BufOpDisposition buf_op{false, b, in, n, is_store, is_atomic, rt};
    uint32_t offset = 0;
    bool offen = false, idxen = false;
    bool coherent_load = false, coherent_store = false;

    // The resolved descriptor. SRSRC resolution overwrites `binding` whenever a resource table is
    // present (format AND raw ops); the binding-2 default survives only on the table-less offline
    // path (see access()).
    uint32_t binding = 2, stride = 0;
    // Format of the fetched components. Untyped buffer_load_dword* is raw 32-bit (comp_bytes=4);
    // buffer_load_format_* takes the format from the resolved V# descriptor.
    DataFormat fmt = DataFormat::Uint32;
    uint32_t fmt_ncomp = 0;   // the V#'s real component count (format loads only); 0 = don't
    // default-fill
    bool dyn_vfetch = false;   // set when the V# came from by_fetch_pc — a const-folded per-vertex
    // attribute fetch, whose element address is exactly
    // gl_VertexIndex*stride.
    bool instance_vfetch = false;
    bool folded_vfetch = false;   // by-fetch V# base already includes OFFSET/SOFFSET
    const ShaderResource* resolved_buffer = nullptr;
    bool gta5_selected_sbuffer_consumer = false;
    bool indirect_pointer_descriptor_source = false;

    bool lower();

    // A value is the instruction's final answer; nullopt goes on.
    std::optional<bool> packed_pointer_atomic();
    std::optional<bool> embedded_table();
    const ShaderResource* find_format_resource(bool srsrc_rewritten);
    std::optional<bool> resolve_format();
    std::optional<bool> resolve_raw();
    // A load whose descriptor the program loaded itself: the memory it names, by address.
    bool through_loaded_descriptor();
    std::optional<bool> indirect_pointer_source(const ShaderResource* res);
    std::optional<bool> title_null_buffer(const ShaderResource* res);
    std::optional<bool> null_buffer(const ShaderResource* res);
    std::optional<bool> selected_buffer_operands();
    std::optional<bool> wide_atomic_shape();
    std::optional<bool> reserved_or_stored_selector(const uint32_t (&dst_sel)[4]);
    bool access();
};

}   // namespace prosper::gpu::ir
