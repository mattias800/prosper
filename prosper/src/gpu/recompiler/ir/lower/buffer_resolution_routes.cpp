// buffer_resolution_routes.cpp — which V# a MUBUF/MTBUF names (buffer_case_routes.hpp).
#include "gpu/recompiler/ir/lower/buffer_case_routes.hpp"

#include "gpu/resources/descriptor_decline.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_cf9200_contract.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_compute_contracts.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_packed_pointer.hpp"
#include "gpu/recompiler/indirect/rdna2_indirect_buffer_shadow.hpp"
#include "gpu/recompiler/indirect/rdna2_indirect_pointer_analysis.hpp"
#include "gpu/recompiler/ir/lower/descriptor_provenance.hpp"
#include "gpu/recompiler/rdna2_unresolved_operand.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace prosper::gpu::ir {
namespace {
std::string no_buffer_text(const SpirvCompute& b, const Rdna2Inst& in, bool computed) {
    return std::string("no buffer for ") + (computed ? "computed" : "launch") + " descriptor s" +
           std::to_string(in.src[1].value) +
           descriptor_decline_text(b.diagnostic.program_address, in.pc);
}
}   // namespace

const ShaderResource* BufferCaseRoutes::find_format_resource(bool srsrc_rewritten) {
    const ShaderResource* res = nullptr;
    if (rt) {
        // PER-FETCH first: a reloaded SRSRC holds a different V# per attribute, so match this
        // exact fetch instruction's pc; fall back to untouched SGPR user data or an s_load
        // SRT tag. A rewritten direct descriptor without either provenance stays unresolved.
        // Only a VERTEX-buffer pc entry implies the vertex-index address model — a pc-keyed
        // CONSTANT/structured buffer (a PS's per-lane table fetch, #273) keeps the faithful
        // VADDR*stride+offset address below.
        res = rt->by_fetch_pc(in.pc);
        // A pc-keyed entry is not itself proof that OFFSET/SOFFSET was folded into the
        // bound base. Shader mode deliberately binds DynFetch::unshifted_desc and must
        // retain both VADDR terms (idxen+offen), OFFSET and SOFFSET exactly as encoded.
        folded_vfetch = res && res->cls == ResourceClass::VertexBuffer &&
                        res->fetch_index_mode != VertexFetchIndexMode::Shader;
        // The NGG fetch-prologue shortcut applies only to an untouched ABI element index. It
        // must NOT apply after the shader has selected or computed VADDR. DOLL lays out packed
        // attributes as two/three descriptor records per vertex and computes
        // 2*vertex+channel / 3*vertex+channel in v0/v4/v5/v6. DQ also uses a modeled
        // v_cndmask merged-wave selector to choose instance_id for a per-instance transform
        // lookup and vertex_id for positions. Replacing either shader value with
        // gl_VertexIndex reads allocator metadata as transform indices and emits NaN/giant
        // triangles.
        // A pc-keyed VertexBuffer can also be a directly supplied structured V# whose SRSRC
        // was never rewritten; retain the established non-v0 faithful-address behavior there.
        if (res) {
            const int vaddr = in.src[0].value;
            switch (res->fetch_index_mode) {
                case VertexFetchIndexMode::Vertex: dyn_vfetch = true; break;
                case VertexFetchIndexMode::Instance: instance_vfetch = true; break;
                case VertexFetchIndexMode::Shader: break;
                case VertexFetchIndexMode::Automatic:
                    // Backward-compatible fallback for metadata resources, hand-built
                    // tests, and captures predating explicit dynamic-fold provenance. A pixel or
                    // compute shader has no draw index, so its VADDR is the element.
                    dyn_vfetch = b.has_draw_indices() && res->cls == ResourceClass::VertexBuffer &&
                                 (vaddr == 0 || srsrc_rewritten);
                    break;
            }
        }
        // MTBUF must resolve through the exact dynamic-use entry. The fold validates the
        // live V# FORMAT != INVALID before publishing that pc. Falling back to an older
        // metadata resource here can resurrect an unbound V# that happens to share its
        // SGPR/SRT identity. MUBUF retains its established metadata fallbacks.
        if (in.fmt != Rdna2Format::MTBUF) {
            if (!res && !srsrc_rewritten)
                res = rt->by_sgpr_base_cls(in.src[1].value, ResourceClass::VertexBuffer);
            uint32_t srt_tag = 0;
            if (!res && sreg_srt_range_tag(rs, in.src[1].value, 4, srt_tag))
                res = rt->by_srt_offset(srt_tag);
            // DIRECT user-data V# of any class (#273 — DOLL's title post PSes format-fetch
            // through a V# the metadata labels a CONSTANT buffer sharp at s[24:27]): the class
            // label doesn't change the descriptor's fields. Only when the SGPR was never
            // REWRITTEN in-shader (no rs.sreg entry in its four-dword range) — a reloaded
            // register no longer holds the seed-time sharp, and trusting it would fetch through
            // a stale descriptor.
            if (!res && !srsrc_rewritten) res = rt->by_sgpr_base(in.src[1].value);
        }
    }
    return res;
}

std::optional<bool> BufferCaseRoutes::resolve_format() {
    // A format load reads a vertex/buffer attribute — it needs the V# descriptor for the
    // binding, stride, and data format. Resolve SRSRC (src[1]) via provenance: an s_load
    // tag (indirect) else the SGPR index (direct/user-data).
    // A format load (vertex fetch) reads a VERTEX buffer — resolve the SRSRC SGPR to a vertex
    // buffer specifically (that SGPR may hold a constant-buffer V# at other points; the const-
    // fold-resolved vertex buffer is keyed by this SRSRC SGPR). Fall back to an s_load SRT tag.
    // Any write to the four-dword SRSRC range invalidates its entry-time direct V#.
    // Exact per-fetch and s_load provenance below may still identify the live descriptor,
    // but a missing/rejected dynamic result must never fall back to stale user data.
    //
    // Hoisted out of the `if (rt)` block below because the REJECT diagnostic needs it:
    // whether the shader built its own SRSRC is the single fact that separates "the
    // resource table has no entry for this fetch" from "it has one but direct-SGPR
    // provenance was deliberately suppressed", and those two point at different files
    // (#3137).
    const bool srsrc_rewritten = sreg_range_written(rs, in.src[1].value, 4);
    const ShaderResource* res = find_format_resource(srsrc_rewritten);
    if (!res && rt && through_loaded_descriptor()) {
        buf_op.how = "by-address";
        return true;
    }
    if (!res) {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): existing diagnostic read, moved with its case.
        if (getenv("PROSPER_DBG")) {   // which provenance step failed for this format load
            uint32_t srt_tag = 0;
            const bool has_srt_tag = sreg_srt_range_tag(rs, in.src[1].value, 4, srt_tag);
            const ShaderResource* tagged_res =
                has_srt_tag && rt ? rt->by_srt_offset(srt_tag) : nullptr;
            // `pc_res` and `rewritten` are the two fields the RAW path
            // (`[mubuf-raw-unresolved]`) has always printed and this one did not, and
            // their absence is what made #3137 diagnosable only by re-running the title
            // under PROSPER_DYNTRACE_FAIL: with `pc_res=null rewritten=1` the line says
            // outright that the const-fold published no descriptor for this exact fetch
            // AND that the shader assembles its own SRSRC, so the direct-SGPR fallbacks
            // were correctly suppressed rather than tried and missed. That is a
            // front-half/user-data verdict, not a recompiler one. `rewritten=0` with
            // `pc_res=null` is the opposite verdict: the table simply has no entry at
            // this SGPR.
            const ShaderResource* pc_res = rt ? rt->by_fetch_pc(in.pc) : nullptr;
            fprintf(stderr,
                    "[mubuf-unresolved] pc=%u srsrc=s%d srt_tag=%s0x%x key_res=%s "
                    "pc_res=%s rewritten=%d (%zu res)\n",
                    in.pc, in.src[1].value, has_srt_tag ? "" : "NONE ", has_srt_tag ? srt_tag : 0u,
                    !rt ? "no-table" : (tagged_res ? "yes" : "null"),
                    !rt ? "no-table" : (pc_res ? "yes" : "null"), (int)srsrc_rewritten,
                    rt ? rt->resources.size() : 0u);
        }
        name_unresolved_operand(b, in.pc, no_buffer_text(b, in, srsrc_rewritten));
        buf_op.how = "reject-unresolved";
        ok = false;
        return true;
    }
    if (is_zero_record_raw_buffer(*res)) {
        // The exact live V# is empty. The producer admitted only selectors whose OOB
        // result is zero; re-check that contract so a malformed table cannot silently
        // turn SQ_SEL_1 into zero. Apply the result only to active EXEC lanes, preserving
        // the old destination in masked lanes, and never declare a backing buffer.
        if (is_store) {
            buf_op.how = "zero-record-format-store";   // every record is out of range: dropped
            return true;
        }
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t selector = res->swizzle[k];
            if (selector != 0u && selector < 4u) {
                buf_op.how = "reject-zero-record-selector";
                ok = false;
                return true;
            }
            const int d = in.dst.value + static_cast<int>(k);
            const uint32_t old = vreg_old(b, rs, d);
            rs.vreg[d] = b.uconst(0);
            predicate_write(b, rs, d, old);
        }
        buf_op.how = "zero-record";
        return true;
    }
    buf_op.how = "descriptor-resolved";
    resolved_buffer = res;
    binding = res->binding;
    stride = res->stride;
    if (in.fmt == Rdna2Format::MTBUF) {
        // Unlike MUBUF format ops, MTBUF owns the type in the instruction. gfx1030 uses
        // the same combined 7-bit BUF_FMT table as Gen5 V# descriptors.
        rdna2_buffer_format(in.mtbuf_format, &fmt, &fmt_ncomp);
        if (fmt == DataFormat::Unknown || fmt_ncomp == 0) {
            // Named separately from the MUBUF `reject-unknown-format` beside it: the two
            // read the format from different places -- this one from the INSTRUCTION's
            // 7-bit BUF_FMT, that one from the resolved descriptor -- so a census that
            // merged them could not say which source was undecodable. Reached by every
            // USCALED/SSCALED code, none of which `rdna2_buffer_format` has a case for.
            buf_op.how = "reject-mtbuf-unknown-format";
            ok = false;
            return true;
        }
    } else {
        fmt = res->format;
        fmt_ncomp = res->num_components;   // format default-fill below (#368)
    }
    return std::nullopt;
}

std::optional<bool> BufferCaseRoutes::resolve_raw() {
    // RAW (untyped) MUBUF with a resource table: resolve SRSRC (src[1]) exactly like the
    // format path — a raw buffer op targets whatever buffer its V# describes, NOT a fixed
    // binding (#91: the old hardcoded binding-2 silently read/wrote the wrong buffer for
    // any other target). Raw ops don't imply a resource class the way a format load implies
    // VertexBuffer, so the direct-SGPR lookup is class-unrestricted (by_sgpr_base).
    // Provenance order mirrors the format path: exact fetch pc, then s_load SRT tag
    // (indirect), then user-data SGPR (direct).
    const ShaderResource* res = rt->by_fetch_pc(in.pc);
    uint32_t srt_tag = 0;
    const bool has_srt_tag = sreg_srt_range_tag(rs, in.src[1].value, 4, srt_tag);
    if (!res && has_srt_tag) res = rt->by_srt_offset(srt_tag);
    if (!res && !sreg_range_written(rs, in.src[1].value, 4))
        res = rt->by_sgpr_base(in.src[1].value);
    if (!res && through_loaded_descriptor()) {
        buf_op.how = "by-address";
        return true;
    }
    if (!res) {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): existing diagnostic read, moved with its case.
        if (getenv("PROSPER_DBG")) {
            const ShaderResource* pp = rt->by_fetch_pc(in.pc);
            fprintf(stderr,
                    "[mubuf-raw-unresolved] rt=%p pc=%u srsrc=s%d srt_tag=%s0x%x "
                    "key_res=%s pc_res=%s rewritten=%d (%zu res)\n",
                    (const void*)rt, in.pc, in.src[1].value, has_srt_tag ? "" : "NONE ", srt_tag,
                    has_srt_tag && rt->by_srt_offset(srt_tag) ? "yes" : "null", pp ? "yes" : "null",
                    sreg_range_written(rs, in.src[1].value, 4), rt->resources.size());
        }
        name_unresolved_operand(b, in.pc,
                                no_buffer_text(b, in, sreg_range_written(rs, in.src[1].value, 4)));
        buf_op.how = "reject-raw-unresolved";
        ok = false;
        return true;   // unresolvable V# -> reject; NEVER default to binding 2
    }
    if (b.indirect_pointer_proof && rdna2_indirect_pointer_source(*b.indirect_pointer_proof, in)) {
        if (auto routed = indirect_pointer_source(res)) return routed;
    }
    if (auto routed = title_null_buffer(res)) return routed;
    if (auto routed = null_buffer(res)) return routed;
    if (auto routed = selected_buffer_operands()) return routed;
    buf_op.how = "descriptor-resolved";
    resolved_buffer = res;
    binding = res->binding;
    stride = res->stride;
    // fmt stays raw Uint32: untyped ops move raw dwords regardless of the V#'s declared format.
    return std::nullopt;
}

std::optional<bool> BufferCaseRoutes::indirect_pointer_source(const ShaderResource* res) {
    const bool zero_soffset = (in.src[2].kind == OperandKind::Special && in.src[2].value == 125) ||
                              (in.src[2].kind == OperandKind::InlineInt && in.src[2].value == 0);
    const bool exact_source =
        b.indirect_pointer_proof->bound_kind == IndirectPointerBoundKind::DescriptorRange &&
        b.indirect_pointer_proof->guard_kind == IndirectPointerGuardKind::None &&
        b.indirect_pointer_proof->source_address_kind ==
            IndirectBufferRelocationRecord::SourceAddressKind::BufferDescriptorBase48 &&
        in.fmt == Rdna2Format::MUBUF && !is_format && !is_store && !is_atomic && !raw_subword &&
        n == 2u && idxen && !offen && offset == b.indirect_pointer_proof->pointer_byte_offset &&
        zero_soffset && in.dst.kind == OperandKind::VGPR && in.dst.value >= 0 &&
        static_cast<uint32_t>(in.dst.value) == b.indirect_pointer_proof->source_result_vgpr &&
        in.src[0].kind == OperandKind::VGPR && in.src[0].value >= 0 &&
        static_cast<uint32_t>(in.src[0].value) ==
            b.indirect_pointer_proof->source_record_index_vgpr &&
        res->fetch_pc == b.indirect_pointer_proof->source_fetch_pc &&
        is_indirect_pointer_relocation_resource(*res) &&
        res->binding == b.indirect_pointer_binding &&
        res->size == b.indirect_pointer_source_bytes &&
        res->stride == b.indirect_pointer_source_stride &&
        b.indirect_pointer_source_bytes % sizeof(uint32_t) == 0u &&
        b.indirect_pointer_source_record_var && b.indirect_pointer_source_root_lo_var &&
        b.indirect_pointer_source_root_hi_var;
    if (!exact_source) {
        buf_op.how = "reject-indirect-pointer-source";
        ok = false;
        return true;
    }
    indirect_pointer_descriptor_source = true;
    return std::nullopt;
}

std::optional<bool> BufferCaseRoutes::title_null_buffer(const ShaderResource* res) {
    if (is_gta5_cf9200_no_backing_marker_candidate(*res)) {
        const GtaCf9200NoBackingAccess access = rdna2_gta5_cf9200_no_backing_site(in);
        if (!b.gta5_cf9200_no_backing_dispatch_validated ||
            !is_proven_gta5_cf9200_no_backing(*res) || res->fetch_pc != in.pc || is_format ||
            is_atomic || access == GtaCf9200NoBackingAccess::None ||
            (access == GtaCf9200NoBackingAccess::LoadZero && is_store) ||
            (access == GtaCf9200NoBackingAccess::DropStore && !is_store)) {
            buf_op.how = "reject-cf9200";
            ok = false;
            return true;
        }
        if (access == GtaCf9200NoBackingAccess::LoadZero) {
            const int destination = in.dst.value;
            const uint32_t old = vreg_old(b, rs, destination);
            rs.vreg[destination] = b.uconst(0u);
            predicate_write(b, rs, destination, old);
        }
        buf_op.how = "cf9200-no-backing";
        return true;
    }
    if (is_proven_null_nullable_raw_buffer(*res)) {
        // The final compile boundary already re-established the exact production bytes,
        // s7-sized x256 launch, marker set, and retained +0x20 zero-qword witness. Keep the
        // instruction half fail-closed too: only one dword load may synthesize zero and
        // only the three exact dword stores may disappear.
        const Gta5NullableOutputAccess access = rdna2_gta5_nullable_output_site(in);
        if (res->fetch_pc != in.pc || is_format || is_atomic ||
            access == Gta5NullableOutputAccess::None ||
            (access == Gta5NullableOutputAccess::LoadDword && is_store) ||
            (access == Gta5NullableOutputAccess::StoreDword && !is_store)) {
            buf_op.how = "reject-proven-null-nullable";
            ok = false;
            return true;
        }
        if (access == Gta5NullableOutputAccess::LoadDword) {
            const int d = in.dst.value;
            const uint32_t old = vreg_old(b, rs, d);
            rs.vreg[d] = b.uconst(0);
            predicate_write(b, rs, d, old);
        }
        buf_op.how = "proven-null-nullable";
        return true;
    }
    return std::nullopt;
}

std::optional<bool> BufferCaseRoutes::null_buffer(const ShaderResource* res) {
    if (is_optional_null_raw_load_buffer(*res)) {
        // Unlike NUM_RECORDS=0, this marker records an application-level optional
        // entry, not an architectural empty descriptor. Only the exact admitted RAW
        // dword load may consume it; stores, atomics, wider loads, and packet variants
        // stay fail-visible rather than inheriting drop-write behavior.
        if (!rdna2_optional_null_raw_load_shape(in)) {
            buf_op.how = "reject-optional-null-load";
            ok = false;
            return true;
        }
        const int d = in.dst.value;
        const uint32_t old = vreg_old(b, rs, d);
        rs.vreg[d] = b.uconst(0);
        predicate_write(b, rs, d, old);
        buf_op.how = "optional-null-load";
        return true;
    }
    if (is_proven_null_guarded_raw_store(*res)) {
        // The front half proved the exact pc74/76/78 consumer lies in GTA V's
        // dispatch-specialized null-output region. Accept only the raw store family;
        // a load, typed store, or atomic at the same pc must remain fail-visible rather
        // than inheriting a no-op from stale/malformed resource metadata.
        const bool supported_store =
            in.fmt == Rdna2Format::MUBUF && is_store && !is_format && !is_atomic &&
            (in.opcode == kMubufOpcodeStoreDword || in.opcode == kMubufOpcodeStoreDwordX2 ||
             in.opcode == kMubufOpcodeStoreDwordX4 || in.opcode == kMubufOpcodeStoreDwordX3) &&
            rdna2_gta5_null_guarded_raw_store_site(in);
        if (!supported_store || res->fetch_pc != in.pc) {
            buf_op.how = "reject-null-guarded-store";
            ok = false;
            return true;
        }
        buf_op.how = "null-guarded-store";
        return true;
    }
    if (is_zero_record_raw_buffer(*res)) {
        // Safe at the TOP here, unlike the format path: none of this block's three arms
        // (atomic, store-drop, load-fold) sets ok=false, so no later outcome can
        // contradict the label. A fail-visible guard added below must move this down.
        buf_op.how = "zero-record";
        // The front half proved all four live V# words at this exact instruction and
        // decoded NUM_RECORDS=0. RDNA2's OOB contract returns zero for every raw load
        // component, drops raw stores, and performs no memory operation for an atomic.
        // For atomics GLC=0 leaves VDATA untouched; GLC=1 returns the pre-op value, which
        // is zero for an empty descriptor. Apply that return only to active EXEC lanes,
        // exactly like an ordinary predicated VGPR write. Never declare or touch a dummy
        // binding: one empty operation cannot then leak state into another.
        if (is_atomic) {
            if (in.mubuf_glc) {
                const int d = in.dst.value;
                const uint32_t old = vreg_old(b, rs, d);
                rs.vreg[d] = b.uconst(0);
                predicate_write(b, rs, d, old);
            }
            return true;
        }
        if (is_store) return true;
        for (uint32_t k = 0; k < n; ++k) {
            const int d = in.dst.value + static_cast<int>(k);
            const uint32_t old = vreg_old(b, rs, d);
            rs.vreg[d] = b.uconst(0);
            predicate_write(b, rs, d, old);
        }
        return true;
    }
    return std::nullopt;
}

std::optional<bool> BufferCaseRoutes::selected_buffer_operands() {
    const bool exact_consumer = (in.pc == 156u && in.opcode == kMubufOpcodeLoadDwordX4 && n == 4u &&
                                 in.words[0] == 0xe0382000u && in.words[1] == 0x80020006u) ||
                                (in.pc == 158u && in.opcode == kMubufOpcodeLoadDwordX2 && n == 2u &&
                                 in.words[0] == 0xe0342010u && in.words[1] == 0x80020406u);
    if (b.gta5_selected_sbuffer_dispatch_validated && exact_consumer) {
        const bool exact_operands =
            in.fmt == Rdna2Format::MUBUF && !is_format && !is_store && !is_atomic && !raw_subword &&
            in.len_dwords == 2u && in.dst.kind == OperandKind::VGPR &&
            in.dst.value == (in.pc == 156u ? 0 : 4) && in.src[0].kind == OperandKind::VGPR &&
            in.src[0].value == 6 && in.src[1].kind == OperandKind::SGPR && in.src[1].value == 8 &&
            in.src[2].kind == OperandKind::InlineInt && in.src[2].value == 0;
        if (!exact_operands) {
            buf_op.how = "reject-selected-sbuffer-operands";
            ok = false;
            return true;
        }
        gta5_selected_sbuffer_consumer = true;
    }
    return std::nullopt;
}

}   // namespace prosper::gpu::ir
