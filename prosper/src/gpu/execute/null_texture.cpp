#include "gpu/execute/null_texture.hpp"
#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/skippable_instruction.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <algorithm>
#include <string_view>

namespace prosper::gpu {
namespace {
// Base address zero and all four DST_SEL fields (dword 3, bits 11:0) SQ_SEL_0. DST_SEL picks each
// returned channel after the fetch, so the other words cannot change the result: Kena binds such T#s
// with a width, a format and a V#-shaped upper half (#4592). One that selects a channel of memory still
// names address zero and stays refused.
// CONFIDENCE: HIGH on the selector semantics (RDNA2 ISA, T# DST_SEL).
bool t8_samples_constant_zero(const std::array<uint32_t, 8>& t8) {
    return t8[0] == 0u && (t8[1] & 0xffu) == 0u && (t8[3] & 0xfffu) == 0u;
}
}   // namespace

// image_load and image_load_mip, and the sample and gather4 families. A query such as image_get_resinfo
// (the dimensions) or image_get_lod (computed from the size) reads fields DST_SEL does not touch.
bool mimg_op_returns_selected_texels(uint32_t opcode) {
    const uint32_t sample = rdna2_mimg_sample_opcode(opcode);
    return opcode <= 0x01u || (sample >= 0x20u && sample <= 0x5fu);
}

bool t8_is_null_for_op(const std::array<uint32_t, 8>& t8, bool texel_read) {
    if (texel_read) return t8_samples_constant_zero(t8);
    return std::ranges::all_of(t8, [](uint32_t word) { return word == 0u; });
}

TextureSlotAnswer judge_rejected_texture(const SrtUse& use, const char* reject,
                                         const uint32_t* code, size_t dwords,
                                         SkippableInstructionQuery& skippable) {
    TextureSlotAnswer answer;
    // A store or an atomic to a null T# is a write to nowhere, and stays refused rather than being
    // made to look handled.
    if (use.is_storage_image || use.use_pc >= dwords) return answer;
    const Rdna2Inst in = rdna2_decode_one(code + use.use_pc, dwords - use.use_pc);
    if (in.fmt != Rdna2Format::MIMG) return answer;
    answer.pure_read = !rdna2_instruction_may_write_memory(in);
    if (reject && std::string_view(reject) == "base-zero" &&
        t8_is_null_for_op(use.t8, mimg_op_returns_selected_texels(in.opcode))) {
        answer.slot = TextureSlot::Null;
        return answer;
    }
    // #4796: words that are NOT A DESCRIPTOR AT ALL (no image type, an inverted range, a reserved
    // selector, an impossible base), read only by an instruction that scalar branches can skip, are a
    // slot the guest left unwritten. Kena's switch arms leave such slots holding stale ring bytes, and
    // whether those passed the screen decided admission run to run. A well-formed T# prosper does not
    // model, and a bad one that every scalar path reaches (alpha kill and divergent ifs included), stay
    // refused. CONFIDENCE: MED, and only while prosper's bytes are the GPU's: a table the guest
    // recycled under prosper (SDK<13, #2220) looks exactly like a stale slot. `[t8-unbound]` names
    // every slot this binds, and its RUN TOTAL counts them. See skippable_instruction.hpp.
    if (!answer.pure_read || !skippable.may_skip(use.use_pc)) return answer;
    // The second test catches stale bytes that happen to decode as a well-formed shape prosper does
    // not support: a T# whose base lies in no mapping the guest ever made cannot be a texture, while
    // one at GPU-only or lazily committed guest memory (host-unreadable) still is.
    const uint64_t base = decode_image_descriptor(use.t8.data()).base;
    if (image_reject_reason_is_not_a_descriptor(reject))
        answer.reason = reject;
    else if (!guest_mapped_readable(base, 1) && !prosper::guest_virtual_address_tracked(base))
        answer.reason = "base-names-no-guest-mapping";
    if (answer.reason) answer.slot = TextureSlot::Unwritten;
    return answer;
}

ShaderResource null_texture_resource(const SrtUse& use) {
    ShaderResource null;
    null.cls = ResourceClass::Texture;
    null.gpu_addr = 0;   // the two fields by which the validation and the backends know it
    null.size = 0;
    null.fetch_pc = use.use_pc;   // only THIS instruction resolves to it
    null.srt_offset = UINT32_MAX;
    null.sgpr_base = UINT32_MAX;
    // #3577: the shape is the consuming instruction's, from which the module declares its image. The
    // T# is all zeros and cannot say. A 1D instruction reads a one-row 2D image (image_descriptor_dim).
    if (use.mimg_dim != UINT32_MAX)
        null.img_dim = use.mimg_dim == 0u ? 1u : use.mimg_dim == 4u ? 5u : use.mimg_dim;
    return null;
}
}   // namespace prosper::gpu
