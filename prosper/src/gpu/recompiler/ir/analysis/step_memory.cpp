// step_memory.cpp -- the steps of DS, MUBUF, MTBUF, MIMG, FLAT, VINTRP and EXP.
//
// A loaded lane is Defined when its address is. It is Arbitrary at an arbitrary address only for
// a bounds-checked read without side effects whose descriptor and scalar inputs are Defined
// (#5193), and for a bounds-checked atomic, whose old value is Arbitrary for every lane when any
// active lane's input is. LDS atomics, GDS and the forms that take another lane's value need a
// Defined address.
#include "gpu/recompiler/ir/analysis/spill_slots.hpp"
#include "gpu/recompiler/ir/analysis/step_builder.hpp"
#include "gpu/recompiler/ir/analysis/vgpr_halves.hpp"

#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_loaded_arbitrary.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"

#include <algorithm>
#include <bit>

namespace prosper::gpu::ir::analysis {

namespace {

bool returns_data(const Rdna2Inst& in, const Rdna2MemoryEffects& row) {
    if (!row.write_if_glc) return true;
    switch (in.fmt) {
        case Rdna2Format::MUBUF: return in.mubuf_glc;
        case Rdna2Format::MIMG: return in.mimg_glc;
        case Rdna2Format::FLAT: return in.flat_glc;
        default: return true;
    }
}

bool redirected_to_lds(const Rdna2Inst& in, const Rdna2MemoryEffects& row) {
    return row.lds_redirect && (in.fmt == Rdna2Format::MUBUF ? in.mubuf_lds : in.flat_lds);
}

// CONFIDENCE: HIGH -- a FLAT-segment address can lie in the LDS aperture (ISA 70648 9.1).
bool may_write_lds(const Rdna2Inst& in, const Rdna2MemoryEffects& row) {
    const bool writes =
        row.access != Rdna2MemoryAccess::Load && row.access != Rdna2MemoryAccess::Interpolate;
    return (in.fmt == Rdna2Format::DS && !in.ds_gds && writes) || redirected_to_lds(in, row) ||
           (in.fmt == Rdna2Format::FLAT && in.flat_segment == 0 && writes);
}

bool image_address_layout(Rdna2MemoryAddress layout) {
    switch (layout) {
        case Rdna2MemoryAddress::Image:
        case Rdna2MemoryAddress::ImageMip:
        case Rdna2MemoryAddress::ImageResinfo:
        case Rdna2MemoryAddress::ImageMsaa:
        case Rdna2MemoryAddress::ImageBvh32:
        case Rdna2MemoryAddress::ImageBvh64: return true;
        default: return false;
    }
}

// The address dwords of an image access, 0 when nothing describes them. The decoder covers the
// 32-bit loads, samples and gathers; the rest is here.
uint32_t image_address_count(const Rdna2Inst& in, const Rdna2MemoryEffects& row) {
    if (const uint32_t count = rdna2_mimg_read_address_count(in)) return count;
    if (in.mimg_reserved || in.src[0].kind != OperandKind::VGPR) return 0;
    if (row.data == Rdna2MemoryData::ImageAtomic) {
        // CONFIDENCE: HIGH -- an atomic takes the coordinates of a load of its dimension, and packs
        // them alike under A16 (ISA 70648 8.2.4, Table 43).
        Rdna2Inst load = in;
        load.opcode = 0x00u;
        return image_address_count(load, rdna2_instruction_effects(load).memory);
    }
    if (in.mimg_a16) {
        // CONFIDENCE: HIGH -- an A16 load packs its coordinates two to a dword (ISA 70648 8.2.4).
        if (in.opcode > 0x01u) return 0;
        Rdna2Inst full = in;
        full.mimg_a16 = false;
        return (rdna2_mimg_read_address_count(full) + 1u) / 2u;
    }
    if (in.opcode == 0x60u)   // IMAGE_GET_LOD: the coordinates of a 2D sample
        return in.mimg_dim == 1u && !mimg_get_lod_has_address_controls(in) ? 2u : 0u;
    if (in.opcode < 0x68u || in.opcode > 0x6fu) return 0;
    // CONFIDENCE: HIGH -- IMAGE_SAMPLE_CD and its forms take the operands of IMAGE_SAMPLE_D and its
    // forms (ISA 70648 Table 43): 0x68-0x6f are {_O}{_C}{_CL} of the coarse sample.
    Rdna2Inst fine = in;
    fine.opcode = 0x22u | (in.opcode & 1u) | (in.opcode & 2u) << 2 | (in.opcode & 4u) << 2;
    return rdna2_mimg_read_address_count(fine);
}

}   // namespace

bool old_model_has_no_rule(const Rdna2Inst& in) {
    // ds_add_rtn_u32 (compute cs_19bf55d55002a803ede0f474 pc 58, read at 61): every active lane
    // receives the old LDS word, as with a load, but memory_read_completes_active_word lists only
    // loads.
    return in.fmt == Rdna2Format::DS && !in.ds_gds && in.opcode == 0x20;
}

// A buffer or image atomic: outside the resource it does nothing and returns zero, as a load does.
static bool bounds_checked_atomic(const Rdna2Inst& in, const Rdna2MemoryEffects& row) {
    return row.access == Rdna2MemoryAccess::Atomic &&
           (in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MIMG);
}

void StepBuilder::image_addresses(const Rdna2Inst& in, const Rdna2MemoryEffects& row,
                                  bool bounded) {
    const uint32_t count =
        row.address == Rdna2MemoryAddress::ImageResinfo ? 1u : image_address_count(in, row);
    // Zero: an address shape the decoder does not describe (A16 samples and rays, compare-and-swap).
    if (!count) read_word(kUnknownWord);
    for (uint32_t i = 0; i < count; ++i)
        read({.word = vgpr_word(rdna2_mimg_address_vgpr(in, i)),
              .any_active_lane = bounds_checked_atomic(in, row),
              .must_be_defined = !bounded});
    read_resource(scalar_word(in.src[1].value), rdna2_mimg_resource_words(in));
    if (row.image_sampler) read_resource(scalar_word(in.src[2].value), 4);
}

void StepBuilder::memory_addresses(const Rdna2Inst& in, const Rdna2MemoryEffects& row,
                                   bool bounded) {
    const auto lane_words = [&](int first, uint32_t count, bool every_lane) {
        for (uint32_t i = 0; i < count; ++i)
            read({.word = vgpr_word(first + static_cast<int>(i)),
                  .every_lane = every_lane,
                  .any_active_lane = bounds_checked_atomic(in, row),
                  .must_be_defined = !bounded});
    };
    if (image_address_layout(row.address)) return image_addresses(in, row, bounded);
    switch (row.address) {
        case Rdna2MemoryAddress::Fixed: {
            // CONFIDENCE: HIGH -- a swizzle, permute or bpermute lane receives a lane chosen by the
            // instruction or by data, so every lane's inputs must qualify; none is a load.
            const bool cross = row.access == Rdna2MemoryAccess::CrossLane;
            const uint32_t inputs = cross || row.access == Rdna2MemoryAccess::Atomic ? 3u : 1u;
            for (uint32_t k = 0; k < inputs && k < in.n_src; ++k)
                if (in.src[k].kind == OperandKind::VGPR)
                    lane_words(in.src[k].value, row.vsrc_dwords[k], cross);
            break;
        }
        case Rdna2MemoryAddress::Buffer: {
            lane_words(in.src[0].value, rdna2_vgpr_source_span(in, 0), false);
            if (!std::ranges::binary_search(options_.chosen_buffer_reads, in.pc))
                read_resource(scalar_word(in.src[1].value), 4);
            const size_t before = program_.reads.size();
            read_scalar_operand(in.src[2], 1);
            for (size_t i = before; i < program_.reads.size(); ++i)
                program_.reads[i].must_be_defined = true;
            break;
        }
        case Rdna2MemoryAddress::Flat: {
            const bool saddr = in.n_src > 1 && in.src[1].kind == OperandKind::SGPR;
            if (in.flat_segment == 3) read_word(kUnknownWord);
            lane_words(in.src[0].value, in.flat_segment == 0 || !saddr ? 2u : 1u, false);
            if (saddr && in.flat_segment) read_resource(scalar_word(in.src[1].value), 2);
            break;
        }
        default: read_word(kUnknownWord); break;
    }
    if (row.implicit_reads & kRdna2ImplicitM0 || (row.gds_reads_m0 && in.ds_gds))
        read_defined(kM0Word, 1);
}

// The data an atomic combines. The old value it returns depends on what the other lanes combined.
// CONFIDENCE: MED -- one Arbitrary input makes the old value Arbitrary and not Hard: a load that
// follows a store of an Arbitrary word may return it too.
void StepBuilder::memory_data(const Rdna2Inst& in, const Rdna2MemoryEffects& row) {
    if (row.access != Rdna2MemoryAccess::Atomic || in.fmt == Rdna2Format::DS) return;
    uint32_t dwords = row.data_read_dwords;
    if (row.data == Rdna2MemoryData::ImageAtomic)
        dwords = static_cast<uint32_t>(std::popcount(in.mimg_dmask & 0xfu));
    else if (in.fmt != Rdna2Format::MUBUF)
        return read_word(kUnknownWord);   // flat atomics and the image compare-and-swap
    for (uint32_t i = 0; i < dwords; ++i)
        read({.word = vgpr_word(in.dst.value + static_cast<int>(i)), .any_active_lane = true});
}

namespace {

// Whether `in` goes on to the next instruction with the same EXEC and neither reads nor writes VGPR
// `word`. Memory and image instructions are left out.
bool leaves_alone(const Rdna2Inst& in, int word) {
    switch (in.fmt) {
        case Rdna2Format::SOPP: return in.opcode == 0x0c;   // s_waitcnt
        case Rdna2Format::SMEM:
        case Rdna2Format::SOP1:
        case Rdna2Format::SOP2:
        case Rdna2Format::SOPC:
            return !rdna2_instruction_may_change_exec(in) && !rdna2_escapes_decoded_effects(in);
        case Rdna2Format::VOP1:
        case Rdna2Format::VOP2:
        case Rdna2Format::VOP3:
        case Rdna2Format::VOPC: break;
        default: return false;
    }
    const auto& effects = rdna2_instruction_effects(in);
    if (rdna2_instruction_may_change_exec(in) || effects.m0_relative != Rdna2M0Relative::None ||
        effects.writes_src0)
        return false;
    const auto covers = [word](int first, uint32_t count) {
        return word >= first && word < first + static_cast<int>(count);
    };
    if (in.dst.kind == OperandKind::VGPR && covers(in.dst.value, rdna2_vgpr_write_count(in)))
        return false;
    for (uint32_t k = 0; k < in.n_src; ++k)
        if (in.src[k].kind == OperandKind::VGPR &&
            covers(in.src[k].value, std::max(1u, rdna2_vgpr_source_span(in, k))))
            return false;
    return true;
}

// Whether nothing can see what a V_INTERP_P1 leaves in VDST: a P2 into the same word follows after
// instructions that leave it alone and cannot branch or change EXEC. A branch to one of them
// skips the P1 too.
bool p1_is_overwritten(std::span<const Rdna2Inst> rest) {
    const int word = rest.front().dst.value;
    for (const Rdna2Inst& in : rest.subspan(1)) {
        if (in.fmt != Rdna2Format::VINTRP) {
            if (!leaves_alone(in, word)) return false;
            continue;
        }
        if (in.dst.value == word) return !rdna2_vintrp_is_p1(in);
        if (in.src[0].kind == OperandKind::VGPR && in.src[0].value == word) return false;
    }
    return false;
}

// A D16 image result packs two components in each VGPR, so an odd count leaves the last one half
// written. A gather returns four whatever DMASK says, which shows in the number of VGPRs.
// CONFIDENCE: HIGH -- ISA 70648 8.2.2 (DMASK, D16).
bool d16_image_ends_in_half(const Rdna2Inst& in, uint32_t vgprs) {
    if (in.fmt != Rdna2Format::MIMG || !in.mimg_d16) return false;
    const auto components = static_cast<uint32_t>(std::popcount(in.mimg_dmask & 0xfu));
    return components % 2 != 0 && vgprs <= (components + 1) / 2;
}

}   // namespace

void StepBuilder::interpolate(const Rdna2Inst& in, const Rdna2MemoryEffects& row) {
    if (options_.native_interpolation) {
        // CONFIDENCE: HIGH -- the native lowering takes P2 and MOV from a fragment input and folds
        // P1 into P2, so nothing holds the intermediate P1 leaves in hardware.
        if (rdna2_vintrp_is_p1(in)) {
            if (p1_is_overwritten(rest_)) return;
            read_word(kUnknownWord);
        }
        return write_vgprs(in.dst.value, 1, WriteRule::LaneComplete);
    }
    for (uint32_t i = 0; i < row.vsrc_dwords[0]; ++i)
        read_word(vgpr_word(in.src[0].value + static_cast<int>(i)));
    read_defined(kM0Word, 1);
    write_vgprs(in.dst.value, 1,
                row.reads_old_vdst ? WriteRule::LanePartial : WriteRule::LaneComplete);
}

void StepBuilder::memory(const Rdna2Inst& in, const Rdna2InstructionEffects& row) {
    const Rdna2MemoryEffects& effects = row.memory;
    if (!effects.described) return unknown();
    if (!options_.addtid_slots.empty()) {
        if (is_addtid(in)) return addtid_spill(in);
        if (may_write_lds(in, effects)) forget_addtid_slots();
    }
    const bool writes_vgprs = effects.access == Rdna2MemoryAccess::Load ||
                              effects.access == Rdna2MemoryAccess::Atomic ||
                              effects.access == Rdna2MemoryAccess::CrossLane ||
                              effects.access == Rdna2MemoryAccess::Interpolate;
    if (!writes_vgprs || !returns_data(in, effects)) return;
    const bool to_lds = redirected_to_lds(in, effects);
    const int status = rdna2_tfe_status_vgpr(in);
    if (to_lds && status < 0) return;
    read_exec();
    if (effects.access == Rdna2MemoryAccess::Interpolate) return interpolate(in, effects);
    memory_addresses(in, effects, arbitrary_read_form(in) || bounds_checked_atomic(in, effects));
    memory_data(in, effects);
    const bool partial =
        effects.result_half != Rdna2MemoryHalf::Full || vector_write_depends_on_old_word(in, true);
    const WriteRule rule = partial ? WriteRule::LanePartial : WriteRule::LaneComplete;
    // The decoder counts DMASK and format components; the table counts the fixed widths, and the
    // returning forms the decoder leaves out.
    const uint32_t width =
        std::max<uint32_t>(rdna2_vgpr_write_count(in),
                           effects.data == Rdna2MemoryData::Fixed ? effects.data_write_dwords : 0u);
    int first = in.dst.value;
    if (in.fmt == Rdna2Format::FLAT && effects.access == Rdna2MemoryAccess::Atomic)
        first = static_cast<int>(in.words[1] >> 24);   // decoded dst is not VDST here
    if (const int half = written_half(in); half >= 0 && !to_lds && !options_.whole_vgprs)
        return write_half(first, half, /*loaded=*/true);
    if (!to_lds) {
        const size_t before = program_.writes.size();
        const uint32_t whole = width - (width && d16_image_ends_in_half(in, width) ? 1u : 0u);
        write_vgprs(first, whole, rule, /*loaded=*/true);
        write_vgprs(first + static_cast<int>(whole), width - whole, WriteRule::LanePartial, true);
        auto lost = WordWrite::Lost::No;
        if (options_.unruled_results && old_model_has_no_rule(in)) lost = WordWrite::Lost::Narrowed;
        for (size_t i = before; i < program_.writes.size(); ++i) program_.writes[i].lost = lost;
    }
    if (status >= 0) write_vgprs(status, 1, WriteRule::LaneComplete, true);
    if (in.fmt == Rdna2Format::MIMG && in.mimg_lwe && !in.mimg_tfe)
        write_vgprs(first + static_cast<int>(width), 1, WriteRule::LaneComplete, true);
}

}   // namespace prosper::gpu::ir::analysis
