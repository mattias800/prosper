// step_memory.cpp -- the steps of DS, MUBUF, MTBUF, MIMG, FLAT, VINTRP and EXP.
//
// A loaded lane is Defined when its address is. It is Arbitrary at an arbitrary address only for
// a bounds-checked read without side effects whose descriptor and scalar inputs are Defined
// (#5193); a store, an atomic, GDS and every form whose result depends on other lanes need a
// Defined address.
#include "gpu/recompiler/ir/analysis/step_builder.hpp"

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

}   // namespace

void StepBuilder::image_addresses(const Rdna2Inst& in, const Rdna2MemoryEffects& row,
                                  bool bounded) {
    const uint32_t count =
        row.address == Rdna2MemoryAddress::ImageResinfo ? 1u : rdna2_mimg_read_address_count(in);
    // Zero: an address shape the decoder does not describe (derivatives, A16, BVH, atomics).
    if (!count) read_word(kUnknownWord);
    for (uint32_t i = 0; i < count; ++i)
        read({.word = vgpr_word(rdna2_mimg_address_vgpr(in, i)), .must_be_defined = !bounded});
    const bool bvh = row.address == Rdna2MemoryAddress::ImageBvh32 ||
                     row.address == Rdna2MemoryAddress::ImageBvh64;
    read_defined(scalar_word(in.src[1].value), bvh || in.mimg_r128 ? 4 : 8);
    if (row.image_sampler) read_defined(scalar_word(in.src[2].value), 4);
}

void StepBuilder::memory_addresses(const Rdna2Inst& in, const Rdna2MemoryEffects& row,
                                   bool bounded) {
    const auto lane_words = [&](int first, uint32_t count, bool every_lane) {
        for (uint32_t i = 0; i < count; ++i)
            read({.word = vgpr_word(first + static_cast<int>(i)),
                  .every_lane = every_lane,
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
            read_defined(scalar_word(in.src[1].value), 4);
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
            if (saddr && in.flat_segment) read_defined(scalar_word(in.src[1].value), 2);
            break;
        }
        default: read_word(kUnknownWord); break;
    }
    if (row.implicit_reads & kRdna2ImplicitM0 || (row.gds_reads_m0 && in.ds_gds))
        read_defined(kM0Word, 1);
}

// The data an atomic combines: its returned old value depends on what earlier lanes and waves
// wrote, so an input that is not Defined poisons it.
void StepBuilder::memory_data(const Rdna2Inst& in, const Rdna2MemoryEffects& row) {
    if (row.access != Rdna2MemoryAccess::Atomic || in.fmt == Rdna2Format::DS) return;
    if (in.fmt != Rdna2Format::MUBUF) return read_word(kUnknownWord);   // image and flat atomics
    for (uint32_t i = 0; i < row.data_read_dwords; ++i)
        read({.word = vgpr_word(in.dst.value + static_cast<int>(i)), .must_be_defined = true});
}

void StepBuilder::interpolate(const Rdna2Inst& in, const Rdna2MemoryEffects& row) {
    if (options_.native_interpolation) {
        // CONFIDENCE: HIGH -- the native lowering takes P2 and MOV from a fragment input and folds
        // P1 into P2, so nothing holds the intermediate P1 leaves in hardware.
        if (rdna2_vintrp_is_p1(in)) read_word(kUnknownWord);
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
    memory_addresses(in, effects, arbitrary_read_form(in));
    memory_data(in, effects);
    // CONFIDENCE: MED -- LDS_ADDTID words are spill slots; until the analysis tracks them the
    // load is Hard (ADR 0038 keeps them as state words of their own).
    if (in.fmt == Rdna2Format::DS && in.opcode == 0xb1) read_word(kUnknownWord);
    const bool partial = effects.result_half != Rdna2MemoryHalf::Full || in.mimg_d16 ||
                         vector_write_depends_on_old_word(in, true);
    const WriteRule rule = partial ? WriteRule::LanePartial : WriteRule::LaneComplete;
    // The decoder counts DMASK and format components; the table counts the fixed widths, and the
    // returning forms the decoder leaves out.
    const uint32_t width =
        std::max<uint32_t>(rdna2_vgpr_write_count(in),
                           effects.data == Rdna2MemoryData::Fixed ? effects.data_write_dwords : 0u);
    int first = in.dst.value;
    if (in.fmt == Rdna2Format::FLAT && effects.access == Rdna2MemoryAccess::Atomic)
        first = static_cast<int>(in.words[1] >> 24);   // decoded dst is not VDST here
    if (!to_lds) write_vgprs(first, width, rule, /*loaded=*/true);
    if (status >= 0) write_vgprs(status, 1, WriteRule::LaneComplete, true);
    if (in.fmt == Rdna2Format::MIMG && in.mimg_lwe && !in.mimg_tfe)
        write_vgprs(first + static_cast<int>(width), 1, WriteRule::LaneComplete, true);
}

}   // namespace prosper::gpu::ir::analysis
