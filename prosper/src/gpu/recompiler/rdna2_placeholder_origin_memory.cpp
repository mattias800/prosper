// A memory result has its own input/safety obligation, independently of its address roots.
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_placeholder_origin_memory.hpp"
#include "gpu/recompiler/rdna2_placeholder_origin_trace.hpp"
#include "gpu/recompiler/rdna2_loaded_arbitrary.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"

namespace prosper::gpu {
void note_placeholder_scalar_load(const SpirvCompute& b, const RegState& rs, const Rdna2Inst& in) {
    if (in.fmt != Rdna2Format::SMEM) return;
    bool supplied = true, writes = false;
    for_each_scalar_write(in, [&](int base, uint32_t width) {
        writes = true;
        for (uint32_t k = 0; k < width; ++k) {
            const int word = base + static_cast<int>(k);
            const auto roots = rs.sreg_loop_blanket.find(word);
            supplied = supplied && rs.sreg.contains(word) && rs.sreg.at(word) != 0 &&
                       !sreg_word_may_be_fabricated(rs, word) &&
                       !rs.unavailable_saved_mask_words.contains(word) &&
                       (roots == rs.sreg_loop_blanket.end() || roots->second.empty());
        }
    });
    settle_memory_contract(in.pc, writes && supplied);
    // Called after successful emission and scalar-write bookkeeping. Scalar loads publish
    // resolved resource/embedded-table data; their address is not the loaded word's value.
    const auto* p = rs.placeholder_origin_program ? rs.placeholder_origin_program.get()
                                                  : b.placeholder_origin_program.get();
    if (!p || !p->observations) return;
    ++p->observations->revision;
    auto [at, inserted] =
        p->observations->arbitrary_memory_results.emplace(in.pc, writes && supplied);
    if (!inserted) at->second = at->second && writes && supplied;
    if (at->second)
        note_placeholder_native_input(b, rs, in);
    else
        p->observations->native_inputs.erase(in.pc);
}

namespace {
// Every value the program computes for this MUBUF's address is the guest's. Only lanes that a write of
// it left out can hold another, and an atomic there would corrupt memory on the console too.
bool address_computed_in_lanes(const PlaceholderOriginProgram& program, const Rdna2Inst& in) {
    std::vector<PlaceholderWord> words;
    if (in.src[0].kind == OperandKind::VGPR)
        for (uint32_t k = 0; k < vector_provenance_source_span(in, 0); ++k)
            words.push_back({PlaceholderFile::Vector, in.src[0].value + static_cast<int>(k)});
    if (in.src[2].kind == OperandKind::SGPR)
        words.push_back({PlaceholderFile::Scalar, in.src[2].value});
    if (words.empty()) return false;
    const detail::PlaceholderOriginTrace trace(program);
    using Lanes = detail::PlaceholderOriginTrace::Lanes;
    // A trace that finds no root at all says so with these.
    const auto none = [&](const PlaceholderRoot& root) {
        return root.origin == PlaceholderOrigin::LostDefinition && root.pc == in.pc &&
               std::ranges::find(words, root.word) != words.end();
    };
    // The other lanes may hold what the program gave them before the last write. Of that, prosper must
    // not have lost anything: only a register that nothing ever loaded is left.
    return std::ranges::all_of(trace.before(in.pc, words, 1000000, Lanes::Active), none) &&
           std::ranges::all_of(trace.before(in.pc, words, 1000000, Lanes::All),
                               [&](const auto& root) {
                                   return none(root) || root.origin == PlaceholderOrigin::Unloaded;
                               });
}

// A buffer or image whose descriptor or scalar offset is doubted, though prosper has a number for
// every word in doubt. The load reads through whatever they say, and the trace follows each of them
// (PlaceholderOriginTrace::sources): a word that prosper lost is found there.
bool holds_doubted_resource(const RegState& rs, const Rdna2Inst& in) {
    const auto held = [&](const Operand& first, uint32_t words) {
        for (int reg = first.value; reg < first.value + static_cast<int>(words); ++reg)
            if (rs.unavailable_saved_mask_words.contains(reg) ||
                (rs.sreg_merge_placeholder.contains(reg) && !rs.sreg.contains(reg)))
                return false;
        return true;
    };
    if (in.src[1].kind != OperandKind::SGPR) return false;
    if (in.fmt == Rdna2Format::MIMG)
        return held(in.src[1], rdna2_mimg_resource_words(in)) &&
               (!rdna2_mimg_reads_sampler(in) ||
                (in.src[2].kind == OperandKind::SGPR && held(in.src[2], 4)));
    if (in.fmt != Rdna2Format::MUBUF && in.fmt != Rdna2Format::MTBUF) return false;
    const Operand& offset = in.src[2];
    if (!held(in.src[1], 4) || (offset.kind == OperandKind::Special && offset.value == 253))
        return false;
    return (offset.kind != OperandKind::SGPR && offset.kind != OperandKind::Special) ||
           held(offset, 1);
}
}   // namespace

void note_placeholder_memory_contract(const SpirvCompute& b, const RegState& rs,
                                      const Rdna2Inst& in, const ScalarSourceMarks& source) {
    const auto* p = rs.placeholder_origin_program ? rs.placeholder_origin_program.get()
                                                  : b.placeholder_origin_program.get();
    if (!p || !p->observations) return;
    const bool memory = in.fmt == Rdna2Format::DS || in.fmt == Rdna2Format::FLAT ||
                        in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF ||
                        in.fmt == Rdna2Format::MIMG || in.fmt == Rdna2Format::SMEM;
    if (!memory || in.fmt == Rdna2Format::SMEM) return;
    // A genuine address without borrowed loop assumptions supplies the existing result.
    const bool genuine_address =
        !source.placeholder && source.blanket_roots.empty() && source.scoped_blanket_roots.empty();
    // An address that only the lanes about to use it hold is as good for them.
    const bool address_in_lanes =
        genuine_address || (vector_word_defined_in_exec(rs, source, rs.exec) &&
                            source_roots_in_exec(rs, source, rs.exec).empty());
    bool contract = arbitrary_read_form(in) &&
                    (arbitrary_read_resource_genuine(rs, in) || holds_doubted_resource(rs, in));
    // A buffer atomic that returns the old value (GLC) reads memory as a load does; the data it adds
    // is no more part of the result than an earlier store's is of a load's. What its address owes is
    // the trace's to follow, as for a load; a lost address is refused where the atomic is lowered.
    if (in.fmt == Rdna2Format::MUBUF && rdna2_instruction_may_write_memory(in))
        contract = !in.mubuf_lds && rdna2_vgpr_write_count(in) != 0 &&
                   arbitrary_read_resource_genuine(rs, in);
    // An LDS atomic that returns the old word the same: DS_*_RTN_*32, from ADD to MAX.
    const bool lds_atomic = in.fmt == Rdna2Format::DS && in.opcode >= 0x20u && in.opcode <= 0x33u;
    if (lds_atomic)
        contract = !in.ds_gds && rdna2_vgpr_write_count(in) == 1 && address_in_lanes;
    else if (in.fmt == Rdna2Format::DS)
        contract = contract && (b.lds_bounded || address_in_lanes);
    if (in.fmt == Rdna2Format::FLAT)
        contract = !rdna2_instruction_may_write_memory(in) &&
                   (address_in_lanes ||
                    dispatcher_arbitrary_read(in, {}, {}, false, b.indirect_pointer_proof));
    ++p->observations->revision;
    auto [at, inserted] = p->observations->arbitrary_memory_results.emplace(in.pc, contract);
    if (!inserted) at->second = at->second && contract;
    settle_memory_contract(in.pc, contract);
}
} // namespace prosper::gpu
