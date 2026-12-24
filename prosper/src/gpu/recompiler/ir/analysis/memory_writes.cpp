// memory_writes.cpp -- see memory_writes.hpp.
#include "gpu/recompiler/ir/analysis/memory_writes.hpp"

#include "gpu/recompiler/ir/analysis/spill_slots.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"

#include <bit>
#include <utility>

namespace prosper::gpu::ir::analysis {
namespace {

struct Operands {
    std::vector<MemoryWriteWord> words;

    void vgprs(WriteInput role, int first, uint32_t count) {
        for (uint32_t i = 0; i < count; ++i)
            words.push_back({role, vgpr_word(first + static_cast<int>(i))});
    }
    void unknown(WriteInput role) { words.push_back({role, kUnknownWord}); }
};

// CONFIDENCE: HIGH -- a store or atomic takes the coordinates of a load of the same dimension, and
// packs them alike under A16 (ISA 70648 8.2.4, Table 43).
void image_operands(const Rdna2Inst& in, const Rdna2MemoryEffects& row, Operands& out) {
    Rdna2Inst load = in;
    load.opcode = row.address == Rdna2MemoryAddress::ImageMip ? 0x01u : 0x00u;
    load.mimg_a16 = false;
    uint32_t count = rdna2_mimg_read_address_count(load);
    if (in.mimg_a16) count = in.mimg_nsa ? 0u : (count + 1u) / 2u;
    if (!count) out.unknown(WriteInput::Address);
    for (uint32_t i = 0; i < count; ++i)
        out.vgprs(WriteInput::Address, rdna2_mimg_address_vgpr(in, i), 1);
    uint32_t dwords = 0;
    switch (row.data) {
        case Rdna2MemoryData::ImageDmask:
            dwords = static_cast<uint32_t>(std::popcount(in.mimg_dmask & 0xfu));
            if (in.mimg_d16) dwords = (dwords + 1u) / 2u;
            break;
        case Rdna2MemoryData::ImageAtomic:
        case Rdna2MemoryData::ImageAtomicCompare:
            dwords = static_cast<uint32_t>(std::popcount(in.mimg_dmask & 0xfu));
            break;
        default: break;
    }
    if (!dwords) return out.unknown(WriteInput::Data);
    out.vgprs(WriteInput::Data, in.dst.value, dwords);
}

void operands_of(const Rdna2Inst& in, const Rdna2MemoryEffects& row, Operands& out) {
    switch (in.fmt) {
        case Rdna2Format::DS:
            for (uint32_t k = 0; k < in.n_src && k < 3; ++k)
                if (in.src[k].kind == OperandKind::VGPR && row.vsrc_dwords[k])
                    out.vgprs(k ? WriteInput::Data : WriteInput::Address, in.src[k].value,
                              row.vsrc_dwords[k]);
            if (row.implicit_reads & kRdna2ImplicitM0 || (row.gds_reads_m0 && in.ds_gds))
                out.words.push_back({WriteInput::Address, kM0Word});
            return;
        case Rdna2Format::MUBUF:
        case Rdna2Format::MTBUF: {
            out.vgprs(WriteInput::Address, in.src[0].value, rdna2_vgpr_source_span(in, 0));
            const Operand& offset = in.src[2];
            if (offset.kind == OperandKind::SGPR ||
                (offset.kind == OperandKind::Special && offset.value >= 106 && offset.value <= 124))
                out.words.push_back({WriteInput::Address, scalar_word(offset.value)});
            out.vgprs(WriteInput::Data, in.dst.value, row.data_read_dwords);
            return;
        }
        case Rdna2Format::MIMG: image_operands(in, row, out); return;
        case Rdna2Format::FLAT: {
            const bool saddr = in.n_src > 1 && in.src[1].kind == OperandKind::SGPR;
            if (in.src[0].kind == OperandKind::VGPR)
                out.vgprs(WriteInput::Address, in.src[0].value,
                          in.flat_segment == 0 || !saddr ? 2u : 1u);
            if (saddr)
                for (int w = 0; w < 2; ++w)
                    out.words.push_back({WriteInput::Address, scalar_word(in.src[1].value + w)});
            out.vgprs(WriteInput::Data, static_cast<int>(in.words[1] >> 8 & 0xffu),
                      row.data_read_dwords);
            return;
        }
        default: return;
    }
}

}   // namespace

const char* write_input_name(WriteInput role) {
    switch (role) {
        case WriteInput::Address: return "address";
        case WriteInput::Data: return "data";
        case WriteInput::Lanes: return "lanes";
    }
    return "?";
}

std::vector<MemoryWriteWord> memory_write_words(const Rdna2Inst& in) {
    const Rdna2InstructionEffects& row = rdna2_instruction_effects(in);
    Operands out;
    if (row.status == Rdna2EffectsStatus::Memory && row.memory.described &&
        (row.memory.access == Rdna2MemoryAccess::Store ||
         row.memory.access == Rdna2MemoryAccess::Atomic) &&
        !is_addtid(in))
        operands_of(in, row.memory, out);
    return std::move(out.words);
}

std::vector<WordId> sent_words(const Rdna2Inst& in) {
    std::vector<WordId> words;
    for (const MemoryWriteWord& written : memory_write_words(in)) words.push_back(written.word);
    if (in.fmt == Rdna2Format::EXP)
        for (uint32_t k = 0; k < in.n_src; ++k) {
            const uint32_t components = in.exp_compr ? 3u << (2u * k) : 1u << k;
            if ((in.exp_en & components) && in.src[k].kind == OperandKind::VGPR)
                words.push_back(vgpr_word(in.src[k].value));
        }
    return words;
}

std::vector<MemoryWriteInput> memory_write_inputs(const cfg::GuestCfg& cfg,
                                                  std::span<const Rdna2Inst> ins,
                                                  const WordFacts& facts) {
    std::vector<MemoryWriteInput> inputs;
    for (uint32_t block = 0; block < cfg.blocks.size(); ++block) {
        if (!facts.facts_at_entry(block)) continue;
        for (uint32_t i = cfg.blocks[block].first; i <= cfg.blocks[block].last; ++i) {
            const auto words = memory_write_words(ins[i]);
            if (words.empty()) continue;
            const FactState state = facts.facts_at(block, i);
            const auto add = [&](WriteInput role, WordId word) {
                const auto validity =
                    word == kUnknownWord
                        ? Validity::Hard
                        : facts.lanes().validity(facts.fact(state, word), facts.exec_before(i));
                inputs.push_back({i, ins[i].pc, role, word, validity});
            };
            add(WriteInput::Lanes, kExecWord);
            for (const auto& [role, word] : words) add(role, word);
        }
    }
    return inputs;
}

bool takes_only_defined(const WordFacts& facts, uint32_t block, uint32_t inst, const Rdna2Inst& in,
                        WordId word) {
    // The step lists what decides a result, sent_words what a store, atomic or export takes.
    const auto read = facts.read_validity(block, inst, word);
    if (read && *read != Validity::Defined) return false;
    const auto sent = sent_words(in);
    return std::ranges::find(sent, word) != sent.end()
               ? facts.validity(block, inst, word) == Validity::Defined
               : read.has_value();
}

}   // namespace prosper::gpu::ir::analysis
