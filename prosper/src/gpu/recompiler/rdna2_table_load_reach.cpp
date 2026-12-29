#include "gpu/recompiler/rdna2_table_load_reach.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_scalar_results.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <algorithm>
#include <optional>
#include <set>

namespace prosper::gpu {
namespace {
bool writes_descriptor(const Rdna2Inst& in, int descriptor, int words, bool wave32) {
    bool writes = false;
    const auto visit = [&](int base, uint32_t width) {
        writes |= base < descriptor + words && descriptor < base + static_cast<int>(width);
    };
    for_each_scalar_write(in, visit, wave32);
    for (const auto& result : vector_scalar_results(in, wave32)) visit(result.base, result.width);
    return writes;
}

struct DescriptorWrites {
    std::set<uint32_t> pcs;   // the last writers of any of the words, over all paths
    bool launch = false;   // some path has none
};

// Looks backwards from `read`, the index of a reachable instruction.
DescriptorWrites last_writes(const std::vector<Rdna2Inst>& program, const ir::cfg::GuestCfg& cfg,
                             uint32_t read, int descriptor, int words, bool wave32) {
    DescriptorWrites found;
    std::vector<uint32_t> before{read};   // look at what stands in front of these instructions
    std::vector<uint32_t> block_of(program.size(), 0);
    for (uint32_t b = 0; b < cfg.blocks.size(); ++b)
        for (uint32_t i = cfg.blocks[b].first; i <= cfg.blocks[b].last; ++i) block_of[i] = b;
    std::vector<bool> done(cfg.blocks.size(), false);   // searched from its end
    while (!before.empty()) {
        uint32_t at = before.back();
        before.pop_back();
        const uint32_t block = block_of[at];
        const uint32_t first = cfg.blocks[block].first;
        while (at > first && !writes_descriptor(program[at - 1], descriptor, words, wave32)) --at;
        if (at > first) {
            found.pcs.insert(program[at - 1].pc);
            continue;
        }
        if (block == 0) found.launch = true;
        for (const uint32_t from : cfg.preds[block]) {
            if (done[from] || !cfg.reachable[from]) continue;
            done[from] = true;
            const uint32_t last = cfg.blocks[from].last;
            if (writes_descriptor(program[last], descriptor, words, wave32))
                found.pcs.insert(program[last].pc);
            else
                before.push_back(last);
        }
    }
    return found;
}
}   // namespace

bool table_load_reaches_read(const std::vector<Rdna2Inst>& program, uint32_t load_pc,
                             uint32_t read_pc, bool wave32) {
    const auto cfg = ir::cfg::build_guest_cfg(program, {});
    const auto home = std::ranges::find_if(cfg.blocks, [&](const auto& block) {
        return program[block.first].pc <= read_pc && read_pc <= program[block.last].pc;
    });
    if (home == cfg.blocks.end() || !cfg.reachable[home - cfg.blocks.begin()]) return true;
    uint32_t read = home->first;
    while (read < home->last && program[read].pc != read_pc) ++read;
    const bool image = program[read].fmt == Rdna2Format::MIMG;
    if (program[read].pc != read_pc || (!image && program[read].fmt != Rdna2Format::MUBUF))
        return true;
    const int descriptor = program[read].src[1].value, words = image ? 8 : 4;

    const auto writes = last_writes(program, cfg, read, descriptor, words, wave32);
    const auto load = std::ranges::find(program, load_pc, &Rdna2Inst::pc);
    return !writes.launch && writes.pcs == std::set{load_pc} && load != program.end() &&
           load->dst.value == descriptor;
}

std::map<uint32_t, uint32_t> loaded_buffer_keys(const std::vector<Rdna2Inst>& program,
                                                const ShaderResourceTable& resources, bool wave32) {
    std::map<uint32_t, uint32_t> keys;
    const auto descriptor_of = [&](const Rdna2Inst& in) -> std::optional<int> {
        const bool scalar = in.fmt == Rdna2Format::SMEM && in.opcode >= 0x08 && in.opcode <= 0x0c;
        if (!scalar && in.fmt != Rdna2Format::MUBUF) return std::nullopt;
        const Operand& descriptor = in.src[scalar ? 0 : 1];
        if (descriptor.kind != OperandKind::SGPR || resources.by_fetch_pc(in.pc))
            return std::nullopt;
        return descriptor.value;
    };
    if (std::ranges::none_of(program,
                             [&](const auto& in) { return descriptor_of(in).has_value(); }))
        return keys;
    struct Read {
        uint32_t pc, load_pc;
        int word;   // of the load's result, where the descriptor starts
        uint32_t key;
    };
    std::vector<Read> found;
    const auto cfg = ir::cfg::build_guest_cfg(program, {});
    for (uint32_t b = 0; b < cfg.blocks.size(); ++b) {
        if (!cfg.reachable[b]) continue;
        for (uint32_t i = cfg.blocks[b].first; i <= cfg.blocks[b].last; ++i) {
            const auto descriptor = descriptor_of(program[i]);
            if (!descriptor) continue;
            const auto writes = last_writes(program, cfg, i, *descriptor, 4, wave32);
            if (writes.launch || writes.pcs.size() != 1) continue;
            const auto load = std::ranges::find(program, *writes.pcs.begin(), &Rdna2Inst::pc);
            const bool immediate =
                load->src[1].kind == OperandKind::Special && load->src[1].value == 125;
            // An x8 load may bring two descriptors, and both are published under the load's offset.
            const int loaded = load->opcode == 0x03 ? 8 : 4;
            if (load->fmt == Rdna2Format::SMEM && (load->opcode == 0x02 || load->opcode == 0x03) &&
                immediate && load->dst.value <= *descriptor &&
                *descriptor + 4 <= load->dst.value + loaded &&
                resources.by_srt_offset(load->literal))
                found.push_back(
                    {program[i].pc, load->pc, *descriptor - load->dst.value, load->literal});
        }
    }
    // One resource has the key. Where reads through both descriptors of a load ask for it, one of the
    // two was not published (a null descriptor), and the key is taken for the first one's.
    for (const Read& read : found)
        if (read.word == 0 || std::ranges::none_of(found, [&](const Read& other) {
                return other.load_pc == read.load_pc && other.word != read.word;
            }))
            keys.emplace(read.pc, read.key);
    return keys;
}

std::vector<uint32_t> reads_through_loaded_descriptor(const std::vector<Rdna2Inst>& program) {
    std::vector<uint32_t> reads;
    const auto buffer_load = [](const Rdna2Inst& in) {
        return in.fmt == Rdna2Format::SMEM && in.opcode >= 0x08 && in.opcode <= 0x0c;
    };
    const auto wide = [&](const Rdna2Inst& in) { return buffer_load(in) && in.opcode >= 0x0a; };
    if (std::ranges::none_of(program, wide)) return reads;
    const auto cfg = ir::cfg::build_guest_cfg(program, {});
    for (uint32_t b = 0; b < cfg.blocks.size(); ++b) {
        if (!cfg.reachable[b]) continue;
        for (uint32_t i = cfg.blocks[b].first; i <= cfg.blocks[b].last; ++i) {
            const Rdna2Inst& in = program[i];
            const bool vector =
                in.fmt == Rdna2Format::MUBUF && in.opcode >= 0x0c && in.opcode <= 0x0f;
            const Operand& descriptor = in.src[vector ? 1 : 0];
            if ((!vector && !buffer_load(in)) || descriptor.kind != OperandKind::SGPR) continue;
            // Wave64: a mask write counts for both its words.
            const auto writes = last_writes(program, cfg, i, descriptor.value, 4, false);
            const bool loaded = std::ranges::all_of(writes.pcs, [&](uint32_t pc) {
                const Rdna2Inst& from = *std::ranges::find(program, pc, &Rdna2Inst::pc);
                return wide(from) && from.dst.value <= descriptor.value &&
                       descriptor.value + 4 <= from.dst.value + (2 << (from.opcode - 0x09));
            });
            if (!writes.launch && !writes.pcs.empty() && loaded) reads.push_back(in.pc);
        }
    }
    return reads;
}

bool chosen_buffers_have_one_load(const std::vector<Rdna2Inst>& program,
                                  const ShaderResourceTable* resources, bool wave32) {
    return !resources || std::ranges::all_of(resources->resources, [&](const ShaderResource& r) {
        return r.table_index_count == 0u ||
               r.table_selector_mode != BufferTableSelectorMode::DynamicSbufferByteOffset ||
               table_load_reaches_read(program, r.table_load_pc, r.fetch_pc, wave32);
    });
}
}   // namespace prosper::gpu
