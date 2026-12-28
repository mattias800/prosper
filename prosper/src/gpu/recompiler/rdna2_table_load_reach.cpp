#include "gpu/recompiler/rdna2_table_load_reach.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_scalar_results.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <algorithm>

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
            const Rdna2Inst& writer = program[at - 1];
            if (writer.pc != load_pc || writer.dst.value != descriptor) return false;
            continue;
        }
        if (block == 0) return false;   // the launch
        for (const uint32_t from : cfg.preds[block]) {
            if (done[from] || !cfg.reachable[from]) continue;
            done[from] = true;
            const uint32_t last = cfg.blocks[from].last;
            if (writes_descriptor(program[last], descriptor, words, wave32)) {
                if (program[last].pc != load_pc || program[last].dst.value != descriptor)
                    return false;
                continue;
            }
            before.push_back(last);
        }
    }
    return true;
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
