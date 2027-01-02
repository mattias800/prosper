#include "gpu/recompiler/rdna2_table_load_reach.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_scalar_results.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <algorithm>
#include <optional>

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

// The index of the instruction at `pc`, or the size of the program.
uint32_t index_of(const std::vector<Rdna2Inst>& program, uint32_t pc) {
    const auto found = std::ranges::lower_bound(program, pc, {}, &Rdna2Inst::pc);
    return static_cast<uint32_t>(found != program.end() && found->pc == pc ? found - program.begin()
                                                                           : program.size());
}
}   // namespace

DescriptorSources::DescriptorSources(const std::vector<Rdna2Inst>& program, bool wave32)
    : program_(program), wave32_(wave32), cfg_(ir::cfg::build_guest_cfg(program, {})),
      block_of_(program.size(), 0) {
    for (uint32_t b = 0; b < cfg_.blocks.size(); ++b)
        for (uint32_t i = cfg_.blocks[b].first; i <= cfg_.blocks[b].last; ++i) block_of_[i] = b;
}

bool DescriptorSources::reached(uint32_t pc) const {
    const uint32_t at = index_of(program_, pc);
    return at < program_.size() && !cfg_.blocks.empty() && cfg_.reachable[block_of_[at]];
}

// Looks backwards from `read`, the index of a reachable instruction.
std::optional<uint32_t> DescriptorSources::only_writer(uint32_t read, int descriptor,
                                                       int words) const {
    std::optional<uint32_t> found;
    const auto another = [&](uint32_t writer) {
        if (found && *found != writer) return true;
        found = writer;
        return false;
    };
    std::vector<uint32_t> before{read};   // look at what stands in front of these instructions
    std::vector<bool> done(cfg_.blocks.size(), false);   // searched from its end
    while (!before.empty()) {
        uint32_t at = before.back();
        before.pop_back();
        const uint32_t block = block_of_[at];
        const uint32_t first = cfg_.blocks[block].first;
        while (at > first && !writes_descriptor(program_[at - 1], descriptor, words, wave32_)) --at;
        if (at > first) {
            if (another(at - 1)) return std::nullopt;
            continue;
        }
        if (block == 0) return std::nullopt;   // the launch
        for (const uint32_t from : cfg_.preds[block]) {
            if (done[from] || !cfg_.reachable[from]) continue;
            done[from] = true;
            const uint32_t last = cfg_.blocks[from].last;
            if (!writes_descriptor(program_[last], descriptor, words, wave32_))
                before.push_back(last);
            else if (another(last))
                return std::nullopt;
        }
    }
    return found;
}

std::optional<uint32_t> DescriptorSources::load_of(uint32_t read_pc) const {
    if (!reached(read_pc)) return std::nullopt;
    const uint32_t read = index_of(program_, read_pc);
    const bool image = program_[read].fmt == Rdna2Format::MIMG;
    if (!image && program_[read].fmt != Rdna2Format::MUBUF) return std::nullopt;
    const int descriptor = program_[read].src[1].value;
    const auto writer = only_writer(read, descriptor, image ? 8 : 4);
    if (!writer || program_[*writer].dst.value != descriptor) return std::nullopt;
    return program_[*writer].pc;
}

bool DescriptorSources::load_reaches(uint32_t load_pc, uint32_t read_pc) const {
    return !reached(read_pc) || load_of(read_pc) == load_pc;
}

bool table_load_reaches_read(const std::vector<Rdna2Inst>& program, uint32_t load_pc,
                             uint32_t read_pc, bool wave32) {
    return DescriptorSources(program, wave32).load_reaches(load_pc, read_pc);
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
    const DescriptorSources sources(program, wave32);
    for (uint32_t b = 0; b < sources.cfg().blocks.size(); ++b) {
        if (!sources.cfg().reachable[b]) continue;
        for (uint32_t i = sources.cfg().blocks[b].first; i <= sources.cfg().blocks[b].last; ++i) {
            const auto descriptor = descriptor_of(program[i]);
            if (!descriptor) continue;
            const auto writer = sources.only_writer(i, *descriptor, 4);
            if (!writer) continue;
            const Rdna2Inst* load = &program[*writer];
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

bool chosen_buffers_have_one_load(const std::vector<Rdna2Inst>& program,
                                  const ShaderResourceTable* resources, bool wave32) {
    if (!resources) return true;
    std::optional<DescriptorSources> sources;
    return std::ranges::all_of(resources->resources, [&](const ShaderResource& r) {
        if (r.table_index_count == 0u ||
            r.table_selector_mode != BufferTableSelectorMode::DynamicSbufferByteOffset)
            return true;
        if (!sources) sources.emplace(program, wave32);
        return sources->load_reaches(r.table_load_pc, r.fetch_pc);
    });
}
}   // namespace prosper::gpu
