#include "gpu/recompiler/rdna2_address_loads.hpp"

#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_scalar_results.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <algorithm>
#include <array>
#include <map>

namespace prosper::gpu {
namespace {
bool raw_scalar_load(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SMEM && in.opcode <= kSmemOpcodeLoadDwordX16;
}
bool scalar_buffer_load(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SMEM && in.opcode >= 0x08 && in.opcode <= 0x0c;
}
// buffer_load_format_x .. _xyzw, buffer_load_ubyte .. _dwordx3, buffer_store_dword .. _dwordx3, and the
// 32-bit atomics that have a SPIR-V instruction of their own
bool vector_buffer_access(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::MUBUF &&
           (in.opcode <= 0x03 || (in.opcode >= 0x08 && in.opcode <= 0x0f) ||
            (in.opcode >= 0x1c && in.opcode <= 0x1f) ||
            (in.opcode >= kMubufOpcodeAtomicSwap && in.opcode <= kMubufOpcodeAtomicXor &&
             in.opcode != kMubufOpcodeAtomicConditionalSub));
}
bool scalar_register(const Operand& operand) {
    return operand.kind == OperandKind::SGPR ||
           (operand.kind == OperandKind::Special && operand.value >= 106 && operand.value <= 124);
}

bool is_vector_move(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::VOP1 && in.opcode == 0x01;
}

class ScalarOrigins {
public:
    explicit ScalarOrigins(const std::vector<Rdna2Inst>& ins) : program(ins) {
        for (uint32_t b = 0; b < cfg.blocks.size(); ++b)
            for (uint32_t i = cfg.blocks[b].first; i <= cfg.blocks[b].last; ++i) block_of[i] = b;
        for (uint32_t i = 0; i < program.size(); ++i) {
            const auto add = [&](int base, uint32_t width) {
                for (int reg = base; reg < base + static_cast<int>(width); ++reg)
                    if (reg >= 0 && reg < static_cast<int>(writers.size()) &&
                        (writers[reg].empty() || writers[reg].back() != i))
                        writers[reg].push_back(i);
            };
            // Wave64: a mask write counts for both its words.
            for_each_scalar_write(program[i], add, false);
            for (const auto& result : vector_scalar_results(program[i], false))
                add(result.base, result.width);
            if ((program[i].fmt == Rdna2Format::VOP3 && program[i].opcode == 0x361) ||
                is_vector_move(program[i]))
                spills[program[i].dst.value].push_back(i);
        }
    }

    [[nodiscard]] bool reachable(uint32_t at) const {
        return !program[at].is_end && cfg.reachable[block_of[at]];
    }

    // The last writers of `reg` before `at`, over all paths.
    [[nodiscard]] std::set<uint32_t> last_writers(uint32_t at, int reg) const {
        std::set<uint32_t> found;
        if (reg < 0 || reg >= static_cast<int>(writers.size())) return found;
        const auto& all = writers[reg];
        std::set<uint32_t> searched;   // blocks, from their ends
        std::vector<uint32_t> before{at};
        while (!before.empty()) {
            const uint32_t end = before.back();
            before.pop_back();
            // The end of a block stands for the place behind its last instruction.
            const bool whole = end >= program.size();
            const uint32_t block = whole ? end - program.size() : block_of[end];
            const uint32_t stop = whole ? cfg.blocks[block].last + 1 : end;
            const auto next = std::ranges::lower_bound(all, stop);
            if (next != all.begin() && *std::prev(next) >= cfg.blocks[block].first) {
                found.insert(*std::prev(next));
                continue;
            }
            for (const uint32_t from : cfg.preds[block])
                if (cfg.reachable[from] && searched.insert(from).second)
                    before.push_back(static_cast<uint32_t>(program.size()) + from);
        }
        return found;
    }

    // Whether the `words` registers from `base` are numbers that the program made, at `at`. `through`
    // gets the loads they come from.
    bool own_numbers(uint32_t at, int base, int words, std::set<uint32_t>& through) const {
        struct Read {
            uint32_t at;
            int reg;
            bool of_load;   // it is the address of a load, which may be anything that load can use
        };
        std::vector<Read> open;
        std::set<uint32_t> seen;
        bool written = false;
        for (int k = 0; k < words; ++k) {
            open.push_back({at, base + k, false});
            written |= !last_writers(at, base + k).empty();
        }
        if (!written) return false;
        while (!open.empty()) {
            const Read read = open.back();
            open.pop_back();
            for (const uint32_t writer : last_writers(read.at, read.reg)) {
                const Rdna2Inst& in = program[writer];
                if (in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeGetpcB64) {
                    if (!read.of_load) return false;
                    continue;
                }
                if (!seen.insert(writer).second) continue;
                if (raw_scalar_load(in)) {
                    through.insert(in.pc);
                    if (scalar_register(in.src[0]))
                        for (int k = 0; k < 2; ++k)
                            open.push_back({writer, in.src[0].value + k, true});
                    if (scalar_register(in.src[1])) open.push_back({writer, in.src[1].value, true});
                } else if (in.fmt == Rdna2Format::SOP1 || in.fmt == Rdna2Format::SOP2 ||
                           in.fmt == Rdna2Format::SOPK) {
                    for (uint32_t s = 0; s < in.n_src; ++s) {
                        const uint32_t width = scalar_alu_source_words(in, s);
                        if (!scalar_register(in.src[s]) || width == UINT32_MAX) continue;
                        for (uint32_t k = 0; k < width; ++k)
                            open.push_back(
                                {writer, in.src[s].value + static_cast<int>(k), read.of_load});
                    }
                    for (uint32_t k = 0; k < scalar_implicit_destination_read_width(in); ++k)
                        open.push_back({writer, in.dst.value + static_cast<int>(k), read.of_load});
                } else if ((in.fmt == Rdna2Format::VOP3 && in.opcode == 0x360) ||
                           (in.fmt == Rdna2Format::VOP1 && in.opcode == 0x02)) {
                    for (const uint32_t spill : puts_into(in.src[0].value))
                        open.push_back({spill, program[spill].src[0].value, read.of_load});
                }
            }
        }
        return true;
    }

    // Where the program puts a scalar word into some lane of that register, or of one it is copied from.
    [[nodiscard]] std::vector<uint32_t> puts_into(int vgpr) const {
        std::vector<uint32_t> puts;
        std::set<int> seen{vgpr};
        std::vector<int> open{vgpr};
        while (!open.empty()) {
            const auto found = spills.find(open.back());
            open.pop_back();
            if (found == spills.end()) continue;
            for (const uint32_t put : found->second) {
                const Operand& source = program[put].src[0];
                if (scalar_register(source))
                    puts.push_back(put);
                else if (source.kind == OperandKind::VGPR && seen.insert(source.value).second)
                    open.push_back(source.value);
            }
        }
        return puts;
    }

    // The offset of the one immediate load that brings the whole descriptor on every path, also when
    // the program copied it since.
    [[nodiscard]] std::optional<uint32_t> key(uint32_t at, int descriptor) const {
        uint32_t load = 0;
        int first = 0;   // the word of the load that the descriptor starts with
        for (int k = 0; k < 4; ++k) {
            uint32_t reader = at;
            int reg = descriptor + k;
            for (uint32_t copies = 0;; ++copies) {
                const auto found = last_writers(reader, reg);
                if (found.size() != 1 || copies == 8) return std::nullopt;
                reader = *found.begin();
                const Rdna2Inst& in = program[reader];
                if (in.fmt != Rdna2Format::SOP1 ||
                    (in.opcode != kSop1OpcodeMovB32 && in.opcode != kSop1OpcodeMovB64))
                    break;
                if (!scalar_register(in.src[0])) return std::nullopt;
                reg = in.src[0].value + (reg - in.dst.value);
            }
            const int word = reg - program[reader].dst.value;
            if (k == 0) {
                load = reader;
                first = word;
            } else if (load != reader || word != first + k) {
                return std::nullopt;
            }
        }
        const Rdna2Inst& in = program[load];
        const bool immediate = in.src[1].kind == OperandKind::Special && in.src[1].value == 125;
        if (in.fmt != Rdna2Format::SMEM || (in.opcode != 0x02 && in.opcode != 0x03) || !immediate ||
            first < 0 || first + 4 > (in.opcode == 0x03 ? 8 : 4))
            return std::nullopt;
        return in.literal;
    }

private:
    const std::vector<Rdna2Inst>& program;
    ir::cfg::GuestCfg cfg = ir::cfg::build_guest_cfg(program, {});
    std::vector<uint32_t> block_of = std::vector<uint32_t>(program.size(), 0);
    std::array<std::vector<uint32_t>, 128> writers;   // of each register, in order
    std::map<int, std::vector<uint32_t>> spills;   // V_WRITELANE and V_MOV into each VGPR
};
}   // namespace

std::vector<AddressLoad> address_loads(const std::vector<Rdna2Inst>& program) {
    std::vector<AddressLoad> loads;
    for (const Rdna2Inst& in : program) {
        const FlatAccessInfo access = flat_access_info(in.opcode);
        if (in.fmt == Rdna2Format::FLAT ? in.flat_segment != 1u && access.valid && !in.flat_lds &&
                                              (!access.store || access.bits == 32u)
                                        : rdna2_mimg_is_bvh(in))
            loads.push_back({.pc = in.pc});
    }
    const auto candidate = [](const Rdna2Inst& in) {
        return raw_scalar_load(in) || scalar_buffer_load(in) || vector_buffer_access(in);
    };
    if (std::ranges::none_of(program, candidate)) return loads;
    const ScalarOrigins origins(program);
    // A load of descriptor words is of no use to the program itself: only what reads through them is.
    std::set<uint32_t> data;
    for (const uint32_t pc : rdna2_raw_data_loads(program)) data.insert(pc);
    for (const uint32_t pc : rdna2_proven_smem_pointer_loads(program)) data.erase(pc);
    for (uint32_t i = 0; i < program.size(); ++i) {
        const Rdna2Inst& in = program[i];
        const bool raw = raw_scalar_load(in);
        if (!candidate(in) || (raw && in.opcode != 0x00 && !data.contains(in.pc)) ||
            (raw && in.opcode == kSmemOpcodeLoadDwordX2 &&
             rdna2_x2_load_feeds_only_descriptors(program, i)) ||
            !origins.reachable(i))
            continue;
        const Operand& base = in.src[vector_buffer_access(in) ? 1 : 0];
        AddressLoad load{.pc = in.pc};
        if (!scalar_register(base) ||
            !origins.own_numbers(i, base.value, raw ? 2 : 4, load.through))
            continue;
        if (!raw) load.descriptor_key = origins.key(i, base.value);
        loads.push_back(std::move(load));
    }
    return loads;
}

static bool unresolved(const AddressLoad& load, const ShaderResourceTable& resources) {
    return !resources.by_fetch_pc(load.pc) &&
           !(load.descriptor_key && resources.by_srt_offset(*load.descriptor_key));
}

bool has_unresolved_address_load(const std::vector<AddressLoad>& loads,
                                 const ShaderResourceTable& resources) {
    return std::ranges::any_of(
        loads, [&](const AddressLoad& load) { return unresolved(load, resources); });
}

std::set<uint32_t>
unresolved_address_loads(const std::vector<AddressLoad>& loads,
                         const ShaderResourceTable& resources,
                         const std::unordered_set<uint32_t>& descriptor_fragments) {
    std::set<uint32_t> pcs;
    for (const AddressLoad& load : loads)
        if (!descriptor_fragments.contains(load.pc) && unresolved(load, resources)) {
            pcs.insert(load.pc);
            pcs.insert(load.through.begin(), load.through.end());
        }
    return pcs;
}
}   // namespace prosper::gpu
