#include "gpu/execute/looped_descriptor_loads.hpp"

#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/sopp_cfg.hpp"

#include <algorithm>
#include <optional>
#include <set>
#include <span>

namespace prosper::gpu {
namespace {

constexpr int kVccHi = 107;

bool scalar_register(const Operand& operand) {
    return (operand.kind == OperandKind::SGPR || operand.kind == OperandKind::Special) &&
           operand.value >= 0 && operand.value <= kVccHi;
}

// s_cmov and s_bitset leave some of what was there.
bool keeps_its_destination(uint32_t sop1) {
    return sop1 == 0x05u || sop1 == 0x06u || (sop1 >= 0x1bu && sop1 <= 0x1eu);
}

// The instructions from the first head of a loop around `at` to the last branch back over it.
std::span<const Rdna2Inst> loops_around(const std::vector<Rdna2Inst>& program, size_t at) {
    const uint32_t pc = program[at].pc;
    std::optional<uint32_t> head;
    size_t end = at;
    for (size_t i = at; i < program.size(); ++i) {
        if (!sopp_is_branch(program[i]) || sopp_branch_target(program[i]) > pc) continue;
        const auto target = static_cast<uint32_t>(sopp_branch_target(program[i]));
        head = std::min(head.value_or(target), target);
        end = i;
    }
    if (!head) return {};
    const auto first = std::ranges::lower_bound(program, *head, {}, &Rdna2Inst::pc);
    return {first, program.begin() + static_cast<std::ptrdiff_t>(end) + 1};
}

struct LoopBody {
    std::span<const Rdna2Inst> body;
    std::set<std::pair<size_t, int>> seen;

    static bool writes(const Rdna2Inst& in, int reg) {
        bool found = false;
        const auto visit = [&](int base, uint32_t width) {
            found = found || (reg >= base && reg < base + static_cast<int>(width));
        };
        for_each_scalar_write(in, visit);
        if (rdna2_lane_read_writes_sgpr(in)) visit(in.dst.value, 1);
        return found || (writes_vcc_as_mask(in) && reg >= kVccHi - 1);
    }
    // Whether `reg`, read by body[before], may hold another value in another pass.
    bool changes(int reg, size_t before) {
        if (!seen.emplace(before, reg).second) return false;   // being answered, or answered
        for (size_t i = before; i-- > 0;)
            if (writes(body[i], reg)) return result_changes(i);
        return std::ranges::any_of(body.subspan(before),
                                   [&](const Rdna2Inst& in) { return writes(in, reg); });
    }
    bool result_changes(size_t at) {
        const Rdna2Inst& in = body[at];
        switch (in.fmt) {
            case Rdna2Format::SOPK:   // all but s_movk_i32 also read what they write
                return in.opcode != 0u && scalar_register(in.dst) && changes(in.dst.value, at);
            case Rdna2Format::SMEM:
                // The address, and an offset. A V#'s other words only bound the load.
                return changes(in.src[0].value, at) || changes(in.src[0].value + 1, at) ||
                       (scalar_register(in.src[1]) && changes(in.src[1].value, at));
            case Rdna2Format::SOP1:
                if (keeps_its_destination(in.opcode)) return true;
                break;
            case Rdna2Format::SOP2:
                if (in.opcode == 0x0au || in.opcode == 0x0bu)
                    return true;   // s_cselect: by the SCC
                break;
            default: return true;   // a lane's number, a mask
        }
        // Both halves, so that a pair needs no table of widths. One too many only asks for the table.
        return std::ranges::any_of(in.src, [&](const Operand& source) {
            if (!scalar_register(source))
                return source.kind == OperandKind::Special;   // M0, EXEC, SCC
            return changes(source.value, at) ||
                   (scalar_write_width(in) > 1u && source.value < kVccHi &&
                    changes(source.value + 1, at));
        });
    }
};

}   // namespace

std::vector<uint32_t> looped_descriptor_loads(const std::vector<Rdna2Inst>& program) {
    std::vector<uint32_t> loads;
    for (size_t at = 0; at < program.size(); ++at) {
        const Rdna2Inst& in = program[at];
        if (in.fmt != Rdna2Format::SMEM || (in.opcode != 0x03 && in.opcode != 0x0b) ||
            !scalar_register(in.src[1]))
            continue;
        const auto body = loops_around(program, at);
        if (body.empty()) continue;
        const auto place = static_cast<size_t>(&in - body.data());
        if (LoopBody{body, {}}.changes(in.src[1].value, place)) loads.push_back(in.pc);
    }
    return loads;
}

}   // namespace prosper::gpu
