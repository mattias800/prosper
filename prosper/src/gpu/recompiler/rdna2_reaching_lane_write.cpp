// rdna2_reaching_lane_write.cpp -- see rdna2_reaching_lane_write.hpp.
#include "gpu/recompiler/rdna2_reaching_lane_write.hpp"

#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"

#include <algorithm>
#include <set>
#include <utility>

namespace prosper::gpu {
namespace {

bool may_write_exec(const Rdna2Inst& in) {
    bool exec = false;
    for_each_scalar_write(in, [&](int base, uint32_t width) {
        exec |= base <= 127 && base + static_cast<int>(width) > 126;
    });
    return exec || rdna2_instruction_may_change_exec(in);
}

// Whether each lane that `in` runs in reads that lane of its registers only.
// CONFIDENCE: HIGH -- an export and a buffer access send every active lane's own words. An image
// sample may take a derivative over a quad.
bool reads_own_lanes(const Rdna2Inst& in) {
    if (in.fmt == Rdna2Format::EXP || in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF)
        return true;
    return !in.has_dpp && rdna2_valu_lane_dependent(in.fmt, in.opcode) == Rdna2Answer::No;
}

// Whether `in` puts a new word into `reg` in every lane that executes it.
bool replaces_vgpr_in_its_lanes(const Rdna2Inst& in, int reg) {
    return in.dst.kind == OperandKind::VGPR && in.dst.value <= reg &&
           reg < in.dst.value + static_cast<int>(rdna2_vgpr_write_count(in)) &&
           rdna2_instruction_effects(in).lane_flow != Rdna2LaneFlow::WriteLane &&
           !rdna2_writes_m0_relative_vgpr(in) &&
           !vector_write_depends_on_old_word(in, /*full_exec=*/true) &&
           !vector_write_leaves_old_word(in, /*native_interpolation=*/true);
}

// The EXEC values that hold every lane of the reader's, and where one of the values that this rests on
// gets its word. A write from before such a place ran with another word of the same name: the last
// iteration's, say.
class WiderMasks {
public:
    WiderMasks(const ir::cfg::GuestCfg& cfg, const ir::cfg::ExecValues& masks, uint32_t reader)
        : masks_(masks), reader_(at(reader)), renewed_(masks.exec_before.size()) {
        std::set<uint32_t> named;
        for (const uint32_t owner :
             std::set<uint32_t>(masks.exec_before.begin(), masks.exec_before.end())) {
            std::vector<uint32_t> path;
            if (!masks.within(reader_, owner, &path)) continue;
            wider_.insert(owner);
            named.insert(path.begin(), path.end());
        }
        for (const uint32_t name : named) {
            const ir::cfg::ExecValue& value = masks.values[name];
            const uint32_t place = value.kind == ir::cfg::ExecValue::Kind::Write ? value.inst
                                   : value.kind == ir::cfg::ExecValue::Kind::Entry
                                       ? ir::cfg::kNone
                                       : cfg.blocks[value.block].first;
            if (place < renewed_.size()) renewed_[place] = true;
        }
    }
    bool hold_the_reader(uint32_t write) const { return wider_.contains(at(write)); }
    bool renewed_at(uint32_t index) const { return renewed_[index]; }

private:
    uint32_t at(uint32_t index) const {
        return index < masks_.exec_before.size() ? masks_.exec_before[index] : ir::cfg::kNone;
    }
    const ir::cfg::ExecValues& masks_;
    uint32_t reader_;
    std::set<uint32_t> wider_;
    std::vector<bool> renewed_;
};

}   // namespace

uint32_t reaching_lane_write(const std::vector<Rdna2Inst>& program,
                             const std::vector<std::vector<uint32_t>>& predecessors,
                             const ir::cfg::GuestCfg& cfg, const ir::cfg::ExecValues& masks,
                             uint32_t pc, int reg) {
    const auto at = std::ranges::find(program, pc, &Rdna2Inst::pc);
    if (at == program.end()) return UINT32_MAX;
    const bool own_lanes = reads_own_lanes(*at);
    const auto reader = static_cast<uint32_t>(at - program.begin());
    const WiderMasks wider(cfg, masks, reader);
    // An instruction, and what may have happened between it and `pc`.
    enum : uint32_t { kExecChanged = 1, kMaskRenewed = 2 };
    const uint32_t start = own_lanes ? 0 : kExecChanged | kMaskRenewed;
    std::vector<std::pair<uint32_t, uint32_t>> work;
    for (const uint32_t index : predecessors[reader]) work.emplace_back(index, start);
    std::vector<uint8_t> seen(program.size());   // a bit for each of the four
    while (!work.empty()) {
        auto [index, between] = work.back();
        work.pop_back();
        if (seen[index] & (1u << between)) continue;
        seen[index] |= static_cast<uint8_t>(1u << between);
        const Rdna2Inst& in = program[index];
        if (may_write_exec(in)) between |= kExecChanged;
        const bool covers = !(between & kExecChanged) ||
                            (!(between & kMaskRenewed) && wider.hold_the_reader(index));
        if (covers && replaces_vgpr_in_its_lanes(in, reg)) continue;
        if (wider.renewed_at(index)) between |= kMaskRenewed;
        if (in.dst.kind == OperandKind::VGPR && in.dst.value == reg &&
            rdna2_instruction_effects(in).lane_flow == Rdna2LaneFlow::WriteLane)
            return in.pc;
        for (const uint32_t before : predecessors[index]) work.emplace_back(before, between);
    }
    return UINT32_MAX;
}

}   // namespace prosper::gpu
