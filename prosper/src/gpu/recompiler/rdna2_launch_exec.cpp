// rdna2_launch_exec.cpp -- see rdna2_launch_exec.hpp.
#include "gpu/recompiler/rdna2_launch_exec.hpp"

#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"

namespace prosper::gpu {
namespace {

// s_lshr_b64 exec, -1, n. Sop2Lowering::route_lshr_b64_exec_pack leaves EXEC as it is for it.
bool sets_launch_mask(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOP2 && in.opcode == 0x21 && in.dst.value == 126 &&
           in.src[0].kind == OperandKind::InlineInt && in.src[0].value == -1;
}

}   // namespace

std::unordered_set<uint32_t> exports_under_launch_exec(std::span<const Rdna2Inst> ins,
                                                       uint32_t wave_size) {
    using Kind = ir::cfg::ExecValue::Kind;
    const auto cfg = ir::cfg::build_guest_cfg(ins, {});
    const auto masks = ir::cfg::build_exec_values(
        cfg, ins, {.ancestor_relations = true, .mask_halves = wave_size == 64});
    const auto launch_exec = [&](uint32_t value) {
        // Each step goes to an earlier definition; the bound is for a loop that packs EXEC anew.
        for (size_t hop = 0; hop < ins.size() && value != ir::cfg::kNone; ++hop) {
            const auto& mask = masks.values[masks.representative(value)];
            if (mask.kind == Kind::Entry) return true;
            if (mask.kind != Kind::Write || !sets_launch_mask(ins[mask.inst])) return false;
            value = masks.exec_before[mask.inst];
        }
        return false;
    };
    std::unordered_set<uint32_t> pcs;
    for (size_t i = 0; i < ins.size() && i < masks.exec_before.size(); ++i) {
        if (ins[i].fmt == Rdna2Format::EXP && launch_exec(masks.exec_before[i]))
            pcs.insert(ins[i].pc);
    }
    return pcs;
}

}   // namespace prosper::gpu
