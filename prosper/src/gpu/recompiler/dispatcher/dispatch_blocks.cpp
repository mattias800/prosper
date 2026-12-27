// dispatch_blocks.cpp -- the dispatcher's basic blocks: starts, edges and register effects.
#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/dispatcher/service_recognizers.hpp"
#include "gpu/recompiler/ir/cfg/dispatch_blocks.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_registers.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_relative_vgpr_source.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>

namespace prosper::gpu::dispatcher {

DispatchBlocks plan_blocks(const SpirvCompute& b, const DispatchRequest& request,
                           const DispatchShape& shape, const ServicePlan& services,
                           const ServiceRecognizers& recognize,
                           const DispatchRegisters& registers) {
    const auto& ins = request.ins;
    DispatchBlocks blocks;
    blocks.starts.assign(services.start_set.begin(), services.start_set.end());
    if (blocks.starts.empty() || blocks.starts.front() != ins.front().pc) return {};
    for (uint32_t i = 0; i < blocks.starts.size(); ++i) blocks.block_for_pc[blocks.starts[i]] = i;

    // The dispatcher reloads scalar values from Function variables, so map membership cannot say
    // whether shader code has overwritten an entry-time descriptor. Compute a forward MAY-write set
    // for every reachable basic-block entry instead. MAY is intentional: if one reachable predecessor
    // overwrote the descriptor, falling back to entry metadata after the join would be wrong on that
    // path. Entry-rooted reachability excludes writes in dead blocks, while backedges participate in
    // the fixed point and prevent stale fallback on later loop iterations.
    blocks.scalar_writes.resize(blocks.starts.size());
    blocks.vector_writes.resize(blocks.starts.size());
    blocks.vector_reads.resize(blocks.starts.size());
    blocks.successors.resize(blocks.starts.size());
    for (uint32_t block = 0; block < blocks.starts.size(); ++block) {
        const uint32_t lo = blocks.starts[block];
        const uint32_t hi =
            block + 1 < blocks.starts.size() ? blocks.starts[block + 1] : UINT32_MAX;
        std::set<int> ignored_scalar_writes;
        loop_written_regs(ins, lo, hi, blocks.vector_writes[block], ignored_scalar_writes,
                          b.is_fragment_packet());
        blocks.vector_reads[block] = blocks.vector_writes[block];
        bool reads_dynamic_vector_range = false;
        for (const auto& in : ins) {
            if (in.pc < lo || in.pc >= hi) continue;
            add_allocated_relative_write(in, b.allocated_vgprs, blocks.vector_writes[block],
                                         blocks.vector_reads[block]);
            for (uint32_t source = 0; source < in.n_src; ++source) {
                const uint32_t words = rdna2_vgpr_source_span(in, source);
                if (words) {
                    for (uint32_t word = 0; word < words; ++word)
                        blocks.vector_reads[block].insert(in.src[source].value +
                                                          static_cast<int>(word));
                }
            }
            // Buffer/image packets have format- and dmask-dependent implicit register ranges (and
            // stores encode VDATA in the decoded destination field). Relative VGPR reads similarly
            // select from a runtime range. Keep those uncommon blocks fully conservative; ordinary
            // ALU/branch blocks can still avoid loading the rest of the vector register file.
            reads_dynamic_vector_range |=
                in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF ||
                in.fmt == Rdna2Format::MIMG || in.fmt == Rdna2Format::FLAT ||
                (in.fmt == Rdna2Format::VOP1 && in.opcode == 0x43);
            for_each_scalar_write(
                in,
                [&](int base, uint32_t width) {
                    const bool wave32_vop3b = shape.proven_wave32_masks &&
                                              ((in.fmt == Rdna2Format::VOP3 && in.opcode >= 0x128 &&
                                                in.opcode <= 0x12a) ||
                                               vop3b_fresh_carry_output(in)) &&
                                              base == in.sdst.value;
                    const uint32_t effective_width = wave32_vop3b ? 1u : width;
                    for (uint32_t word = 0; word < effective_width; ++word)
                        blocks.scalar_writes[block].insert(base + static_cast<int>(word));
                },
                shape.proven_wave32_masks);
            if (b.allow_b32_masks && in.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(in.opcode) &&
                in.dst.kind == OperandKind::SGPR && (in.dst.value == 106 || in.dst.value == 107))
                blocks.scalar_writes[block].insert(in.dst.value);
        }

        const Rdna2Inst* terminator = nullptr;
        for (const auto& in : ins) {
            if (in.pc < lo || in.pc >= hi) continue;
            if (recognize.cfg_terminator(in)) {
                terminator = &in;
                break;
            }
        }
        auto add_successor = [&](uint32_t pc) {
            auto next = blocks.block_for_pc.find(pc);
            if (pc <= shape.end_pc && next != blocks.block_for_pc.end() &&
                std::find(blocks.successors[block].begin(), blocks.successors[block].end(),
                          next->second) == blocks.successors[block].end())
                blocks.successors[block].push_back(next->second);
        };
        if (!terminator) {
            add_successor(hi);
        } else if (!terminator->is_end && terminator->opcode != 0x12) {
            add_successor(branch_target(*terminator));
            if (terminator->opcode != 0x02) add_successor(terminator->pc + terminator->len_dwords);
        }
        if (reads_dynamic_vector_range) blocks.vector_reads[block] = registers.vregs;
    }
    ir::cfg::SplitPolicy split_policy;
    split_policy.split_at_services = true;
    split_policy.services = &services.service_pcs;
    split_policy.linearized = shape.graphics ? &request.safe : nullptr;
    split_policy.boundaries = &services.lockstep_pcs;
    // Identical by the guard, so block_for_pc and the vectors above stay valid.
    ir::cfg::adopt_guest_cfg_blocks(ins, split_policy, blocks.starts, blocks.successors);
    return blocks;
}

}   // namespace prosper::gpu::dispatcher
