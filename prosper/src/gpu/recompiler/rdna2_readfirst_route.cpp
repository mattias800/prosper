// rdna2_readfirst_route.cpp -- see rdna2_readfirst_route.hpp.
#include "gpu/recompiler/rdna2_readfirst_route.hpp"

#include "gpu/recompiler/ir/analysis/emission_facts.hpp"
#include "gpu/recompiler/ir/lower/vop1_compute_readfirst.hpp"
#include "gpu/recompiler/ir/lower/vop1_fragment_readfirst.hpp"
#include "gpu/recompiler/rdna2_cfg_branch_helpers.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_lane_agreement.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <optional>
#include <utility>

namespace prosper::gpu {
namespace {
constexpr uint32_t kVop1ReadfirstlaneB32 = 0x02;
thread_local ReadfirstCapture* g_capture = nullptr;

bool names(const Operand& operand, bool vector, int reg) {
    return (operand.kind == OperandKind::VGPR) == vector && operand.value == reg &&
           (vector || operand.kind == OperandKind::SGPR || operand.kind == OperandKind::Special);
}

// V_CMP_EQ / V_CMPX_EQ over 32 bits, in either encoding.
bool compares_equal(const Rdna2Inst& in, int scalar, int vector) {
    if (in.fmt != Rdna2Format::VOPC && !(in.fmt == Rdna2Format::VOP3 && in.opcode < 0x100))
        return false;
    // Rows F32, I32 and U32 of the compare table, with and without the EXEC write.
    const uint32_t row = in.opcode & ~0x10u;
    if (row != 0x02 && row != 0x82 && row != 0xc2) return false;
    return (names(in.src[0], false, scalar) && names(in.src[1], true, vector)) ||
           (names(in.src[1], false, scalar) && names(in.src[0], true, vector));
}
}   // namespace

const char* readfirst_route_name(ReadfirstRoute route) {
    static constexpr const char* names[kReadfirstRoutes] = {"wave", "equal-lanes", "waterfall",
                                                            "own-lane"};
    return names[static_cast<unsigned>(route)];
}

void note_readfirst(SpirvCompute& b, const Rdna2Inst& in, bool wave) {
    b.readfirst_sites.push_back({in.pc, in.dst.value, in.src[0].value,
                                 wave ? ReadfirstRoute::Wave : ReadfirstRoute::OwnLane});
}

bool readfirst_in_waterfall(const std::vector<Rdna2Inst>& ins, uint32_t read_pc) {
    const auto read = std::ranges::find(ins, read_pc, &Rdna2Inst::pc);
    if (read == ins.end() || read->src[0].kind != OperandKind::VGPR) return false;
    const auto latches = waterfall_branches(ins);
    for (auto in = read + 1; in != ins.end() && !in->is_end; ++in) {
        if (!compares_equal(*in, read->dst.value, read->src[0].value)) {
            if (in->fmt == Rdna2Format::SOPP && !sopp_is_noop(*in)) return false;
            continue;
        }
        return std::ranges::any_of(ins, [&](const Rdna2Inst& latch) {
            return latches.contains(latch.pc) && latch.pc > in->pc &&
                   branch_target(latch) <= read_pc;
        });
    }
    return false;
}

bool reads_the_waves_first_lane(const std::vector<Rdna2Inst>& ins) {
    const bool own_index_loops = !waterfall_branches(ins).empty();
    return std::ranges::any_of(ins, [&](const Rdna2Inst& in) {
        return in.fmt == Rdna2Format::VOP1 && in.opcode == 0x02 &&
               (!own_index_loops || !readfirst_in_waterfall(ins, in.pc));
    });
}

LinearizedWaterfalls::LinearizedWaterfalls(SpirvCompute& b)
    : b_(b), outer_(std::exchange(b.linearized_waterfall_reads, {})),
      outer_loops_(std::exchange(b.linearized_waterfalls, {})) {}
LinearizedWaterfalls::LinearizedWaterfalls(SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                                           const std::unordered_set<uint32_t>& dropped_branches)
    : LinearizedWaterfalls(b) {
    const auto latches = waterfall_branches(ins);
    for (const auto& latch : ins) {
        if (!latches.contains(latch.pc) || !dropped_branches.contains(latch.pc)) continue;
        b_.linearized_waterfalls.emplace_back(branch_target(latch), latch.pc);
        for (const auto& in : ins)
            if (in.pc >= branch_target(latch) && in.pc < latch.pc && in.fmt == Rdna2Format::VOP1 &&
                in.opcode == kVop1ReadfirstlaneB32)
                b_.linearized_waterfall_reads.insert(in.pc);
    }
}
LinearizedWaterfalls::~LinearizedWaterfalls() {
    b_.linearized_waterfall_reads = std::move(outer_);
    b_.linearized_waterfalls = std::move(outer_loops_);
}

bool in_linearized_waterfall(const SpirvCompute& b, uint32_t pc) {
    return std::ranges::any_of(b.linearized_waterfalls, [&](const auto& loop) {
        return pc >= loop.first && pc < loop.second;
    });
}

std::vector<ReadfirstSite> explain_readfirst_sites(std::vector<ReadfirstSite> sites,
                                                   const std::vector<Rdna2Inst>& ins,
                                                   uint32_t wave_size, bool entry_full) {
    std::ranges::sort(sites);
    const auto repeated = std::ranges::unique(sites);
    sites.erase(repeated.begin(), repeated.end());
    std::optional<LaneAgreement> agreement;
    for (auto& site : sites) {
        if (site.route != ReadfirstRoute::OwnLane) continue;
        if (!agreement) agreement.emplace(ins, wave_size, entry_full);
        // Lanes that were off have their own, older value, which only the wave can replace.
        if (agreement->active_lanes_agree(site.pc, site.src) &&
            !agreement->read_by_other_lanes(site.pc, site.dst))
            site.route = ReadfirstRoute::EqualLanes;
        else if (readfirst_in_waterfall(ins, site.pc))
            site.route = ReadfirstRoute::Waterfall;
    }
    return sites;
}

std::unordered_map<uint32_t, ReadfirstRoute>
exact_own_lane_readfirst(const std::vector<Rdna2Inst>& ins, uint32_t wave_size, bool entry_full) {
    std::vector<ReadfirstSite> sites;
    for (const auto& in : ins)
        if (in.fmt == Rdna2Format::VOP1 && in.opcode == kVop1ReadfirstlaneB32)
            sites.push_back({in.pc, in.dst.value, in.src[0].value});
    std::unordered_map<uint32_t, ReadfirstRoute> exact;
    for (const auto& site : explain_readfirst_sites(std::move(sites), ins, wave_size, entry_full))
        if (site.route != ReadfirstRoute::OwnLane) exact.emplace(site.pc, site.route);
    return exact;
}

ReadfirstCapture::ReadfirstCapture() : previous_(std::exchange(g_capture, this)) {}
ReadfirstCapture::~ReadfirstCapture() {
    g_capture = previous_;
}
void report_readfirst_sites(std::span<const ReadfirstSite> sites) {
    if (g_capture) g_capture->sites_.insert(g_capture->sites_.end(), sites.begin(), sites.end());
}

ir::analysis::EmittedRoutes emitted_routes(const SpirvCompute& b) {
    ir::analysis::EmittedRoutes routes;
    for (const ReadfirstSite& site : b.readfirst_sites)
        if (site.route != ReadfirstRoute::Wave) routes.own_lane.push_back(site.pc);
    routes.never_empty = &b.active_lane_reads;
    routes.bool_vcc_halves.assign(b.bool_vcc_halves.begin(), b.bool_vcc_halves.end());
    routes.allocated_vgprs = b.allocated_vgprs;
    routes.chosen_buffer_reads.assign(b.chosen_buffer_reads.begin(), b.chosen_buffer_reads.end());
    routes.first_lane = [&b](uint32_t pc) {
        return ir::native_compute_takes_first_lane(b, pc) ||
               ir::native_fragment_takes_first_lane(b, pc);
    };
    return routes;
}

}   // namespace prosper::gpu
