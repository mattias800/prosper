// rdna2_whole_lane_vgprs.cpp -- see rdna2_whole_lane_vgprs.hpp.
#include "gpu/recompiler/rdna2_whole_lane_vgprs.hpp"

#include "gpu/recompiler/ir/analysis/spill_slots.hpp"
#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"
#include "gpu/recompiler/ir/ops/vector_cross_lane.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"

#include <algorithm>
#include <bitset>
#include <vector>

namespace prosper::gpu {
namespace {

constexpr int kVgprs = 256;
using Vgprs = std::bitset<kVgprs>;
using Slots = std::set<std::pair<int, int>>;

void add_range(Vgprs& words, int first, uint32_t count) {
    for (int reg = std::max(first, 0); reg < first + static_cast<int>(count) && reg < kVgprs; ++reg)
        words.set(static_cast<size_t>(reg));
}

bool is_lane_access(const Rdna2Inst& in, uint32_t opcode) {
    return in.fmt == Rdna2Format::VOP3 && in.opcode == opcode;
}
bool is_writelane(const Rdna2Inst& in) {
    return is_lane_access(in, 0x361);
}
bool is_readlane(const Rdna2Inst& in) {
    return is_lane_access(in, 0x360);
}

// How many words an image address takes, or the most it can take. A word too many keeps a value that
// nobody needs, or refuses a program that spills a mask there.
uint32_t image_address_words(const Rdna2Inst& in) {
    if (const uint32_t words = rdna2_mimg_read_address_count(in)) return words;
    constexpr uint32_t kSampleOpcodes = 0x20, kMostOfASample = 13;
    if (in.opcode >= kSampleOpcodes) return kMostOfASample;
    // A load, a store and an atomic take the texel (by DIM: 1D, 2D, 3D, CUBE, 1D_ARRAY, 2D_ARRAY,
    // 2D_MSAA, 2D_MSAA_ARRAY), and the _MIP forms a level. A16 packs them into fewer words.
    constexpr uint32_t kTexel[8] = {1, 2, 3, 3, 2, 3, 3, 4};
    const bool mip = in.opcode == 0x01 || in.opcode == 0x04 || in.opcode == 0x05 ||
                     in.opcode == 0x09 || in.opcode == 0x0b;
    return kTexel[in.mimg_dim & 7u] + (mip ? 1u : 0u);
}

void add_image_address(const Rdna2Inst& in, Vgprs& reads) {
    add_range(reads, in.src[0].value, in.mimg_nsa ? 1 : image_address_words(in));
    for (uint32_t word = 0; word < in.mimg_nsa; ++word)
        for (uint32_t byte = 0; byte < 4; ++byte)
            add_range(reads, static_cast<int>((in.words[2 + word] >> (8 * byte)) & 0xffu), 1);
}

bool memory_format(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF ||
           in.fmt == Rdna2Format::MIMG || in.fmt == Rdna2Format::FLAT;
}

// The words `in` reads in the lanes that execute it.
Vgprs vector_reads(const Rdna2Inst& in, const Slots& slots, uint32_t wave_size) {
    Vgprs reads;
    if (is_readlane(in)) {
        const int lane = ir::analysis::constant_lane(in, wave_size);
        if (in.src[0].kind == OperandKind::VGPR &&
            (lane < 0 || !slots.contains({in.src[0].value, lane})))
            add_range(reads, in.src[0].value, 1);
        return reads;
    }
    if (in.fmt == Rdna2Format::EXP) {
        for (int k = 0; k < 4; ++k)
            if ((in.exp_en >> k) & 1u) add_range(reads, in.src[in.exp_compr ? k / 2 : k].value, 1);
        return reads;
    }
    const Rdna2InstructionEffects& row = rdna2_instruction_effects(in);
    const bool relative =
        row.m0_relative == Rdna2M0Relative::Source || row.m0_relative == Rdna2M0Relative::Both;
    for (uint32_t k = 0; k < in.n_src; ++k) {
        if (in.src[k].kind != OperandKind::VGPR) continue;
        const uint32_t span = vector_provenance_source_span(in, k);
        add_range(reads, in.src[k].value, relative ? kVgprs : span);
        if (relative) add_range(reads, 0, 1);   // what an index past the allocation reads
    }
    if (in.dst.kind != OperandKind::VGPR) return reads;
    if (in.fmt == Rdna2Format::MIMG && in.src[0].kind == OperandKind::VGPR)
        add_image_address(in, reads);
    // Stored data stands in the destination field; an atomic reads and may return it.
    const bool stores = memory_format(in) &&
                        (rdna2_vgpr_write_count(in) == 0 || rdna2_instruction_may_write_memory(in));
    if (stores || row.accumulates || row.writes_src0)
        add_range(reads, in.dst.value, std::max(rdna2_vgpr_destination_span(in), 1u));
    return reads;
}

// The words `in` replaces in every lane that executes it.
Vgprs vector_writes(const Rdna2Inst& in) {
    Vgprs writes;
    if (in.dst.kind != OperandKind::VGPR || is_readlane(in) || rdna2_writes_m0_relative_vgpr(in) ||
        vector_write_depends_on_old_word(in, /*full_exec=*/true) ||
        vector_write_leaves_old_word(in, /*native_interpolation=*/true))
        return writes;
    add_range(writes, in.dst.value, rdna2_vgpr_write_count(in));
    return writes;
}

struct Program {
    std::vector<Vgprs> reads, writes;
    Slots slots;
};

Program describe(std::span<const Rdna2Inst> ins, uint32_t wave_size) {
    Program program;
    for (const Rdna2Inst& in : ins)
        if (is_writelane(in) && in.dst.kind == OperandKind::VGPR)
            if (const int lane = ir::analysis::constant_lane(in, wave_size); lane >= 0)
                program.slots.insert({in.dst.value, lane});
    if (program.slots.empty()) return program;
    for (const Rdna2Inst& in : ins) {
        program.reads.push_back(vector_reads(in, program.slots, wave_size));
        program.writes.push_back(vector_writes(in));
    }
    return program;
}

// EXEC values under which a register is still read, and kAnyLane for a read of lanes nobody names.
constexpr uint32_t kAnyLane = ir::cfg::kNone;
using Readers = std::set<uint32_t>;

// Reads of other lanes than the ones EXEC names. Memory and exports take only a lane's own words.
bool reads_other_lanes(const Rdna2Inst& in) {
    if (memory_format(in) || in.fmt == Rdna2Format::EXP || in.fmt == Rdna2Format::DS ||
        in.fmt == Rdna2Format::VINTRP)
        return false;
    return in.has_dpp || rdna2_valu_lane_dependent(in.fmt, in.opcode) != Rdna2Answer::No;
}

class LiveLaneWords {
public:
    LiveLaneWords(std::span<const Rdna2Inst> ins, const Program& program)
        : ins_(ins), program_(program), cfg_(ir::cfg::build_guest_cfg(ins, {})),
          exec_(ir::cfg::build_exec_values(cfg_, ins, {.ancestor_relations = true})) {}

    // Whether a constant-lane v_writelane_b32 writes `reg` while a later read may see a lane of it.
    bool written_while_live(int reg, uint32_t wave_size, bool read_at_end) const {
        std::vector<Readers> live(cfg_.blocks.size());
        bool found = false;
        for (bool changed = true; changed && !found;) {
            changed = false;
            for (uint32_t at = static_cast<uint32_t>(cfg_.blocks.size()); at-- > 0;) {
                Readers readers = live_out(at, live, read_at_end);
                for (uint32_t i = cfg_.blocks[at].last + 1; i-- > cfg_.blocks[at].first;)
                    found |= step(i, reg, wave_size, readers);
                changed |= readers != live[at];
                live[at] = std::move(readers);
            }
        }
        return found;
    }

private:
    Readers live_out(uint32_t at, const std::vector<Readers>& live, bool read_at_end) const {
        const ir::cfg::GuestBlock& block = cfg_.blocks[at];
        // A branch to an address without an instruction shows nothing of what stands there.
        const bool unknown = block.term == ir::cfg::Terminator::IndirectUnknown ||
                             (block.taken_pc != ir::cfg::kNone && block.succ[1] == ir::cfg::kNone &&
                              block.taken_pc <= ins_.back().pc);
        if (unknown || read_at_end) return {kAnyLane};
        Readers out;
        for (uint32_t next : block.succ) {
            if (next == ir::cfg::kNone) continue;
            // On the next trip an EXEC value names other lanes.
            if (next <= at && !live[next].empty())
                out.insert(kAnyLane);
            else
                out.insert(live[next].begin(), live[next].end());
        }
        return out;
    }

    // Walks back over one instruction. True for a v_writelane_b32 that a reader may see.
    bool step(uint32_t i, int reg, uint32_t wave_size, Readers& readers) const {
        const Rdna2Inst& in = ins_[i];
        const size_t word = static_cast<size_t>(reg);
        const bool seen = is_writelane(in) && in.dst.kind == OperandKind::VGPR &&
                          in.dst.value == reg && !readers.empty() &&
                          ir::analysis::constant_lane(in, wave_size) >= 0;
        const uint32_t lanes = exec_.exec_before[i];   // kNone in a block nothing reaches
        if (lanes != ir::cfg::kNone && program_.writes[i].test(word)) {
            if (every_lane(lanes))
                readers.clear();
            else
                std::erase_if(readers, [&](uint32_t reader) {
                    return reader != kAnyLane && exec_.within(reader, lanes);
                });
        }
        if (program_.reads[i].test(word)) readers.insert(reads_other_lanes(in) ? kAnyLane : lanes);
        return seen;
    }

    bool every_lane(uint32_t value) const {
        value = exec_.representative(value);
        const ir::cfg::ExecValue& at = exec_.values[value];
        if (at.kind == ir::cfg::ExecValue::Kind::Entry) return true;
        if (at.kind != ir::cfg::ExecValue::Kind::Write) return false;
        const Rdna2Inst& in = ins_[at.inst];
        return in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB64 &&
               in.src[0].kind == OperandKind::InlineInt && in.src[0].value == -1;
    }

    std::span<const Rdna2Inst> ins_;
    const Program& program_;
    ir::cfg::GuestCfg cfg_;
    ir::cfg::ExecValues exec_;
};

uint32_t with_lane_word(SpirvCompute& b, RegState& rs, int reg, uint32_t value, uint32_t lane) {
    const auto old = [&] { return vreg_old(b, rs, reg); };
    if (b.is_compute && b.native_subgroup_size != b.wave_size) {
        const uint32_t own = b.ibin(Op_BitwiseAnd, b.guest_lane_id(), b.uconst(b.wave_size - 1));
        return b.sel(b.ucmp(Op_IEqual, own, b.uconst(lane)), value, old());
    }
    if (b.wave_size == 64)
        b.mark_subgroup_min64();
    else
        b.mark_subgroup_min32();
    return ir::emit_writelane_b32(b, value, b.uconst(lane), b.wave_size, old);
}

// The mask that `source` holds in a pixel program of Wave32, where the lanes of the wave are at hand.
uint32_t wave32_pixel_mask(const SpirvCompute& b, const RegState& rs, const Operand& source) {
    if (!b.is_fragment || b.wave_size != 32) return 0;
    if (source.value == 126) return rs.exec;
    const auto held = rs.sreg_bool.find(source.value);
    return held != rs.sreg_bool.end() && rs.sreg_bool_b32.contains(source.value) ? held->second : 0;
}

thread_local int withheld = 0;

}   // namespace

WholeLaneWithholdForTest::WholeLaneWithholdForTest() {
    ++withheld;
}
WholeLaneWithholdForTest::~WholeLaneWithholdForTest() {
    --withheld;
}

std::set<int> find_whole_lane_vgprs(std::span<const Rdna2Inst> ins, uint32_t wave_size,
                                    const std::set<int>& read_at_end) {
    if (withheld) return {};
    const Program program = describe(ins, wave_size);
    if (program.slots.empty()) return {};
    const LiveLaneWords words(ins, program);
    std::set<int> whole;
    for (const auto& [reg, lane] : program.slots)
        if (!whole.contains(reg) &&
            words.written_while_live(reg, wave_size, read_at_end.contains(reg)))
            whole.insert(reg);
    return whole;
}

bool vgpr_is_only_lane_slots(const SpirvCompute& b, const RegState& rs, int reg) {
    return (rs.vgpr_lane_slots.contains(reg) || rs.vgpr_lane_mask_slots.contains(reg)) &&
           !b.whole_lane_vgprs.contains(reg);
}

void refuse_lane_slot_vector_read(SpirvCompute& b, const Rdna2Inst& in, bool& ok) {
    b.stage_reject_pc = in.pc;
    b.stage_reject_reason = "vector-read-of-lane-spill";
    ok = false;
}

bool keep_whole_lane_word(SpirvCompute& b, RegState& rs, const Rdna2Inst& in, bool& ok) {
    const int reg = in.dst.value;
    if (b.whole_lane_vgprs.contains(reg)) {
        const uint32_t lane = static_cast<uint32_t>(in.src[1].value) & (b.wave_size - 1);
        bool have_number = true;
        uint32_t value = operand_bits(b, rs, in, in.src[0], &have_number);
        if (!have_number)
            if (const uint32_t mask = wave32_pixel_mask(b, rs, in.src[0])) {
                value = b.fragment_wave_ballot_half(mask, 0);
                have_number = true;
            }
        if (have_number) {
            rs.vreg[reg] = with_lane_word(b, rs, reg, value, lane);
            return true;
        }
        // A lane mask without its number has no word to give.
        refuse_lane_slot_vector_read(b, in, ok);
        return false;
    }
    rs.vreg.erase(reg);
    return true;
}

}   // namespace prosper::gpu
