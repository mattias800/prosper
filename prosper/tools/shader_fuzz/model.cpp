// The model's wave: registers, EXEC, SCC, branches, lane instructions and memory.
#include "model.hpp"

#include <array>
#include <bit>
#include <map>

namespace prosper::shader_fuzz {
namespace {
constexpr size_t kMaxSteps = 4000;

struct Word {
    uint32_t value = 0;
    bool defined = false;
};

struct Undefined {};   // thrown where the program has no right answer from here on

class Wave {
public:
    Wave(const Program& program, const WaveInput& input)
        : lanes_(input.lanes), program_(program), input_(input) {
        for (size_t at = 0; at < program.size(); ++at)
            if (program[at].op == Op::Label) labels_[program[at].label] = at;
        for (uint32_t word = 0; word < mask_words(); ++word)
            sgprs_.at(kExecLo + word) = {0xffffffffu, true};
        if (input.lane_in_v0)
            for (uint32_t lane = 0; lane < lanes_; ++lane) vgprs_[0][lane] = {lane, true};
        memory_.assign(size_t{input.slots} * lanes_, {input.fill, true});
    }

    WaveResult run() {
        WaveResult result;
        size_t steps = 0;
        size_t at = 0;
        try {
            for (; at < program_.size(); ++at) {
                if (++steps > kMaxSteps) {
                    result.status = WaveResult::Status::Endless;
                    return result;
                }
                if (const auto target = step(program_[at])) at = *target;
            }
            for (const auto& word : memory_) result.memory.push_back(need(word));
            if (input_.exports_v3)
                for (uint32_t lane = 0; lane < lanes_; ++lane)
                    result.exported.push_back(need(vgprs_[3][lane]));
        } catch (const Undefined&) {
            result.status = WaveResult::Status::Undefined;
            result.why = at < program_.size() ? to_text(program_[at]) : "the result";
        }
        return result;
    }

private:
    static uint32_t need(const Word& word) {
        if (!word.defined) throw Undefined{};
        return word.value;
    }

    uint32_t mask_words() const { return lanes_ / 32; }
    // EXEC_HI is not written in a wave of 32 lanes and stays zero here.
    uint64_t exec() const { return uint64_t{sgprs_[kExecHi].value} << 32 | sgprs_[kExecLo].value; }
    bool active(uint32_t lane) const { return exec() >> lane & 1; }

    uint32_t scalar(uint16_t code, const Inst& inst) const {
        if (code == kLiteral) return inst.literal;
        if (is_inline(code)) return static_cast<uint32_t>(inline_value(code));
        return need(sgprs_.at(code));
    }

    uint32_t source(uint16_t code, const Inst& inst, uint32_t lane) const {
        return is_vgpr(code) ? need(vgprs_[code - kVgpr][lane]) : scalar(code, inst);
    }

    // A scalar operand of one or two words. A constant is sign-extended to 64 bits; a literal is not.
    uint64_t wide(uint16_t code, uint32_t width, const Inst& inst) const {
        const uint32_t first = scalar(code, inst);
        if (width < 2 || code == kLiteral) return first;
        if (is_inline(code)) return static_cast<uint64_t>(int64_t{inline_value(code)});
        return uint64_t{need(sgprs_.at(code + 1u))} << 32 | first;
    }

    void write_scalar(uint16_t dst, uint32_t width, uint64_t value) {
        for (uint32_t i = 0; i < width; ++i)
            sgprs_.at(dst + i) = {static_cast<uint32_t>(value >> (32 * i)), true};
    }

    bool scc() const {
        if (!scc_) throw Undefined{};
        return *scc_;
    }

    std::optional<size_t> step(const Inst& inst) {
        const auto& op = info(inst.op);
        switch (op.format) {
            case Format::Label: break;
            case Format::Branch:
                if (taken(inst.op) && (input_.skips_empty_code || !only_saves_time(inst)))
                    return labels_.at(inst.label);
                break;
            case Format::Sop1:
            case Format::Sop2:
            case Format::Sopc: scalar_step(inst, op); break;
            case Format::Vopc:
            case Format::Vopcx:
            case Format::Vop3c: compare_step(inst, op); break;
            case Format::Lane: lane_step(inst); break;
            case Format::Vop2Carry: carry_step(inst); break;
            case Format::DsWrite:
            case Format::DsRead:
            case Format::BufferWrite:
            case Format::BufferRead: memory_step(inst, op); break;
            default:
                if (inst.op == Op::VReadFirst)
                    read_lane(inst, exec() ? static_cast<uint32_t>(std::countr_zero(exec())) : 0);
                else
                    vector_step(inst, op);
        }
        return {};
    }

    // A forward branch on an empty EXEC over code that no branch leaves backwards.
    bool only_saves_time(const Inst& branch) const {
        if (branch.op != Op::BranchExecz) return false;
        const auto from = static_cast<size_t>(&branch - program_.data());
        const auto to = labels_.at(branch.label);
        for (size_t at = from + 1; at < to; ++at)
            if (info(program_[at].op).format == Format::Branch &&
                labels_.at(program_[at].label) < from)
                return false;
        return to > from;
    }

    bool taken(Op op) const {
        const auto vcc = [&] {
            return need(sgprs_[kVccLo]) | (mask_words() == 2 ? need(sgprs_[kVccHi]) : 0);
        };
        switch (op) {
            case Op::BranchScc0: return !scc();
            case Op::BranchScc1: return scc();
            case Op::BranchVccz: return vcc() == 0;
            case Op::BranchVccnz: return vcc() != 0;
            case Op::BranchExecz: return exec() == 0;
            case Op::BranchExecnz: return exec() != 0;
            default: return true;
        }
    }

    void scalar_step(const Inst& inst, const OpInfo& op) {
        const uint64_t a = wide(inst.a, op.a, inst);
        const uint64_t b = op.b ? wide(inst.b, op.b, inst) : 0;
        const bool one_word = inst.op >= Op::SAndSave32 && inst.op <= Op::SOrn1Save32;
        if (one_word || (inst.op >= Op::SAndSave && inst.op <= Op::SOrn1Save)) {
            if (op.dst != mask_words()) throw Undefined{};   // no compiler mixes the two forms
            const auto wide_form = one_word ? static_cast<Op>(static_cast<int>(inst.op) -
                                                              static_cast<int>(Op::SAndSave32) +
                                                              static_cast<int>(Op::SAndSave))
                                            : inst.op;
            const uint64_t before = exec();
            const uint64_t after =
                saveexec(wide_form, a, before) & (one_word ? 0xffffffffull : ~0ull);
            write_scalar(inst.dst, op.dst, before);
            write_scalar(kExecLo, op.dst, after);
            scc_ = after != 0;
            return;
        }
        if (inst.op == Op::SCmov32 || inst.op == Op::SCmov64) {
            if (scc()) write_scalar(inst.dst, op.dst, a);
            return;
        }
        const bool reads_scc = inst.op == Op::SAddc || inst.op == Op::SSubb ||
                               inst.op == Op::SCselect32 || inst.op == Op::SCselect64;
        const auto result = eval_scalar(inst.op, a, b, reads_scc && scc());
        write_scalar(inst.dst, op.dst, result.value);
        if (result.scc) scc_ = result.scc;
    }

    static uint64_t saveexec(Op op, uint64_t a, uint64_t exec) {
        switch (op) {
            case Op::SAndSave: return a & exec;
            case Op::SOrSave: return a | exec;
            case Op::SXorSave: return a ^ exec;
            case Op::SAndn2Save: return a & ~exec;
            case Op::SOrn2Save: return a | ~exec;
            case Op::SNandSave: return ~(a & exec);
            case Op::SNorSave: return ~(a | exec);
            case Op::SXnorSave: return ~(a ^ exec);
            case Op::SAndn1Save: return ~a & exec;
            default: return ~a | exec;
        }
    }

    static bool compare_wide(Op op, uint64_t a, uint64_t b) {
        switch (op) {
            case Op::VCmpLtU64: return a < b;
            case Op::VCmpEqU64: return a == b;
            case Op::VCmpLeU64: return a <= b;
            case Op::VCmpGtU64: return a > b;
            case Op::VCmpNeU64: return a != b;
            default: return a >= b;
        }
    }

    // A compare writes 0 for the lanes EXEC excludes.
    void compare_step(const Inst& inst, const OpInfo& op) {
        uint64_t mask = 0;
        // Two pairs of SGPRs give every lane the same answer.
        if (op.a == 2 && compare_wide(inst.op, wide(inst.a, 2, inst), wide(inst.b, 2, inst)))
            mask = exec();
        for (uint32_t lane = 0; lane < lanes_ && op.a == 1; ++lane)
            if (active(lane) &&
                eval_compare(inst.op, source(inst.a, inst, lane), source(inst.b, inst, lane)))
                mask |= uint64_t{1} << lane;
        const uint16_t dst = op.format == Format::Vopc    ? kVccLo
                             : op.format == Format::Vopcx ? kExecLo
                                                          : inst.dst;
        write_scalar(dst, mask_words(), mask);
    }

    void carry_step(const Inst& inst) {
        const uint64_t carry_in = wide(kVccLo, mask_words(), inst);
        uint64_t carry_out = 0;
        for (uint32_t lane = 0; lane < lanes_; ++lane) {
            if (!active(lane)) continue;
            const uint64_t sum = uint64_t{source(inst.a, inst, lane)} + source(inst.b, inst, lane) +
                                 (carry_in >> lane & 1);
            vgprs_[inst.dst - kVgpr][lane] = {static_cast<uint32_t>(sum), true};
            carry_out |= (sum >> 32) << lane;
        }
        write_scalar(kVccLo, mask_words(), carry_out);
    }

    // The value is a pair of SGPRs: the same for every lane.
    void wide_shift_step(const Inst& inst) {
        const uint64_t value = wide(inst.b, 2, inst);
        for (uint32_t lane = 0; lane < lanes_; ++lane) {
            if (!active(lane)) continue;
            const uint32_t by = source(inst.a, inst, lane) & 63;
            const uint64_t shifted = inst.op == Op::VLshl64 ? value << by
                                     : inst.op == Op::VLshr64
                                         ? value >> by
                                         : static_cast<uint64_t>(static_cast<int64_t>(value) >> by);
            vgprs_[inst.dst - kVgpr][lane] = {static_cast<uint32_t>(shifted), true};
            vgprs_.at(inst.dst - kVgpr + 1)[lane] = {static_cast<uint32_t>(shifted >> 32), true};
        }
    }

    void vector_step(const Inst& inst, const OpInfo& op) {
        if (op.dst == 2) return wide_shift_step(inst);
        const bool masked = op.format == Format::Vop2Mask || op.format == Format::Vop3Mask;
        const uint64_t mask =
            masked ? wide(op.format == Format::Vop2Mask ? kVccLo : inst.c, mask_words(), inst) : 0;
        for (uint32_t lane = 0; lane < lanes_; ++lane) {
            if (!active(lane)) continue;
            auto& dst = vgprs_[inst.dst - kVgpr][lane];
            if (masked) {   // the value that is not chosen may be anything
                dst = {source(mask >> lane & 1 ? inst.b : inst.a, inst, lane), true};
                continue;
            }
            const uint32_t a = source(inst.a, inst, lane);
            if (op.format == Format::SdwaWord) {
                const bool high = inst.op == Op::VMovToHigh;
                const uint32_t kept = need(dst) & (high ? 0xffffu : 0xffff0000u);
                dst.value = kept | (a & 0xffffu) << (high ? 16 : 0);
            } else {
                dst = {eval_vector(inst.op, a, op.b ? source(inst.b, inst, lane) : 0, lane), true};
            }
        }
    }

    void read_lane(const Inst& inst, uint32_t lane) {
        write_scalar(inst.dst, 1, source(inst.a, inst, lane));
    }

    // Neither lane instruction looks at EXEC.
    void lane_step(const Inst& inst) {
        const uint32_t lane = scalar(inst.b, inst) & (lanes_ - 1);
        if (inst.op == Op::VReadLane) return read_lane(inst, lane);
        vgprs_[inst.dst - kVgpr][lane] = {scalar(inst.a, inst), true};
    }

    void memory_step(const Inst& inst, const OpInfo& op) {
        const bool share = op.format == Format::DsWrite || op.format == Format::DsRead;
        const uint32_t base = share ? need(sgprs_[kM0]) & 0xffffu : 0;
        for (uint32_t lane = 0; lane < lanes_; ++lane) {
            if (!active(lane)) continue;
            auto& word = share ? local_[base + inst.literal + lane * 4]
                               : memory_.at(size_t{inst.literal} * lanes_ + need(vgprs_[0][lane]));
            if (op.dst)
                vgprs_[inst.dst - kVgpr][lane] = {need(word), true};
            else
                word = {need(vgprs_[inst.a - kVgpr][lane]), true};
        }
    }

    uint32_t lanes_;
    const Program& program_;
    const WaveInput& input_;
    std::map<int, size_t> labels_;
    std::array<Word, 128> sgprs_{};
    std::array<std::array<Word, kLanes>, 64> vgprs_{};
    std::vector<Word> memory_;
    std::map<uint32_t, Word> local_;
    std::optional<bool> scc_;
};
}   // namespace

WaveResult run_model(const Program& program, const WaveInput& input) {
    return Wave(program, input).run();
}

}   // namespace prosper::shader_fuzz
