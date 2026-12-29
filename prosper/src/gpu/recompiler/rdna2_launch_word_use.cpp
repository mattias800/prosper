#include "gpu/recompiler/rdna2_launch_word_use.hpp"

#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_launch_word_lanes.hpp"
#include "gpu/recompiler/rdna2_placeholder_origin_trace.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_vector_old_word.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace prosper::gpu {
namespace {

constexpr uint32_t kAllBits = UINT32_MAX;
constexpr uint32_t kVop2LshrrevB32 = 0x16, kVop2AndB32 = 0x1b;
constexpr uint32_t kVop3Vop2Base = 0x100, kVop3BfeU32 = 0x148;
// The widest VDATA a store or atomic consumes: a 64-bit compare-swap pair.
constexpr int kMaxStoreDataWords = 4;

bool in_span(int reg, int first, uint32_t words) {
    return reg >= first && reg - first < static_cast<int>(words);
}

std::optional<uint32_t> constant(const Rdna2Inst& in, uint32_t source) {
    if (in.src[source].kind == OperandKind::InlineInt)
        return static_cast<uint32_t>(in.src[source].value);
    if (in.src[source].kind == OperandKind::Literal) return in.literal;
    return std::nullopt;
}

// Whether source `k` can read `vgpr`. Relative sources can read any register from the encoded one
// up, or v0 when the index leaves the register file.
bool source_reads(const Rdna2Inst& in, uint32_t k, int vgpr) {
    if (in.src[k].kind != OperandKind::VGPR) return false;
    const auto relative = rdna2_instruction_effects(in).m0_relative;
    if (relative != Rdna2M0Relative::None) return true;
    if (in.fmt == Rdna2Format::MIMG && k == 0) {
        for (uint32_t n = 0; n < rdna2_mimg_read_address_count(in); ++n) {
            const int reg = rdna2_mimg_address_vgpr(in, n);
            if (reg < 0 || reg == vgpr) return true;
        }
        return rdna2_mimg_read_address_count(in) == 0;
    }
    if (in.fmt == Rdna2Format::EXP) {
        const uint32_t enabled =
            in.exp_compr ? (k < 2 ? (in.exp_en >> (2 * k)) & 3u : 0u) : (in.exp_en >> k) & 1u;
        return enabled && in.src[k].value == vgpr;
    }
    return in_span(vgpr, in.src[k].value, rdna2_vgpr_source_span(in, k));
}

// The bits of source `k`'s word the instruction's result can depend on.
uint32_t source_bits(const Rdna2Inst& in, uint32_t k) {
    if (in.has_sdwa || in.has_dpp) return kAllBits;
    if (in.fmt == Rdna2Format::VOP3 && in.opcode == kVop3BfeU32 && k == 0) {
        const auto offset = constant(in, 1), width = constant(in, 2);
        if (!offset || !width) return kAllBits;
        const uint32_t bits = *width & 31u;
        return ((uint32_t{1} << bits) - 1u) << (*offset & 31u);
    }
    const bool vop3 = in.fmt == Rdna2Format::VOP3;
    if (!vop3 && in.fmt != Rdna2Format::VOP2) return kAllBits;
    if (vop3 && in.opcode < kVop3Vop2Base) return kAllBits;
    const uint32_t opcode = vop3 ? in.opcode - kVop3Vop2Base : in.opcode;
    if (opcode == kVop2AndB32) return constant(in, 1 - std::min(k, 1u)).value_or(kAllBits);
    if (opcode == kVop2LshrrevB32 && k == 1) {
        const auto shift = constant(in, 0);
        return shift ? kAllBits << (*shift & 31u) : kAllBits;
    }
    return kAllBits;
}

uint32_t bits_read(const Rdna2Inst& in, int vgpr) {
    uint32_t bits = 0;
    for (uint32_t k = 0; k < in.n_src; ++k)
        if (source_reads(in, k, vgpr)) bits |= source_bits(in, k);
    if (in.dst.kind != OperandKind::VGPR) return bits;
    const bool stores_data =
        rdna2_instruction_may_write_memory(in) && in_span(vgpr, in.dst.value, kMaxStoreDataWords);
    const bool swaps = rdna2_instruction_effects(in).writes_src0 && in.dst.value == vgpr;
    return stores_data || swaps ? kAllBits : bits;
}

}   // namespace

// The program's instruction graph with EXEC knowledge, shared by the questions about one program.
struct InterpolationWordUse::Flow {
    PlaceholderOriginProgram program;
    std::unique_ptr<detail::PlaceholderOriginTrace> trace;
    std::vector<std::vector<uint32_t>> successors;
    bool described = false;   // the decoded branches describe every transfer

    Flow(const std::vector<Rdna2Inst>& instructions, uint32_t wave_size) {
        if (instructions.empty() ||
            std::any_of(instructions.begin(), instructions.end(), rdna2_escapes_decoded_effects))
            return;
        described = true;
        program.instructions = instructions;
        program.entry_full_exec = true;
        program.wave_size = wave_size;
        trace = std::make_unique<detail::PlaceholderOriginTrace>(program);
        successors.resize(instructions.size());
        for (uint32_t i = 0; i < trace->predecessors.size(); ++i)
            for (const uint32_t pred : trace->predecessors[i]) successors[pred].push_back(i);
    }

    // The bits read of the word `vgpr` holds before each instruction in `work`, until something
    // replaces it. `visit` may settle an instruction itself.
    enum class Step : uint8_t { Ordinary, Pass, Stop, Read };
    template <class Visit>
    uint32_t bits(uint32_t vgpr, std::vector<uint32_t> work, Visit visit) const {
        const PlaceholderWord word{PlaceholderFile::Vector, static_cast<int>(vgpr)};
        uint32_t bits = 0;
        std::vector<bool> holds_word(program.instructions.size(), false);
        for (const uint32_t start : work) holds_word[start] = true;
        while (!work.empty() && bits != kAllBits) {
            const uint32_t i = work.back();
            work.pop_back();
            const auto& in = program.instructions[i];
            const Step step = visit(i);
            if (step == Step::Read) return kAllBits;
            if (step == Step::Stop) continue;
            if (step == Step::Ordinary) {
                bits |= bits_read(in, word.reg);
                if (trace->writes(in, word)) {
                    // An accumulator, a partial destination or a relative write reads or keeps the
                    // word even when every lane executes.
                    if (vector_write_depends_on_old_word(in, /*full_exec=*/true)) return kAllBits;
                    if (trace->full_exec[i]) continue;
                }
            }
            for (const uint32_t next : successors[i])
                if (!holds_word[next]) {
                    holds_word[next] = true;
                    work.push_back(next);
                }
        }
        return bits;
    }

    // How one instruction uses the word for launch_word_is_read. VINTRP is no reader.
    LaunchWordAccess access(uint32_t i, const PlaceholderWord& word) const {
        const auto& in = program.instructions[i];
        const auto flow = rdna2_instruction_effects(in).lane_flow;
        const bool interpolates = in.fmt == Rdna2Format::VINTRP;
        const bool quad_dpp = in.has_dpp && in.dpp_ctrl <= 0xffu;   // DPP_QUAD_PERM
        LaunchWordAccess out;
        out.reads = !interpolates && bits_read(in, word.reg) != 0;
        out.quad_only = in.fmt == Rdna2Format::MIMG || quad_dpp;
        out.reads_other_lanes = out.quad_only || in.has_dpp || flow == Rdna2LaneFlow::ReadLane ||
                                flow == Rdna2LaneFlow::CrossLane;
        out.writes = trace->writes(in, word);
        out.keeps_old = !interpolates && vector_write_depends_on_old_word(in, /*full_exec=*/true);
        return out;
    }
};

uint32_t launch_word_bits_read(const std::vector<Rdna2Inst>& instructions, uint32_t vgpr,
                               uint32_t wave_size) {
    using Flow = InterpolationWordUse::Flow;
    const Flow flow(instructions, wave_size);
    if (!flow.described) return kAllBits;
    const uint32_t reached =
        flow.bits(vgpr, {0}, [](uint32_t) { return Flow::Step::Ordinary; });
    if (!reached) return 0;
    // That walk only believes a write under a full EXEC. Of the bits it found, keep those that some
    // lane can still read once the masks are followed.
    const PlaceholderWord word{PlaceholderFile::Vector, static_cast<int>(vgpr)};
    const auto& code = flow.program.instructions;
    std::vector<LaunchWordAccess> accesses;
    std::vector<uint32_t> bits;
    accesses.reserve(code.size());
    bits.reserve(code.size());
    for (uint32_t i = 0; i < code.size(); ++i) {
        LaunchWordAccess access = flow.access(i, word);
        access.keeps_old = vector_write_depends_on_old_word(code[i], /*full_exec=*/true);
        accesses.push_back(access);
        bits.push_back(access.writes && access.keeps_old ? kAllBits : bits_read(code[i], word.reg));
    }
    uint32_t read = 0;
    for (const uint32_t group : std::set<uint32_t>(bits.begin(), bits.end())) {
        if (!(group & reached & ~read)) continue;
        const auto access_of_group = [&](uint32_t i) {
            LaunchWordAccess access = accesses[i];
            access.reads = bits[i] == group && bits_read(code[i], word.reg);
            access.keeps_old = access.keeps_old && bits[i] == group;
            return access;
        };
        if (launch_word_is_read(code, flow.trace->shape->cfg, wave_size, access_of_group))
            read |= group;
    }
    return read & reached;
}

InterpolationWordUse::InterpolationWordUse(const std::vector<Rdna2Inst>& instructions)
    : flow_(std::make_unique<Flow>(instructions, 64)) {}
InterpolationWordUse::~InterpolationWordUse() = default;

bool InterpolationWordUse::reads_entry_word(uint32_t vgpr, Lanes lanes) const {
    if (!flow_->described) return true;
    using Step = Flow::Step;
    const auto& code = flow_->program.instructions;
    const auto writes = [&](const Rdna2Inst& in) {
        return in.dst.kind == OperandKind::VGPR && in.dst.value == static_cast<int>(vgpr);
    };
    const PlaceholderWord word{PlaceholderFile::Vector, static_cast<int>(vgpr)};
    if (lanes == Observed) {
        if (!launch_word_is_read(code, flow_->trace->shape->cfg, flow_->program.wave_size,
                                 [&](uint32_t i) { return flow_->access(i, word); }))
            return false;
    } else {
        const auto entry = [&](uint32_t i) {
            if (code[i].fmt != Rdna2Format::VINTRP) return Step::Ordinary;
            return writes(code[i]) && flow_->trace->full_exec[i] ? Step::Stop : Step::Pass;
        };
        if (!flow_->bits(vgpr, {0}, entry)) return false;
    }
    // What P1 left is complete again after the P2 that runs under the same EXEC.
    const auto after_p1 = [&](uint32_t i) {
        if (rdna2_instruction_may_change_exec(code[i])) return Step::Read;
        if (code[i].fmt == Rdna2Format::VINTRP) return writes(code[i]) ? Step::Stop : Step::Pass;
        return flow_->trace->writes(code[i], {PlaceholderFile::Vector, static_cast<int>(vgpr)}) &&
                       !vector_write_depends_on_old_word(code[i], /*full_exec=*/true) &&
                       !bits_read(code[i], static_cast<int>(vgpr))
                   ? Step::Stop
                   : Step::Ordinary;
    };
    std::vector<uint32_t> starts;
    for (uint32_t i = 0; i < code.size(); ++i)
        if (rdna2_vintrp_is_p1(code[i]) && writes(code[i]))
            starts.insert(starts.end(), flow_->successors[i].begin(), flow_->successors[i].end());
    return !flow_->bits(vgpr, std::move(starts), after_p1);
}

std::optional<uint32_t> InterpolationWordUse::altered_interpolation() const {
    if (!flow_->described) return std::nullopt;
    const auto& code = flow_->program.instructions;
    const auto reads = [&](const Rdna2Inst& in, int vgpr) {
        return in.fmt == Rdna2Format::VINTRP && in.opcode <= 1 && in.src[0].value == vgpr;
    };
    std::set<int> sources;
    for (const auto& in : code)
        if (in.fmt == Rdna2Format::VINTRP && in.opcode <= 1) sources.insert(in.src[0].value);
    for (const int vgpr : sources) {
        std::vector<uint32_t> work;
        for (uint32_t i = 0; i < code.size(); ++i)
            if (flow_->trace->writes(code[i], {PlaceholderFile::Vector, vgpr}))
                work.insert(work.end(), flow_->successors[i].begin(), flow_->successors[i].end());
        std::vector<bool> altered(code.size(), false);
        while (!work.empty()) {
            const uint32_t i = work.back();
            work.pop_back();
            if (altered[i]) continue;
            altered[i] = true;
            if (reads(code[i], vgpr)) return code[i].pc;
            work.insert(work.end(), flow_->successors[i].begin(), flow_->successors[i].end());
        }
    }
    return std::nullopt;
}

}   // namespace prosper::gpu
