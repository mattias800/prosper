#include "gpu/recompiler/rdna2_missing_register_reads.hpp"

#include "gpu/recompiler/float_mode_support.hpp"
#include "gpu/recompiler/ir/analysis/steps.hpp"
#include "gpu/recompiler/rdna2_placeholder_origin_trace.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <utility>

namespace prosper::gpu {
namespace {
thread_local MissingRegisterReadSelection* selection = nullptr;
thread_local MissingRegisterReadCapture* capture = nullptr;

// Whether some path to the instruction at `pc` passes a write of `word`.
bool written_before(const detail::PlaceholderOriginTrace& trace, uint32_t pc,
                    PlaceholderWord word) {
    const auto& ins = trace.program.instructions;
    const auto at = std::ranges::find(ins, pc, &Rdna2Inst::pc);
    if (at == ins.end() || trace.predecessors.empty()) return false;
    std::vector<bool> seen(ins.size());
    std::vector<uint32_t> work = trace.predecessors[static_cast<size_t>(at - ins.begin())];
    while (!work.empty()) {
        const uint32_t index = work.back();
        work.pop_back();
        if (seen[index]) continue;
        seen[index] = true;
        if (trace.writes(ins[index], word)) return true;
        const auto& more = trace.predecessors[index];
        work.insert(work.end(), more.begin(), more.end());
    }
    return false;
}

// Whether each read that the value `ins[from]` leaves in `word` can reach is one `allowed` takes.
template <class Allowed>
bool every_reader(const std::vector<Rdna2Inst>& instructions,
                  const ir::analysis::StepProgram& steps,
                  const std::vector<std::vector<uint32_t>>& successors, uint32_t from,
                  ir::analysis::WordId word, const Allowed& allowed) {
    using ir::analysis::WriteRule;
    std::vector<bool> seen(successors.size());
    std::vector<uint32_t> work = successors[from];
    while (!work.empty()) {
        const uint32_t index = work.back();
        work.pop_back();
        if (seen[index]) continue;
        seen[index] = true;
        const auto& step = steps.steps[index];
        // No image instruction reads M0, whether the effects table describes it or not.
        const bool harmless =
            word == ir::analysis::kM0Word && instructions[index].fmt == Rdna2Format::MIMG;
        if (step.unknown && !harmless) return false;
        for (const auto& read : steps.reads_of(step))
            if ((read.word == word || read.pair_hi == word) && !allowed(index, read)) return false;
        if (std::ranges::any_of(steps.writes_of(step), [&](const auto& write) {
                return write.word == word && write.rule == WriteRule::Assign;
            }))
            continue;
        work.insert(work.end(), successors[index].begin(), successors[index].end());
    }
    return true;
}

// Finds the reads whose value another part of the compiler replaces.
class ReplacedReads {
public:
    explicit ReplacedReads(const detail::PlaceholderOriginTrace& trace)
        : ins_(trace.program.instructions), predecessors_(trace.predecessors),
          successors_(ins_.size()),
          steps_(ir::analysis::build_steps(
              ins_, {trace.program.wave_size, trace.program.native_interpolation})) {
        for (uint32_t index = 0; index < predecessors_.size(); ++index)
            for (uint32_t before : predecessors_[index]) successors_[before].push_back(index);
    }

    bool contains(const MissingRegisterRead& read) const {
        const auto at = std::ranges::find(ins_, read.pc, &Rdna2Inst::pc);
        if (read.file != PlaceholderFile::Scalar || at == ins_.end() || predecessors_.empty())
            return false;
        const auto index = static_cast<uint32_t>(at - ins_.begin());
        return moves_prim_mask(index) || offsets_program_counter(index, read.reg);
    }

private:
    // s_mov_b32 m0, sN: the host interpolates, so no V_INTERP looks at M0.
    bool moves_prim_mask(uint32_t index) const {
        const Rdna2Inst& in = ins_[index];
        return in.fmt == Rdna2Format::SOP1 && in.opcode == 0x03 &&
               in.dst.value == ir::analysis::kM0Word &&
               every_reader(ins_, steps_, successors_, index, ir::analysis::kM0Word,
                            [&](uint32_t reader, const auto&) {
                                return ins_[reader].fmt == Rdna2Format::VINTRP;
                            });
    }
    // s_add_u32 / s_addc_u32 sN, sN, constant after s_getpc_b64: the loads through the pair take
    // their address from the resource table, or are refused.
    bool offsets_program_counter(uint32_t index, int reg) const {
        const Rdna2Inst& in = ins_[index];
        return in.fmt == Rdna2Format::SOP2 && (in.opcode == 0x00 || in.opcode == 0x04) &&
               in.dst.value == reg && follows_getpc(index, reg) &&
               every_reader(ins_, steps_, successors_, index,
                            static_cast<ir::analysis::WordId>(reg),
                            [](uint32_t, const auto& read) { return read.resource; });
    }
    // The three instructions stand together in one block.
    bool follows_getpc(uint32_t index, int reg) const {
        for (int back = 0; back < 3 && predecessors_[index].size() == 1; ++back) {
            index = predecessors_[index].front();
            const Rdna2Inst& in = ins_[index];
            if (in.fmt == Rdna2Format::SOP1 && in.opcode == 0x1f)
                return in.dst.value == reg || in.dst.value + 1 == reg;
        }
        return false;
    }

    const std::vector<Rdna2Inst>& ins_;
    const std::vector<std::vector<uint32_t>>& predecessors_;
    std::vector<std::vector<uint32_t>> successors_;
    ir::analysis::StepProgram steps_;
};

MissingReadCause launch_cause(const PlaceholderOriginProgram* launch,
                              const MissingRegisterRead& read) {
    if (!launch) return MissingReadCause::LaunchUnknown;
    if (read.file == PlaceholderFile::Scalar) {
        if (launch->loaded_scalars.contains(read.reg)) return MissingReadCause::LaunchUnsupplied;
        return launch->scalar_profile_known ? MissingReadCause::NeverLoaded
                                            : MissingReadCause::LaunchUnknown;
    }
    for (const auto& word : launch->vectors)
        if (static_cast<int>(word.vgpr) == read.reg && word.state != LaunchVgprState::Reserved)
            return MissingReadCause::LaunchUnsupplied;
    return launch->vector_profile_known ? MissingReadCause::NeverLoaded
                                        : MissingReadCause::LaunchUnknown;
}

const char* stage_name(RecompileDiagnosticStage stage) {
    switch (stage) {
        case RecompileDiagnosticStage::Vertex: return "vertex";
        case RecompileDiagnosticStage::Fragment: return "fragment";
        case RecompileDiagnosticStage::Compute: return "compute";
        default: return "standalone";
    }
}
}   // namespace

const char* missing_read_cause_name(MissingReadCause cause) {
    static constexpr const char* names[kMissingReadCauses] = {"never-loaded", "launch-unsupplied",
                                                              "launch-unknown", "lost-write"};
    return names[static_cast<unsigned>(cause)];
}

void note_missing_register_read(SpirvCompute& b, const Rdna2Inst& in, PlaceholderFile file,
                                int reg) {
    b.missing_register_reads.push_back({in.pc, file, reg});
}

void note_zero_seeded_read(SpirvCompute& b, const Rdna2Inst& in, PlaceholderFile file, int reg,
                           uint32_t value) {
    if (!b.zero_seeded_values.empty() && b.zero_seeded_values.contains(value))
        note_missing_register_read(b, in, file, reg);
}

std::vector<MissingRegisterRead>
explain_missing_register_reads(std::vector<MissingRegisterRead> reads,
                               const std::vector<Rdna2Inst>& ins,
                               const PlaceholderOriginProgram* launch) {
    if (reads.empty()) return reads;
    std::ranges::sort(reads);
    const auto repeated = std::ranges::unique(reads);
    reads.erase(repeated.begin(), repeated.end());
    PlaceholderOriginProgram program;
    program.instructions = ins;
    if (launch) {
        program.native_interpolation = launch->native_interpolation;
        program.wave_size = launch->wave_size;
    }
    const detail::PlaceholderOriginTrace trace(program);
    const ReplacedReads replaced(trace);
    std::erase_if(reads, [&](const auto& read) { return replaced.contains(read); });
    for (auto& read : reads)
        read.cause = written_before(trace, read.pc, {read.file, read.reg})
                         ? MissingReadCause::LostWrite
                         : launch_cause(launch, read);
    return reads;
}

struct MissingRegisterReadSelection::Retained {
    std::vector<uint32_t> module;
    std::vector<MissingRegisterRead> reads;
    std::vector<ReadfirstSite> readfirst;
    uint32_t wave_size = 0;
    FloatModeVerdict float_mode;
};

MissingRegisterReadSelection::MissingRegisterReadSelection()
    : previous_(std::exchange(selection, this)) {}

MissingRegisterReadSelection::~MissingRegisterReadSelection() {
    selection = previous_;
}

void retain_missing_register_reads(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                                   std::span<const uint32_t> module) {
    if (module.empty() || !selection) return;
    const bool float_mode_missing = !b.float_mode_verdict.missing.empty();
    if (b.missing_register_reads.empty() && b.readfirst_sites.empty() && !float_mode_missing)
        return;
    auto reads = explain_missing_register_reads(b.missing_register_reads, ins,
                                                b.placeholder_origin_program.get());
    auto readfirst = explain_readfirst_sites(b.readfirst_sites, ins, b.wave_size, b.is_compute);
    if (!reads.empty() || !readfirst.empty() || float_mode_missing)
        selection->retained_.push_back({{module.begin(), module.end()},
                                        std::move(reads),
                                        std::move(readfirst),
                                        b.wave_size,
                                        b.float_mode_verdict});
}

MissingRegisterReadCapture::MissingRegisterReadCapture()
    : previous_(std::exchange(capture, this)) {}

MissingRegisterReadCapture::~MissingRegisterReadCapture() {
    capture = previous_;
}

void MissingRegisterReadSelection::selected(const RecompileDiagnosticContext& diagnostic,
                                            std::span<const uint32_t> module) const {
    // Two attempts with the same words performed the same reads.
    for (const auto& attempt : retained_)
        if (std::ranges::equal(attempt.module, module)) {
            if (capture)
                capture->reads_.insert(capture->reads_.end(), attempt.reads.begin(),
                                       attempt.reads.end());
            report_readfirst_sites(attempt.readfirst);
            observe_readfirst_sites(stage_name(diagnostic.stage), diagnostic.program_address,
                                    attempt.wave_size, attempt.readfirst);
            observe_float_mode(stage_name(diagnostic.stage), diagnostic.program_address,
                               attempt.float_mode);
            observe_missing_register_reads(stage_name(diagnostic.stage), diagnostic.program_address,
                                           attempt.reads);
            return;
        }
}
}   // namespace prosper::gpu
