#include "gpu/recompiler/rdna2_missing_register_reads.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder_observation.hpp"

#include "gpu/recompiler/float_mode_support.hpp"
#include "gpu/recompiler/ir/analysis/value_uses.hpp"
#include "gpu/recompiler/rdna2_placeholder_origin_trace.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <utility>

namespace prosper::gpu {
namespace {
thread_local MissingRegisterReadSelection* selection = nullptr;
thread_local TranslationReportCapture* report_capture = nullptr;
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

MissingReadCause launch_cause(const PlaceholderOriginProgram* launch,
                              const MissingRegisterRead& read) {
    if (!launch) return MissingReadCause::LaunchUnknown;
    if (read.file == PlaceholderFile::Scalar) {
        if (launch->loaded_scalars.contains(read.reg)) return MissingReadCause::LaunchUnsupplied;
        return launch->scalar_profile_known || read.reg >= launch->unloaded_scalars_from
                   ? MissingReadCause::NeverLoaded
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
    const ir::analysis::ValueUses uses(ins, {program.wave_size, program.native_interpolation});
    std::erase_if(reads, [&](const auto& read) {
        const auto at = std::ranges::find(ins, read.pc, &Rdna2Inst::pc);
        return read.file == PlaceholderFile::Scalar && at != ins.end() &&
               !uses.reads_value(static_cast<uint32_t>(at - ins.begin()),
                                 static_cast<ir::analysis::WordId>(read.reg));
    });
    for (auto& read : reads)
        read.cause = written_before(trace, read.pc, {read.file, read.reg})
                         ? MissingReadCause::LostWrite
                         : launch_cause(launch, read);
    return reads;
}

bool refuse_launch_system_read(const SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                               uint32_t first, uint32_t count) {
    for (const auto& read : explain_missing_register_reads(b.missing_register_reads, ins,
                                                           b.placeholder_origin_program.get())) {
        const auto word = static_cast<uint32_t>(read.reg);
        if (read.file != PlaceholderFile::Scalar || read.cause == MissingReadCause::LostWrite ||
            word < first || word - first >= count)
            continue;
        // s4 of a merged vertex stage is the one word with a name of its own: a tessellation
        // evaluation program reads its patch through it.
        const bool off_chip = b.diagnostic.stage == RecompileDiagnosticStage::Vertex && word == 4;
        log_recompile_diagnostic(b.diagnostic, "recompile-reject", "terminal",
                                 "launch-system-word s%u pc=%u has no value%s", word, read.pc,
                                 off_chip ? ": off-chip LDS base (tessellation)" : "");
        return true;
    }
    return false;
}

TranslationReportCapture::TranslationReportCapture()
    : previous_(std::exchange(report_capture, this)) {}

TranslationReportCapture::~TranslationReportCapture() {
    report_capture = previous_;
}

void report_translation(uint64_t program_address, const TranslationReport& report) {
    if (report_capture) report_capture->reports_.push_back(report);
    if (capture)
        capture->reads_.insert(capture->reads_.end(), report.reads.begin(), report.reads.end());
    if (report.admits_placeholders)
        observe_arbitrary_placeholder_admission(program_address, report.fresh_mask,
                                                report.loop_carry);
    const char* const stage = stage_name(report.stage);
    report_readfirst_sites(report.readfirst);
    observe_readfirst_sites(stage, program_address, report.wave_size, report.readfirst);
    observe_float_mode(stage, program_address, report.float_mode);
    observe_missing_register_reads(stage, program_address, report.reads);
}

struct MissingRegisterReadSelection::Retained {
    std::vector<uint32_t> module;
    TranslationReport report;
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
                                        {.stage = b.diagnostic.stage,
                                         .wave_size = b.wave_size,
                                         .reads = std::move(reads),
                                         .readfirst = std::move(readfirst),
                                         .float_mode = b.float_mode_verdict}});
}

MissingRegisterReadCapture::MissingRegisterReadCapture()
    : previous_(std::exchange(capture, this)) {}

MissingRegisterReadCapture::~MissingRegisterReadCapture() {
    capture = previous_;
}

void MissingRegisterReadSelection::selected(const RecompileDiagnosticContext& diagnostic,
                                            std::span<const uint32_t> module) const {
    // Two attempts with the same words performed the same reads.
    for (const Retained& attempt : retained_)
        if (std::ranges::equal(attempt.module, module)) {
            TranslationReport report = attempt.report;
            report.stage = diagnostic.stage;
            report_translation(diagnostic.program_address, report);
            return;
        }
}
}   // namespace prosper::gpu
