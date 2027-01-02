// rdna2_missing_register_reads.hpp -- reads of a register prosper holds no value for.
//
// Such a read emits the constant 0. This records each one and, once the compiler has selected a
// module, reports the reads of that module. It observes only: no emitted word depends on it.
#pragma once
#include "gpu/recompiler/float_mode_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_readfirst_route.hpp"

#include <compare>
#include <cstdint>
#include <span>
#include <vector>

namespace prosper::gpu {
struct SpirvCompute;
struct RecompileDiagnosticContext;
enum class RecompileDiagnosticStage : uint8_t;

enum class MissingReadCause : uint8_t {
    NeverLoaded,   // hardware does not load the register either: any value is a possible one
    LaunchUnsupplied,   // hardware loads it, and the stage shell does not supply it
    LaunchUnknown,   // nothing writes it, and the launch inventory does not cover it
    LostWrite,   // an instruction writes it on some path to the read; prosper dropped the value
};
inline constexpr uint32_t kMissingReadCauses = 4;
const char* missing_read_cause_name(MissingReadCause);

struct MissingRegisterRead {
    uint32_t pc = 0;
    PlaceholderFile file = PlaceholderFile::Scalar;   // Scalar or Vector
    int reg = 0;
    MissingReadCause cause = MissingReadCause::LaunchUnknown;
    auto operator<=>(const MissingRegisterRead&) const = default;
};

// The emitter's side.
void note_missing_register_read(SpirvCompute&, const Rdna2Inst&, PlaceholderFile, int reg);
// `value` is what `reg` holds. Notes the read when it is a dispatcher variable that no instruction
// has written on any path here, so that it still holds the zero it was initialized with.
void note_zero_seeded_read(SpirvCompute&, const Rdna2Inst&, PlaceholderFile, int reg,
                           uint32_t value);

// Sorted, without duplicates, and each with its cause. A null `launch` knows no inventory. Leaves
// out a scalar whose value reaches no use (ir/analysis/value_uses.hpp): prosper takes a descriptor
// and a base pointer from the resource table, and interpolates without PRIM_MASK in M0.
std::vector<MissingRegisterRead>
explain_missing_register_reads(std::vector<MissingRegisterRead>, const std::vector<Rdna2Inst>&,
                               const PlaceholderOriginProgram* launch);
// Keeps the reads of a finished module until the compiler has chosen between its attempts.
void retain_missing_register_reads(const SpirvCompute&, const std::vector<Rdna2Inst>&,
                                   std::span<const uint32_t> module);

// Whether a finished graphics module computes with one of the `count` SGPRs from `first`, which
// hardware loads with system state (PRIM_MASK, the merged stage's words) and prosper has no value
// for. Names it as the reason to refuse the program. A write that prosper lost is another defect.
bool refuse_launch_system_read(const SpirvCompute&, const std::vector<Rdna2Inst>&, uint32_t first,
                               uint32_t count);

// One outermost compiler request.
class MissingRegisterReadSelection {
public:
    MissingRegisterReadSelection();
    ~MissingRegisterReadSelection();
    MissingRegisterReadSelection(const MissingRegisterReadSelection&) = delete;
    MissingRegisterReadSelection& operator=(const MissingRegisterReadSelection&) = delete;
    // Reports the reads of `module`, the attempt the compiler returns.
    void selected(const RecompileDiagnosticContext&, std::span<const uint32_t> module) const;

private:
    struct Retained;
    friend void retain_missing_register_reads(const SpirvCompute&, const std::vector<Rdna2Inst>&,
                                              std::span<const uint32_t>);
    std::vector<Retained> retained_;
    MissingRegisterReadSelection* previous_;
};

// What the compiler has to say about a module it returns. The store of translated shaders keeps it
// beside the module and says it again when it brings the module back.
struct TranslationReport {
    RecompileDiagnosticStage stage{};
    uint32_t wave_size = 0;
    std::vector<MissingRegisterRead> reads;
    std::vector<ReadfirstSite> readfirst;
    FloatModeVerdict float_mode;
    // Arbitrary values stand in for words that no path wrote, here read at so many named sites.
    bool admits_placeholders = false;
    uint64_t fresh_mask = 0, loop_carry = 0;
};
void report_translation(uint64_t program_address, const TranslationReport&);

// Collects the reports made on this thread while it exists.
class TranslationReportCapture {
public:
    TranslationReportCapture();
    ~TranslationReportCapture();
    TranslationReportCapture(const TranslationReportCapture&) = delete;
    TranslationReportCapture& operator=(const TranslationReportCapture&) = delete;
    const std::vector<TranslationReport>& reports() const { return reports_; }

private:
    friend void report_translation(uint64_t, const TranslationReport&);
    std::vector<TranslationReport> reports_;
    TranslationReportCapture* previous_;
};

// Collects what the outermost compiler requests on this thread report while it exists.
class MissingRegisterReadCapture {
public:
    MissingRegisterReadCapture();
    ~MissingRegisterReadCapture();
    MissingRegisterReadCapture(const MissingRegisterReadCapture&) = delete;
    MissingRegisterReadCapture& operator=(const MissingRegisterReadCapture&) = delete;
    const std::vector<MissingRegisterRead>& reads() const { return reads_; }

private:
    friend void report_translation(uint64_t, const TranslationReport&);
    std::vector<MissingRegisterRead> reads_;
    MissingRegisterReadCapture* previous_;
};

// Output-only port, implemented in gpu/diagnostics.
void observe_missing_register_reads(const char* stage, uint64_t program,
                                    std::span<const MissingRegisterRead>);
}   // namespace prosper::gpu
