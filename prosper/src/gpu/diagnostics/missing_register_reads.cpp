// Adapts the compiler's port for reads without a value to the always-on observer.
#include "diagnostics/perf/missing_register_read.hpp"
#include "gpu/recompiler/rdna2_missing_register_reads.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace prosper::gpu {
namespace {
constexpr size_t kNamedSites = 6;
static_assert(diagnostics::perf::kMissingReadCauseNames.size() == kMissingReadCauses);
}   // namespace

void observe_missing_register_reads(const char* stage, uint64_t program,
                                    std::span<const MissingRegisterRead> reads) {
    if (reads.empty()) return;
    diagnostics::perf::MissingReadProgram row;
    row.stage = stage;
    for (size_t k = 0; k < reads.size(); ++k) {
        const auto& read = reads[k];
        ++row.reads[static_cast<size_t>(read.cause)];
        if (k >= kNamedSites) continue;
        if (k) row.sites += ',';
        row.sites += (read.file == PlaceholderFile::Scalar ? 's' : 'v') + std::to_string(read.reg) +
                     '@' + std::to_string(read.pc) + ':' + missing_read_cause_name(read.cause);
    }
    diagnostics::perf::note_missing_register_reads(program, row);
}
}   // namespace prosper::gpu
