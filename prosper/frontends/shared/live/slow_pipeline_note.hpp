// Says which compute program kept the submit thread waiting for the driver's compiler. A second is long
// enough to be seen as a hang and to be worth a line; the time of all of them is in the shader-compile
// alarm (src/diagnostics/perf).
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>

namespace prosper::frontend {
class SlowPipelineNote {
public:
    SlowPipelineNote(uint64_t program, size_t spirv_words)
        : program_(program), spirv_words_(spirv_words) {}
    SlowPipelineNote(const SlowPipelineNote&) = delete;
    SlowPipelineNote& operator=(const SlowPipelineNote&) = delete;
    ~SlowPipelineNote() {
        const std::chrono::duration<double> took = std::chrono::steady_clock::now() - begin_;
        if (took.count() >= 1.0)
            std::fprintf(
                stderr,
                "[slow-pipeline] the driver compiled compute program 0x%llx (%zu dwords of "
                "SPIR-V) in %.1f s\n",
                static_cast<unsigned long long>(program_), spirv_words_, took.count());
    }

private:
    uint64_t program_;
    size_t spirv_words_;
    std::chrono::steady_clock::time_point begin_ = std::chrono::steady_clock::now();
};
}   // namespace prosper::frontend
