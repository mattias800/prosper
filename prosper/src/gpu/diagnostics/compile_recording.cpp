#include "gpu/diagnostics/compile_recording.hpp"

#include "diagnostics/env_cache.hpp"
#include "gpu/diagnostics/capture_directory.hpp"
#include "gpu/diagnostics/refused_shader_inputs.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <cinttypes>
#include <cstdio>
#include <exception>
#include <mutex>
#include <set>
#include <tuple>

namespace prosper::gpu {
namespace {

struct Recording {
    std::mutex mutex;
    std::string root, directory;
    bool failed = false;   // said once; the run records nothing more
    std::set<std::tuple<std::string, uint32_t, uint64_t>> seen;   // stage, compiler, code hash
};

Recording& recording() {
    static Recording r;
    return r;
}

uint64_t code_hash(std::span<const uint32_t> code, uint32_t compiler) {
    uint64_t h = 0xcbf29ce484222325ull ^ compiler;   // FNV-1a over the words
    for (uint32_t word : code) h = (h ^ word) * 0x100000001b3ull;
    return h;
}

bool write_program(const std::string& path, std::span<const uint32_t> code) {
    FILE* file = std::fopen(path.c_str(), "wb");
    if (!file) return false;
    const bool written = std::fwrite(code.data(), 4, code.size(), file) == code.size();
    return std::fclose(file) == 0 && written;
}

void stop(Recording& r, const std::string& why) {
    r.failed = true;
    std::fprintf(stderr, "[record-compiles] stopped, cannot write %s\n", why.c_str());
}

}   // namespace

bool compile_recording_on() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read once; nothing sets it at run time.
    return PROSPER_ENV_ON("PROSPER_RECORD_COMPILES");
}

bool record_compile(const char* stage, uint32_t compiler, uint64_t address,
                    std::span<const uint32_t> code,
                    const std::function<bool(const std::string& stem)>& write_inputs) {
    if (!compile_recording_on() || code.empty()) return false;
    try {
        const uint64_t hash = code_hash(code, compiler);
        Recording& r = recording();
        const std::scoped_lock lock(r.mutex);
        if (r.failed || !r.seen.emplace(stage, compiler, hash).second) return false;
        if (r.directory.empty()) {
            std::string error;
            r.directory = create_capture_directory(r.root, "recorded_compiles", error);
            if (r.directory.empty()) {
                stop(r, error);
                return false;
            }
            std::fprintf(stderr, "[record-compiles] every program this run compiles -> %s\n",
                         r.directory.c_str());
        }
        char name[64];
        std::snprintf(name, sizeof name, "/%s_%" PRIx64 "_%016" PRIx64, stage, address, hash);
        const std::string stem = r.directory + name;
        if (write_program(stem + ".bin", code)) return write_inputs(stem);
        stop(r, stem);
    } catch (const std::exception& e) {
        // A record is not worth a failed compile.
        std::fprintf(stderr, "[record-compiles] program 0x%" PRIx64 " not recorded: %s\n", address,
                     e.what());
    }
    return false;
}

void record_compute_compile(uint64_t address, std::span<const uint32_t> code,
                            const ShaderResourceTable* table, const ComputeShaderConfig& config,
                            bool produced) {
    if (!compile_recording_on()) return;
    record_compile("cs", 0, address, code, [&](const std::string& stem) {
        return write_refused_compute_inputs(stem + ".inputs", address, table, config,
                                            produced ? kLiveCompiled
                                                     : last_terminal_reject_reason(address));
    });
}

std::string compile_recording_directory() {
    Recording& r = recording();
    const std::scoped_lock lock(r.mutex);
    return r.directory;
}

void reset_compile_recording_for_test(const std::string& root) {
    Recording& r = recording();
    const std::scoped_lock lock(r.mutex);
    r.root = root;
    r.directory.clear();
    r.failed = false;
    r.seen.clear();
}

}   // namespace prosper::gpu
