// traced_program_dump.hpp -- writes the machine code of the dispatch that PROSPER_COMPUTELOG traces.
#pragma once
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace prosper::frontend {

// The raw-guest half of PROSPER_COMPUTELOG_SPIRV. That switch answers "what did we emit"; this one
// answers "what did the guest actually write", which is the only ground truth for a control-flow
// question and the exact input `tools/shader_inspect` decodes. It writes ONE traced program to an
// exact path you name, which is what makes it the right tool for comparing the two halves of a
// divergence.
//
// This comment used to add that the alternative was hash-matching a PROSPER_SHADER_DUMP_SUCCESS
// directory by hand, "because those filenames carry no code address". That is no longer true: #3196
// put the guest address in those filenames and added PROSPER_SHADER_DUMP_PROGRAM to narrow the dump
// to named programs, so either route now recovers a program by address.
//
// The length is re-derived here rather than trusted: read what guest memory will actually give us,
// then let the decoder walk to the program's own terminator. A truncated tail is written as what it
// is (the walk stops), never padded, so an inspect of the result cannot silently disassemble bytes
// that were never proven readable. CONFIDENCE: HIGH.
inline void maybe_dump_traced_compute_raw(const prosper::gpu::ComputeItem& item, bool trace) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read-only diagnostic switch, never set while running
    const char* path = std::getenv("PROSPER_COMPUTELOG_RAW");
    if (!trace || !path || !*path || !item.code_addr) return;
    static std::mutex mutex;
    static std::unordered_set<uint64_t> dumped;
    std::lock_guard lock(mutex);
    if (dumped.contains(item.code_addr)) return;

    // Probe downward so an unmapped tail costs a smaller window rather than the whole dump.
    size_t readable_bytes = 0;
    for (size_t candidate = size_t{256} * 1024; candidate >= 256u; candidate /= 2u) {
        if (prosper::gpu::guest_readable(item.code_addr, static_cast<uint32_t>(candidate))) {
            readable_bytes = candidate;
            break;
        }
    }
    if (!readable_bytes) {
        std::fprintf(stderr, "[compute]   traced raw program=0x%llx result=unreadable\n",
                     static_cast<unsigned long long>(item.code_addr));
        dumped.insert(item.code_addr);
        return;
    }

    const uint32_t* code = reinterpret_cast<const uint32_t*>(uintptr_t(item.code_addr));
    std::vector<prosper::gpu::Rdna2Inst> instructions;
    const size_t consumed =
        prosper::gpu::rdna2_walk(code, readable_bytes / sizeof(uint32_t), instructions);
    const size_t bytes = consumed * sizeof(uint32_t);
    bool ok = false;
    if (bytes) {
        FILE* file = std::fopen(path, "wb");
        ok = file && std::fwrite(code, 1, bytes, file) == bytes;
        if (file && std::fclose(file) != 0) ok = false;
    }
    if (ok) dumped.insert(item.code_addr);
    std::fprintf(stderr,
                 "[compute]   traced raw program=0x%llx dwords=%zu instructions=%zu window=%zu "
                 "path=%s result=%s\n",
                 static_cast<unsigned long long>(item.code_addr), consumed, instructions.size(),
                 readable_bytes, path, ok ? "written" : "failed");
}

}   // namespace prosper::frontend
