#include "gpu/execute/shader_source_window.hpp"
#include "gpu/memory/guest_readable.hpp"

#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "host/memory/guest_memory_copy.hpp"
#include "host/memory/guest_memory_map.hpp"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <string>

extern "C" const void* prosper_agc_shader_header_for_code(uint64_t code_addr);

namespace prosper::gpu {

size_t shader_source_dwords(uint64_t address, size_t maximum_dwords,
                            const AgcShaderHeader* registered_header) {
    if (address < 0x1000u || (address & 3u) || !maximum_dwords ||
        maximum_dwords > UINT32_MAX / sizeof(uint32_t) ||
        address > UINT64_MAX - maximum_dwords * sizeof(uint32_t))
        return 0;
    if (registered_header) {
        // Asked at every draw, so not with a system call: the same check the code below reads after.
        AgcShaderHeader header{};
        if (!guest_readable(uint64_t(uintptr_t(registered_header)), sizeof(header))) return 0;
        std::memcpy(&header, registered_header, sizeof(header));
        if (uint64_t(uintptr_t(header.code)) != address || header.shader_size < sizeof(uint32_t) ||
            address > UINT64_MAX - header.shader_size ||
            !guest_readable(address, header.shader_size))
            return 0;
        return std::min(maximum_dwords, size_t(header.shader_size / sizeof(uint32_t)));
    }
    const auto readable = [&](size_t words) {
        return guest_readable(address, static_cast<uint32_t>(words * sizeof(uint32_t)));
    };
    if (readable(maximum_dwords)) return maximum_dwords;
    // Mostly the mapping simply ends there. Asking about each half instead costs a system call a page.
    host::GuestReadableRange mapping{};
    if (host::guest_readable_mapping_containing(address, address + sizeof(uint32_t), mapping) &&
        mapping.end - address < maximum_dwords * sizeof(uint32_t) &&
        !guest_readable(mapping.end, 1))
        return static_cast<size_t>((mapping.end - address) / sizeof(uint32_t));
    // Readability of [address,address+n) is monotonic in n. Search complete dwords, not END
    // instructions or a first-word heuristic; every later decoder receives this exact bound.
    size_t lower = 0, upper = maximum_dwords;
    while (upper - lower > 1) {
        const size_t middle = lower + (upper - lower) / 2;
        if (readable(middle))
            lower = middle;
        else
            upper = middle;
    }
    return lower;
}

size_t native_shader_source_dwords(uint64_t address, size_t maximum_dwords) {
    if (!address || !maximum_dwords) return 0;
    const auto* header =
        static_cast<const AgcShaderHeader*>(prosper_agc_shader_header_for_code(address));
    return shader_source_dwords(address, maximum_dwords, header);
}

namespace {
std::string describe_header(uint64_t address, const AgcShaderHeader* registered) {
    AgcShaderHeader header{};
    const auto at = uint64_t(uintptr_t(registered));
    if (!registered) return "none";
    char text[192];
    if (!host::guest_read_exact(at, &header, sizeof(header))) {
        std::snprintf(text, sizeof text, "0x%" PRIx64 "(unreadable)", at);
        return text;
    }
    const bool readable = header.shader_size && guest_readable(address, header.shader_size);
    std::snprintf(text, sizeof text,
                  "0x%" PRIx64 "(magic=0x%x code=0x%" PRIx64 " size=%u type=%u range-readable=%d)",
                  at, header.file_header, uint64_t(uintptr_t(header.code)), header.shader_size,
                  unsigned(header.type), readable ? 1 : 0);
    return text;
}

bool complete_instruction_prefix(const uint32_t* code, size_t dwords) {
    if (!code || !dwords) return false;
    for (size_t pc = 0; pc < dwords;) {
        // The existing decoder knows mandatory literals, DPP/SDWA and NSA widths. Give it
        // local storage large enough to report the encoded width without reading past guest VA.
        std::array<uint32_t, 5> scratch{};
        std::copy_n(code + pc, std::min(scratch.size(), dwords - pc), scratch.begin());
        const auto instruction = rdna2_decode_one(scratch.data(), scratch.size());
        if (!instruction.len_dwords || instruction.len_dwords > dwords - pc) return false;
        if (instruction.is_end || instruction.fmt == Rdna2Format::Unknown) return true;
        pc += instruction.len_dwords;
    }
    return true;
}
}   // namespace

void report_unavailable_shader_source(const char* stage, uint64_t address,
                                      const AgcShaderHeader* registered_header, const char* draw) {
    static std::mutex mutex;
    static std::set<uint64_t> reported;
    {
        const std::scoped_lock lock(mutex);
        if (reported.size() >= 64 || !reported.insert(address).second) return;
    }
    std::fprintf(stderr,
                 "[shader-source] %s 0x%" PRIx64
                 " has no usable code window; its draws are dropped. header=%s "
                 "code-readable=%d draw: %s\n",
                 stage, address, describe_header(address, registered_header).c_str(),
                 guest_readable(address, sizeof(uint32_t)) ? 1 : 0, draw);
}

size_t shader_source_code_span(const uint32_t* code, size_t dwords) {
    return complete_instruction_prefix(code, dwords) ? rdna2_recompile_code_span(code, dwords) : 0;
}

std::vector<uint32_t> shader_source_snapshot(const uint32_t* code, size_t dwords) {
    if (!code || !dwords) return {};
    std::vector<uint32_t> snapshot(code, code + dwords);
    if (!complete_instruction_prefix(snapshot.data(), snapshot.size())) snapshot.clear();
    return snapshot;
}
}   // namespace prosper::gpu
