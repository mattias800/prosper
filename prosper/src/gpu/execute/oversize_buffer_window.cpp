#include "gpu/execute/oversize_buffer_window.hpp"

#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/resources/descriptor_decline.hpp"
#include "host/memory/direct_memory_export.hpp"

#include <algorithm>
#include <cstdio>
#include <format>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>

// Implemented by the HLE memory tracker (hle/memory/renderer_tracked_mapping.hpp). Declared here rather
// than included so the gpu layer does not gain an include edge into hle/.
extern "C" uint64_t prosper_renderer_guest_mapped_readable_prefix(uint64_t addr, uint64_t bytes);
extern "C" uint64_t prosper_renderer_next_committed_guest_byte(uint64_t addr, uint64_t end);
extern "C" uint64_t prosper_renderer_tracked_mapping_generation();

namespace prosper::gpu {

namespace {

uint64_t round_to_records(uint64_t run, uint64_t stride) {
    if (!stride) stride = 1;
    const uint64_t clamped = run - run % stride;
    return clamped < stride ? 0 : clamped;
}

}   // namespace

uint64_t buffer_descriptor_window_bytes(const uint32_t v[4]) {
    const uint64_t stride = (v[1] >> 16) & 0x3FFFu;
    const uint64_t records = v[2];
    return stride ? records * stride : records;
}

bool oversized_window_mapped_run(uint64_t base, uint64_t window_bytes, BufferWindowCaps caps,
                                 const MappedMemoryProbe& probe, uint64_t& run_bytes) {
    if (window_bytes <= caps.window) return false;
    if (!base || base > UINT64_MAX - window_bytes) return false;
    if (!probe.readable_prefix || !probe.next_mapped) return false;

    const uint64_t prefix = probe.readable_prefix(base, window_bytes);
    if (!prefix || prefix > caps.run || prefix > window_bytes) return false;

    // Nothing else in the window may be mapped: an island past the leading run is memory the shader
    // could legitimately read, and clamping would turn it into silent zeros.
    const uint64_t end = base + window_bytes;
    if (prefix < window_bytes && probe.next_mapped(base + prefix, end) < end) return false;

    run_bytes = prefix;
    return true;
}

bool clamp_oversized_buffer_window(uint64_t base, uint64_t window_bytes, uint64_t stride,
                                   BufferWindowCaps caps, const MappedMemoryProbe& probe,
                                   uint64_t& clamped_bytes) {
    uint64_t run = 0;
    if (!oversized_window_mapped_run(base, window_bytes, caps, probe, run)) return false;
    const uint64_t clamped = round_to_records(run, stride);
    if (!clamped) return false;
    clamped_bytes = clamped;
    return true;
}

namespace {

using RunFinder = std::function<bool(uint64_t base, uint64_t window_bytes, uint64_t& run_bytes)>;

// One place turns a raw V# into the window the proof scans and the NUM_RECORDS it publishes, for both
// the injected-probe and the live path.
bool clamp_descriptor_with(const uint32_t v[4], const RunFinder& find_run,
                           uint32_t& clamped_records) {
    const DecodedBufferDescriptor d = decode_buffer_descriptor(v);
    uint64_t run = 0;
    if (!find_run(d.base, buffer_descriptor_window_bytes(v), run)) return false;
    const uint64_t clamped = round_to_records(run, d.stride);
    if (!clamped) return false;
    clamped_records = static_cast<uint32_t>(clamped / (d.stride ? d.stride : 1u));
    return true;
}

}   // namespace

bool clamp_oversized_buffer_descriptor(const uint32_t v[4], BufferWindowCaps caps,
                                       const MappedMemoryProbe& probe, uint32_t& clamped_records) {
    return clamp_descriptor_with(
        v,
        [&](uint64_t base, uint64_t window, uint64_t& run) {
            return oversized_window_mapped_run(base, window, caps, probe, run);
        },
        clamped_records);
}

namespace {

struct CachedRun {
    uint64_t generation = 0;
    bool ok = false;
    uint64_t run = 0;
};

MappedMemoryProbe live_probe() {
    MappedMemoryProbe probe;
    probe.readable_prefix = [](uint64_t addr, uint64_t bytes) {
        return prosper_renderer_guest_mapped_readable_prefix(addr, bytes);
    };
    probe.next_mapped = [](uint64_t addr, uint64_t end) {
        return prosper_renderer_next_committed_guest_byte(addr, end);
    };
    return probe;
}

// Says once per window what is mapped in one that was refused: how much, in how many runs, and how much
// of it is direct memory, which is what the GPU can bind in place.
void log_refused_window(uint64_t base, uint64_t window_bytes, const MappedMemoryProbe& probe) {
    static std::mutex mutex;
    static std::set<std::pair<uint64_t, uint64_t>> logged;
    {
        std::scoped_lock const lock(mutex);
        if (logged.size() >= 16 || !logged.emplace(base, window_bytes).second) return;
    }
    constexpr uint64_t kPage = 0x4000;   // the guest's
    constexpr size_t kMostRunsShown = 6;
    uint64_t mapped = 0, direct = 0;
    uint64_t hidden = 0, first_hidden = 0;   // mapped, and the CPU cannot read it
    size_t runs = 0;
    std::string shown;
    const uint64_t end = base + window_bytes;
    for (uint64_t at = base; (at = probe.next_mapped(at, end)) < end;) {
        const uint64_t run = probe.readable_prefix(at, end - at);
        if (!run) {
            if (!hidden) first_hidden = at - base;
            hidden += kPage;
            at += kPage;
            continue;
        }
        uint64_t in_direct = 0, phys = 0;
        for (uint64_t step = at; step < at + run; step += kPage) {
            const uint64_t bytes = std::min(kPage, at + run - step);
            if (host::guest_range_in_direct_memory(step, bytes, phys)) in_direct += bytes;
        }
        if (runs++ < kMostRunsShown)
            shown += std::format(" +0x{:x}:0x{:x}{}", at - base, run,
                                 in_direct == run ? ""
                                 : in_direct      ? "(part direct)"
                                                  : "(not direct)");
        mapped += run;
        direct += in_direct;
        at += run;
    }
    std::fprintf(stderr,
                 "[oversize-window] refused 0x%llx, %llu MiB declared: %zu mapped runs, %llu MiB, "
                 "%llu MiB of "
                 "it direct memory;%s%s; mapped but not readable %llu KiB, first at +0x%llx\n",
                 static_cast<unsigned long long>(base),
                 static_cast<unsigned long long>(window_bytes >> 20), runs,
                 static_cast<unsigned long long>(mapped >> 20),
                 static_cast<unsigned long long>(direct >> 20), shown.c_str(),
                 runs > kMostRunsShown ? " ..." : "", static_cast<unsigned long long>(hidden >> 10),
                 static_cast<unsigned long long>(first_hidden));
}

bool live_mapped_run(uint64_t base, uint64_t window_bytes, BufferWindowCaps caps,
                     uint64_t& run_bytes) {
    if (window_bytes <= caps.window) return false;
    static std::mutex mutex;
    static std::map<std::pair<uint64_t, uint64_t>, CachedRun> cache;
    const uint64_t generation = prosper_renderer_tracked_mapping_generation();
    const auto key = std::make_pair(base, window_bytes);
    {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = cache.find(key);
        if (found != cache.end() && found->second.generation == generation) {
            run_bytes = found->second.run;
            return found->second.ok && run_bytes <= caps.run;
        }
    }
    uint64_t run = 0;
    // Cached for every kind of access, so with the smallest window and largest run any of them may have.
    const bool ok = oversized_window_mapped_run(base, window_bytes, {0, kLargestRawBufferBytes},
                                                live_probe(), run);
    if (!ok) log_refused_window(base, window_bytes, live_probe());
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (cache.size() > 256)
            cache.clear();   // bounded: a handful of distinct windows is typical
        cache[key] = {generation, ok, run};
    }
    if (ok) run_bytes = run;
    return ok && run <= caps.run;
}

size_t
resolve_marked(std::vector<SrtUse>& uses, size_t first, uint64_t program,
               const AccessTest& raw_access,
               const std::function<bool(const uint32_t*, BufferWindowCaps, uint32_t&)>& clamp) {
    size_t clamped_count = 0;
    size_t write = first;
    for (size_t read = first; read < uses.size(); ++read) {
        SrtUse& use = uses[read];
        if (use.oversize_window) {
            uint32_t records = 0;
            use.large_window = raw_access && raw_access(use);
            const BufferWindowCaps caps{kPlainBufferBytes, use.large_window ? kLargestRawBufferBytes
                                                                            : kPlainBufferBytes};
            if (!clamp(use.v4.data(), caps, records)) {   // refused: dropped, as before the mark
                note_descriptor_decline(program, use.use_pc, use.v4, "buffer-larger-than-256MiB");
                continue;
            }
            use.v4[2] = records;
            use.oversize_window = false;
            ++clamped_count;
        }
        if (write != read) uses[write] = use;
        ++write;
    }
    uses.resize(write);
    return clamped_count;
}

}   // namespace

bool clamp_oversized_buffer_window_live(uint64_t base, uint64_t window_bytes, uint64_t stride,
                                        BufferWindowCaps caps, uint64_t& clamped_bytes) {
    uint64_t run = 0;
    if (!live_mapped_run(base, window_bytes, caps, run)) return false;
    const uint64_t clamped = round_to_records(run, stride);
    if (!clamped) return false;
    clamped_bytes = clamped;
    return true;
}

bool raw_buffer_access(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::MUBUF &&
           ((in.opcode >= 0x08 && in.opcode <= 0x0f) || (in.opcode >= 0x18 && in.opcode <= 0x1f) ||
            (in.opcode >= 0x30 && in.opcode <= 0x60));
}

size_t resolve_oversized_buffer_windows(std::vector<SrtUse>& uses, size_t first, uint64_t program,
                                        const AccessTest& raw_access) {
    return resolve_marked(uses, first, program, raw_access,
                          [](const uint32_t* v, BufferWindowCaps caps, uint32_t& records) {
                              return clamp_descriptor_with(
                                  v,
                                  [caps](uint64_t base, uint64_t window, uint64_t& run) {
                                      return live_mapped_run(base, window, caps, run);
                                  },
                                  records);
                          });
}

size_t resolve_oversized_buffer_windows(std::vector<SrtUse>& uses, size_t first, uint64_t program,
                                        const AccessTest& raw_access,
                                        const MappedMemoryProbe& probe) {
    return resolve_marked(uses, first, program, raw_access,
                          [&probe](const uint32_t* v, BufferWindowCaps caps, uint32_t& records) {
                              return clamp_oversized_buffer_descriptor(v, caps, probe, records);
                          });
}

}   // namespace prosper::gpu
