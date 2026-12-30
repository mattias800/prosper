#include "gpu/execute/indirect_draw.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>

#include "diagnostics/env_cache.hpp"
#include "diagnostics/perf/perf_ledger.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/pm4/pm4_registers.hpp"

namespace prosper::gpu {
namespace {

struct Arguments {
    uint32_t count = 0;   // indices or vertices
    uint32_t instances = 0;
    uint32_t start_index = 0;
    uint32_t base_vertex = 0;
    uint32_t start_instance = 0;
};

// The two forms differ at the far end of the pointer: five dwords with a start index, or four without.
// Reading five for the short form would take the next draw's vertex count for a start instance.
bool read_arguments(const GpuState::Draw& draw, Arguments& out) {
    std::array<uint32_t, 5> words{};
    const uint32_t bytes = (draw.indexed ? 5u : 4u) * sizeof(uint32_t);
    if (!draw.indirect_args_addr || (draw.indirect_args_addr & 3u) ||
        !guest_readable(draw.indirect_args_addr, bytes))
        return false;
    std::memcpy(words.data(), reinterpret_cast<const void*>(draw.indirect_args_addr), bytes);
    out.count = words[0];
    out.instances = words[1];
    if (draw.indexed) {
        out.start_index = words[2];
        out.base_vertex = words[3];
        out.start_instance = words[4];
    } else {
        out.base_vertex = words[2];
        out.start_instance = words[3];
    }
    return true;
}

void log_draw(const char* what, const GpuState& state, const GpuState::Draw& draw,
              const Arguments& args) {
    const auto low = state.sh.find(agc::Pm4::SPI_SHADER_PGM_LO_ES);
    const uint64_t program = low == state.sh.end() ? 0 : uint64_t{low->second} << 8u;
    std::fprintf(
        stderr,
        "[agc-indirect] %s indexed=%d args=0x%llx count=%u instances=%u first_index=%u "
        "base_vertex=%d first_instance=%u registers=%x/%x/%x index_base=0x%llx es=..%llx\n",
        what, draw.indexed ? 1 : 0, static_cast<unsigned long long>(draw.indirect_args_addr),
        args.count, args.instances, args.start_index, static_cast<int32_t>(args.base_vertex),
        args.start_instance, draw.indirect_registers.base_vertex,
        draw.indirect_registers.start_index, draw.indirect_registers.start_instance,
        static_cast<unsigned long long>(draw.index_base), static_cast<unsigned long long>(program));
}

// What the culling passes of the guest left to draw, as a total per second: the lines of single draws
// end after the first few hundred, long before a scene that comes later.
void count_draw(const Arguments& args) {
    using Clock = std::chrono::steady_clock;
    static std::mutex mutex;
    static uint64_t draws = 0, empty = 0, elements = 0;
    static const Clock::time_point start = Clock::now();
    static Clock::time_point printed = start;
    const std::scoped_lock lock(mutex);
    const uint64_t drawn = uint64_t{args.count} * args.instances;
    ++draws;
    empty += drawn == 0;
    elements += drawn;
    const auto now = Clock::now();
    if (now - printed < std::chrono::seconds(1)) return;
    std::fprintf(stderr, "[agc-indirect] t=%.1fs draws=%llu empty=%llu elements=%llu\n",
                 std::chrono::duration<double>(now - start).count(),
                 static_cast<unsigned long long>(draws), static_cast<unsigned long long>(empty),
                 static_cast<unsigned long long>(elements));
    printed = now;
    draws = empty = elements = 0;
}

// The registers of one draw, with the start values where the shader looks for them.
std::shared_ptr<const GpuState> state_with_start_values(const GpuState& state,
                                                        const IndirectDrawRegisters& registers,
                                                        const Arguments& args,
                                                        uint32_t draw_number) {
    auto own = std::make_shared<GpuState>();
    own->cx = state.cx;
    own->sh = state.sh;
    own->uc = state.uc;
    own->index_type = state.index_type;
    own->index_type_announced = state.index_type_announced;
    own->num_instances = state.num_instances;
    own->command_order = state.command_order;
    own->sh_prov = state.sh_prov;
    own->sh_prov_src = state.sh_prov_src;
    if (registers.base_vertex) own->sh.set(registers.base_vertex, args.base_vertex);
    if (registers.start_index) own->sh.set(registers.start_index, args.start_index);
    if (registers.start_instance) own->sh.set(registers.start_instance, args.start_instance);
    if (registers.draw_number) own->sh.set(registers.draw_number, draw_number);
    return own;
}

}   // namespace

bool past_end_of_indirect_series(const GpuState::Draw& draw) {
    if (draw.series_count_addr == 0) return false;
    if (!guest_readable(draw.series_count_addr, sizeof(uint32_t))) {
        static std::atomic<int> warned{0};
        if (warned.fetch_add(1) < 24)
            std::fprintf(stderr, "[agc] multi draw skipped: unreadable count at 0x%llx\n",
                         static_cast<unsigned long long>(draw.series_count_addr));
        if (draw.series_index == 0)
            prosper::diagnostics::perf::drop_draw(
                prosper::diagnostics::perf::DropReason::IndirectDrawArguments);
        return true;
    }
    uint32_t count = 0;
    std::memcpy(&count, reinterpret_cast<const void*>(draw.series_count_addr), sizeof(count));
    return draw.series_index >= count;
}

IndirectDrawResult resolve_indirect_draw_arguments(const GpuState& draw_state,
                                                   const GpuState::Draw& source,
                                                   GpuState::Draw& resolved) {
    resolved = source;
    if (!source.indirect) return IndirectDrawResult::Ready;
    static std::atomic<int> warned{0};
    constexpr int kWarnings = 24;
    if (past_end_of_indirect_series(source)) return IndirectDrawResult::Nothing;
    Arguments args;
    if (!read_arguments(source, args)) {
        if (warned.fetch_add(1) < kWarnings)
            std::fprintf(stderr, "[agc] indirect draw skipped: unreadable arguments at 0x%llx\n",
                         static_cast<unsigned long long>(source.indirect_args_addr));
        return IndirectDrawResult::Invalid;
    }
    // NOLINTNEXTLINE(concurrency-mt-unsafe): nobody edits the environment concurrently
    if (PROSPER_ENV_ON("PROSPER_INDIRECTLOG")) count_draw(args);
    if (!args.count || !args.instances) return IndirectDrawResult::Nothing;
    constexpr uint32_t kMaxIndirectCount = 1u << 20;
    const uint64_t element_bytes = index_elem_bytes(draw_state.index_type);
    const bool no_index =
        source.indexed && (!source.index_base || !element_bytes ||
                           args.start_index > (UINT64_MAX - source.index_base) / element_bytes);
    if (args.count > kMaxIndirectCount || args.instances > kMaxIndirectCount || no_index) {
        if (warned.fetch_add(1) < kWarnings) log_draw("draw skipped:", draw_state, source, args);
        return IndirectDrawResult::Invalid;
    }
    resolved.index_count = args.count;
    resolved.instance_count = args.instances;
    if (source.indexed) {
        resolved.index_offset = args.start_index;
        resolved.index_addr =
            source.index_base + static_cast<uint64_t>(args.start_index) * element_bytes;
        resolved.from_offset = true;
    }
    // The start vertex goes to its register and nowhere else (IndirectDrawRegisters), so nothing is
    // added to the vertex numbers. CONFIDENCE: LOW that GE_INDX_OFFSET, which an indirect draw has
    // never been seen to use, is left out as well.
    resolved.indirect_vertex_offset = 0;
    resolved.has_vertex_offset_override = true;
    const IndirectDrawRegisters& registers = source.indirect_registers;
    if (registers.any()) {
        resolved.state = state_with_start_values(draw_state, registers, args, source.series_index);
        // The program adds the start vertex to its vertex number, so its buffers reach that far.
        if (registers.base_vertex) resolved.delivered_base_vertex = args.base_vertex;
    }
    resolved.indirect = false;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): nobody edits the environment concurrently
    if (PROSPER_ENV_ON("PROSPER_INDIRECTLOG")) {
        // Most draws start at zero; the ones that do not are the ones worth a line of their own.
        static std::array<std::atomic<int>, 2> logged{};
        const size_t starts = (args.base_vertex | args.start_instance) != 0 ? 1 : 0;
        if (logged[starts].fetch_add(1) < 256) log_draw("draw", draw_state, source, args);
    }
    return IndirectDrawResult::Ready;
}

}   // namespace prosper::gpu
