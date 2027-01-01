#pragma once
// Reads and writes guest memory by address, through the guest memory table (gpu/memory/guest_memory_table.hpp).
#include <cstdint>
#include <optional>

namespace prosper::gpu {
struct SpirvCompute;
struct RegState;
struct ShaderResourceTable;
enum class GuestTableNote : uint32_t;
}   // namespace prosper::gpu

namespace prosper::gpu::ir {
struct GuestAddress {
    uint32_t lo, hi;
    GuestAddress plus(SpirvCompute& b, uint32_t low, uint32_t high) const;
};

// Notes that an access of `components` dwords from scratch dword `first` on lies outside what a lane has,
// where `when` holds.
void note_beyond_scratch(SpirvCompute& b, const ShaderResourceTable* rt, const RegState& rs,
                         uint32_t when, uint32_t first, uint32_t components, uint32_t pc);

struct GuestTableReader {
    SpirvCompute& b;
    uint32_t directory, memory;   // bindings
    // A draw has neither: a store would cost it the early depth test.
    std::optional<uint32_t> misses, written;

    // Empty when the module was not offered the table.
    static std::optional<GuestTableReader> of(SpirvCompute& b,
                                              const ShaderResourceTable& resources);

    // Where the dword at `at` is. The rest of its 16 KiB page follows it.
    struct Place {
        uint32_t present, element, index;
    };
    Place find(GuestAddress at) const;
    // Zero when not present. `coherent`: it must see what other workgroups stored.
    uint32_t load(const Place& place, uint32_t dword, bool coherent = false) const;
    // For the lanes in `when` that run. Tells the host which memory changed.
    // Both need `written`.
    void store(const RegState& rs, const Place& place, uint32_t when, uint32_t value,
               bool coherent) const;
    // A 32-bit atomic, as `store`. What memory held, or zero where nothing happened.
    uint32_t atomic(const RegState& rs, const Place& place, uint32_t when, uint32_t op,
                    uint32_t value, uint32_t compare) const;
    uint32_t mark_written(const RegState& rs, const Place& place, uint32_t when) const;
    // Tells the host, for the lanes in `when` that run.
    void note(const RegState& rs, uint32_t when, GuestTableNote what, GuestAddress at,
              uint32_t pc) const;
};
}   // namespace prosper::gpu::ir
