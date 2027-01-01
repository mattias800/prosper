#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace prosper::host {

// Guest direct memory as the GPU driver can import it. The driver then reads and writes the guest's
// own pages. On Linux that is a dma-buf over the pages of the backing file, made with udmabuf; on
// Windows the address of a view of the section, whose pages the driver locks in memory.
//
// An export holds its pages for as long as it is open, so those pages must stay the file's pages.
// zero_direct_memory is therefore the one way to hand physical memory to a new tenant: it clears
// exported pages in place and gives the others back to the system.

constexpr uint64_t kDirectMemoryExportStep = 64ull << 20;

// `direct_memory_runs()` answers the same while this stands still. Read it before them.
uint64_t direct_memory_mapping_serial();
// Physical address of [addr, addr+bytes) when all of it is direct memory in one physical run.
bool guest_range_in_direct_memory(uint64_t addr, uint64_t bytes, uint64_t& phys);

// Every guest view of direct memory, ordered by address; neighbours that are one physical run are one
// entry. Empty when the views are not all known.
struct DirectMemoryRun {
    uint64_t addr = 0, bytes = 0, phys = 0;
    bool operator==(const DirectMemoryRun&) const = default;
};
std::vector<DirectMemoryRun> direct_memory_runs();
// The runs that make up [addr, addr+bytes), in order, written to `out`; returns how many. None when
// part of it is not direct memory, or when `out` is too short.
size_t guest_direct_memory_pieces(uint64_t addr, uint64_t bytes, std::span<DirectMemoryRun> out);

enum class DirectMemoryExportKind : uint8_t { None, DmaBuf, Address };
// What this machine lets the process export direct memory as; says why not on the first call.
DirectMemoryExportKind direct_memory_export_kind();
inline bool direct_memory_export_available() {
    return direct_memory_export_kind() != DirectMemoryExportKind::None;
}

struct DirectMemoryExport {
    int fd = -1;   // DmaBuf: a new file descriptor
    void* address = nullptr;   // Address: a view that stays mapped as long as the backing
    explicit operator bool() const { return fd >= 0 || address; }
};
// Physical [phys, phys+bytes), or an empty export. Both must be multiples of kDirectMemoryExportStep,
// except that the range may begin and end where the backing does (page-aligned).
DirectMemoryExport export_direct_memory(uint64_t phys, uint64_t bytes);
// prosper's own view of physical [phys, phys+bytes), whose pages are never hidden or protected. Null
// where there is none. On Windows a page that was hidden and shown again costs a page fault the next
// time it is touched, about half a microsecond, and this view does not: 0.03 ms instead of 0.9 ms for
// one word in every 512 bytes of 7 MiB.
const uint8_t* direct_memory_view(uint64_t phys, uint64_t bytes);
// For an export no driver took over.
void close_direct_memory_export(const DirectMemoryExport& exported);

// Physical [phys, phys+bytes) of the backing file `fd` reads zero from now on.
void zero_direct_memory(int fd, uint64_t phys, uint64_t bytes);

}   // namespace prosper::host
