#include "host/memory/committed_section.hpp"

#include "host/memory/deferred_guest_result.hpp"
#include "host/platform/hidden_pages.hpp"

#include <windows.h>

#include <algorithm>

namespace prosper::host {

bool committed_section_range(uint64_t address, uint64_t bytes, uint64_t view_base) {
    if (address < 0x1000 || !bytes || address > UINT64_MAX - bytes || !view_base) return false;
    const uint64_t end = address + bytes;
    while (address < end) {
        MEMORY_BASIC_INFORMATION info{};
        if (VirtualQuery(reinterpret_cast<const void*>(static_cast<uintptr_t>(address)), &info,
                         sizeof(info)) != sizeof(info) ||
            info.State != MEM_COMMIT || info.Type != MEM_MAPPED ||
            reinterpret_cast<uintptr_t>(info.AllocationBase) != view_base ||
            (info.Protect & PAGE_GUARD) ||
            (info.AllocationProtect & (PAGE_WRITECOPY | PAGE_EXECUTE_WRITECOPY)))
            return false;
        // VirtualQuery keeps reporting MEM_MAPPED after COW becomes private. Both current and
        // original COW refuse, but this is not a history detector: HLE producers never install COW.
        const DWORD access = info.Protect & 0xffu;
        // Closed over a compute result that waits for its first reader: a load opens it.
        const bool kept =
            access == PAGE_NOACCESS && hidden_guest_range_allows(address, 1, /*write=*/false);
        if (!kept && access != PAGE_READONLY && access != PAGE_READWRITE &&
            access != PAGE_EXECUTE_READ && access != PAGE_EXECUTE_READWRITE)
            return false;
        const uint64_t begin = reinterpret_cast<uintptr_t>(info.BaseAddress);
        if (!info.RegionSize || begin > address || begin > UINT64_MAX - info.RegionSize ||
            begin + info.RegionSize <= address)
            return false;
        address = std::min(end, begin + info.RegionSize);
    }
    return true;
}

bool readable_section_region(uint64_t at, uint64_t& begin, uint64_t& end) {
    MEMORY_BASIC_INFORMATION info{};
    constexpr DWORD readable = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ |
                               PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    if (!VirtualQuery(reinterpret_cast<const void*>(static_cast<uintptr_t>(at)), &info,
                      sizeof(info)) ||
        info.State != MEM_COMMIT || info.Type != MEM_MAPPED || (info.Protect & PAGE_GUARD))
        return false;
    // A page closed over a compute result is readable: the first load opens it.
    if (!(info.Protect & readable) && !hidden_guest_range_allows(at, 1, /*write=*/false))
        return false;
    begin = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(info.BaseAddress));
    if (!info.RegionSize || begin > UINT64_MAX - info.RegionSize) return false;
    end = begin + info.RegionSize;
    return begin <= at && at < end;
}

void back_guest_results_with(void* section, uint64_t physical, uint64_t bytes) {
    if (void* const all = map_section_out_of_the_way(section, bytes))
        deferred_guest_results_set_backing(
            static_cast<BackingHandle>(reinterpret_cast<uintptr_t>(all) - physical),
            physical + bytes);
}

}   // namespace prosper::host
