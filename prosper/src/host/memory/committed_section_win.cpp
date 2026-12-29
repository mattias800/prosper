#include "host/memory/committed_section.hpp"

#include "host/memory/deferred_guest_result.hpp"
#include "host/memory/guest_page_probe.hpp"
#include "host/platform/hidden_pages.hpp"

#include <windows.h>

#include <algorithm>

namespace prosper::host {
namespace {

bool committed_now(uint64_t address, uint64_t end, uint64_t view_base) {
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
        const uint64_t begin = reinterpret_cast<uintptr_t>(info.BaseAddress);
        if (!info.RegionSize || begin > address || begin > UINT64_MAX - info.RegionSize ||
            begin + info.RegionSize <= address)
            return false;
        const uint64_t stop = std::min(end, begin + info.RegionSize);
        // Closed over a compute result that waits for its first reader: a load opens it.
        const bool kept = access == PAGE_NOACCESS &&
                          hidden_guest_range_allows(address, stop - address, /*write=*/false);
        if (!kept && access != PAGE_READONLY && access != PAGE_READWRITE &&
            access != PAGE_EXECUTE_READ && access != PAGE_EXECUTE_READWRITE)
            return false;
        address = stop;
    }
    return true;
}

bool readable_now(uint64_t at, uint64_t& begin, uint64_t& end) {
    MEMORY_BASIC_INFORMATION info{};
    constexpr DWORD readable = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ |
                               PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    if (!VirtualQuery(reinterpret_cast<const void*>(static_cast<uintptr_t>(at)), &info,
                      sizeof(info)) ||
        info.State != MEM_COMMIT || info.Type != MEM_MAPPED || (info.Protect & PAGE_GUARD))
        return false;
    begin = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(info.BaseAddress));
    if (!info.RegionSize || begin > UINT64_MAX - info.RegionSize) return false;
    end = begin + info.RegionSize;
    // Pages closed over a compute result are readable: the first load opens them.
    return begin <= at && at < end &&
           ((info.Protect & readable) ||
            hidden_guest_range_allows(begin, info.RegionSize, /*write=*/false));
}

}   // namespace

bool committed_section_range(uint64_t address, uint64_t bytes, uint64_t view_base) {
    if (address < 0x1000 || !bytes || address > UINT64_MAX - bytes || !view_base) return false;
    return settled_permission([&] { return committed_now(address, address + bytes, view_base); });
}

bool readable_section_region(uint64_t at, uint64_t& begin, uint64_t& end) {
    return settled_permission([&] { return readable_now(at, begin, end); });
}

bool region_allows(unsigned long state, unsigned long protection, bool write) {
    constexpr DWORD writable =
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    constexpr DWORD readable = writable | PAGE_READONLY | PAGE_EXECUTE_READ;
    return state == MEM_COMMIT && !(protection & (PAGE_NOACCESS | PAGE_GUARD)) &&
           (protection & (write ? writable : readable));
}

bool skip_kept_run(unsigned long protection, uint64_t& at, uint64_t end, bool write) {
    MEMORY_BASIC_INFORMATION info{};
    if (!(protection & PAGE_NOACCESS) ||
        !VirtualQuery(reinterpret_cast<const void*>(static_cast<uintptr_t>(at)), &info,
                      sizeof info))
        return false;
    const uint64_t stop =
        std::min(end, reinterpret_cast<uintptr_t>(info.BaseAddress) + info.RegionSize);
    if (at >= stop || !hidden_guest_range_allows(at, stop - at, write)) return false;
    at = stop;
    return true;
}

void back_guest_results_with(void* section, uint64_t physical, uint64_t bytes) {
    if (void* const all = map_section_out_of_the_way(section, bytes))
        deferred_guest_results_set_backing(
            static_cast<BackingHandle>(reinterpret_cast<uintptr_t>(all) - physical),
            physical + bytes, physical);
}

}   // namespace prosper::host
