// mapping_class_win.cpp -- Windows backend of mapping_class.hpp. Compiled only on Windows (the build
// selects the backend by file; see the filter next to PROSPER_SRC in CMakeLists.txt).
#include "host/platform/mapping_class.hpp"

#include <windows.h>

namespace prosper::host {
namespace {

// WIN32_MEMORY_REGION_INFORMATION, spelled out because the headers hide it below NTDDI_WIN10_RS1 and this
// build targets an older level. The function is resolved at run time for the same reason.
struct MemoryRegion {
    void* allocation_base;
    ULONG allocation_protect;
    ULONG flags;
    SIZE_T region_size;
    SIZE_T commit_size;
};
constexpr ULONG kRegionPrivate = 1U << 0;
constexpr ULONG kRegionMappedDataFile = 1U << 1;
constexpr ULONG kRegionMappedPageFile = 1U << 3;
constexpr ULONG kRegionMappedPhysical = 1U << 4;
constexpr int kMemoryRegionInfo = 0;

using QueryRegionFn = BOOL(WINAPI*)(HANDLE, const void*, int, void*, SIZE_T, SIZE_T*);

QueryRegionFn query_region() {
    static const QueryRegionFn fn = [] {
        HMODULE module = GetModuleHandleW(L"kernelbase.dll");
        return module ? reinterpret_cast<QueryRegionFn>(reinterpret_cast<void*>(
                            GetProcAddress(module, "QueryVirtualMemoryInformation")))
                      : nullptr;
    }();
    return fn;
}

// Ask for the REGION, not for the pages. VirtualQuery also reports how far the page state at the address
// extends, and on a direct-memory view it finds that out by walking the view's resident pages: measured
// 3.6 ms with 768 MiB of a 3 GiB view resident, against 0.0001 ms for this call (#5596). Both callers run
// inside the guest's frame: the census once per texture compare, the free-space search once per step.
bool region_containing(const void* address, MemoryRegion& region) {
    const QueryRegionFn query = query_region();
    return query &&
           query(GetCurrentProcess(), address, kMemoryRegionInfo, &region, sizeof(region),
                 nullptr) &&
           region.allocation_base;
}

// The answer on a system without the region query (before Windows 10 1607).
MappingClass classify_by_pages(const void* address) {
    MEMORY_BASIC_INFORMATION mbi{};
    if (VirtualQuery(address, &mbi, sizeof(mbi)) == 0 || mbi.State == MEM_FREE)
        return MappingClass::Untracked;
    switch (mbi.Type) {
        case MEM_PRIVATE: return MappingClass::Private;
        case MEM_MAPPED:  return MappingClass::MappedView;
        default:          return MappingClass::Other;
    }
}

}   // namespace

MappingClass classify_host_mapping(uint64_t address) {
    const void* const pointer = reinterpret_cast<const void*>(static_cast<uintptr_t>(address));
    if (!query_region()) return classify_by_pages(pointer);
    MemoryRegion region{};
    if (!region_containing(pointer, region)) return MappingClass::Untracked;
    if (region.flags & kRegionPrivate) return MappingClass::Private;
    if (region.flags & (kRegionMappedDataFile | kRegionMappedPageFile | kRegionMappedPhysical))
        return MappingClass::MappedView;
    return MappingClass::Other;
}

bool address_span_at(uint64_t address, AddressSpan& span) {
    const void* const pointer = reinterpret_cast<const void*>(static_cast<uintptr_t>(address));
    MemoryRegion region{};
    if (region_containing(pointer, region)) {
        const uint64_t begin =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(region.allocation_base));
        if (region.region_size > address - begin) {
            span = {begin, begin + region.region_size, false};
            return true;
        }
    }
    // Free space, or no region query: a free run holds no pages to walk, so this is cheap for it.
    return address_span_by_pages(address, span);
}

bool address_span_by_pages(uint64_t address, AddressSpan& span) {
    const void* const pointer = reinterpret_cast<const void*>(static_cast<uintptr_t>(address));
    MEMORY_BASIC_INFORMATION mbi{};
    if (!VirtualQuery(pointer, &mbi, sizeof(mbi))) return false;
    const uint64_t begin = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mbi.BaseAddress));
    span = {begin, begin > UINT64_MAX - mbi.RegionSize ? UINT64_MAX : begin + mbi.RegionSize,
            mbi.State == MEM_FREE};
    return true;
}

bool host_mapping_classification_informative() { return true; }

}  // namespace prosper::host
