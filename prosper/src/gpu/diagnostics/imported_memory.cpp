// imported_memory.cpp -- whether an allocation brings its memory along.
//
// A file of its own: inlined into a caller that has just built the chain, GCC 16.1 at -O3 leaves out
// the stores to a struct that is only reachable through another one's pNext, and the walk then reads
// what was on the stack. InPlaceWindows.AnImportTakesNoNewMemory crashed that way.
#include "gpu/diagnostics/gpu_memory_budget_vk.hpp"

namespace prosper::gpu {
bool imports_memory(const VkMemoryAllocateInfo& info) {
    for (auto* next = static_cast<const VkBaseInStructure*>(info.pNext); next; next = next->pNext)
        if (next->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR ||
            next->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT)
            return true;
    return false;
}
}   // namespace prosper::gpu
