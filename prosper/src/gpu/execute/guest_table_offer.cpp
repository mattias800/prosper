#include "gpu/execute/guest_table_offer.hpp"

#include "gpu/execute/gpu_execute.hpp"
#include "gpu/memory/guest_memory_table.hpp"

#include <atomic>
#include <cstdio>

namespace prosper::gpu {

void offer_guest_memory_table(ShaderResourceTable& resources, uint64_t program) {
    static std::atomic<uint64_t> last_program{0};
    static std::atomic<int> reports{0};
    if (const GuestTableMiss miss = take_guest_table_miss();
        miss.what != GuestTableNote::Nothing && reports.fetch_add(1) < 32)
        std::fprintf(
            stderr,
            "[guest-table-miss] a shader %s 0x%llx at pc=%u; the last program that works by "
            "address was 0x%llx\n",
            miss.what == GuestTableNote::NoMemory
                ? "used an address where no direct memory is mapped:"
            : miss.what == GuestTableNote::SwizzledBuffer
                ? "did nothing through a loaded descriptor that swizzles, buffer"
            : miss.what == GuestTableNote::UnknownFormat
                ? "read zeros through a loaded descriptor of a format that is not translated, "
                  "buffer"
            : miss.what == GuestTableNote::BeyondScratch
                ? "went beyond the 4 KiB of scratch memory that a lane has here:"
                : "tested a ray through a descriptor that is not translated, node",
            static_cast<unsigned long long>(miss.address), miss.pc,
            static_cast<unsigned long long>(last_program.load()));
    if (!shared_vulkan_context().guest_memory_import) return;
    if (const auto table = current_guest_memory_table()) {
        add_guest_memory_table(resources, *table);
        last_program = program;
    }
}

void offer_guest_memory_table_to_draw(ShaderResourceTable& resources) {
    if (!shared_vulkan_context().guest_memory_import) return;
    if (const auto table = current_guest_memory_table())
        add_guest_memory_table(resources, *table, /*to_dispatch*/ false);
}

}   // namespace prosper::gpu
