// One dispatch's resource table as text: which binding an instruction uses, where it points, and what
// a small buffer holds. Descriptors that a program computes from memory (a tree header, a table of
// offsets) go wrong when that memory does, and the words say so.
#pragma once

#include "gpu/execute/gpu_execute.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace prosper::frontend {
// As realized for this dispatch: one program address has different tables from dispatch to dispatch.
inline void print_compute_resources(const prosper::gpu::ComputeItem& item,
                                    const prosper::gpu::ShaderResourceTable& table) {
    using ull = unsigned long long;
    using prosper::gpu::ResourceClass;
    std::fprintf(stderr, "[compute]   resource table program=0x%llx dispatch=%llu count=%zu\n",
                 static_cast<ull>(item.code_addr), static_cast<ull>(item.dispatch_index),
                 table.resources.size());
    for (const auto& r : table.resources) {
        std::fprintf(stderr,
                     "[compute]     program=0x%llx submit=%llu dispatch=%llu binding=%u cls=%u "
                     "fmt=%u comps=%u addr=0x%llx size=%u stride=%u fetch-pc=%u srt=0x%x "
                     "sgpr=%u array=%u entries=%zu\n",
                     static_cast<ull>(item.code_addr), static_cast<ull>(item.submit_no),
                     static_cast<ull>(item.dispatch_index), r.binding, static_cast<unsigned>(r.cls),
                     static_cast<unsigned>(r.format), r.num_components,
                     static_cast<ull>(r.gpu_addr), r.size, r.stride, r.fetch_pc, r.srt_offset,
                     r.sgpr_base, r.table_index_count, r.table_entries.size());
        // A buffer array that the program indexes keeps its addresses here, not in the parent.
        // The guest memory table's name blocks of physical memory, hundreds of them.
        for (size_t e = 0; e < r.table_entries.size() && !r.guest_table; ++e)
            std::fprintf(stderr,
                         "[compute]       entry[%zu] binding=%u addr=0x%llx size=%u stride=%u\n", e,
                         r.binding, static_cast<ull>(r.table_entries[e].gpu_addr),
                         r.table_entries[e].size, r.table_entries[e].stride);
        constexpr uint32_t kShown = 256;
        const bool buffer =
            r.cls == ResourceClass::ConstantBuffer || r.cls == ResourceClass::VertexBuffer;
        if (!buffer || !r.size || r.size > kShown ||
            !prosper::gpu::guest_readable(r.gpu_addr, r.size))
            continue;
        std::fprintf(stderr, "[compute]       words binding=%u:", r.binding);
        for (uint32_t at = 0; at + 4 <= r.size; at += 4) {
            uint32_t word = 0;
            std::memcpy(&word, reinterpret_cast<const void*>(r.gpu_addr + at), sizeof word);
            std::fprintf(stderr, " %08x", word);
        }
        std::fputc('\n', stderr);
    }
}
}   // namespace prosper::frontend
