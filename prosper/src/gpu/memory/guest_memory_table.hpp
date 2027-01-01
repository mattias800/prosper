#pragma once
// All of the guest's direct memory as one array of storage buffers, for shader loads whose address is
// data (ADR 0042). An element is a block of physical memory, so that thousands of scattered mappings
// need no more of them than one would. A directory turns a guest address into an element and an
// offset; the shader half is gpu/recompiler/ir/lower/guest_table_load.cpp.

#include "gpu/resources/shader_resources.hpp"
#include "host/memory/direct_memory_export.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace prosper::gpu {

// The directory, in dwords: first region, region count, then per region the index of its page list.
// A page list has one dword per 16 KiB page: 0 for no direct memory, else kPresent | element << 12 |
// page in the element. Regions without memory share one list of zeros.
struct GuestMemoryTableLayout {
    static constexpr uint32_t kPageShift = 14, kRegionShift = 25;
    static constexpr uint32_t kPagesPerRegion = 1u << (kRegionShift - kPageShift);
    static constexpr uint32_t kHeaderDwords = 2;
    static constexpr uint32_t kElementShift = 12, kPresent = 1u << 31;
    static constexpr uint64_t kElementBytes = 1ull << (kPageShift + kElementShift);
    static constexpr uint32_t kMostElements = 4096;
    // A store sets the bit of its 4 KiB: element << 14 | that part of the element.
    static constexpr uint32_t kWrittenShift = 12;
    static constexpr uint32_t kElementBytesShift = kPageShift + kElementShift;
    static_assert(kElementBytes == host::kDirectMemoryExportStep);
};

struct GuestMemoryTable {
    std::vector<uint64_t> elements;   // the physical address of each
    uint64_t memory_bytes = 0;   // where the last one may end early
    std::shared_ptr<std::vector<uint8_t>> directory;
};

// Null when the runs lie in more than kMostElements blocks, are not whole pages, or are none.
std::shared_ptr<const GuestMemoryTable>
build_guest_memory_table(std::span<const host::DirectMemoryRun> runs, uint64_t memory_bytes);

// The physical address of an element that a resource stands for, when it is one. Its `gpu_addr` is no
// address of the guest's.
std::optional<uint64_t> guest_table_element(const ShaderResource& element);
// The owner of the directory that `resource` names, whose bytes never change. Null for anything else.
std::shared_ptr<const std::vector<uint8_t>>
guest_table_directory_owner(const ShaderResource& resource);

// What a module needs: the directory, the memory, where a miss is noted, and which memory a store
// changed. A draw does without the last two, so it cannot store.
enum class GuestTableResource : uint32_t { Directory, Memory, Misses, Written };
void add_guest_memory_table(ShaderResourceTable& resources, const GuestMemoryTable& table,
                            bool to_dispatch = true);
// Whether a module translated with these resources stores through the table.
bool stores_by_address(const SpirvModule& module, const ShaderResourceTable& resources);
const ShaderResource* guest_table_resource(const ShaderResourceTable& resources,
                                           GuestTableResource which);

// `resources` without the table, for a recording: it is all of guest memory, and a replay makes one of
// its own. Null when there is none to leave out.
std::optional<ShaderResourceTable> without_guest_memory_table(const ShaderResourceTable& resources);

// The table of the memory as it is mapped now, or null.
std::shared_ptr<const GuestMemoryTable> current_guest_memory_table();

// What a shader tells the host: a load where no direct memory is, or a ray test through a descriptor
// of a kind that is not translated.
enum class GuestTableNote : uint32_t {
    Nothing,
    NoMemory,
    UnknownBvhDescriptor,
    SwizzledBuffer,   // a loaded descriptor that swizzles or adds the thread id
    UnknownFormat,   // a typed load through a loaded descriptor whose format is not translated
    BeyondScratch,   // a stack deeper than a lane has here: a push was dropped, or a pop read zero
};

// The last note since the previous call.
struct GuestTableMiss {
    GuestTableNote what = GuestTableNote::Nothing;
    uint64_t address = 0;
    uint32_t pc = 0;
};
GuestTableMiss take_guest_table_miss();

struct GuestRange {
    uint64_t addr, bytes;
};
// Where the guest sees the memory that shaders stored to since the previous call, through every
// mapping. `resources` has the table they used, and `runs` are the mappings now.
std::vector<GuestRange> take_guest_table_writes(const ShaderResourceTable& resources,
                                                std::span<const host::DirectMemoryRun> runs);

}   // namespace prosper::gpu
