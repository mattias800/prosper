#include "gpu/memory/guest_memory_table.hpp"

#include "host/memory/deferred_guest_result.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>

namespace prosper::gpu {
namespace {
using Layout = GuestMemoryTableLayout;
constexpr uint64_t kPage = 1ull << Layout::kPageShift;
constexpr uint32_t kRawUintFormat = 20;   // R32_UINT
constexpr uint32_t kIdentitySwizzle = 0xfac;
// Marks a physical address. No process on this architecture has memory at it.
constexpr uint64_t kPhysical = 1ull << 47;

// {GuestTableNote, address low, address high, pc}, written by shaders.
std::vector<uint8_t>& miss_note() {
    static std::vector<uint8_t> note(4 * sizeof(uint32_t));
    return note;
}

// GuestMemoryTableLayout::kWrittenShift, for the most elements a table has.
constexpr size_t written_bytes(size_t elements) {
    return elements << (Layout::kElementBytesShift - Layout::kWrittenShift - 3);
}
std::vector<uint8_t>& written_note() {
    static std::vector<uint8_t> note(written_bytes(Layout::kMostElements));
    return note;
}

ShaderResource raw_words(uint8_t* data, size_t bytes, GuestTableResource which) {
    ShaderResource r;
    r.cls = ResourceClass::ConstantBuffer;
    r.format = DataFormat::Uint32;
    r.num_components = 1;
    r.gpu_addr = reinterpret_cast<uintptr_t>(data);
    r.size = static_cast<uint32_t>(bytes);
    r.host_data = data;
    r.host_data_size = bytes;
    r.guest_table = static_cast<uint32_t>(which) + 1u;
    return r;
}
}   // namespace

std::shared_ptr<const GuestMemoryTable>
build_guest_memory_table(std::span<const host::DirectMemoryRun> runs, uint64_t memory_bytes) {
    auto table = std::make_shared<GuestMemoryTable>();
    table->memory_bytes = memory_bytes;
    std::map<uint64_t, std::vector<uint32_t>> regions;
    std::map<uint64_t, uint32_t> element_of_block;
    for (const host::DirectMemoryRun& run : runs) {
        if ((run.addr | run.phys | run.bytes) % kPage || run.phys + run.bytes > memory_bytes)
            return nullptr;
        for (uint64_t at = 0; at < run.bytes; at += kPage) {
            const uint64_t phys = run.phys + at, block = phys / Layout::kElementBytes;
            const auto [element, added] =
                element_of_block.try_emplace(block, static_cast<uint32_t>(table->elements.size()));
            if (added) {
                if (table->elements.size() == Layout::kMostElements) return nullptr;
                table->elements.push_back(block * Layout::kElementBytes);
            }
            const uint64_t page = (run.addr + at) >> Layout::kPageShift;
            auto& pages = regions[page / Layout::kPagesPerRegion];
            pages.resize(Layout::kPagesPerRegion);
            pages[page % Layout::kPagesPerRegion] =
                Layout::kPresent | element->second << Layout::kElementShift |
                static_cast<uint32_t>(phys % Layout::kElementBytes >> Layout::kPageShift);
        }
    }
    if (regions.empty()) return nullptr;
    const uint64_t first = regions.begin()->first, count = regions.rbegin()->first - first + 1;
    // Addresses have 47 bits, so this only stops a list that is not one of guest mappings.
    if (first + count > 1ull << (47 - Layout::kRegionShift)) return nullptr;
    const auto zeros = static_cast<uint32_t>(Layout::kHeaderDwords + count);
    std::vector<uint32_t> words(zeros + Layout::kPagesPerRegion);
    words[0] = static_cast<uint32_t>(first);
    words[1] = static_cast<uint32_t>(count);
    std::fill_n(words.begin() + Layout::kHeaderDwords, count, zeros);
    for (const auto& [region, pages] : regions) {
        words[Layout::kHeaderDwords + (region - first)] = static_cast<uint32_t>(words.size());
        words.insert(words.end(), pages.begin(), pages.end());
    }
    table->directory = std::make_shared<std::vector<uint8_t>>(words.size() * sizeof(uint32_t));
    std::memcpy(table->directory->data(), words.data(), table->directory->size());
    return table;
}

// Without a table every program that reads by address is refused, so its absence has a voice.
static void report_no_table(std::span<const host::DirectMemoryRun> runs) {
    static std::atomic<int> reports{0};
    if (reports.fetch_add(1) >= 8) return;
    const auto broken =
        std::find_if(runs.begin(), runs.end(), [](const host::DirectMemoryRun& run) {
            return (run.addr | run.phys | run.bytes) % kPage != 0;
        });
    const host::DirectMemoryRun shown = broken != runs.end() ? *broken : host::DirectMemoryRun{};
    std::fprintf(stderr,
                 "[guest-table] none for %zu runs of direct memory; first run of broken pages: "
                 "0x%llx + 0x%llx\n",
                 runs.size(), static_cast<unsigned long long>(shown.addr),
                 static_cast<unsigned long long>(shown.bytes));
}

namespace {
// The directories that someone still holds.
class KnownDirectories {
public:
    using Bytes = std::shared_ptr<const std::vector<uint8_t>>;
    void add(const Bytes& directory) {
        const std::scoped_lock lock(mutex_);
        std::erase_if(held_, [](const auto& each) { return each.expired(); });
        held_.push_back(directory);
    }
    Bytes owner_of(const uint8_t* data) {
        const std::scoped_lock lock(mutex_);
        for (const auto& each : held_)
            if (auto bytes = each.lock(); bytes && bytes->data() == data) return bytes;
        return {};
    }

private:
    std::mutex mutex_;
    std::vector<std::weak_ptr<const std::vector<uint8_t>>> held_;
};
KnownDirectories& known_directories() {
    static auto* const all = new KnownDirectories;
    return *all;
}
}   // namespace

std::shared_ptr<const std::vector<uint8_t>>
guest_table_directory_owner(const ShaderResource& resource) {
    if (resource.guest_table != static_cast<uint32_t>(GuestTableResource::Directory) + 1u ||
        !resource.host_data)
        return {};
    return known_directories().owner_of(resource.host_data);
}

std::shared_ptr<const GuestMemoryTable> current_guest_memory_table() {
    static std::mutex mutex;
    static std::vector<host::DirectMemoryRun> known;
    static std::shared_ptr<const GuestMemoryTable> table;
    static uint64_t seen = 0;
    const std::scoped_lock lock(mutex);
    const uint64_t now = host::direct_memory_mapping_serial();
    if (now == seen) return table;
    seen = now;
    auto runs = host::direct_memory_runs();
    if (runs != known) {
        table = build_guest_memory_table(runs, host::direct_memory_backing().bytes);
        if (!table) report_no_table(runs);
        else
            known_directories().add(table->directory);
        known = std::move(runs);
    }
    return table;
}

void add_guest_memory_table(ShaderResourceTable& resources, const GuestMemoryTable& table,
                            bool to_dispatch) {
    resources.owned_host_data.push_back(table.directory);
    resources.resources.push_back(
        raw_words(table.directory->data(), table.directory->size(), GuestTableResource::Directory));

    ShaderResource memory;
    memory.cls = ResourceClass::ConstantBuffer;
    memory.format = DataFormat::Uint32;
    memory.num_components = 1;
    memory.guest_table = static_cast<uint32_t>(GuestTableResource::Memory) + 1u;
    memory.table_selector_mode = BufferTableSelectorMode::GuestAddress;
    memory.table_entry_stride = 16;
    for (const uint64_t element : table.elements) {
        ShaderBufferTableEntry entry;
        entry.gpu_addr = kPhysical | element;
        entry.size =
            static_cast<uint32_t>(std::min(Layout::kElementBytes, table.memory_bytes - element));
        entry.vsharp = {static_cast<uint32_t>(entry.gpu_addr),
                        static_cast<uint32_t>(entry.gpu_addr >> 32u), entry.size,
                        kRawUintFormat << 12u | kIdentitySwizzle};
        memory.table_entries.push_back(entry);
    }
    // The length is part of the module. Whole powers of two keep a program from being translated anew
    // for every mapping the game makes; the rest repeats the first element, and no page names it.
    size_t length = 256;
    while (length < memory.table_entries.size()) length *= 2;
    const ShaderBufferTableEntry first = memory.table_entries.front();
    memory.table_entries.resize(length, first);
    memory.table_index_count = static_cast<uint32_t>(length);
    memory.gpu_addr = first.gpu_addr;
    memory.size = first.size;
    resources.resources.push_back(std::move(memory));

    if (!to_dispatch) return;
    resources.resources.push_back(
        raw_words(miss_note().data(), miss_note().size(), GuestTableResource::Misses));
    resources.resources.push_back(
        raw_words(written_note().data(), written_bytes(length), GuestTableResource::Written));
}

std::optional<uint64_t> guest_table_element(const ShaderResource& element) {
    if (element.guest_table != static_cast<uint32_t>(GuestTableResource::Memory) + 1u)
        return std::nullopt;
    return element.gpu_addr & ~kPhysical;
}

const ShaderResource* guest_table_resource(const ShaderResourceTable& resources,
                                           GuestTableResource which) {
    const auto found = std::ranges::find(resources.resources, static_cast<uint32_t>(which) + 1u,
                                         &ShaderResource::guest_table);
    return found == resources.resources.end() ? nullptr : &*found;
}

std::optional<ShaderResourceTable>
without_guest_memory_table(const ShaderResourceTable& resources) {
    const ShaderResource* const directory =
        guest_table_resource(resources, GuestTableResource::Directory);
    if (!directory) return std::nullopt;
    ShaderResourceTable rest = resources;
    std::erase_if(rest.resources, [](const ShaderResource& r) { return r.guest_table != 0u; });
    std::erase_if(rest.owned_host_data, [&](const auto& bytes) {
        return bytes && bytes->data() == directory->host_data;
    });
    return rest;
}

GuestTableMiss take_guest_table_miss() {
    std::array<uint32_t, 4> note{};
    std::memcpy(note.data(), miss_note().data(), sizeof(note));
    if (!note[0]) return {};
    std::ranges::fill(miss_note(), uint8_t{0});
    return {static_cast<GuestTableNote>(note[0]), static_cast<uint64_t>(note[2]) << 32u | note[1],
            note[3]};
}

bool stores_by_address(const SpirvModule& module, const ShaderResourceTable& resources) {
    const ShaderResource* const written =
        guest_table_resource(resources, GuestTableResource::Written);
    return written &&
           std::ranges::any_of(module.reflection().report.descriptors, [&](const auto& used) {
               return used.binding == written->binding && used.writable;
           });
}

std::vector<GuestRange> take_guest_table_writes(const ShaderResourceTable& resources,
                                                std::span<const host::DirectMemoryRun> runs) {
    const ShaderResource* const memory =
        guest_table_resource(resources, GuestTableResource::Memory);
    const ShaderResource* const written =
        guest_table_resource(resources, GuestTableResource::Written);
    if (!memory || !written) return {};
    constexpr uint64_t kBlock = 1ull << Layout::kWrittenShift;
    std::map<uint64_t, uint64_t> changed;   // physical address -> end
    for (size_t word = 0; word < written->host_data_size / sizeof(uint32_t); ++word) {
        uint32_t bits = 0;
        std::memcpy(&bits, written->host_data + word * sizeof bits, sizeof bits);
        if (!bits) continue;
        std::memset(written->host_data + word * sizeof bits, 0, sizeof bits);
        for (; bits; bits &= bits - 1) {
            const uint64_t block = word * 32 + static_cast<uint32_t>(std::countr_zero(bits));
            const uint64_t element = block >> (Layout::kElementBytesShift - Layout::kWrittenShift);
            const uint64_t phys = (memory->table_entries.at(element).gpu_addr & ~kPhysical) +
                                  (block * kBlock) % Layout::kElementBytes;
            changed[phys] = phys + kBlock;
        }
    }
    if (changed.empty()) return {};
    for (auto at = changed.begin(); std::next(at) != changed.end();) {
        const auto next = std::next(at);
        if (next->first != at->second) {
            at = next;
            continue;
        }
        at->second = next->second;
        changed.erase(next);
    }
    std::vector<GuestRange> seen;
    for (const host::DirectMemoryRun& run : runs) {
        const uint64_t run_end = run.phys + run.bytes;
        auto at = changed.upper_bound(run.phys);
        if (at != changed.begin()) --at;
        for (; at != changed.end() && at->first < run_end; ++at) {
            const uint64_t begin = std::max(at->first, run.phys);
            const uint64_t end = std::min(at->second, run_end);
            if (begin < end) seen.push_back({run.addr + (begin - run.phys), end - begin});
        }
    }
    return seen;
}

}   // namespace prosper::gpu
