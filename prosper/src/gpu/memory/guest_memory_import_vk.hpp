#pragma once

#include "diagnostics/env_cache.hpp"
#include "gpu/diagnostics/gpu_memory_budget_vk.hpp"
#include "gpu/diagnostics/vk_object_names.hpp"
#include "gpu/memory/guest_memory_mirror_vk.hpp"
#include "gpu/memory/in_place_use.hpp"
#include "host/memory/deferred_guest_result.hpp"
#include "host/memory/direct_memory_export.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <string_view>
#include <utility>
#include <vector>
#include <vulkan/vulkan.h>

namespace prosper::gpu {

// Guest direct memory as Vulkan buffers over the guest's own pages (ADR 0033). On unified memory a
// shader binds such a window: it reads what the guest wrote and writes where the guest reads, with no
// copy between. Across a bus every access of a shader would be slow. There the GPU copies whole ranges
// between a window and its own memory, so the CPU neither copies nor waits.
//
// One object per device, used by the thread that records for it. A window stays valid until
// `destroy`; its pages are never handed back to the system before that
// (host/memory/direct_memory_export.hpp).

// One physical run of a range that the guest mapped in several: `at` bytes into the range.
struct GuestMemoryPiece {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0, at = 0, bytes = 0;
};

struct GuestMemoryWindow {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    // Only from `copy_window`, and only for a range in several runs: all of them, in order. The three
    // members above then name the first one, and nothing may be bound to them.
    std::vector<GuestMemoryPiece> pieces{};
    explicit operator bool() const { return buffer != VK_NULL_HANDLE; }
};

// Calls `each(buffer, offset, at, bytes)` for every run of [begin, begin + size) of a window.
template <class Each>
void for_window_runs(const GuestMemoryWindow& window, VkDeviceSize begin, VkDeviceSize size,
                     Each&& each) {
    if (window.pieces.empty()) return each(window.buffer, window.offset + begin, begin, size);
    for (const GuestMemoryPiece& piece : window.pieces) {
        const VkDeviceSize from = std::max(begin, piece.at);
        const VkDeviceSize to = std::min(begin + size, piece.at + piece.bytes);
        if (from < to) each(piece.buffer, piece.offset + (from - piece.at), from, to - from);
    }
}

// The device extensions this needs, when `available` has all of them; otherwise nothing.
std::vector<const char*>
guest_memory_import_extensions(const std::vector<VkExtensionProperties>& available);

enum class GuestMemoryUse : uint8_t {
    None,
    Copies,   // by the GPU, between guest memory and its own
    Shaders,   // shaders bind guest memory; copies may use it too
};

// What guest memory is good for on this device (ADR 0033). Across a bus it is wrong for shaders, which
// would fetch every access over it (item 3). Both uses are on only where they were measured: shaders
// on integrated GPUs on Linux, copies on a discrete GPU on Windows.
inline GuestMemoryUse guest_memory_use(const VkPhysicalDeviceProperties& device,
                                       host::DirectMemoryExportKind kind) {
    if (kind == host::DirectMemoryExportKind::None) return GuestMemoryUse::None;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read once, nothing sets it.
    if (PROSPER_ENV_ON("PROSPER_GUEST_MEMORY_IMPORT")) return GuestMemoryUse::Shaders;
    const bool by_address = kind == host::DirectMemoryExportKind::Address;
    if (device.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
        return by_address ? GuestMemoryUse::None : GuestMemoryUse::Shaders;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read once, nothing sets it.
    return by_address || PROSPER_ENV_ON("PROSPER_GUEST_MEMORY_COPIES") ? GuestMemoryUse::Copies
                                                                       : GuestMemoryUse::None;
}

class GuestMemoryImport {
public:
    GuestMemoryImport() = default;
    GuestMemoryImport(const GuestMemoryImport&) = delete;
    GuestMemoryImport& operator=(const GuestMemoryImport&) = delete;

    // `extensions_enabled`: the device was created with guest_memory_import_extensions.
    // `least`: what the caller cannot do without. `mirror_queue_family`: GuestMemoryMirrorQueue's.
    void init(VkPhysicalDevice physical, VkDevice device, bool extensions_enabled,
              GuestMemoryUse least, uint32_t mirror_queue_family = UINT32_MAX);
    // This device binds guest memory at all.
    bool ready() const { return device_ != VK_NULL_HANDLE; }
    // Windows are what copies read and write, not shaders.
    bool copies_only() const { return copies_only_; }
    // The device must be done with every window.
    void destroy();

    // Where [addr, addr+bytes) can be bound, or an empty window: not direct memory, several physical
    // runs where the device cannot put them together (guest_memory_mirror_vk.hpp), not aligned for a
    // storage buffer, or not importable here.
    GuestMemoryWindow window(uint64_t addr, uint64_t bytes);
    // The same for a caller that only copies, run by run (`for_window_runs`): several physical runs
    // will do then, on every device.
    GuestMemoryWindow copy_window(uint64_t addr, uint64_t bytes);
    // The same for physical [phys, phys+bytes).
    GuestMemoryWindow physical_window(uint64_t phys, uint64_t bytes);
    // The windows of many physical blocks, which is what a draw that loads by address binds. Those of
    // the latest call are kept: every such draw names the same ones. Empty: some block has none.
    template <typename Blocks>
    std::span<const VkDescriptorBufferInfo> block_windows(const Blocks& blocks);
    // The physical memory of the latest window, which is noted as in use (in_place_use.hpp). Whoever
    // binds a window again without asking for it notes that itself.
    std::span<const host::DirectMemoryRun> last_runs() const { return runs_; }

    enum class Refusal : uint8_t {
        None,
        NotDirect,
        TooLarge,
        OverLimit,
        NotImportable,
        Misaligned,
        Pieces
    };
    Refusal last_refusal() const { return refusal_; }   // why the latest window was empty
    const char* last_refusal_name() const {
        switch (refusal_) {
            case Refusal::NotDirect: return "it is not direct memory";
            case Refusal::Pieces: return "it is direct memory in several pieces";
            case Refusal::TooLarge: return "it is too large";
            case Refusal::OverLimit: return "the driver has room for no more guest memory";
            case Refusal::NotImportable: return "its memory cannot be imported";
            case Refusal::Misaligned: return "it is misaligned";
            case Refusal::None: break;
        }
        return "guest memory is not imported";
    }

private:
    struct Import {
        uint64_t serial = 0;   // which backing file; an old one's imports stay until destroy
        uint64_t phys = 0, bytes = 0;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint32_t memory_type = 0;
    };
    const Import* import_for(uint64_t phys, uint64_t bytes);   // null sets refusal_
    GuestMemoryWindow mirrored_window(uint64_t addr, uint64_t bytes);
    static constexpr uint64_t kGuestPage = 16384;   // the guest maps nothing smaller
    static constexpr size_t kMostRuns = 512;
    bool create(Import& import);
    void release_imports();
    GuestMemoryWindow refuse(Refusal why) {
        refusal_ = why;
        return {};
    }

    VkDevice device_ = VK_NULL_HANDLE;
    PFN_vkGetMemoryFdPropertiesKHR fd_properties_ = nullptr;
    PFN_vkGetMemoryHostPointerPropertiesEXT address_properties_ = nullptr;
    bool copies_only_ = false;
    VkPhysicalDeviceMemoryProperties memory_{};
    VkDeviceSize offset_alignment_ = 0, largest_binding_ = 0;
    uint64_t imported_bytes_ = 0, import_limit_ = 0;
    bool limit_reported_ = false;
    std::vector<Import> imports_;
    GuestMemoryMirror mirror_;
    static constexpr size_t kMostRefusals = 32;   // then nothing more is asked for
    std::vector<Import> refused_;
    Refusal refusal_ = Refusal::None;
    std::vector<host::DirectMemoryRun> runs_;
    struct Blocks {
        uint64_t serial = 0;
        std::vector<std::pair<uint64_t, uint64_t>> asked;   // phys, bytes
        std::vector<VkDescriptorBufferInfo> windows;
        std::vector<host::DirectMemoryRun> runs;   // joined where they touch
    };
    Blocks blocks_;
};

namespace guest_memory_import_detail {
inline constexpr std::array kDmaBufExtensions{VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
                                              VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME};
inline constexpr std::array kAddressExtensions{VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};
inline std::span<const char* const> extensions_for(host::DirectMemoryExportKind kind) {
    switch (kind) {
        case host::DirectMemoryExportKind::DmaBuf: return kDmaBufExtensions;
        case host::DirectMemoryExportKind::Address: return kAddressExtensions;
        case host::DirectMemoryExportKind::None: break;
    }
    return {};
}
inline constexpr VkBufferUsageFlags kUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
    VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
}   // namespace guest_memory_import_detail

inline std::vector<const char*>
guest_memory_import_extensions(const std::vector<VkExtensionProperties>& available) {
    std::vector<const char*> names;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read once, nothing sets it.
    if (PROSPER_ENV_ON("PROSPER_NO_GUEST_MEMORY_IMPORT")) return names;
    const auto all = guest_memory_import_detail::extensions_for(host::direct_memory_export_kind());
    for (const char* wanted : all)
        if (std::ranges::any_of(available, [&](const VkExtensionProperties& e) {
                return std::string_view(e.extensionName) == wanted;
            }))
            names.push_back(wanted);
    if (names.size() != all.size()) names.clear();
    return names;
}

inline void GuestMemoryImport::init(VkPhysicalDevice physical, VkDevice device,
                                    bool extensions_enabled, GuestMemoryUse least,
                                    uint32_t mirror_queue_family) {
    if (!extensions_enabled) return;
    if (host::direct_memory_export_kind() == host::DirectMemoryExportKind::Address)
        address_properties_ = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
            vkGetDeviceProcAddr(device, "vkGetMemoryHostPointerPropertiesEXT"));
    else
        fd_properties_ = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
            vkGetDeviceProcAddr(device, "vkGetMemoryFdPropertiesKHR"));
    if (!fd_properties_ && !address_properties_) return;
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(physical, &properties);
    vkGetPhysicalDeviceMemoryProperties(physical, &memory_);
    const GuestMemoryUse use = guest_memory_use(properties, host::direct_memory_export_kind());
    if (use == GuestMemoryUse::None || use < least) return;
    copies_only_ = use == GuestMemoryUse::Copies;
    device_ = device;
    offset_alignment_ =
        std::max<VkDeviceSize>(4, properties.limits.minStorageBufferOffsetAlignment);
    largest_binding_ = properties.limits.maxStorageBufferRange;
    VkDeviceSize system_heap = 0;
    for (uint32_t i = 0; i < memory_.memoryTypeCount; ++i)
        if (memory_.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
            system_heap =
                std::max(system_heap, memory_.memoryHeaps[memory_.memoryTypes[i].heapIndex].size);
    // A game may map more than 10 GiB, and a program that uses addresses needs all of it. The pages are
    // the guest's own, so an import takes no memory, only the driver's allowance.
    import_limit_ = system_heap / 4 * 3;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read once, nothing sets it.
    if (fd_properties_ && !copies_only_ && !PROSPER_ENV_ON("PROSPER_NO_GUEST_MEMORY_MIRROR"))
        mirror_.init(physical, device, mirror_queue_family, guest_memory_import_detail::kUsage,
                     VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);
    std::fprintf(stderr, "[guest-import] %s (up to %llu MiB)\n",
                 copies_only_ ? "the GPU copies compute buffers from and to guest memory itself"
                 : mirror_.ready()
                     ? "shaders bind guest memory in place, also where it is mapped in "
                       "pieces"
                     : "shaders bind guest memory in place",
                 static_cast<unsigned long long>(import_limit_ >> 20));
}

inline void GuestMemoryImport::release_imports() {
    for (const Import& import : imports_) {
        if (import.buffer) vkDestroyBuffer(device_, import.buffer, nullptr);
        if (import.memory) free_device_memory(device_, import.memory);
    }
    imports_.clear();
    blocks_ = {};
    imported_bytes_ = 0;
}

inline void GuestMemoryImport::destroy() {
    if (mirror_.ready()) mirror_.destroy();
    release_imports();
    device_ = VK_NULL_HANDLE;
}

inline bool GuestMemoryImport::create(Import& import) {
    const host::DirectMemoryExport exported = host::export_direct_memory(import.phys, import.bytes);
    if (!exported) return false;
    const VkExternalMemoryHandleTypeFlagBits handle =
        exported.address ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT
                         : VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    const auto refuse = [&](const char* step, int result) {
        std::fprintf(stderr, "[guest-import] %s refused %llu MiB of guest memory (%d)\n", step,
                     static_cast<unsigned long long>(import.bytes >> 20), result);
        if (import.buffer) vkDestroyBuffer(device_, import.buffer, nullptr);
        if (import.memory) free_device_memory(device_, import.memory);
        return false;
    };
    VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    external.handleTypes = handle;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
    info.size = import.bytes;
    info.usage = guest_memory_import_detail::kUsage;
    VkResult result = vkCreateBuffer(device_, &info, nullptr, &import.buffer);
    uint32_t importable = 0;
    if (result == VK_SUCCESS && exported.address) {
        VkMemoryHostPointerPropertiesEXT found{
            VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        result = address_properties_(device_, handle, exported.address, &found);
        importable = found.memoryTypeBits;
    } else if (result == VK_SUCCESS) {
        VkMemoryFdPropertiesKHR found{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        result = fd_properties_(device_, handle, exported.fd, &found);
        importable = found.memoryTypeBits;
    }
    if (result != VK_SUCCESS) {
        host::close_direct_memory_export(exported);
        return refuse("the driver", result);
    }
    VkMemoryRequirements needs{};
    vkGetBufferMemoryRequirements(device_, import.buffer, &needs);
    // Coherent, so that neither side flushes: the guest does not know that anybody else looks.
    uint32_t types = needs.memoryTypeBits & importable;
    for (uint32_t i = 0; i < memory_.memoryTypeCount; ++i)
        if (!(memory_.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ||
            memory_.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD)
            types &= ~(1u << i);
    if (!types || needs.size > import.bytes) {
        host::close_direct_memory_export(exported);
        return refuse("the memory type", static_cast<int>(types));
    }
    VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dedicated.buffer = import.buffer;
    // Memory that is dedicated to a buffer can be bound to no other.
    const VkImportMemoryFdInfoKHR from_fd{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
                                          mirror_.ready() ? nullptr : &dedicated, handle,
                                          exported.fd};
    // A host pointer cannot be a dedicated allocation.
    const VkImportMemoryHostPointerInfoEXT from_address{
        VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, nullptr, handle, exported.address};
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                  exported.address ? static_cast<const void*>(&from_address)
                                                   : &from_fd};
    allocate.allocationSize = import.bytes;
    allocate.memoryTypeIndex = static_cast<uint32_t>(std::countr_zero(types));
    import.memory_type = allocate.memoryTypeIndex;
    result = allocate_device_memory(device_, &allocate, &import.memory);
    if (result != VK_SUCCESS) {
        host::close_direct_memory_export(
            exported);   // only a successful import owns the descriptor
        return refuse("the import", result);
    }
    result = vkBindBufferMemory(device_, import.buffer, import.memory, 0);
    if (result != VK_SUCCESS) return refuse("the bind", result);
    vk_name_object(device_, VK_OBJECT_TYPE_BUFFER, reinterpret_cast<uint64_t>(import.buffer),
                   "prosper guest memory");
    return true;
}

inline const GuestMemoryImport::Import* GuestMemoryImport::import_for(uint64_t phys,
                                                                      uint64_t bytes) {
    refusal_ = Refusal::NotImportable;
    const host::DirectMemoryBacking backing = host::direct_memory_backing();
    if (backing.fd == host::kNoBacking || phys < backing.first) return nullptr;
    for (const Import& import : imports_)
        if (import.serial == backing.serial && phys >= import.phys &&
            phys + bytes <= import.phys + import.bytes)
            return &import;
    constexpr uint64_t step = host::kDirectMemoryExportStep;
    Import import;
    import.serial = backing.serial;
    import.phys = std::max(phys / step * step, backing.first);
    import.bytes = std::min(backing.bytes, (phys + bytes + step - 1) / step * step) - import.phys;
    if (import.bytes > import_limit_ - std::min(import_limit_, imported_bytes_)) {
        if (!std::exchange(limit_reported_, true))
            std::fprintf(
                stderr,
                "[guest-import] %llu MiB of guest memory are bound and no more may be: what "
                "lies elsewhere is copied, and programs that use addresses cannot run\n",
                static_cast<unsigned long long>(imported_bytes_ >> 20));
        refusal_ = Refusal::OverLimit;
        return nullptr;
    }
    for (const Import& refused : refused_)
        if (refused.serial == import.serial && refused.phys == import.phys &&
            refused.bytes == import.bytes)
            return nullptr;
    if (!create(import)) {
        // Another range may do: the kernel limits the size of one export (udmabuf's size_limit_mb).
        refused_.push_back({import.serial, import.phys, import.bytes});
        if (refused_.size() == kMostRefusals) import_limit_ = imported_bytes_;
        return nullptr;
    }
    imported_bytes_ += import.bytes;
    return &imports_.emplace_back(import);
}

inline GuestMemoryWindow GuestMemoryImport::window(uint64_t addr, uint64_t bytes) {
    uint64_t phys = 0;
    if (!device_ || !bytes) return refuse(Refusal::None);
    if (bytes > largest_binding_) return refuse(Refusal::TooLarge);
    if (!host::guest_range_in_direct_memory(addr, bytes, phys)) return mirrored_window(addr, bytes);
    return physical_window(phys, bytes);
}

inline GuestMemoryWindow GuestMemoryImport::mirrored_window(uint64_t addr, uint64_t bytes) {
    std::array<host::DirectMemoryRun, kMostRuns> pieces;
    const uint64_t begin = addr / kGuestPage * kGuestPage;
    const uint64_t end = (addr + bytes + kGuestPage - 1) / kGuestPage * kGuestPage;
    const size_t count = host::guest_direct_memory_pieces(begin, end - begin, pieces);
    if (!count) return refuse(Refusal::NotDirect);
    if (!mirror_.ready()) return refuse(Refusal::Pieces);
    if (addr % offset_alignment_) return refuse(Refusal::Misaligned);
    const auto source = [&](uint64_t phys, uint64_t wanted) -> GuestMemoryMirror::Source {
        // Within one step of the export, so that one import holds it.
        constexpr uint64_t step = host::kDirectMemoryExportStep;
        const uint64_t held = std::min(wanted, step - phys % step);
        const Import* import = import_for(phys, held);
        if (!import) return {};
        return {import->memory, phys - import->phys, held, import->memory_type};
    };
    const auto place = mirror_.place(addr, bytes, std::span(pieces).first(count),
                                     host::direct_memory_backing().serial, source);
    if (!place.buffer) return refuse(Refusal::Pieces);
    runs_.assign(pieces.begin(), pieces.begin() + static_cast<ptrdiff_t>(count));
    in_place_use().note(runs_);
    return {place.buffer, place.memory, place.offset};
}

inline GuestMemoryWindow GuestMemoryImport::copy_window(uint64_t addr, uint64_t bytes) {
    GuestMemoryWindow whole = window(addr, bytes);
    if (whole || refusal_ != Refusal::Pieces) return whole;
    std::array<host::DirectMemoryRun, kMostRuns> runs;
    const size_t count = host::guest_direct_memory_pieces(addr, bytes, runs);
    if (!count) return refuse(Refusal::Pieces);   // more runs than that
    // The same page twice: which of the two copies back lasts would be anybody's guess. Asked first,
    // because an import locks memory for good.
    auto by_phys = runs;
    std::ranges::sort(by_phys.begin(), by_phys.begin() + count, {}, &host::DirectMemoryRun::phys);
    for (size_t i = 1; i < count; ++i)
        if (by_phys[i].phys < by_phys[i - 1].phys + by_phys[i - 1].bytes)
            return refuse(Refusal::Pieces);
    GuestMemoryWindow scattered;
    for (const host::DirectMemoryRun& run : std::span(runs).first(count)) {
        for (uint64_t done = 0; done < run.bytes;) {
            // Within one step of the export, so that one import holds it.
            constexpr uint64_t step = host::kDirectMemoryExportStep;
            const uint64_t phys = run.phys + done;
            const uint64_t held = std::min(run.bytes - done, step - phys % step);
            const Import* import = import_for(phys, held);
            if (!import) return refuse(refusal_);
            if (scattered.pieces.empty())
                scattered = {import->buffer, import->memory, phys - import->phys};
            scattered.pieces.push_back(
                {import->buffer, phys - import->phys, run.addr + done - addr, held});
            done += held;
        }
    }
    runs_.assign(runs.begin(), runs.begin() + static_cast<ptrdiff_t>(count));
    in_place_use().note(runs_);
    return scattered;
}

template <typename Asked>
std::span<const VkDescriptorBufferInfo> GuestMemoryImport::block_windows(const Asked& blocks) {
    const uint64_t serial = host::direct_memory_backing().serial;
    const auto same = [](const auto& block, const auto& kept) {
        return block.phys == kept.first && block.bytes == kept.second;
    };
    if (blocks_.windows.size() == blocks_.asked.size() && blocks_.serial == serial &&
        std::ranges::equal(blocks, blocks_.asked, same)) {
        in_place_use().note(blocks_.runs);
        return blocks_.windows;
    }
    blocks_ = {.serial = serial, .asked = {}, .windows = {}, .runs = {}};
    for (const auto& block : blocks) {
        const GuestMemoryWindow window = physical_window(block.phys, block.bytes);
        if (!window) {
            blocks_ = {};
            return {};
        }
        blocks_.asked.emplace_back(block.phys, block.bytes);
        blocks_.windows.push_back({window.buffer, window.offset, block.bytes});
        if (!blocks_.runs.empty() &&
            blocks_.runs.back().phys + blocks_.runs.back().bytes == block.phys)
            blocks_.runs.back().bytes += block.bytes;
        else
            blocks_.runs.push_back({.addr = 0, .bytes = block.bytes, .phys = block.phys});
    }
    return blocks_.windows;
}

inline GuestMemoryWindow GuestMemoryImport::physical_window(uint64_t phys, uint64_t bytes) {
    if (!device_ || !bytes) return refuse(Refusal::None);
    if (bytes > largest_binding_) return refuse(Refusal::TooLarge);
    const Import* import = import_for(phys, bytes);
    if (!import) return refuse(refusal_);
    if ((phys - import->phys) % offset_alignment_) return refuse(Refusal::Misaligned);
    runs_.assign(1, {.addr = 0, .bytes = bytes, .phys = phys});
    in_place_use().note(runs_);
    return {import->buffer, import->memory, phys - import->phys};
}

}   // namespace prosper::gpu
