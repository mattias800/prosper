#include "host/memory/direct_memory_export.hpp"

#include "host/memory/deferred_guest_result.hpp"

#include <algorithm>
#include <bitset>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <mutex>

#ifdef __linux__
#include <fcntl.h>
#include <linux/falloc.h>
#include <linux/udmabuf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#elif !defined(_WIN32)
#include <sys/mman.h>
#include <sys/types.h>
#endif

namespace prosper::host {

#ifdef __linux__
namespace {
constexpr uint64_t kMaxSteps = 1024;   // 64 GiB, more than any backing
struct Exports {
    // Held while a range is exported or cleared: an export must not take pages that a clear is
    // about to cut out of the file.
    std::mutex mutex;
    std::bitset<kMaxSteps> steps;   // exported at any time in this process
};
Exports& exports() {
    static auto* const instance = new Exports;   // guest threads may outlive static destruction
    return *instance;
}

int udmabuf_device() {
    static const int device = [] {
        const int fd = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
        if (fd < 0)
            std::fprintf(stderr,
                         "[guest-import] /dev/udmabuf does not open (errno %d): the GPU works on "
                         "copies of guest memory. Access to it (often group kvm) avoids them.\n",
                         errno);
        return fd;
    }();
    return device;
}
}   // namespace

DirectMemoryExportKind direct_memory_export_kind() {
    return udmabuf_device() >= 0 ? DirectMemoryExportKind::DmaBuf : DirectMemoryExportKind::None;
}

DirectMemoryExport export_direct_memory(uint64_t phys, uint64_t bytes) {
    const int device = udmabuf_device();
    const DirectMemoryBacking backing = direct_memory_backing();
    if (device < 0 || backing.fd < 0 || !bytes || phys % kDirectMemoryExportStep ||
        phys > backing.bytes || bytes > backing.bytes - phys ||
        (bytes % kDirectMemoryExportStep && phys + bytes != backing.bytes) ||
        (phys + bytes - 1) / kDirectMemoryExportStep >= kMaxSteps)
        return {};
    Exports& e = exports();
    const std::scoped_lock lock(e.mutex);
    // The kernel takes only a file that cannot get shorter. Sealing it again changes nothing.
    fcntl(backing.fd, F_ADD_SEALS, F_SEAL_SHRINK);
    udmabuf_create request{};
    request.memfd = static_cast<uint32_t>(backing.fd);
    request.flags = UDMABUF_FLAGS_CLOEXEC;
    request.offset = phys;
    request.size = bytes;
    const int fd = ioctl(device, UDMABUF_CREATE, &request);
    if (fd < 0) {
        std::fprintf(stderr,
                     "[guest-import] exporting %llu MiB of direct memory failed (errno %d)\n",
                     static_cast<unsigned long long>(bytes >> 20), errno);
        return {};
    }
    for (uint64_t step = phys / kDirectMemoryExportStep;
         step <= (phys + bytes - 1) / kDirectMemoryExportStep; ++step)
        e.steps.set(step);
    return {fd};
}

void close_direct_memory_export(const DirectMemoryExport& exported) {
    if (exported.fd >= 0) close(exported.fd);
}

void zero_direct_memory(int fd, uint64_t phys, uint64_t bytes) {
    Exports& e = exports();
    const std::scoped_lock lock(e.mutex);
    for (const uint64_t end = phys + bytes; phys < end;) {
        const uint64_t step = phys / kDirectMemoryExportStep;
        const uint64_t size = std::min(end, (step + 1) * kDirectMemoryExportStep) - phys;
        if (step < kMaxSteps && e.steps.test(step)) {
            const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE)), lead = phys % page;
            void* view = mmap(nullptr, size + lead, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                              static_cast<off_t>(phys - lead));
            if (view != MAP_FAILED) {
                std::memset(static_cast<uint8_t*>(view) + lead, 0, size);
                munmap(view, size + lead);
            } else {
                std::fprintf(stderr,
                             "[guest-import] could not clear %llu bytes of released direct memory "
                             "(errno %d): the next tenant sees the old contents\n",
                             static_cast<unsigned long long>(size), errno);
            }
        } else {
            fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, static_cast<off_t>(phys),
                      static_cast<off_t>(size));
        }
        phys += size;
    }
}
#else
#ifdef _WIN32
DirectMemoryExportKind direct_memory_export_kind() {
    return DirectMemoryExportKind::Address;
}
// Released memory is cleared through a view of the section, so its pages stay the section's pages.
DirectMemoryExport export_direct_memory(uint64_t phys, uint64_t bytes) {
    const DirectMemoryBacking backing = direct_memory_backing();
    if (backing.fd == kNoBacking || !bytes || phys < backing.first || phys > backing.bytes ||
        bytes > backing.bytes - phys)
        return {};
    return {-1, reinterpret_cast<void*>(static_cast<uintptr_t>(backing.fd) + phys)};
}
#else
DirectMemoryExportKind direct_memory_export_kind() {
    return DirectMemoryExportKind::None;
}
DirectMemoryExport export_direct_memory(uint64_t, uint64_t) {
    return {};
}
#endif
void close_direct_memory_export(const DirectMemoryExport&) {}
void zero_direct_memory(int fd, uint64_t phys, uint64_t bytes) {
#ifndef _WIN32
    // No hole punching here: the range is cleared through a scratch mapping.
    void* view = mmap(nullptr, bytes, PROT_WRITE, MAP_SHARED, fd, static_cast<off_t>(phys));
    if (view == MAP_FAILED) return;
    std::memset(view, 0, bytes);
    munmap(view, bytes);
#else
    (void)fd, (void)phys, (void)bytes;
#endif
}
#endif

const uint8_t* direct_memory_view(uint64_t phys, uint64_t bytes) {
    if (direct_memory_export_kind() != DirectMemoryExportKind::Address) return nullptr;
    return static_cast<const uint8_t*>(export_direct_memory(phys, bytes).address);
}

}   // namespace prosper::host
