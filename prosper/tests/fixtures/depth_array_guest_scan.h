// depth_array_guest_scan.h -- what a scan of a depth array's guest-memory layers found, kept while
// the bytes are proven unchanged. Same-TU companion of render_runner.h, included in prosper::test.
#pragma once

// Guest-layer scans already made in one renderer callback. A binding set can name the same array
// dozens of times per draw (Sonic Frontiers: ~43 bindings), and every selection and identity check
// otherwise rescans each 4 MiB layer, and Astro Bot reads one 16-layer array from 30 callbacks of a
// submit. The owner calls drop_changed() when a callback starts and whenever queued guest GPU writes
// drain: only a scan of guest memory the submit's write journal proves untouched survives it.
struct DepthArrayGuestScanMemo {
    struct Entry {
        const uint8_t* bytes = nullptr;
        size_t size = 0;
        bool uniform = false;
        uint32_t word = 0;
        uint64_t fingerprint = 0;
        prosper::gpu::GuestGpuWriteSnapshot at{};   // empty: captured bytes, or outside a submit
    };
    std::vector<Entry> entries;
    uint64_t hits = 0, scans = 0;
    void drop_changed() {
        std::erase_if(entries, [](Entry& entry) {
            return prosper::gpu::guest_gpu_memory_writes_since(
                       entry.at, reinterpret_cast<uintptr_t>(entry.bytes), entry.size) !=
                   prosper::gpu::GuestGpuWriteQuery::Unchanged;
        });
    }
};
