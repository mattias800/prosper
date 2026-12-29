// draw_guest_memory.h -- draws read large guest buffers where they are (ADR 0033).
//
// Copying them cost Kena's cave 100 MB per frame: every draw reads four or five buffers, and the same
// arenas come back in most passes. Where the device can import guest memory (a unified-memory GPU), a
// pass that writes no guest buffer binds the guest's own pages instead.
//
// The GPU then reads the bytes when the draw runs, not when it is recorded, as on the console. Nothing
// prosper does may change them in between: the executor finishes a pass before it applies the next
// label, upload, DMA copy or CPU fill, and a dispatch on the GPU is ordered behind the pass.
//
// Same-TU companion of render_runner.h, included inside prosper::test. The caller holds
// BackendPersistentResourceGuard.
#pragma once

// Never destroyed, like the device it belongs to.
inline prosper::gpu::GuestMemoryImport& draw_guest_memory(const RenderVkCtx& ctx) {
    static prosper::gpu::GuestMemoryImport* memory = [&] {
        auto* made = new prosper::gpu::GuestMemoryImport();
        // NOLINTNEXTLINE(concurrency-mt-unsafe): one process-lifetime read; nothing sets it mid-run.
        if (!PROSPER_ENV_ON("PROSPER_NO_IN_PLACE_DRAW_BUFFERS"))
            made->init(ctx.phys, ctx.dev, prosper::gpu::shared_vulkan_context().guest_memory_import,
                       prosper::gpu::GuestMemoryUse::Shaders,
                       prosper::gpu::shared_vulkan_context().guest_memory_mirror_family);
        return made;
    }();
    return *memory;
}

// What a draw copies of one buffer at most. Only a window bound in place may be larger.
constexpr uint64_t kLargestCopiedDrawBuffer = 64u << 20;

// The windows found since the guest's mappings or the results kept back last changed: the passes of
// one submission read the same few arenas again and again.
struct DrawGuestWindows {
    struct Hash {
        size_t operator()(const std::pair<uint64_t, uint64_t>& range) const {
            return static_cast<size_t>(
                (range.first ^ (range.second << 40)) * 0x9e3779b97f4a7c15ull >> 7);
        }
    };
    uint64_t serial = 0;
    struct Found {
        prosper::gpu::GuestMemoryWindow window;
        prosper::gpu::GuestMemoryImport::Refusal why{};   // when the window is empty
    };
    std::unordered_map<std::pair<uint64_t, uint64_t>, Found, Hash> found;
};

// The guest's own pages for a draw's [address, address + bytes), or an empty window: copy.
inline prosper::gpu::GuestMemoryWindow draw_guest_window(const RenderVkCtx& ctx, uint64_t address,
                                                         VkDeviceSize bytes, bool pass_only_reads) {
    auto& census = prosper::frontend::host_buffer_census();
    prosper::gpu::GuestMemoryImport& memory = draw_guest_memory(ctx);
    if (!memory.ready()) return {};
    if (!pass_only_reads) {
        census.kept_for_store.fetch_add(1, std::memory_order_relaxed);
        return {};
    }
    static DrawGuestWindows& known = *new DrawGuestWindows();
    const uint64_t serial = prosper::host::guest_view_serial();   // before the lookup it covers
    if (known.serial != serial) {
        known.found.clear();
        known.serial = serial;
    }
    const auto [entry, added] = known.found.try_emplace({address, bytes});
    prosper::gpu::GuestMemoryWindow& window = entry->second.window;
    if (added) {
        window = memory.window(address, bytes);
        entry->second.why = memory.last_refusal();
        // A compute result may still be kept elsewhere; the shader sees only the pages.
        if (window)
            prosper::host::bring_guest_bytes_home(address, bytes,
                                                  prosper::host::GuestResultReader::Graphics);
    }
    if (window)
        census.note_in_place(bytes);
    else
        census.no_window[static_cast<size_t>(entry->second.why)].fetch_add(
            1, std::memory_order_relaxed);
    return window;
}

// Fetches past the copied range read zeros and collapse geometry (#1427).
inline void note_truncated_draw_buffer(uint32_t set, uint32_t binding, uint64_t address,
                                       uint64_t declared) {
    static std::set<uint64_t> reported;
    if (reported.size() >= 32 || !reported.insert(address).second) return;
    std::fprintf(stderr,
                 "[buffer-truncated] set=%u binding=%u addr=%llx declared=%llu uploaded=%llu: not "
                 "bound in place, and fetches past the copied range read zeros (#1427)\n",
                 set, binding, static_cast<unsigned long long>(address),
                 static_cast<unsigned long long>(declared),
                 static_cast<unsigned long long>(kLargestCopiedDrawBuffer));
}

// The blocks of guest memory that a draw loads from by address. Any compute result that is kept
// elsewhere may be what it looks for. A pass that stores works on copies of its buffers, which a load by
// address would not see.
inline bool bind_guest_blocks(const RenderVkCtx& ctx, const FrameBufferResource& resource,
                              bool pass_only_reads, VkDescriptorBufferInfo* infos) {
    if (!pass_only_reads) {
        static std::atomic<int> reports{0};
        if (reports.fetch_add(1) < 8)
            std::fprintf(stderr, "[guest-table] a draw loads by address in a pass that stores into "
                                 "copies of guest buffers: not drawn\n");
        return false;
    }
    prosper::gpu::GuestMemoryImport& memory = draw_guest_memory(ctx);
    if (!memory.ready()) return false;
    prosper::host::bring_all_guest_results_home();
    for (size_t i = 0; i < resource.guest_blocks.size(); ++i) {
        const auto& block = resource.guest_blocks[i];
        const auto window = memory.physical_window(block.phys, block.bytes);
        if (!window) return false;
        infos[i] = {window.buffer, window.offset, block.bytes};
    }
    return true;
}
