// draw_guest_memory.h -- draws read large guest buffers where they are (ADR 0033).
//
// Copying them cost Kena's cave 100 MB per frame: every draw reads four or five buffers, and the same
// arenas come back in most passes. Where the device can import guest memory (a unified-memory GPU), a
// pass binds the guest's own pages instead. That is also the only way a draw's stores reach the guest:
// nothing copies a buffer back (plan_guest_stores).
//
// The GPU then reads the bytes when the draw runs, not when it is recorded, as on the console. Nothing
// prosper does may change them in between: the executor finishes a pass before it applies the next
// upload, DMA copy or CPU fill, a label waits for the pass on the thread that lands it, and a dispatch
// on the GPU is ordered behind the pass.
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
        std::vector<prosper::host::DirectMemoryRun> runs;   // else its physical memory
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
        if (window) {
            entry->second.runs.assign(memory.last_runs().begin(), memory.last_runs().end());
            draw_guest_homes().add(memory, address, bytes);
        }
    } else if (window) {
        prosper::gpu::in_place_use().note(entry->second.runs);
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

// What the draws of one pass store into guest buffers.
struct GuestStores {
    // Everything that they write is bound where it is, so all that they read may be as well.
    bool in_place = false;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;   // address, bytes
    const char* why_copied = "";   // where they are not bound in place
};

// Draws that store into buffers run, and the guest gets nothing of it.
inline void announce_copied_stores(const char* why) {
    static std::atomic<int> reports{0};
    if (reports.fetch_add(1) < 8)
        std::fprintf(stderr,
                     "[guest-stores] a pass stores into copies of its buffers (%s): the guest does "
                     "not get it\n",
                     why);
}

// Adds what one draw writes. False: it writes a buffer that has to be copied. A read of the same
// memory must then see that copy, so the whole pass works on copies, and the guest gets no store.
template <typename Resources>
bool plan_guest_stores(const RenderVkCtx& ctx, const BackendDraw& draw, const Resources& resources,
                       GuestStores& stores) {
    std::vector<std::pair<uint32_t, uint32_t>> written;
    const auto add = [&](const std::vector<uint32_t>& words,
                         const prosper::gpu::SharedShaderWords& owner = {}) {
        if (words.empty()) return true;
        const GuestBufferWrites writes = guest_buffer_writes(words, owner);
        written.insert(written.end(), writes.bindings.begin(), writes.bindings.end());
        return writes.known;
    };
    if (!add(draw.vs_words(), draw.vs_shared) || !add(draw.fs_words(), draw.fs_shared) ||
        !add(draw.gs_words())) {
        stores.why_copied = "what a shader writes is not known";
        return false;
    }
    for (const auto& ref : resources) {
        const FrameBufferResource& r = ref.common();
        if (ref.is_texture() || r.is_internal_gds ||
            std::ranges::find(written, std::pair{r.set, r.binding}) == written.end())
            continue;
        const uint64_t bytes = r.buffer_word_count() * 4;
        // The null buffer: what is stored there goes nowhere.
        if (!r.direct_guest_buffer_addr && !r.buffer_identity) continue;
        if (!r.direct_guest_buffer_addr || r.descriptor_arity() != 1 || !bytes ||
            retained_depth_metadata_held_in(r.direct_guest_buffer_addr, bytes) ||
            !draw_guest_window(ctx, r.direct_guest_buffer_addr, bytes, true)) {
            static std::atomic<int> reports{0};
            if (reports.fetch_add(1) < 8)
                std::fprintf(stderr,
                             "[guest-stores] a draw stores into a copy of the buffer at 0x%llx "
                             "(%llu bytes): the guest does not get it\n",
                             static_cast<unsigned long long>(r.buffer_identity),
                             static_cast<unsigned long long>(bytes));
            stores.why_copied = "a buffer that is written has to be a copy";
            return false;
        }
        // The pass changes these bytes, so an older result must not arrive on top of them later.
        prosper::host::bring_guest_bytes_home(r.direct_guest_buffer_addr, bytes,
                                              prosper::host::GuestResultReader::Graphics);
        const std::pair range{r.direct_guest_buffer_addr, bytes};
        if (std::ranges::find(stores.ranges, range) == stores.ranges.end())
            stores.ranges.push_back(range);
    }
    return true;
}

// Tells everyone who holds a copy of the bytes. The pass is complete.
inline void publish_guest_stores(const GuestStores& stores) {
    if (stores.ranges.empty()) return;
    const char* const previous = prosper::gpu::guest_gpu_write_origin();
    prosper::gpu::set_guest_gpu_write_origin("draw-store");
    for (const auto& [address, bytes] : stores.ranges)
        prosper::gpu::notify_guest_gpu_write(address, bytes);
    prosper::gpu::set_guest_gpu_write_origin(previous);
}

// Around a pass that stores into guest memory. The passes before it in the same submission may read
// what it writes, and prosper reads it once the pass is done.
inline void record_guest_store_barrier(VkCommandBuffer cmd, bool before) {
    constexpr VkPipelineStageFlags kShaders =
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = before ? VK_ACCESS_SHADER_READ_BIT : VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask =
        before ? VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, kShaders, before ? kShaders : VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                         &barrier, 0, nullptr, 0, nullptr);
}

// The blocks of guest memory that a draw loads from by address. Any compute result that is kept
// elsewhere may be what it looks for. In a pass whose stores go to copies, a load by address would not
// see them.
inline bool bind_guest_blocks(const RenderVkCtx& ctx, const FrameBufferResource& resource,
                              const GuestStores& stores, VkDescriptorBufferInfo* infos) {
    if (!stores.in_place) {
        static std::atomic<int> reports{0};
        if (reports.fetch_add(1) < 8)
            std::fprintf(
                stderr,
                "[guest-table] a draw loads by address in a pass that stores into copies of "
                "guest buffers (%s): not drawn\n",
                stores.why_copied);
        return false;
    }
    prosper::gpu::GuestMemoryImport& memory = draw_guest_memory(ctx);
    if (!memory.ready()) return false;
    draw_guest_homes().add_all(memory);
    const auto windows = memory.block_windows(resource.guest_blocks);
    std::ranges::copy(windows, infos);
    return windows.size() == resource.guest_blocks.size();
}
