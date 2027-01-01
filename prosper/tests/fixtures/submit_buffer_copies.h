// submit_buffer_copies.h -- one copy of a large guest buffer serves every pass of a submit.
//
// A pass copies the guest buffers it reads, so the GPU sees them as they were when it was recorded.
// A title that draws from the same few multi-megabyte arenas in 80 passes a frame then copies
// gigabytes per frame (Astro Bot: 1.5 TB in 200 s). Within one submit the write journal says whether
// anything prosper executed has written a range since it was copied; when nothing has, the earlier
// copy is what a new one would hold. A store by a guest thread in the meantime is unordered with the
// passes of a submit that is already running, on the console as here. Another submit never reuses a
// copy: the guest may have written anything before it. The compute image cache relies on the same
// contract (guest_gpu_memory_writes_since).
//
// Same-TU companion of render_runner.h, included inside prosper::test. The caller holds
// BackendPersistentResourceGuard and has proved that no program of the pass writes a buffer.
#pragma once

// The guest buffers a module may write, by set and binding.
struct GuestBufferWrites {
    bool known = false;   // false: any of them
    std::vector<std::pair<uint32_t, uint32_t>> bindings;
};

// backend_module_has_readonly_buffers asks more: it also refuses the shell set, which holds only
// buffers prosper itself makes for one NGG draw (its export records and counters), never guest memory.
// The answer is kept per shared module.
inline GuestBufferWrites guest_buffer_writes(const std::vector<uint32_t>& words,
                                             const prosper::gpu::SharedShaderWords& owner = {}) {
    if (words.empty()) return {};
    const bool shared = owner && owner.get() == &words;
    using Proof = std::pair<std::weak_ptr<const std::vector<uint32_t>>, GuestBufferWrites>;
    static std::unordered_map<const std::vector<uint32_t>*, Proof> known;
    if (shared) {
        const auto found = known.find(owner.get());
        if (found != known.end()) {
            if (!found->second.first.expired()) return found->second.second;
            known.erase(found);
        }
    }
    const auto report = prosper::gpu::validate_spirv_descriptor_interface(
        words, nullptr, 0, prosper::gpu::SpirvShaderStage::Unknown, false);
    GuestBufferWrites writes;
    writes.known = prosper::gpu::spirv_descriptor_reflection_complete(report) &&
                   report.storage_buffer_writes_complete;
    for (const auto& descriptor : report.descriptors)
        if (descriptor.kind == prosper::gpu::SpirvDescriptorKind::StorageBuffer &&
            (descriptor.writable || descriptor.atomic_access) &&
            descriptor.set != prosper::gpu::kNggShellDescriptorSet)
            writes.bindings.emplace_back(descriptor.set, descriptor.binding);
    if (shared) {
        if (known.size() >= 4096) known.clear();
        known.emplace(owner.get(), Proof{owner, writes});
    }
    return writes;
}

// True when `words` provably writes no guest buffer.
inline bool module_only_reads_guest_buffers(const std::vector<uint32_t>& words,
                                            const prosper::gpu::SharedShaderWords& owner = {}) {
    const GuestBufferWrites writes = guest_buffer_writes(words, owner);
    return writes.known && writes.bindings.empty();
}

inline bool draw_only_reads_guest_buffers(const BackendDraw& draw) {
    return module_only_reads_guest_buffers(draw.vs_words(), draw.vs_shared) &&
           module_only_reads_guest_buffers(draw.fs_words(), draw.fs_shared) &&
           (draw.gs_words().empty() || module_only_reads_guest_buffers(draw.gs_words()));
}

// The uploads of words that never change (FrameBufferResource::kept_words), one for each owner. The
// directory of guest memory is 2.4 MB, and every draw that loads by address binds it.
class KeptUploads {
public:
    using Words = std::shared_ptr<const std::vector<uint8_t>>;
    using Owner = std::shared_ptr<ResidentRenderBuffer>;

    // Null: the caller copies for itself.
    Owner find_or_upload(const RenderVkCtx& ctx, const Words& words) {
        if (!words || words->empty()) return {};
        std::erase_if(entries_, [&](const Entry& entry) {
            return entry.words.expired() || entry.upload->device != ctx.dev;
        });
        for (const Entry& entry : entries_)
            if (entry.words.lock() == words) return entry.upload;
        if (entries_.size() >= kMaxEntries) return {};
        RenderHostBuffer storage = acquire_render_host_buffer(ctx, words->size());
        if (!storage.buffer || !storage.memory || !storage.mapped) {
            destroy_render_host_buffer(ctx.dev, storage);
            return {};
        }
        Owner owner(new ResidentRenderBuffer, [](ResidentRenderBuffer* done) {
            release_render_host_buffer(done->device, std::exchange(done->storage, {}));
            delete done;
        });
        owner->device = ctx.dev;
        owner->storage = storage;
        parallel_render_memcpy(storage.mapped, words->data(), words->size());
        entries_.push_back({words, owner});
        ++uploads_;
        return owner;
    }
    uint64_t uploads() const { return uploads_; }

private:
    static constexpr size_t kMaxEntries = 16;
    struct Entry {
        std::weak_ptr<const std::vector<uint8_t>> words;
        Owner upload;
    };
    std::vector<Entry> entries_;
    uint64_t uploads_ = 0;
};
inline KeptUploads& kept_uploads() {
    static auto* const uploads = new KeptUploads;   // as submit_buffer_copies()
    return *uploads;
}

class SubmitBufferCopies {
public:
    // Below this a copy is cheaper than the bookkeeping of keeping it.
    static constexpr VkDeviceSize kMinBytes = VkDeviceSize{64} * 1024;
    using Owner = std::shared_ptr<ResidentRenderBuffer>;
    struct Stats {
        uint64_t copied = 0, reused = 0, reused_bytes = 0;
    };

    // The buffer that holds guest range [address, address + bytes) at `offset`, copied now if no
    // earlier copy is still exact. Null: the caller copies for itself.
    Owner find_or_copy(const RenderVkCtx& ctx, uint64_t address, VkDeviceSize bytes,
                       VkDeviceSize alignment, VkDeviceSize& offset) {
        const auto now = prosper::gpu::guest_gpu_write_snapshot();
        if (!now.submit_serial || !alignment || bytes < kMinBytes) return {};
        std::erase_if(entries_, [&](const Entry& entry) {   // also frees the copies for the pool
            return entry.at.submit_serial != now.submit_serial || entry.owner->device != ctx.dev;
        });
        for (auto entry = entries_.begin(); entry != entries_.end(); ++entry) {
            if (address < entry->address || address - entry->address > entry->bytes ||
                bytes > entry->bytes - (address - entry->address) ||
                (address - entry->address) % alignment != 0)
                continue;
            if (prosper::gpu::guest_gpu_memory_writes_since(entry->at, entry->address,
                                                            entry->bytes) !=
                prosper::gpu::GuestGpuWriteQuery::Unchanged) {
                entries_.erase(entry);
                break;
            }
            offset = address - entry->address;
            ++stats_.reused;
            stats_.reused_bytes += bytes;
            return entry->owner;
        }
        if (entries_.size() >= kMaxEntries) return {};
        RenderHostBuffer storage = acquire_render_host_buffer(ctx, bytes);
        if (!storage.buffer || !storage.memory || !storage.mapped) {
            destroy_render_host_buffer(ctx.dev, storage);
            return {};
        }
        Owner owner(new ResidentRenderBuffer, [](ResidentRenderBuffer* done) {
            // Every submission that reads it has completed: the pool may hand it out again.
            release_render_host_buffer(done->device, std::exchange(done->storage, {}));
            delete done;
        });
        owner->device = ctx.dev;
        owner->storage = storage;
        prosper::frontend::host_buffer_census().note(address, bytes);
        parallel_render_memcpy(storage.mapped,
                               reinterpret_cast<const void*>(static_cast<uintptr_t>(address)),
                               static_cast<size_t>(bytes));
        entries_.push_back({address, bytes, now, owner});
        ++stats_.copied;
        offset = 0;
        return owner;
    }
    const Stats& stats() const { return stats_; }

private:
    static constexpr size_t kMaxEntries = 64;
    struct Entry {
        uint64_t address = 0;
        VkDeviceSize bytes = 0;
        prosper::gpu::GuestGpuWriteSnapshot at;
        Owner owner;
    };
    std::vector<Entry> entries_;
    Stats stats_;
};

inline SubmitBufferCopies& submit_buffer_copies() {
    // Never destroyed: its Vulkan buffers would otherwise go to a pool that may be gone already.
    static SubmitBufferCopies* copies = new SubmitBufferCopies();
    return *copies;
}
