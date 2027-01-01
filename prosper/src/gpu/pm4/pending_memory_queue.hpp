#pragma once
#include "gpu/diagnostics/wait_producer_trace.hpp"
#include "gpu/pm4/pending_memory_view.hpp"
#include <chrono>
#include <deque>
#include <memory>
#include <optional>

namespace prosper::gpu {
struct PendingMemoryPayload {
    std::vector<uint32_t> words;
    std::vector<uint8_t> dma;
    PendingWriterTrace trace;   // who queued it; the fragments of one write share it
};
struct PendingMemoryWrite {
    Pm4Command cmd;
    std::shared_ptr<PendingMemoryPayload> payload = std::make_shared<PendingMemoryPayload>();
    uint64_t packet_addr = 0;
    uint64_t submit = 0;   // the submit call that queued it
    uint64_t number = 0;   // how many were queued before it
    uint64_t after = 0;   // the GPU work it completes (host/memory/gpu_completion.hpp)
    std::chrono::steady_clock::time_point queued{};
    // Offsets in the ORIGINAL command and owned payload. Published bytes never rejoin this mask.
    std::vector<PendingMemoryRange> ranges;
    bool fragmented = false;
};
struct PendingMemorySourceOverlay {
    PendingMemoryWrite write;
    std::vector<PendingMemoryPatch> patches;
};
// Queue ownership and geometry only. The CP supplies synchronization, mapping leases and guarded
// effect application. New records are indexed/classified once while topology remains unchanged.
// A place in one submit's command stream. Each queue numbers its own packets, so another submit's
// write is not compared by number: it was queued first, and stands before.
struct PendingMemoryPlace {
    uint64_t submit = 0;
    uint64_t order = UINT64_MAX;
    bool follows(const PendingMemoryWrite& write) const {
        return write.submit != submit || write.cmd.stream_order < order;
    }
};
class PendingMemoryQueue {
public:
    bool empty() const { return writes_.empty() && flips_.empty(); }
    size_t size() const { return writes_.size() + flips_.size(); }
    // What pop_front() takes next.
    const PendingMemoryWrite& front() const { return (flip_is_next() ? flips_ : writes_).front(); }
    auto begin() const { return writes_.begin(); }
    auto end() const { return writes_.end(); }
    void push_back(PendingMemoryWrite write);
    // The writes of `submit` complete all GPU work up to `number`.
    void complete_after(uint64_t submit, uint64_t number);
    uint64_t queued_so_far() const { return queued_so_far_; }
    // Whether none of the first `count` writes ever queued is still here.
    bool first_are_gone(uint64_t count) const {
        return (writes_.empty() || writes_.front().number >= count) &&
               (flips_.empty() || flips_.front().number >= count);
    }
    // The oldest write; a flip only when no older write and none of its own submit is left. The GPU
    // goes on behind a flip packet, and the flip itself completes at a later vertical blank: what
    // the stream stores behind the packet lands before the guest can see the flip. Summer Sports
    // Games ends a command block with its label after the flip, and reuses the block as soon as the
    // flip is reported.
    PendingMemoryWrite pop_front();
    // The resource writes (WRITE_DATA, immediate DMA_DATA) whose packets stand before `place`.
    std::vector<PendingMemoryWrite> renderer_writes(const GuestMappingLease& lease, bool batch,
                                                    PendingMemoryPlace place = {});
    bool has_renderer_write(PendingMemoryPlace place) const;
    // Whether renderer_writes() would return anything. A write whose bytes a queued completion
    // writes as well, before or after it, stays in the queue and is not looked at again.
    bool renderer_write_can_land(const GuestMappingLease& lease, PendingMemoryPlace place);
    // The place in the stream of the first write that renderer_writes() would return: zero for one
    // of another submit, which stands before all of `submit`. UINT64_MAX: there is none.
    uint64_t next_renderer_write(const GuestMappingLease& lease, uint64_t submit);
    // What renderer_writes() may write, and maybe more.
    std::vector<PendingMemorySpan> renderer_write_spans(PendingMemoryPlace place) const;
    std::vector<PendingMemoryRange> private_ranges(const GuestMappingLease& lease,
                                                   const PendingMemoryGeometry& geometry);
    std::vector<PendingMemorySourceOverlay> source_overlays(const GuestMappingLease& lease,
                                                            const PendingMemoryGeometry& source);
    // The qword at `address` as it will be once every queued write has landed. False: none touches it.
    bool overlay_qword(uint64_t address, uint64_t* value,
                       std::optional<PendingWriterIdentity>* producer) const;
    PendingMemoryGeometry geometry(const GuestMappingLease& lease, PendingMemorySpan span);
    bool topology_unresolved(const GuestMappingLease& lease);
    bool has_private_memory(const GuestMappingLease& lease);
    uint64_t records_examined() const { return records_examined_; }
    uint64_t geometry_queries() const { return geometry_queries_; }

private:
    bool flip_is_next() const;
    void prepare_index(const GuestMappingLease& lease);
    void index_write(const GuestMappingLease& lease, const PendingMemoryWrite& write,
                     const PendingMemoryGeometry* whole = nullptr);
    std::deque<PendingMemoryWrite> writes_;
    std::deque<PendingMemoryWrite> flips_;   // no memory of their own: outside index and screening
    PendingMemoryIndex index_;
    size_t indexed_ = 0, screened_ = 0;
    uint64_t queued_so_far_ = 0;
    uint64_t generation_ = UINT64_MAX;
    uint64_t records_examined_ = 0, geometry_queries_ = 0;
    bool unresolved_ = false;
};
}   // namespace prosper::gpu
