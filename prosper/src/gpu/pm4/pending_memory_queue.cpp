// #2220: publish resource complements without replaying them when private completions retire.
// CONFIDENCE: HIGH on byte/FIFO identity under the mapping lease (actual ordered-executor tests).
// Live cross-title compatibility remains a separate validation gate.
#include "gpu/pm4/pending_memory_queue.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include <algorithm>

namespace prosper::gpu {
void PendingMemoryQueue::push_back(PendingMemoryWrite write) {
    write.number = queued_so_far_++;
    auto& queue = write.cmd.kind == Pm4Command::Kind::Flip ? flips_ : writes_;
    queue.push_back(std::move(write));
}

void PendingMemoryQueue::complete_after(uint64_t submit, uint64_t number) {
    for (auto* queue : {&writes_, &flips_})
        for (PendingMemoryWrite& write : *queue)
            if (write.submit == submit) write.after = std::max(write.after, number);
}

bool PendingMemoryQueue::flip_is_next() const {
    if (flips_.empty() || writes_.empty()) return writes_.empty();
    const PendingMemoryWrite& flip = flips_.front();
    return writes_.front().number > flip.number &&
           std::ranges::none_of(
               writes_, [&](const PendingMemoryWrite& w) { return w.submit == flip.submit; });
}

PendingMemoryWrite PendingMemoryQueue::pop_front() {
    if (flip_is_next()) {
        auto flip = std::move(flips_.front());
        flips_.pop_front();
        return flip;
    }
    auto write = std::move(writes_.front());
    writes_.pop_front();
    if (screened_) --screened_;
    // Retirement removes blockers. A later submit must never inherit an old completion interval.
    generation_ = UINT64_MAX;
    return write;
}

PendingMemoryGeometry PendingMemoryQueue::geometry(const GuestMappingLease& lease,
                                                   PendingMemorySpan span) {
    ++geometry_queries_;
    return pending_memory_geometry(lease, span);
}

void PendingMemoryQueue::index_write(const GuestMappingLease& lease,
                                     const PendingMemoryWrite& write,
                                     const PendingMemoryGeometry* whole) {
    const auto span = pending_memory_span(write.cmd);
    if (!span.address || !span.bytes) return;
    if (pending_memory_completion(write.cmd)) {
        const auto shape = geometry(lease, span);
        // The guest gave the page back: this store is skipped, so it hides nothing. Should the page
        // return before then, the mapping generation changes and the write is indexed again. Asked
        // without waiting for the GPU: the caller holds the queue's lock.
        if (shape.coverage == GuestMemoryMappingCoverage::Incomplete &&
            !(guest_mapped_readable(span.address, static_cast<uint32_t>(span.bytes)) &&
              guest_writable(span.address, static_cast<uint32_t>(span.bytes))))
            return;
        index_.add(shape);
        unresolved_ |= shape.coverage == GuestMemoryMappingCoverage::Incomplete;
    } else if (write.fragmented) {
        for (const auto& range : write.ranges) {
            const auto shape = whole ? pending_memory_subgeometry(*whole, range)
                                     : geometry(lease, {span.address + range.offset, range.bytes});
            index_.add(shape);
            unresolved_ |= shape.coverage == GuestMemoryMappingCoverage::Incomplete;
        }
    }
}

void PendingMemoryQueue::prepare_index(const GuestMappingLease& lease) {
    const uint64_t generation = guest_memory_mapping_generation(lease);
    if (generation_ != generation) {
        index_ = {};
        indexed_ = 0;
        unresolved_ = false;
        generation_ = generation;
    }
    // Incremental insertion also bounds alternating completion/upload streams. On a topology
    // change, seed BOTH completions and retained resource fragments: their new aliases may differ.
    for (; indexed_ < writes_.size(); ++indexed_) {
        ++records_examined_;
        index_write(lease, writes_[indexed_]);
    }
}

std::vector<PendingMemoryRange>
PendingMemoryQueue::private_ranges(const GuestMappingLease& lease,
                                   const PendingMemoryGeometry& shape) {
    prepare_index(lease);
    return index_.project(shape);
}

bool PendingMemoryQueue::topology_unresolved(const GuestMappingLease& lease) {
    prepare_index(lease);
    return unresolved_;
}

bool PendingMemoryQueue::has_private_memory(const GuestMappingLease& lease) {
    prepare_index(lease);
    return !index_.empty();
}

namespace {
bool renderer_write(const PendingMemoryWrite& write) {
    return write.cmd.kind == Pm4Command::Kind::WriteData ||
           write.cmd.kind == Pm4Command::Kind::DmaData;
}
}   // namespace

bool PendingMemoryQueue::has_renderer_write(PendingMemoryPlace place) const {
    const auto unscreened = writes_.begin() + static_cast<ptrdiff_t>(screened_);
    const auto first = std::find_if(unscreened, writes_.end(), renderer_write);
    return first != writes_.end() && place.follows(*first);
}

bool PendingMemoryQueue::renderer_write_can_land(const GuestMappingLease& lease,
                                                 PendingMemoryPlace place) {
    prepare_index(lease);
    for (; screened_ < writes_.size(); ++screened_) {
        ++records_examined_;
        auto& write = writes_[screened_];
        if (!renderer_write(write)) continue;
        if (!place.follows(write)) return false;
        const auto span = pending_memory_span(write.cmd);
        const auto shape = geometry(lease, span);
        auto private_bytes = index_.project(shape);
        if (!span.bytes || !pending_memory_complement(span.bytes, private_bytes).empty())
            return true;
        write.ranges = std::move(private_bytes);
        write.fragmented = true;
        index_write(lease, write, &shape);
    }
    return false;
}

uint64_t PendingMemoryQueue::next_renderer_write(const GuestMappingLease& lease, uint64_t submit) {
    if (!renderer_write_can_land(lease, {submit, UINT64_MAX})) return UINT64_MAX;
    const PendingMemoryWrite& next = writes_[screened_];
    return next.submit == submit ? next.cmd.stream_order : 0;
}

std::vector<PendingMemorySpan>
PendingMemoryQueue::renderer_write_spans(PendingMemoryPlace place) const {
    std::vector<PendingMemorySpan> spans;
    for (size_t i = screened_; i < writes_.size(); ++i) {
        if (!renderer_write(writes_[i])) continue;
        if (!place.follows(writes_[i])) break;
        spans.push_back(pending_memory_span(writes_[i].cmd));
    }
    return spans;
}

std::vector<PendingMemoryWrite> PendingMemoryQueue::renderer_writes(const GuestMappingLease& lease,
                                                                    bool batch,
                                                                    PendingMemoryPlace place) {
    prepare_index(lease);
    std::vector<PendingMemoryWrite> ready;
    size_t retained = screened_, next = screened_;
    for (; next < writes_.size(); ++next) {
        ++records_examined_;
        const bool resource = renderer_write(writes_[next]);
        if (resource && !place.follows(writes_[next])) break;
        auto write = std::move(writes_[next]);
        const auto span = pending_memory_span(write.cmd);
        if (!resource) {
            writes_[retained++] = std::move(write);
            continue;
        }
        const auto shape = geometry(lease, span);
        auto private_bytes = index_.project(shape);
        const auto public_bytes = pending_memory_complement(span.bytes, private_bytes);
        if (!public_bytes.empty() || !span.bytes) {
            ready.push_back(write);   // payload ownership is shared, never recopied for fragments
            ready.back().ranges = public_bytes;
            ready.back().fragmented = span.bytes != 0;
        }
        if (!private_bytes.empty()) {
            write.ranges = std::move(private_bytes);
            write.fragmented = true;
            index_write(lease, write, &shape);
            writes_[retained++] = std::move(write);
        }
        if (!batch && !ready.empty()) {
            ++next;
            break;
        }
    }
    screened_ = retained;
    // Compact only the newly appended suffix, never revisit the retained completion prefix.
    for (; next < writes_.size(); ++next) {
        if (retained != next) writes_[retained] = std::move(writes_[next]);
        ++retained;
    }
    writes_.resize(retained);
    indexed_ = writes_.size();
    return ready;
}

std::vector<PendingMemorySourceOverlay>
PendingMemoryQueue::source_overlays(const GuestMappingLease& lease,
                                    const PendingMemoryGeometry& source) {
    prepare_index(lease);
    std::vector<PendingMemorySourceOverlay> overlays;
    if (index_.project(source).empty()) return overlays;
    for (const auto& write : writes_) {
        ++records_examined_;
        const auto span = pending_memory_span(write.cmd);
        const auto collect = [&](PendingMemoryRange range) {
            auto patches = pending_memory_patches(
                geometry(lease, {span.address + range.offset, range.bytes}), source);
            for (auto& patch : patches) patch.source_offset += range.offset;
            if (!patches.empty()) overlays.push_back({write, std::move(patches)});
        };
        if (write.fragmented) {
            for (const auto& range : write.ranges) collect(range);
        } else if (span.address && span.bytes) {
            collect({0, static_cast<size_t>(span.bytes)});
        }
    }
    return overlays;
}

bool PendingMemoryQueue::overlay_qword(uint64_t address, uint64_t* value,
                                       std::optional<PendingWriterIdentity>* producer) const {
    uint64_t v = *value;
    bool touched = false;
    for (const PendingMemoryWrite& write : writes_) {
        const auto span = pending_memory_span(write.cmd);
        const PendingMemoryRange whole{0, static_cast<size_t>(span.bytes)};
        const auto ranges = write.fragmented ? std::span<const PendingMemoryRange>(write.ranges)
                                             : std::span<const PendingMemoryRange>(&whole, 1);
        bool applied = false;
        for (const auto& range : ranges) {
            const PendingMemorySpan fragment{span.address + range.offset, range.bytes};
            if (!pending_memory_overlaps(fragment, {address, sizeof(v)})) continue;
            const uint64_t begin = std::max(fragment.address, address);
            const uint64_t end = std::min(fragment.address + fragment.bytes, address + sizeof(v));
            applied |= overlay_pending_memory_patch(write.cmd, write.payload->dma,
                                                    {static_cast<size_t>(begin - span.address),
                                                     static_cast<size_t>(begin - address),
                                                     static_cast<size_t>(end - begin)},
                                                    {reinterpret_cast<uint8_t*>(&v), sizeof(v)}) ==
                       PendingMemoryOverlay::Applied;
        }
        touched |= applied;
        if (applied && producer)
            *producer = write.payload->trace ? std::optional(*write.payload->trace) : std::nullopt;
    }
    if (touched) *value = v;
    return touched;
}
}   // namespace prosper::gpu
