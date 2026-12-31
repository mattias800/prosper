#include "gpu/execute/producer_taint.hpp"

#include "gpu/agc/agc_shader_layout.hpp"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "host/memory/guest_memory_topology.hpp"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace prosper::gpu {
namespace {
constexpr uint64_t kBlockBytes = 0x10000u;

uint64_t align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1u) / alignment * alignment;
}

// More than any tiling of the whole allocation needs: 256 texels cover a 64 KiB block's largest edge
// and 32 slices its depth, a mip chain at most doubles a level, and a texel is at most 16 bytes.
void add_image(DispatchWrites& writes, const DecodedImageDescriptor& image) {
    Gen5ImageFormatInfo format;
    const uint64_t texel_bytes = gen5_image_format(image.format, &format)
                                     ? std::max<uint64_t>(1u, format.bytes_per_block)
                                     : 16u;
    const uint64_t slices = uint64_t(image.base_array) + std::max(1u, image.depth);
    const uint64_t slice = align_up(std::max(1u, image.width), 256u) *
                           align_up(std::max(1u, image.height), 256u) * texel_bytes *
                           std::max(1u, image.sample_count);
    const bool is_3d = image.type == 10u;
    const uint64_t levels = image.max_mip || image.last_level ? 2u : 1u;
    const uint64_t bytes = levels * slice * (is_3d ? align_up(slices, 32u) : slices);
    writes.ranges.push_back({image.base, bytes});
    if (image.metadata_addr)
        writes.ranges.push_back({image.metadata_addr, align_up(bytes / 256u, kBlockBytes)});
}

bool add_buffer(DispatchWrites& writes, const SrtUse& use) {
    if (use.table_record_count) return false;   // the GPU selects the descriptor
    const DecodedBufferDescriptor buffer = decode_buffer_descriptor(use.v4.data());
    const uint64_t bytes =
        buffer.stride ? uint64_t(buffer.stride) * buffer.num_records : uint64_t(buffer.num_records);
    if (bytes) writes.ranges.push_back({buffer.base, bytes});
    return true;
}

// s_branch, the s_cbranch_* family and its debug forms, but for s_cbranch_cdbgsys (0x17): no system
// debugger is ever attached, so it falls through.
bool branches(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOPP &&
           ((in.opcode >= 0x02u && in.opcode <= 0x09u && in.opcode != 0x03u) ||
            (in.opcode >= 0x18u && in.opcode <= 0x1au));
}

// Whether the walk reached every instruction the program can run: a branch or a jump may lead past the
// end of the decoded prefix, to stores nobody has seen.
bool walk_is_closed(const std::vector<Rdna2Inst>& decoded) {
    std::unordered_set<uint32_t> starts;
    for (const Rdna2Inst& in : decoded) starts.insert(in.pc);
    return !decoded.empty() && std::ranges::all_of(decoded, [&](const Rdna2Inst& in) {
        return in.fmt != Rdna2Format::Unknown && in.len_dwords &&
               !rdna2_escapes_decoded_effects(in) &&
               (!branches(in) ||
                starts.contains(in.pc + in.len_dwords + static_cast<uint32_t>(in.simm16)));
    });
}
}   // namespace

DispatchWrites possible_dispatch_writes(const std::vector<Rdna2Inst>& decoded,
                                        const std::vector<SrtUse>& uses) {
    DispatchWrites writes;
    writes.complete = walk_is_closed(decoded);
    std::unordered_multimap<uint32_t, const SrtUse*> by_pc;
    for (const SrtUse& use : uses) by_pc.emplace(use.use_pc, &use);
    for (const Rdna2Inst& in : decoded) {
        if (in.fmt == Rdna2Format::DS) writes.gds |= in.ds_gds;
        if (!rdna2_instruction_may_write_memory(in)) continue;
        bool known = false;
        const auto [first, last] = by_pc.equal_range(in.pc);
        for (auto it = first; it != last; ++it) {
            const SrtUse& use = *it->second;
            if (use.kind == 0 && in.fmt == Rdna2Format::MIMG) {
                add_image(writes, decode_image_descriptor(use.t8.data()));
                known = true;
            } else if (use.kind == 1 &&
                       (in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF)) {
                known = add_buffer(writes, use);
                if (!known) break;
            }
        }
        writes.complete &= known;
    }
    return writes;
}

namespace {
// Calls `visit(base, bytes)` for each piece of guest memory a resource names.
template <typename Visit>
void for_each_range(const ShaderResource& resource, Visit&& visit) {
    if (resource.table_entries.empty()) {
        if (resource.gpu_addr) visit(resource.gpu_addr, gpu_capture_resource_footprint(resource));
        return;
    }
    for (const auto& entry : resource.table_entries)
        if (entry.gpu_addr) visit(entry.gpu_addr, uint64_t(entry.size));
}
}   // namespace

DispatchWrites possible_dispatch_writes(const ShaderResourceTable& table) {
    DispatchWrites writes;
    writes.complete = !table.stores_by_address;
    for (const ShaderResource& resource : table.resources) {
        if (resource.binding == kComputeInternalGdsBinding) writes.gds = true;
        if (resource.cls == ResourceClass::Texture || resource.host_data || resource.guest_table)
            continue;
        for_each_range(resource, [&](uint64_t base, uint64_t bytes) {
            writes.ranges.push_back({base, bytes});
        });
    }
    return writes;
}

void ProducerTaint::failed(const DispatchWrites& writes, TaintOrigin origin) {
    if (!writes.complete) failed_unknown(origin);
    if (writes.gds && !std::exchange(gds_, true)) gds_origin_ = origin;
    for (const GuestByteRange& range : writes.ranges) add(range.base, range.bytes, origin);
}

void ProducerTaint::failed_unknown(TaintOrigin origin) {
    if (!std::exchange(unknown_, true)) unknown_origin_ = origin;
}

void ProducerTaint::executed(const ShaderResourceTable* table,
                             const std::vector<GuestByteRange>& folded) {
    if (!table || unknown_ || empty()) return;
    std::optional<TaintOrigin> input;
    const auto read = [&](uint64_t base, uint64_t bytes) {
        if (input) return;
        if (const Stale* stale = find(base, bytes)) input = stale->origin;
    };
    for (const GuestByteRange& range : folded) read(range.base, range.bytes);
    for (const ShaderResource& resource : table->resources) {
        if (input) break;
        if (resource.binding == kComputeInternalGdsBinding && gds_) input = gds_origin_;
        // A resource with host_data is a copy of the guest bytes at gpu_addr. One that carries guest
        // pointers brings along whatever they point to, which the table does not name. The guest
        // memory table is all of memory, under addresses that are not the guest's.
        if (!resource.guest_table) for_each_range(resource, read);
        const bool follows_pointers = resource.guest_table ||
                                      resource.indirect_buffer_contract_tag ||
                                      resource.indirect_pointer_relocation.proof_schema;
        if (follows_pointers && !input && !stale_.empty()) input = stale_.begin()->second.origin;
    }
    if (input) failed(possible_dispatch_writes(*table), *input);
}

void ProducerTaint::copied(uint64_t source, uint64_t destination, uint64_t bytes, bool source_gds,
                           bool destination_gds) {
    if (unknown_) return;
    const Stale* stale = source_gds ? nullptr : find(source, bytes);
    if (source_gds ? !gds_ : !stale) return;
    const TaintOrigin origin = stale ? stale->origin : gds_origin_;
    if (!destination_gds)
        add(destination, bytes, origin);
    else if (!std::exchange(gds_, true))
        gds_origin_ = origin;
}

std::optional<TaintOrigin> ProducerTaint::stale_origin(uint64_t base, uint64_t bytes) const {
    if (unknown_) return unknown_origin_;
    const Stale* stale = find(base, bytes);
    return stale ? std::optional(stale->origin) : std::nullopt;
}

void ProducerTaint::add(uint64_t base, uint64_t bytes, TaintOrigin origin) {
    if (!bytes) return;
    uint64_t end = base > UINT64_MAX - bytes ? UINT64_MAX : base + bytes;
    auto it = stale_.upper_bound(end);
    while (it != stale_.begin()) {
        auto before = std::prev(it);
        // Ranges that only touch join when they have the same origin; overlapping ones always.
        if (before->second.end < base || ((before->second.end == base || before->first == end) &&
                                          before->second.origin != origin)) {
            if (before->first != end) break;
            it = before;
            continue;
        }
        base = std::min(base, before->first);
        end = std::max(end, before->second.end);
        origin = before->second.origin;
        it = stale_.erase(before);
    }
    stale_.emplace(base, Stale{end, origin});
}

const ProducerTaint::Stale* ProducerTaint::find(uint64_t base, uint64_t bytes) const {
    if (!bytes) return nullptr;
    const uint64_t end = base > UINT64_MAX - bytes ? UINT64_MAX : base + bytes;
    if (const auto after = stale_.lower_bound(end); after != stale_.begin())
        if (const Stale& range = std::prev(after)->second; range.end > base) return &range;
    for (const auto& [start, stale] : stale_)
        if (guest_memory_topology_relation(base, bytes, start, stale.end - start) ==
            GuestMemoryTopologyRelation::Overlap)
            return &stale;
    return nullptr;
}

namespace {
thread_local GuestReadLog* t_read_log = nullptr;
}   // namespace

GuestReadLog::GuestReadLog() : outer_(std::exchange(t_read_log, this)) {}
GuestReadLog::~GuestReadLog() {
    t_read_log = outer_;
}
void GuestReadLog::note(uint64_t base, uint64_t bytes) {
    if (t_read_log) t_read_log->ranges.push_back({base, bytes});
}

void note_indirect_launch_skipped(const ProducerTaint& taint, uint64_t arguments, bool draw,
                                  uint64_t submit) {
    const auto origin = taint.stale_origin(arguments, sizeof(uint32_t));
    const uint64_t program = origin ? origin->program : 0;
    static std::mutex mutex;
    static std::map<std::pair<uint64_t, bool>, uint64_t> counts;
    uint64_t count = 0;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        count = ++counts[{program, draw}];
    }
    if (!std::has_single_bit(count)) return;
    std::fprintf(
        stderr,
        "[agc] indirect %s skipped #%llu: program 0x%llx did not run and %s (args=0x%llx "
        "submit=%llu)\n",
        draw ? "draw" : "dispatch", static_cast<unsigned long long>(count),
        static_cast<unsigned long long>(program),
        taint.unknown() ? "may have written anything" : "its outputs lead to the arguments",
        static_cast<unsigned long long>(arguments), static_cast<unsigned long long>(submit));
}
}   // namespace prosper::gpu
