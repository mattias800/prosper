// Which guest bytes a submit's failed dispatches may have left stale.
//
// An indirect dispatch or draw whose arguments a failed dispatch should have written must not launch:
// the counts are whatever was there before. One whose arguments nothing failed wrote is unaffected.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

namespace prosper::gpu {
struct SrtUse;

struct GuestByteRange {
    uint64_t base = 0;
    uint64_t bytes = 0;
};

// Upper bound of what one dispatch may write. `complete` is false when a write has no known target.
struct DispatchWrites {
    std::vector<GuestByteRange> ranges;
    bool gds = false;
    bool complete = false;
};

// From the program and the descriptors its instructions use, for a program prosper cannot translate.
DispatchWrites possible_dispatch_writes(const std::vector<Rdna2Inst>& decoded,
                                        const std::vector<SrtUse>& uses);
// From the resource table of a translated program: every resource that is not a sampled texture.
DispatchWrites possible_dispatch_writes(const ShaderResourceTable& table);

// While alive, collects the guest bytes the descriptor fold reads on this thread: descriptors and
// constants that realization folds in, which no resource of the table names.
class GuestReadLog {
public:
    GuestReadLog();
    ~GuestReadLog();
    GuestReadLog(const GuestReadLog&) = delete;
    GuestReadLog& operator=(const GuestReadLog&) = delete;
    static void note(uint64_t base, uint64_t bytes);

    std::vector<GuestByteRange> ranges;

private:
    GuestReadLog* outer_;
};

// Collects the writes of a dispatch that realization refuses. `only`: refuse it on purpose, before the
// translation, because the caller will not run it and just wants to know what it would have written.
struct DispatchWriteProbe {
    bool only = false;
    DispatchWrites writes;
};

// The operation that failed first, for the log: a program's address, or 0 for anything else.
struct TaintOrigin {
    uint64_t program = 0;
    bool operator==(const TaintOrigin&) const = default;
};

class ProducerTaint {
public:
    // A dispatch did not run.
    void failed(const DispatchWrites& writes, TaintOrigin origin);
    // Something of unknown effect did not run: nothing after it can be trusted.
    void failed_unknown(TaintOrigin origin = {});
    void failed_range(uint64_t base, uint64_t bytes) { add(base, bytes, {}); }
    // A dispatch ran. If it may have read stale bytes, what it wrote is stale as well. `folded`:
    // GuestReadLog::ranges of its realization.
    void executed(const ShaderResourceTable* table, const std::vector<GuestByteRange>& folded);
    void copied(uint64_t source, uint64_t destination, uint64_t bytes, bool source_gds,
                bool destination_gds);
    // Aliases of the same physical memory count, where the mapping table can tell.
    bool may_be_stale(uint64_t base, uint64_t bytes) const {
        return stale_origin(base, bytes).has_value();
    }
    std::optional<TaintOrigin> stale_origin(uint64_t base, uint64_t bytes) const;
    bool empty() const { return !unknown_ && !gds_ && stale_.empty(); }
    bool unknown() const { return unknown_; }

private:
    struct Stale {
        uint64_t end = 0;
        TaintOrigin origin;
    };
    void add(uint64_t base, uint64_t bytes, TaintOrigin origin);
    // By address, or as another mapping of the same memory where the mapping table can tell.
    const Stale* find(uint64_t base, uint64_t bytes) const;

    std::map<uint64_t, Stale> stale_;   // disjoint, by base
    bool gds_ = false;
    bool unknown_ = false;
    TaintOrigin gds_origin_, unknown_origin_;
};

// Says which failed program an indirect launch was skipped for, at powers of two per program.
void note_indirect_launch_skipped(const ProducerTaint& taint, uint64_t arguments, bool draw,
                                  uint64_t submit);
}   // namespace prosper::gpu
