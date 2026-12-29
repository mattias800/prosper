#pragma once

// rdna2_raw_wide_lifetime.hpp -- where the words of a raw wide scalar load go: which reads and writes
// end each loaded word, and whether its bytes are needed as numbers. For rdna2_raw_wide_data.cpp.

#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_pc_index.hpp"
#include "gpu/recompiler/rdna2_whole_lane_vgprs.hpp"
#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace prosper::gpu {

struct RawWideState {
    size_t index;
    uint16_t live;
};

// The VGPR lanes that hold scalar words and nothing else: `v_writelane_b32 vN, sX, 3` saves a word
// and `v_readlane_b32 sY, vN, 3` brings it back. A compiler that runs out of SGPRs parks descriptors
// there. The dispatch fold follows the word through the lane, so the two are copies and not readers.
// A register whose lanes something else can observe (find_whole_lane_vgprs) has no slots here.
class ScalarSpillSlots {
public:
    static constexpr size_t kMax = 512;
    // Of: the registers whose lanes nothing else looks at, or every register. The second is for whoever
    // follows values only: a saved word comes back unchanged however else the register is read.
    enum class Of : uint8_t { UnobservedRegisters, EveryRegister };
    ScalarSpillSlots(const std::vector<Rdna2Inst>& ins, WaveWidth width,
                     Of of = Of::UnobservedRegisters) {
        // At an unknown width a register must qualify at both, and lanes 32 and up have two meanings.
        lanes_ = width == WaveWidth::Wave64 ? 64 : 32;
        std::set<int> observed;
        const bool any = of == Of::EveryRegister;
        if (!any && width != WaveWidth::Wave32) observed = find_whole_lane_vgprs(ins, 64);
        if (!any && width != WaveWidth::Wave64) observed.merge(find_whole_lane_vgprs(ins, 32));
        for (const Rdna2Inst& in : ins)
            if (is_save(in) && constant_lane(in) && !observed.contains(in.dst.value) &&
                index_.size() < kMax)
                index_.try_emplace({in.dst.value, in.src[1].value}, index_.size());
    }
    static bool is_save(const Rdna2Inst& in) {
        return in.fmt == Rdna2Format::VOP3 && in.opcode == 0x361u;
    }
    static bool is_reload(const Rdna2Inst& in) {
        return in.fmt == Rdna2Format::VOP3 && in.opcode == 0x360u;
    }
    // The slot that a save or a reload names.
    std::optional<size_t> slot(const Rdna2Inst& in) const {
        if (!constant_lane(in)) return std::nullopt;
        const auto found =
            index_.find({is_save(in) ? in.dst.value : in.src[0].value, in.src[1].value});
        if (found == index_.end()) return std::nullopt;
        return found->second;
    }
    // Calls `fn` with every slot in the lanes of `vgpr`.
    template <typename Fn>
    void for_each_slot_of(int vgpr, Fn&& fn) const {
        for (auto it = index_.lower_bound({vgpr, 0}); it != index_.end() && it->first.first == vgpr;
             ++it)
            fn(it->second);
    }

private:
    bool constant_lane(const Rdna2Inst& in) const {
        return in.src[1].kind == OperandKind::InlineInt && in.src[1].value >= 0 &&
               in.src[1].value < lanes_;
    }
    int lanes_ = 32;
    std::map<std::pair<int, int>, size_t> index_;
};

// One load's live words, tracked along every direct branch until overwrite or exit. An uncertain
// control edge or ordinary scalar read is a refusal to replace those words with zero. This does
// not certify descriptor provenance; resource resolution still decides whether a consumer works.
class RawWideLifetime {
public:
    // The first instruction that stopped each walk, for diagnostics only (#4499). A walk that
    // reports only "failed" makes every widening of it a guess: three different follow-ups hide
    // behind one `needs-backing=1`. Never read by the classification itself.
    struct Blocker {
        uint32_t pc = UINT32_MAX;
        const char* kind = "none";
    };
    const Blocker& backing_blocker() const { return backing_blocker_; }
    const Blocker& numeric_blocker() const { return numeric_blocker_; }

    // `width`: what the caller knows of the launch. With 64 lanes a compare or a carry-out into a
    // register pair writes both words; otherwise it may write only the low word, so the high word of a
    // recycled pair has to be assumed to still hold what was loaded. With 32 lanes a mask operand
    // reads one word; otherwise it may read two. Both only ever remove marks, so a load a known
    // width calls numeric is numeric at an unknown one.
    // `shared_slots`: one map for all loads of a program, filled by the first that needs it.
    RawWideLifetime(const std::vector<Rdna2Inst>& instructions,
                    const std::unordered_map<uint32_t, size_t>& pc_indices, size_t load_index,
                    uint32_t word_count, WaveWidth width = WaveWidth::Unknown,
                    std::optional<ScalarSpillSlots>* shared_slots = nullptr)
        : ins(instructions), by_pc(pc_indices), start(load_index),
          first(instructions[load_index].dst.value), words(word_count), width_(width),
          shared_slots_(shared_slots) {}

    bool requires_backing() const;

    bool has_numeric_reader_or_uncertain_path() const;

    bool has_reader_after_bypassed_load(size_t entry) const;

private:
    const std::vector<Rdna2Inst>& ins;
    const std::unordered_map<uint32_t, size_t>& by_pc;
    size_t start;
    int first;
    uint32_t words;
    WaveWidth width_;
    std::optional<ScalarSpillSlots>* shared_slots_;
    mutable Blocker backing_blocker_, numeric_blocker_;

    // MAY live words at each instruction BEFORE its reads/writes. Each state names physical
    // destination words, not derived arithmetic: the bypass question is whether this load's
    // definition itself joins a pre-load definition. Reads do not end that lifetime; complete
    // physical overwrites do. Branches (including loops) propagate to a fixed point.
    bool loaded_words_at_instructions(std::vector<uint16_t>& live_at) const;

    // Whether every execution of this load reads the same bytes: an immediate offset from a base
    // pair that no instruction ever writes, in a program that cannot write guest memory at all.
    // Deliberately whole-program and path-insensitive -- being wrong about "same" would hand a
    // later iteration an earlier iteration's descriptor. A register SOFFSET never qualifies,
    // whatever its value: the offset is exactly what a loop changes.
    //
    // "No instruction ever writes" is only as good as the writer inventory, so everything that
    // inventory is known not to see through refuses outright, wherever it sits in the program:
    // rdna2_may_write_unnamed_register_or_leave_cfg (calls, indirect transfers, subvector loops,
    // M0-relative moves other than s_movrels_b32) and any SMEM instruction other than a plain
    // load. s_movrels_b32 reads through M0 and cannot change the base pair, so it is not on this
    // list; the walks see its read range instead. That is the known list, not a
    // proof of completeness; an instruction for_each_scalar_write misreports and this does not
    // name would be a hole here.
    bool replay_observes_same_bytes() const;

    std::bitset<128> saved_exec_masks_at_load() const;

    bool overlaps(int base, uint32_t width, uint16_t live) const;

    uint32_t source_width(const Rdna2Inst& in, uint32_t source) const;

    static bool descriptor_source(const Rdna2Inst& in, uint32_t source) {
        if (in.fmt == Rdna2Format::MIMG) return source == 1 || source == 2;
        if (in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF) return source == 1;
        return in.fmt == Rdna2Format::SMEM && in.opcode >= 8u && source == 0;
    }

    bool reads_data(const Rdna2Inst& in, uint16_t live) const;

    uint16_t kill_written_words(const Rdna2Inst& in, uint16_t live) const;

    bool enqueue_successors(const Rdna2Inst& in, size_t index, uint16_t live,
                            std::vector<RawWideState>& pending) const;
};

}   // namespace prosper::gpu
