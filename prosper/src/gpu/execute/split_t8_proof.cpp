#include <algorithm>
#include "gpu/execute/split_t8_proof.hpp"
#include "gpu/agc/agc_shader_layout.hpp"

#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/sopp_cfg.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_launch_vgprs.hpp"
#include "gpu/recompiler/rdna2_parked_mask_reloads.hpp"
#include "gpu/texture/tile.hpp"

#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace prosper::gpu {

// A split image descriptor needs a stronger proof than the scalar fold's linear walk. In
// particular, a conditional branch can skip one of two adjacent loads while the walk still sees
// both. A load's pointer is either an untouched launch value or two words of another such load, and
// that chain is held to the same proof. Computed pointers and SOFFSETs stay unresolved.
//
// The proof is a forward must-dataflow over the program's CFG, not a scan of index ranges. Every
// SGPR carries a tag: the entry value of that register, word k of the scalar load at instruction i,
// or unknown. A load at a constant offset tags its destination words, s_mov_b32 and s_mov_b64 copy
// tags, any other possible write makes the register unknown, and a join keeps a tag only where
// every incoming path agrees. The consumer is admitted only if, on EVERY path that reaches it
// (including a later loop iteration), each descriptor word still carries the tag of the load word
// the linear fold read. That one condition covers what interval scans kept missing: a path that
// skips a load or a copy, a loop that replays a copy after its source changed, and a loop path
// that leaves the lexical loop body to rewrite a register (#4203/#4214/#4218 reviews).
//
// The loaded BYTES must also be the ones the CPU snapshot read, so no instruction from which the
// consumer is reachable may write guest memory. One narrower contract is kept from the interval
// proof, because no title evidence needs it relaxed: only a pointer register that was never written
// counts as entry-rooted (a copy, even of itself, drops that identity). A producer load inside a loop
// is admitted: Onimusha's pixel programs load their T#s in the loop that samples them. A loop that re-runs a COPY is admitted when the copied
// word still carries the same load tag, since a copy captures bits.
namespace {

constexpr int kSgprs = 106;
// A pointer may also travel in VCC, which a descriptor cannot.
constexpr int kTracked = 108;
constexpr uint64_t kUnknown = ~0ull;
// A lane slot, or a register above those a launch fills, that no instruction has written yet. A
// compiler loads and spills only in the blocks that need the value, and a path around them reaches
// the use with whatever the register held: nothing can depend on that word, so it agrees with every
// other path's. CONFIDENCE: HIGH (Ninja Gaiden 4's material programs load their T#s behind one test
// and use them behind another).
constexpr uint64_t kNeverWritten = ~0ull - 1u;
constexpr uint64_t kEntryBit = 1ull << 63;

// s_buffer_load_dword to s_buffer_load_dwordx16.
bool buffer_load(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SMEM && in.opcode >= 8u && in.opcode <= 12u;
}

// The words a load reads through: a pointer, or a buffer descriptor.
uint32_t base_words(const Rdna2Inst& in) {
    return buffer_load(in) ? 4u : 2u;
}

// s_load_dword/x2/x4/x8/x16 (opcodes 0 to 4) at an address known from the encoding and the pointer,
// and the same through a buffer descriptor (opcodes 8 to 12).
bool constant_offset_load(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SMEM && (in.opcode <= 4u || buffer_load(in)) &&
           in.dst.kind == OperandKind::SGPR && in.src[0].kind == OperandKind::SGPR &&
           ((in.words[1] >> 25u) & 0x7fu) == 125u && static_cast<int32_t>(in.literal) >= 0 &&
           (!buffer_load(in) || (in.literal & 3u) == 0u) && in.dst.value >= 0 &&
           in.src[0].value >= 0 && in.src[0].value + static_cast<int>(base_words(in)) <= kTracked;
}

uint32_t load_width(const Rdna2Inst& in) {
    return 1u << (in.opcode & 7u);
}

uint64_t load_tag(size_t producer, uint32_t word) {
    return (static_cast<uint64_t>(producer) << 8u) | word;
}

constexpr uint32_t kSmemGl1Inv = 0x1fu, kSmemDcacheInv = 0x20u;

// The SOP1 opcodes at or above 0x20 that RDNA2 defines and whose SGPR writes their operands name:
// the s_*_saveexec_b64/b32 and s_*_wrexec forms (0x24-0x2b, 0x37-0x47), s_quadmask (0x2c/0x2d),
// s_movrels (0x2e/0x2f: its READ is M0-relative) and s_abs_i32 (0x34). The escapes (PC transfers,
// s_movreld_*, s_movrelsd_2_b32) are decided before this. A reserved encoding in that range (0x23,
// 0x32, 0x33, 0x35, 0x36, 0x48, 0x4a and up) has no defined effect, so it stays a write of every
// SGPR rather than of its SDST pair (fail-closed, #4712 review).
bool sop1_high_opcode_names_its_writes(uint32_t opcode) {
    return (opcode >= 0x24u && opcode <= 0x2fu) || opcode == 0x34u ||
           (opcode >= 0x37u && opcode <= 0x47u);
}

}   // namespace

// What the proof knows from the code bytes alone, for one (consumer pc, T# base, producer pcs). The
// address-dependent half -- which word of each producer the CPU snapshot read, and whether a known
// image-write footprint misses those bytes -- is checked per call against this.
struct SplitT8Structure {
    bool ok = false;
    // Every dword the analysis read, including tail blocks past the first s_endpgm. The decoded
    // program a cache hangs off is validated only up to that s_endpgm, so a hit must re-check these.
    std::vector<uint32_t> analysed;
    std::array<uint64_t, 8> tags_at_use{};   // the meet-over-paths tag of each descriptor word
    // A load the descriptor depends on: the ones that supply its words, then the ones that supply
    // the pointers those loads read through, up to a pointer the program was launched with.
    struct Load {
        size_t index = 0;   // instruction index: the tag's producer field
        uint32_t pc = 0;
        uint32_t width = 0;
        uint32_t literal = 0;
        uint32_t through =
            2;   // words it reads through: a pointer's two, a buffer descriptor's four
        int entry_reg = -1;   // the untouched entry registers it reads through, or
        size_t parent = 0;   // the load whose words from `parent_word` on they are
        uint32_t parent_word = 0;
    };
    std::vector<Load> loads;
    std::array<size_t, 8> lanes{};   // indices into `loads`
    struct Writer {
        uint32_t pc = 0;
        bool image = false;
    };
    std::vector<Writer> writers_before_use;   // every reachable memory writer the use can follow
};

struct SplitT8ProofCache {
    struct Key {
        uint32_t use_pc = 0;
        int tbase = 0;
        std::array<uint32_t, 8> source_pc{};
        bool operator==(const Key&) const = default;
    };
    struct KeyHash {
        size_t operator()(const Key& k) const {
            uint64_t h = 0xCBF29CE484222325ULL ^ k.use_pc ^ (static_cast<uint64_t>(k.tbase) << 32u);
            for (uint32_t pc : k.source_pc) h = (h ^ pc) * 0x100000001B3ULL;
            return static_cast<size_t>(h);
        }
    };
    std::mutex mutex;
    std::unordered_map<Key, std::shared_ptr<const SplitT8Structure>, KeyHash> entries;
};

std::shared_ptr<SplitT8ProofCache> make_split_t8_proof_cache() {
    return std::make_shared<SplitT8ProofCache>();
}

namespace {

std::shared_ptr<const SplitT8Structure> analyze_split_t8(const uint32_t* code, size_t dwords,
                                                         uint32_t use_pc, int tbase,
                                                         const std::array<uint32_t, 8>& source_pc) {
    auto result = std::make_shared<SplitT8Structure>();
    result->analysed.assign(code, code + dwords);
    std::vector<Rdna2Inst> full;
    rdna2_walk(code, dwords, full);
    if (full.empty() || !full.back().is_end ||
        !rdna2_append_closed_tail_blocks(code, dwords, full) || has_indirect_control_flow(full))
        return result;
    std::unordered_map<uint32_t, size_t> by_pc;
    for (size_t i = 0; i < full.size(); ++i) {
        if (full[i].fmt == Rdna2Format::Unknown || !full[i].len_dwords ||
            !by_pc.emplace(full[i].pc, i).second)
            return result;
    }
    const auto use_it = by_pc.find(use_pc);
    if (use_it == by_pc.end()) return result;
    const size_t use = use_it->second;
    constexpr size_t no_edge = SIZE_MAX;
    std::vector<std::array<size_t, 2>> edges(full.size());
    for (size_t i = 0; i < full.size(); ++i) {
        edges[i] = {no_edge, no_edge};
        const auto& in = full[i];
        if (in.is_end) continue;
        // The debug conditional branches have different predicates, and an indirect transfer
        // has no statically enumerable successor. Decline rather than treating either as fallthrough.
        if (in.fmt == Rdna2Format::SOPP && in.opcode >= 0x17 && in.opcode <= 0x1a) return result;
        // s_subvector_loop_begin/end (SOPK 0x1b/0x1c) branch by their SIMM16, which this CFG does
        // not model.
        if (in.fmt == Rdna2Format::SOPK && (in.opcode == 0x1b || in.opcode == 0x1c)) return result;
        if (sopp_is_branch(in)) {
            const int64_t target = sopp_branch_target(in);
            if (target < 0 || target > UINT32_MAX) return result;
            const auto branch = by_pc.find(static_cast<uint32_t>(target));
            if (branch == by_pc.end()) return result;
            edges[i][0] = branch->second;
            if (sopp_is_unconditional_branch(in)) continue;
            if (i + 1 >= full.size()) return result;
            edges[i][1] = i + 1;
        } else if (i + 1 < full.size()) {
            edges[i][0] = i + 1;
        }
    }
    auto may_write = [&](const Rdna2Inst& in, int reg) {
        // Unknown relative SGPR destinations cannot be excluded by comparing the decoded base. The
        // shared list names exactly those (s_movreld_*, s_movrelsd_2_b32, PC transfers, calls); an
        // s_*_saveexec form writes only its named destination and EXEC, and falls through below.
        if (rdna2_escapes_decoded_effects(in)) return true;
        if (in.fmt == Rdna2Format::SOP1 && in.opcode >= 0x20u &&
            !sop1_high_opcode_names_its_writes(in.opcode))
            return true;
        // Compares and the short carry forms write VCC without naming it.
        if (reg >= kSgprs &&
            (in.fmt == Rdna2Format::VOPC ||
             (in.fmt == Rdna2Format::VOP2 && in.opcode >= 0x28u && in.opcode <= 0x2au)))
            return true;
        // A plain B32 move writes only its named word. Treating it as a pair incorrectly
        // clobbers the adjacent destination while assembling a T# one lane at a time.
        if (in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB32 &&
            in.dst.kind == OperandKind::SGPR)
            return in.dst.value == reg;
        // v_readfirstlane_b32 (VOP1 0x02) and v_readlane_b32 (VOP3 0x360) write the SGPR their
        // VDST field names, which the decoder carries as a VGPR operand. 0x182 is the VOP3 slot of
        // v_readfirstlane; gfx1030 has no such encoding, so it is refused the same way rather than
        // trusted to be absent.
        if (((in.fmt == Rdna2Format::VOP1 && in.opcode == 0x02u) ||
             (in.fmt == Rdna2Format::VOP3 && (in.opcode == 0x360u || in.opcode == 0x182u))) &&
            in.dst.kind == OperandKind::VGPR)
            return in.dst.value == reg;
        auto overlaps = [reg](const Operand& dst, uint32_t width) {
            return dst.kind == OperandKind::SGPR && reg >= dst.value &&
                   static_cast<uint32_t>(reg - dst.value) < width;
        };
        uint32_t width = 2; // conservative for ordinary scalar and vector-carry pair writes
        // A 32-bit SOP2 result is one SGPR: counting a neighbour overlapped a pointer register
        // that sat directly above an unrelated scalar add and refused a split T# for nothing.
        if (in.fmt == Rdna2Format::SOP2 && in.dst.kind == OperandKind::SGPR)
            width = rdna2_sop2_dest_dwords(in.opcode);
        if (in.fmt == Rdna2Format::SMEM) {
            switch (in.opcode & 7u) {
                case 0: width = 1; break;
                case 1: width = 2; break;
                case 2: width = 4; break;
                case 3: width = 8; break;
                case 4: width = 16; break;
                default: return true;
            }
        }
        return overlaps(in.dst, width) || overlaps(in.sdst, 2);
    };

    // The SGPRs, then the lane slots that some instruction fills and some instruction reads back.
    std::map<std::pair<int, int>, size_t> slots;
    for (const Rdna2Inst& in : full)
        if (const auto slot = writes_lane(in) ? fixed_lane(in) : std::nullopt)
            slots.emplace(*slot, kTracked + slots.size());
    using State = std::vector<uint64_t>;
    auto transfer = [&](size_t i, State& s) {
        const Rdna2Inst& in = full[i];
        if (constant_offset_load(in)) {
            for (uint32_t k = 0; k < load_width(in); ++k) {
                const int reg = in.dst.value + static_cast<int>(k);
                if (reg >= kTracked) break;
                s[static_cast<size_t>(reg)] = load_tag(i, k);
            }
            return;
        }
        if (in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB32 &&
            in.dst.kind == OperandKind::SGPR && in.dst.value >= 0 && in.dst.value < kSgprs) {
            const bool from_sgpr = in.src[0].kind == OperandKind::SGPR &&
                                   in.src[0].value >= 0 && in.src[0].value < kSgprs;
            const uint64_t tag = from_sgpr ? s[static_cast<size_t>(in.src[0].value)] : kUnknown;
            s[static_cast<size_t>(in.dst.value)] = (tag & kEntryBit) ? kUnknown : tag;
            return;
        }
        if (in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB64 &&
            in.dst.kind == OperandKind::SGPR && in.src[0].kind == OperandKind::SGPR &&
            in.dst.value >= 0 && in.dst.value + 1 < kSgprs && in.src[0].value >= 0 &&
            in.src[0].value + 1 < kSgprs) {
            // The pairs may overlap: the source is read first.
            const auto from = static_cast<size_t>(in.src[0].value);
            const std::array<uint64_t, 2> tags{s[from], s[from + 1u]};
            for (size_t k = 0; k < 2; ++k)
                s[static_cast<size_t>(in.dst.value) + k] =
                    (tags[k] & kEntryBit) ? kUnknown : tags[k];
            return;
        }
        const auto lane = fixed_lane(in);
        const auto slot = lane ? slots.find(*lane) : slots.end();
        if (writes_lane(in) && slot != slots.end()) {
            // The lane is written whatever EXEC says. No other word changes.
            const Operand& word = in.src[0];
            const bool from_sgpr =
                word.kind == OperandKind::SGPR && word.value >= 0 && word.value < kSgprs;
            const uint64_t tag = from_sgpr ? s[static_cast<size_t>(word.value)] : kUnknown;
            s[slot->second] = (tag & kEntryBit) ? kUnknown : tag;
            return;
        }
        if (reads_lane(in) && slot != slots.end()) {
            s[static_cast<size_t>(in.dst.value)] = s[slot->second];
            return;
        }
        for (int reg = 0; reg < kTracked; ++reg)
            if (may_write(in, reg)) s[static_cast<size_t>(reg)] = kUnknown;
        // A write of the vector register takes the words in its lanes with it.
        const bool swaps = in.fmt == Rdna2Format::VOP1 && in.opcode == 0x65u;   // v_swap_b32
        const bool any_vgpr =
            swaps || rdna2_escapes_decoded_effects(in) || rdna2_writes_m0_relative_vgpr(in);
        if (slots.empty() ||
            (!any_vgpr && (in.dst.kind != OperandKind::VGPR || rdna2_lane_read_writes_sgpr(in))))
            return;
        const int end = in.dst.value + static_cast<int>(rdna2_vgpr_write_count(in));
        // No program can know the word one numbered lane has of an interpolated input: the hardware
        // chooses which pixels share a wave. It is as good as none.
        const uint64_t left = in.fmt == Rdna2Format::VINTRP ? kNeverWritten : kUnknown;
        for (const auto& [spilled, at] : slots)
            if (any_vgpr || (spilled.first >= in.dst.value && spilled.first < end)) s[at] = left;
    };

    // in_state[i] is the meet over every path from entry to instruction i.
    std::vector<State> in_state(full.size(), State(kTracked + slots.size(), kUnknown));
    std::vector<uint8_t> reached(full.size());
    for (int reg = 0; reg < kTracked; ++reg)
        in_state[0][static_cast<size_t>(reg)] = reg >= kLaunchScalarsEnd && reg < kSgprs
                                                    ? kNeverWritten
                                                    : kEntryBit | static_cast<uint64_t>(reg);
    for (size_t slot = kTracked; slot < in_state[0].size(); ++slot)
        in_state[0][slot] = kNeverWritten;
    reached[0] = 1;
    std::vector<size_t> worklist{0};
    std::vector<uint8_t> queued(full.size());
    queued[0] = 1;
    while (!worklist.empty()) {
        const size_t at = worklist.back();
        worklist.pop_back();
        queued[at] = 0;
        State out = in_state[at];
        transfer(at, out);
        for (size_t next : edges[at]) {
            if (next == no_edge) continue;
            bool changed = false;
            if (!reached[next]) {
                in_state[next] = out;
                reached[next] = 1;
                changed = true;
            } else {
                // Words only ever fall, from never written to a tag to unknown, so this terminates.
                for (size_t reg = 0; reg < out.size(); ++reg) {
                    uint64_t& word = in_state[next][reg];
                    if (word == kUnknown || word == out[reg] || out[reg] == kNeverWritten) continue;
                    word = word == kNeverWritten ? out[reg] : kUnknown;
                    changed = true;
                }
            }
            if (changed && !queued[next]) {
                queued[next] = 1;
                worklist.push_back(next);
            }
        }
    }
    if (!reached[use]) return result;
    for (int lane = 0; lane < 8; ++lane)
        result->tags_at_use[static_cast<size_t>(lane)] =
            in_state[use][static_cast<size_t>(tbase) + static_cast<size_t>(lane)];

    // The index in `loads` of the load at `index`, or none when it cannot be followed.
    const auto add_load = [&](size_t index) -> std::optional<size_t> {
        for (size_t i = 0; i < result->loads.size(); ++i)
            if (result->loads[i].index == index) return i;
        const Rdna2Inst& in = full[index];
        if (!constant_offset_load(in) || !reached[index]) return std::nullopt;
        SplitT8Structure::Load load;
        load.index = index;
        load.pc = in.pc;
        load.width = load_width(in);
        load.literal = in.literal;
        load.through = base_words(in);
        result->loads.push_back(load);
        return result->loads.size() - 1u;
    };
    for (size_t lane = 0; lane < 8; ++lane) {
        const auto found = by_pc.find(source_pc[lane]);
        if (found == by_pc.end() || (full[found->second].opcode & 7u) < 1u) return result;
        const auto load = add_load(found->second);
        if (!load) return result;
        result->lanes[lane] = *load;
    }
    // `loads` grows as pointers are followed. A load may run many times: its pointer has one tag on
    // every path that reaches it, those of later loop iterations too, and leads back to a pointer the
    // program never wrote. So each run reads the same address. A chain cannot close on itself: the
    // first run of a load follows the first run of the one that supplies its pointer.
    for (size_t i = 0; i < result->loads.size(); ++i) {
        const size_t at = result->loads[i].index;
        const auto reg = static_cast<size_t>(full[at].src[0].value);
        const uint64_t lo = in_state[at][reg];
        if (lo == kUnknown) return result;
        for (uint32_t k = 1; k < result->loads[i].through; ++k)
            if (in_state[at][reg + k] != lo + k) return result;
        if (lo & kEntryBit) {
            if (lo != (kEntryBit | reg)) return result;
            result->loads[i].entry_reg = static_cast<int>(reg);
            continue;
        }
        const auto parent = add_load(static_cast<size_t>(lo >> 8u));
        if (!parent) return result;
        result->loads[i].parent = *parent;
        result->loads[i].parent_word = static_cast<uint32_t>(lo & 0xffu);
    }

    // CONFIDENCE: HIGH -- a scalar load reads through the scalar cache, which does not see what
    // shaders store. A program that wants its own stores back has to invalidate that cache
    // (S_DCACHE_INV) or load past it (GLC); without either, the bytes from before the dispatch are
    // what it may be given, and LLVM's memory model for AMDGPU lets a compiler use scalar loads only
    // on memory that no store of the dispatch changes.
    // A scalar store goes through that cache itself.
    const auto refreshes = [&](size_t i) {
        return reached[i] && full[i].fmt == Rdna2Format::SMEM &&
               (full[i].opcode == kSmemGl1Inv || full[i].opcode == kSmemDcacheInv ||
                rdna2_instruction_may_write_memory(full[i]));
    };
    bool sees_stores = std::ranges::any_of(
        result->loads, [&](const auto& load) { return full[load.index].smem_glc; });
    for (size_t i = 0; i < full.size() && !sees_stores; ++i) sees_stores = refreshes(i);
    if (!sees_stores) {
        result->ok = true;
        return result;
    }
    // Then a write that can execute before the consumer could alter descriptor backing
    // after the CPU snapshot. That is every reachable instruction from which the consumer can be
    // reached, so a write after the consumer inside a loop counts too. LDS writes are a separate
    // address space; global/buffer and storage-image writes are left unresolved because proving
    // non-aliasing would need resource ownership analysis.
    std::vector<std::vector<size_t>> preds(full.size());
    for (size_t i = 0; i < full.size(); ++i)
        for (size_t next : edges[i])
            if (next != no_edge) preds[next].push_back(i);
    std::vector<uint8_t> before_use(full.size());
    std::vector<size_t> back{use};
    while (!back.empty()) {
        const size_t at = back.back();
        back.pop_back();
        for (size_t p : preds[at]) {
            if (before_use[p]) continue;
            before_use[p] = 1;
            back.push_back(p);
        }
    }
    for (size_t i = 0; i < full.size(); ++i)
        if (before_use[i] && reached[i] && rdna2_instruction_may_write_memory(full[i]))
            result->writers_before_use.push_back({full[i].pc, full[i].fmt == Rdna2Format::MIMG});
    result->ok = true;
    return result;
}

}   // namespace

bool mapped_split_t8_reaches_use(const uint32_t* code, size_t dwords, uint32_t use_pc, int tbase,
                                 const std::array<uint32_t, 8>& source_pc,
                                 const std::array<uint64_t, 8>& source_addr,
                                 const uint32_t* user_sgprs, uint32_t nsgpr,
                                 uint32_t user_sgpr_base,
                                 const std::vector<ImageWriteExtent>& image_writes,
                                 SplitT8ProofCache* cache, std::span<const uint32_t> system_sgprs,
                                 std::span<const DescriptorLoad> loads) {
    // With a cache the CFG analysis is paid once per program version and consumer, so the bound is
    // a memory guard rather than a per-dispatch cost guard.
    if (!code || !user_sgprs || tbase < 0 || tbase + 7 >= kSgprs) return false;
    // Only the bytes that belong to the program. Decoding them again takes a quarter of a busy frame
    // (Astro Bot), so a kept proof is matched first: it holds for its own bytes whatever follows.
    const auto program_dwords = [&] {
        return std::min<size_t>(rdna2_recompile_code_span(code, dwords), kSplitT8MaxDwords);
    };
    std::shared_ptr<const SplitT8Structure> structure;
    if (cache) {
        const SplitT8ProofCache::Key key{use_pc, tbase, source_pc};
        {
            std::scoped_lock lock(cache->mutex);
            const auto found = cache->entries.find(key);
            if (found != cache->entries.end()) structure = found->second;
        }
        const auto same_bytes = [&](size_t size) {
            return structure->analysed.size() == size &&
                   std::equal(structure->analysed.begin(), structure->analysed.end(), code);
        };
        // Same body, different tail: the live bytes are no longer the ones the entry describes.
        if (structure &&
            !(structure->ok && structure->analysed.size() <= dwords &&
              same_bytes(structure->analysed.size())) &&
            !same_bytes(program_dwords()))
            structure.reset();
        if (!structure) {
            structure = analyze_split_t8(code, program_dwords(), use_pc, tbase, source_pc);
            std::scoped_lock lock(cache->mutex);
            cache->entries.insert_or_assign(key, structure);
        }
    } else {
        structure = analyze_split_t8(code, program_dwords(), use_pc, tbase, source_pc);
    }
    if (!structure || !structure->ok) return false;

    // Where the fold read each load the descriptor depends on. The fold walks the program in order,
    // so its pointer must be shown to be the one that arrives on every path.
    const auto fold_read = [&](uint32_t pc) -> const DescriptorLoad* {
        const auto found = std::ranges::find(loads, pc, &DescriptorLoad::pc);
        return found == loads.end() ? nullptr : &*found;
    };
    std::vector<uint64_t> address(structure->loads.size());
    for (size_t i = 0; i < structure->loads.size(); ++i) {
        const SplitT8Structure::Load& load = structure->loads[i];
        if (load.entry_reg < 0) {
            const DescriptorLoad* read = fold_read(load.pc);
            if (!read) return false;
            address[i] = read->addr;
            continue;
        }
        // The launch values the fold was given: s0.. from the system words, then the user words.
        const uint32_t* pair = nullptr;
        const int last = load.entry_reg + static_cast<int>(load.through) - 1;
        if (static_cast<size_t>(last) < system_sgprs.size())
            pair = system_sgprs.data() + load.entry_reg;
        else if (load.entry_reg >= static_cast<int>(user_sgpr_base) &&
                 last < static_cast<int>(user_sgpr_base + nsgpr) && last < kSgprs)
            pair = user_sgprs + (load.entry_reg - static_cast<int>(user_sgpr_base));
        if (!pair) return false;
        if (load.through == 4u) {
            // The fold compared the load with the size in these same words.
            const DescriptorLoad* read = fold_read(load.pc);
            if (!read || !std::equal(read->buffer.begin(), read->buffer.end(), pair)) return false;
            address[i] = read->addr;
            continue;
        }
        const uint64_t base = uint64_t{pair[0]} | (uint64_t{pair[1]} << 32u);
        if (base > UINT64_MAX - load.literal) return false;
        address[i] = base + load.literal;
    }
    for (const SplitT8Structure::Load& load : structure->loads) {
        if (load.entry_reg >= 0) continue;
        const DescriptorLoad* read = fold_read(load.pc);
        const uint32_t parent_pc = structure->loads[load.parent].pc;
        const uint64_t word = address[load.parent] + load.parent_word * sizeof(uint32_t);
        const std::array sources{&read->pointer_lo, &read->pointer_hi, &read->size_lo,
                                 &read->size_hi};
        for (uint32_t k = 0; k < load.through; ++k) {
            const auto& source = *sources[k];
            if (!source || source->pc != parent_pc || source->addr != word + k * sizeof(uint32_t))
                return false;
        }
    }
    // Each word the fold read must be the word of its producer that reaches the use on every path.
    for (size_t lane = 0; lane < 8; ++lane) {
        const SplitT8Structure::Load& load = structure->loads[structure->lanes[lane]];
        const uint64_t first_addr = address[structure->lanes[lane]];
        const uint64_t addr = source_addr[lane];
        if (addr < first_addr || addr - first_addr >= load.width * sizeof(uint32_t) ||
            ((addr - first_addr) & 3u))
            return false;
        const auto word = static_cast<uint32_t>((addr - first_addr) / sizeof(uint32_t));
        if (structure->tags_at_use[lane] != load_tag(load.index, word)) return false;
    }

    // A storage-image write whose footprint is known and disjoint from every descriptor byte read
    // here cannot change what the loads observed, so it does not revoke the proof.
    auto cannot_reach_descriptor = [&](const SplitT8Structure::Writer& writer) {
        if (!writer.image) return false;
        for (const ImageWriteExtent& extent : image_writes) {
            if (extent.pc != writer.pc) continue;
            for (int lane = 0; lane < 8; ++lane) {
                const uint64_t addr = source_addr[static_cast<size_t>(lane)];
                if (addr < extent.hi && extent.lo < addr + sizeof(uint32_t)) return false;
            }
            for (const SplitT8Structure::Load& load : structure->loads) {
                if (load.entry_reg >= 0) continue;
                const uint64_t pointer = address[load.parent] + load.parent_word * sizeof(uint32_t);
                if (pointer < extent.hi && extent.lo < pointer + load.through * sizeof(uint32_t))
                    return false;
            }
            return true;
        }
        return false;
    };
    return std::all_of(structure->writers_before_use.begin(), structure->writers_before_use.end(),
                       cannot_reach_descriptor);
}

bool storage_image_write_extent(const std::array<uint32_t, 8>& t8, uint64_t& lo, uint64_t& hi) {
    const DecodedImageDescriptor d = decode_image_descriptor(t8.data());
    Gen5ImageFormatInfo format;
    if (!d.base || !d.width || !d.height || !gen5_image_format(d.format, &format) ||
        !format.bytes_per_block || d.compression_enabled || d.write_compress_enabled ||
        d.metadata_addr)
        return false;
    // Only layouts whose slices are separate 2D surfaces are bounded here. A 3D surface (TYPE 10) in
    // a thick swizzle mode is tiled in 3D blocks (a 64 KiB block at 4 bytes per texel is 32x32x16
    // texels), so its depth pads to the block depth: 1024x1024x2 R32 occupies 64 MiB, not 8. A 3D
    // UAV view's DEPTH is also only the selected slice range, not the volume. Neither is modelled,
    // so a 3D image, and any TYPE outside the GFX10 image range, has no sound bound.
    if (!valid_image_type(d.type) || d.type == 10) return false;
    uint64_t slice_bytes = 0;
    if (d.max_mip || d.last_level) {
        // A LINEAR selected level can use an HLE-registered row pitch larger than the layout's
        // 256-byte fallback. The descriptor alone cannot bound that live writeback footprint.
        if (d.tile_mode == 0) return false;
        if (!format.block_width || !format.block_height) return false;
        const uint32_t ew = (d.width + format.block_width - 1) / format.block_width;
        const uint32_t eh = (d.height + format.block_height - 1) / format.block_height;
        const uint32_t max_mip = std::max<uint32_t>(d.max_mip, d.last_level);
        const size_t chain_bytes =
            tiled_mip_chain_bytes(ew, eh, format.bytes_per_block, d.tile_mode, max_mip);
        if (!chain_bytes) return false;
        slice_bytes = chain_bytes;
    } else {
        constexpr uint64_t kTile = 256;
        const uint64_t w = (static_cast<uint64_t>(d.width) + kTile - 1) / kTile * kTile;
        const uint64_t h = (static_cast<uint64_t>(d.height) + kTile - 1) / kTile * kTile;
        const uint64_t bytes_per_texel = format.bytes_per_block;
        if (w > UINT64_MAX / h) return false;
        slice_bytes = w * h;
        if (slice_bytes > UINT64_MAX / bytes_per_texel) return false;
        slice_bytes *= bytes_per_texel;
    }
    const uint64_t slices = std::max<uint64_t>(d.depth, 1) + d.base_array;
    const uint64_t samples = std::max<uint32_t>(d.sample_count, 1u);
    if (slice_bytes > UINT64_MAX / slices) return false;
    uint64_t bytes = slice_bytes * slices;
    if (bytes > UINT64_MAX / samples) return false;
    bytes *= samples;
    if (d.base > UINT64_MAX - bytes) return false;
    lo = d.base;
    hi = d.base + bytes;
    return true;
}

} // namespace prosper::gpu
