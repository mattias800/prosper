// Distinguish descriptor provenance from scalar data in typeless raw x4/x8 SMEM loads.
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_pc_index.hpp"
#include "gpu/recompiler/rdna2_raw_wide_lifetime.hpp"
#include "gpu/recompiler/rdna2_wave_event_flow.hpp"
#include "gpu/recompiler/rdna2_whole_lane_vgprs.hpp"
#include <cstdlib>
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
// A raw wide load backed by a dispatch-time CPU snapshot cannot observe an earlier shader write
// to that same guest allocation. Without an alias proof, keep potentially writing instructions
// on the ordinary unresolved route. Read-only operations remain eligible.
//
// One answer for "may this instruction write guest memory": the ISA-table-pinned classifier
// (rdna2_decode.cpp, exhaustively checked by test_may_write_memory). This used to keep its own
// MIMG reader list (0x00/0x0e/0x27/0x2f), grown one opcode at a time, so a pure read such as
// image_sample_l (0x24) counted as a writer here alone. Kena's NGG vertex programs sample after a
// register-offset descriptor load, and that phantom write forced the load to need backing it
// could never prove (#4422). MUBUF/MTBUF/SMEM/FLAT already agreed; unlisted opcodes stay writers.
bool rdna2_may_write_guest_memory(const Rdna2Inst& in) {
    return rdna2_instruction_may_write_memory(in);
}

namespace {

std::vector<uint32_t> classify_raw_wide_data_loads(const std::vector<Rdna2Inst>& ins,
                                                   WaveWidth width) {
    std::vector<uint32_t> data_loads;
    std::unordered_map<uint32_t, size_t> by_pc;
    for (size_t index = 0; index < ins.size(); ++index)
        by_pc.emplace(ins[index].pc, index);
    std::optional<ScalarSpillSlots> spill_slots;
    const bool has_guest_write = std::any_of(ins.begin(), ins.end(),
                                             rdna2_may_write_guest_memory);
    for (size_t index = 0; index < ins.size(); ++index) {
        const Rdna2Inst& load = ins[index];
        if (load.fmt != Rdna2Format::SMEM ||
            (load.opcode != 0x2u && load.opcode != 0x3u) ||
            load.dst.kind != OperandKind::SGPR || load.dst.value < 0 ||
            load.dst.value + (load.opcode == 0x2u ? 4 : 8) > 128)
            continue;
        const uint32_t words = load.opcode == 0x2u ? 4u : 8u;
        const RawWideLifetime lifetime(ins, by_pc, index, words, width, &spill_slots);
        const bool register_offset = load.src[1].kind != OperandKind::Special ||
            load.src[1].value != 125;
        // Scalar arithmetic may assemble a descriptor even when SOFFSET is a register.
        // The derived-use proof must find an actual non-descriptor observer before forbidding
        // the established exact-fetch-PC descriptor route. Copies and descriptor patches alone
        // are provenance, not scalar data observed by the emitted module. A shader-side memory
        // write could invalidate the front half's dispatch-time descriptor snapshot, so keep
        // newly admitted register-offset patches fail-visible until an alias proof exists.
        if (lifetime.requires_backing() &&
            (lifetime.has_numeric_reader_or_uncertain_path() ||
             (register_offset && has_guest_write)))
            data_loads.push_back(load.pc);
    }
    return data_loads;
}
}   // namespace

// The classifiers below each start from this answer, and a program that is compiled more than one way
// asks all of them again every time. The last program of this thread keeps its answer.
std::vector<uint32_t> rdna2_raw_wide_data_loads(const std::vector<Rdna2Inst>& ins,
                                                WaveWidth width) {
    struct Answered {
        std::vector<Rdna2Inst> program;
        std::vector<uint32_t> loads;
    };
    thread_local std::array<Answered, 3> last;
    Answered& answer = last[static_cast<size_t>(width)];
    if (answer.program != ins) {
        answer.loads = classify_raw_wide_data_loads(ins, width);
        answer.program = ins;
    }
    return answer.loads;
}

// The same two walks as rdna2_raw_wide_data_loads, reporting where each one stopped. One row per
// load the classifier calls numeric data; a load it clears has no row. Diagnostics only.
std::vector<RawWideLoadDiagnosis>
rdna2_raw_wide_data_load_diagnoses(const std::vector<Rdna2Inst>& ins, WaveWidth width) {
    std::vector<RawWideLoadDiagnosis> rows;
    std::unordered_map<uint32_t, size_t> by_pc;
    for (size_t index = 0; index < ins.size(); ++index) by_pc.emplace(ins[index].pc, index);
    std::optional<ScalarSpillSlots> spill_slots;
    const bool has_guest_write = std::any_of(ins.begin(), ins.end(), rdna2_may_write_guest_memory);
    for (size_t index = 0; index < ins.size(); ++index) {
        const Rdna2Inst& load = ins[index];
        if (load.fmt != Rdna2Format::SMEM || (load.opcode != 0x2u && load.opcode != 0x3u) ||
            load.dst.kind != OperandKind::SGPR || load.dst.value < 0 ||
            load.dst.value + (load.opcode == 0x2u ? 4 : 8) > 128)
            continue;
        const RawWideLifetime lifetime(ins, by_pc, index, load.opcode == 0x2u ? 4u : 8u, width,
                                       &spill_slots);
        if (!lifetime.requires_backing()) continue;
        const bool numeric = lifetime.has_numeric_reader_or_uncertain_path();
        const bool register_offset =
            load.src[1].kind != OperandKind::Special || load.src[1].value != 125;
        if (!numeric && !(register_offset && has_guest_write)) continue;
        RawWideLoadDiagnosis row;
        row.load_pc = load.pc;
        row.backing_pc = lifetime.backing_blocker().pc;
        row.backing_kind = lifetime.backing_blocker().kind;
        row.numeric_pc = numeric ? lifetime.numeric_blocker().pc : load.pc;
        row.numeric_kind =
            numeric ? lifetime.numeric_blocker().kind : "register-offset-with-guest-memory-write";
        rows.push_back(row);
    }
    return rows;
}

// A small, deliberately stricter subset of the above refusal population can use a current-byte
// buffer. The predicate above reports uncertainty as "needs backing"; it must never itself grant
// admission. Here every branch of the decoded program has a valid target, every control edge into
// the load's textual prefix is a forward one, and the raw pointer is an unchanged entry pair. A
// load then observes one dispatch-local upload on every visit.
// `pointer_until_read` ends the entry-pointer lifetime at the load instead of the program end. Only
// the register-offset path asks for it: its load reads the fold's exact per-PC snapshot and never
// the base register again, and forward-only control means the load runs at most once, so only
// writes BEFORE it can change which bytes it reads (#4578 follow-up). The strict immediate set and
// the owned read points keep their own lifetimes, so their consumers are unchanged.
//
// Loops (#4847). A backward branch used to cost the whole program its proofs. What the proof needs
// is narrower: forward-only control over the code that can run BEFORE the load. Let the loop floor
// be the lowest target of any backward branch (a self-branch included). For a load below the floor,
// every edge into a pc at or below the load is a forward edge, since a back edge lands at or above
// the floor. So every path that reaches the load is strictly increasing in pc: the load runs at most
// once, everything that can precede it lies in its textual prefix, and that prefix is itself
// loop-free. The only way past the load without running it is then a forward branch out of the
// prefix to a pc above the load, which is exactly the bypass the walk below checks; that walk and
// the lifetime walks already follow back edges to a fixed point. A load at or above the floor may
// run again after code that follows it textually, and stays refused. The Pathless's NGG GS loops
// at pc 982 after reading its wide constants at pc 37 (hash 5006269a9073860b).
static std::vector<uint32_t>
proven_immediate_wide_data_loads(const std::vector<Rdna2Inst>& ins, bool owned_read_point,
                                 bool pointer_until_read = false,
                                 WaveWidth width = WaveWidth::Unknown) {
    std::vector<uint32_t> proven;
    if (ins.empty()) return proven;
    std::unordered_map<uint32_t, size_t> by_pc;
    for (size_t i = 0; i < ins.size(); ++i)
        if (ins[i].fmt == Rdna2Format::Unknown || !ins[i].len_dwords ||
            !by_pc.emplace(ins[i].pc, i).second) return proven;
    int64_t loop_floor = INT64_MAX;   // lowest backward-branch target; no load at or above it
    for (const Rdna2Inst& in : ins) {
        if (rdna2_may_write_unnamed_register_or_leave_cfg(in)) return proven;
        if (in.fmt != Rdna2Format::SOPP || in.is_end) continue;
        if (sopp_opcode_is_direct_branch(in.opcode)) {
            const int64_t target = static_cast<int64_t>(in.pc) + in.len_dwords + in.simm16;
            if (target < 0 || target > UINT32_MAX || !by_pc.contains(static_cast<uint32_t>(target)))
                return proven;
            if (target <= static_cast<int64_t>(in.pc)) loop_floor = std::min(loop_floor, target);
        } else if (!sopp_is_noop(in) && in.opcode != kSoppOpcodeBarrier &&
                   // GS_ALLOC_REQ reads M0 to request parameter-cache space; it changes no
                   // scalar value or guest source bytes (RDNA2 ISA 12.5.1). The emitter already
                   // supports this NGG prelude. Other messages remain outside this proof.
                   !(in.opcode == 0x10u && in.simm16 == 9))
            return proven;
    }
    const auto needs_backing = rdna2_raw_wide_data_loads(ins);
    for (size_t i = 0; i < ins.size(); ++i) {
        const Rdna2Inst& load = ins[i];
        const uint32_t words = load.opcode == 0x2u ? 4u : 8u;
        if (load.fmt != Rdna2Format::SMEM || (load.opcode != 0x2u && load.opcode != 0x3u) ||
            load.dst.kind != OperandKind::SGPR || load.dst.value < 0 ||
            load.dst.value + static_cast<int>(words) > 106 ||
            load.src[0].kind != OperandKind::SGPR || load.src[0].value < 0 ||
            load.src[0].value + 1 > 105 || load.src[1].kind != OperandKind::Special ||
            load.src[1].value != 125 || static_cast<int32_t>(load.literal) < 0 ||
            (load.literal & 3u) ||
            !std::binary_search(needs_backing.begin(), needs_backing.end(), load.pc) ||
            static_cast<int64_t>(load.pc) >= loop_floor)
            continue;
        bool stable_entry_pointer = true;
        const RawWideLifetime lifetime(ins, by_pc, i, words);
        std::optional<RawWideLifetime> known_lifetime;
        if (width != WaveWidth::Unknown) known_lifetime.emplace(ins, by_pc, i, words, width);
        const RawWideLifetime& bypassed = known_lifetime ? *known_lifetime : lifetime;
        for (const Rdna2Inst& in : ins) {
            // Forward-only control into the prefix (the loop floor above) permits a textual
            // prefix scan: any earlier global/image store might alias the raw source after the
            // CPU upload was captured.
            if ((owned_read_point || in.pc < load.pc) && rdna2_may_write_guest_memory(in))
                stable_entry_pointer = false;
            // A bypass-only reader keeps its pre-load definition. A reader reachable from
            // both paths must overwrite the same physical word first, so a lifetime join
            // cannot turn an absent load into a fabricated definition.
            if (in.pc < load.pc && in.fmt == Rdna2Format::SOPP &&
                sopp_opcode_is_direct_branch(in.opcode)) {
                const int64_t target = static_cast<int64_t>(in.pc) +
                    in.len_dwords + in.simm16;
                if (target > static_cast<int64_t>(load.pc) &&
                    bypassed.has_reader_after_bypassed_load(
                        by_pc.at(static_cast<uint32_t>(target))))
                    stable_entry_pointer = false;
            }
            if ((!owned_read_point && !pointer_until_read) || in.pc < load.pc)
                for_each_scalar_write(in, [&](int base, uint32_t width) {
                    if (base >= 0 && base <= load.src[0].value + 1 &&
                        base + static_cast<int>(width) > load.src[0].value)
                        stable_entry_pointer = false;
                });
            if (!stable_entry_pointer) break;
        }
        if (stable_entry_pointer && lifetime.has_numeric_reader_or_uncertain_path())
            proven.push_back(load.pc);
    }
    return proven;
}

std::vector<uint32_t> rdna2_proven_raw_immediate_wide_data_loads(
        const std::vector<Rdna2Inst>& ins) {
    return proven_immediate_wide_data_loads(ins, false);
}

std::vector<uint32_t> rdna2_proven_raw_register_wide_entry_loads(const std::vector<Rdna2Inst>& ins,
                                                                 WaveWidth width) {
    // Reuse the entry-pointer, forward-CFG, bypass-reader and guest-write proofs. Only the
    // candidate's addressing mode changes here; its loaded-word lifetime is unchanged.
    auto immediate = ins;
    for (auto& load : immediate)
        if (load.fmt == Rdna2Format::SMEM &&
            (load.opcode == 0x2u || load.opcode == 0x3u))
            load.src[1] = {OperandKind::Special, 125};
    return proven_immediate_wide_data_loads(immediate, false, true, width);
}

std::vector<uint32_t> rdna2_proven_raw_register_wide_data_loads(
    const std::vector<Rdna2Inst>& ins, std::vector<uint32_t>* scalar_source_pcs, WaveWidth width) {
    if (scalar_source_pcs) scalar_source_pcs->clear();
    const auto entry_proven = rdna2_proven_raw_register_wide_entry_loads(ins, width);
    const auto owned_parents = proven_immediate_wide_data_loads(ins, true);
    std::vector<uint32_t> proven;
    for (size_t i = 0; i < ins.size(); ++i) {
        const auto& load = ins[i];
        const auto& offset = load.src[1];
        const bool ordinary = offset.kind == OperandKind::SGPR &&
                              offset.value >= 0 && offset.value <= 105;
        const bool vcc = offset.kind == OperandKind::Special &&
                         (offset.value == 106 || offset.value == 107);
        if ((!ordinary && !vcc) ||
            !std::binary_search(entry_proven.begin(), entry_proven.end(), load.pc))
            continue;
        // The compact fold can omit implicit VALU mask writes. Authenticate the entire reaching
        // scalar-definition chain against the FULL stream before trusting a concrete fold value.
        std::bitset<128> needed;
        needed.set(static_cast<size_t>(offset.value));
        bool scalar_prefix = true;
        std::vector<uint32_t> sources;
        for (size_t j = i; j-- > 0;) {
            const auto& writer = ins[j];
            // This first subset does not select between incoming scalar definitions. A later
            // branch remains allowed by the shared lifetime proof, including a bypass overwrite.
            if (writer.fmt == Rdna2Format::SOPP &&
                sopp_opcode_is_direct_branch(writer.opcode)) {
                scalar_prefix = false;
                break;
            }
            const bool valu = writer.fmt == Rdna2Format::VOP1 ||
                              writer.fmt == Rdna2Format::VOP2 ||
                              writer.fmt == Rdna2Format::VOP3 ||
                              writer.fmt == Rdna2Format::VOPC;
            // Conservative for implicit writers too: no VALU that MAY write VCC may intervene in a
            // live VCC dependency. cannot_write_vcc admits only encodings it can show leave VCC
            // alone: VOP1/VOP2 other than the carry chain and v_readfirstlane into VCC, and VOP3A
            // without a mask SDST other than v_readlane into VCC. VOPC's implicit dst, the VOP2
            // carry chain, a VOP3 mask SDST naming VCC and a lane read into VCC still stop the
            // walk. Kena's NGG vertex programs schedule a VOP3 v_cndmask_b32 with an explicit SGPR
            // mask between `s_and_b32 vcc_lo, ...` and `s_load_dwordx4 ..., vcc_lo` (#4422). Any
            // other scalar write of a needed register is still reported by for_each_scalar_write
            // below. An earlier VALU before its scalar replacement has no such dependency.
            if (valu && (needed.test(106) || needed.test(107)) && !cannot_write_vcc(writer)) {
                scalar_prefix = false;
                break;
            }
            std::bitset<128> writes;
            for_each_scalar_write(writer, [&](int base, uint32_t width) {
                for (uint32_t k = 0; k < width; ++k)
                    if (base + static_cast<int>(k) >= 0 &&
                        base + static_cast<int>(k) < 128)
                        writes.set(static_cast<size_t>(base + static_cast<int>(k)));
            });
            if ((writes & needed).none()) continue;
            // A complete immediate parent supplies the SAME observed words to the fold and
            // emitted stage. Later writes to its entry pointer cannot retarget this earlier read.
            // The parent proof still rejects every potentially aliasing guest write in the shader.
            if (std::binary_search(owned_parents.begin(), owned_parents.end(), writer.pc)) {
                needed &= ~writes;
                sources.push_back(writer.pc);
                // The exact parent already proves its entry pointer and reaching definition.
                // Once every selector word resolves, unrelated earlier control is irrelevant.
                // The child entry-pointer authority remains required by entry_proven above.
                if (needed.none()) break;
                continue;
            }
            // A bounded immediate raw x1 or x2 fetch is a latched scalar value. Its entry pointer
            // needs to survive only UNTIL this read, unlike the wide source pointer, whose
            // full-program lifetime is authenticated above. GTA overwrites this source pair
            // after the read while preserving the loaded scalar that supplies SOFFSET. UE4's
            // vertex-factory fetch loads its index pair with s_load_dwordx2 (Kena, #4578); the
            // owned snapshot then carries both words, since the emitted load writes both.
            // The immediate need not be zero (#3135): Kena's indexed NGG prolog b77161c6 reads
            // its selector with `s_load_dword s38, s[18:19], 0x4`. The fold observes the words
            // at the EFFECTIVE address and the snapshot holds exactly those, so the emitted load
            // reads them from index zero whatever the immediate was. A negative immediate stays
            // out (the emitter refuses an immediate-only scalar load whose offset would wrap), and
            // so does an unaligned one (the fold rounds the address down to a dword).
            const bool immediate_scalar_read =
                writer.fmt == Rdna2Format::SMEM && (writer.opcode == 0u || writer.opcode == 1u) &&
                writer.dst.kind == OperandKind::SGPR && writer.dst.value >= 0 &&
                writer.dst.value + static_cast<int>(writer.opcode) <= 105 &&
                writer.src[0].kind == OperandKind::SGPR && writer.src[0].value >= 0 &&
                writer.src[0].value < 105 && writer.src[1].kind == OperandKind::Special &&
                writer.src[1].value == 125 && static_cast<int32_t>(writer.literal) >= 0 &&
                (writer.literal & 3u) == 0u;
            if (immediate_scalar_read) {
                bool entry_at_read = true;
                for (size_t prefix = 0; prefix < j && entry_at_read; ++prefix) {
                    const auto& before = ins[prefix];
                    // Control into the load's prefix is forward-only (entry_proven: the load
                    // lies below every back-edge target). A branch before the source matters
                    // only if it lands after the source and at or before the load: then the load
                    // can run without this read. One landing at or before the source joins
                    // ahead of it; one landing past the load skips both, which the wide load's
                    // own bypass proof covers. Every earlier instruction is still checked for
                    // guest writes and source-pointer writes, on every path.
                    bool lands_inside = false;
                    if (before.fmt == Rdna2Format::SOPP &&
                        sopp_opcode_is_direct_branch(before.opcode)) {
                        const int64_t target =
                            static_cast<int64_t>(before.pc) + before.len_dwords + before.simm16;
                        lands_inside = target > static_cast<int64_t>(writer.pc) &&
                                       target <= static_cast<int64_t>(load.pc);
                    }
                    if (rdna2_may_write_guest_memory(before) || lands_inside ||
                        rdna2_may_write_unnamed_register_or_leave_cfg(before)) {
                        entry_at_read = false;
                        break;
                    }
                    for_each_scalar_write(before, [&](int base, uint32_t width) {
                        if (base >= 0 && base <= writer.src[0].value + 1 &&
                            base + static_cast<int>(width) > writer.src[0].value)
                            entry_at_read = false;
                    });
                }
                if (!entry_at_read) {
                    scalar_prefix = false;
                    break;
                }
                // The existing exact-PC x1 resource supplies the emitted numeric value;
                // realization still requires mapped current bytes for this draw's pointer.
                needed &= ~writes;
                sources.push_back(writer.pc);
                // As for an owned parent: once every selector word resolves, earlier control is
                // irrelevant. A word still needed keeps the walk, and its branch refusal, going.
                if (needed.none()) break;
                continue;
            }
            // Scalar moves and B32 arithmetic are per-draw data, rather than masks or conditional
            // definitions. Concrete operands/opcode support are checked again by the live fold.
            const bool scalar_writer =
                (writer.fmt == Rdna2Format::SOP1 && writer.opcode == 0x03u) ||
                (writer.fmt == Rdna2Format::SOP2 && scalar_write_width(writer) == 1u &&
                 writer.opcode != 0x0au && writer.opcode != 0x04u && writer.opcode != 0x05u) ||
                (writer.fmt == Rdna2Format::SOPK && writer.opcode == 0x00u);
            if (!scalar_writer) {
                scalar_prefix = false;
                break;
            }
            needed &= ~writes;
            for (uint32_t k = 0; k < writer.n_src; ++k) {
                const auto& source = writer.src[k];
                if (source.kind == OperandKind::SGPR ||
                    (source.kind == OperandKind::Special &&
                     (source.value == 106 || source.value == 107))) {
                    if (source.value < 0 || source.value > 107) scalar_prefix = false;
                    else needed.set(static_cast<size_t>(source.value));
                } else if (source.kind == OperandKind::VGPR ||
                           (source.kind == OperandKind::Special && source.value != 125)) {
                    scalar_prefix = false;
                }
            }
            if (!scalar_prefix) break;
        }
        // Ordinary entry SGPRs are resolved from this draw. VCC cannot be an uninitialized entry
        // value: its complete scalar definition must have been found above.
        if (scalar_prefix && !needed.test(106) && !needed.test(107)) {
            proven.push_back(load.pc);
            if (scalar_source_pcs)
                scalar_source_pcs->insert(scalar_source_pcs->end(), sources.begin(), sources.end());
        }
    }
    if (scalar_source_pcs) {
        std::sort(scalar_source_pcs->begin(), scalar_source_pcs->end());
        scalar_source_pcs->erase(std::unique(scalar_source_pcs->begin(), scalar_source_pcs->end()),
                                scalar_source_pcs->end());
    }
    return proven;
}

std::vector<uint32_t> rdna2_owned_raw_wide_data_loads(const std::vector<Rdna2Inst>& ins) {
    const auto strict = rdna2_proven_raw_immediate_wide_data_loads(ins);
    const auto read_points = proven_immediate_wide_data_loads(ins, true);
    std::vector<uint32_t> owned;
    std::set_difference(read_points.begin(), read_points.end(), strict.begin(), strict.end(),
                        std::back_inserter(owned));
    std::vector<uint32_t> scalar_sources;
    rdna2_proven_raw_register_wide_data_loads(ins, &scalar_sources);
    for (uint32_t pc : scalar_sources)
        if (std::binary_search(read_points.begin(), read_points.end(), pc))
            owned.push_back(pc);
    std::sort(owned.begin(), owned.end());
    owned.erase(std::unique(owned.begin(), owned.end()), owned.end());
    return owned;
}

std::vector<uint32_t> rdna2_raw_wave_wide_data_loads(const std::vector<Rdna2Inst>& ins,
                                                     WaveWidth width) {
    if (std::none_of(ins.begin(), ins.end(), [](const Rdna2Inst& in) {
            return in.fmt == Rdna2Format::VOP1 && in.opcode == 2u;
        }))
        return {};
    // Only the numeric set takes the width. The four proofs below decide which loads get real
    // bytes on the ordinary path, and the front half and the emitter both read them without a
    // width; a load they own is not in this obligation at either width.
    const auto numeric = rdna2_raw_wide_data_loads(ins, width);
    if (numeric.empty()) return {};
    const auto immediate = rdna2_proven_raw_immediate_wide_data_loads(ins);
    const auto ordinary = rdna2_proven_raw_register_wide_data_loads(ins);
    const auto nested = rdna2_proven_raw_nested_wide_data_loads(ins);
    // The load reads through an entry pair that the program reuses later. Realization snapshots
    // the exact words at the load, and the emitter refuses the program when that snapshot is
    // missing, so the words are real here too. GTA V's vertex program a44b7ada8b525f6c (#4580).
    const auto owned = rdna2_owned_raw_wide_data_loads(ins);
    std::vector<uint32_t> required;
    for (uint32_t pc : numeric)
        if (!std::binary_search(immediate.begin(), immediate.end(), pc) &&
            !std::binary_search(ordinary.begin(), ordinary.end(), pc) &&
            !std::binary_search(nested.begin(), nested.end(), pc) &&
            !std::binary_search(owned.begin(), owned.end(), pc))
            required.push_back(pc);
    // MAY population, not an admission certificate: independently proved ordinary paths keep
    // their own owners; every remaining numeric load coexisting with a guest-wave read needs
    // logical-wave admission. Unknown instructions and certificate budgets never erase this.
    // A load whose address no wave can change is an ordinary one, though: the front half follows
    // the pointer, or the emitter refuses the load by name. Capcom's engine loads its constants
    // that way in programs that also hold an unrelated v_readfirstlane.
    return rdna2_wave_dependent_loads(ins, std::move(required), width);
}

std::vector<RawWaveWideCertificate>
rdna2_raw_wave_wide_certificates(const std::vector<Rdna2Inst>& ins) {
    // Bounded abstract interpretation, not the emitter's copying-only lane-local taint. Unknown
    // reaching definitions, implicit SCC dependencies and unsigned wrap cannot acquire a bound.
    // Forward joins union BOTH definitions; a loop must reach a finite fixed point without a cap
    // changing guest execution. The budget below declines a proof, never truncates execution/data.
    if (ins.empty() || ins.size() > 512 || !ins.back().is_end) return {};
    struct Value {
        bool uniform = false;
        uint32_t lo = 0, hi = UINT32_MAX, alignment = 1;
        std::vector<uint32_t> events, definitions;
        bool event_defined = false;   // MUST, unlike the MAY dependency inventory
        bool operator==(const Value&) const = default;
    };
    struct State {
        std::array<Value, 106> scalar;
        Value scc;
        bool operator==(const State&) const = default;
    };
    const auto unite = [](std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
        a.insert(a.end(), b.begin(), b.end());
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
    };
    const auto join = [&](Value a, const Value& b) {
        a.uniform &= b.uniform;
        a.lo = std::min(a.lo, b.lo);
        a.hi = std::max(a.hi, b.hi);
        a.alignment = std::min(a.alignment, b.alignment);
        unite(a.events, b.events);
        unite(a.definitions, b.definitions);
        a.event_defined &= b.event_defined;
        return a;
    };
    const auto constant = [](uint32_t bits) {
        return Value{true, bits, bits, bits ? (bits & (0u - bits)) : 0x80000000u, {}, {}};
    };
    std::unordered_map<uint32_t, size_t> by_pc;
    std::vector<std::vector<size_t>> edges(ins.size());
    std::vector<uint32_t> controls;
    for (size_t i = 0; i < ins.size(); ++i) {
        const auto& in = ins[i];
        if (!in.len_dwords || in.fmt == Rdna2Format::Unknown || rdna2_may_write_guest_memory(in) ||
            in.fmt == Rdna2Format::DS || !by_pc.emplace(in.pc, i).second ||
            (i && ins[i - 1].pc + ins[i - 1].len_dwords != in.pc))
            return {};
        if (rdna2_may_write_unnamed_register_or_leave_cfg(in))
            return {};   // indirect control cannot be represented by the complete edge inventory
    }
    for (size_t i = 0; i < ins.size(); ++i) {
        const auto& in = ins[i];
        if (in.is_end) continue;
        bool fallthrough = true;
        if (in.fmt == Rdna2Format::SOPP && sopp_opcode_is_direct_branch(in.opcode)) {
            const int64_t target = int64_t(in.pc) + in.len_dwords + in.simm16;
            if (target < 0 || target > UINT32_MAX || !by_pc.contains(uint32_t(target))) return {};
            edges[i].push_back(by_pc.at(uint32_t(target)));
            fallthrough = in.opcode != kSoppOpcodeBranch;
            controls.push_back(in.pc);
        } else if (in.fmt == Rdna2Format::SOPP && !sopp_is_noop(in) && in.opcode != 0x10u &&
                   in.opcode != 0x16u && in.opcode != 0x17u)
            return {};
        if (rdna2_instruction_may_change_exec(in)) controls.push_back(in.pc);
        if (fallthrough) {
            if (i + 1 == ins.size()) return {};
            edges[i].push_back(i + 1);
        }
    }
    std::sort(controls.begin(), controls.end());
    controls.erase(std::unique(controls.begin(), controls.end()), controls.end());
    std::vector<State> incoming(ins.size());
    std::vector<bool> reached(ins.size(), false);
    for (auto& value : incoming[0].scalar) value.uniform = true;   // explicit wave entry words
    incoming[0].scc = Value{true, 0, 1, 1, {}, {}};
    reached[0] = true;
    std::vector<size_t> pending{0};
    size_t transfers = 0;
    bool unknown_scc_control = false;
    while (!pending.empty()) {
        if (++transfers > ins.size() * 64u) return {};
        const size_t index = pending.back();
        pending.pop_back();
        const auto& in = ins[index];
        State next = incoming[index];
        const auto read = [&](const Operand& operand) -> Value {
            if (operand.kind == OperandKind::InlineInt) return constant(uint32_t(operand.value));
            if (operand.kind == OperandKind::Literal) return constant(in.literal);
            if (operand.kind == OperandKind::Special && operand.value == 125) return constant(0);
            if (operand.kind == OperandKind::Special && operand.value == 253) return next.scc;
            if (operand.kind == OperandKind::SGPR && operand.value >= 0 && operand.value < 106)
                return next.scalar[operand.value];
            return {};
        };
        Value result;
        bool modeled = false, writes_scc = false, preserves_scc = false;
        uint32_t arithmetic_carry_max = 1;
        if (in.fmt == Rdna2Format::VOP1 && in.opcode == 2u && in.src[0].kind == OperandKind::VGPR &&
            !in.has_sdwa && !in.has_dpp && !in.has_modifier && !in.src_abs[0] && !in.src_neg[0] &&
            !in.clamp && !in.omod) {
            result = Value{true, 0, UINT32_MAX, 1, {in.pc}, {in.pc}};
            result.event_defined = true;
            modeled = true;
            preserves_scc = true;
        } else if (in.fmt == Rdna2Format::SOP1 && in.opcode == kSop1OpcodeMovB32) {
            result = read(in.src[0]);
            modeled = true;
            preserves_scc = true;
        } else if (in.fmt == Rdna2Format::SOPK && in.opcode == kSopkOpcodeMovkI32) {
            result = constant(uint32_t(int32_t(in.simm16)));
            modeled = true;
            preserves_scc = true;
        } else if (in.fmt == Rdna2Format::SOP2 && scalar_write_width(in) == 1u) {
            const Value a = read(in.src[0]), c = read(in.src[1]);
            if (a.uniform && c.uniform) {
                result = join(a, c);
                result.event_defined = a.event_defined || c.event_defined;
                switch (in.opcode) {
                    case kSop2OpcodeAndB32: {
                        const Value* mask = c.lo == c.hi ? &c : a.lo == a.hi ? &a : nullptr;
                        if (!mask) break;
                        result.lo = 0;
                        result.hi = mask->lo;
                        result.alignment = mask->lo ? (mask->lo & (0u - mask->lo)) : 0x80000000u;
                        modeled = true;
                        writes_scc = true;
                        break;
                    }
                    case 0x1eu:
                    case 0x20u:
                        if (c.lo != c.hi) break;
                        if (in.opcode == 0x1eu) {
                            const uint32_t shift = c.lo & 31u;
                            if (uint64_t(a.hi) << shift > UINT32_MAX) break;
                            result.lo = a.lo << shift;
                            result.hi = a.hi << shift;
                            result.alignment = uint32_t(
                                std::min(uint64_t(a.alignment) << shift, uint64_t(0x80000000u)));
                        } else {
                            result.lo = a.lo >> (c.lo & 31u);
                            result.hi = a.hi >> (c.lo & 31u);
                            result.alignment = std::max(1u, a.alignment >> (c.lo & 31u));
                        }
                        modeled = true;
                        writes_scc = true;
                        break;
                    case 0x27u: {
                        if (c.lo != c.hi) break;
                        const uint32_t offset = c.lo & 31u, width = (c.lo >> 16u) & 0x7fu;
                        if (width > 32u || width > 32u - offset) break;
                        result.lo = 0;
                        result.hi = width == 32u ? UINT32_MAX : (1u << width) - 1u;
                        result.alignment = 1;
                        modeled = true;
                        writes_scc = true;
                        break;
                    }
                    case kSop2OpcodeAddU32:
                    case kSop2OpcodeAddcU32: {
                        const Value carry =
                            in.opcode == kSop2OpcodeAddcU32 ? next.scc : constant(0);
                        if (!carry.uniform) break;
                        if (uint64_t(a.hi) + c.hi + carry.hi > UINT32_MAX) {
                            // Wrapping arithmetic is still wave-uniform. Preserve that control
                            // fact, but it supplies no finite address interval without a later
                            // authentic mask/extract. Never authorize an unchecked wrapped span.
                            result.lo = 0;
                            result.hi = UINT32_MAX;
                            result.alignment = 1;
                        } else {
                            result.lo = a.lo + c.lo + carry.lo;
                            result.hi = a.hi + c.hi + carry.hi;
                            arithmetic_carry_max = 0;
                        }
                        result.alignment = std::min(result.alignment, carry.alignment);
                        unite(result.events, carry.events);
                        unite(result.definitions, carry.definitions);
                        result.event_defined |= carry.event_defined;
                        modeled = true;
                        writes_scc = true;
                        break;
                    }
                    case kSop2OpcodeCselectB32:
                        if (!next.scc.uniform) break;
                        unite(result.events, next.scc.events);
                        unite(result.definitions, next.scc.definitions);
                        result.event_defined =
                            next.scc.event_defined || (a.event_defined && c.event_defined);
                        modeled = true;
                        preserves_scc = true;
                        break;
                    default: break;
                }
            }
        }
        if (modeled) unite(result.definitions, {in.pc});
        for_each_scalar_write(in, [&](int base, uint32_t width) {
            for (uint32_t word = 0; word < width; ++word)
                if (base + int(word) >= 0 && base + int(word) < 106)
                    next.scalar[base + int(word)] = modeled && width == 1u ? result : Value{};
        });
        // Close the implicit SCC dependency independently of ordinary SGPR writes. Integer CMP
        // and the admitted arithmetic have wave-uniform operands; unmodeled definitions poison it.
        if (in.fmt == Rdna2Format::SOPC) {
            const Value a = read(in.src[0]), c = read(in.src[1]);
            next.scc = join(a, c);
            next.scc.uniform = a.uniform && c.uniform && in.opcode <= 0x0bu;
            next.scc.event_defined = a.event_defined || c.event_defined;
            next.scc.lo = 0;
            next.scc.hi = 1;
            next.scc.alignment = 1;
            unite(next.scc.definitions, {in.pc});
        } else if (writes_scc) {
            next.scc = result;
            // Checked ADD/ADDC cannot carry; a widened wrapping result retains both carry cases.
            next.scc.lo = 0;
            next.scc.hi = (in.opcode == kSop2OpcodeAddU32 || in.opcode == kSop2OpcodeAddcU32)
                              ? arithmetic_carry_max
                              : 1;
            next.scc.alignment = 1;
        } else if (!preserves_scc && (in.fmt == Rdna2Format::SOP2 || in.fmt == Rdna2Format::SOPK ||
                                      (in.fmt == Rdna2Format::SOP1 &&
                                       !sop1_opcode_leaves_scc_unmodified(in.opcode)))) {
            next.scc = {};
        }
        if (in.fmt == Rdna2Format::SOPP &&
            (in.opcode == kSoppOpcodeCbranchScc0 || in.opcode == kSoppOpcodeCbranchScc0 + 1u) &&
            !next.scc.uniform)
            unknown_scc_control = true;
        for (size_t target : edges[index]) {
            State merged = next;
            if (reached[target]) {
                for (size_t reg = 0; reg < merged.scalar.size(); ++reg)
                    merged.scalar[reg] = join(incoming[target].scalar[reg], next.scalar[reg]);
                merged.scc = join(incoming[target].scc, next.scc);
                if (target <= index)
                    for (size_t reg = 0; reg < merged.scalar.size(); ++reg) {
                        auto& value = merged.scalar[reg];
                        const auto& previous = incoming[target].scalar[reg];
                        // Finite conservative widening closes unrelated loop counters. MAY event/
                        // definition closure and MUST event presence remain independently joined.
                        // A selector must still regain a complete aligned finite interval at its load.
                        if (value.lo < previous.lo) {
                            value.lo = 0;
                            value.alignment = 1;
                        }
                        if (value.hi > previous.hi) {
                            value.hi = UINT32_MAX;
                            value.alignment = 1;
                        }
                    }
            }
            if (!reached[target] || merged != incoming[target]) {
                incoming[target] = std::move(merged);
                reached[target] = true;
                pending.push_back(target);
            }
        }
    }
    if (unknown_scc_control) return {};
    const auto numeric = rdna2_raw_wide_data_loads(ins);
    std::vector<RawWaveWideCertificate> certificates;
    for (size_t index = 0; index < ins.size(); ++index) {
        const auto& load = ins[index];
        const uint32_t bytes = load.opcode == 2u ? 16u : 32u;
        if (!reached[index] || load.fmt != Rdna2Format::SMEM ||
            (load.opcode != 2u && load.opcode != 3u) || load.dst.kind != OperandKind::SGPR ||
            load.dst.value < 0 || load.dst.value + int(bytes / 4u) > 106 ||
            load.src[0].kind != OperandKind::SGPR || load.src[0].value < 0 ||
            load.src[0].value > 104 || load.src[1].kind != OperandKind::SGPR ||
            load.src[1].value < 0 || load.src[1].value > 105 ||
            !std::binary_search(numeric.begin(), numeric.end(), load.pc))
            continue;
        bool stable_base = true;
        for (const auto& in : ins)
            for_each_scalar_write(in, [&](int reg, uint32_t width) {
                if (reg < load.src[0].value + 2 && load.src[0].value < reg + int(width))
                    stable_base = false;
            });
        const Value& offset = incoming[index].scalar[load.src[1].value];
        const int32_t immediate = int32_t(load.literal);
        if (!stable_base || !offset.uniform || !offset.event_defined || offset.events.empty() ||
            offset.hi == UINT32_MAX || offset.alignment < 4u || (load.literal & 3u) ||
            int64_t(offset.lo) + immediate < 0)
            continue;
        certificates.push_back({load.pc, uint32_t(load.src[0].value), uint32_t(load.src[1].value),
                                bytes, immediate, offset.lo, offset.hi, offset.alignment,
                                offset.events, offset.definitions, controls});
    }
    return certificates;
}

std::vector<uint32_t> rdna2_proven_raw_nested_wide_data_loads(
        const std::vector<Rdna2Inst>& ins) {
    std::vector<uint32_t> proven;
    if (ins.empty()) return proven;
    const auto parents = rdna2_proven_raw_immediate_wide_data_loads(ins);
    const auto needs_backing = rdna2_raw_wide_data_loads(ins);
    if (parents.empty() || needs_backing.empty()) return proven;
    std::unordered_map<uint32_t, size_t> by_pc;
    for (size_t i = 0; i < ins.size(); ++i) {
        if (ins[i].fmt == Rdna2Format::Unknown || !ins[i].len_dwords ||
            !by_pc.emplace(ins[i].pc, i).second) return {};
    }
    for (const Rdna2Inst& in : ins) {
        if (in.fmt != Rdna2Format::SOPP || in.is_end) continue;
        if (sopp_opcode_is_direct_branch(in.opcode)) {
            const int64_t target = static_cast<int64_t>(in.pc) +
                in.len_dwords + in.simm16;
            if (target <= static_cast<int64_t>(in.pc) || target > UINT32_MAX ||
                !by_pc.contains(static_cast<uint32_t>(target))) return {};
        } else if (!sopp_is_noop(in) && in.opcode != kSoppOpcodeBarrier) {
            return {};
        }
    }
    for (size_t child_index = 0; child_index < ins.size(); ++child_index) {
        const Rdna2Inst& child = ins[child_index];
        const int child_width = child.opcode == 0x2u ? 4 : 8;
        if (child.fmt != Rdna2Format::SMEM ||
            (child.opcode != 0x2u && child.opcode != 0x3u) ||
            child.dst.kind != OperandKind::SGPR ||
            // Numeric snapshots write ordinary SGPRs, not the emitter's typed VCC mask.
            child.dst.value < 0 || child.dst.value > 106 - child_width ||
            child.src[0].kind != OperandKind::SGPR ||
            child.src[0].value < 0 || child.src[0].value + 1 >= 106 ||
            child.src[1].kind != OperandKind::Special || child.src[1].value != 125 ||
            static_cast<int32_t>(child.literal) < 0 || (child.literal & 3u) ||
            !std::binary_search(needs_backing.begin(), needs_backing.end(), child.pc))
            continue;
        size_t parent_index = ins.size();
        for (size_t i = 0; i < child_index; ++i) {
            const Rdna2Inst& candidate = ins[i];
            if (candidate.fmt == Rdna2Format::SMEM &&
                (candidate.opcode == 0x2u || candidate.opcode == 0x3u) &&
                candidate.dst.kind == OperandKind::SGPR &&
                candidate.dst.value == child.src[0].value &&
                std::binary_search(parents.begin(), parents.end(), candidate.pc))
                parent_index = i;
        }
        if (parent_index == ins.size()) continue;
        bool stable = true;
        const RawWideLifetime child_lifetime(ins, by_pc, child_index,
                                             child.opcode == 0x2u ? 4u : 8u);
        for (size_t i = 0; i < child_index && stable; ++i) {
            const Rdna2Inst& preceding = ins[i];
            if (i > parent_index)
                for_each_scalar_write(preceding, [&](int base, uint32_t width) {
                    if (base >= 0 && base < child.src[0].value + 2 &&
                        base + static_cast<int>(width) > child.src[0].value)
                        stable = false;
                });
            if (i < parent_index && preceding.fmt == Rdna2Format::SOPP &&
                sopp_opcode_is_direct_branch(preceding.opcode)) {
                const int64_t target = static_cast<int64_t>(preceding.pc) +
                    preceding.len_dwords + preceding.simm16;
                if (target > static_cast<int64_t>(ins[parent_index].pc) &&
                    target <= static_cast<int64_t>(child.pc)) stable = false;
            }
            // A branch around the child can join a numeric reader with no child definition.
            // The parent-dominance check above does not cover this second edge.
            if (preceding.fmt == Rdna2Format::SOPP &&
                sopp_opcode_is_direct_branch(preceding.opcode)) {
                const int64_t target = static_cast<int64_t>(preceding.pc) +
                    preceding.len_dwords + preceding.simm16;
                if (target > static_cast<int64_t>(child.pc) &&
                    child_lifetime.has_reader_after_bypassed_load(
                        by_pc.at(static_cast<uint32_t>(target)))) stable = false;
            }
        }
        if (stable) proven.push_back(child.pc);
    }
    return proven;
}

std::vector<RawNestedWideChain> rdna2_owned_nested_wide_chains(
        const std::vector<Rdna2Inst>& ins) {
    if (std::getenv("PROSPER_XX_CHAINS") == nullptr) return {};   // EXPERIMENT
    if (std::any_of(ins.begin(), ins.end(), rdna2_may_write_guest_memory)) return {};
    const auto children = rdna2_proven_raw_nested_wide_data_loads(ins);
    const auto parents = rdna2_proven_raw_immediate_wide_data_loads(ins);
    std::vector<RawNestedWideChain> chains;
    for (uint32_t pc : children) {
        const auto child = std::find_if(ins.begin(), ins.end(),
            [pc](const Rdna2Inst& in) { return in.pc == pc; });
        if (child == ins.end()) return {};
        const Rdna2Inst* parent = nullptr;
        for (auto it = ins.begin(); it != child; ++it)
            if (it->fmt == Rdna2Format::SMEM &&
                (it->opcode == 0x2u || it->opcode == 0x3u) &&
                it->dst.kind == OperandKind::SGPR &&
                it->dst.value == child->src[0].value &&
                std::binary_search(parents.begin(), parents.end(), it->pc)) parent = &*it;
        if (!parent) return {};
        // One bounded hop only. The effective snapshots are short; offsets cannot authenticate
        // a giant allocation, negative addressing, or a later pointer chain.
        const uint32_t parent_bytes = parent->opcode == 0x2u ? 16u : 32u;
        const uint32_t child_bytes = child->opcode == 0x2u ? 16u : 32u;
        if (uint64_t(parent->literal) + parent_bytes > 0x100000u ||
            uint64_t(child->literal) + child_bytes > 0x100000u) continue;
        chains.push_back({parent->pc, child->pc, parent_bytes, child_bytes,
                          parent->literal, child->literal});
    }
    return chains;
}

} // namespace prosper::gpu
