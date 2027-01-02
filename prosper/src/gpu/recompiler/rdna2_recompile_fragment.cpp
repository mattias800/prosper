#include "gpu/recompiler/fragment_mask_words_off.hpp"
#include "gpu/recompiler/vertex_store_program.hpp"
#include "gpu/recompiler/unused_scalars.hpp"
#include "gpu/recompiler/fragment_mask_skips.hpp"
#include "gpu/recompiler/fragment_barycentrics.hpp"
#include "gpu/recompiler/graphics_user_data_entry.hpp"
#include "gpu/recompiler/rdna2_unread_lane_spills.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder.hpp"
#include "gpu/recompiler/rdna2_missing_register_reads.hpp"
#include "gpu/recompiler/spirv/fragment_reconvergence.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
// rdna2_to_spirv.cpp — see rdna2_to_spirv.hpp. Internal SpirvCompute builder + the VALU translator.
#include <atomic>
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/diagnostics/diagnostic_selectors.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_instruction_effects.hpp"
#include "gpu/recompiler/rdna2_launch_vgprs.hpp"
#include "gpu/recompiler/rdna2_launch_word_use.hpp"
#include "gpu/recompiler/fragment_wave_fold.hpp"
#include "gpu/recompiler/rdna2_native_fragment_collectives.hpp"
#include "gpu/recompiler/rdna2_populated_exec.hpp"
#include "gpu/recompiler/rdna2_native_parameter_base.hpp"
#include "gpu/recompiler/rdna2_nested_execz_ifs.hpp"
#include "gpu/recompiler/rdna2_fragment_terminal_tail.hpp"
#include "gpu/recompiler/rdna2_vector_word_marks.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_cf9200_contract.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_compute_contracts.hpp"
#include "gpu/recompiler/gta5/rdna2_gta5_packed_pointer.hpp"
#include "gpu/recompiler/indirect/rdna2_indirect_buffer_shadow.hpp"
#include "gpu/recompiler/indirect/rdna2_indirect_pointer_analysis.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <algorithm>
#include <bit>
#include <cstdarg>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/rdna2_alu_support.hpp"
#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_copy_continuation.hpp"
#include "gpu/recompiler/rdna2_recompile_shared.hpp"
#include "gpu/recompiler/rdna2_relative_vgpr_source.hpp"
#include "gpu/recompiler/rdna2_cfg_use_proofs.hpp"

namespace prosper::gpu {

void SpirvCompute::warn_fragment_float_mode_unavailable(uint32_t pc) {
    if (fragment_float_mode_warning) return;
    fragment_float_mode_warning = true;
    // Cold, bypass and direct compiles share the same bounded content/provenance warning.
    // Do not record a terminal rejection: this explicitly retains the legacy FP fallback.
    static std::mutex mutex;
    static std::set<std::pair<uint64_t, uint64_t>> warned;
    static bool overflow_reported = false;
    std::lock_guard lock(mutex);
    const auto identity = std::pair{diagnostic.program_address, fragment_program_hash};
    if (warned.contains(identity)) return;
    if (warned.size() >= 4096u) {
        if (!overflow_reported) {
            overflow_reported = true;
            fprintf(stderr, "[fragment-float-mode] warning identity limit reached; further "
                            "unavailable-mode comparison warnings suppressed\n");
        }
        return;
    }
    warned.insert(identity);
    fprintf(stderr, "[fragment-float-mode] program=0x%llx source=%016llx pc=%u "
                    "FLOAT_MODE=unavailable; eligible zero comparison retains host-dependent "
                    "legacy FP path; exact guest semantics unverified\n",
            static_cast<unsigned long long>(diagnostic.program_address),
            static_cast<unsigned long long>(fragment_program_hash), pc);
}



FragmentInterpolationLayout::FragmentInterpolationLayout() {
    for (auto& locations : parameter_locations) locations.fill(kUnusedLocation);
    system_locations.fill(kUnusedLocation);
}

FragmentInterpolationLayout fragment_interpolation_layout(
        const uint32_t* code, size_t dwords,
        const PixelSystemInputMapping* system_inputs,
        const PixelInputMapping* pixel_inputs) {
    FragmentInterpolationLayout layout;
    std::vector<Rdna2Inst> instructions;
    rdna2_walk(code, dwords, instructions);
    std::array<uint8_t, 32> selectors{};
    uint32_t highest_attribute = 0;
    bool has_attribute = false;
    for (const auto& instruction : instructions) {
        if (instruction.is_end) break;
        if (instruction.fmt != Rdna2Format::VINTRP || instruction.vintrp_attr >= 32) continue;
        const uint32_t attr = instruction.vintrp_attr;
        layout.attribute_mask |= 1u << attr;
        highest_attribute = std::max(highest_attribute, attr);
        has_attribute = true;
        if (instruction.opcode == 0 || instruction.opcode == 1)
            layout.smooth_mask |= 1u << attr;
        else if (instruction.opcode == 2 && instruction.src[0].value < 3)
            selectors[attr] |= static_cast<uint8_t>(1u << instruction.src[0].value);
    }
    if (pixel_inputs) {
        layout.passthrough_mask =
            pixel_inputs->effective_passthrough_mask() & layout.attribute_mask;
        // #3051: the guest's own FLAT_SHADE control bit, independent of which VINTRP opcode the
        // shader used to read the attribute (see PixelInputMapping::effective_flat_mask()). Computed
        // here, before the requires_geometry early-out below, because it must apply to every
        // fragment program -- not only ones that also need the portable interpolation-geometry
        // fallback.
        layout.flat_mask = pixel_inputs->effective_flat_mask() & layout.attribute_mask;
    }

    // P10/P20 have no ordinary Vulkan varying equivalent. P0 can retain the cheap Flat-input path
    // when it is the attribute's only interpolation mode; mixed P0+smooth needs the geometry copy too.
    for (uint32_t attr = 0; attr < 32; ++attr) {
        if (selectors[attr] & 0x3u) layout.requires_geometry = true;
        if ((selectors[attr] & 0x4u) && (layout.smooth_mask & (1u << attr)))
            layout.requires_geometry = true;
    }
    // Pull-model input is a distinct three-word linear plane, even when the guest never reads
    // explicit VINTRP parameters. Its producer cannot be replaced by ordinary smooth I/J.
    if (system_inputs && (system_inputs->addr & system_inputs->ena & (1u << 3)))
        layout.requires_geometry = true;
    if (!layout.requires_geometry) return layout;

    uint32_t location = has_attribute ? highest_attribute + 1 : 0;
    for (uint32_t attr = 0; attr < 32; ++attr) {
        for (uint32_t selector = 0; selector < 3; ++selector) {
            if (!(selectors[attr] & (1u << selector))) continue;
            if (location >= 32) { layout.valid = false; return layout; }
            layout.parameter_locations[attr][selector] = location++;
        }
    }
    if (system_inputs) {
        for (uint32_t field = 0; field < 7; ++field) {
            const uint32_t bit = 1u << field;
            if (!(system_inputs->addr & bit) || !(system_inputs->ena & bit)) continue;
            if (location >= 32) { layout.valid = false; return layout; }
            layout.system_locations[field] = location++;
        }
    }
    return layout;
}

// #2418: does this shader read SCC anywhere? Used to decide whether the fragment stage should pay for
// an exact wave vote when a mask op writes SCC. Deliberately CONSERVATIVE and whole-shader: it answers
// "could SCC ever be consumed", not "is this particular write live". A false positive costs one shader a
// subgroup-size requirement it might not have needed; a false NEGATIVE would silently drop the vote a
// consumer depends on. The readers come from the instruction-effects table (rdna2_program_reads_scc):
// its own copy here once listed SOP1 0x02/0x03 as s_cmov, which are reserved and s_mov_b32 -- so it
// charged almost every shader and missed a shader whose only reader was s_cmov_b32/b64 (0x05/0x06).
inline bool shader_reads_scc(const std::vector<Rdna2Inst>& ins) {
    return rdna2_program_reads_scc(ins);
}

// `in` leaves EXEC, SCC and the mask `test` wrote alone: compilers move loads and arithmetic between
// a test and its branch.
inline bool leaves_test_alone(const Rdna2Inst& in, const Rdna2Inst& test) {
    const auto& effects = rdna2_instruction_effects(in);
    if (rdna2_writes_scc(in.fmt, in.opcode) != Rdna2Answer::No || in.is_end ||
        effects.control != Rdna2ControlFlow::None || effects.m0_relative != Rdna2M0Relative::None ||
        rdna2_instruction_may_change_exec(in))
        return false;
    const int mask = test.dst.value;
    bool alone = !(writes_vcc_as_mask(in) && mask >= 105 && mask <= 107);
    for_each_scalar_write(in, [&](int base, uint32_t width) {
        const int last = base + static_cast<int>(width) - 1;
        alone &= base >= 0 && last < 126 && (base > mask + 1 || last < mask);
    });
    return alone;
}

// FRAGMENT alpha-test / clip() discard via a SCALAR BRANCH. A per-lane condition (v_cmp -> VCC) is folded
// into a saved-EXEC survivor mask by a 64-bit wave-mask op (s_and/s_andn2_b64 sDST,sDST,vcc — which on HW
// sets SCC = "any lane survives"), then `s_cbranch_scc0 <fwd>` skips the shading when NO lane survives; the
// block then narrows EXEC (s_wqm exec, sDST) and shades, and the export lowers to an OpKill of the failed
// lanes. Per-invocation the wave early-out is a pure optimization — running the block for a lane that will
// be OpKill'd at export is harmless — so the branch is safe to LINEARIZE (drop it, run the block straight-
// line) exactly like a forward s_cbranch_execz. Recognize it by the mask op that wrote the branch's SCC
// in the same block, with that mask and EXEC unchanged since, and by what it skips (fragment_mask_skips.hpp). Any other branch is a real one
// and takes the wave's vote. Returns the pc of each such branch.
// This is the shape of every Unity cutout / text draw; rejecting the branch dropped all of them (The Messenger's missing cutscene text, #102).
// Whether the program does nothing after `pc` but export and end.
bool only_exports_follow(const std::vector<Rdna2Inst>& ins, uint32_t pc) {
    for (const auto& in : ins) {
        if (in.pc <= pc) continue;
        if (in.is_end) return true;
        const bool waits = in.fmt == Rdna2Format::SOPP && (in.opcode == 0x00 || in.opcode == 0x0c);
        if (in.fmt != Rdna2Format::EXP && !waits) return false;
    }
    return false;
}

std::unordered_set<uint32_t> fragment_mask_test_branches(const std::vector<Rdna2Inst>& ins,
                                                         std::span<const uint32_t> code,
                                                         bool allow_b32_masks) {
    std::unordered_set<uint32_t> out;
    std::unordered_set<uint32_t> b32_mask_writer_pcs;
    std::unordered_set<uint32_t> block_entries;
    size_t active_count = 0;
    while (active_count < ins.size() && !ins[active_count].is_end) ++active_count;
    std::unordered_map<uint32_t, size_t> index_by_pc;
    for (size_t i = 0; i < active_count; ++i) index_by_pc.emplace(ins[i].pc, i);
    auto is_scalar_branch = [](const Rdna2Inst& candidate) {
        return candidate.fmt == Rdna2Format::SOPP &&
            (candidate.opcode == 0x02 ||
             (candidate.opcode >= 0x04 && candidate.opcode <= 0x09));
    };
    auto branch_target_pc = [](const Rdna2Inst& candidate) -> int64_t {
        return static_cast<int64_t>(candidate.pc) + candidate.len_dwords + candidate.simm16;
    };
    for (size_t i = 0; i < active_count; ++i) {
        if (!is_scalar_branch(ins[i])) continue;
        const int64_t target = branch_target_pc(ins[i]);
        if (target >= 0 && target <= UINT32_MAX)
            block_entries.insert(static_cast<uint32_t>(target));
    }

    // Transfer one instruction's one-word Wave32-mask provenance. The domain is a MUST fact: an
    // SGPR is present only when every path reaching this instruction proves that it contains a
    // complete Wave32 lane mask. This preserves masks through a conditional fall-through (the live
    // Astro alpha-test preamble) while intersecting away a compare performed on only one predecessor.
    auto transfer_b32_masks = [&](const Rdna2Inst& in,
                                  const std::unordered_set<int>& incoming,
                                  bool* mask_writer) {
        std::unordered_set<int> masks = incoming;
        auto tracked_mask_source = [&](const Operand& source) {
            return source.value == 126 ||
                   ((source.kind == OperandKind::SGPR ||
                     source.kind == OperandKind::Special) &&
                    incoming.contains(source.value));
        };
        bool writes_b32_mask = false;
        int mask_dst = -1;
        if (in.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(in.opcode)) {
            mask_dst = in.dst.kind == OperandKind::SGPR ? in.dst.value : 106;
            writes_b32_mask = true;
        } else if (in.fmt == Rdna2Format::SOP1 &&
                   (in.opcode == 0x03 || in.opcode == 0x07 || in.opcode == 0x09 ||
                    sop1_opcode_is_emitted_saveexec_b32(in.opcode))) {
            writes_b32_mask = tracked_mask_source(in.src[0]) && in.dst.value != 127;
            mask_dst = in.dst.value;
        } else if (in.fmt == Rdna2Format::SOP2 &&
                   (in.opcode == 0x0a ||
                    (in.opcode >= 0x0e && in.opcode <= 0x1c &&
                     (in.opcode & 1u) == 0))) {
            const bool real_mask_source = tracked_mask_source(in.src[0]) ||
                                          tracked_mask_source(in.src[1]);
            auto representable = [&](const Operand& source) {
                return tracked_mask_source(source) || source.kind == OperandKind::InlineInt;
            };
            writes_b32_mask = real_mask_source && representable(in.src[0]) &&
                              representable(in.src[1]) && in.dst.value != 127;
            mask_dst = in.dst.value;
        } else if (in.fmt == Rdna2Format::VOP3 &&
                   in.opcode >= 0x128 && in.opcode <= 0x12a &&
                   in.sdst.kind == OperandKind::SGPR) {
            writes_b32_mask = tracked_mask_source(in.src[2]);
            mask_dst = in.sdst.value;
        } else if (vop3b_fresh_carry_output(in)) {
            writes_b32_mask = true;
            mask_dst = in.sdst.value;
        }

        auto erase_written_words = [&](int base, uint32_t width) {
            for (uint32_t word = 0; word < width; ++word)
                masks.erase(base + static_cast<int>(word));
        };
        const uint32_t dst_width = scalar_write_width(in);
        if (dst_width) erase_written_words(in.dst.value, dst_width);
        if (in.fmt == Rdna2Format::VOPC && !vopc_is_cmpx(in.opcode) &&
            in.dst.kind == OperandKind::SGPR && in.dst.value <= 105)
            erase_written_words(in.dst.value, 1);
        if (vop3_writes_mask_sdst(in))
            erase_written_words(in.sdst.value,
                ((in.opcode >= 0x128 && in.opcode <= 0x12a) ||
                 vop3b_fresh_carry_output(in)) ? 1u : 2u);
        if (writes_b32_mask && mask_dst >= 0 && mask_dst != 126)
            masks.insert(mask_dst);
        if (mask_writer) *mask_writer = writes_b32_mask && mask_dst >= 0 && mask_dst != 126;
        return masks;
    };

    if (allow_b32_masks && active_count) {
        std::vector<std::unordered_set<int>> incoming(active_count);
        std::vector<bool> reachable(active_count, false);
        std::vector<size_t> worklist{0};
        reachable[0] = true;
        auto merge_into = [&](size_t successor, const std::unordered_set<int>& masks) {
            if (!reachable[successor]) {
                incoming[successor] = masks;
                reachable[successor] = true;
                worklist.push_back(successor);
                return;
            }
            std::unordered_set<int> intersection;
            for (int reg : incoming[successor])
                if (masks.contains(reg)) intersection.insert(reg);
            if (intersection != incoming[successor]) {
                incoming[successor] = std::move(intersection);
                worklist.push_back(successor);
            }
        };
        for (size_t cursor = 0; cursor < worklist.size(); ++cursor) {
            const size_t i = worklist[cursor];
            const auto outgoing = transfer_b32_masks(ins[i], incoming[i], nullptr);
            auto merge_pc = [&](int64_t pc) {
                if (pc < 0 || pc > UINT32_MAX) return;
                const auto found = index_by_pc.find(static_cast<uint32_t>(pc));
                if (found != index_by_pc.end()) merge_into(found->second, outgoing);
            };
            if (is_scalar_branch(ins[i])) {
                merge_pc(branch_target_pc(ins[i]));
                if (ins[i].opcode != 0x02 && i + 1 < active_count)
                    merge_into(i + 1, outgoing);
            } else if (i + 1 < active_count) {
                merge_into(i + 1, outgoing);
            }
        }
        for (size_t i = 0; i < active_count; ++i) {
            if (!reachable[i]) continue;
            bool writes_mask = false;
            (void)transfer_b32_masks(ins[i], incoming[i], &writes_mask);
            if (writes_mask) b32_mask_writer_pcs.insert(ins[i].pc);
        }
    }

    const Rdna2Inst* prev = nullptr;
    for (const auto& in : ins) {
        if (block_entries.contains(in.pc)) prev = nullptr;
        if (in.is_end) break;
        if (sopp_is_noop(in)) continue;                         // hints don't break the mask->branch pairing
        if (prev && leaves_test_alone(in, *prev)) continue;
        if (in.fmt == Rdna2Format::SOPP && in.opcode == 0x04 && in.simm16 > 0) {
            // scc0 FORWARD branch out of the program whose SCC was set by a 64-bit wave-mask op: SOP2
            // s_and_b64(0x0f) / s_or_b64(0x11) / s_xor_b64(0x13) / s_andn2_b64(0x15), or SOP1 s_and/or_saveexec_b64 (0x24/0x25),
            // writing a plain SGPR-pair kill mask. (A branch on a v_cmp/s_cmp SCC is a REAL uniform-if and is
            // NOT matched — prev would be a SOPC/ALU, not a mask op.)
            if (prev) {
                const bool b64_mask_sop2 = prev->fmt == Rdna2Format::SOP2 &&
                    (prev->opcode == 0x0f || prev->opcode == 0x11 ||
                     prev->opcode == 0x13 || prev->opcode == 0x15);
                // The same compiler alpha-test shape uses the one-word logical family when
                // SPI_PS_IN_CONTROL proves Wave32. The B32 result is then the complete wave mask,
                // and SCC is the same whole-wave early-out vote as for the B64 form.
                const bool b32_mask_sop2 = allow_b32_masks && prev->fmt == Rdna2Format::SOP2 &&
                    (prev->opcode == 0x0e || prev->opcode == 0x10 ||
                     prev->opcode == 0x12 || prev->opcode == 0x14) &&
                    b32_mask_writer_pcs.contains(prev->pc);
                const bool mask_sop2 = b64_mask_sop2 || b32_mask_sop2;
                bool mask_saveexec = prev->fmt == Rdna2Format::SOP1 &&
                                     (prev->opcode == 0x24 || prev->opcode == 0x25 ||
                                      prev->opcode == 0x37);
                // The kill mask may live in a plain SGPR pair (s0..s105) OR in VCC itself — DOLL's
                // alpha-cull PS does `s_andn2_b64 vcc, exec, vcc; s_cbranch_scc0 <null-export>` then
                // `s_mov_b64 exec, vcc; export`. The SOP2 dst field decodes VCC_LO as SGPR 106, and
                // emit_alu's mask ops route a 106/107 dst to rs.vcc, so the same linearization holds
                // (the branch is a whole-wave early-out; per-invocation the export's OpKill covers it).
                if ((mask_sop2 || mask_saveexec) && prev->dst.kind == OperandKind::SGPR &&
                    prev->dst.value <= 106 &&
                    mask_branch_skips_only_dead_lanes(
                        ins, code, static_cast<size_t>(prev - ins.data()),
                        static_cast<size_t>(&in - ins.data()), allow_b32_masks))
                    out.insert(in.pc);
            }
        }

        prev = is_scalar_branch(in) ? nullptr : &in;
    }
    return out;
}

PcrelDispatchInfo rdna2_pcrel_dispatch_info(const uint32_t* code, size_t dwords) {
    PcrelDispatchInfo out;
    if (!code || !dwords) return out;
    std::vector<Rdna2Inst> ins;
    const size_t program_dwords = rdna2_walk(code, dwords, ins);
    return detect_pcrel_dispatch(ins, code, dwords, program_dwords);
}

std::vector<uint32_t> mask_test_branches_for_test(const uint32_t* code, size_t dwords,
                                                  bool wave32) {
    std::vector<Rdna2Inst> ins;
    rdna2_walk(code, dwords, ins);
    const auto branches = fragment_mask_test_branches(ins, {code, dwords}, wave32);
    return std::vector<uint32_t>(branches.begin(), branches.end());
}

static uint32_t effective_fragment_wave_size(uint32_t requested_wave_size,
                                             size_t program_dwords,
                                             uint64_t program_hash) {
    if (requested_wave_size != 32 && requested_wave_size != 64) return 0;
    // Compatibility for the one captured Astro fragment whose older producer omitted
    // SPI_PS_IN_CONTROL.PS_W32_EN. Its complete byte identity proves the same Wave32 contract; that
    // contract must select both one-word mask semantics and a 32-lane native subgroup.
    const bool legacy_wave32 = requested_wave_size == 64 && program_dwords == 3142 &&
        program_hash == 0x616dd4c0b241fbb1ull;
    return requested_wave_size == 32 || legacy_wave32 ? 32u : 64u;
}

uint32_t fragment_effective_wave_size_for_test(uint32_t requested_wave_size,
                                               size_t program_dwords,
                                               uint64_t program_hash) {
    return effective_fragment_wave_size(requested_wave_size, program_dwords, program_hash);
}

bool rdna2_fragment_compiles_wave64(const uint32_t* code, size_t program_dwords) {
    return code && program_dwords &&
           effective_fragment_wave_size(64, program_dwords,
                                        shader_program_hash(code, program_dwords)) == 64;
}

// Whether Kept binds a barycentric word that Observed leaves out.
static bool keeps_unobserved_barycentrics(const uint32_t* code, size_t dwords,
                                          const PixelSystemInputMapping* inputs) {
    if (!inputs || inputs->barycentrics == PixelBarycentrics::Unavailable) return false;
    std::vector<Rdna2Inst> program;
    rdna2_walk(code, dwords, program);
    return barycentric_words(*inputs, program, InterpolationWordUse::Kept).bound !=
           barycentric_words(*inputs, program, InterpolationWordUse::Observed).bound;
}

// NOLINTNEXTLINE(readability-function-size): it was this long before the changed parameter
std::vector<uint32_t> recompile_fragment_impl(
    const uint32_t* code, size_t dwords, const ShaderResourceTable* rt,
    const PixelSystemInputMapping* system_inputs, uint32_t pcrel_dispatch_target,
    const FragmentInterpolationLayout* interpolation, uint32_t wave_size,
    const RecompileDiagnosticContext& diagnostic, FragmentFloatMode float_mode,
    FloatTransportConfig float_transport, FragmentFloatFlags float_flags,
    FragmentExportFormats export_formats, FragmentLaunchRsrc1 launch,
    uint32_t native_storage_format_support, InterpolationWordUse::Lanes barycentric_lanes,
    BranchRoute branches, bool* structure_cannot_hold_a_mask) {
    if ((wave_size != 32 && wave_size != 64) || !float_mode.canonical() ||
        !float_transport.canonical() || !float_flags.canonical() || !export_formats.canonical() ||
        !launch.canonical() || (system_inputs && !system_inputs->parameter_launch.canonical()))
        return {};
    std::vector<Rdna2Inst> ins;
    const size_t program_dwords = rdna2_walk(code, dwords, ins);
    const uint64_t program_hash = shader_program_hash(code, program_dwords);
    const uint32_t effective_wave_size =
        effective_fragment_wave_size(wave_size, program_dwords, program_hash);
    const WaveFolds folds = pcrel_dispatch_target == UINT32_MAX
                                ? rewrite_wave_folds(code, dwords, effective_wave_size)
                                : WaveFolds{};
    if (!folds.pcs.empty() && skip_to_native_fragment_collectives()) return {};
    if (!folds.code.empty()) {
        code = folds.code.data();
        ins.clear();
        rdna2_walk(code, dwords, ins);
    }
    rdna2_wrap_constant_lanes(ins, effective_wave_size);
    // Preserve every successful original module, including its instruction/id ordering. The
    // guarded retry is where the missing real entry service must replace the legacy fallback.
    const auto parameter_base =
        system_inputs && arbitrary_placeholder_retry_active()
            ? native_parameter_base_plan(system_inputs->parameter_launch, code, dwords)
            : nullptr;
    // Unsupported scalar writes can replace launch MODE authority. Inspect the original stream
    // before specialization or dead EXEC can hide them. Future MODE support needs ordered state.
    for (const auto& in : ins) {
        if ((in.fmt == Rdna2Format::SOPK && (in.opcode == 0x13u || in.opcode == 0x15u)) ||
            (in.fmt == Rdna2Format::SOPP && (in.opcode == 0x24u || in.opcode == 0x25u))) {
            log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                                     "fragment mode write unsupported pc=%u op=0x%x",
                                     in.pc, in.opcode);
            return {};
        }
    }
    // The front half can publish an exact-PC raw x2 binding from the original code while
    // PC-relative specialization removes its direct uses. Keep that binding out of an
    // unrelated scalar load's fallback even when the selected stream omits the load.
    const auto original_raw_x2_data = rdna2_proven_raw_x2_data_loads(ins);
    const auto original_raw_wide_data = rdna2_raw_wide_data_loads(ins);
    const auto original_raw_immediate_wide_data =
        rdna2_proven_raw_immediate_wide_data_loads(ins);
    const auto original_owned_raw_wide_data = rdna2_owned_raw_wide_data_loads(ins);
    if (pcrel_dispatch_target != UINT32_MAX) {
        const PcrelDispatchInfo dispatch = rdna2_pcrel_dispatch_info(code, dwords);
        if (!specialize_pcrel_dispatch(ins, dispatch, pcrel_dispatch_target)) {
            log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                                     "pcrel dispatch specialization target=%u",
                                     pcrel_dispatch_target);
            return {};
        }
    }
    const StaticScratchLayout scratch = analyze_static_scratch(ins);

    // Preserve hardware target locations. MRT0 and MRT1 are backed by real Vulkan attachments; later
    // targets remain unsupported and must never be silently remapped to location 0 (#635).
    constexpr uint32_t kMrtzDepth = 1u << 0;
    constexpr uint32_t kMrtzStencil = 1u << 1;
    constexpr uint32_t kMrtzSampleMask = 1u << 2;
    constexpr uint32_t kMrtzAlpha = 1u << 3;
    uint32_t color_mask = 0;
    bool exports = false;
    bool has_null_export = false;
    bool has_depth_export = false;
    bool has_sample_mask_export = false;
    bool has_stencil_export = false;
    for (const auto& in : ins) {
        if (in.is_end) break;
        if (in.fmt != Rdna2Format::EXP) continue;
        exports = true;
        if (in.exp_target < kFragmentColorOutputs) color_mask |= 1u << in.exp_target;
        else if (in.exp_target == 8 && !in.exp_compr) {
            has_depth_export |= (in.exp_en & kMrtzDepth) != 0;
            has_sample_mask_export |= (in.exp_en & kMrtzSampleMask) != 0;
            has_stencil_export |= (in.exp_en & kMrtzStencil) != 0;
        }
        else if (in.exp_target == 9) has_null_export = true;
    }
    // A NULL export is a real fragment-shader terminator. Depth/stencil-only draws use it after
    // narrowing EXEC to the surviving samples, so the module intentionally has no color outputs.
    // Keep other unsupported MRT-only programs fail-visible instead of accepting every no-color PS.
    // Without any export, what a program stores is its result: Nanite's raster passes write depth and
    // triangle with one image atomic.
    const bool only_stores = !exports && program_stores_to_memory({code, dwords});
    if (!color_mask && !has_null_export && !has_depth_export && !has_sample_mask_export &&
        !has_stencil_export && !only_stores) {
        if (pcrel_dispatch_target != UINT32_MAX)
            log_recompile_diagnostic(
                diagnostic, "recompile-reject", "terminal",
                "fragment has no supported export dwords=%zu ins=%zu first=%08x last=%08x "
                "pcrel-target=%u",
                dwords, ins.size(), dwords ? code[0] : 0u,
                dwords ? code[dwords - 1] : 0u, pcrel_dispatch_target);
        else
            log_recompile_diagnostic(
                diagnostic, "recompile-reject", "terminal",
                "fragment has no supported export dwords=%zu ins=%zu first=%08x last=%08x",
                dwords, ins.size(), dwords ? code[0] : 0u,
                dwords ? code[dwords - 1] : 0u);
        return {};
    }

    const FragmentInterpolationLayout derived_interpolation = interpolation
        ? *interpolation : fragment_interpolation_layout(code, dwords, system_inputs);
    if (!derived_interpolation.valid) {
        log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                                 "invalid fragment interpolation layout");
        return {};
    }
    SpirvCompute b;
    b.texture_tables = texture_table_uses(ins, rt, effective_wave_size == 32);
    // Specialization may have rewritten the instruction inventory. Such a stream retains its
    // ordinary lowering; it cannot inherit the original program's parameter service.
    if (parameter_base && native_parameter_base_region(*parameter_base, ins))
        b.native_parameter_base = parameter_base;
    if (pcrel_dispatch_target == UINT32_MAX) {
        const auto tails = rdna2_fragment_terminal_tail(code, dwords, ins);
        if (!tails.instructions.empty() && (!tails.wave32_only || effective_wave_size == 32)) {
            b.saved_mask_liveness_instructions = ins;
            b.saved_mask_liveness_instructions.insert(b.saved_mask_liveness_instructions.end(),
                                                      tails.instructions.begin(),
                                                      tails.instructions.end());
        }
    }
    b.diagnostic = diagnostic;
    b.native_storage_format_support = native_storage_format_support & kDrawStorageFormats;
    b.draw_atomics_in_guest_memory =
        (native_storage_format_support & kDrawImageAtomicsInGuestMemory) != 0;
    b.storage_buffer_int64_atomics = b.draw_atomics_in_guest_memory;
    b.fragment_float_mode = float_mode;
    b.fragment_float_flags = float_flags;
    b.float_transport = float_transport;
    b.fragment_program_hash = program_hash;
    b.wave_folds = folds.pcs;
    b.wave_size = effective_wave_size;
    const char* unbounded = nullptr;
    b.allocated_vgprs =
        fragment_relative_read_allocation(ins, launch, effective_wave_size, &unbounded);
    if (unbounded)
        std::fprintf(stderr,
                     "[relative-read-unbounded] program=0x%llx reason=%s rsrc1=0x%x: a computed "
                     "VGPR index is judged as reaching any register\n",
                     static_cast<unsigned long long>(diagnostic.program_address), unbounded,
                     launch.value);
    for (uint32_t mrt = 0; mrt < kFragmentColorOutputs; ++mrt)
        b.color_output_class[mrt] = export_formats.output_class(mrt);
    b.begin_fragment(rt, color_mask);
    // SPI_PS_IN_CONTROL.PS_W32_EN proves that EXEC_HI/VCC_HI are unused and the low-half mask
    // operations below represent the complete wave. Keep the older byte-exact captured exception
    // until every replay/capture producer carries the stage register into this entry point.
    b.allow_b32_masks = effective_wave_size == 32;
    // Fragment I/O value tap (PROSPER_FS_TAP=draw:pc): redirect the MRT0 colour export to the intermediate
    // VGPR produced at that PC so the rendered frame visualises the value. The `draw:` prefix is consumed by
    // gpu_replay (which re-recompiles only that draw's FS). Parse the same complete selector here so an
    // invalid or overflowing PC cannot silently become PC zero or truncate to 32 bits.
    b.tap_pc = static_cast<uint32_t>(compiler_choice(CompilerChoice::FragmentTapPc, [] {
      if (const char* tap = getenv("PROSPER_FS_TAP")) {
        uint64_t draw = 0;
        uint32_t pc = 0;
        if (parse_fragment_tap_selector(tap, draw, pc)) return pc;
      }
      return UINT32_MAX;
    }));
    b.declare_guest_scratch(scratch);
    b.fragment_interpolation = &derived_interpolation;
    // P0-only attributes retain the cheap Flat varying path. Mixed smooth/explicit-parameter reads
    // are legal with the portable geometry stage and use separate packed locations there.
    if (!derived_interpolation.requires_geometry) {
        for (const auto& in : ins) {
            if (in.is_end) break;
            if (in.fmt == Rdna2Format::VINTRP && in.opcode == 2)
                b.flat_attrs.insert(in.vintrp_attr);
        }
    }
    RegState rs;
    rs.vcc = b.bfalse();
    rs.scc = b.bfalse();
    const auto native_exec = fragment_collective_entry_exec(b);
    rs.exec = native_exec ? native_exec : b.btrue();
    rs.exec_narrowed = native_exec != 0;
    rs.populated_exec = native_exec;
    if (!native_exec) b.whole_quad_masks.insert(rs.exec);
    if (b.wave_size == 64) {
        auto scalar_only = proven_wave64_vcc_b32_low_only_pcs(ins, /*include_logical*/ true,
                                                              /*include_high_cselect*/ true);
        // Proven scalar-only selects retain generic lowering and its entry/width contract.
        b.vcc_b32_low_only_pcs = std::move(scalar_only);
        b.vcc_b32_low_only_analysis_done = true;
    }
    // Which S_LOAD_DWORDX2 loads are descriptor-table POINTERS rather than data. Seeded here, not
    // only in the CFG dispatcher: a shader emitted straight-line otherwise carries an empty set and
    // its SRT pointer load reaches the constant-buffer path and rejects the whole shader (#3616).
    seed_smem_pointer_provenance(rs, ins, b.wave_size);
    load_graphics_user_data(b, rs, ins, rt);
    rt = guest_resources(rt);
    if (!retain_original_owned_raw_wide_proof(rs, original_owned_raw_wide_data)) {
        log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                                 "specialization lacks original owned raw wide source authority");
        return {};
    }
    rs.smem_raw_x2_data_loads.insert(original_raw_x2_data.begin(),
                                     original_raw_x2_data.end());
    rs.smem_raw_wide_data_loads.insert(original_raw_wide_data.begin(),
                                       original_raw_wide_data.end());
    rs.smem_raw_immediate_wide_data_loads.insert(
        original_raw_immediate_wide_data.begin(), original_raw_immediate_wide_data.end());
    // #2418: a static property of the decoded stream, set once and never mutated during emission.
    // Gates the fragment SCC re-arm after mask ops so only shaders that actually consume SCC pay the
    // exact-wave-vote's subgroup-size requirement.
    rs.reads_scc = shader_reads_scc(ins);
    // The explicit launch inventory, when this draw supplies its PS input registers. Without it
    // the launch profile is unknown and no absent word may be called unloaded (#5174).
    std::vector<LaunchVgpr> launch_inventory;
    if (system_inputs)
        launch_inventory =
            pixel_launch_vgprs(*system_inputs, derived_interpolation.requires_geometry, &ins,
                               barycentric_lanes, b.wave_size);
    if (system_inputs && !derived_interpolation.requires_geometry)
        announce_altered_interpolation(diagnostic.program_address, ins);
    uint32_t unbound_barycentrics = 0;
    for (const auto& word : launch_inventory)
        if (word.demanded && word.state == LaunchVgprState::Unsupplied)
            unbound_barycentrics |= 1u << word.field;
    if (unbound_barycentrics)
        announce_unbound_barycentrics(diagnostic.program_address, system_inputs->barycentrics,
                                      unbound_barycentrics);
    if (system_inputs) {
        // Retain supplied and partial launch bindings (rdna2_launch_vgprs). Reserved,
        // and loaded-but-unsupplied, words stay absent so seeding marks them placeholders. Vulkan
        // exposes the four floating-point position terms as FragCoord.xyzw, except that the
        // guest's W is FragCoord.w's reciprocal (guest_pixel_position_component).
        for (const auto& launch : launch_inventory) {
            if (launch.state != LaunchVgprState::Supplied &&
                launch.state != LaunchVgprState::Partial)
                continue;
            uint32_t value = 0;
            if (launch.field <= 6) {
                value = derived_interpolation.requires_geometry
                            ? b.system_interpolation_component(launch.field, launch.component)
                            : b.barycentric_component(launch.field, launch.component);
                if (!value) {
                    log_recompile_diagnostic(
                        diagnostic, "recompile-reject", "terminal",
                        "missing fragment system interpolation field=%u component=%u", launch.field,
                        launch.component);
                    return {};
                }
            } else if (launch.field >= 8 && launch.field <= 11) {
                value = b.guest_pixel_position_component(launch.field - 8);
            } else if (launch.field == 12) {
                value = b.fragment_front_face_word(system_inputs->front_face_encoding);
            } else if (launch.field == 13) {
                value = b.fragment_ancillary_layer_bits();
                announce_unbound_ancillary_bits(
                    diagnostic.program_address,
                    ancillary_bits_to_announce(
                        *system_inputs, launch_word_bits_read(ins, launch.vgpr, b.wave_size)));
            }
            if (value) rs.vreg[static_cast<int>(launch.vgpr)] = value;
        }
    }
    b.loop_widens_quads =
        !native_fragment_collective_retry_active() && loop_contains_quad_widening(ins);
    auto safe_branches = safe_execz_branches(ins);
    b.mask_words_by_ballot = branches == BranchRoute::MaskWords;
    b.structured_body_failed = branches == BranchRoute::Dispatcher || b.mask_words_by_ballot;
    b.whole_body_dispatcher = b.mask_words_by_ballot;
    if (branches == BranchRoute::NestedIfs)
        safe_branches.merge(nested_execz_ifs(ins, safe_branches));
    // A readfirstlane waterfall (#273) runs once, each lane with its own value. A ballot in it would
    // then name lanes of other passes, so where masks are read by ballot the loop stays a loop.
    if (!b.mask_words_by_ballot)
        for (uint32_t wpc : waterfall_branches(ins)) safe_branches.insert(wpc);
    // FRAGMENT-only: also linearize alpha-test / clip() kill-mask s_cbranch_scc0/scc1 early-outs (Unity
    // cutout + text draws). Merged into the same set so emit_alu drops the branch and detect_forward_if
    // skips it; the block's EXEC narrow + the export's OpKill do the per-invocation discard (#102). This is
    // NOT added for the vertex/compute shells (their scc branches are real uniform-ifs / NGG culling).
    for (uint32_t pc : fragment_mask_test_branches(ins, {code, dwords}, b.allow_b32_masks))
        safe_branches.insert(pc);
    std::array<bool, kFragmentColorOutputs> exported{};
    auto exp_fn = [&](RegState& state, const Rdna2Inst& in) -> bool { // EXP MRT0/MRT1 -> matching output
        // An export while EXEC is narrowed (lanes killed by an alpha test / v_cmpx and not restored to
        // all-on) must not write the inactive lanes. Lower it to a real fragment discard: OpKill the lanes
        // whose EXEC bit is false, then export from the survivors under full EXEC. This is exactly the
        // alpha-tested-sprite shape (image_sample -> v_cmp alpha<ref -> s_andn2 saved,saved,vcc -> s_wqm
        // exec,saved -> shade -> export): the surviving lanes are the ones that passed the test. (When EXEC
        // was never narrowed this is a no-op — the common sRGB/tonemap restore-then-export path.)
        if (state.exec_narrowed) {
            // The mask is true for every lane that is left, and keeps what is known of those lanes.
            const bool lanes_discarded = b.lanes_discarded;
            b.discard_unless(state.exec);
            // Nothing is left that could miss them.
            if (only_exports_follow(ins, in.pc)) b.lanes_discarded = lanes_discarded;
            state.exec_narrowed = false;
        }
        // MRTZ (target 8): EN bit 0 exports depth from VSRC0 and bit 2 exports sample coverage from
        // VSRC2. Vulkan represents those as FragDepth and SampleMask[0], respectively. Bit 1 is
        // the stencil reference (StencilExport): refused on a device that cannot take one. COMPR
        // MRTZ and the bit-3 alpha-to-coverage payload are unmodeled. No bits at all is what a
        // program runs with an empty EXEC: the discard above is all it does.
        if (in.exp_target == 8) {
            if (in.exp_compr || (in.exp_en & kMrtzAlpha)) return false;
            const bool exports_stencil =
                (in.exp_en & kMrtzStencil) != 0 && export_formats.stencil != StencilExport::Unused;
            if (exports_stencil && export_formats.stencil == StencilExport::Refused) {
                log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                                         "stencil-export-unavailable pc=%u", in.pc);
                return false;
            }
            const bool exports_depth = (in.exp_en & kMrtzDepth) != 0;
            const bool exports_sample_mask = (in.exp_en & kMrtzSampleMask) != 0;
            bool eok = true;
            const uint32_t z = exports_depth
                ? operand_bits(b, state, in, in.src[0], &eok) : 0;
            const uint32_t sample_mask = exports_sample_mask
                ? operand_bits(b, state, in, in.src[2], &eok) : 0;
            const uint32_t stencil =
                exports_stencil ? operand_bits(b, state, in, in.src[1], &eok) : 0;
            if (!eok) return false;
            if (exports_depth) b.export_depth(z);
            if (exports_stencil)
                b.export_stencil(b.ibin(Op_BitwiseAnd,
                                        export_formats.stencil == StencilExport::OpValue
                                            ? b.ibin(Op_ShiftRightLogical, stencil, b.uconst(8))
                                            : stencil,
                                        b.uconst(0xff)));
            if (exports_sample_mask) b.export_sample_mask(sample_mask);
            return true;
        }
        if (in.exp_target < exported.size()) {
            // EN (Table 56) selects which VSRC channels the export sends; hardware does not update
            // disabled components. The executor maps this mask to Vulkan colorWriteMask, so the SPIR-V
            // value in a disabled channel is irrelevant and must not force a read of a stale VGPR.
            if (in.exp_en == 0) return true;
            bool eok = true;   // a Special (wave-mask) source has no data value — reject, don't export 0 (#134)
            if (in.exp_compr) {
                // COMPR: the 4 channels are two 16-bit pairs — src[0] holds (r,g), src[1] holds
                // (b,a). SPI_SHADER_COL_FORMAT says what a half IS: f16 for the pkrtz'd
                // tonemap/sRGB output, but unorm16/snorm16/u16/s16 for the other compressed
                // formats. Decoding every one as f16 is what zeroed Kena's lighting channels (#4703).
                const ColorExportFormat format = export_formats.compressed_format(in.exp_target);
                const FragmentOutputClass output_class = export_formats.output_class(in.exp_target);
                const uint32_t p0 = (in.exp_en & 0x3u)
                    ? operand_bits(b, state, in, in.src[0], &eok) : b.uconst(0);
                const uint32_t p1 = (in.exp_en & 0xCu)
                    ? operand_bits(b, state, in, in.src[1], &eok) : b.uconst(0);
                const auto channel = [&](uint32_t enable, uint32_t packed, uint32_t which) {
                    return (in.exp_en & enable)
                               ? b.compressed_export_channel(packed, which, format, output_class)
                               : b.uconst(0);
                };
                const uint32_t red = channel(0x1u, p0, 0), green = channel(0x2u, p0, 1);
                const uint32_t blue = channel(0x4u, p1, 0), alpha = channel(0x8u, p1, 1);
                b.export_color(in.exp_target, red, green, blue, alpha);
            } else {
                b.export_color(in.exp_target,
                               (in.exp_en & 0x1u) ? operand_bits(b, state, in, in.src[0], &eok) : b.uconst(0),
                               (in.exp_en & 0x2u) ? operand_bits(b, state, in, in.src[1], &eok) : b.uconst(0),
                               (in.exp_en & 0x4u) ? operand_bits(b, state, in, in.src[2], &eok) : b.uconst(0),
                               (in.exp_en & 0x8u) ? operand_bits(b, state, in, in.src[3], &eok) : b.uconst(0));
            }
            if (!eok) return false;
            exported[in.exp_target] = true;
        }
        return true;   // NULL carries the EXEC/discard effect above; ignore additional exports for now
    };
    // cmpx is now ALLOWED (allow_exec_update=true): a fragment divergent-if (v_cmpx ... s_mov exec,saved)
    // is handled by EXEC predication like compute, and the export is guarded above. Memory ops need a
    // resource table. Loops (if any) are reconstructed by emit_body.
    b.active_lane_reads = readfirst_with_a_lane_on(ins, /*at_entry=*/true);
    for (const auto& [pc, op] : b.wave_folds) b.active_lane_reads.insert(pc);
    rs.active_lane_reads = &b.active_lane_reads;
    seed_vector_word_definedness(
        rs, ins, /*native_interpolation=*/true, b.wave_size,
        system_inputs && pixel_launch_profile_known(*system_inputs) ? &launch_inventory : nullptr,
        b.allocated_vgprs);
    configure_pixel_placeholder_origins(rs, launch_inventory,
                                        system_inputs && pixel_launch_profile_known(*system_inputs),
                                        system_inputs ? &system_inputs->parameter_launch : nullptr);
    b.placeholder_origin_program = rs.placeholder_origin_program;
    b.separate_addtid_spills = separate_addtid_spills(ins, b.wave_size);
    b.looped_addtid_offsets = addtid_spills_in_loops(ins);
    b.whole_lane_vgprs = find_whole_lane_vgprs(ins, b.wave_size);
    b.unread_lane_spill_pcs = unread_lane_spills(ins, b.wave_size, b.whole_lane_vgprs);
    b.left_loop_lane_write_pcs = lane_writes_in_left_loops(ins, b.whole_lane_vgprs);
    b.own_lane_readfirst = exact_own_lane_readfirst(ins, b.wave_size, /*entry_full=*/false);
    if (b.mask_words_by_ballot)   // its waterfalls loop, so the first lane is another one per pass
        std::erase_if(b.own_lane_readfirst,
                      [](const auto& read) { return read.second == ReadfirstRoute::Waterfall; });
    SavedMaskCopyFragmentDispatchScope copy_dispatch_scope(b, rs, ins, code, dwords,
                                                           pcrel_dispatch_target);
    if (!emit_body(b, rs, ins, safe_branches, rt, /*allow_exec_update*/true, /*allow_smem*/rt != nullptr, exp_fn, code, dwords)) {
        *structure_cannot_hold_a_mask |= b.structure_cannot_hold_a_mask;
        if (getenv("PROSPER_DBG") && pcrel_dispatch_target != UINT32_MAX)
            log_recompile_diagnostic(diagnostic, "recompile-reject", "consequent",
                                     "pcrel target=%u body failed", pcrel_dispatch_target);
        return {};
    }
    if (b.mask_words_taken_by_ballot && b.lanes_discarded) {
        // A lane the program discards takes no part in a ballot, and the guest's masks keep its bit.
        log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                                 "mask-words-by-ballot in a program that discards lanes");
        return {};
    }
    // ANY colour slot counts, not just the first two. This tested `exported[0] || exported[1]` while
    // the array was sized 2, which read as "did anything export"; once the shell carries eight
    // outputs it silently became "did MRT0 or MRT1 export", and a shader whose only colour output is
    // MRT2+ was rejected outright -- dropping its draws rather than its attachments. The guard's
    // purpose is unchanged: a fragment program that emits no colour, no NULL, no depth and no sample
    // mask is still fail-visible.
    const bool exported_any_color =
        std::any_of(exported.begin(), exported.end(), [](bool e) { return e; });
    if (!exported_any_color && !has_null_export && !has_depth_export && !has_sample_mask_export &&
        !has_stencil_export && !only_stores) {
        if (pcrel_dispatch_target != UINT32_MAX)
            log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                                     "emitted no fragment color pcrel-target=%u",
                                     pcrel_dispatch_target);
        else
            log_recompile_diagnostic(diagnostic, "recompile-reject", "terminal",
                                     "emitted no fragment color");
        return {};
    }
    const auto prim_mask =
        system_inputs ? pixel_parameter_sgpr(system_inputs->parameter_launch) : std::nullopt;
    if (prim_mask && refuse_launch_system_read(b, ins, *prim_mask, 1)) return {};
    auto module = b.finish();
    retain_missing_register_reads(b, ins, module);
    return module;
}

namespace {
std::atomic<int> mask_words_off{0};
}
FragmentMaskWordsOff::FragmentMaskWordsOff() noexcept {
    ++mask_words_off;
}
FragmentMaskWordsOff::~FragmentMaskWordsOff() {
    --mask_words_off;
}

std::vector<uint32_t>
recompile_fragment(const uint32_t* code, size_t dwords, const ShaderResourceTable* rt,
                   const PixelSystemInputMapping* system_inputs, uint32_t pcrel_dispatch_target,
                   const FragmentInterpolationLayout* interpolation, bool wave32,
                   RecompileDiagnosticContext diagnostic, FragmentFloatMode float_mode,
                   FloatTransportConfig float_transport, FragmentFloatFlags float_flags,
                   FragmentExportFormats export_formats, FragmentLaunchRsrc1 launch,
                   uint32_t native_storage_format_support) {
    bool structure_cannot_hold_a_mask = false;
    std::span<const uint32_t> program(code, dwords);
    const auto compile = [&](InterpolationWordUse::Lanes barycentric_lanes, BranchRoute branches) {
        return recompile_fragment_impl(program.data(), program.size(), rt, system_inputs,
                                       pcrel_dispatch_target, interpolation, wave32 ? 32u : 64u,
                                       diagnostic, float_mode, float_transport, float_flags,
                                       export_formats, launch, native_storage_format_support,
                                       barycentric_lanes, branches, &structure_cannot_hold_a_mask);
    };
    return recompile_with_arbitrary_placeholders(diagnostic, [&] {
        RecompileDiagnosticAttempt observed;
        structure_cannot_hold_a_mask = false;
        auto module = compile(InterpolationWordUse::Observed, BranchRoute::Usual);
        if (native_fragment_collectives_awaited()) return std::vector<uint32_t>{};
        const auto retry = [&](const char* name, InterpolationWordUse::Lanes lanes,
                               BranchRoute branches) {
            RecompileDiagnosticAttempt attempt;
            module = compile(lanes, branches);
            if (!module.empty()) {
                observed.replace_with(attempt);
                return true;
            }
            observed.note_failed_retry(name, attempt);
            attempt.discard();
            return native_fragment_collectives_awaited();   // the others would be for nothing
        };
        // A refused program is compiled again with the I/J words it merely keeps: the emitter
        // selects between a new and an old value per lane, and the old one then has a value.
        if (module.empty() && keeps_unobserved_barycentrics(code, dwords, system_inputs) &&
            retry("kept-barycentrics", InterpolationWordUse::Kept, BranchRoute::Usual))
            return module;
        constexpr const char* kLoopCarry = "fabricated on the back edge";
        const auto last_reason = [&] {
            std::string why = pending_reject_reason(diagnostic.program_address);
            // Of the last attempt only: the reasons of the failed ones stand behind each other.
            if (const size_t last = why.rfind("retry="); last != std::string::npos)
                why.erase(0, last);
            return why;
        };
        const auto misses_a_value = [&] {
            const std::string why = last_reason();
            return why.find("fabricated-fresh-mask-source") != std::string::npos ||
                   why.find(kLoopCarry) != std::string::npos ||
                   why.find("hard-placeholder") != std::string::npos ||
                   why.find("launch-system-word") != std::string::npos;
        };
        // Every layout reads a word that no path wrote, and one without the unused scalars leaves out
        // only reads that decide nothing: the others wait for the retry. What a loop carries is a
        // matter of its layout.
        if (module.empty() && misses_a_value() &&
            last_reason().find(kLoopCarry) == std::string::npos && defer_other_routes())
            return module;
        if (module.empty() && !wave32 && has_nested_execz_ifs(code, dwords) &&
            retry("nested-ifs", InterpolationWordUse::Observed, BranchRoute::NestedIfs))
            return module;
        // The dispatcher joins what those arms leave. It is slower on the GPU, so it comes last, and
        // no other refusal of the structured body is its to overrule.
        if (module.empty() && structure_cannot_hold_a_mask &&
            retry("dispatcher", InterpolationWordUse::Observed, BranchRoute::Dispatcher))
            return module;
        // It is for the words of a mask and for the branches on them. A value that the program never
        // wrote is not its business, and in the dispatcher the reader would no longer be found.
        const auto by_ballot = [&](const char* name) {
            return !wave32 && !mask_words_off && !misses_a_value() &&
                   retry(name, InterpolationWordUse::Observed, BranchRoute::MaskWords);
        };
        if (module.empty() && by_ballot("mask-words-by-ballot")) return module;
        if (module.empty() && pcrel_dispatch_target == UINT32_MAX) {
            const auto useful = reduced_program(code, dwords, wave32 ? 32u : 64u);
            if (!useful.empty()) {
                const auto original = std::exchange(program, useful);
                const bool compiled = retry("without-unused-scalars",
                                            InterpolationWordUse::Observed, BranchRoute::Usual) ||
                                      by_ballot("without-unused-scalars-by-ballot");
                program = original;
                if (compiled) return module;
            }
        }
        observed.commit();
        return module;
    });
}

std::vector<uint32_t> recompile_fragment_wave32_for_test(
        const uint32_t* code, size_t dwords) {
    return recompile_fragment(code, dwords, nullptr, nullptr,
                              UINT32_MAX, nullptr, true,
                              {RecompileDiagnosticStage::Fragment, 0});
}

namespace {


}  // namespace

namespace {

// A no-GS NGG program is split into two machine-code allocations by the guest compiler: the
// logical vertex producer writes one compact per-vertex LDS record, then a compiler-generated NGG
// wrapper culls/compacts primitives and exports fields from that record.  Vulkan's vertex stage
// already launches exactly the logical draw vertices and performs primitive assembly itself.  When
// both sides of this ABI can be proven from the machine code, execute only the producer and export
// the same LDS fields directly.  This avoids pretending that Function-private LDS can communicate
// between independent Vulkan vertex invocations.

} // namespace

} // namespace prosper::gpu
