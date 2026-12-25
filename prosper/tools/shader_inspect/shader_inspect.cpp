// shader_inspect - print the decoded RDNA2 stream and resolved control-flow targets from a raw dump.
#include "gpu/diagnostics/compile_recording.hpp"
#include "gpu/diagnostics/refused_shader_inputs.hpp"
#include "gpu/diagnostics/refused_graphics_inputs.hpp"
#include "gpu/recompiler/rdna2_vector_word_trace.hpp"
#include "gpu/recompiler/rdna2_diagnostic_identity.hpp"
#include "gpu/recompiler/rdna2_launch_vgprs.hpp"
#include "gpu/execute/skippable_instruction.hpp"
#include "gpu/recompiler/float64_support.hpp"
#include "gpu/recompiler/float32_rte_support.hpp"
#include "gpu/recompiler/float_mode_support.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_census.hpp"
#include "gpu/recompiler/ir/analysis/word_fact_origin.hpp"
#include "gpu/recompiler/ir/cfg/dispatch_blocks.hpp"
#include "gpu/recompiler/ir/cfg/exec_value_census.hpp"
#include "gpu/recompiler/ir/cfg/region_shadow.hpp"
#include "gpu/recompiler/ir/cfg/state_placement.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_terminal_tail_span.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "cfg_services_report.hpp"
#include "dispatch_facts_report.hpp"
#include "dispatch_form_report.hpp"
#include "float_mode_report.hpp"
#include "dispatch_validity_report.hpp"
#include "missing_reads_report.hpp"
#include "readfirst_report.hpp"
#include "user_data_report.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

using namespace prosper::gpu;

namespace {

const char* format_name(Rdna2Format format) {
    static const char* names[] = {
        "SOP2", "SOP1", "SOPK", "SOPC", "SOPP", "SMEM", "VOP2", "VOP1", "VOPC",
        "VOP3", "VINTRP", "DS", "MUBUF", "MTBUF", "MIMG", "FLAT", "EXP", "VOP3P",
        "Unknown",
    };
    const size_t index = static_cast<size_t>(format);
    return index < std::size(names) ? names[index] : "Invalid";
}

const char* operand_kind_name(OperandKind kind) {
    static const char* names[] = {
        "none", "sgpr", "vgpr", "inline-int", "inline-float", "literal", "special",
    };
    const size_t index = static_cast<size_t>(kind);
    return index < std::size(names) ? names[index] : "invalid";
}

// The fragment wave-reason bits, named. Kept adjacent to the constants they mirror so a bit
// added to rdna2_to_spirv.hpp without a name here shows up as an `unknown-bitN` token rather
// than silently vanishing from the census.
struct WaveReasonName {
    uint32_t bit;
    const char* name;
};

constexpr WaveReasonName kWaveReasonNames[] = {
    {kFragmentWaveReasonLaneId,       "lane-id"},
    {kFragmentWaveReasonWaveAny,      "wave-any"},
    {kFragmentWaveReasonDppRow16,     "dpp-row16"},
    {kFragmentWaveReasonPermLane32,   "permlane32"},
    {kFragmentWaveReasonReadLane64,   "readlane64"},
    {kFragmentWaveReasonShuffle,      "shuffle"},
    {kFragmentWaveReasonWaveBallot,   "wave-ballot"},
    {kFragmentWaveReasonScalarReduce, "scalar-reduce"},
};

// Prints the set bits by name, then any bit this table does not know about. The unknown pass
// is the point: it makes a header change visible in the census output instead of dropping it.
void print_wave_reason_names(uint32_t reasons) {
    uint32_t named = 0;
    bool first = true;
    for (const WaveReasonName& entry : kWaveReasonNames) {
        named |= entry.bit;
        if (!(reasons & entry.bit)) continue;
        std::printf("%s%s", first ? "" : ",", entry.name);
        first = false;
    }
    for (uint32_t bit = 0; bit < 32; ++bit) {
        const uint32_t mask = 1u << bit;
        if (!(reasons & mask) || (named & mask)) continue;
        std::printf("%sunknown-bit%u", first ? "" : ",", bit);
        first = false;
    }
    if (first) std::printf("none");
}

// Whether a SPIR-V module's instruction stream walks cleanly from the 5-word header to the
// exact end of the buffer.
//
// This exists because `required-subgroup-size=0 reasons=absent` is what a genuine wave-free
// shader reports AND what a truncated one reports. Without a way to tell them apart, a corrupt
// dump lands in the population that says #3464 does not affect it -- the same failure as
// tallying an unlowerable shader as `requires nothing`, which is the thing this whole mode
// exists to avoid.
//
// Deliberately structural, not semantic: it validates word counts and nothing else, mirroring
// exactly the traversal fragment_spirv_required_subgroup_reasons() performs to find its
// markers. So `ok` means precisely 'the marker search saw the whole module', which is the only
// claim a census needs. It is not a substitute for spirv-val.
bool spirv_stream_walks_cleanly(const std::vector<uint32_t>& words) {
    if (words.size() < 5) return false;
    size_t offset = 5;
    while (offset < words.size()) {
        const uint32_t count = words[offset] >> 16;
        // A zero count would not advance -- an unguarded walk hangs here rather than failing,
        // so this is a termination guard as much as a validity test.
        if (!count || count > words.size() - offset) return false;
        offset += count;
    }
    // Landing exactly on the end, not past it. A header with no instructions walks cleanly:
    // zero instructions is a complete stream, and calling it corrupt would relabel every
    // wave-free module as unreadable.
    return offset == words.size();
}

bool is_branch(const Rdna2Inst& in) {
    return in.fmt == Rdna2Format::SOPP && in.opcode >= 0x02 && in.opcode <= 0x09 &&
           in.opcode != 0x03;
}

void print_operand(const char* label, const Operand& operand) {
    if (operand.kind == OperandKind::None) return;
    std::printf(" %s=%s:%d", label, operand_kind_name(operand.kind), operand.value);
}

// Does lowering this instruction require a ShaderResourceTable in this stage?
//
// shader_inspect reads a RAW shader dump, which carries instructions but no descriptors, so it can
// never supply a resource table. The stage recompilers then legitimately refuse to lower any
// instruction that resolves a V#/T#/S# through that table — see `emit_alu` in rdna2_to_spirv.cpp,
// which rejects MIMG on `!allow_smem || !rt` and SMEM on `!allow_smem`. That refusal is a property
// of THIS TOOL's inputs, not of the shader, and must never be reported as an unsupported
// instruction (#1571).
//
// The table-dependent formats are the same ones RecompileCoverage documents (MIMG / MUBUF / MTBUF).
// SMEM is additionally table-dependent in the GRAPHICS stages only, because `recompile_fragment_impl`
// and `recompile_vertex_impl` pass `allow_smem = (rt != nullptr)` while `recompile_compute` passes
// `allow_smem = true` unconditionally.
//
// Line numbers drift, so the functions above are named rather than cited by line. At the time of
// writing (master 276b8f92) they were: emit_alu SMEM reject rdna2_to_spirv.cpp:8280, emit_alu MIMG
// gate :9109, recompile_compute :14295, recompile_fragment_impl :14828, recompile_vertex_impl :15676.
bool needs_resource_table(Rdna2Format fmt, const std::string& stage) {
    switch (fmt) {
        case Rdna2Format::MIMG:
        case Rdna2Format::MUBUF:
        case Rdna2Format::MTBUF:
            return true;
        case Rdna2Format::SMEM:
            return stage == "vertex" || stage == "fragment";
        default:
            return false;
    }
}

// --synthetic-table: a COMPILE PROBE, never an admission verdict. A raw dump has no descriptors, so
// a graphics program whose first SMEM or MIMG needs one stops there and every later refusal is
// hidden behind it. This fabricates one resource per descriptor USE, keyed by the consuming
// instruction's exact pc (the provenance route the recompiler consults first), plus one per
// immediate s_load_dwordx4/x8 key so the load itself is treated as a decoded descriptor:
//   * every MIMG              -> Texture, or StorageImage for the storage-only opcodes, img_dim
//                                from the instruction;
//   * every S_BUFFER_LOAD     -> ConstantBuffer;
//   * every MUBUF/MTBUF       -> VertexBuffer;
//   * immediate S_LOAD x4/x8  -> ConstantBuffer / Texture at srt_offset = the immediate.
// What a pass then proves is only that NOTHING OUTSIDE DESCRIPTOR RESOLUTION refuses the program:
// control flow, ALU, exports. It cannot say the program's descriptors resolve live, and the
// fabricated classes can themselves be wrong (an x4 that is really an S#). So the status line and
// the exit code are distinct from a real pass, and the output says so.
ShaderResourceTable synthetic_resource_table(const std::vector<Rdna2Inst>& instructions) {
    ShaderResourceTable table;
    uint32_t binding = 32;
    const auto add = [&](ResourceClass cls, uint32_t fetch_pc, uint32_t srt_offset,
                         uint32_t img_dim) {
        ShaderResource r{};
        r.cls = cls;
        r.binding = binding++;
        r.gpu_addr = 0x100000000ull;
        r.size = 0x10000;
        r.stride = 16;
        r.num_components = 4;
        r.width = 64;
        r.height = 64;
        r.img_dim = img_dim;
        r.fetch_pc = fetch_pc;
        r.srt_offset = srt_offset;
        table.resources.push_back(r);
    };
    for (const auto& in : instructions) {
        if (in.fmt == Rdna2Format::MIMG) {
            // Same storage-only opcode set as the recompiler's ImageResourceRequirement.
            const bool storage = in.opcode == 0x08 || in.opcode == 0x09 || in.opcode == 0x0f ||
                                 (in.opcode >= 0x11 && in.opcode <= 0x1a && in.opcode != 0x13);
            add(storage ? ResourceClass::StorageImage : ResourceClass::Texture, in.pc, 0xFFFFFFFFu,
                in.mimg_dim);
            // The _C sample/gather forms need a comparison S#, or the recompiler refuses them as
            // drifted provenance: give exactly those a LESS compare.
            const uint32_t low = in.opcode & 0x0fu;
            if (in.opcode >= 0x20 && in.opcode < 0x60 && low >= 0x8u) {
                table.resources.back().depth_compare = true;
                table.resources.back().depth_compare_func = 1;
            }
        } else if (in.fmt == Rdna2Format::MUBUF || in.fmt == Rdna2Format::MTBUF) {
            add(ResourceClass::VertexBuffer, in.pc, 0xFFFFFFFFu, 1);
        } else if (in.fmt == Rdna2Format::SMEM && in.opcode >= 0x08 && in.opcode <= 0x0c) {
            add(ResourceClass::ConstantBuffer, in.pc, 0xFFFFFFFFu, 1);
        } else if (in.fmt == Rdna2Format::SMEM && (in.opcode == 0x02 || in.opcode == 0x03)) {
            const uint32_t key = in.literal;
            const ResourceClass cls =
                in.opcode == 0x02 ? ResourceClass::ConstantBuffer : ResourceClass::Texture;
            const bool seen = std::any_of(
                table.resources.begin(), table.resources.end(),
                [&](const ShaderResource& r) { return r.srt_offset == key && r.cls == cls; });
            if (!seen) add(cls, UINT32_MAX, key, 1);
        }
    }
    return table;
}

// Writes a module for spirv-val or a byte-for-byte comparison. False when the file could not be
// written, including an error that only surfaces when buffered data is flushed at close.
bool write_spirv(const std::string& path, const std::vector<uint32_t>& spirv) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(spirv.data()),
              static_cast<std::streamsize>(spirv.size() * sizeof(uint32_t)));
    out.close();
    if (!out) std::fprintf(stderr, "cannot write %s\n", path.c_str());
    return static_cast<bool>(out);
}

// Strips the characters the dump's index line strips, so the two answers compare as text.
std::string printable(std::string text) {
    for (char& c : text)
        if (c == '\n' || c == '\r' || c == '"') c = ' ';
    return text;
}

// --inputs: the live decision, reproduced from the dump's own sidecar (#4808). Prints three
// answers -- what the live recompile said, what a replay on the recorded inputs says, and what the
// historical table-less recompile says -- so a disagreement between the last two is visible as the
// thing the sidecar fixed, and one between the first two as a replay gap to investigate.
// What a live run of this build supplies and an older recording may lack: a resource of the right
// shape, without bytes, for every register-offset table load the recompiler can prove, and the user
// data address in s0:s1 of a merged-NGG wave. The number of resources added.
size_t assume_live_supplies(RefusedGraphicsInputs& graphics) {
    std::vector<Rdna2Inst> program;
    rdna2_walk(graphics.invocation.code.data(), graphics.invocation.code.size(), program);
    ShaderResourceTable& table = graphics.invocation.resources;
    graphics.shell.user_data_address_known = true;
    size_t added = 0;
    for (uint32_t pc :
         rdna2_proven_raw_register_wide_data_loads(program, nullptr, WaveWidth::Wave64)) {
        if (const ShaderResource* bound = table.by_fetch_pc(pc); bound && bound->fetch_pc == pc)
            continue;
        const auto load = std::ranges::find(program, pc, &Rdna2Inst::pc);
        ShaderResource resource;
        resource.cls = ResourceClass::ConstantBuffer;
        resource.format = DataFormat::Uint32;
        resource.num_components = 1;
        resource.gpu_addr = 0x20000;
        resource.size = load->opcode == 0x2u ? 16u : 32u;
        resource.fetch_pc = pc;
        resource.raw_register_snapshot = true;
        table.resources.push_back(resource);
        graphics.invocation.backing.emplace_back();
        ++added;
    }
    return added;
}

int replay_recorded_inputs(const std::string& code_path, const std::string& inputs_path,
                           const std::vector<uint32_t>& words, const std::string& spirv_out,
                           bool assume_front_face, bool assume_one_sample, bool assume_float_mode,
                           bool assume_barycentrics, bool missing_reads, bool analysis_validity,
                           bool supply_user_data, bool supply_live) {
    RefusedShaderInputs inputs;
    try {
        inputs = read_refused_shader_inputs(inputs_path);
        // Records from before 2026-12-25 called themselves incomplete when only this text was cut.
        if (inputs.incomplete == "live terminal refusal exceeds diagnostic budget")
            inputs.incomplete.clear();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "shader_inspect: %s: %s\n", inputs_path.c_str(), e.what());
        return 2;
    }
    if (assume_front_face &&
        assume_front_face_encoding(inputs, FragmentFrontFaceEncoding::SignedFloat))
        std::printf("inputs-assumed front_face=signed-float\n");
    if (assume_one_sample && assume_single_sample(inputs))
        std::printf("inputs-assumed samples=1\n");
    if (assume_barycentrics && assume_pixel_barycentrics(inputs))
        std::printf("inputs-assumed barycentrics=device\n");
    if (assume_float_mode && assume_usual_float_mode(inputs))
        std::printf("inputs-assumed float-mode=c0 ieee=0\n");
    // NOLINTNEXTLINE(concurrency-mt-unsafe): the tool has one thread here
    if (const char* native = std::getenv("PROSPER_SHADER_INSPECT_NATIVE_SUBGROUP");
        native && !inputs.graphics) {
        inputs.compute.native_subgroup_size =
            static_cast<uint32_t>(std::strtoul(native, nullptr, 0));
        std::printf("inputs-assumed native-subgroup=%u\n", inputs.compute.native_subgroup_size);
    }
    const bool supplied_user_data =
        supply_user_data && prosper::tools::supply_recorded_user_data(inputs);
    if (supply_live && inputs.graphics) {
        auto graphics = std::make_shared<RefusedGraphicsInputs>(*inputs.graphics);
        std::printf("inputs-assumed raw-loads=%zu\n", assume_live_supplies(*graphics));
        inputs.graphics = std::move(graphics);
    }
    std::string sets = "unrecorded";
    {
        std::filesystem::path counter = inputs_path;
        counter.replace_extension(".input_sets");
        std::ifstream in(counter);
        std::string line;
        if (in && std::getline(in, line) && line.rfind("distinct_input_sets=", 0) == 0)
            sets = line.substr(std::strlen("distinct_input_sets="));
    }
    if (inputs.graphics) {
        const auto& g = *inputs.graphics;
        std::printf("inputs stage=%s file=%s code=%s address=0x%llx compiler_selector=%u "
                    "compile_dwords=%zu chain_dwords=%zu raw_prefix=%u table=%s resources=%zu "
                    "launch=%s payload=%s input_sets=%s%s%s\n",
                    inputs.stage.c_str(), inputs_path.c_str(), code_path.c_str(),
                    static_cast<unsigned long long>(inputs.program_address), unsigned(g.selector),
                    g.invocation.code.size(), g.chain.size(), g.raw_is_source_prefix,
                    g.invocation.has_resources ? "present" : "absent",
                    g.invocation.resources.resources.size(),
                    g.launch.observed ? "observed-physical-registers" : "unavailable",
                    inputs.payload_omitted ? "omitted" : "kept", sets.c_str(),
                    inputs.incomplete.empty() ? "" : " incomplete=", inputs.incomplete.c_str());
    } else
        std::printf(
            "inputs stage=%s file=%s code=%s address=0x%llx user_sgprs=%zu wave=%u local=%ux%ux%u "
            "resources=%zu payload=%s input_sets=%s%s%s\n",
            inputs.stage.c_str(), inputs_path.c_str(), code_path.c_str(),
            static_cast<unsigned long long>(inputs.program_address),
            inputs.compute.user_sgprs.size(), inputs.compute.wave_size, inputs.compute.local_x,
            inputs.compute.local_y, inputs.compute.local_z, inputs.resources.resources.size(),
            inputs.payload_omitted ? "omitted" : "kept", sets.c_str(),
            inputs.incomplete.empty() ? "" : " incomplete=", inputs.incomplete.c_str());
    // The recorded wave-launch contract (#5146): every VGPR the hardware loads before the first
    // instruction, and whether this build supplies it. A refusal that reads an `unsupplied` or
    // `reserved` VGPR has no supplied launch value. `partial` exposes the existing incomplete
    // ANCILLARY binding rather than claiming that its other hardware fields are supplied.
    const auto launch_vgprs = [](const std::vector<LaunchVgpr>& launch, bool pixel) {
        std::string out;
        for (const auto& word : launch) {
            char item[96];
            if (pixel)
                std::snprintf(item, sizeof item, "%sv%u:%s.%u/%s", out.empty() ? "" : ",",
                              word.vgpr, pixel_launch_field_name(word.field), word.component,
                              launch_vgpr_state_name(word.state));
            else
                std::snprintf(item, sizeof item, "%sv%u:thread_id.%c/%s", out.empty() ? "" : ",",
                              word.vgpr, "xyz"[word.field], launch_vgpr_state_name(word.state));
            out += item;
        }
        return out.empty() ? std::string("none") : out;
    };
    if (inputs.graphics && inputs.graphics->invocation.has_system_inputs) {
        const auto& invocation = inputs.graphics->invocation;
        const auto& system = invocation.system_inputs;
        const bool geometry = invocation.interpolation.requires_geometry;
        std::vector<Rdna2Inst> program;
        rdna2_walk(invocation.code.data(), invocation.code.size(), program);
        std::printf(
            "inputs-launch stage=%s ps_input_ena=0x%x ps_input_addr=0x%x "
            "interpolation_geometry=%d front_face=%s samples=%s barycentrics=%s vgprs=%s\n",
            inputs.stage.c_str(), system.ena, system.addr, geometry ? 1 : 0,
            system.front_face_encoding == FragmentFrontFaceEncoding::SignedFloat ? "signed-float"
            : system.front_face_encoding == FragmentFrontFaceEncoding::AllBits   ? "all-bits"
                                                                                 : "unavailable",
            system.single_sample ? "1" : "unproved",
            system.barycentrics == PixelBarycentrics::Unavailable ? "unavailable"
            : system.barycentrics == PixelBarycentrics::PerPixel  ? "pixel"
                                                                  : "pixel+sample",
            launch_vgprs(pixel_launch_vgprs(system, geometry, &program), true).c_str());
    } else if (!inputs.graphics && inputs.stage == "cs") {
        std::printf(
            "inputs-launch stage=cs tidig_comp_cnt=%u vgprs=%s\n", inputs.compute.tidig_comp_cnt,
            launch_vgprs(compute_launch_vgprs(inputs.compute.tidig_comp_cnt), false).c_str());
    }
    prosper::tools::print_user_data(inputs, supplied_user_data);
    // What each instruction is bound to. A load with no row here had no resource in the live run.
    const auto& bound = inputs.graphics ? inputs.graphics->invocation.resources : inputs.resources;
    for (const ShaderResource& r : bound.resources) {
        constexpr const char* kClass[] = {"constant-buffer", "vertex-buffer", "texture", "sampler",
                                          "storage-image"};
        const auto cls = static_cast<size_t>(r.cls);
        const auto number = [](uint32_t value) {
            return value == UINT32_MAX ? std::string("-") : std::to_string(value);
        };
        std::printf("inputs-resource class=%s pc=%s sgpr=%s table_offset=%s bytes=%u\n",
                    cls < std::size(kClass) ? kClass[cls] : "unknown", number(r.fetch_pc).c_str(),
                    number(r.sgpr_base).c_str(), number(r.srt_offset).c_str(), r.size);
    }
    const auto line = [](const char* label, const RefusedShaderReplay& r) {
        const char* status = !r.incomplete.empty() ? "incomplete" : r.produced ? "ok" : "rejected";
        std::printf("%s status=%s reject=\"%s\"%s%s spirv_dwords=%zu\n", label, status,
                    printable(r.reject).c_str(), r.incomplete.empty() ? "" : " why=",
                    printable(r.incomplete).c_str(), r.spirv.size());
    };
    const bool live_compiled = inputs.live_reject == kLiveCompiled;   // compile_recording.hpp
    std::printf("inputs-live status=%s reject=\"%s\"\n",
                inputs.live_reject.empty() ? "unrecorded"
                : live_compiled            ? "ok"
                                           : "rejected",
                live_compiled ? "" : printable(inputs.live_reject).c_str());
    if (analysis_validity) prosper::tools::print_dispatch_validity(words, inputs);
    // From here on the replay is the one with the validity that was asked for.
    std::optional<prosper::gpu::dispatcher::ValiditySourceScope> validity;
    if (analysis_validity) validity.emplace(prosper::gpu::dispatcher::ValiditySource::Analysis);
    const RefusedShaderReplay replay = [&] {
        const MissingRegisterReadCapture reads;
        auto result = replay_refused_shader_inputs(words, inputs, true);
        if (missing_reads) prosper::tools::print_missing_reads(inputs, reads);
        return result;
    }();
    // The word-fact census is about the replay: without the table a program has no launch state.
    std::optional<prosper::gpu::ir::cfg::ExecCensusSuspend> census_pause;
    if (prosper::gpu::ir::analysis::WordFactCensus::active()) census_pause.emplace();
    const prosper::gpu::dispatcher::shadow::DispatchFactCensus::Suspend dispatch_facts_pause;
    // --dispatch-form and --readfirst are not about these.
    const prosper::gpu::ReadfirstCapture fallback_sites;
    const prosper::gpu::dispatcher::RegionFormCapture fallback_forms;
    const RefusedShaderReplay fallback = replay_refused_shader_inputs(words, inputs, false);
    census_pause.reset();
    if (replay.choices_diverged && replay.incomplete.empty())
        std::printf("inputs-assumed settings=recorded-by-name\n");
    line("inputs-replay", replay);
    // Recordings made before #5077/#5090 stop at the first s_endpgm. A discard that branches past
    // it then reaches words nobody kept, and such a refusal says nothing about the live program.
    std::vector<Rdna2Inst> body;
    rdna2_walk(words.data(), words.size(), body);
    if (rdna2_terminal_tail_span(words.data(), words.size(), body).source_limit_required)
        std::printf("inputs-source tail=unrecorded\n");
    line("inputs-tableless", fallback);
    // The replayed module, so a corpus run compares two builds byte for byte (ADR 0006). Like the
    // synthetic probe, a refusal leaves the output file untouched.
    if (!spirv_out.empty() && !replay.spirv.empty() && !write_spirv(spirv_out, replay.spirv))
        return 2;
    const bool incomplete = !replay.incomplete.empty();
    const bool match = !incomplete && replay.produced == live_compiled &&
                       (live_compiled || recompile_refusal_identity(replay.reject) ==
                                             recompile_refusal_identity(inputs.live_reject));
    std::printf("inputs-verdict %s tableless=%s\n",
                incomplete ? "incomplete"
                : match    ? "match"
                           : "differs",
                (fallback.produced == replay.produced && fallback.reject == replay.reject)
                    ? "same"
                    : "differs");
    return incomplete ? 7 : match ? 0 : 6;
}

// --cfg-regions: the shadow census line for one program (region_shadow.hpp).
int print_cfg_regions(const std::vector<Rdna2Inst>& instructions, const std::string& stage,
                      const std::vector<uint32_t>& words) {
    using namespace prosper::gpu::ir::cfg;
    const ShadowStage shadow_stage = stage == "compute"    ? ShadowStage::Compute
                                     : stage == "fragment" ? ShadowStage::Fragment
                                                           : ShadowStage::Vertex;
    const RegionShadow shadow =
        shadow_regions(instructions, shadow_stage, words.data(), words.size());
    std::printf("cfg-regions stage=%s category=%s blocks=%u detector-ifs=%zu tree-ifs=%zu "
                "detector-loops=%zu tree-loops=%zu",
                stage.c_str(), shadow_category(shadow), shadow.blocks, shadow.detector.size(),
                shadow.tree.size(), shadow.detector_loops.size(), shadow.tree_loops.size());
    if (!shadow.tree_reason.empty()) std::printf(" tree-reason=\"%s\"", shadow.tree_reason.c_str());
    if (!shadow.difference.empty()) std::printf(" difference=\"%s\"", shadow.difference.c_str());
    std::printf("\n");
    return 0;
}

// --cfg-placement: the step-6 shadow census (state_placement.hpp). It observes whichever recompile
// the other flags run and, when main returns, prints one `cfg-placement` line per guarded join the
// structured emitter reached, then a `cfg-placement-end` summary (the sentinel a consumer needs to
// tell an empty census from a run that died).
struct PlacementCensusPrinter {
    prosper::gpu::ir::cfg::StatePlacementCensus census;
    ~PlacementCensusPrinter() {
        using Verdict = prosper::gpu::ir::cfg::PlacementSiteRecord::Verdict;
        size_t counts[3] = {};
        for (const auto& site : census.sites()) {
            const size_t verdict = static_cast<size_t>(site.verdict);
            ++counts[verdict];
            std::printf("cfg-placement site=%s pc=%u verdict=%s%s%s\n",
                        prosper::gpu::ir::cfg::phi_site_name(site.site), site.pc,
                        site.verdict == Verdict::Equal     ? "equal"
                        : site.verdict == Verdict::Differs ? "differs"
                                                           : "absent",
                        site.difference.empty() ? "" : " ", site.difference.c_str());
        }
        std::printf("cfg-placement-end sites=%zu equal=%zu differs=%zu absent=%zu\n",
                    census.sites().size(), counts[0], counts[1], counts[2]);
        std::fflush(stdout);
    }
};

// --cfg-dispatch-blocks: one line per CFG dispatcher region the recompile below builds, saying
// whether its blocks and successors equal build_guest_cfg's (dispatch_blocks.hpp), then a sentinel.
// Printed when main returns, whichever mode produced the recompile.
struct DispatchBlocksReport {
    prosper::gpu::ir::cfg::DispatchBlocksCapture capture;
    ~DispatchBlocksReport() {
        for (const auto& record : capture.records()) {
            std::printf("cfg-dispatch-blocks entry=%u verdict=%s blocks=%zu cfg-blocks=%zu "
                        "services=%zu",
                        record.entry_pc, record.adopted ? "equal" : "differ", record.blocks,
                        record.cfg_blocks, record.services);
            if (!record.adopted) std::printf(" difference=\"%s\"", record.difference.c_str());
            std::printf("\n");
        }
        std::printf("cfg-dispatch-blocks-end regions=%zu\n", capture.records().size());
    }
};

// --cfg-exec-values: the step-7a shadow census (exec_value_census.hpp). Every exec_within call and
// complement read the recompile makes is answered again from the static EXEC relations. Printed
// when main returns: one `cfg-exec-values weaker` line per static-weaker comparison (at most 200),
// one `cfg-exec-values stronger` line per proof shape, then the `cfg-exec-values-end` sentinel.
struct ExecValuesReport {
    prosper::gpu::ir::cfg::ExecValueCensus census;
    static void counts(const char* prefix, const prosper::gpu::ir::cfg::ExecCensusTally& t) {
        using prosper::gpu::ir::cfg::ExecCompare;
        std::printf(" %s=%zu %s-equal=%zu %s-static-stronger=%zu %s-static-weaker=%zu "
                    "%s-unmapped=%zu %s-cross-context=%zu",
                    prefix, t.total(), prefix, t.counts[size_t(ExecCompare::Equal)], prefix,
                    t.counts[size_t(ExecCompare::StaticStronger)], prefix,
                    t.counts[size_t(ExecCompare::StaticWeaker)], prefix,
                    t.counts[size_t(ExecCompare::Unmapped)], prefix,
                    t.counts[size_t(ExecCompare::CrossContext)]);
    }
    ~ExecValuesReport() {
        for (const auto& c : census.weaker())
            std::printf("cfg-exec-values weaker site=%s pc=%u %s\n", c.site, c.pc,
                        c.detail.c_str());
        for (const auto* t : {&census.within(), &census.complement()})
            for (const auto& [shape, count] : t->stronger)
                std::printf("cfg-exec-values stronger site=%s shape=%s count=%zu example=\"%s\"\n",
                            t == &census.within() ? "within" : "complement", shape.c_str(), count,
                            t->example.at(shape).c_str());
        for (const auto& [side, count] : census.within().unmapped)
            std::printf("cfg-exec-values unmapped site=within side=%s count=%zu example=\"%s\"\n",
                        side.c_str(), count, census.within().example.at(side).c_str());
        std::printf("cfg-exec-values-end programs=%zu aliases=%zu misses=%zu", census.programs(),
                    census.aliases(), census.misses());
        counts("within", census.within());
        counts("complement", census.complement());
        std::printf("\n");
        std::fflush(stdout);
    }
};

// --cfg-word-facts: the step-8b shadow census (word_fact_census.hpp). Each consult of the
// emitter's word marks is answered again from ir/analysis. Printed when main returns: one
// `cfg-word-facts case` line per consult that is not equal, one `cfg-word-facts program` line per
// analysed program with what the analysis cost, then the `cfg-word-facts-end` sentinel.
struct WordFactsReport {
    prosper::gpu::ir::analysis::WordFactCensus census;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

    ~WordFactsReport() {
        using namespace prosper::gpu::ir::analysis;
        const std::chrono::duration<double, std::micro> total =
            std::chrono::steady_clock::now() - start;
        for (const auto& c : census.cases())
            if (c.compare != WordCompare::Equal)
                std::printf("cfg-word-facts case=%s site=%s pc=%u%s word=%s old=%s new=%s "
                            "provisional=%d reason=\"%s\"\n",
                            word_compare_name(c.compare), word_site_name(c.site), c.pc,
                            c.after ? " after=1" : "", word_name(c.word).c_str(),
                            validity_name(c.old_verdict), validity_name(c.new_verdict),
                            c.provisional ? 1 : 0, c.reason.c_str());
        std::vector<WordCensusBranch> undefined;
        const auto branches = census.branches(&undefined);
        for (const auto& branch : undefined)
            std::printf("cfg-word-facts branch pc=%u word=%s validity=%s reason=\"%s\"\n",
                        branch.pc, word_name(branch.word).c_str(), validity_name(branch.validity),
                        branch.reason.c_str());
        std::vector<WordCensusWrite> written;
        const auto writes = census.writes(&written);
        for (const auto& write : written)
            std::printf("cfg-word-facts write pc=%u input=%s word=%s validity=%s reason=\"%s\"\n",
                        write.input.pc, write_input_name(write.input.role),
                        word_name(write.input.word).c_str(), validity_name(write.input.validity),
                        write.reason.c_str());
        for (const auto& [pc, word] : census.hard_reads())
            std::printf("cfg-word-facts hard-read-proven pc=%u word=%s\n", pc,
                        word_name(word).c_str());
        for (const auto& p : census.programs())
            std::printf("cfg-word-facts program route=%s instructions=%u blocks=%u facts-us=%.1f\n",
                        p.dispatcher ? "dispatcher" : "structured", p.instructions, p.blocks,
                        p.microseconds);
        std::printf("cfg-word-facts-end programs=%zu consulted=%zu unseeded=%zu misses=%zu "
                    "recompile-us=%.1f",
                    census.programs().size(), census.programs_consulted(), census.unseeded(),
                    census.misses(), total.count() - census.overhead_microseconds());
        for (size_t site = 0; site < kWordSites; ++site)
            for (size_t compare = 0; compare < kWordCompares; ++compare)
                std::printf(" %s-%s=%zu", word_site_name(WordSite(site)),
                            word_compare_name(WordCompare(compare)),
                            census.count(WordSite(site), WordCompare(compare)));
        for (size_t i = 0; i < branches.size(); ++i)
            std::printf(" branch-%s=%zu", validity_name(Validity(i)), branches[i]);
        for (size_t role = 0; role < writes.size(); ++role)
            for (size_t i = 0; i < writes[role].size(); ++i)
                std::printf(" write-%s-%s=%zu", write_input_name(WriteInput(role)),
                            validity_name(Validity(i)), writes[role][i]);
        std::printf(" hard-read-proven=%zu", census.hard_reads().size());
        std::printf("\n");
        std::fflush(stdout);
    }
};

} // namespace

namespace {
// `text`: PC:vN or PC:sN (--why-word). False: neither.
bool add_word_question(const char* text) {
    namespace analysis = prosper::gpu::ir::analysis;
    char* end = nullptr;
    const auto pc = static_cast<uint32_t>(std::strtoul(text, &end, 10));
    if (end == text || end[0] != ':' || (end[1] != 'v' && end[1] != 's')) return false;
    const bool vector = end[1] == 'v';
    const char* number = end + 2;
    const auto reg = static_cast<uint32_t>(std::strtoul(number, &end, 10));
    if (end == number || *end) return false;
    analysis::word_questions().push_back({pc, vector ? analysis::vgpr_word(static_cast<int>(reg))
                                                     : static_cast<analysis::WordId>(reg)});
    return true;
}
}   // namespace

int main(int argc, char** argv) {
    // The corpus models a synthetic target with the complete F64 controls contract.
    // This is an offline target assumption, not a measured executing-device verdict.
    prosper::gpu::publish_float64_support(true, true, true);
    // The same offline target promises independent RTE32; this does not measure a device.
    prosper::gpu::publish_float32_rte_support(true, true, true);
    prosper::gpu::publish_float_mode_support(prosper::gpu::kFloatModeSupportAll);
    // Flags are parsed rather than positionally matched, so a mode can be added without the arity
    // of the previous one becoming load-bearing. `--mimg-sites` is exclusive: it replaces the
    // listing with a machine-readable census (see below), and combining it with a stage recompile
    // would make its exit code ambiguous between "the census ran" and "the stage recompiled".
    std::string stage;
    std::string input_path;
    bool mimg_sites = false;
    bool skippable_mimg = false;
    bool wave_reasons = false;
    bool raw_wide_proof = false;
    WaveWidth width = WaveWidth::Unknown;
    bool synthetic_table = false;
    bool cfg_regions = false;
    bool cfg_placement = false;
    bool cfg_dispatch_blocks = false;
    bool cfg_exec_values = false;
    bool cfg_word_facts = false;
    bool cfg_dispatch_facts = false;
    bool missing_reads = false;
    bool supply_user_data = false;
    bool supply_live = false;
    bool analysis_validity = false;
    bool dispatch_form = false;
    bool readfirst = false;
    bool float_mode = false;
    bool trace_words = false;
    bool cfg_services = false;
    std::string inputs_path;
    bool assume_front_face = false, assume_one_sample = false, assume_float_mode = false;
    bool assume_barycentrics = false;
    std::string spirv_out;
    bool bad_usage = false;
    for (int i = 1; i < argc && !bad_usage; ++i) {
        const std::string arg = argv[i];
        if (arg == "--stage") {
            if (i + 1 >= argc) bad_usage = true;
            else stage = argv[++i];
        } else if (arg == "--mimg-sites") {
            mimg_sites = true;
        } else if (arg == "--skippable-mimg") {
            skippable_mimg = true;
        } else if (arg == "--wave-reasons") {
            wave_reasons = true;
        } else if (arg == "--raw-wide-proof") {
            raw_wide_proof = true;
        } else if (arg == "--wave64") {
            width = WaveWidth::Wave64;
        } else if (arg == "--wave32") {
            width = WaveWidth::Wave32;
        } else if (arg == "--synthetic-table") {
            synthetic_table = true;
        } else if (arg == "--cfg-regions") {
            cfg_regions = true;
        } else if (arg == "--cfg-placement") {
            cfg_placement = true;
        } else if (arg == "--cfg-dispatch-blocks") {
            cfg_dispatch_blocks = true;
        } else if (arg == "--cfg-exec-values") {
            cfg_exec_values = true;
        } else if (arg == "--cfg-word-facts") {
            cfg_word_facts = true;
        } else if (arg == "--cfg-dispatch-facts") {
            cfg_dispatch_facts = true;
        } else if (arg == "--dispatch-form") {
            dispatch_form = true;
        } else if (arg == "--readfirst") {
            readfirst = true;
        } else if (arg == "--float-mode") {
            float_mode = true;
        } else if (arg == "--missing-reads") {
            missing_reads = true;
        } else if (arg == "--supply-user-data") {
            supply_user_data = true;
        } else if (arg == "--supply-live") {
            supply_live = true;
        } else if (arg == "--dispatch-validity=analysis") {
            analysis_validity = true;
        } else if (arg == "--why-word") {
            if (!add_word_question(i + 1 < argc ? argv[++i] : "")) bad_usage = true;
        } else if (arg == "--why-lost") {
            prosper::gpu::ir::analysis::record_word_losses() = true;
        } else if (arg == "--trace-words") {
            trace_words = true;
        } else if (arg == "--cfg-services") {
            cfg_services = true;
        } else if (arg == "--inputs") {
            if (i + 1 >= argc)
                bad_usage = true;
            else
                inputs_path = argv[++i];
        } else if (arg == "--assume-front-face") {
            assume_front_face = true;
        } else if (arg == "--assume-single-sample") {
            assume_one_sample = true;
        } else if (arg == "--assume-float-mode") {
            assume_float_mode = true;
        } else if (arg == "--assume-barycentrics") {
            assume_barycentrics = true;
        } else if (arg == "--spirv-out") {
            if (i + 1 >= argc)
                bad_usage = true;
            else
                spirv_out = argv[++i];
        } else if (!arg.empty() && arg[0] == '-') {
            bad_usage = true;
        } else if (input_path.empty()) {
            input_path = arg;
        } else {
            bad_usage = true;
        }
    }
    if (input_path.empty() || bad_usage || (mimg_sites && !stage.empty()) ||
        (wave_reasons && !stage.empty()) || (wave_reasons && mimg_sites) ||
        (raw_wide_proof && (!stage.empty() || mimg_sites || wave_reasons)) ||
        (width != WaveWidth::Unknown && !raw_wide_proof) ||
        (synthetic_table && stage != "vertex" && stage != "fragment") ||
        (!spirv_out.empty() && !synthetic_table && inputs_path.empty()) ||
        (skippable_mimg && (!stage.empty() || mimg_sites || wave_reasons || raw_wide_proof)) ||
        (!inputs_path.empty() &&
         ((!stage.empty() && stage != "compute") || mimg_sites || skippable_mimg || wave_reasons ||
          raw_wide_proof || synthetic_table)) ||
        ((assume_front_face || assume_one_sample || assume_float_mode || assume_barycentrics ||
          missing_reads || analysis_validity || float_mode || supply_user_data || supply_live) &&
         inputs_path.empty()) ||
        (cfg_regions && (stage.empty() || mimg_sites || skippable_mimg || wave_reasons ||
                         raw_wide_proof || synthetic_table || !inputs_path.empty())) ||
        (cfg_placement && ((stage.empty() && inputs_path.empty()) || mimg_sites || skippable_mimg ||
                           wave_reasons || raw_wide_proof || cfg_regions)) ||
        (cfg_dispatch_blocks && ((stage.empty() && inputs_path.empty()) || cfg_regions)) ||
        (cfg_exec_values && ((stage.empty() && inputs_path.empty()) || cfg_regions)) ||
        (cfg_word_facts && ((stage.empty() && inputs_path.empty()) || cfg_regions)) ||
        (cfg_dispatch_facts && ((stage.empty() && inputs_path.empty()) || cfg_regions)) ||
        (trace_words && ((stage.empty() && inputs_path.empty()) || cfg_regions)) ||
        ((dispatch_form || readfirst) && ((stage.empty() && inputs_path.empty()) || cfg_regions)) ||
        (cfg_services && ((stage.empty() && inputs_path.empty()) || cfg_regions)) ||
        (!stage.empty() && stage != "vertex" && stage != "fragment" && stage != "compute")) {
        std::fprintf(stderr, "usage: %s <raw-rdna2.bin> [--stage vertex|fragment|compute]\n", argv[0]);
        std::fprintf(stderr,
                     "       %s <raw-rdna2.bin> --stage vertex|fragment --synthetic-table "
                     "[--spirv-out FILE]\n",
                     argv[0]);
        std::fprintf(stderr,
                     "       %s <stage_*.bin> --inputs <stage_*.inputs> [--spirv-out FILE] "
                     "[--assume-front-face] [--assume-single-sample] [--assume-float-mode] "
                     "[--assume-barycentrics] [--supply-user-data] [--supply-live]\n",
                     argv[0]);
        std::fprintf(stderr, "       %s <raw-rdna2.bin> --mimg-sites\n", argv[0]);
        std::fprintf(stderr, "       %s <raw-rdna2.bin> --skippable-mimg\n", argv[0]);
        std::fprintf(stderr, "       %s <raw-rdna2.bin> --wave-reasons\n", argv[0]);
        std::fprintf(stderr, "       %s <raw-rdna2.bin> --raw-wide-proof [--wave32|--wave64]\n",
                     argv[0]);
        std::fprintf(stderr,
                     "       %s <raw-rdna2.bin> --cfg-regions --stage vertex|fragment|compute\n",
                     argv[0]);
        std::fprintf(stderr,
                     "       %s ... --cfg-placement (with --stage, --synthetic-table or "
                     "--inputs)\n",
                     argv[0]);
        std::fprintf(stderr,
                     "       add --cfg-dispatch-blocks to a --stage or --inputs recompile\n");
        std::fprintf(stderr, "       add --dispatch-form to a --stage or --inputs recompile\n");
        std::fprintf(stderr, "       add --readfirst to a --stage or --inputs recompile\n");
        std::fprintf(stderr, "       %s <stage_*.bin> --inputs <stage_*.inputs> --float-mode\n",
                     argv[0]);
        std::fprintf(stderr, "       add --missing-reads to an --inputs recompile\n");
        std::fprintf(stderr, "       add --dispatch-validity=analysis to an --inputs recompile\n");
        std::fprintf(stderr, "       add --trace-words to a --stage or --inputs recompile\n");
        std::fprintf(stderr,
                     "       add --why-word PC:vN|PC:sN to a --stage or --inputs recompile\n");
        std::fprintf(stderr, "       add --why-lost to a --stage or --inputs recompile\n");
        std::fprintf(stderr, "       add --cfg-exec-values to a --stage or --inputs recompile\n");
        std::fprintf(stderr, "       add --cfg-word-facts to a --stage or --inputs recompile\n");
        std::fprintf(stderr,
                     "       add --cfg-dispatch-facts to a --stage or --inputs recompile\n");
        std::fprintf(stderr, "       add --cfg-services to a --stage or --inputs recompile\n");
        std::fprintf(
            stderr,
            "\n"
            "Decodes a raw RDNA2 shader dump. With --stage it also attempts a stage recompile.\n"
            "--mimg-sites prints ONLY a machine-readable MIMG census (pc, opcode, dim) from the "
            "same\n"
            "rdna2_walk, terminated by a `mimg-sites-end` line so a consumer can tell a real "
            "empty\n"
            "census from a run that died before printing one.\n"
            "--wave-reasons prints ONLY a machine-readable fragment wave-width census: the guest\n"
            "wave width the source module requires, why, and its legacy reason-set "
            "classification.\n"
            "This is NOT the live ProvenVotes rewrite certificate: policy, enabled device "
            "contracts\n"
            "and pass input authority are not evaluated here. No title allowlist controls "
            "admission.\n"
            "Every row states these limits. Same sentinel discipline as\n"
            "--mimg-sites.\n"
            "--raw-wide-proof prints ONLY the code-side proofs that gate numeric use of an x4/x8\n"
            "scalar load: needs-backing, entry-proven and register-proven per load, then a\n"
            "`raw-wide-proof-end` sentinel. These proofs read code only, so a raw dump answers "
            "them.\n"
            "With --wave32 or --wave64, needs-backing and its blockers are the answer for a "
            "program known to "
            "run\n"
            "64 lanes wide (a compare into a register pair writes both words); the default is the\n"
            "answer for an unknown or 32-lane width. The dump does not say which the title uses.\n"
            "It accepts EITHER a raw RDNA2 stream or a SPIR-V module (detected by the magic). A\n"
            "raw dump has no descriptors, so a texture-sampling shader cannot be lowered here and\n"
            "yields no reason data; pass the module from `gpu_replay --dump-shader DRAW:fs`, "
            "which\n"
            "was compiled with the real resource table.\n"
            "\n"
            "IMPORTANT: shader_inspect has NO resource table (a raw dump carries no descriptors), "
            "so\n"
            "the recompiler cannot lower MIMG/MUBUF/MTBUF -- nor SMEM in the vertex/fragment "
            "stages.\n"
            "When such an instruction is present, a failed stage recompile is reported as\n"
            "status=undetermined-no-resource-table and is NOT evidence of an unsupported shader.\n"
            "For a table-accurate verdict use gpu_replay, which has the real descriptors:\n"
            "  gpu_replay <capture>.prgcap --inspect-only\n"
            "\n"
            "--cfg-regions prints ONLY one `cfg-regions` line: the IR region tree's ifs and "
            "loops\n"
            "compared with detect_forward_ifs, detect_divergent_loops and detect_counted_loop\n"
            "(IR_CONTROL_FLOW_PLAN steps 1 and 4). Both sides get the same stream and admission\n"
            "inputs; it compares the structurers, not a stage entry's own branch sets. "
            "Categories:\n"
            "agree-structured, agree-linear, agree-loops, agree-counted, agree-refused, disagree\n"
            "(with the first difference).\n"
            "\n"
            "--cfg-placement adds, after whatever the recompile prints, one `cfg-placement` line\n"
            "per loop header and if merge the structured emitter reached: its phi set from the\n"
            "IR state placement compared with the emitter's own (equal, differs with the\n"
            "registers, or absent when the region tree has no such region), then a\n"
            "`cfg-placement-end` summary (IR_CONTROL_FLOW_PLAN step 6).\n"
            "--cfg-dispatch-blocks adds, after a --stage or --inputs recompile, one\n"
            "`cfg-dispatch-blocks` line per CFG dispatcher region it built: `equal` when the\n"
            "dispatcher's blocks and successors equal build_guest_cfg's service split\n"
            "(IR_CONTROL_FLOW_PLAN step 5), else `differ` with the first difference. A\n"
            "`cfg-dispatch-blocks-end regions=N` sentinel follows.\n"
            "--cfg-services adds an observation-only step-11 census of typed service nodes\n"
            "at CFG block ends against the dispatcher's separate service-tail selections.\n"
            "It reports pc/kind/group/order differences, partial regions and per-kind counts.\n"
            "--trace-words prints a `word pc=` line on stderr for each VGPR an instruction "
            "writes:\n"
            "the state of its sources, of the word it replaced and of the result. A state is\n"
            "defined, loop (a loop proof must hold), or missing/arbitrary with the EXEC value\n"
            "outside which it is so. Read it backwards from a hard-placeholder-read refusal to\n"
            "the write that first lost the value. Each recompile attempt prints its own lines.\n"
            "`word pc= scalar` lines do the same for SGPRs and SCC (also `mask`: one bit per "
            "lane,\n"
            "no number; `absent`), and `word join` names an SGPR a meeting of two paths lost.\n"
            "\n"
            "--cfg-exec-values adds, after a --stage or --inputs recompile, the step-7a census:\n"
            "each exec_within answer and complement read compared with the static EXEC\n"
            "relations (equal, static-stronger, static-weaker, unmapped, cross-context), one\n"
            "`cfg-exec-values weaker` line per static-weaker case, the stronger proof shapes,\n"
            "and a `cfg-exec-values-end` summary (IR_CONTROL_FLOW_PLAN step 7).\n"
            "--cfg-word-facts adds the step-8b census: each question the emitter asks about a\n"
            "register word's validity, answered again by the analysis in ir/analysis. One\n"
            "`case=` line per difference with its reason or origin, the analysis' cost per\n"
            "program, and a `cfg-word-facts-end` summary.\n"
            "--cfg-dispatch-facts compares the facts the CFG dispatcher plans with (per block\n"
            "entry and per pc) with the same analysis, solved over the dispatcher's own blocks:\n"
            "one `case=` line per reader that would get a different answer, one line per region,\n"
            "and a `cfg-dispatch-facts-end` summary (IR_CONTROL_FLOW_PLAN step 9).\n"
            "--dispatch-form says, for each CFG dispatcher region the recompile built, whether it\n"
            "became structured control flow or a loop around a switch, and why (the same modes).\n"
            "--float-mode prints ONLY one `float-mode` line: the launch FLOAT_MODE, IEEE_MODE and\n"
            "DX10_CLAMP the recording kept, and how many instructions each can change. It\n"
            "recompiles nothing.\n"
            "--readfirst says how each v_readfirstlane_b32 got its value: the first active\n"
            "lane's (wave), or each lane's own where the lanes agree (equal-lanes), in an index\n"
            "waterfall, or with no proof (own-lane, which can be wrong).\n"
            "--missing-reads lists each guest register the replayed module reads as zero because\n"
            "prosper holds no value for it: its cause (never-loaded, launch-unsupplied,\n"
            "launch-unknown, lost-write) and what the recorded launch registers put there.\n"
            "--dispatch-validity=analysis replays with the validity of the CFG dispatcher's\n"
            "registers answered by ir/analysis instead of the dispatcher's own marks, and prints\n"
            "the verdict, the cost and the missing reads of both (IR_CONTROL_FLOW_PLAN step 9).\n"
            "\n"
            "--synthetic-table (vertex/fragment only) fabricates one descriptor per use so the\n"
            "recompile runs past descriptor resolution. It is a COMPILE PROBE: a pass shows only\n"
            "that nothing outside descriptor resolution refuses the program, never that it is\n"
            "admitted live. It reports status=ok-synthetic-table / rejected-synthetic-table.\n"
            "\n"
            "--inputs replays a refused compute/vertex/NGG/pixel program with the live inputs the "
            "refused-shader\n"
            "dump recorded beside it (#4808): the launch config and user-data SGPRs, the resolved\n"
            "descriptor table, and the buffer bytes the compiler may read. It prints the live\n"
            "reject, the replayed reject, and the table-less answer for comparison. With\n"
            "--spirv-out it also writes the module the replay produced, if it produced one.\n"
            "A pixel record from before #5072 that enables FRONT_FACE lost its encoding and "
            "replays\n"
            "as incomplete. --assume-front-face replays it as signed-float and says so.\n"
            "--assume-single-sample likewise replays a record that loads ANCILLARY but does not "
            "say\n"
            "how many samples the draw had (#5518) as having one.\n"
            "--assume-float-mode replays a graphics record from before the launch FLOAT_MODE was\n"
            "kept (#5315) with 0xC0 and IEEE_MODE clear.\n"
            "--assume-barycentrics replays a pixel record that was offered no BaryCoordKHR "
            "(#5519)\n"
            "as a device that has it would.\n"
            "PROSPER_SHADER_INSPECT_NATIVE_SUBGROUP=32|64|0 replays a compute record with that\n"
            "required subgroup size instead of the recorded one.\n"
            "\n"
            "Exit: 0 ok, 1 genuine defect, 2 usage/IO error, 3 undetermined (no resource "
            "table), 4 synthetic-table compile passed, 5 synthetic-table compile refused,\n"
            "6 --inputs replay differs from the live answer, 7 --inputs replay incomplete.\n");
        return 2;
    }

    std::optional<PlacementCensusPrinter> placement_census;
    if (cfg_placement) placement_census.emplace();
    std::ifstream input(input_path.c_str(), std::ios::binary);
    if (!input) {
        std::fprintf(stderr, "shader_inspect: cannot open %s\n", input_path.c_str());
        return 2;
    }
    constexpr size_t kMaxBytes = 16u << 20;
    input.seekg(0, std::ios::end);
    const std::streamoff input_size = input.tellg();
    if (input_size <= 0 || input_size % sizeof(uint32_t)) {
        std::fprintf(stderr, "shader_inspect: input must contain a non-empty whole number of dwords\n");
        return 2;
    }
    if (input_size > static_cast<std::streamoff>(kMaxBytes)) {
        std::fprintf(stderr, "shader_inspect: input exceeds the 16 MiB diagnostic bound\n");
        return 2;
    }
    input.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(input_size));
    if (!input.read(reinterpret_cast<char*>(bytes.data()), input_size)) {
        std::fprintf(stderr, "shader_inspect: failed to read %s\n", input_path.c_str());
        return 2;
    }

    std::vector<uint32_t> words(bytes.size() / sizeof(uint32_t));
    std::memcpy(words.data(), bytes.data(), bytes.size());
    std::optional<DispatchBlocksReport> dispatch_blocks_report;
    if (cfg_dispatch_blocks) dispatch_blocks_report.emplace();
    std::optional<ExecValuesReport> exec_values_report;
    if (cfg_exec_values) exec_values_report.emplace();
    std::optional<WordFactsReport> word_facts_report;
    if (cfg_word_facts) word_facts_report.emplace();
    std::optional<prosper::tools::DispatchFactsReport> dispatch_facts_report;
    if (cfg_dispatch_facts) dispatch_facts_report.emplace();
    if (trace_words) prosper::gpu::set_vector_word_trace(stderr);
    std::optional<prosper::tools::CfgServicesReport> services_report;
    if (cfg_services) services_report.emplace();
    std::optional<prosper::tools::DispatchFormReport> dispatch_form_report;
    if (dispatch_form) dispatch_form_report.emplace();
    std::optional<prosper::tools::ReadfirstReport> readfirst_report;
    if (readfirst) readfirst_report.emplace();
    if (float_mode) {
        try {
            prosper::tools::print_float_mode(read_refused_shader_inputs(inputs_path), words);
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "shader_inspect: %s: %s\n", inputs_path.c_str(), e.what());
            return 2;
        }
    }
    if (!inputs_path.empty())
        return replay_recorded_inputs(input_path, inputs_path, words, spirv_out, assume_front_face,
                                      assume_one_sample, assume_float_mode, assume_barycentrics,
                                      missing_reads, analysis_validity, supply_user_data,
                                      supply_live);
    std::vector<Rdna2Inst> instructions;
    const size_t consumed = rdna2_walk(words.data(), words.size(), instructions);
    if (cfg_regions) return print_cfg_regions(instructions, stage, words);

    // --mimg-sites: the MIMG census, and nothing else. This exists so a consumer never has to carry
    // its own port of the RDNA2 length rules to find where the image instructions are. Before it,
    // `tools/shader_conformance/scan.py` reimplemented `rdna2_decode_one`'s whole format/length
    // dispatch in Python so it could tell an instruction boundary from an operand or literal dword
    // that happens to alias the MIMG encoding -- a second implementation of a decoding rule, which
    // is the thing that drifts (#3184; the same folder's `fn[]` name table drifted exactly this way,
    // #3229). The fields come straight off the decoded instruction, so opcode's split MSB and the
    // DIM position are stated in exactly one place in this repository.
    //
    // It deliberately walks and prints, nothing more: no coverage, no recompile, no resource-table
    // reasoning. Everything a census consumer can be wrong about is then a property of rdna2_walk.
    //
    // `mimg-sites-end` is a completion sentinel, not decoration. Without it a consumer cannot
    // distinguish "this shader contains no image instruction" -- the answer that certifies a clean
    // conformance scan -- from "this process printed nothing because it died", and those two must
    // never look alike. Exit is 0 whenever the stream was read and walked: a stream that stops
    // short of s_endpgm is reported as `endpgm=0` rather than as a failure, because a census over
    // a truncated dump is still an exact census of what could be decoded.
    if (mimg_sites) {
        const bool walk_ended = !instructions.empty() && instructions.back().is_end;
        size_t sites = 0;
        for (const Rdna2Inst& in : instructions) {
            if (in.fmt != Rdna2Format::MIMG) continue;
            ++sites;
            std::printf("mimg-site pc=%u op=0x%x dim=%u\n", in.pc, in.opcode, in.mimg_dim);
        }
        std::printf("mimg-sites-end dwords=%zu consumed=%zu instructions=%zu sites=%zu endpgm=%d\n",
                    words.size(), consumed, instructions.size(), sites, walk_ended ? 1 : 0);
        return 0;
    }

    // --skippable-mimg: for every image instruction, whether scalar branch decisions alone can
    // finish the program without executing it (program_may_skip_by_scalar_branch, the gate on
    // binding a null for an unwritten descriptor slot, #4796). Out-of-line tail blocks are appended
    // as the live table build does. Same sentinel discipline as --mimg-sites.
    if (skippable_mimg) {
        std::vector<Rdna2Inst> complete = instructions;
        (void)rdna2_append_closed_tail_blocks(words.data(), words.size(), complete);
        size_t sites = 0, skippable = 0;
        for (const Rdna2Inst& in : complete) {
            if (in.fmt != Rdna2Format::MIMG) continue;
            const bool skip = prosper::gpu::program_may_skip_by_scalar_branch(complete, in.pc);
            ++sites;
            skippable += skip ? 1 : 0;
            std::printf("skippable-site pc=%u op=0x%x scalar-skippable=%d\n", in.pc, in.opcode,
                        skip ? 1 : 0);
        }
        std::printf("skippable-mimg-end instructions=%zu sites=%zu skippable=%zu\n",
                    complete.size(), sites, skippable);
        return 0;
    }

    // --raw-wide-proof: the code-only raw-wide SMEM proofs, and nothing else (#4422).
    //
    // A numeric reader of an x4/x8 scalar load ("raw wide data") is admitted only when its
    // source is proven stable and, for a register SOFFSET, the offset's reaching scalar
    // definition is authenticated against the full stream. Those proofs depend on code alone,
    // so unlike a stage recompile they are exact over a raw dump. The rows name which of the
    // three stages a load passes: needs-backing, entry-proven (the same load with SOFFSET
    // nulled, as the register proof itself evaluates it) and register-proven.
    if (raw_wide_proof) {
        const auto needs = rdna2_raw_wide_data_loads(instructions, width);
        const auto diagnoses = rdna2_raw_wide_data_load_diagnoses(instructions, width);
        // The register proof's own entry stage (pointer lifetime ends at the load), so the column
        // never reports a blocker that proof no longer applies.
        const auto entry = rdna2_proven_raw_register_wide_entry_loads(instructions, width);
        const auto registered =
            rdna2_proven_raw_register_wide_data_loads(instructions, nullptr, width);
        const auto snapshots = rdna2_owned_raw_wide_data_loads(instructions);
        const auto waves = rdna2_raw_wave_wide_data_loads(instructions, width);
        const auto has = [](const std::vector<uint32_t>& set, uint32_t pc) {
            return std::find(set.begin(), set.end(), pc) != set.end();
        };
        size_t loads = 0;
        for (const Rdna2Inst& in : instructions) {
            if (in.fmt != Rdna2Format::SMEM || (in.opcode != 0x2u && in.opcode != 0x3u)) continue;
            ++loads;
            std::printf("raw-wide-load pc=%u op=0x%x sbase=s%d soffset-kind=%d soffset=%d "
                        "imm=0x%x needs-backing=%d entry-proven=%d register-proven=%d",
                        in.pc, in.opcode, in.src[0].value, static_cast<int>(in.src[1].kind),
                        in.src[1].value, in.literal, has(needs, in.pc) ? 1 : 0,
                        has(entry, in.pc) ? 1 : 0, has(registered, in.pc) ? 1 : 0);
            // Appended only to a flagged row, so every existing consumer of the first nine
            // fields reads the same text as before.
            for (const RawWideLoadDiagnosis& why : diagnoses)
                if (why.load_pc == in.pc)
                    std::printf(" backing-blocker=%u:%s numeric-blocker=%u:%s", why.backing_pc,
                                why.backing_kind, why.numeric_pc, why.numeric_kind);
            // Realization snapshots the words at the load; and what no proof covers in a program
            // with a v_readfirstlane, which routes its draws to owned waves (#4580).
            if (has(snapshots, in.pc)) std::printf(" owned-snapshot=1");
            if (has(waves, in.pc)) std::printf(" needs-owned-waves=1");
            std::printf("\n");
        }
        // The width is on the sentinel only when asked for, so the default output is unchanged.
        std::printf("raw-wide-proof-end instructions=%zu loads=%zu%s\n", instructions.size(), loads,
                    width == WaveWidth::Wave64   ? " wave64=1"
                    : width == WaveWidth::Wave32 ? " wave32=1"
                                                 : "");
        return 0;
    }

    // --wave-reasons: the fragment wave-width census, and nothing else.
    //
    // Motivation (#3464): on any NVIDIA host the entire supported subgroup range is 32..32, so a
    // fragment module that requires the guest's Wave64 is DROPPED -- on GTA V that removes most
    // of the world's lighting. Deciding what to do about it needs to start from what the title's
    // shaders actually require, and a runtime skip log answers that only for whatever the route
    // happened to reach, once per distinct shader, at whatever scene depth the run stopped.
    // (Two counts taken that way, 43 and 86, differed by run length alone and read as a
    // regression.) Over a dump of the title's shader database this is instead a total.
    //
    // `reason-set-admissible` is the MODULE half of the renderer's gate and nothing more. That
    // gate is five conjuncts (render_runner.h:7128-7133) and this equality (:7140) is the
    // innermost; the decisive one, allow_native_fragment_vote_width, defaults false (:565) and
    // comes from `title_id == "PPSA04263"` alone (live_renderer.cpp:1216, :7591). An earlier
    // version of this mode called the equality `native-wave32-admitted` and was wrong in the
    // only direction that mattered -- it under-reported the loss #3464 exists to size, for
    // every title but one. The undecidable conjuncts are now named on their own output line.
    //
    // A module needing no particular width reports size=0 reasons=absent
    // reason-set-admissible=0. `reasons=0x0` is NEVER printed: a module either carries the
    // marker or it does not, and absent is not none.
    //
    // `wave-reasons-end` is a completion sentinel, not decoration -- see --mimg-sites above.
    // A recompile that FAILS prints no census row at all, only the sentinel with recompiled=0:
    // a raw dump carries no descriptors and most real fragment shaders sample a texture, so
    // that outcome is the tool's limitation and must never be tallied as `requires nothing`.
    if (wave_reasons) {
        // A SPIR-V input is READ, never recompiled. This is what makes the census usable at
        // all: shader_inspect has no resource table, so a shader that samples a texture cannot
        // be lowered here -- measured at 99.3% of GTA V's 3,453-shader pixel-shader database,
        // i.e. the census over a raw dump is blind to precisely the lighting shaders #3464 is
        // about. gpu_replay HAS the real descriptors and `--dump-shader DRAW:fs` already writes
        // the recompiled module, so the reasons can come from a real-table compile while this
        // tool stays the single place that formats them.
        //
        // Detected by the SPIR-V magic rather than by a flag or a file extension: the magic is
        // the file format's own self-identification, so a mislabelled or renamed file cannot be
        // read as the wrong kind.
        //
        // This does NOT rest on 0x07230203 being undecodable as RDNA2 -- it decodes as VOP2
        // op=0x003 in this tool's own decoder. It rests on no real shader dump beginning with
        // that exact word: a fragment program's first instruction is a prologue, not a lone
        // VOP2 with those operands. A dump that did begin with it would be misread, which is
        // why `input=` is on every sentinel line for a consumer to check.
        const bool is_spirv = !words.empty() && words[0] == 0x07230203u;
        const std::vector<uint32_t> spirv =
            is_spirv ? words : recompile_fragment(words.data(), words.size());
        const bool recompiled = !spirv.empty();
        uint32_t table_dependent = 0;
        // Meaningless for a SPIR-V input -- those fields describe an RDNA2 walk that did not
        // happen -- so they are left at zero and the sentinel names the input kind.
        if (!is_spirv)
            for (const Rdna2Inst& in : instructions)
                if (needs_resource_table(in.fmt, "fragment")) ++table_dependent;
        if (recompiled) {
            const uint32_t size = fragment_spirv_required_subgroup_size(spirv);
            const uint32_t reasons = fragment_spirv_required_subgroup_reasons(spirv);
            // UINT32_MAX means the module carries no reason marker at all. Absent is not none,
            // so it is reported as `absent` and never printed as a mask a consumer would sum.
            const bool marked = reasons != UINT32_MAX;
            // NOT an admission verdict, and the name says so. render_invoke's gate is FIVE
            // conjuncts (render_runner.h:7128-7133) and only this equality (:7140) is a
            // property of the module. Reporting it as `admitted` was wrong in the one
            // direction that matters: `allow_native_fragment_vote_width` defaults false
            // (:565) and is set from `title_id == "PPSA04263"` alone (live_renderer.cpp:1216,
            // :7591), so for every other title the renderer DROPS these shaders while the
            // census called them admitted -- an undercount of the loss #3464 is about, in a
            // field whose whole purpose is to size that loss.
            const bool reason_set_admissible =
                marked && reasons == kFragmentWaveReasonWaveAny;
            // The two conjuncts a module CAN decide, reported rather than assumed to pass.
            const uint32_t features = fragment_spirv_required_subgroup_features(spirv);
            const bool internal_gds = fragment_spirv_uses_internal_gds(spirv);
            std::printf("wave-reasons required-subgroup-size=%u reasons=", size);
            if (marked) std::printf("0x%x names=", reasons);
            else std::printf("absent names=");
            print_wave_reason_names(marked ? reasons : 0u);
            // The property the allowance actually needs, independent of the reason bits:
            // measured across four titles, 11 of 49 modules reporting reasons==WaveAny cannot be
            // proved width-independent, so the reason set alone would mis-admit them.
            const bool independent = fragment_spirv_wave_width_independent(spirv);
            std::printf(" reason-set-admissible=%d internal-gds=%d subgroup-features=0x%x"
                        " wave-width-independent=%d\n",
                        reason_set_admissible ? 1 : 0, internal_gds ? 1 : 0, features,
                        independent ? 1 : 0);
            // Named explicitly, every time, so no consumer can read the line above as an
            // admission verdict by omission. These are the conjuncts an OFFLINE tool cannot
            // evaluate at all -- they are properties of the run, not of the module.
            std::printf("wave-reasons gate-undecided=fragment-policy,rewrite-certificate,pass-input-authority,"
                        "host-subgroup-size-control,host-subgroup-features NOTE: source classification"
                        " is NOT live admission; title-independent ProvenVotes is not evaluated here.\n");
        }
        // `recompiled` is honest only for a raw stream -- a SPIR-V input is READ, not
        // recompiled -- so it is reported as n/a there rather than as a 1 that would inflate
        // any tally of how many modules this tool actually compiled.
        std::printf("wave-reasons-end file=%s input=%s dwords=%zu ",
                    input_path.c_str(), is_spirv ? "spirv" : "rdna2", words.size());
        if (is_spirv)
            std::printf("recompiled=n/a spirv-walk=%s ",
                        spirv_stream_walks_cleanly(words) ? "ok" : "truncated");
        else std::printf("recompiled=%d ", recompiled ? 1 : 0);
        std::printf("table_dependent=%u endpgm=%d\n", table_dependent,
                    (!is_spirv && !instructions.empty() && instructions.back().is_end) ? 1 : 0);
        return 0;
    }

    std::vector<RecompileUnsupportedSite> unsupported_sites;
    const RecompileCoverage coverage =
        recompile_coverage(words.data(), words.size(), &unsupported_sites);
    const bool ended = !instructions.empty() && instructions.back().is_end;
    std::printf("file=%s bytes=%zu dwords=%zu consumed=%zu instructions=%zu endpgm=%d\n",
                argv[1], bytes.size(), words.size(), consumed, instructions.size(), ended);
    std::printf("generic-coverage total=%u alu=%u exp=%u table=%u unsupported=%u first=%s/0x%x\n",
                coverage.total, coverage.alu, coverage.exports, coverage.table_dependent,
                coverage.unsupported,
                coverage.first_bad_fmt < 0 ? "none" : format_name(static_cast<Rdna2Format>(coverage.first_bad_fmt)),
                coverage.first_bad_op);
    // Every unsupported site, not just the first. `first=` above answers "does this recompile?";
    // this answers "which instructions are blocked", which is what you need to decide whether any of
    // them feeds a particular value. Printed one per line so it greps and diffs.
    for (const RecompileUnsupportedSite& site : unsupported_sites) {
        std::printf("generic-unsupported pc=%04u fmt=%s op=0x%x\n", site.pc,
                    format_name(static_cast<Rdna2Format>(site.fmt)), site.opcode);
    }
    if (unsupported_sites.size() != coverage.unsupported) {
        // Cannot happen -- both come from one branch -- so say so loudly rather than print a census
        // that silently disagrees with its own total.
        std::printf("generic-unsupported WARNING enumerated=%zu but counted=%u\n",
                    unsupported_sites.size(), coverage.unsupported);
    }
    bool stage_ok = true;
    bool stage_undetermined = false;
    if (!stage.empty()) {
        std::vector<uint32_t> spirv;
        const ShaderResourceTable synthetic =
            synthetic_table ? synthetic_resource_table(instructions) : ShaderResourceTable{};
        if (synthetic_table) {
            spirv = stage == "vertex" ? recompile_vertex(words.data(), words.size(), &synthetic)
                                      : recompile_fragment(words.data(), words.size(), &synthetic);
            std::printf("stage-recompile stage=%s status=%s spirv_dwords=%zu resources=%zu\n",
                        stage.c_str(),
                        spirv.empty() ? "rejected-synthetic-table" : "ok-synthetic-table",
                        spirv.size(), synthetic.resources.size());
            std::printf("stage-recompile NOTE: SYNTHETIC TABLE - a compile probe, not an admission "
                        "verdict.\n");
            // The module, for spirv-val: a compile probe that emits invalid SPIR-V is a defect the
            // status line cannot show.
            if (!spirv_out.empty() && !spirv.empty() && !write_spirv(spirv_out, spirv)) return 2;
            return spirv.empty() ? 5 : 4;
        }
        if (stage == "vertex") {
            spirv = recompile_vertex(words.data(), words.size());
        } else if (stage == "fragment") {
            spirv = recompile_fragment(words.data(), words.size());
        } else {
            ComputeShaderConfig config;
            if (const char* wave = std::getenv("PROSPER_SHADER_INSPECT_WAVE_SIZE"))
                config.wave_size = static_cast<uint32_t>(std::strtoul(wave, nullptr, 0));
            if (const char* native = std::getenv("PROSPER_SHADER_INSPECT_NATIVE_SUBGROUP"))
                config.native_subgroup_size = static_cast<uint32_t>(std::strtoul(native, nullptr, 0));
            // A default-constructed config launches with NO user SGPRs and no workgroup-id
            // registers, so every SGPR the guest reads as a launch input is absent from the
            // recompiler's initial RegState -- and the Wave64 MUST dataflow therefore starts with an
            // empty scalar-word set. That is not a neutral simplification: an ordinary
            // `s_add_i32 vcc_lo, s14, 1` then has a non-scalar source, VCC_LO never becomes a MUST
            // scalar word, and the analysis declines at a site the live translation never reaches.
            // A reader who does not know that reads the decline as a shader defect. These make the
            // launch shape supplied rather than assumed; leave them unset for the historical
            // behaviour.
            if (const char* user = std::getenv("PROSPER_SHADER_INSPECT_USER_SGPRS"))
                config.user_sgprs.assign(std::strtoul(user, nullptr, 0), 0u);
            if (const char* tgid = std::getenv("PROSPER_SHADER_INSPECT_TGID")) {
                config.tgid_x_en = std::strchr(tgid, 'x') != nullptr;
                config.tgid_y_en = std::strchr(tgid, 'y') != nullptr;
                config.tgid_z_en = std::strchr(tgid, 'z') != nullptr;
            }
            if (const char* local = std::getenv("PROSPER_SHADER_INSPECT_LOCAL")) {
                // Each axis must parse to a non-zero extent. A silently-accepted zero would be
                // worse than the default it replaced: a workgroup of 0 is not a launch shape any
                // guest has, and the whole point of this switch is to stop the tool reasoning from
                // a shape nobody supplied (review of #2820).
                char* cursor = nullptr;
                unsigned long axis[3] = {config.local_x, config.local_y, config.local_z};
                const char* at = local;
                bool ok = true;
                for (int i = 0; i < 3 && ok; ++i) {
                    axis[i] = std::strtoul(at, &cursor, 0);
                    ok = cursor != at && axis[i] != 0;
                    if (!ok || !*cursor) break;
                    at = cursor + 1;
                }
                if (!ok) {
                    std::fprintf(stderr,
                                 "PROSPER_SHADER_INSPECT_LOCAL='%s' is not XxYxZ with non-zero "
                                 "extents -- the launch shape is left at its default\n", local);
                } else {
                    config.local_x = static_cast<uint32_t>(axis[0]);
                    config.local_y = static_cast<uint32_t>(axis[1]);
                    config.local_z = static_cast<uint32_t>(axis[2]);
                }
            }
            spirv = recompile_compute(words.data(), words.size(), nullptr, config);
        }
        stage_ok = !spirv.empty();

        // A table-less rejection is only attributable to the SHADER when the shader contains no
        // instruction that would have needed a resource table anyway. Otherwise the rejection is
        // unattributable and must be reported as such (#1571).
        uint32_t table_dependent = 0;
        uint32_t per_format[static_cast<size_t>(Rdna2Format::Unknown) + 1] = {};
        for (const auto& in : instructions) {
            if (!needs_resource_table(in.fmt, stage)) continue;
            ++table_dependent;
            const size_t index = static_cast<size_t>(in.fmt);
            if (index < std::size(per_format)) ++per_format[index];
        }
        stage_undetermined = !stage_ok && table_dependent > 0;

        std::printf("stage-recompile stage=%s status=%s spirv_dwords=%zu table_dependent=%u\n",
                    stage.c_str(),
                    stage_ok ? "ok" : (stage_undetermined ? "undetermined-no-resource-table" : "rejected"),
                    spirv.size(), table_dependent);
        if (stage_undetermined) {
            std::printf("stage-recompile NOTE: TOOL LIMITATION - THIS IS NOT EVIDENCE OF A SHADER DEFECT.\n");
            std::printf("stage-recompile NOTE: shader_inspect reads a raw dump, which carries no descriptors, so it\n");
            std::printf("stage-recompile NOTE: cannot supply a resource table. This shader has %u instruction(s)\n",
                        table_dependent);
            std::printf("stage-recompile NOTE: that need one (");
            bool first = true;
            for (size_t i = 0; i < std::size(per_format); ++i) {
                if (!per_format[i]) continue;
                std::printf("%s%s=%u", first ? "" : " ", format_name(static_cast<Rdna2Format>(i)), per_format[i]);
                first = false;
            }
            std::printf("), so the recompiler refused them BY DESIGN and this\n");
            std::printf("stage-recompile NOTE: rejection is UNATTRIBUTABLE. It is not evidence that the shader is\n");
            std::printf("stage-recompile NOTE: unsupported - and equally not evidence that it is fine: a genuine\n");
            std::printf("stage-recompile NOTE: defect may also be present and would look identical here.\n");
            std::printf("stage-recompile NOTE: For a verdict use gpu_replay, which has the real descriptors:\n");
            std::printf("stage-recompile NOTE:   gpu_replay <capture>.prgcap --inspect-only\n");
        }
    }
    const PcrelDispatchInfo dispatch = rdna2_pcrel_dispatch_info(words.data(), words.size());
    if (dispatch.valid) {
        std::printf("pcrel-dispatch selector=s%u+0x%x add=%d max=%u setpc=%u merge=%u "
                    "targets=",
                    dispatch.selector_sgpr_base, dispatch.selector_byte_offset,
                    dispatch.selector_addend, dispatch.selector_max, dispatch.setpc_pc,
                    dispatch.merge_pc);
        for (size_t i = 0; i < dispatch.target_pcs.size(); ++i)
            std::printf("%s%u", i ? "," : "", dispatch.target_pcs[i]);
        std::printf(" span=%zu\n", dispatch.required_dwords);
    }

    for (const auto& in : instructions) {
        std::printf("pc=%04u len=%u fmt=%-7s op=0x%03x words=", in.pc, in.len_dwords,
                    format_name(in.fmt), in.opcode);
        const uint32_t available = static_cast<uint32_t>(words.size() - in.pc);
        const uint32_t count = std::min(in.len_dwords, available);
        for (uint32_t i = 0; i < count; ++i)
            std::printf("%s%08x", i ? "," : "", words[in.pc + i]);
        print_operand("dst", in.dst);
        for (uint32_t i = 0; i < in.n_src; ++i) {
            char label[8];
            std::snprintf(label, sizeof(label), "src%u", i);
            print_operand(label, in.src[i]);
        }
        if (in.sdst.kind != OperandKind::None) print_operand("sdst", in.sdst);
        if (is_branch(in)) {
            const int64_t target = static_cast<int64_t>(in.pc) + in.len_dwords + in.simm16;
            std::printf(" simm=%d target=%lld", in.simm16, static_cast<long long>(target));
        } else if (in.fmt == Rdna2Format::SOPK) {
            std::printf(" simm=%d", in.simm16);
        }
        if (in.is_end) std::printf(" endpgm");
        std::printf("\n");
    }

    // Exit codes: 0 = stage recompiled (or no --stage given and the stream ends cleanly);
    // 1 = genuine defect (truncated stream, or a rejection attributable to the shader);
    // 2 = usage/IO error; 3 = verdict UNDETERMINED because no resource table could be supplied (#1571).
    // 3 is deliberately non-zero: shader_inspect must never report a table-less run as a pass.
    if (!ended) return 1;
    if (stage_undetermined) return 3;
    return stage_ok ? 0 : 1;
}
