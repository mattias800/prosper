// rdna2_to_spirv.hpp — first real RDNA2 -> SPIR-V translation (recompiler stage 3).
//
// Scope for this stage: a straight-line float VALU kernel. We model VGPRs as SSA float values,
// translate a decoded RDNA2 instruction stream (rdna2_decode.hpp) op-by-op into SPIR-V float ops,
// and wrap it in a compute shader so it is verifiable by execution (test_rdna2_to_spirv runs it and
// asserts the numbers against the RDNA2 semantics — verification layer 4). Control flow, the EXEC
// mask, memory instructions, and integer/scalar ALU come in later stages; unsupported opcodes make
// recompile_valu return an empty vector so the caller can tell it wasn't handled.
//
// I/O convention (so the kernel is testable): the compute shader loads `num_inputs` consecutive
// floats per invocation from storage buffer 0 into v0..v(num_inputs-1)  (v[k] = a[gid*num_inputs+k]),
// runs the translated ALU ops, then stores v[out_vgpr] to storage buffer 1 (b[gid]).
#pragma once
#include <array>
#include <memory>
#include <string>
#include <utility>
#include <cstdint>
#include <cstddef>
#include <vector>
#include <span>
#include "gpu/recompiler/fragment_float_mode.hpp"
#include "gpu/recompiler/fp16_overflow_mode.hpp"
#include "gpu/recompiler/fragment_float_flags.hpp"
#include "gpu/recompiler/pixel_parameter_launch.hpp"
#include "gpu/recompiler/graphics_float_mode.hpp"
#include "gpu/recompiler/fragment_export_formats.hpp"
#include "gpu/recompiler/compiler_choices.hpp"
#include "gpu/recompiler/float_transport_config.hpp"
#include "gpu/recompiler/fragment_packet_exports.hpp"
#include "gpu/recompiler/compute_dispatch_launch.hpp"

namespace prosper::gpu {

// Synthetic shader tests preserve FP32 input/output subnormals unless they provide real launch
// state. Live dispatches always replace this with the raw COMPUTE_PGM_RSRC1 register.
constexpr uint32_t kDefaultComputePgmRsrc1 = 3u << 16;

inline constexpr uint32_t kComputeInternalGdsBinding = 127;

// SPV_KHR_float_controls / SignedZeroInfNanPreserve — a DEVICE-GATED declaration (#3479, #3561).
//
// WHY IT IS DECLARED AT ALL. RDNA2 VALU arithmetic defines Inf, NaN and signed zero exactly, and
// guest programs rely on it: a compiler-generated `sign()` idiom synthesises +Inf with integer
// shifts (((1<<8)-1) << 23 == 0x7F800000) and multiplies by it. Vulkan's default float contract does
// not promise that, so a driver may compile the module assuming Inf never occurs. On Windows/NVIDIA
// that multiply returned 0, PPSA02664's colour-grading LUT builder wrote an all-black 1024x32 LUT,
// and every graded pixel composited to black while the UI — composited after the grade — stayed
// pixel-perfect. RADV preserves Inf, so the identical build was correct on Linux/AMD.
//
// WHY IT IS GATED. An undeclarable capability makes the module INVALID; it is not silently ignored.
// VUID-VkShaderModuleCreateInfo-pCode-08740 requires
// VkPhysicalDeviceFloatControlsProperties::shaderSignedZeroInfNanPreserveFloat{16,32,64} == VK_TRUE,
// and -08742 requires Vulkan 1.2 or VK_KHR_shader_float_controls. #3561 declared it unconditionally
// on the strength of "shaderSignedZeroInfNanPreserveFloat32 is VK_TRUE on every implementation this
// project runs on, and if one ever reports VK_FALSE pipeline creation fails loudly". BOTH halves
// were false, and CI measured it on the first run: 2 VUIDs, x475 each, across four test binaries —
// while all 464 tests PASSED. Nothing failed loudly, because a driver is free to honour an invalid
// module. That is the undefined-contract case this repository already has a `Ruled out` row about
// (#2422), not a loud failure. Do not restore an ungated declaration on the strength of a device
// list; measure the device.
//
// THE CONTRACT OF THIS PAIR, and both halves chose their error direction:
//   * Nothing is declared until a device owner publishes. The neutral state reproduces the
//     pre-#3479 behaviour — legal on every device, Inf semantics unguaranteed — so a path that
//     forgets to publish LOSES THE FIX rather than emitting a module no device may legally compile.
//     Offline callers with no device at all (tools, CPU-only tests) sit here by construction.
//   * Every publisher is ANDed in. A process may own more than one Vulkan device (the renderer's,
//     and the compute backend's private one), and one emitted module has to be legal on all of
//     them, so the weakest device decides.
//
// `declaration_permitted_by_api` is the -08742 half: the DEVICE's effective API version is at least
// 1.2, or VK_KHR_shader_float_controls is ENABLED on it. Physical support for the extension is not
// enough — the same rule as every other capability published through SharedVulkanContext.
void publish_float_controls_support(bool signed_zero_inf_nan_preserve_float32,
                                    bool declaration_permitted_by_api);

// True when a guest module may declare SignedZeroInfNanPreserve: at least one device owner has
// published, and every one of them can execute it legally.
bool signed_zero_inf_nan_preserve_declared();

// Restore the unpublished neutral state. Test hook only — it exists so the positive and negative
// arms of `test_float_controls` can run in one process.
void reset_float_controls_support_for_test();

// PROSPER_CFG_TRIP_BOUND witness. When a dispatcher loop is bounded and the bound is REACHED, the
// shader records what happened into the top of the internal GDS buffer, which is already host-backed
// and read back after the dispatch. Arming a bound is not the same as hitting one, and until a run
// can show a hit, "the loop exceeds N" rests on inference from device survival rather than evidence.
//
// FIVE dwords, and every one of them is a DISPATCHER quantity, never a guest pc:
//   +0  hit flag                                        (atomic max; idempotent)
//   +1  dispatcher phase ordinal                        (atomic max; idempotent)
//   +2  highest trip count reached                      (atomic max over invocations)
//   +3  lowest dispatcher switch-case ordinal visited    (atomic min over invocations)
//   +4  highest dispatcher switch-case ordinal visited   (atomic max over invocations)
//
// EVERY field is published with a device-scope atomic, including the two that are
// invocation-invariant. Fields 2..4 must be reduced because every invocation reaching the cap writes
// the same addresses: a plain store publishes whichever wrote last and silently discards the
// extremes, which the host would then read as one invocation's history when it is a mixture of
// several (instrument trap 173). Fields 0 and 1 are atomic too because concurrent non-atomic stores
// of the same value are still a race, and "they happen to agree" is not a publication protocol --
// max is idempotent for a flag and a compile-time constant, so it costs nothing to remove the
// exception rather than document it.
//
// The ordinals index the phase's dispatch table, whose ordinal -> guest pc map that phase prints when
// the bound arms. Do not map one by hand: a value that happens to fall inside the block count reads
// as a plausible block index, and hand-mapping is what published two contradictory conclusions from
// the same correct number (instrument trap 172).
//
// The host SAVES these dwords, prepares them (field +3 to UINT32_MAX, so an atomic min is
// meaningful), reads them after the dispatch, and RESTORES the saved values -- see
// frontends/shared/diagnostics/trip_bound_witness.hpp. Two rules that are easy to state too weakly:
//
//   * The gate is whether a witness was actually EMITTED for this program
//     (spirv_writes_trip_witness, read from the compiled module), never whether the selectors
//     accept it. A structured-loop
//     program or a phase ordinal the program does not have satisfies every selector and emits
//     nothing, and a host reading on that basis reports guest data as a measurement.
//   * Restoring is not tidiness. This is ONE persistent allocation shared by every dispatch, so
//     proving the instrumented program cannot read it says nothing about the program that runs next
//     and does. Preservation, not exclusivity, is what keeps the diagnostic from perturbing the
//     machine it measures. Instrument trap 174.
inline constexpr uint32_t kComputeTripWitnessDword = 16379u;
inline constexpr uint32_t kComputeTripWitnessDwordCount = 5u;

// True when any dispatcher loop in `program_address` will be bounded, so the executor knows it must
// bind the internal GDS buffer even for a program that uses no GDS of its own.
bool compute_trip_witness_active(uint64_t program_address);

// The complete PROSPER_CFG_TRIP_BOUND* selector state. Given a program's code bytes, this struct plus
// the program's address fully determines whether a bound is emitted and where — which is exactly what
// the shader cache key needs to mix in, since that key is otherwise blind to a program's address and
// would let a target and a non-target with identical bodies share one compiled module.
struct ComputeTripBoundSettings {
    static constexpr uint32_t kAllPhases = 0xffffffffu;
    static constexpr uint32_t kAllOrdinals = 0xffffffffu;
    uint32_t bound = 0;              // 0 = disarmed; nothing is emitted and modules are unchanged
    uint64_t only_program = 0;       // 0 = every program
    uint32_t only_phase = kAllPhases; // kAllPhases = every dispatcher phase
    // PROSPER_CFG_TRIP_BOUND_ORDINAL=K — count only the back-edge traversals that are ABOUT TO
    // dispatch ordinal K, so one guest loop inside a multi-loop program can be capped alone.
    //
    // The dispatcher emits ONE back edge for a whole program, so a plain bound answers "does some
    // loop here run away" and cannot say which. A program with several guest loops therefore needs
    // one arm per candidate: cap the ordinal that is each loop's HEADER (read it off the dispatch
    // map the arm prints), and the loop whose cap changes the outcome is the one that runs away.
    // A cap on a loop that terminates on its own is inert, which is exactly what makes the negative
    // arms informative rather than merely quiet.
    uint32_t only_ordinal = kAllOrdinals;
};

// Parse the four PROSPER_CFG_TRIP_BOUND* variables. Always touches the environment; increments
// trip_bound_parses(). Callers normally want compute_trip_bound_settings() instead.
ComputeTripBoundSettings parse_trip_bound_settings();

// The settings in effect for the caller: the value pinned by the innermost enclosing
// TripBoundOperation if there is one, and a fresh parse otherwise.
ComputeTripBoundSettings compute_trip_bound_settings();

// How many times the environment has actually been parsed. A work counter, not a diagnostic: it is
// the only thing that can distinguish "the operation scope is doing its job" from "the answers
// happen to agree", which correct output alone cannot.
uint64_t trip_bound_parses();

// One shader-cache operation -- key construction AND, on a miss, the compilation the key will name.
//
// THE CONTRACT THIS EXISTS FOR is coherence, not speed. The cache key mixes in the whole selector
// struct (see gpu_executor.cpp) because a target and a non-target with identical code bytes would
// otherwise collide on one entry. That only works if the key and the module agree about which
// settings were in force: sample the key, let the environment change, and let the compiler re-read
// it, and the entry is keyed under settings A while holding a module built under settings B --
// permanently, for every later lookup that hashes to A. Nothing would ever report it. Pinning one
// owned value for the whole operation makes the two agree by construction rather than by timing.
//
// Speed is the secondary effect and it is bounded: inside a submit (diagnostics/env_submit.hpp) the
// pinned value is sampled once per submit per thread rather than once per shader lookup. Outside
// every submit each operation parses afresh, so a test that arms between two operations still sees
// its change -- which is what test_cfg_trip_bound depends on.
//
// Nesting adopts rather than re-samples: an inner operation keeps the outer pin. No production
// path nests one today -- the three key sites are leaves, and `recompile_vertex_chain_cached_shared`
// compiles prolog and continuation under ONE operation rather than two -- so this is a defensive
// rule about what an added scope may not do, not a description of a live call chain. Stated that
// way round on purpose: a comment that invents a caller to justify a rule is the failure this whole
// change is about.
class TripBoundOperation {
public:
    TripBoundOperation();
    // Offline compilation restores the producing pin without parsing or inheriting host settings.
    explicit TripBoundOperation(const ComputeTripBoundSettings& retained);
    ~TripBoundOperation();
    TripBoundOperation(const TripBoundOperation&) = delete;
    TripBoundOperation& operator=(const TripBoundOperation&) = delete;
    const ComputeTripBoundSettings& settings() const { return settings_; }
private:
    ComputeTripBoundSettings settings_{};
    const ComputeTripBoundSettings* previous_ = nullptr;
    bool owns_ = false;
};

// Does THIS compiled module write the trip-bound witness? Distinct from compute_trip_witness_active,
// which reports INTENT: a structured-loop program, or a selected phase the program does not have,
// satisfies every selector and emits nothing. The host must gate reading and clearing the
// guest-visible witness dwords on the artifact, never on the selectors -- and never on process
// history, which cannot distinguish this module from an earlier one at the same address.
bool spirv_writes_trip_witness(const std::vector<uint32_t>& spirv);

struct ShaderResourceTable;   // resource-binding contract (shader_resources.hpp); optional to recompile_valu
struct Rdna2Inst;

// How many lanes a program is known to launch with. Unknown answers for either width: a compare may
// write only one word of its register pair, and a mask operand may read both.
enum class WaveWidth : uint8_t { Unknown, Wave32, Wave64 };
constexpr WaveWidth wave_width(uint32_t lanes) {
    return lanes == 32 ? WaveWidth::Wave32 : lanes == 64 ? WaveWidth::Wave64 : WaveWidth::Unknown;
}

// PCs of immediate raw S_LOAD_DWORDX2 instructions whose two words are directly read by
// supported B32 scalar operations before control transfer. This proves that the emitted
// shader needs actual current bytes; it does not classify all later derived values.
std::vector<uint32_t> rdna2_proven_raw_x2_data_loads(const std::vector<Rdna2Inst>& instructions);
// Non-null raw x4/x8 SMEM loads whose words have an ordinary scalar/vector data reader before
// replacement. Such loads cannot use the descriptor-only zero-placeholder lowering.
// `wave64` is for a caller that knows the program runs 64 lanes wide: a compare or a carry-out
// into a register pair then writes both words, so the high word of a pair recycled as a mask is
// no longer assumed to hold what was loaded (#4555). `false` is unknown or 32 lanes. The 64-lane
// answer is always a subset of the default one.
std::vector<uint32_t> rdna2_raw_wide_data_loads(const std::vector<Rdna2Inst>& instructions,
                                                WaveWidth width = WaveWidth::Unknown);
// The raw loads at a constant offset, two to sixteen words wide, whose words the program may use as
// data. When the address is known, such a load gets a buffer of its own at its PC; without one it is
// refused. The loads whose words must come from one shared observation are left to their own lists.
std::vector<uint32_t> rdna2_raw_data_loads(const std::vector<Rdna2Inst>& instructions);
// An s_load_dwordx2 at a register offset whose words are only ever read as part of a descriptor. The
// descriptor resolves where it is used, so the load itself needs no memory.
bool rdna2_x2_load_is_half_a_descriptor(const std::vector<Rdna2Inst>& instructions,
                                        size_t load_index);
// WHY each of those loads is classified as numeric data: the first instruction that stopped the
// "may the words be replaced by a descriptor placeholder" walk, and the first that stopped the
// "is there a numeric reader or an uncertain path" walk. Diagnostics only (#4499) -- it runs the
// same two walks as the classifier above and never changes its answer.
struct RawWideLoadDiagnosis {
    uint32_t load_pc = 0;
    uint32_t backing_pc = UINT32_MAX;
    const char* backing_kind = "none";
    uint32_t numeric_pc = UINT32_MAX;
    const char* numeric_kind = "none";
};
std::vector<RawWideLoadDiagnosis>
rdna2_raw_wide_data_load_diagnoses(const std::vector<Rdna2Inst>& instructions,
                                   WaveWidth width = WaveWidth::Unknown);
std::vector<uint32_t> rdna2_proven_raw_immediate_wide_data_loads(
    const std::vector<Rdna2Inst>& instructions);
// The entry-pointer stage of the register-offset proof: each x4/x8 load evaluated with SOFFSET
// nulled, its entry pointer required only UNTIL the load (it reads a per-PC snapshot afterwards).
// `wave64` as for rdna2_raw_wide_data_loads: a compare into a recycled pair ends both words, so the
// 64-lane answer is a superset of the default one.
std::vector<uint32_t>
rdna2_proven_raw_register_wide_entry_loads(const std::vector<Rdna2Inst>& instructions,
                                           WaveWidth width = WaveWidth::Unknown);
// Exact immediate x4/x8 read points requiring an owned same-fold observation: entry pointers
// may change after the fetch, or the fetched words select a proven register-offset child.
std::vector<uint32_t> rdna2_owned_raw_wide_data_loads(
    const std::vector<Rdna2Inst>& instructions);
// Register offsets with a straight-line scalar-data definition, followed by the same entry-pointer
// and lifetime proof as immediate loads. Immediate-zero raw x1 dependencies authenticate their
// source pointer only through that read; realization owns the observed scalar bytes. Explicit
// scalar-defined VCC is data at either wave size, with implicit VALU clobbers excluded.
std::vector<uint32_t>
rdna2_proven_raw_register_wide_data_loads(const std::vector<Rdna2Inst>& instructions,
                                          std::vector<uint32_t>* scalar_source_pcs = nullptr,
                                          WaveWidth width = WaveWidth::Unknown);
// A code-only certificate for a bounded wave-uniform register-offset raw numeric load.
// It does NOT grant memory, input initialization, or guest-wave membership authority. Consumers
// rederive this from the full original program, then require an owned logical-wave event service
// and current immutable backing for the COMPLETE interval including the last x4/x8 component.
struct RawWaveWideCertificate {
    uint32_t load_pc = 0, base_sgpr = 0, offset_sgpr = 0, bytes = 0;
    int32_t immediate = 0;
    uint32_t offset_min = 0, offset_max = 0, alignment = 1;
    std::vector<uint32_t> event_pcs, definition_pcs, control_pcs;
    bool operator==(const RawWaveWideCertificate&) const = default;
};
std::vector<RawWaveWideCertificate>
rdna2_raw_wave_wide_certificates(const std::vector<Rdna2Inst>& original);
// Conservative original-code obligation, independent of bounded admission. A refused proof
// cannot authorize stored native modules for a READFIRST-containing numeric-load program.
// `wave64` as for rdna2_raw_wide_data_loads. Pass it only for a launch whose width is known and
// is the width the stage compiler will use (rdna2_fragment_compiles_wave64); every site that
// asks this question about one draw has to pass the same value.
std::vector<uint32_t> rdna2_raw_wave_wide_data_loads(const std::vector<Rdna2Inst>& original,
                                                     WaveWidth width = WaveWidth::Unknown);
// One-hop raw x4/x8 data loads through a pointer from an earlier proven immediate load.
// A dispatch must additionally own the parent/child bytes and exclude writable aliases.
std::vector<uint32_t> rdna2_proven_raw_nested_wide_data_loads(
    const std::vector<Rdna2Inst>& instructions);
// Graphics owns both effective observations. The full original program must exclude every
// possible guest writer; a selected/sliced body cannot supply this authority.
struct RawNestedWideChain {
    uint32_t parent_pc = 0, child_pc = 0;
    uint32_t parent_bytes = 0, child_bytes = 0;
    uint32_t parent_offset = 0, child_offset = 0;
    bool operator==(const RawNestedWideChain&) const = default;
};
std::vector<RawNestedWideChain> rdna2_owned_nested_wide_chains(
    const std::vector<Rdna2Inst>& instructions);
// One exact x2 pointer lifetime followed by a numeric x2 replacement. Runtime admission must
// own both effective eight-byte observations, authenticate producers and exclude write aliases.
std::vector<RawNestedWideChain>
rdna2_owned_raw_x2_chains(const std::vector<Rdna2Inst>& instructions);
bool rdna2_may_write_guest_memory(const Rdna2Inst& instruction);

// Per-invocation provenance for fail-visible shader diagnostics. This is observation-only metadata:
// it must travel beside the translation inputs rather than participate in compiled-module identity,
// because the same program bytes and semantic configuration produce the same SPIR-V at every guest
// address. A zero address is the neutral standalone/tool/test identity.
enum class RecompileDiagnosticStage : uint8_t {
    Standalone,
    Compute,
    Vertex,
    Fragment,
};

struct RecompileDiagnosticContext {
    RecompileDiagnosticStage stage = RecompileDiagnosticStage::Standalone;
    uint64_t program_address = 0;
    // Attempt-local diagnostic detail; excluded from code generation and verdict tags.
    std::shared_ptr<const std::string> placeholder_origins;
};

// Emit the canonical final live compute-skip diagnostic through the recompiler's atomic formatter.
void log_compute_recompile_skip_diagnostic(const RecompileDiagnosticContext& diagnostic);

// The last TERMINAL reject reason recorded for a program, or "" if none. Recorded whether or not
// PROSPER_DBG is set, so the unconditional live skip line can name WHY a program was declined --
// PROSPER_DBG is unusable on a routed run, which is why every skip has historically printed a bare
// address that nobody could act on.
std::string last_terminal_reject_reason(uint64_t program_address);

// Records every terminal reject reason this thread records while the object is alive, in order,
// as (tag, payload) pairs. Paired with replay_terminal_reject_reasons() it lets a memoized analysis
// reproduce the diagnostic side effects of a fresh evaluation exactly (compute_program_facts.hpp).
// A nested capture receives the records made while it is alive (the outer one does not see them)
// and restores the outer capture when it ends.
class TerminalRejectCapture {
public:
    TerminalRejectCapture();
    ~TerminalRejectCapture();
    TerminalRejectCapture(const TerminalRejectCapture&) = delete;
    TerminalRejectCapture& operator=(const TerminalRejectCapture&) = delete;
    std::vector<std::pair<std::string, std::string>> take() { return std::move(records_); }
private:
    std::vector<std::pair<std::string, std::string>> records_;
    std::vector<std::pair<std::string, std::string>>* previous_ = nullptr;
};
void replay_terminal_reject_reasons(
    uint64_t program_address, const std::vector<std::pair<std::string, std::string>>& records);

// Test-only hook: record a reject reason exactly as a compile site would, so the skip line's
// reason plumbing can be exercised without driving a full recompile to a specific internal reject.
void record_recompile_reject_reason_for_test(const RecompileDiagnosticContext& diagnostic,
                                             const char* tag, const char* role,
                                             const char* payload);

// A narrowly-proven compiler-generated scalar jump table. The shader loads a uniform selector from a
// direct constant buffer, bounds it, scales it by the 64-bit table-entry size, loads a PC-relative
// target, and reaches it with s_setpc_b64. Arbitrary indirect control flow remains unsupported: this
// metadata is returned only when the complete bounded idiom and every table target can be proven.
struct PcrelDispatchInfo {
    bool valid = false;
    uint32_t selector_sgpr_base = 0;
    uint32_t selector_byte_offset = 0;
    int32_t selector_addend = 0;
    uint32_t selector_max = 0;
    uint32_t setpc_pc = 0;
    uint32_t merge_pc = 0;
    size_t required_dwords = 0;
    std::vector<uint32_t> target_pcs;
    std::vector<uint32_t> setup_pcs;
};

// A compiler-generated vertex-fetch prolog can be installed as the hardware entry point while the
// main vertex/NGG program remains a separate allocation. The prolog loads attributes into VGPRs and
// tail-transfers through s_setpc_b64. This descriptor is returned only for the bounded terminal
// `s_setpc_b64 s[6:7]` ABI shape (or its equal, `s_swappc_b64 null, s[6:7]`, whose return address is
// discarded) with no export or program end in the prefix; arbitrary indirect
// control flow remains unsupported.
struct VertexPrologInfo {
    bool valid = false;
    uint32_t setpc_pc = 0;   // the transfer, whichever spelling
    size_t prefix_dwords = 0;   // executable prolog words before the transfer
    // Why the program is not such a prolog, null when it is (or when there was no code). A fixed
    // name, so a lost draw can report it ("ngg-front-*"), and the instruction it stopped at.
    const char* refusal = nullptr;
    uint32_t refusal_pc = 0;
};

VertexPrologInfo rdna2_vertex_prolog_info(const uint32_t* code, size_t dwords);

// Owned read-point inputs currently have one direct-stage PC namespace. Detect requirements in
// either original chain half or the linked stream, even without resource markers, so cache and
// stored-module replay cannot bypass the direct compiler's explicit chain refusal.
bool rdna2_vertex_chain_has_owned_raw_wide_inputs(
    const uint32_t* prolog, size_t prolog_dwords, const uint32_t* main, size_t main_dwords,
    const ShaderResourceTable* resources);

PcrelDispatchInfo rdna2_pcrel_dispatch_info(const uint32_t* code, size_t dwords);

// Retain only the selected arm of a proven compiler-generated PC-relative dispatch. The fragment
// recompiler and the live descriptor fold must specialize the same instruction stream: otherwise
// descriptor loads in omitted alternatives can contaminate the selected arm's resource provenance.
bool rdna2_specialize_pcrel_dispatch(std::vector<Rdna2Inst>& instructions,
                                     const PcrelDispatchInfo& info,
                                     uint32_t selected_target);

// Prove scalar conditional branches whose SCC input depends only on shader-embedded integer
// constants, then remove instructions unreachable from the shader entry. The proof deliberately
// excludes entry/user SGPRs, memory loads, wave masks, and values crossing another basic-block
// boundary, so specialization depends only on shader bytes already present in the compile key.
// Returns the number of conditional branches specialized.
size_t rdna2_specialize_shader_constant_branches(
    std::vector<Rdna2Inst>& instructions);

// A dispatch-scoped proven-null BVH can make an exact Wave32 no-hit exit unconditional and, for the
// fully proven empty-stack idiom, remove an unseeded traversal cycle. Prune that resource-dependent
// path before shader-byte-only branch folding; the compute resource builder and translator call this
// same helper so dead instruction-scoped descriptors cannot diverge. The resource table's null marker
// and fetch PC are part of the module cache key. Returns the number of proven exits specialized.
size_t rdna2_specialize_proven_null_bvh_paths(
    std::vector<Rdna2Inst>& instructions, const ShaderResourceTable* resources,
    uint32_t wave_size);

// A zero-record RAW load writes zero to every currently active lane. Prove the exact reaching
// definition through a B32 mask and an adjacent CMPX_EQ/EXECZ exit, then make that exit
// unconditional and prune its dead scalar-CFG arm. EXEC changes between the load and comparison
// are admitted only while their saved-mask lineage proves the active set remains within the load's
// active set. Returns the number of exits specialized.
size_t rdna2_specialize_zero_record_execz_paths(
    std::vector<Rdna2Inst>& instructions, const ShaderResourceTable* resources,
    uint32_t wave_size);

// Return the portion of a raw shader blob that participates in recompilation. This normally ends at
// S_ENDPGM, but compiler-generated PC-relative lookup tables may live immediately after the program and
// must remain part of an owning/cache copy. The result never exceeds `dwords`.
size_t rdna2_recompile_code_span(const uint32_t* code, size_t dwords);

// Complete executable inventory for an owned original, using the compiler's proved terminating
// arms and PC-relative data/dispatch shapes. Table bytes remain data. An unavailable decode or
// control target refuses rather than presenting an empty ownership inventory; PCs stay original.
// A conditional branch forward out of `code` is not such a target: it leaves the program.
bool rdna2_recompile_executable_instructions(const uint32_t* code, size_t dwords,
                                             std::vector<Rdna2Inst>& instructions,
                                             uint32_t& unavailable_pc);

// Fixed-function PS interpolant wiring captured from SPI_PS_INPUT_CNTL_0..31. A valid entry's
// OFFSET selects the vertex PARAM export feeding that logical PS input; OFFSET=0x20 selects the
// four hardware default vectors encoded by DEFAULT_VAL instead. Keeping this separate from
// RenderState makes the recompiler independently unit-testable. `passthrough_mask` disambiguates the
// custom PARAM0 encoding; other custom PARAM slots can also be recovered from their register control.
struct PixelInputMapping {
    std::array<uint32_t, 32> controls{};
    uint32_t valid_mask = 0;
    uint32_t passthrough_mask = 0;
    // Which of those logical PS inputs the FRAGMENT program actually reads (#2945).
    //
    // `valid_mask` cannot answer this. SPI_PS_INPUT_CNTL_0..31 are CONTEXT registers and therefore
    // STICKY: extract_render_state marks a slot valid when the register is present in the context
    // map at all, so a pixel shader with one interpolant inherits 31 stale slots from whatever ran
    // before it and reports valid_mask=0xffffffff. The vertex emitter fans one PARAM export out to
    // every valid slot, so that stale mask turns a single export into 32 output varyings =
    // 128 components, and with gl_Position's 4 the interface is 132 against a
    // maxVertexOutputComponents of 128 on every AMD device. The pipeline is then invalid and the
    // vertex stage's behaviour undefined -- measured on BALAN WONDERWORLD as a fullscreen triangle
    // whose positions the clipper discarded on ~75% of runs of ONE frozen capture.
    //
    // A vertex output no fragment shader reads cannot affect a pixel, so dropping it is
    // behaviour-preserving by construction; what it removes is the interface overflow.
    //
    // `consumed_known` is the absent-vs-empty distinction: 0 with consumed_known=false means "the
    // fragment program was not analysed", which must keep the historical fan-out, while 0 with
    // consumed_known=true means "analysed, and it reads no interpolants at all".
    uint32_t consumed_mask = 0;
    bool consumed_known = false;

    // True when `input` must be given an output varying. Unknown consumption keeps every valid slot.
    bool consumes(uint32_t input) const {
        if (!consumed_known) return true;
        return input < 32 && (consumed_mask & (1u << input)) != 0;
    }

    uint32_t effective_passthrough_mask() const {
        uint32_t mask = passthrough_mask;
        for (uint32_t input = 0; input < controls.size(); ++input) {
            if (!(valid_mask & (1u << input))) continue;
            const uint32_t control = controls[input];
            // OFFSET bit 5 + FLAT_SHADE is the register form emitted for explicit parameter-cache
            // pass-through. A nonzero low OFFSET distinguishes it from the constant-default form;
            // metadata's explicit mask covers the otherwise ambiguous PARAM0 encoding.
            if ((control & 0x420u) == 0x420u && (control & 0x1fu) != 0u)
                mask |= 1u << input;
        }
        return mask & valid_mask;
    }

    // Slots whose SPI_PS_INPUT_CNTL.FLAT_SHADE bit (0x400, GFX10/RDNA2 doc 70648) is set (#3051).
    // On hardware this makes the parameter cache deliver only the provoking vertex's value for that
    // slot (P10=P20=0), so EVERY read of it -- including an ordinary v_interp_p1/p2 pair, not only
    // v_interp_mov -- yields a constant across the primitive. This is a property of the SLOT the
    // guest declared, independent of which VINTRP opcode the shader happens to use to read it; the
    // recompiler's separate v_interp_mov detection (rdna2_to_spirv.cpp) recognises flat-ness from
    // the shader's own instruction choice; this recognises it from the guest's declared semantic.
    // The two must be unioned, not one substituted for the other, because either alone misses cases
    // the other catches.
    uint32_t effective_flat_mask() const {
        uint32_t mask = 0;
        for (uint32_t input = 0; input < controls.size(); ++input) {
            if (!(valid_mask & (1u << input))) continue;
            if (controls[input] & 0x400u) mask |= 1u << input;
        }
        return mask;
    }

    uint32_t ambiguous_passthrough_mask() const {
        uint32_t mask = 0;
        for (uint32_t input = 0; input < controls.size(); ++input) {
            if (!(valid_mask & (1u << input))) continue;
            const uint32_t control = controls[input];
            if ((control & 0x420u) == 0x420u && (control & 0x1fu) == 0u)
                mask |= 1u << input;
        }
        return mask;
    }

    void merge_compatible_passthrough(
            const std::array<uint32_t, 32>& metadata_controls,
            uint32_t metadata_valid_mask, uint32_t metadata_passthrough_mask) {
        uint32_t candidates = valid_mask & metadata_valid_mask & metadata_passthrough_mask;
        for (uint32_t input = 0; input < controls.size(); ++input) {
            const uint32_t bit = 1u << input;
            if (!(candidates & bit)) continue;
            // OFFSET and FLAT_SHADE must describe the same producer PARAM. Ignore unrelated control
            // fields so metadata can disambiguate custom PARAM0 without overriding register wiring.
            if ((controls[input] & 0x43fu) == (metadata_controls[input] & 0x43fu))
                passthrough_mask |= bit;
        }
    }

    bool operator==(const PixelInputMapping&) const = default;
};

// Reconcile the register-backed linkage used by a live draw with richer AGC shader metadata. The
// registers remain authoritative whenever present; metadata only supplies the custom PARAM0 bit that
// SPI_PS_INPUT_CNTL cannot distinguish from a flat default input.
inline PixelInputMapping resolve_pixel_input_mapping(
        PixelInputMapping registered, const PixelInputMapping& metadata,
        bool* resolved_from_metadata = nullptr) {
    const bool use_metadata = !registered.valid_mask && metadata.valid_mask;
    if (use_metadata) {
        registered = metadata;
    } else if (metadata.passthrough_mask) {
        registered.merge_compatible_passthrough(
            metadata.controls, metadata.valid_mask, metadata.passthrough_mask);
    }
    if (resolved_from_metadata) *resolved_from_metadata = use_metadata;
    return registered;
}

// Fixed-function per-pixel VGPR loads selected by SPI_PS_INPUT_ENA / SPI_PS_INPUT_ADDR. ENA says
// which values hardware computes and loads; ADDR also reserves VGPR slots for disabled values, so it
// participates in the destination-register mapping. The fragment shell currently materializes the
// four floating-point position terms through SPIR-V FragCoord. FRONT_FACE additionally needs the
// observed SPI_BARYC_CNTL encoding; ADDR alone never supplies an enabled value.
enum class FragmentFrontFaceEncoding : uint8_t { Unavailable, SignedFloat, AllBits };

// Which I/J launch words a module may take from BaryCoordKHR (fragment_barycentrics.hpp). The
// SAMPLE fields also need the sampleRateShading feature.
enum class PixelBarycentrics : uint8_t { Unavailable, PerPixel, PerPixelAndSample };

struct PixelSystemInputMapping {
    uint32_t ena = 0;
    uint32_t addr = 0;
    FragmentFrontFaceEncoding front_face_encoding = FragmentFrontFaceEncoding::Unavailable;
    PixelParameterLaunch parameter_launch{};
    // The producing raster state has one sample per pixel, so the ANCILLARY sample number is 0.
    // Recorded only for a program that loads ANCILLARY; false says unproved, not multisampled.
    bool single_sample = false;
    // What the executing device offers this draw. Unavailable for a rect list too: the triangles
    // that stand for one are not the guest's primitive, so their weights are not its I and J.
    PixelBarycentrics barycentrics = PixelBarycentrics::Unavailable;
    static constexpr uint32_t kBarycentricFields = 0x77;   // all but PERSP_PULL_MODEL

    void retain_barycentrics(PixelBarycentrics offered) {
        barycentrics = ena & addr & kBarycentricFields ? offered : PixelBarycentrics::Unavailable;
    }
    void retain_sample_count(bool available, uint32_t aa_config) {
        // PA_SC_AA_CONFIG.MSAA_NUM_SAMPLES (2:0) is the log2 sample count.
        single_sample = available && (ena & addr & (1u << 13)) && (aa_config & 7u) == 0;
    }
    void retain_front_face_encoding(bool available, uint32_t baryc_cntl) {
        front_face_encoding =
            available && (ena & addr & (1u << 12))
                ? (baryc_cntl & (1u << 24) ? FragmentFrontFaceEncoding::AllBits
                                           : FragmentFrontFaceEncoding::SignedFloat)
                : FragmentFrontFaceEncoding::Unavailable;
    }
    bool canonical() const {
        return parameter_launch.canonical() &&
               static_cast<uint8_t>(front_face_encoding) <=
                   static_cast<uint8_t>(FragmentFrontFaceEncoding::AllBits) &&
               (front_face_encoding == FragmentFrontFaceEncoding::Unavailable ||
                (ena & addr & (1u << 12))) &&
               (!single_sample || (ena & addr & (1u << 13))) &&
               barycentrics <= PixelBarycentrics::PerPixelAndSample &&
               (barycentrics == PixelBarycentrics::Unavailable ||
                (ena & addr & kBarycentricFields));
    }
    uint64_t layout_words() const { return uint64_t(ena) | (uint64_t(addr) << 32); }
    bool operator==(const PixelSystemInputMapping&) const = default;
};

// Explicitly supplied guest invocation state, not a raster-packing reconstruction. Each column
// owns all 64 raw VGPR words; every slot must be available. The initial implementation consumes
// these VGPRs directly and rejects VINTRP/implicit derivatives and external memory effects.
// A caller must not fill missing guest values with zero or infer a packet by pairing host subgroups.
inline constexpr uint32_t kFragmentPacketLanes = 64;
struct FragmentPacketVgpr {
    uint32_t reg = 0;
    std::array<uint32_t, kFragmentPacketLanes> words{};
    // Availability is independent of both EXEC and raw bits. Legacy callers supply all64 words;
    // a partial column must explicitly leave absent lanes absent, even when storage contains zero.
    uint64_t available_mask = UINT64_MAX;
};
// Supplied logical ISA topology, NOT PS5 raster-packing or native-helper capture authority.
// ConsecutiveLogicalQuads means mask nibbles [0..3], [4..7], ..., [60..63]. Unknown is valid
// for integer operations which do not consume quad semantics; a quad consumer must refuse it.
enum class FragmentPacketQuadTopology : uint8_t { Unknown, ConsecutiveLogicalQuads };
// Independent exact-PC runtime window shape, never the short 4/16/32-byte snapshot marker. The
// complete possible load interval is copied by the ordered live producer, or supplied as immutable
// offline packet input. The compiler rederives bounds from original code and the entry base pair;
// captured allocation identifiers/profile bits cannot authenticate this vector.
struct PacketRawWaveWindow {
    uint32_t load_pc = UINT32_MAX;
    uint64_t guest_base = 0, guest_begin = 0;
    std::vector<uint32_t> words;
};
enum class GraphicsPacketStage : uint8_t { Fragment, Vertex };
struct FragmentInvocationPacket {
    FragmentPacketExportObservation export_observation = FragmentPacketExportObservation::LegacyRaw;
    GraphicsPacketStage stage = GraphicsPacketStage::Fragment;
    std::vector<uint32_t> guest_code;
    std::vector<FragmentPacketVgpr> vgprs;
    std::vector<std::pair<uint32_t, uint32_t>> sgprs; // explicit wave-uniform scalar words
    std::vector<PacketRawWaveWindow> raw_windows;
    std::array<bool, kFragmentPacketLanes> slots_available{};
    std::array<uint8_t, kFragmentPacketLanes> export_enabled{}; // 0/1, separate from EXEC
    bool mask_state_available = false;
    // Separate architectural availability. The legacy bundled true means all three supplied;
    // otherwise only explicitly available values may enter RegState. Raw zero is not presence.
    bool exec_available = false, vcc_available = false, scc_available = false;
    uint64_t exec_mask = 0, vcc_mask = 0;
    bool scc = false;
    FragmentPacketQuadTopology quad_topology = FragmentPacketQuadTopology::Unknown;
    FragmentFloatMode float_mode{};
    FragmentFloatFlags float_flags{};
    FloatTransportConfig float_transport{};
};

// One record per static EXP, in guest-PC order, per lane. EXPs in control-flow cycles refuse;
// repeated READFIRST/load events execute at each dynamic visit. Records are NOT framebuffer writes.
// [reached, EXEC, export_enabled, target, EN, COMPR, DONE, VM, raw VSRC0..3]. A reached record
// with EXEC=0 retains a discard/export-mask observation without terminating its physical worker.
inline constexpr uint32_t kFragmentPacketExportWords = 12;
struct FragmentPacketProgram {
    FragmentPacketExportObservation export_observation = FragmentPacketExportObservation::LegacyRaw;
    std::vector<FragmentPacketExportSite> export_sites;   // populated ONLY for EXP14 mode
    uint32_t export_record_words() const {
        return export_observation == FragmentPacketExportObservation::Architectural
                   ? kFragmentPacketArchitecturalExportWords
                   : kFragmentPacketExportWords;
    }
    std::vector<uint32_t> spirv;
    // Execute exactly ONE workgroup (LocalSize 64x1x1), with these complete Set0 binding0/1
    // owned buffers. They describe one logical packet, not an arbitrary guest dispatch grid.
    std::vector<uint32_t> input_words;  // owned raw-u32 set0/binding0, lane-major
    std::vector<uint32_t> output_words; // owned initialized records, set0/binding1
    uint32_t input_stride = 0, exports_per_lane = 0;
    // Optional appended VGPR-definedness status. Fully supplied legacy packets retain their old
    // wire bytes. Scratch/partial packets MUST pass decode_fragment_packet before publishing EXP.
    uint32_t vgpr_status_offset = UINT32_MAX;
    struct VgprFailureSite {
        uint32_t pc = 0, reg = 0, kind = 0;
        bool operator==(const VgprFailureSite&) const = default;
    };
    std::vector<VgprFailureSite> vgpr_failure_sites;
    uint8_t initial_mask_availability = 0, demanded_initial_masks = 0;
    std::string rejection;
};

inline constexpr uint32_t kFragmentPacketVgprStatusMagic = 0x56475031u;   // VGP1
inline constexpr uint32_t kFragmentPacketVgprStatusWords = 4;
struct FragmentPacketResult {
    std::vector<uint32_t> exports;   // empty on ANY absent/malformed/failing worker
    std::vector<FragmentPacketArchitecturalLane>
        architectural_exports;   // EXP14 never publishes raw zeros
    std::string rejection;
    bool vgpr_status_validated =
        false;   // true only after EVERY present worker record is validated
    uint32_t lane = UINT32_MAX, pc = UINT32_MAX, reg = UINT32_MAX, kind = 0;
};
FragmentPacketResult decode_fragment_packet(const FragmentPacketProgram&,
                                            std::span<const uint32_t> readback,
                                            bool completion_and_host_availability);

// Actual guest instruction emission into a 64-worker logical-wave executor. No native subgroup64
// requirement and no native fragment invocation pairing. This entry does not rasterize, interpolate,
// assemble helper packets, apply depth/stencil/blend, or admit a live DrawItem.
FragmentPacketProgram recompile_fragment_packet(
    const FragmentInvocationPacket& packet,
    RecompileDiagnosticContext diagnostic = {RecompileDiagnosticStage::Fragment, 0});

// Prove every reachable architectural read has a definition for every selectable slot in the
// original program. Neither this proof nor compiler scratch allocation changes the supplied
// inputs: unobserved locals never become entry-value authority. The same proof runs at owned64
// compilation as at live stage assembly. Inactive EXP payload storage is not an architectural
// value and must never be committed; EXEC/eligibility remain independent fields.
bool complete_graphics_packet_locals(const FragmentInvocationPacket& packet, std::string& refusal,
                                     bool entry_flags_observed = true);

// Native raster commit shell for already completed owned vertex exports. VertexIndex here names
// a rewritten occurrence, never the guest lane/wave; guest ISA ran with its separately owned
// original index/instance identity. Binding0 contains position followed by these complete PARAM
// vec4s, per occurrence, then per instance. This builder grants no initialization/output authority.
std::vector<uint32_t> build_owned_vertex_export_commit(const std::vector<uint32_t>& parameters,
                                                       uint32_t vertices_per_instance,
                                                       const PixelInputMapping* pixel_inputs,
                                                       FloatTransportConfig float_transport);
// Binding1/0 contains validated [PrimitiveId, raw FragCoord.xy, enabled, raw RGBA] records.
// The native pass retains original raster/depth/blend order. Guest ISA has already executed;
// lookup is commit-only and helpers never become attachment publishers.
std::vector<uint32_t> build_owned_fragment_export_commit(uint32_t records,
                                                         FloatTransportConfig float_transport);

// Portable lowering contract for GFX10's explicit pixel-interpolation parameters. AMD hardware can
// expose P0/P10/P20 directly to v_interp_mov; Vulkan only has an equivalent fragment extension on a
// subset of devices. When `requires_geometry` is true, the renderer inserts the generated geometry
// stage returned by recompile_interpolation_geometry(). It passes ordinary smooth attributes through
// and publishes P0, P10=(P1-P0), P20=(P2-P0), plus any requested barycentric system inputs, as a
// packed interface understood by recompile_fragment(). Custom/pass-through attributes instead expose
// the three raw vertex values that the guest shader explicitly interpolates. Locations are capped at
// Vulkan's portable 128-component fragment-input minimum (32 vec4 locations); `valid == false` keeps
// overflow visible.
struct FragmentInterpolationLayout {
    static constexpr uint32_t kUnusedLocation = UINT32_MAX;
    std::array<std::array<uint32_t, 3>, 32> parameter_locations{}; // [attr][0=P10,1=P20,2=P0]
    std::array<uint32_t, 7> system_locations{};                    // PS system fields 0..6
    uint32_t attribute_mask = 0;                                  // attributes consumed by VINTRP
    uint32_t smooth_mask = 0;                                     // attributes consumed by P1/P2
    uint32_t passthrough_mask = 0;                                // explicit inputs exposing raw vertex values
    // Attributes the guest's PS_INPUT_CNTL declares FLAT_SHADE for (#3051), from
    // PixelInputMapping::effective_flat_mask(). Every such attribute's SPIR-V Input variable is
    // decorated Flat in recompile_fragment regardless of which VINTRP opcode reads it -- see that
    // helper's comment for why this must be unioned with, not replace, the v_interp_mov detection.
    uint32_t flat_mask = 0;
    bool requires_geometry = false;
    bool valid = true;

    FragmentInterpolationLayout();
};

FragmentInterpolationLayout fragment_interpolation_layout(
    const uint32_t* code, size_t dwords,
    const PixelSystemInputMapping* system_inputs = nullptr,
    const PixelInputMapping* pixel_inputs = nullptr);

// Every logical PS input a fragment program can read, as a mask of SPI_PS_INPUT_CNTL slots (#2945).
//
// A SUPERSET of FragmentInterpolationLayout::attribute_mask, and EQUAL to it for an ordinary
// program. Both are built from the same VINTRP attribute numbers; `attribute_mask` comes from a
// `rdna2_walk`, which stops at the first `is_end` and at the first Unknown encoding, and this
// function walks `rdna2_recompile_code_span` without stopping at either. For a program whose span
// is just its body those are the same instructions, so the masks match --
// `test_vertex_output_budget` pins the containment, not a margin it does not have.
//
// The margin appears exactly where it is needed. `rdna2_recompile_code_span` is extended by
// `extend_terminating_if_else` and by the pcrel table/dispatch detectors, and this walk follows the
// extension while a plain `rdna2_walk` stops short of it. The hazard that makes an equal mask
// unsafe is the fragment path gaining that same tail extension -- which `recompile_valu` and
// `recompile_compute` already have and `recompile_fragment_impl` does not -- and in that case the
// span grows and so does this mask.
//
// Do not upgrade this comment to "strict". An earlier revision claimed a superset it did not have
// (it routed through `rdna2_walk`, which made the masks equal by construction) and the claim
// survived review once; the conclusion was right and the reason was not, which is the failure mode
// this file's callers can least afford.
//
// The bias is one-directional on purpose: over-reporting costs a dead varying, under-reporting is
// the regression this analysis must never cause.
uint32_t fragment_consumed_attribute_mask(const uint32_t* code, size_t dwords);

// Stamp a draw's pixel-input mapping with the fragment program's real consumption (#2945). Both the
// live realization path and gpu_replay's --recompile-raw substitution call this, so the vertex
// interface is identical whichever one built it -- a divergence there would make an offline replay
// disagree with the live renderer about the very interface this exists to bound.
//
// PROSPER_NO_DEAD_VARYING_ELIM=1 leaves the mapping untouched, restoring the historical fan-out.
// Bisection lever only; leaving it set reinstates the over-limit interface.
void apply_fragment_consumption(PixelInputMapping& mapping,
                                const uint32_t* fragment_code, size_t dwords);

// PROSPER_NO_DEAD_VARYING_ELIM is clear. Exposed so a caller that memoizes the mask itself can
// honour exactly the same switch as `apply_fragment_consumption` rather than a second copy of it.
bool dead_varying_elimination_enabled();

// Generate the descriptor-free triangle geometry stage described above. Returns {} when no fallback
// is required or the packed interface is invalid. Triangle lists, strips, fans, and the RectList
// triangle-strip lowering all feed Vulkan's `Triangles` geometry input primitive. The optional
// capture flag decorates this final pre-rasterization stage for the geometry diagnostic only.
// `layer_input_location`, when set, names a uint input carrying the primitive's layer (equal on
// all three vertices), which the stage writes to gl_Layer: the merged-NGG raster commit's
// interpolation-geometry layer route (#3135 P3, ngg_raster_commit.hpp). It must not be one of the
// layout's attribute locations, and is refused with RectList synthesis.
std::vector<uint32_t> recompile_interpolation_geometry(
    const FragmentInterpolationLayout& layout, bool capture_position = false,
    bool synthesize_rect = false, FloatTransportConfig float_transport = {},
    bool publish_primitive_id = false,
    uint32_t layer_input_location = FragmentInterpolationLayout::kUnusedLocation);

// Translate a straight-line float-VALU RDNA2 stream to a compute-shader SPIR-V module.
// Returns {} if the stream contains an opcode/format this stage does not yet handle. An optional
// ShaderResourceTable routes SMEM constant-buffer loads to distinct bindings via descriptor provenance.
// `lds_bytes` is the shader's real per-workgroup LDS allocation (COMPUTE_PGM_RSRC2.LDS_SIZE): the
// emitted Workgroup array is sized to it, clamped to the RDNA2 64 KB max (#130). 0 = the 16 KB
// default (also the safe cap for the common maxComputeSharedMemorySize of 32 KB).
std::vector<uint32_t> recompile_valu(const uint32_t* code, size_t dwords,
                                     uint32_t num_inputs, uint32_t out_vgpr,
                                     const ShaderResourceTable* rt = nullptr, uint32_t lds_bytes = 0,
                                     uint32_t compute_pgm_rsrc1 = kDefaultComputePgmRsrc1,
                                     bool force_cfg_for_test = false,
                                     uint32_t local_x_for_test = 64,
                                     uint32_t threads_x_for_test = 0);

// Compile a 64-lane guest workgroup into the portable compute shell and retain its raw EXP
// operands in a 13-word record per lane: PRIM, POS0.xyzw, POS1.xyzw, PARAM0.xyzw. This is a
// translator/execution test hook only. It does not assemble primitives, route layers, or create a
// graphics pipeline, and it refuses any other export target rather than silently discarding it.
// A linked merged ES+GS program compiles through recompile_ngg_subgroup (ngg_subgroup_shell.hpp)
// instead; this probe stays for the synthetic wave-contract tests built on its fixed record.
inline constexpr uint32_t kNggExportProbeWords = 13;
inline constexpr uint32_t kNggTraceValueWord = kNggExportProbeWords;
inline constexpr uint32_t kNggTraceHitWord = kNggExportProbeWords + 1;
inline constexpr uint32_t kNggTraceProbeWords = kNggExportProbeWords + 2;
std::vector<uint32_t> recompile_ngg_exports_for_test(
    const uint32_t* code, size_t dwords, uint32_t num_inputs,
    uint32_t lds_bytes = 0, const ShaderResourceTable* resources = nullptr,
    uint32_t vertices_per_instance = 0, uint32_t provisional_merged_wave_info = 0,
    RecompileDiagnosticContext diagnostic = {RecompileDiagnosticStage::Vertex, 0},
    bool packed_gs_offsets_from_inputs = false, bool full_four_wave_launch_inputs = false,
    bool native_wave64 = false, uint32_t trace_pc = UINT32_MAX,
    uint32_t trace_vgpr = UINT32_MAX);

// Register and launch state for a real compute program. User SGPR values are supplied as one
// push-constant dword per register; enabled system SGPRs follow them in hardware order. TIDIG_COMP_CNT
// controls whether local IDs seed v0 only (0), v0-v1 (1), or v0-v2 (2+).
struct ComputeShaderConfig {
    std::vector<uint32_t> user_sgprs;
    // Raw packet/register words are required by entry EXEC constant specialization. Dimensions
    // alone lose PARTIAL_TG_EN and NUM_THREAD_PARTIAL; old captures deliberately remain unknown.
    ComputeDispatchLaunchState dispatch_launch{};
    uint32_t local_x = 64, local_y = 1, local_z = 1;
    // Vulkan can only launch complete workgroups, while AGC thread-dimension dispatches may end in a
    // partial workgroup. When enabled, the generated entry point suppresses invocations outside this
    // exact global extent before they can execute guest shader instructions.
    bool exact_thread_extent = false;
    uint32_t threads_x = 0, threads_y = 0, threads_z = 0;
    uint32_t wave_size = 64; // COMPUTE_DISPATCH_INITIATOR.CS_W32_EN selects 32; otherwise 64.
    // Raw COMPUTE_PGM_RSRC1 launch state. Floating-point memory/LDS atomics consume its FP32
    // denormal mode even though their CAS lowering stays in integer SPIR-V. Synthetic callers use
    // the no-flush default; legacy captures explicitly load UINT32_MAX and remain fail-visible for
    // instructions whose semantics need state that the old artifact did not record.
    uint32_t compute_pgm_rsrc1 = kDefaultComputePgmRsrc1;
    // Explicit complete private VGPR allocation, with no shared VGPRs; zero means unknown.
    // Must agree with RSRC1.VGPRS and wave size. A raw/default RSRC1 alone grants no bound.
    // Synthetic launches own this contract; legacy/live callers leave it unavailable until
    // their complete producing allocation (including absence of shared VGPRs) is authenticated.
    uint32_t allocated_vgprs = 0;
    uint32_t tidig_comp_cnt = 0;
    bool tgid_x_en = false, tgid_y_en = false, tgid_z_en = false;
    bool tg_size_en = false;
    uint32_t lds_bytes = 0;
    // Non-zero only when the live backend can REQUIRE this exact Vulkan subgroup size and full
    // compute subgroups. The shell remaps guest local coordinates into subgroup lane order, so
    // complex guest-wave CFGs may replace portable workgroup-scratch vote/scan emulation with native
    // subgroup operations without assuming Vulkan's LocalInvocationIndex ordering.
    uint32_t native_subgroup_size = 0;
    // ADR 0028 route 3 (PROSPER_WAVE64_EXCHANGE, default OFF): the narrowest compute subgroup the
    // host may run this module on, or 0 for "route off". When non-zero and the ordinary lowering
    // would need a native subgroup wider than this (a Wave64 v_readlane the structured paths lower
    // to a shuffle), the module is recompiled through the exact guest-wave dispatcher, which
    // exchanges across the workgroup's host subgroups through workgroup memory. The retry is only
    // taken when it compiles AND no longer needs a wider subgroup; otherwise the original module is
    // returned unchanged, so the refusal stays visible. Not serialized into captures: a replay
    // recompiles with this off.
    uint32_t wave64_exchange_width = 0;
    // Internal to the retry above: compile through the exact guest-wave dispatcher.
    bool force_exchange_dispatcher = false;
    // A program the structured emitter refused gets one try in the dispatcher. Off only to ask what
    // the structured emitter itself refuses, so it is not serialized either.
    bool dispatcher_retry = true;
    // Tests and shader_fuzz: compile only through the last retry, in which a wave mask gives its
    // dwords by ballot (mask_gives_words), whatever the other attempts would say.
    bool only_mask_words_by_ballot = false;
    // False leaves that retry out: tests that hold the other attempts to a refusal.
    bool mask_words_retry = true;
    // Per-format VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT support published by the device-owning
    // frontend. Offline callers default to the portable raw path; live execution supplies the exact
    // physical-device mask so unsupported typed formats compile to the raw uvec4 fallback.
    uint32_t native_storage_format_support = 0;
    // True only when the Vulkan device that will execute this module was created with shaderInt64
    // and shaderBufferInt64Atomics enabled. The exact qword-atomic lowerings reject when false
    // instead of emitting a module whose capability the device merely advertises.
    bool storage_buffer_int64_atomics = false;
    // Use an exact typed R32_UINT storage image for R11G11B10 when the device cannot store that
    // packed float format natively. The generated shader packs/unpacks the guest word in SPIR-V,
    // avoiding the portable but much wider RGBA32_UINT CPU-conversion interchange format.
    bool packed_r11_storage = true;
    FloatTransportConfig float_transport{};
    // ADR 0006: values for the switch-type compiler choices this module's emitters read. Unset
    // entries still read the environment until every stage has migrated.
    CompilerChoiceSet choices{};
    // Independent producing observation: a legacy/default raw RSRC1 word grants no authority.
    Fp16OverflowMode fp16_overflow{};
};

// Translate a game compute program without the synthetic binding-0 input / binding-1 output used by
// recompile_valu. Memory effects come only from the program's actual resource operations.
// Whether a resource here carries a proof about the threads the dispatch launches. No other compile
// is told how many groups there are (without_group_counts).
bool compute_resources_need_group_counts(const ShaderResourceTable*);
std::vector<uint32_t> recompile_compute(const uint32_t* code, size_t dwords,
                                        const ShaderResourceTable* rt,
                                        const ComputeShaderConfig& config,
                                        RecompileDiagnosticContext diagnostic = {
                                            RecompileDiagnosticStage::Compute, 0});

// True when the program contains enough proven wave work to justify an exact multi-wave subgroup
// shell: either the canonical low/high MBCNT pair, or at least four VCC/EXEC branches accepted by the
// structured compute emitter in a shader containing only top-level guest workgroup barriers. Portable
// compute lowers those operations through synchronized workgroup scratch; native compute uses subgroup
// scans/votes. This deliberately conservative structural signal is independent of title and address.
bool compute_shader_prefers_native_multiwave(
    const uint32_t* code, size_t dwords,
    RecompileDiagnosticContext diagnostic = {RecompileDiagnosticStage::Compute, 0});
bool compute_shader_prefers_native_multiwave(const std::vector<Rdna2Inst>& instructions,
                                             const uint32_t* code, size_t dwords,
                                             RecompileDiagnosticContext diagnostic = {
                                                 RecompileDiagnosticStage::Compute, 0});

// DPP/permlane operations are native subgroup shuffles: quad permutations need four contiguous
// lanes, row operations need 16, and PERMLANEX16 needs a paired 32-lane row. The backend rejects
// (rather than miscompiles) a module on a narrower host.
// Zero means that the module does not use a native compute-subgroup operation.
uint32_t compute_spirv_min_subgroup_size(const std::vector<uint32_t>& spirv);
// ADR 0028: true when the module was compiled through the exact exchange dispatcher
// (`Prosper.ComputeWave64Exchange=1`), so it needs workgroup memory beyond the guest's own LDS.
bool compute_spirv_wave64_exchange(const std::vector<uint32_t>& spirv);
// How many times compute_spirv_wave64_exchange walked a module (a test hook: with the switch off the
// per-dispatch path must never reach it).
uint64_t compute_spirv_wave64_exchange_scans_for_test();
// True when the module contains any OpGroupNonUniform* instruction (native subgroup operation).
bool compute_spirv_uses_group_non_uniform(const std::vector<uint32_t>& spirv);

// Recompile a pixel/fragment shader to a fragment SPIR-V module: run the VALU, and on EXP to MRT0/1
// write vec4(src0..3) to the matching color output. `export_formats` (#4703) selects how a
// compressed export is unpacked and which outputs are uvec4/ivec4; {} is the historical
// f16-unpack, all-float-output module. `launch` bounds V_MOVRELS to the VGPRs that the launch gave the
// program; {} leaves a computed index unbounded. NULL-only shaders retain discard/EXEC effects and
// intentionally expose no color output. Returns {} if unsupported / no implemented export.
// An optional ShaderResourceTable enables memory ops (SMEM/MUBUF/MTBUF) with resolved bindings.
std::vector<uint32_t>
recompile_fragment(const uint32_t* code, size_t dwords, const ShaderResourceTable* rt = nullptr,
                   const PixelSystemInputMapping* system_inputs = nullptr,
                   uint32_t pcrel_dispatch_target = UINT32_MAX,
                   const FragmentInterpolationLayout* interpolation = nullptr, bool wave32 = false,
                   RecompileDiagnosticContext diagnostic = {RecompileDiagnosticStage::Fragment, 0},
                   FragmentFloatMode float_mode = {}, FloatTransportConfig float_transport = {},
                   FragmentFloatFlags float_flags = {}, FragmentExportFormats export_formats = {},
                   FragmentLaunchRsrc1 launch = {});

// Test hook for the low-half EXEC/VCC mask path. Production fragment compilation supplies the same
// mode from SPI_PS_IN_CONTROL.PS_W32_EN.
std::vector<uint32_t> recompile_fragment_wave32_for_test(
    const uint32_t* code, size_t dwords);
// Test hook for the static half of the scalar-uniform VCC branch proof. Production additionally
// requires the live VCC SSA value to carry the matching uniform marker.
bool fragment_vcc_branch_is_wave_uniform_for_test(
    const uint32_t* code, size_t dwords, uint32_t branch_pc);
// Test hook for the byte-exact legacy capture exception: it must select one coherent Wave32
// contract, not Wave32 masks inside a Wave64 native subgroup.
uint32_t fragment_effective_wave_size_for_test(uint32_t requested_wave_size,
                                               size_t program_dwords,
                                               uint64_t program_hash);
// Whether the fragment compiler runs this program 64 lanes wide when its launch asks for 64.
// False only for the legacy capture above. `program_dwords` is the span rdna2_walk consumed, the
// same span the compiler hashes.
bool rdna2_fragment_compiles_wave64(const uint32_t* code, size_t program_dwords);

// Recompiled fragment wave operations use native Vulkan subgroup instructions and therefore require
// an exact guest-wave subgroup. Returns zero for ordinary modules and 32/64 for that contract.
uint32_t fragment_spirv_required_subgroup_size(const std::vector<uint32_t>& spirv);
// WHY a fragment module requires its exact guest-wave width (#2147). The width alone is not
// actionable: a shader needing 64 for lane IDENTITY can never run at 32, because
// SubgroupLocalInvocationId IS the guest lane id and 32 lanes silently renumber it. One needing
// 64 only for a branch-guard vote may be width-agnostic, since two 32-lane votes union to the
// same executed-pixel set. Those have opposite prospects under a wave32 lowering, and the skip
// diagnostic could not tell them apart: kFragmentSubgroup* below are CAPABILITY bits, and the
// lane-id path declares only base GroupNonUniform, so it reported required-ops=0.
//
// Read the "can never run at 32" claims below as claims about ONE FIXED 64-lane wave split in two.
// They are true of that model, and the model is not what any host executes: #3464's partial-wave
// tier (kFragmentWavePartialWaveExactReasons, below) runs lane id, vote, ballot and scalar-reduce
// modules at 32 as complete, partially populated guest waves. The bits keep their meaning; what
// changed is which of them a narrow host can honour.
//
// These name the emitter path that raised the contract. A module may set several.
inline constexpr uint32_t kFragmentWaveReasonLaneId     = 1u << 0;  // lane id from SubgroupLocalInvocationId
inline constexpr uint32_t kFragmentWaveReasonWaveAny    = 1u << 1;  // OpGroupNonUniformAny (vote)
inline constexpr uint32_t kFragmentWaveReasonDppRow16   = 1u << 2;  // DPP row, needs >= 16
inline constexpr uint32_t kFragmentWaveReasonPermLane32 = 1u << 3;  // PERMLANEX16, needs >= 32
inline constexpr uint32_t kFragmentWaveReasonReadLane64 = 1u << 4;  // V_READLANE_B32 across a wave64
inline constexpr uint32_t kFragmentWaveReasonShuffle    = 1u << 5;  // lane-addressed shuffle
// OpGroupNonUniformBallot. Separate from WaveAny because the two have OPPOSITE prospects under a
// wave32 lowering, which is the same distinction #2147 drew between lane-id and vote and the same
// reason it drew it (#2441). A ballot's bits become guest scalar DATA -- half a mask reported as
// whole is silently wrong -- so its width requirement can never be relaxed, whereas a vote's may
// be. Reporting both as "wave-any" made the recoverable and unrecoverable cases one number: on
// PPSA04263 that number was 68 of 112 skipped fragment shaders, with no way to ask how it divides.
inline constexpr uint32_t kFragmentWaveReasonWaveBallot = 1u << 6;  // OpGroupNonUniformBallot (reduce)
// A WaveAny result that reaches a guest scalar-data consumer. A native Wave32 subgroup may
// disagree with the other half of the guest Wave64, so this qualifier always retains the exact
// width contract. Kept separate from WaveAny so a title-scoped, empirically reviewed control-flow
// route cannot accidentally admit a scalar reduction.
inline constexpr uint32_t kFragmentWaveReasonScalarReduce = 1u << 7;

// Reasons whose lowering is exact on a PARTIALLY POPULATED guest wave (#3464).
//
// The premise, which is an ARGUMENT and not a measurement, in two parts:
//   (i)  which pixels share a wave is the rasterizer's choice, not a program input. A correct guest
//        pixel shader cannot depend on it -- the PS5 itself varies it with primitive shape, and
//        launches partial waves wherever a primitive does not fill one.
//   (ii) every host subgroup this path runs on is a composition the PS5 can launch: whole quads, at
//        most 64 lanes, possibly partial. A host subgroup of S < 64 invocations is a guest Wave64
//        whose lanes S..63 are unpopulated.
// Under (i) and (ii) running the program on the host subgroup is running it on a wave the guest
// could have been given. The native 64-lane path already relies on the same contract ("the guest
// wave is the host subgroup; lanes it did not launch are unpopulated"): whether RADV at 64 groups
// the pixels exactly as the PS5 does has never been compared, and nothing in prosper depends on it.
//
// What is then required of the LOWERING -- and what fragment_partial_wave_exec tests on real hosts
// -- is that it computes that wave's answer: its lane arithmetic never names a lane outside [0, S).
// The lane id is SubgroupLocalInvocationId (< S); a lane below 32 reads the LOW half of a 64-bit
// mask, and the HIGH half of a ballot over a subgroup of at most 32 is zero, which is precisely the
// high half of that wave's EXEC; a vote reduces over the invocations the ballot reports. MBCNT is
// the one that differs, and not by width: it excludes helper invocations (spirv/wave.cpp) while the
// ballot and the entry EXEC (btrue(), rdna2_recompile_fragment.cpp) include them, where hardware's
// entry EXEC is the live mask. That predates this tier and holds identically at 64.
//
// Why the counterexample that stopped #2404, #2410, #2984 and the first form of #3480 does not apply:
// "let the predicate be true in the upper 32 lanes and false in the lower, then two 32-lane votes
// disagree with one 64-lane vote" presupposes that one particular set of 64 pixels forms a wave and
// the two subgroups are its halves. Under (ii) each subgroup is its own wave: a subgroup whose mask
// is zero really has a zero mask, and one whose lanes all skipped a guarded block rightly skipped it.
// A result that differs is a result that depends on grouping, which (i) excludes.
//
// A residual observable, stated so nobody mistakes it for covered: each wave is legal, but "every
// wave at most half full" is not a population the PS5 launches. A shader that writes one record per
// WAVE (an elected-lane atomic) writes about twice as many on a 32-lane host. Per-lane totals --
// ballot + MBCNT appends -- are unaffected.
//
// Deliberately NOT here: DPP rows, PERMLANE, READLANE and shuffles read ANOTHER lane's register by
// index, and below 64 lanes that index can name a lane outside the subgroup. SPIR-V returns an
// undefined value there, where the guest ISA returns zero or that lane's register. Each is exact only
// for the index range the host holds (a DPP row at S >= 16, PERMLANEX16 at S >= 32), which is its
// own change with its own execution tests.
//
// A limitation this SHARES with the native path rather than introduces: a mask the guest builds from
// a constant or by complement (`s_mov_b64 exec, -1`, `s_not_b64`) is represented per launched lane,
// so its bits for unpopulated lanes read back as zero where hardware would read one. At 64 that hit
// only edge waves; below 64 it hits every wave. Exposure is limited because a Bool pair counted with
// s_bcnt1_i32_b64 is rejected in fragment outright. CONFIDENCE: HIGH that the admitted lowerings
// compute the partial wave's answer; MED for the premise's scope (a guest that does depend on
// grouping renders differently) and for the constant-mask read-back.
inline constexpr uint32_t kFragmentWavePartialWaveExactReasons =
    kFragmentWaveReasonLaneId | kFragmentWaveReasonWaveAny | kFragmentWaveReasonWaveBallot |
    kFragmentWaveReasonScalarReduce;

// Whether a fragment module recording `reasons` for a `guest_wave_size`-lane contract runs as a
// correct partially populated guest wave on a host whose fragment subgroups hold host_min..host_max
// invocations. Absent reasons (UINT32_MAX, a pre-#2147 module) are never admitted: absent is not
// none. The host may not exceed the guest wave, because the lowerings fold the lane id with
// `& (wave_size - 1)` and a wider subgroup would give two invocations one guest lane.
inline constexpr bool fragment_wave_exact_on_partial_wave(uint32_t reasons,
                                                          uint32_t guest_wave_size,
                                                          uint32_t host_min, uint32_t host_max) {
    if (reasons == UINT32_MAX || reasons == 0) return false;
    if (reasons & ~kFragmentWavePartialWaveExactReasons) return false;
    if (guest_wave_size != 32 && guest_wave_size != 64) return false;
    if (host_min == 0 || host_min > host_max) return false;
    return host_max <= guest_wave_size;
}

// Reasons recorded by the emitter, or UINT32_MAX when the module carries no reason marker at
// all (built, cached or captured before #2147). Absent must not read as none.
// Whether this fragment module's wave votes answer the same at a narrower subgroup width.
//
// The native-wave32 allowance needs exactly this and nothing weaker. NVIDIA reports
// minSubgroupSize == maxSubgroupSize == 32 for fragment, so a guest program that asked for a
// 64-lane wave either runs over two independent 32-lane groups or does not run at all -- and the
// only honest way to let it run is to prove the split cannot change a pixel.
//
// A vote clears on either of two independent grounds:
//   (a) its operand is provably wave-uniform. Any(P) reduces P over whatever lanes the group holds,
//       so when every invocation agrees on P the reduction IS P, at any width.
//   (b) its result cannot influence a colour output -- through data flow OR through control
//       dependence. A dead vote can be answered any way at all.
//
// Both halves of (b) are load-bearing, and the second one is the correction this replaced. Value
// reachability alone says a vote used only as a branch condition is harmless, when in fact it
// decides WHICH store runs: with the guest predicate true in the upper 32 lanes and false in the
// lower, a 64-lane any() takes a branch that two 32-lane groups disagree about, and whatever the
// taken block writes lands in one half only. Measured over 49 real fragment modules from four
// titles, value reachability clears 49 of 49 while control dependence clears 1 -- so the weaker
// question was not merely imprecise, it could not see the population at all. With arm (a) added,
// 38 of the 49 clear.
//
// The error direction is chosen throughout: a module that cannot be parsed, a construct without a
// merge, an opcode nobody classified -- each answers "not proven", costing a draw its native-width
// fast path rather than shipping a wrong pixel.
bool fragment_spirv_wave_width_independent(const std::vector<uint32_t>& spirv);

uint32_t fragment_spirv_required_subgroup_reasons(const std::vector<uint32_t>& spirv);

inline constexpr uint32_t kFragmentSubgroupVote = 1u << 0;
inline constexpr uint32_t kFragmentSubgroupArithmetic = 1u << 1;
inline constexpr uint32_t kFragmentSubgroupShuffle = 1u << 2;
inline constexpr uint32_t kFragmentSubgroupBallot = 1u << 3;
inline constexpr uint32_t kFragmentSubgroupQuad = 1u << 4;
inline constexpr bool fragment_subgroup_features_supported(uint32_t required,
                                                           uint32_t supported) {
    return (required & ~supported) == 0;
}
// Capability requirements encoded in a fragment module, independent of the host graphics API's bit
// values. The backend maps these to VkSubgroupFeatureFlagBits before accepting a wave64 pipeline.
uint32_t fragment_spirv_required_subgroup_features(const std::vector<uint32_t>& spirv);
bool fragment_spirv_uses_internal_gds(const std::vector<uint32_t>& spirv);

// Packed RGBA component-enable nibbles for the first realized color export to MRT0/MRT1. EXP.EN is
// an attachment write mask, not a request to source disabled VGPRs; callers intersect this with the
// fixed-function CB_TARGET_MASK/CB_SHADER_MASK before creating the Vulkan pipeline. This preserves
// destination channels disabled by a partial export exactly as RDNA2 does.
// Colour outputs a recompiled fragment shader can declare, MRT0..MRT7. Must equal
// prosper::gpu::kColorTargetCount -- the render state, the pass-grouping in the live renderer and
// the backend's render pass/blend state are all sized by that constant, and a fragment shell that
// declares fewer silently drops the attachments above its own limit. gpu_execute.hpp static_asserts
// the two together, since it is the translation unit that sees both.
inline constexpr uint32_t kFragmentColorOutputs = 8;

// One 4-bit EXP.EN nibble per MRT, MRT0..MRT7, from the shader's own colour exports. The live
// executor intersects this with CB_TARGET_MASK & CB_SHADER_MASK to produce each attachment's Vulkan
// colorWriteMask, so a slot missing here is a slot that cannot be written at all.
uint32_t fragment_color_export_mask(const uint32_t* code, size_t dwords);

// Recompile a vertex shader to a vertex SPIR-V module: v0 = gl_VertexIndex, run the VALU, and on EXP
// to a POS target write vec4(src0..3) to gl_Position. Returns {} if unsupported / no position export.
// An optional ShaderResourceTable enables vertex fetch (buffer_load_format_*) + constant loads.
// `capture_position` (geometry-probe, gated): decorate gl_Position for VK_EXT_transform_feedback capture
// so the host can read back this draw's post-transform clip-space vertices. Inert to the computation.
// `virtual_lds_dwords` is the exact SPI_SHADER_PGM_RSRC2_GS allocation for an NGG program.  The
// portable vertex shell represents one live guest lane, so that lane's LDS is private to the host
// invocation; zero keeps graphics DS operations fail-closed.
std::vector<uint32_t>
recompile_vertex(const uint32_t* code, size_t dwords, const ShaderResourceTable* rt = nullptr,
                 const PixelInputMapping* pixel_inputs = nullptr, bool capture_position = false,
                 uint32_t virtual_lds_dwords = 0,
                 RecompileDiagnosticContext diagnostic = {RecompileDiagnosticStage::Vertex, 0},
                 FloatTransportConfig float_transport = {}, GraphicsFloatMode float_mode = {});

// Recompile a separately-installed vertex-fetch prolog and its main shader as one architectural
// program. The validated tail transfer is replaced by fallthrough, preserving every SGPR/VGPR value
// produced by the prolog. Resource fetch_pc values for the main program must already be shifted by
// VertexPrologInfo::prefix_dwords in `rt`.
std::vector<uint32_t> recompile_vertex_chain(
    const uint32_t* prolog, size_t prolog_dwords, const uint32_t* main, size_t main_dwords,
    const ShaderResourceTable* rt = nullptr, const PixelInputMapping* pixel_inputs = nullptr,
    bool capture_position = false, uint32_t virtual_lds_dwords = 0,
    RecompileDiagnosticContext diagnostic = {RecompileDiagnosticStage::Vertex, 0},
    FloatTransportConfig float_transport = {}, GraphicsFloatMode float_mode = {});

// Test hook: allow a tiny synthetic NGG shader to reach the terminal EXEC-gated export lowering so
// Vulkan tests can execute both active and inactive outcomes. Production recompile_vertex keeps that
// exception restricted to the byte-exact observed Astro wrapper.
std::vector<uint32_t> recompile_vertex_terminal_ngg_gate_for_test(
    const uint32_t* code, size_t dwords);

// Test hook: exercise operations whose semantics depend on the exact Astro one-lane NGG projection.
// Production recompile_vertex only enables that projection for byte-exact observed wrappers.
std::vector<uint32_t> recompile_vertex_ngg_one_lane_for_test(
    const uint32_t* code, size_t dwords);

// How much of a shader the recompiler currently covers (per-instruction), without requiring the
// stream to be a complete vertex/fragment. `alu` = instructions emit_alu handles (VALU/scalar/
// control-flow); `exports` = EXP (handled by the stage recompilers); `unsupported` = not yet handled
// (memory ops / unknown), with the first such (format, opcode) recorded. A data-driven coverage metric.
struct RecompileCoverage {
    uint32_t total = 0, alu = 0, exports = 0, unsupported = 0;
    // Instructions the recompiler handles GIVEN the right context (a resource table for MIMG /
    // MUBUF / MTBUF, or a fragment stage for VINTRP) but that recompile_coverage — which runs
    // table-less on a compute shell — cannot exercise. Counting them apart from `unsupported` gives an
    // honest "recompilable in context" number; the table-less `alu`/`unsupported` split understates it.
    uint32_t table_dependent = 0;
    int      first_bad_fmt = -1;   // Rdna2Format of the first TRULY-unsupported instruction (-1 if none)
    uint32_t first_bad_op  = 0;
    uint32_t first_bad_pc  = 0xFFFFFFFFu; // dword offset of that instruction (-1 if none)
};

// One truly-unsupported instruction, for callers that need the WHOLE census rather than the first
// site. `first_bad_*` above answers "does this shader recompile?"; it cannot answer "which of these
// 27 instructions feeds the value that comes out wrong?", which is the question an investigation
// actually asks once a program is known to be blocked.
struct RecompileUnsupportedSite {
    int      fmt = -1;      // Rdna2Format
    uint32_t opcode = 0;
    uint32_t pc = 0;        // dword offset
};

// `sites` is OPTIONAL and defaults to nullptr, which is what every existing caller passes
// implicitly. That matters: this runs on the failed-draw path and at F9 capture, so the enumeration
// must cost nothing unless a diagnostic asks for it. Passing a vector fills it with every
// unsupported instruction in stream order; sites[0] always agrees with `first_bad_*`, and a test
// pins that agreement so the two can never drift into disagreeing about the same shader.
RecompileCoverage recompile_coverage(const uint32_t* code, size_t dwords,
                                     std::vector<RecompileUnsupportedSite>* sites = nullptr);

// Test seam for the whole-stream liveness gate on GTA V's incomplete S_CSELECT_B64 source pair.
// A returned PC is admitted at the select itself; later failure to materialize VCC_HI cannot make
// this proof pass accidentally.
std::vector<uint32_t> cselect_b64_low_only_pcs_for_test(
    const uint32_t* code, size_t dwords);

// A general (non-scratch) FLAT load resolved to a base user-SGPR pointer pair (#1171). The 64-bit
// address VGPR pair of a `base + offset` flat access is `v[vaddr_lo_reg : vaddr_lo_reg+1]`, and the
// base pointer's low/high dwords live in consecutive user SGPRs `s[base_sgpr : base_sgpr+1]`. With the
// base identified, the executor can bind the containing guest allocation as an SSBO and the emitter can
// lower the load to an indexed read.
struct FlatLoadInfo {
    uint32_t load_pc = 0;        // dword offset of the flat_load in the stream
    uint32_t vaddr_lo_reg = 0;   // VADDR VGPR; the 64-bit address pair is v[vaddr_lo_reg : +1]
    uint32_t dst_reg = 0;        // first destination VGPR
    uint32_t bits = 0;           // access width in bits: 8 / 16 / 32
    uint32_t components = 0;     // dword count (x1/x2/x3/x4)
    bool     sign_extend = false;
    int32_t  base_sgpr = -1;     // resolved base-pointer low-dword user-SGPR (high dword is +1); -1 = unresolved
};
struct FlatLoadAnalysis {
    bool any = false;            // at least one general (non-scratch) FLAT memory op is present
    bool all_resolved = true;    // every general FLAT op is a resolvable load (false => keep rejecting)
    std::vector<FlatLoadInfo> loads;
};
// Identify general FLAT loads (segment != scratch) and resolve each to a base user-SGPR pointer pair,
// so a windowed-SSBO lowering can replace today's fail-visible reject (#1171). Fail-visible by design:
// any store/atomic/LDS/global-with-saddr form, or an address that does not reduce to
// `user_sgpr_pair + offset`, leaves `all_resolved=false` and the caller keeps rejecting the shader.
FlatLoadAnalysis analyze_flat_loads(const uint32_t* code, size_t dwords, uint32_t user_sgpr_count);
FlatLoadAnalysis analyze_flat_loads(const std::vector<Rdna2Inst>& ins, uint32_t user_sgpr_count);
// Whether some FLAT/GLOBAL load or ray test has no buffer of its own (by its pc) in the table.
bool has_unresolved_address_load(const std::vector<Rdna2Inst>& ins,
                                 const ShaderResourceTable& resources);

// Test hook (#1183): the set of forward s_cbranch_execz pcs the recompiler classifies as safe to
// linearize (drop the branch, run the block under per-lane EXEC). A loop-EXIT execz — one enclosed by a
// backward branch that jumps to at-or-before it — must NOT appear here, so detect_divergent_loops claims
// it and emit_divloop reconstructs the structured loop; a plain guard-to-end/if execz still does.
std::vector<uint32_t> safe_execz_branches_for_test(const uint32_t* code, size_t dwords);
// Test hook: EXECZ branch pcs admitted by the compute structured-if analysis after safe
// linearizations are removed. This distinguishes the narrow structurizer path from the generic CFG
// fallback when an end-to-end shader happens to be supported by both.
std::vector<uint32_t> structured_execz_branches_for_test(const uint32_t* code, size_t dwords);
std::vector<uint32_t> mask_test_branches_for_test(const uint32_t* code, size_t dwords,
                                                  bool wave32);

} // namespace prosper::gpu
