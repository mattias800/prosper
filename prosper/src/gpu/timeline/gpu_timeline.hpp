// gpu_timeline.hpp - native-speed semantic submit/present timeline recording.
#pragma once

#include "gpu/pm4/command_processor.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace prosper::gpu {

struct GpuTimelineMetadata {
    std::string revision;
    std::string title_id;
    std::string input_route;
};

// Compact per-submit depth/stencil programming. This is intentionally metadata-only: it lets a
// native-speed timeline prove surface/view/HTILE lifetime without snapshotting hundreds of MiB of
// shader resources for every submit (#611).
struct GpuTimelineDepthSurface {
    uint64_t depth_read_base = 0, depth_write_base = 0;
    uint64_t stencil_read_base = 0, stencil_write_base = 0;
    uint64_t htile_data_base = 0;
    uint32_t db_depth_view = 0, db_render_override = 0, db_render_override2 = 0;
    uint32_t db_depth_size_xy = 0, db_dfsm_control = 0, db_depth_info = 0;
    uint32_t db_z_info = 0, db_stencil_info = 0;
    uint32_t db_depth_size = 0, db_depth_slice = 0;
    uint32_t db_htile_surface = 0, db_rmi_l2_cache_control = 0;
    uint32_t target_width = 0, target_height = 0;
    uint32_t draw_count = 0, depth_test_count = 0, depth_write_count = 0, clear_count = 0;
    uint32_t compare_mask = 0;
    // Optional raw guest-backing hashes, enabled only for PROSPER_GPU_TIMELINE_DEPTH_HASH_DIM=WxH.
    // Bit 0/1/2 identifies valid depth/stencil/HTILE hashes respectively.
    uint32_t backing_hash_mask = 0;
    uint64_t depth_backing_hash = 0, stencil_backing_hash = 0, htile_backing_hash = 0;
    uint32_t backing_writer_kind = 0; // 0 none, otherwise GpuTimelineWriterKind
    uint64_t backing_writer_sequence = 0, backing_writer_addr = 0, backing_writer_size = 0;
    uint64_t backing_writer_order = 0, backing_writer_identity = 0;
};

// Consecutive semantic draws that use the same color-target extent. Addresses are deliberately
// excluded: they are run-local, while the extent/order signature is useful across routed boots.
struct GpuTimelineTargetSpan {
    uint32_t first_draw = 0;
    uint32_t draw_count = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct GpuTimelineDmaCopy {
    uint64_t dst = 0, src = 0;
    uint32_t bytes = 0, sels = 0;
    uint64_t command_order = 0;
    uint64_t packet_addr = 0;
};

// Raw DMA_DATA packet identity. Unlike GpuTimelineDmaCopy, this is an observation rather than an
// execution claim: it includes immediate fills, GDS-offset destinations, and rejected forms.
struct GpuTimelineDmaData {
    uint64_t dst = 0, src = 0;
    uint32_t bytes = 0, sels = 0;
    uint64_t command_order = 0;
    uint64_t packet_addr = 0;
};

struct GpuTimelineSubmit {
    uint64_t sequence = 0;
    uint64_t elapsed_ns = 0;
    uint64_t submit_no = 0;
    uint64_t process_command_order = 0;
    uint64_t first_command_order = 0;
    uint64_t last_command_order = 0;
    uint64_t color0_base = 0;
    uint32_t draw_count = 0;
    uint32_t dispatch_count = 0;
    uint32_t dma_copy_count = 0;
    uint64_t dma_data_count = 0;
    uint32_t color0_width = 0;
    uint32_t color0_height = 0;
    std::vector<GpuTimelineDepthSurface> depth_surfaces;
    std::vector<GpuTimelineTargetSpan> target_spans;
    std::vector<GpuTimelineDmaCopy> dma_copies;
    std::vector<GpuTimelineDmaData> dma_data_records;
    bool dma_data_records_truncated = false;
    bool target_spans_truncated = false;
    // Older timeline versions can report an operation count without the exact records required for
    // replay. New v8 writers retain this flag only when some other capture limitation is discovered.
    bool capture_incomplete = false;
};

// Shared by live detailed-capture selection and offline timeline inspection. A zero target extent
// disables target matching; all numeric ranges are inclusive.
struct GpuTimelineSelector {
    uint64_t min_submit_no = 1;
    uint32_t target_width = 0;
    uint32_t target_height = 0;
    uint32_t target_min_draw = 0;
    uint32_t target_max_draw = UINT32_MAX;
    uint32_t min_draws = 0;
    uint32_t max_draws = UINT32_MAX;
    uint32_t min_dispatches = 0;
    uint32_t max_dispatches = UINT32_MAX;
};

struct GpuTimelinePresent {
    uint64_t sequence = 0;
    uint64_t elapsed_ns = 0;
    uint64_t present_count = 0;
    uint64_t latest_submit_no = 0;
    int32_t buffer_index = -1;
    int64_t flip_arg = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct GpuTimelineDetail {
    uint64_t sequence = 0;
    uint64_t elapsed_ns = 0;
    uint64_t submit_no = 0;
    std::string capture_path;
    uint32_t semantic_draw_count = 0;
    uint32_t semantic_dispatch_count = 0;
    uint32_t realized_draw_count = 0;
    uint32_t realized_dispatch_count = 0;
    uint32_t operation_count = 0;
    uint32_t missing_operation_count = 0;
    uint32_t shader_version_count = 0;
    uint32_t resource_version_count = 0;
    uint64_t resource_bytes = 0;
};

enum class GpuTimelineWriterKind : uint32_t {
    Unknown = 0,
    Graphics = 1,
    Compute = 2,
    DmaData = 3,
    WriteData = 4,
};

// How an external image input was made reproducible, or why its producer remains unknown. A phase-
// bounded result is deliberately distinct from a generic miss: the capture only observed producers
// at/after an explicit semantic gate and must not imply that no earlier renderer writer existed.
enum class GpuTimelineProducerProvenance : uint32_t {
    Unknown = 0,
    ProducerHistory = 1,
    ExactRttSeed = 2,
    PhaseHistoryBounded = 3,
};

struct GpuTimelineProducer {
    uint64_t sequence = 0;
    uint64_t elapsed_ns = 0;
    uint64_t consumer_submit_no = 0;
    uint32_t consumer_operation = 0;
    uint32_t future_writer_operation = UINT32_MAX;
    uint64_t resource_addr = 0;
    uint64_t resource_size = 0;
    uint32_t resource_width = 0;
    uint32_t resource_height = 0;
    bool resolved = false;
    uint64_t producer_submit_no = 0;
    uint64_t producer_draw_index = 0;
    uint64_t producer_command_order = 0;
    uint64_t producer_target_addr = 0;
    uint32_t producer_width = 0;
    uint32_t producer_height = 0;
    GpuTimelineWriterKind first_writer_kind = GpuTimelineWriterKind::Unknown;
    uint64_t history_first_submit_no = 0;
    uint64_t history_first_draw_index = 0;
    uint64_t history_first_command_order = 0;
    uint64_t history_write_count = 0;
    uint64_t history_submit_count = 0;
    uint64_t history_window_first_submit_no = 0;
    uint64_t history_lower_bound_submit_no = 0;
    GpuTimelineProducerProvenance provenance = GpuTimelineProducerProvenance::Unknown;
    bool lifetime_truncated = false;
    bool history_window_truncated = false;
    bool first_color_has_clear = false;
    uint32_t first_color_clear_word0 = 0;
    uint32_t first_color_clear_word1 = 0;
    uint32_t first_color_control = 0;
    uint32_t first_color_control_mode = 0;
    uint32_t first_target_mask = 0;
    uint32_t first_color_format = 0;
};

// Cheap runtime counters for semantic detailed-capture diagnostics and focused tests. The counters
// distinguish compact phase observation from producer history and full submit materialization, so a
// long boot can prove that an AFTER_COMPUTE gate remained lightweight before it armed.
struct GpuTimelineCaptureCounters {
    uint64_t phase_observation_submits = 0;
    uint64_t phase_dispatches_scanned = 0;
    uint64_t prearm_history_submits_skipped = 0;
    uint64_t prearm_history_draws_skipped = 0;
    uint64_t prearm_bundle_submits_skipped = 0;
    uint64_t history_submits_recorded = 0;
    uint64_t bundle_submits_captured = 0;
    uint64_t detail_submits_captured = 0;
    uint64_t bundle_provenance_failures = 0;
    uint64_t history_lower_bound_submit_no = 0;
    bool history_phase_bounded = false;
};

// A read-before-write image leaf is temporal. Phase-bounded unknown provenance cannot close that
// dependency, so a requested bundle must remain an explicitly failed checkpoint instead of being
// advertised as complete. Non-temporal inputs remain ordinary guest-memory resources.
bool gpu_timeline_bundle_provenance_complete(GpuTimelineProducerProvenance provenance,
                                             uint32_t future_writer_operation);

// Bundle closure is cumulative across every retained submit. Once one constituent exposes a
// phase-bounded temporal image with no seed/producer, a later closed endpoint cannot make the
// earlier submit reproducible.
struct GpuTimelineBundleProvenanceState {
    bool complete = true;
    bool graph_unavailable = false;
    uint64_t first_incomplete_submit_no = 0;
    uint64_t bounded_unknown_leaf_count = 0;
};

void gpu_timeline_observe_bundle_provenance(
    GpuTimelineBundleProvenanceState& state, uint64_t submit_no,
    GpuTimelineProducerProvenance provenance, uint32_t future_writer_operation);

struct GpuTimelineFile {
    uint32_t version = 0;
    GpuTimelineMetadata metadata;
    std::vector<GpuTimelineSubmit> submits;
    std::vector<GpuTimelinePresent> presents;
    std::vector<GpuTimelineDetail> details;
    std::vector<GpuTimelineProducer> producers;
    bool truncated_tail = false;
};

class GpuTimelineWriter {
public:
    GpuTimelineWriter();
    ~GpuTimelineWriter();
    GpuTimelineWriter(const GpuTimelineWriter&) = delete;
    GpuTimelineWriter& operator=(const GpuTimelineWriter&) = delete;

    bool open(const std::string& path, const GpuTimelineMetadata& metadata, std::string& error);
    bool append_submit(const GpuTimelineSubmit& submit, std::string& error);
    bool append_present(const GpuTimelinePresent& present, std::string& error);
    bool append_detail(const GpuTimelineDetail& detail, std::string& error);
    bool append_producer(const GpuTimelineProducer& producer, std::string& error);
    bool flush(std::string& error);
    void close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

bool read_gpu_timeline(const std::string& path, GpuTimelineFile& timeline, std::string& error);
bool gpu_timeline_submit_matches(const GpuTimelineSubmit& submit,
                                 const GpuTimelineSelector& selector);
GpuTimelineCaptureCounters gpu_timeline_capture_counters();
// True only for a fully valid detailed-capture request with a nonzero AFTER_COMPUTE phase gate.
// Frontends use this canonical parse to distinguish dormant phase capture from eager capture.
bool gpu_timeline_capture_is_after_compute_gated();
// True once the matching AFTER_COMPUTE dispatch has been observed. Published atomically because
// compute realization uses it to change capture portability policy at the semantic boundary.
bool gpu_timeline_capture_after_compute_gate_armed();

// Runtime hooks. Inert unless PROSPER_GPU_TIMELINE=<path> is set. They record folded semantic state
// before renderer sampling and never realize shaders, copy resources, or invoke Vulkan. The begin
// hook returns whether compact recording was requested so callers can gate decode-time journals;
// when false, those journals must perform no count, allocation, or record writes.
bool begin_gpu_timeline_submit(uint64_t submit_no);
void record_gpu_timeline_submit(const GpuState& state, uint64_t submit_no);
void record_gpu_timeline_present(uint64_t present_count, int buffer_index, int64_t flip_arg,
                                 uint32_t width, uint32_t height,
                                 uint64_t source_flip_seq = 0);
void flush_gpu_timeline();
void close_gpu_timeline();

// Interactive frame-bundle capture (prosper-app F9): arm a one-shot capture of ONE complete displayed
// frame (every submit between two presents) into a replayable .prgbundle at `path`. Unlike a single
// .prgcap, the bundle re-runs the frame's producer submits on replay, so renderer-owned RTTs regenerate
// instead of replaying black (which they do for a deferred renderer). max_mb (0 = default) caps the
// deduplicated bundle size and the resource closure of each constituent submit. Armed from the app main
// thread; the frame is captured on the render thread between the next two presents. On-demand: near-zero
// cost (one atomic load per submit) until armed.
//
// An unstarted arm may be replaced. Collecting/writing a bundle, or an unread outcome, rejects a
// new request before it can collect another large payload. Rejection leaves the existing job intact.
struct InteractiveGrabRequest {
    bool accepted = false;
    std::string replaced_path;
    std::string error;
};
// F9's one-frame GPU path must retain submits until the selected flip's *presented* image
// has a completed producer in this bundle. Other callers keep the guest-present boundary.
enum class InteractiveGrabClosure : uint8_t { GuestPresent, PresentedGpuProducer };
struct InteractiveGrabProducerLimits {
    // Long enough for a frame that waits for a level's shaders to compile: Sonic Frontiers took
    // 38 seconds for nine frames when its first stage started.
    uint32_t wait_ms = 120'000;
    uint32_t extra_submits = 256;
    uint32_t extra_presents = 240;
};
[[nodiscard]] InteractiveGrabRequest request_interactive_capture_bundle(const std::string& path,
                                                             uint32_t max_mb = 0,
                                                             uint32_t delay_presents = 0,
                                                             InteractiveGrabClosure closure =
                                                                 InteractiveGrabClosure::GuestPresent,
                                                             InteractiveGrabProducerLimits limits = {});
bool interactive_capture_bundle_active();
// Stop admission, cancel an incomplete window, and drain completed owned work. No guest/Vulkan
// access is performed by the writer. Call before deliberate _Exit; ordinary teardown also drains.
void shutdown_interactive_capture_bundle();
// Test latch at the real writer boundary; install only while idle. The hook does not replace I/O.
bool set_interactive_bundle_writer_hook_for_test(std::function<void()> hook);

// The retained outcome of a COMPLETED interactive grab, so a frontend can tell the user what
// happened instead of leaving the answer in stderr among tens of thousands of lines (#1587). The user
// pressed a key; a keystroke that silently produces nothing is indistinguishable from one that never
// registered, and several agents on a 4K title concluded exactly that.
//
// Take-once: returns true and clears the pending outcome, false when nothing has completed since the
// last call. Poll it from the app loop.
struct InteractiveGrabOutcome {
    bool ok = false;              // the bundle was written
    std::string bundle_path;      // the .prgbundle that was, or would have been, written
    std::string error;            // empty when ok; otherwise the exact failure, budget numbers included
    // Non-empty: the bundle was closed without proof that it holds the submit which produced the
    // screenshot, and why. Its frame reached the closing flip; only the match with the picture is
    // unproven. The bundle carries the same note.
    std::string producer_note;
    uint64_t max_unique_bytes = 0;   // the budget in force, so a frontend can name the remedy
    // Exact guest-present boundaries and submits actually serialized by this one window. The
    // screenshot's source sequence and producer submit must be compared with these, not with the
    // guest-present count at the later time its BMP write completes.
    uint64_t opened_present = 0;
    std::vector<uint64_t> closed_presents;
    uint64_t opened_source_flip = 0;
    std::vector<uint64_t> closed_source_flips;
    std::vector<uint64_t> closed_submit_counts; // captured prefix at closure; GPU F9 closure may follow guest flip
    std::vector<uint64_t> captured_submits;
};
bool take_interactive_grab_outcome(InteractiveGrabOutcome& out);
// The final closing token is published synchronously, independently of the (possibly slow)
// writer. Ordinary windows close at the guest flip; GPU F9 waits until the exact selected front
// is host-presented and its producer submit is retained. The caller names the owned request path.
// A failed buffer selection retains the old front token, so no new lease can match the target.
bool interactive_grab_closed_source_flip(const std::string& bundle_path, uint64_t& source_flip);
// The selected guest flip is provisional until a successfully host-presented lease proves its
// exact producer submit was serialized. These calls are inert for ordinary/multi-frame grabs.
bool interactive_grab_pending_source_flip(const std::string& bundle_path, uint64_t& source_flip);
// Refused: closed without that proof. A frame that reached its closing flip is still written, with a
// producer_note.
enum class InteractiveGrabProducerClose : uint8_t {
    NotPending, WaitingForTarget, Captured, Refused
};
InteractiveGrabProducerClose interactive_grab_on_host_presented_source(
    const std::string& bundle_path, uint64_t source_flip, bool producer_known,
    uint64_t producer_submit);
// A successfully presented CPU fallback has no GPU producer proof. Keep its BMP usable by
// returning the bundle to a bounded guest-present closure; its join remains unknown_source.
bool interactive_grab_on_cpu_fallback(const std::string& bundle_path);
// Called from the app loop even when no guest flips or submits arrive. Also seals prior
// present/submit-budget failures, returning true only for a newly finalized refusal.
bool interactive_grab_expire_producer_wait(const std::string& bundle_path);

// Optional guest-stdout phase gate for the same whole-frame bundle. When
// PROSPER_CAPTURE_BUNDLE_AFTER_GUEST_LOG is configured together with the existing
// PROSPER_CAPTURE_BUNDLE path, an exact completed guest-log line arms one capture after skipping one
// completed present. The byte-stream observer is fragment-safe and bounded; normal play pays only the
// enabled check when the environment variable is absent.
inline constexpr size_t kGuestLogCaptureMaxLineBytes = 4096;
enum class GuestLogCaptureSource : uint8_t {
    Unknown,
    Printf,
    Puts,
    Putchar,
    Fputs,
    Fwrite,
    Write,
};
bool guest_log_capture_bundle_enabled();
void observe_guest_log_for_capture(
    const char* bytes, size_t size,
    GuestLogCaptureSource source = GuestLogCaptureSource::Unknown);

// What an armed guest-log gate actually observed, so "the marker never matched" can say WHY rather
// than leaving the operator to infer it from a missing file (#1684). The match is EXACT and stays
// exact: a marker that is a prefix of the real line — `LevelDocument Loaded: worldmap` against
// `LevelDocument Loaded: worldmap [worldmap]` — cost a full ~7-minute routed run that exited 0 and
// wrote nothing. `closest_line` is the observed line sharing the longest prefix with the marker, so
// the report can print the exact string the operator should have asked for.
struct GuestLogCaptureMiss {
    std::string marker;             // the exact line that was demanded
    uint64_t lines_observed = 0;    // completed guest-stdout lines the observer saw
    uint64_t lines_discarded = 0;   // of those, lines dropped for exceeding the byte limit or a gap
    std::string closest_line;       // observed line sharing the longest prefix with the marker
    size_t closest_prefix_bytes = 0;   // length of that shared prefix
    bool marker_too_long = false;   // the marker itself exceeds kGuestLogCaptureMaxLineBytes
};
// Pure: the exact stderr text for an armed marker that never matched. Exported so the diagnosis is
// regressable without booting a title, and so the near-miss reasoning can be asserted directly.
// Non-printable bytes are escaped in both the marker and the observed line, because an invisible
// difference (a trailing tab, a stray CR) is precisely the failure this report has to make visible.
std::string format_guest_log_capture_miss(const GuestLogCaptureMiss& miss);
// Snapshot of the live gate. Returns true when a miss report is due — i.e. a marker was configured
// and never matched. Returns false when no marker was configured or the marker matched.
bool guest_log_capture_miss_snapshot(GuestLogCaptureMiss& out);
// Prints one report for the configured automatic whole-frame capture gate when it never armed a
// capture. Registered at load through diagnostics/exit_reports.hpp (every frontend's exit path
// flushes it -- bare std::atexit reached none of them, #3353), so a run that silently produced no
// bundle now says so; exported so the same text can be asserted by a test.
void report_unfired_automatic_capture_gates();

// ---- capture tunables (#2565) ----------------------------------------------------------------
// A malformed capture tunable used to substitute a DIFFERENT policy in silence. That is the milder
// relative of #1684 — not "armed and never fired" but "configured and quietly ignored" — and it is
// invisible the same way, because the run still completes and still produces *a* result.
//
// The parse is STRICT: the whole value must be a number with nothing around it, not even a space.
// `PROSPER_CAPTURE_MAX_SUBMITS=40 ` and `=4O` (letter O) are rejected rather than accepted-as-zero.
enum class CaptureTunableStatus {
    Unset,        // absent or empty: the variable was not asked for at all
    Accepted,     // a whole number inside the accepted range
    Malformed,    // not a whole number, or trailing bytes (including whitespace)
    BelowRange,   // parsed, below the minimum this tunable accepts
    AboveRange,   // parsed, above the maximum this tunable accepts
};
struct CaptureTunableParse {
    CaptureTunableStatus status = CaptureTunableStatus::Unset;
    uint64_t value = 0;   // what parsed; meaningful for Accepted, BelowRange and AboveRange
};
CaptureTunableParse parse_capture_tunable(const char* raw, uint64_t lo, uint64_t hi);

// The interactive/automatic whole-frame bundle budget, in MiB. `request_interactive_capture_bundle`
// reads 0 as "keep the built-in default" and clamps anything else into [min, max]; both constants
// live here so a message can never claim a bound the code does not enforce.
// The default is the maximum: it reserves nothing, and a 4K frame of Kena needs 2.4 GiB.
inline constexpr uint32_t kInteractiveBundleDefaultMb = 3072;
inline constexpr uint32_t kInteractiveBundleMinMb = 64;
inline constexpr uint32_t kInteractiveBundleMaxMb = 3072;
// The capture window width, in presents.
inline constexpr uint32_t kCaptureFramesDefault = 1;
inline constexpr uint32_t kCaptureFramesMin = 1;
inline constexpr uint32_t kCaptureFramesMax = 240;

// Pure: the exact `[grab]` text for a rejected value of each substituting tunable, empty when the
// value is acceptable or unset. Each one names the variable, the rejected value with non-printable
// bytes escaped (a trailing space is precisely the typo nobody can see), the accepted range, and —
// the part that matters — the value ACTUALLY IN FORCE, so the run can never be described as
// "configured" when it is not.
std::string format_capture_bundle_max_mb_notice(const char* raw);
std::string format_capture_frames_notice(const char* raw);
// PROSPER_CAPTURE_MAX_SUBMITS REFUSES instead of substituting, because its fallback inverts the
// caller's intent: 0 means UNCAPPED, so a typo removes the only content bound on a capture that has
// reached multiple gigabytes — on exactly the runs the cap exists for. Empty when acceptable.
std::string format_capture_max_submits_refusal(const char* raw);

// The values actually in force. Both report their substitution on stderr the first time they are
// resolved, and are otherwise silent. `resolve_capture_bundle_max_mb` returns 0 for "keep the
// built-in default", exactly as the three gate constructors previously encoded it.
uint32_t resolve_capture_bundle_max_mb();
uint32_t resolve_capture_frames();
// The submit cap in force; 0 means uncapped, which is expressible ONLY by leaving the variable
// unset. A malformed or zero value has already ended the process at load with a nonzero status.
uint64_t capture_max_submits();

// ---- detailed timeline capture selector (#2564) -----------------------------------------------
// `PROSPER_GPU_TIMELINE_CAPTURE_SUBMIT` and the semantic selectors around it had the same silent
// shape #1684 fixed for the bundle gates, one selector family over: if the run never reached the
// ordinal, or no submit ever satisfied the semantic predicates, nothing was printed. The run exited
// 0 and the only evidence was a missing `.prgcap`. The `detail_submits_captured` counter that does
// exist reaches the timeline FILE and never stderr.
//
// Every field is either read from the environment at exit or mirrored into a namespace-scope atomic,
// never taken from the lazily built request object: two of the paths that build it may never run,
// and an atexit handler registered first runs after every static destructor.
struct TimelineCaptureSelectorMiss {
    std::string capture_path;      // PROSPER_GPU_TIMELINE_CAPTURE, as configured
    std::string submit_spec;       // PROSPER_GPU_TIMELINE_CAPTURE_SUBMIT, as configured
    // Semantic selectors in force, as name -> raw value. Printed verbatim so the operator sees the
    // extents and addresses they actually asked for; both are RUN-LOCAL and must be re-derived.
    std::vector<std::pair<std::string, std::string>> semantic;
    bool timeline_requested = false;   // PROSPER_GPU_TIMELINE — without it no submit is ever judged
    bool request_built = false;        // the request object was constructed at least once
    bool request_valid = false;        // ... and its configuration parsed
    bool semantic_selector = false;    // matching is by CONTENT, not by the submit ordinal alone
    bool after_compute_gated = false;  // an AFTER_COMPUTE_PROGRAM phase gate stands in front
    bool after_compute_armed = false;  // ... and it armed
    uint64_t submit_hook_reached = 0;  // record_gpu_timeline_submit entries, before any early return
    uint64_t phase_submits_observed = 0;  // submits examined for the phase program while unarmed
    uint64_t submits_examined = 0;     // submits the endpoint predicate actually judged
    uint64_t last_submit_examined = 0; // the ordinal of the last one it judged
    uint64_t detail_submits_captured = 0;  // >0 means the selector matched; no report is then due
};
// Pure: the exact stderr text for a selector that never captured. Reports "the ordinal was never
// reached" and "nothing matched the semantic predicates" DISTINCTLY, because the fixes differ — run
// longer versus re-derive the selector against this run's own timeline.
std::string format_timeline_capture_selector_miss(const TimelineCaptureSelectorMiss& miss);
// Snapshot of the live selector. True when a report is due: a selector was configured and no
// detailed capture was ever taken.
bool timeline_capture_selector_miss_snapshot(TimelineCaptureSelectorMiss& out);
// Registered at load through diagnostics/exit_reports.hpp, next to
// report_unfired_automatic_capture_gates().
void report_unfired_timeline_capture_selector();
// Marks bytes omitted by a bounded stdout adapter. It deliberately discards through the next observed
// line ending so an unobserved suffix can cause only a missed match, never a false exact-line match.
void observe_guest_log_capture_gap();

// Optional headless/remote equivalent of pressing F9. When
// PROSPER_CAPTURE_BUNDLE_TRIGGER_FILE names a regular file and PROSPER_CAPTURE_BUNDLE names the
// output, the first present that observes the trigger file arms the existing one-frame bundle.
// The trigger file is deliberately not removed: its continued existence is a durable witness that
// the external controller moved its lever, while the one-shot state prevents a second arm.
// Automatic trigger-file, fixed-present, and guest-log gates are mutually exclusive and fail closed
// when more than one is configured, so one gate's completion cannot be attributed to another arm.
// One submit's journey through the interactive frame bundle's append policy, with the capture step
// INJECTED. The injection is the point: the property at stake is an ordering -- the cap must be
// consulted before any capture work -- and an ordering cannot be regressed by a predicate that
// merely returns the right answer. A test supplies a capture step that records whether it ran, so
// moving the cap check below the capture inside this function makes the test fail.
//
// Checking the cap afterwards meant every post-cap submit paid the full capture cost, and a post-cap
// capture FAILURE set `failed` and discarded the already-valid capped bundle -- the exact outcome
// the cap exists to prevent.
struct FrameBundleAppendState {
    bool capturing = false;
    bool failed = false;
    uint64_t submits_appended = 0;
    uint64_t max_submits = 0;      // 0 = uncapped
};
enum class FrameBundleAppendOutcome {
    NotCapturing,   // the window is closed, or an earlier submit already failed
    Capped,         // the cap is met: the capture step is NOT run and the bundle is left intact
    Appended,       // the capture step ran and succeeded
    Failed,         // the capture step ran and failed; the bundle is marked failed
};
FrameBundleAppendOutcome frame_bundle_append_submit(
    FrameBundleAppendState& state, const std::function<bool()>& capture_step);

// Hook counters scoped to ONE capture window. The underlying counters are process totals, so the
// empty-window report subtracts what was latched when the window opened.
struct FrameBundleWindowCounters {
    uint64_t reached = 0, inactive = 0, not_capturing = 0;
};
// Latches the baseline. Exported alongside the report so a mutation that drops the latch is
// observable: the report then returns process totals instead of window activity.
void frame_bundle_open_window(FrameBundleWindowCounters& baseline,
                              const FrameBundleWindowCounters& totals_now);
// Saturating: if a baseline were ever missed or latched late, an unsigned wrap would print a count
// near 2^64 and read as enormous activity, the opposite of the truth this line reports.
FrameBundleWindowCounters frame_bundle_window_report(
    const FrameBundleWindowCounters& totals_now, const FrameBundleWindowCounters& baseline);

bool capture_bundle_trigger_file_enabled();

} // namespace prosper::gpu
