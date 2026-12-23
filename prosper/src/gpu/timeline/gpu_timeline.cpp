#include "host/memory/deferred_guest_result.hpp"
#include "gpu/timeline/gpu_timeline.hpp"
#include "gpu/timeline/menu_capture_runtime.hpp"

#include "build_revision.hpp"
#include "diagnostics/exit_reports.hpp"
#include "gpu/capture/gpu_capture.hpp"
#include "gpu/capture/gpu_capture_bundle.hpp"
#include "gpu/execute/gpu_dependency_graph.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/state/render_state.hpp"
#include "gpu/present/videoout_present.hpp"
#include "gpu/capture/writer_provenance.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>

#ifdef __linux__
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace prosper::gpu {
namespace {

constexpr uint8_t kFileMagic[8] = {'P', 'R', 'G', 'T', 'L', 'N', '\0', '\0'};
constexpr uint8_t kRecordMagic[4] = {'T', 'L', 'R', 'C'};
constexpr uint32_t kVersion = 10;
constexpr uint32_t kEndian = 0x01020304u;
constexpr uint32_t kMaxPayloadBytes = 1u << 20;
constexpr uint32_t kFlushInterval = 256;
constexpr uint32_t kMaxTargetSpans = 16384;
constexpr uint32_t kMaxDmaCopies = 16384;
// Raw and address-copy records are both 40 bytes. This cap lets their two journals coexist within
// the 1 MiB per-record envelope; any additional raw packets remain visible through count/truncation.
constexpr uint32_t kMaxDmaDataRecords = 8192;

enum class RecordType : uint32_t { Metadata = 1, Submit = 2, Present = 3, Detail = 4, Producer = 5 };

struct Bytes {
    std::vector<uint8_t> data;
    void raw(const void* src, size_t bytes) {
        const auto* p = static_cast<const uint8_t*>(src);
        data.insert(data.end(), p, p + bytes);
    }
    void u32(uint32_t value) {
        for (unsigned i = 0; i < 4; ++i) data.push_back(static_cast<uint8_t>(value >> (i * 8)));
    }
    void u64(uint64_t value) {
        for (unsigned i = 0; i < 8; ++i) data.push_back(static_cast<uint8_t>(value >> (i * 8)));
    }
    void string(const std::string& value) {
        u32(static_cast<uint32_t>(value.size()));
        raw(value.data(), value.size());
    }
};

struct Cursor {
    const uint8_t* data = nullptr;
    size_t left = 0;
    bool take(void* dst, size_t bytes) {
        if (bytes > left) return false;
        if (bytes) std::memcpy(dst, data, bytes);
        data += bytes;
        left -= bytes;
        return true;
    }
    bool u32(uint32_t& value) {
        uint8_t b[4];
        if (!take(b, sizeof b)) return false;
        value = uint32_t(b[0]) | uint32_t(b[1]) << 8 | uint32_t(b[2]) << 16 | uint32_t(b[3]) << 24;
        return true;
    }
    bool u64(uint64_t& value) {
        uint8_t b[8];
        if (!take(b, sizeof b)) return false;
        value = 0;
        for (unsigned i = 0; i < 8; ++i) value |= uint64_t(b[i]) << (i * 8);
        return true;
    }
    bool string(std::string& value) {
        uint32_t size = 0;
        if (!u32(size) || size > left) return false;
        value.assign(reinterpret_cast<const char*>(data), size);
        data += size;
        left -= size;
        return true;
    }
};

uint64_t hash_bytes(const uint8_t* data, size_t size) {
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

bool valid_target_spans(const GpuTimelineSubmit& submit) {
    if (submit.target_spans.empty()) return true;
    uint64_t expected_first = 0;
    for (const auto& span : submit.target_spans) {
        if (!span.draw_count || span.first_draw != expected_first) return false;
        expected_first += span.draw_count;
        if (expected_first > submit.draw_count) return false;
    }
    return submit.target_spans_truncated || expected_first == submit.draw_count;
}

bool write_all(FILE* file, const void* data, size_t bytes, std::string& error) {
    if (!bytes) return true;
    if (std::fwrite(data, 1, bytes, file) == bytes) return true;
    error = std::string("timeline write failed: ") + std::strerror(errno);
    return false;
}

bool append_record(FILE* file, RecordType type, uint64_t sequence, uint64_t elapsed_ns,
                   const Bytes& payload, std::string& error) {
    if (payload.data.size() > kMaxPayloadBytes) {
        error = "timeline record payload exceeds 1 MiB";
        return false;
    }
    Bytes body;
    body.u32(static_cast<uint32_t>(type));
    body.u32(static_cast<uint32_t>(payload.data.size()));
    body.u64(sequence);
    body.u64(elapsed_ns);
    body.raw(payload.data.data(), payload.data.size());
    const uint64_t checksum = hash_bytes(body.data.data(), body.data.size());
    Bytes trailer;
    trailer.u64(checksum);
    return write_all(file, kRecordMagic, sizeof kRecordMagic, error) &&
           write_all(file, body.data.data(), body.data.size(), error) &&
           write_all(file, trailer.data.data(), trailer.data.size(), error);
}

bool read_exact(std::ifstream& file, void* dst, size_t bytes, bool& clean_eof) {
    clean_eof = false;
    file.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
    if (file.gcount() == static_cast<std::streamsize>(bytes)) return true;
    clean_eof = file.gcount() == 0 && file.eof();
    return false;
}

const char* env_or_empty(const char* name) {
    const char* value = std::getenv(name);
    return value ? value : "";
}

std::atomic<uint64_t> g_active_submit_no{0};

bool gpu_timeline_requested() {
    static const bool requested = [] {
        const char* path = std::getenv("PROSPER_GPU_TIMELINE");
        return path && *path;
    }();
    return requested;
}

struct RuntimeRecorder {
    std::mutex mutex;
    std::unique_ptr<GpuTimelineWriter> writer;
    std::atomic<GpuTimelineWriter*> fast_writer{nullptr};
    std::atomic<uint8_t> state{0}; // 0 uninitialized, 1 active, 2 disabled/failed
    bool failed = false;

    GpuTimelineWriter* get() {
        if (GpuTimelineWriter* active = fast_writer.load(std::memory_order_acquire)) return active;
        if (state.load(std::memory_order_acquire) == 2) return nullptr;
        std::lock_guard<std::mutex> lock(mutex);
        if (writer && !failed) return writer.get();
        if (state.load(std::memory_order_relaxed) == 2) return nullptr;
        const char* path = std::getenv("PROSPER_GPU_TIMELINE");
        if (!path || !*path) {
            state.store(2, std::memory_order_release);
            return nullptr;
        }
        std::error_code ec;
        const std::filesystem::path output(path);
        if (output.has_parent_path()) std::filesystem::create_directories(output.parent_path(), ec);
        if (ec) {
            std::fprintf(stderr, "[timeline] cannot create '%s': %s\n", path, ec.message().c_str());
            failed = true;
            state.store(2, std::memory_order_release);
            return nullptr;
        }
        GpuTimelineMetadata metadata;
        metadata.revision = embedded_build_revision();
        if (const char* revision = std::getenv("PROSPER_CAPTURE_REVISION")) metadata.revision = revision;
        metadata.title_id = env_or_empty("PROSPER_CAPTURE_TITLE");
        metadata.input_route = env_or_empty("PROSPER_PAD_SCRIPT");
        writer = std::make_unique<GpuTimelineWriter>();
        std::string error;
        if (!writer->open(path, metadata, error)) {
            std::fprintf(stderr, "[timeline] open failed: %s\n", error.c_str());
            writer.reset();
            failed = true;
            state.store(2, std::memory_order_release);
            return nullptr;
        }
        std::fprintf(stderr, "[timeline] recording native submit/present index -> %s\n", path);
        GpuTimelineWriter* active = writer.get();
        fast_writer.store(active, std::memory_order_release);
        state.store(1, std::memory_order_release);
        return active;
    }

    void mark_failed(const std::string& error) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!failed) std::fprintf(stderr, "[timeline] recording failed: %s\n", error.c_str());
        failed = true;
        fast_writer.store(nullptr, std::memory_order_release);
        state.store(2, std::memory_order_release);
    }

    void close() {
        std::lock_guard<std::mutex> lock(mutex);
        fast_writer.store(nullptr, std::memory_order_release);
        if (writer) writer->close();
        state.store(2, std::memory_order_release);
    }
};

RuntimeRecorder& runtime_recorder() {
    static RuntimeRecorder recorder;
    return recorder;
}

// Mirrors of the detailed-capture selector's state, at namespace scope (#2564).
//
// The exit report may NOT read RuntimeDetailRequest itself. It is a function-local static built
// lazily on the first submit that reaches the recorder, so a run that never submits — or one whose
// timeline was never requested — has no such object at all; and an atexit handler registered at load
// runs AFTER every static destructor, so even a constructed one has ended its lifetime by then.
// #1684 hit exactly this and leaked its singleton for the same reason. These cost one relaxed store
// each on paths that already build a whole submit record.
std::atomic<bool> g_timeline_request_built{false};
std::atomic<bool> g_timeline_request_valid{false};
std::atomic<bool> g_timeline_selector_semantic{false};
std::atomic<uint64_t> g_timeline_submit_hook_reached{0};
std::atomic<uint64_t> g_timeline_selector_submits_examined{0};
std::atomic<uint64_t> g_timeline_selector_last_submit_examined{0};
std::atomic<uint64_t> g_timeline_detail_submits_captured{0};
std::atomic<bool> g_timeline_after_compute_armed{false};
std::atomic<uint64_t> g_timeline_phase_submits_observed{0};

struct RuntimeDetailRequest {
    std::string path;
    std::string predecessor_path;
    std::string bundle_path;
    uint32_t bundle_depth = 0;
    uint64_t bundle_max_unique_bytes = 1ull << 30;
    uint32_t bundle_target_width = 0;
    uint32_t bundle_target_height = 0;
    uint32_t bundle_start_target_width = 0;
    uint32_t bundle_start_target_height = 0;
    uint32_t bundle_start_target_min_index = 0;
    uint32_t bundle_start_target_max_index = UINT32_MAX;
    uint32_t bundle_checkpoint_interval = 0;
    uint32_t select_target_width = 0;
    uint32_t select_target_height = 0;
    uint32_t select_target_min_index = 0;
    uint32_t select_target_max_index = UINT32_MAX;
    uint32_t select_min_draws = 0;
    uint32_t select_max_draws = UINT32_MAX;
    uint32_t select_min_dispatches = 0;
    uint32_t select_max_dispatches = UINT32_MAX;
    uint64_t select_vertex_program = 0;
    uint64_t select_fragment_program = 0;
    uint64_t select_compute_program = 0;
    uint64_t select_after_compute_program = 0;
    uint64_t after_compute_submit_no = 0;
    uint32_t select_dispatch_threads_x = 0;
    uint32_t select_dispatch_threads_y = 0;
    uint32_t select_dispatch_threads_z = 0;
    bool semantic_selector = false;
    bool exit_after_capture = false;
    uint64_t submit_no = 0;
    bool valid = false;
    std::atomic<bool> claimed{false};
    std::atomic<bool> predecessor_claimed{false};
    std::atomic<bool> predecessor_failed{false};
    bool bundle_start_reached = false;
    std::atomic<bool> after_compute_seen{false};
    std::atomic<uint64_t> phase_observation_submits{0};
    std::atomic<uint64_t> phase_dispatches_scanned{0};
    std::atomic<uint64_t> prearm_history_submits_skipped{0};
    std::atomic<uint64_t> prearm_history_draws_skipped{0};
    std::atomic<uint64_t> prearm_bundle_submits_skipped{0};
    std::atomic<uint64_t> history_submits_recorded{0};
    std::atomic<uint64_t> bundle_submits_captured{0};
    std::atomic<uint64_t> detail_submits_captured{0};
    std::atomic<uint64_t> bundle_provenance_failures{0};
    std::atomic<uint64_t> history_lower_bound_submit_no{0};
    std::atomic<bool> history_phase_bounded{false};

    RuntimeDetailRequest() {
        // Latched before the first early return: "the request was never built at all" and "it was
        // built and rejected" are different faults with different fixes, and the exit report has to
        // tell them apart without being able to look at this object (#2564).
        g_timeline_request_built.store(true, std::memory_order_release);
        const char* path_env = std::getenv("PROSPER_GPU_TIMELINE_CAPTURE");
        const char* submit_env = std::getenv("PROSPER_GPU_TIMELINE_CAPTURE_SUBMIT");
        if ((!path_env || !*path_env) && (!submit_env || !*submit_env)) return;
        if (!path_env || !*path_env || !submit_env || !*submit_env) {
            std::fprintf(stderr, "[timeline] detailed capture requires both "
                         "PROSPER_GPU_TIMELINE_CAPTURE and PROSPER_GPU_TIMELINE_CAPTURE_SUBMIT\n");
            return;
        }
        char* end = nullptr;
        errno = 0;
        const uint64_t parsed = std::strtoull(submit_env, &end, 0);
        if (errno || !end || *end || !parsed) {
            std::fprintf(stderr, "[timeline] invalid detailed-capture submit '%s'\n", submit_env);
            return;
        }
        path = path_env;
        if (const char* predecessor = std::getenv("PROSPER_GPU_TIMELINE_CAPTURE_PREDECESSOR"))
            predecessor_path = predecessor;
        if (const char* bundle = std::getenv("PROSPER_GPU_TIMELINE_CAPTURE_BUNDLE")) {
            bundle_path = bundle;
            bundle_depth = 2;
            if (const char* depth = std::getenv("PROSPER_GPU_TIMELINE_CAPTURE_DEPTH")) {
                char* depth_end = nullptr;
                const uint64_t value = std::strtoull(depth, &depth_end, 0);
                if (!depth_end || *depth_end || value < 2 || value > 4096) {
                    std::fprintf(stderr, "[timeline] capture bundle depth must be 2..4096\n");
                    bundle_path.clear(); bundle_depth = 0;
                } else {
                    bundle_depth = static_cast<uint32_t>(value);
                }
            }
            if (const char* budget = std::getenv("PROSPER_GPU_TIMELINE_CAPTURE_MAX_UNIQUE_MB")) {
                char* budget_end = nullptr;
                const uint64_t value = std::strtoull(budget, &budget_end, 0);
                if (!budget_end || *budget_end || value < 64 || value > 4096) {
                    std::fprintf(stderr, "[timeline] capture bundle budget must be 64..4096 MiB\n");
                    bundle_path.clear(); bundle_depth = 0;
                } else {
                    bundle_max_unique_bytes = value << 20;
                }
            }
            if (const char* dimensions = std::getenv("PROSPER_GPU_TIMELINE_CAPTURE_TARGET_DIM")) {
                unsigned width = 0, height = 0; char tail = 0;
                if (std::sscanf(dimensions, "%ux%u%c", &width, &height, &tail) != 2 ||
                    !width || !height) {
                    std::fprintf(stderr, "[timeline] capture target dimension must be WxH\n");
                    bundle_path.clear(); bundle_depth = 0;
                } else {
                    bundle_target_width = width; bundle_target_height = height;
                }
            }
            if (const char* dimensions = std::getenv(
                    "PROSPER_GPU_TIMELINE_CAPTURE_START_TARGET_DIM")) {
                unsigned width = 0, height = 0; char tail = 0;
                if (std::sscanf(dimensions, "%ux%u%c", &width, &height, &tail) != 2 ||
                    !width || !height) {
                    std::fprintf(stderr, "[timeline] capture start target dimension must be WxH\n");
                    bundle_path.clear(); bundle_depth = 0;
                } else {
                    bundle_start_target_width = width;
                    bundle_start_target_height = height;
                }
            }
            if (const char* range = std::getenv(
                    "PROSPER_GPU_TIMELINE_CAPTURE_START_TARGET_DRAW_INDEX")) {
                unsigned first = 0, last = 0; char tail = 0;
                if (!bundle_start_target_width ||
                    std::sscanf(range, "%u:%u%c", &first, &last, &tail) != 2 ||
                    first > last) {
                    std::fprintf(stderr,
                                 "[timeline] capture start target draw index requires "
                                 "START_TARGET_DIM and a MIN:MAX range\n");
                    bundle_path.clear(); bundle_depth = 0;
                } else {
                    bundle_start_target_min_index = first;
                    bundle_start_target_max_index = last;
                }
            }
            if (const char* interval = std::getenv(
                    "PROSPER_GPU_TIMELINE_CAPTURE_CHECKPOINT_EVERY")) {
                char* interval_end = nullptr;
                const uint64_t value = std::strtoull(interval, &interval_end, 0);
                if (!interval_end || *interval_end || value < 1 || value > 4096) {
                    std::fprintf(stderr,
                                 "[timeline] capture bundle checkpoint interval must be 1..4096\n");
                    bundle_path.clear(); bundle_depth = 0;
                } else {
                    bundle_checkpoint_interval = static_cast<uint32_t>(value);
                }
            }
        }
        if (const char* dimensions = std::getenv("PROSPER_GPU_TIMELINE_CAPTURE_WHEN_TARGET_DIM")) {
            unsigned width = 0, height = 0; char tail = 0;
            if (std::sscanf(dimensions, "%ux%u%c", &width, &height, &tail) != 2 ||
                !width || !height) {
                std::fprintf(stderr, "[timeline] capture endpoint target dimension must be WxH\n");
                return;
            }
            select_target_width = width;
            select_target_height = height;
            semantic_selector = true;
        }
        if (const char* range = std::getenv(
                "PROSPER_GPU_TIMELINE_CAPTURE_TARGET_DRAW_INDEX")) {
            unsigned first = 0, last = 0; char tail = 0;
            if (std::sscanf(range, "%u:%u%c", &first, &last, &tail) != 2 || first > last) {
                std::fprintf(stderr, "[timeline] target draw index must be MIN:MAX\n");
                return;
            }
            select_target_min_index = first;
            select_target_max_index = last;
        }
        if (const char* min_draws = std::getenv("PROSPER_GPU_TIMELINE_CAPTURE_MIN_DRAWS")) {
            char* min_end = nullptr;
            const uint64_t value = std::strtoull(min_draws, &min_end, 0);
            if (!min_end || *min_end || value > UINT32_MAX) {
                std::fprintf(stderr, "[timeline] capture minimum draws must be 0..4294967295\n");
                return;
            }
            select_min_draws = static_cast<uint32_t>(value);
            semantic_selector = true;
        }
        if (const char* max_draws = std::getenv("PROSPER_GPU_TIMELINE_CAPTURE_MAX_DRAWS")) {
            char* max_end = nullptr;
            const uint64_t value = std::strtoull(max_draws, &max_end, 0);
            if (!max_end || *max_end || value > UINT32_MAX) {
                std::fprintf(stderr, "[timeline] capture maximum draws must be 0..4294967295\n");
                return;
            }
            select_max_draws = static_cast<uint32_t>(value);
            semantic_selector = true;
        }
        if (select_min_draws > select_max_draws) {
            std::fprintf(stderr, "[timeline] capture minimum draws exceeds maximum draws\n");
            return;
        }
        if (const char* min_dispatches = std::getenv(
                "PROSPER_GPU_TIMELINE_CAPTURE_MIN_DISPATCHES")) {
            char* min_end = nullptr;
            const uint64_t value = std::strtoull(min_dispatches, &min_end, 0);
            if (!min_end || *min_end || value > UINT32_MAX) {
                std::fprintf(stderr,
                             "[timeline] capture minimum dispatches must be 0..4294967295\n");
                return;
            }
            select_min_dispatches = static_cast<uint32_t>(value);
            semantic_selector = true;
        }
        if (const char* max_dispatches = std::getenv(
                "PROSPER_GPU_TIMELINE_CAPTURE_MAX_DISPATCHES")) {
            char* max_end = nullptr;
            const uint64_t value = std::strtoull(max_dispatches, &max_end, 0);
            if (!max_end || *max_end || value > UINT32_MAX) {
                std::fprintf(stderr,
                             "[timeline] capture maximum dispatches must be 0..4294967295\n");
                return;
            }
            select_max_dispatches = static_cast<uint32_t>(value);
            semantic_selector = true;
        }
        if (select_min_dispatches > select_max_dispatches) {
            std::fprintf(stderr,
                         "[timeline] capture minimum dispatches exceeds maximum dispatches\n");
            return;
        }
        auto parse_graphics_program = [&](const char* env_name, const char* stage,
                                          uint64_t& selected) {
            const char* program = std::getenv(env_name);
            if (!program) return true;
            char* program_end = nullptr;
            errno = 0;
            const uint64_t value = std::strtoull(program, &program_end, 0);
            if (errno || program_end == program || !program_end || *program_end) {
                std::fprintf(stderr,
                             "[timeline] capture %s program must be an address or zero\n",
                             stage);
                return false;
            }
            selected = value;
            semantic_selector |= value != 0;
            return true;
        };
        if (!parse_graphics_program(
                "PROSPER_GPU_TIMELINE_CAPTURE_WHEN_VERTEX_PROGRAM", "vertex",
                select_vertex_program) ||
            !parse_graphics_program(
                "PROSPER_GPU_TIMELINE_CAPTURE_WHEN_FRAGMENT_PROGRAM", "fragment",
                select_fragment_program))
            return;
        if (const char* program = std::getenv(
                "PROSPER_GPU_TIMELINE_CAPTURE_WHEN_COMPUTE_PROGRAM")) {
            char* program_end = nullptr;
            errno = 0;
            const uint64_t value = std::strtoull(program, &program_end, 0);
            if (errno || program_end == program || !program_end || *program_end || !value) {
                std::fprintf(stderr,
                             "[timeline] capture compute program must be a nonzero address\n");
                return;
            }
            select_compute_program = value;
            semantic_selector = true;
        }
        if (const char* program = std::getenv(
                "PROSPER_GPU_TIMELINE_CAPTURE_AFTER_COMPUTE_PROGRAM")) {
            char* program_end = nullptr;
            errno = 0;
            const uint64_t value = std::strtoull(program, &program_end, 0);
            if (errno || program_end == program || !program_end || *program_end) {
                std::fprintf(stderr,
                             "[timeline] capture after-compute program must be an address or zero\n");
                return;
            }
            select_after_compute_program = value;
            semantic_selector |= value != 0;
        }
        if (const char* dimensions = std::getenv(
                "PROSPER_GPU_TIMELINE_CAPTURE_WHEN_DISPATCH_DIM")) {
            unsigned width = 0, height = 0, depth = 0; char tail = 0;
            if (std::sscanf(dimensions, "%ux%ux%u%c", &width, &height, &depth, &tail) != 3 ||
                !width || !height || !depth) {
                std::fprintf(stderr,
                             "[timeline] capture dispatch dimension must be XxYxZ threads\n");
                return;
            }
            select_dispatch_threads_x = width;
            select_dispatch_threads_y = height;
            select_dispatch_threads_z = depth;
            semantic_selector = true;
        }
        if (const char* value = std::getenv("PROSPER_GPU_TIMELINE_EXIT_AFTER_CAPTURE"))
            exit_after_capture = *value && std::strcmp(value, "0") && std::strcmp(value, "off");
        submit_no = parsed;
        valid = true;
        g_timeline_request_valid.store(true, std::memory_order_release);
        g_timeline_selector_semantic.store(semantic_selector, std::memory_order_release);
        if (semantic_selector)
            std::fprintf(stderr, "[timeline] semantic capture endpoint submit>=%llu "
                                 "target=%ux%u target-index=%u..%u draws=%u..%u "
                                 "dispatches=%u..%u vertex=0x%llx fragment=0x%llx "
                                 "compute=0x%llx after-compute=0x%llx threads=%ux%ux%u\n",
                         static_cast<unsigned long long>(submit_no), select_target_width,
                         select_target_height, select_target_min_index,
                         select_target_max_index, select_min_draws, select_max_draws,
                         select_min_dispatches, select_max_dispatches,
                         static_cast<unsigned long long>(select_vertex_program),
                         static_cast<unsigned long long>(select_fragment_program),
                         static_cast<unsigned long long>(select_compute_program),
                         static_cast<unsigned long long>(select_after_compute_program),
                         select_dispatch_threads_x, select_dispatch_threads_y,
                         select_dispatch_threads_z);
    }
};

RuntimeDetailRequest& runtime_detail_request() {
    static RuntimeDetailRequest request;
    return request;
}

bool runtime_detail_request_is_after_compute_gated() {
    const RuntimeDetailRequest& request = runtime_detail_request();
    return request.valid && request.select_after_compute_program != 0;
}

struct RuntimeTargetWrite {
    uint64_t submit_no = 0;
    uint64_t draw_index = 0;
    uint64_t command_order = 0;
    uint64_t addr = 0;
    uint64_t size = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    bool color_has_clear = false;
    uint32_t color_clear_word0 = 0;
    uint32_t color_clear_word1 = 0;
    uint32_t color_control = 0;
    uint32_t target_mask = 0;
    uint32_t color_format = 0;
};

struct RuntimeTargetLifetime {
    const RuntimeTargetWrite* first = nullptr;
    const RuntimeTargetWrite* last = nullptr;
    uint64_t write_count = 0;
    uint64_t submit_count = 0;
};

struct RuntimeTargetKey {
    uint64_t addr = 0;
    uint64_t size = 0;
    bool operator==(const RuntimeTargetKey& other) const {
        return addr == other.addr && size == other.size;
    }
};

struct RuntimeTargetKeyHash {
    size_t operator()(const RuntimeTargetKey& key) const {
        return static_cast<size_t>(key.addr ^ (key.addr >> 32) ^ key.size ^ (key.size >> 32));
    }
};

struct RuntimeTargetAggregate {
    RuntimeTargetWrite first;
    RuntimeTargetWrite last;
    uint64_t write_count = 0;
    uint64_t submit_count = 0;
    uint64_t last_counted_submit = 0;
};

struct RuntimeProducerHistory {
    std::deque<std::vector<RuntimeTargetWrite>> submits;
    size_t capacity = 64;
    bool enabled = false;
    uint64_t first_submit_no = 0;
    uint64_t dropped_submits = 0;
    std::unordered_map<RuntimeTargetKey, RuntimeTargetAggregate, RuntimeTargetKeyHash> lifetimes;
    bool lifetime_truncated = false;
    uint64_t lower_bound_submit_no = 0;
    bool phase_bounded = false;

    RuntimeProducerHistory() {
        const RuntimeDetailRequest& request = runtime_detail_request();
        enabled = request.valid && !request.select_after_compute_program;
        if (const char* value = std::getenv("PROSPER_GPU_TIMELINE_HISTORY")) {
            char* end = nullptr;
            const uint64_t parsed = std::strtoull(value, &end, 0);
            if (end && !*end && parsed) capacity = static_cast<size_t>(std::min<uint64_t>(parsed, 65536));
        }
    }

    void remember(const GpuState& state, uint64_t submit_no) {
        if (!enabled) return;
        runtime_detail_request().history_submits_recorded.fetch_add(1, std::memory_order_relaxed);
        if (!first_submit_no) first_submit_no = submit_no;
        std::vector<RuntimeTargetWrite> writes;
        writes.reserve(state.draws.size() * kColorTargetCount);
        for (size_t i = 0; i < state.draws.size(); ++i) {
            const RenderState rs = extract_render_state(state.state_at_draw(i));
            auto remember_target = [&](uint64_t base, uint32_t width, uint32_t height,
                                       bool has_clear, uint32_t clear0, uint32_t clear1,
                                       uint32_t format) {
                if (!base || !width || !height) return;
                writes.push_back({submit_no, i, state.draws[i].command_order, base,
                                  static_cast<uint64_t>(width) * height * 4,
                                  width, height, has_clear, clear0, clear1,
                                  rs.cb_color_control, rs.cb_target_mask, format});
                const RuntimeTargetWrite& write = writes.back();
                const RuntimeTargetKey key{write.addr, write.size};
                auto found = lifetimes.find(key);
                if (found == lifetimes.end()) {
                    if (lifetimes.size() >= 65536) {
                        lifetime_truncated = true;
                    } else {
                        RuntimeTargetAggregate aggregate;
                        aggregate.first = aggregate.last = write;
                        aggregate.write_count = aggregate.submit_count = 1;
                        aggregate.last_counted_submit = submit_no;
                        lifetimes.emplace(key, std::move(aggregate));
                    }
                } else {
                    RuntimeTargetAggregate& aggregate = found->second;
                    aggregate.last = write;
                    ++aggregate.write_count;
                    if (aggregate.last_counted_submit != submit_no) {
                        ++aggregate.submit_count;
                        aggregate.last_counted_submit = submit_no;
                    }
                }
            };
            for (const auto& target : rs.color_targets)
                remember_target(target.base, target.width, target.height,
                                target.has_clear, target.clear_word0,
                                target.clear_word1, target.format);
        }
        submits.push_back(std::move(writes));
        while (submits.size() > capacity) { submits.pop_front(); ++dropped_submits; }
    }

    void begin_phase(uint64_t submit_no) {
        submits.clear();
        lifetimes.clear();
        first_submit_no = 0;
        dropped_submits = 0;
        lifetime_truncated = false;
        lower_bound_submit_no = submit_no;
        phase_bounded = true;
        enabled = true;
    }

    const RuntimeTargetWrite* latest_image(uint64_t addr, uint32_t width,
                                           uint32_t height) const {
        for (auto submit = submits.rbegin(); submit != submits.rend(); ++submit)
            for (auto write = submit->rbegin(); write != submit->rend(); ++write)
                if (write->addr == addr && (!width || write->width == width) &&
                    (!height || write->height == height))
                    return &*write;
        return nullptr;
    }

    RuntimeTargetLifetime lifetime_image(uint64_t addr, uint32_t width,
                                         uint32_t height) const {
        RuntimeTargetLifetime lifetime;
        for (const auto& [key, aggregate] : lifetimes) {
            (void)key;
            if (aggregate.last.addr != addr || (width && aggregate.last.width != width) ||
                (height && aggregate.last.height != height))
                continue;
            if (!lifetime.first || aggregate.first.submit_no < lifetime.first->submit_no ||
                (aggregate.first.submit_no == lifetime.first->submit_no &&
                 aggregate.first.command_order < lifetime.first->command_order))
                lifetime.first = &aggregate.first;
            if (!lifetime.last || aggregate.last.submit_no > lifetime.last->submit_no ||
                (aggregate.last.submit_no == lifetime.last->submit_no &&
                 aggregate.last.command_order > lifetime.last->command_order))
                lifetime.last = &aggregate.last;
            lifetime.write_count += aggregate.write_count;
            lifetime.submit_count += aggregate.submit_count;
        }
        return lifetime;
    }

    uint64_t window_first_submit_no() const {
        return first_submit_no ? first_submit_no + dropped_submits : 0;
    }
};

RuntimeProducerHistory& runtime_producer_history() {
    static RuntimeProducerHistory history;
    return history;
}

struct RuntimeCaptureBundle {
    struct BoundaryDs {
        uint64_t submit_no = 0;
        uint64_t bytes = 0;
        std::vector<GpuCaptureDsSeed> seeds;
    };
    GpuCaptureBundle bundle;
    bool budget_exhausted = false;
    bool failed = false;
    bool started = false;
    std::chrono::steady_clock::time_point started_at;
    uint64_t captured_resource_bytes = 0;
    uint64_t captured_submit_count = 0;
    uint64_t boundary_ds_bytes = 0;
    std::deque<BoundaryDs> boundary_ds;
    GpuTimelineBundleProvenanceState provenance;
};

RuntimeCaptureBundle& runtime_capture_bundle() {
    static RuntimeCaptureBundle state;
    return state;
}

void reset_runtime_capture_bundle() {
    runtime_capture_bundle() = {};
}

GpuTimelineProducerProvenance runtime_image_provenance(
    const GpuDependencyAccess& access, const GpuCaptureFile& capture,
    const RuntimeProducerHistory& history) {
    if (history.latest_image(access.addr, access.width, access.height))
        return GpuTimelineProducerProvenance::ProducerHistory;
    if (std::any_of(capture.rtt_seeds.begin(), capture.rtt_seeds.end(),
                    [&](const GpuCaptureRttSeed& seed) {
                        return gpu_dependency_rtt_seed_matches(access, seed);
                    }))
        return GpuTimelineProducerProvenance::ExactRttSeed;
    return history.phase_bounded
        ? GpuTimelineProducerProvenance::PhaseHistoryBounded
        : GpuTimelineProducerProvenance::Unknown;
}

bool observe_runtime_bundle_provenance(const GpuCaptureFile& capture,
                                       const RuntimeProducerHistory& history,
                                       GpuTimelineBundleProvenanceState& provenance,
                                       uint64_t submit_no, std::string& error) {
    GpuReplayFrame replay;
    GpuDependencyGraph graph;
    if (!materialize_gpu_replay(capture, replay, error) ||
        !build_gpu_dependency_graph(replay, graph, error))
        return false;
    for (const auto& leaf : graph.external_leaves) {
        if (leaf.access.resource_class != ResourceClass::Texture &&
            leaf.access.resource_class != ResourceClass::StorageImage)
            continue;
        gpu_timeline_observe_bundle_provenance(
            provenance, submit_no,
            runtime_image_provenance(leaf.access, capture, history),
            leaf.first_future_writer);
    }
    return true;
}

enum class RuntimeCapturePhaseObservation { Ready, Waiting, ArmedThisSubmit };

RuntimeCapturePhaseObservation observe_runtime_capture_phase(RuntimeDetailRequest& request,
                                                             const GpuState& state,
                                                             uint64_t submit_no) {
    if (!request.select_after_compute_program ||
        request.after_compute_seen.load(std::memory_order_acquire))
        return RuntimeCapturePhaseObservation::Ready;
    request.phase_observation_submits.fetch_add(1, std::memory_order_relaxed);
    g_timeline_phase_submits_observed.fetch_add(1, std::memory_order_relaxed);
    for (const auto& dispatch : state.dispatches) {
        request.phase_dispatches_scanned.fetch_add(1, std::memory_order_relaxed);
        if (compute_dispatch_code_addr(state, dispatch) != request.select_after_compute_program)
            continue;
        request.after_compute_submit_no = submit_no;
        request.after_compute_seen.store(true, std::memory_order_release);
        g_timeline_after_compute_armed.store(true, std::memory_order_release);
        std::fprintf(stderr,
                     "[timeline] capture after-compute gate armed submit=%llu program=0x%llx "
                     "observed-submits=%llu dispatches-scanned=%llu history-submits-skipped=%llu "
                     "history-draws-skipped=%llu bundle-submits-skipped=%llu\n",
                     static_cast<unsigned long long>(submit_no),
                     static_cast<unsigned long long>(request.select_after_compute_program),
                     static_cast<unsigned long long>(
                         request.phase_observation_submits.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(
                         request.phase_dispatches_scanned.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(
                         request.prearm_history_submits_skipped.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(
                         request.prearm_history_draws_skipped.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(
                         request.prearm_bundle_submits_skipped.load(std::memory_order_relaxed)));
        return RuntimeCapturePhaseObservation::ArmedThisSubmit;
    }
    return RuntimeCapturePhaseObservation::Waiting;
}

bool runtime_capture_endpoint_matches(RuntimeDetailRequest& request,
                                      const GpuTimelineSubmit& submit,
                                      const GpuState& state) {
    const uint64_t submit_no = submit.submit_no;
    if (request.select_after_compute_program) {
        // The phase program's submit only arms the request. Even if it also satisfies every
        // endpoint predicate, capture begins with a strictly later submit.
        if (!request.after_compute_seen.load(std::memory_order_acquire) ||
            submit_no <= request.after_compute_submit_no)
            return false;
    }
    if (submit_no < request.submit_no) return false;
    if (!request.semantic_selector)
        return submit_no == request.submit_no;
    GpuTimelineSelector selector;
    selector.min_submit_no = request.submit_no;
    selector.target_width = request.select_target_width;
    selector.target_height = request.select_target_height;
    selector.target_min_draw = request.select_target_min_index;
    selector.target_max_draw = request.select_target_max_index;
    selector.min_draws = request.select_min_draws;
    selector.max_draws = request.select_max_draws;
    selector.min_dispatches = request.select_min_dispatches;
    selector.max_dispatches = request.select_max_dispatches;
    if (!gpu_timeline_submit_matches(submit, selector)) return false;
    if (request.select_vertex_program || request.select_fragment_program) {
        bool matching_draw = false;
        for (size_t draw_index = 0; draw_index < state.draws.size(); ++draw_index) {
            const RenderState render = extract_render_state(state.state_at_draw(draw_index));
            if (request.select_vertex_program &&
                render.es_addr != request.select_vertex_program)
                continue;
            if (request.select_fragment_program &&
                render.ps_addr != request.select_fragment_program)
                continue;
            // Keep target and program predicates attached to one semantic draw.  Submit-wide
            // independent matches can otherwise select a pass whose target belongs to one draw
            // while the requested shader pair belongs to another.
            if (request.select_target_width &&
                (render.color0_width != request.select_target_width ||
                 render.color0_height != request.select_target_height ||
                 draw_index < request.select_target_min_index ||
                 draw_index > request.select_target_max_index))
                continue;
            matching_draw = true;
            break;
        }
        if (!matching_draw) return false;
    }
    if (request.select_compute_program || request.select_dispatch_threads_x) {
        bool matching_dispatch = false;
        for (const auto& dispatch : state.dispatches) {
            if (request.select_compute_program &&
                compute_dispatch_code_addr(state, dispatch) != request.select_compute_program)
                continue;
            if (request.select_dispatch_threads_x) {
                const ComputeLaunchDimensions launch = resolve_compute_launch(dispatch);
                if (launch.threads_x != request.select_dispatch_threads_x ||
                    launch.threads_y != request.select_dispatch_threads_y ||
                    launch.threads_z != request.select_dispatch_threads_z)
                    continue;
            }
            matching_dispatch = true;
            break;
        }
        if (!matching_dispatch) return false;
    }
    std::fprintf(stderr, "[timeline] semantic capture selector matched submit=%llu\n",
                 static_cast<unsigned long long>(submit_no));
    return true;
}

bool same_depth_surface(const GpuTimelineDepthSurface& a, const GpuTimelineDepthSurface& b) {
    return std::tie(a.depth_read_base, a.depth_write_base,
                    a.stencil_read_base, a.stencil_write_base, a.htile_data_base,
                    a.db_depth_view, a.db_render_override, a.db_render_override2,
                    a.db_depth_size_xy, a.db_dfsm_control, a.db_depth_info,
                    a.db_z_info, a.db_stencil_info, a.db_depth_size, a.db_depth_slice,
                    a.db_htile_surface, a.db_rmi_l2_cache_control,
                    a.target_width, a.target_height) ==
           std::tie(b.depth_read_base, b.depth_write_base,
                    b.stencil_read_base, b.stencil_write_base, b.htile_data_base,
                    b.db_depth_view, b.db_render_override, b.db_render_override2,
                    b.db_depth_size_xy, b.db_dfsm_control, b.db_depth_info,
                    b.db_z_info, b.db_stencil_info, b.db_depth_size, b.db_depth_slice,
                    b.db_htile_surface, b.db_rmi_l2_cache_control,
                    b.target_width, b.target_height);
}

bool hash_guest_backing(uint64_t addr, uint64_t size, uint64_t& hash) {
    constexpr uint64_t kMaxHashBytes = 64ull << 20;
    if (!addr || !size || size > kMaxHashBytes || size > UINT32_MAX) return false;
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
#ifdef __linux__
    const host::GuestBufferInKernel in_kernel(
        reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), size);
    size_t done = 0;
    while (done < bytes.size()) {
        iovec local{bytes.data() + done, bytes.size() - done};
        iovec remote{reinterpret_cast<void*>(static_cast<uintptr_t>(addr + done)),
                     bytes.size() - done};
        ssize_t copied;
        do {
            copied = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
        } while (copied < 0 && errno == EINTR);
        if (copied <= 0) return false;
        done += static_cast<size_t>(copied);
    }
#else
    if (!guest_readable(addr, static_cast<uint32_t>(size))) return false;
    std::memcpy(bytes.data(), reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), bytes.size());
#endif
    hash = gpu_capture_hash(bytes);
    return true;
}

bool runtime_submit_has_target(const GpuState& state, uint32_t width, uint32_t height,
                               uint32_t min_draw = 0, uint32_t max_draw = UINT32_MAX) {
    if (!width || !height) return false;
    for (size_t i = 0; i < state.draws.size(); ++i) {
        if (i < min_draw || i > max_draw) continue;
        const RenderState rs = extract_render_state(state.state_at_draw(i));
        if (rs.color0_width == width && rs.color0_height == height) return true;
    }
    return false;
}

void begin_runtime_capture_bundle() {
    RuntimeCaptureBundle& state = runtime_capture_bundle();
    if (state.started) return;
    state.started = true;
    state.started_at = std::chrono::steady_clock::now();
}

bool append_runtime_capture_bundle(const GpuCaptureFile& capture, uint64_t max_unique_bytes,
                                   std::string& error) {
    RuntimeCaptureBundle& state = runtime_capture_bundle();
    if (state.budget_exhausted) { error = "capture bundle unique-byte budget was already exhausted"; return false; }
    const size_t chunks = state.bundle.chunks.size();
    const size_t hashes = state.bundle.chunk_hashes.size();
    const size_t resources = state.bundle.resources.size();
    const size_t submits = state.bundle.submits.size();
    const uint64_t logical = state.bundle.logical_bytes;
    if (!append_gpu_capture_bundle(state.bundle, capture, error)) return false;
    const uint64_t attempted_unique_bytes = gpu_capture_bundle_unique_bytes(state.bundle);
    if (attempted_unique_bytes <= max_unique_bytes) {
        for (const auto& blob : capture.blobs) state.captured_resource_bytes += blob.bytes.size();
        return true;
    }
    state.bundle.chunks.resize(chunks); state.bundle.chunk_hashes.resize(hashes);
    state.bundle.resources.resize(resources);
    state.bundle.submits.resize(submits); state.bundle.logical_bytes = logical;
    state.bundle.chunk_indices_by_hash.clear();
    state.bundle.resource_indices_by_hash.clear();
    state.budget_exhausted = true;
    error = "capture bundle unique bytes " + std::to_string(attempted_unique_bytes) +
            " exceeded limit " + std::to_string(max_unique_bytes);
    return false;
}

void trim_runtime_capture_bundle(size_t max_submits) {
    RuntimeCaptureBundle& state = runtime_capture_bundle();
    GpuCaptureBundle& bundle = state.bundle;
    while (bundle.submits.size() > max_submits) {
        const uint64_t removed_submit = bundle.submits.front().submit_index;
        bundle.logical_bytes -= bundle.submits.front().logical_bytes;
        bundle.submits.erase(bundle.submits.begin());
        if (!state.boundary_ds.empty() && state.boundary_ds.front().submit_no == removed_submit) {
            state.boundary_ds_bytes -= state.boundary_ds.front().bytes;
            state.boundary_ds.pop_front();
        }
    }
}

bool capture_metadata_only(const GpuCaptureFile& capture) {
    return std::any_of(
        capture.metadata.renderer_env.begin(), capture.metadata.renderer_env.end(),
        [](const auto& entry) {
            return entry.first == "PROSPER_GPU_CAPTURE_METADATA_ONLY" &&
                   !entry.second.empty() && entry.second != "0" && entry.second != "off";
        });
}

bool snapshot_runtime_bundle_boundary_ds(const GpuCaptureFile& capture, uint64_t submit_no,
                                         uint64_t max_bytes,
                                         RuntimeCaptureBundle::BoundaryDs& boundary,
                                         std::string& error) {
    boundary = {};
    boundary.submit_no = submit_no;
    if (capture_metadata_only(capture) || !gpu_capture_ds_seed_snapshot_available()) return true;
    if (!read_all_gpu_capture_ds_seeds(boundary.seeds, error)) return false;
    for (const auto& seed : boundary.seeds) {
        const uint64_t bytes = seed.depth.size() + seed.stencil.size();
        if (boundary.bytes > UINT64_MAX - bytes) {
            error = "phase-bundle DS boundary size overflow";
            return false;
        }
        boundary.bytes += bytes;
    }
    const RuntimeCaptureBundle& state = runtime_capture_bundle();
    if (boundary.bytes > max_bytes || state.boundary_ds_bytes > max_bytes - boundary.bytes) {
        error = "phase-bundle DS boundaries exceed the capture byte budget";
        return false;
    }
    return true;
}

bool install_runtime_bundle_boundary_ds(std::string& error) {
    RuntimeCaptureBundle& state = runtime_capture_bundle();
    if (state.bundle.submits.empty() || state.boundary_ds.empty()) return true;
    if (state.bundle.submits.front().submit_index != state.boundary_ds.front().submit_no) {
        error = "phase-bundle DS boundary does not match its first retained submit";
        return false;
    }
    return replace_gpu_capture_bundle_submit_ds_seeds(
        state.bundle, 0, state.boundary_ds.front().seeds, error);
}

bool runtime_capture_bundle_within_budget(uint64_t max_unique_bytes, std::string& error) {
    RuntimeCaptureBundle& state = runtime_capture_bundle();
    const uint64_t unique_bytes = gpu_capture_bundle_unique_bytes(state.bundle);
    if (unique_bytes <= max_unique_bytes) return true;
    state.budget_exhausted = true;
    error = "capture bundle unique bytes " + std::to_string(unique_bytes) +
            " exceeded limit " + std::to_string(max_unique_bytes) +
            " after installing the DS boundary";
    return false;
}

bool write_runtime_capture_bundle_checkpoint(const std::string& path,
                                             uint64_t max_unique_bytes,
                                             std::string& error) {
    RuntimeCaptureBundle& state = runtime_capture_bundle();
    const bool has_boundary = !state.bundle.submits.empty() && !state.boundary_ds.empty();
    if (!install_runtime_bundle_boundary_ds(error)) return false;
    const bool prepared = compact_gpu_capture_bundle(state.bundle, error);
    const bool written = prepared &&
        runtime_capture_bundle_within_budget(max_unique_bytes, error) &&
        write_gpu_capture_bundle(path, state.bundle, error);
    const std::string operation_error = error;
    if (!has_boundary) return written;
    std::string restore_error;
    const bool restored = replace_gpu_capture_bundle_submit_ds_seeds(
        state.bundle, 0, {}, restore_error) &&
        compact_gpu_capture_bundle(state.bundle, restore_error);
    if (!restored) {
        error = "could not restore rolling bundle after DS checkpoint: " + restore_error;
        state.failed = true;
        return false;
    }
    if (!written) error = operation_error;
    return written;
}

GpuCaptureMetadata runtime_capture_metadata(uint64_t submit_no) {
    GpuCaptureMetadata metadata;
    metadata.width = present_width();
    metadata.height = present_height();
    metadata.submit_index = submit_no;
    metadata.revision = embedded_build_revision();
    if (const char* revision = std::getenv("PROSPER_CAPTURE_REVISION")) metadata.revision = revision;
    metadata.title_id = env_or_empty("PROSPER_CAPTURE_TITLE");
    metadata.input_route = env_or_empty("PROSPER_PAD_SCRIPT");
    metadata.savedata_dir = env_or_empty("PROSPER_SAVEDATA_DIR");
    RuntimeDetailRequest& request = runtime_detail_request();
    const uint64_t history_lower_bound =
        request.history_lower_bound_submit_no.load(std::memory_order_relaxed);
    if (request.history_phase_bounded.load(std::memory_order_relaxed))
        metadata.renderer_env.emplace_back(
            "PROSPER_CAPTURE_HISTORY_LOWER_BOUND_SUBMIT", std::to_string(history_lower_bound));
    annotate_gpu_capture_save_roots(metadata);
    annotate_gpu_capture_scanout(metadata);
    return metadata;
}

GpuTimelineDetail capture_detail(const GpuTimelineSubmit& submit, const std::string& path,
                                 const GpuCaptureFile& capture) {
    GpuTimelineDetail detail;
    detail.submit_no = submit.submit_no;
    detail.capture_path = path;
    detail.semantic_draw_count = submit.draw_count;
    detail.semantic_dispatch_count = submit.dispatch_count;
    detail.realized_draw_count = static_cast<uint32_t>(capture.draws.size());
    detail.realized_dispatch_count = static_cast<uint32_t>(capture.computes.size());
    detail.operation_count = static_cast<uint32_t>(capture.operations.size());
    detail.missing_operation_count = static_cast<uint32_t>(std::count_if(
        capture.operations.begin(), capture.operations.end(),
        [](const auto& operation) { return !operation.realized; }));
    detail.shader_version_count = static_cast<uint32_t>(capture.shader_versions.size());
    detail.resource_version_count = static_cast<uint32_t>(capture.blobs.size());
    for (const auto& blob : capture.blobs) detail.resource_bytes += blob.bytes.size();
    return detail;
}

void log_capture_detail(const GpuTimelineDetail& detail) {
    std::fprintf(stderr, "[timeline] captured submit %llu: draws=%u/%u dispatches=%u/%u "
                         "versions=%u shaders/%u resources (%llu bytes) -> %s\n",
                 static_cast<unsigned long long>(detail.submit_no), detail.realized_draw_count,
                 detail.semantic_draw_count, detail.realized_dispatch_count,
                 detail.semantic_dispatch_count, detail.shader_version_count,
                 detail.resource_version_count, static_cast<unsigned long long>(detail.resource_bytes),
                 detail.capture_path.c_str());
}

} // namespace

bool gpu_timeline_capture_is_after_compute_gated() {
    return runtime_detail_request_is_after_compute_gated();
}

bool gpu_timeline_capture_after_compute_gate_armed() {
    const RuntimeDetailRequest& request = runtime_detail_request();
    return request.valid && request.select_after_compute_program != 0 &&
        request.after_compute_seen.load(std::memory_order_acquire);
}

GpuTimelineCaptureCounters gpu_timeline_capture_counters() {
    const RuntimeDetailRequest& request = runtime_detail_request();
    GpuTimelineCaptureCounters counters;
    counters.phase_observation_submits =
        request.phase_observation_submits.load(std::memory_order_relaxed);
    counters.phase_dispatches_scanned =
        request.phase_dispatches_scanned.load(std::memory_order_relaxed);
    counters.prearm_history_submits_skipped =
        request.prearm_history_submits_skipped.load(std::memory_order_relaxed);
    counters.prearm_history_draws_skipped =
        request.prearm_history_draws_skipped.load(std::memory_order_relaxed);
    counters.prearm_bundle_submits_skipped =
        request.prearm_bundle_submits_skipped.load(std::memory_order_relaxed);
    counters.history_submits_recorded =
        request.history_submits_recorded.load(std::memory_order_relaxed);
    counters.bundle_submits_captured =
        request.bundle_submits_captured.load(std::memory_order_relaxed);
    counters.detail_submits_captured =
        request.detail_submits_captured.load(std::memory_order_relaxed);
    counters.bundle_provenance_failures =
        request.bundle_provenance_failures.load(std::memory_order_relaxed);
    counters.history_lower_bound_submit_no =
        request.history_lower_bound_submit_no.load(std::memory_order_relaxed);
    counters.history_phase_bounded =
        request.history_phase_bounded.load(std::memory_order_relaxed);
    return counters;
}

bool gpu_timeline_bundle_provenance_complete(GpuTimelineProducerProvenance provenance,
                                             uint32_t future_writer_operation) {
    return future_writer_operation == UINT32_MAX ||
           provenance != GpuTimelineProducerProvenance::PhaseHistoryBounded;
}

void gpu_timeline_observe_bundle_provenance(
    GpuTimelineBundleProvenanceState& state, uint64_t submit_no,
    GpuTimelineProducerProvenance provenance, uint32_t future_writer_operation) {
    if (gpu_timeline_bundle_provenance_complete(provenance, future_writer_operation)) return;
    if (state.complete) state.first_incomplete_submit_no = submit_no;
    state.complete = false;
    ++state.bounded_unknown_leaf_count;
}

struct GpuTimelineWriter::Impl {
    FILE* file = nullptr;
    std::mutex mutex;
    uint64_t next_sequence = 0;
    uint32_t records_since_flush = 0;
    std::chrono::steady_clock::time_point start;

    uint64_t elapsed_ns() const {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count());
    }

    bool append(RecordType type, const Bytes& payload, std::string& error) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!file) {
            error = "timeline writer is not open";
            return false;
        }
        if (!append_record(file, type, next_sequence++, elapsed_ns(), payload, error)) return false;
        if (++records_since_flush >= kFlushInterval) {
            if (std::fflush(file) != 0) {
                error = std::string("timeline flush failed: ") + std::strerror(errno);
                return false;
            }
            records_since_flush = 0;
        }
        return true;
    }
};

GpuTimelineWriter::GpuTimelineWriter() : impl_(std::make_unique<Impl>()) {}
GpuTimelineWriter::~GpuTimelineWriter() { close(); }

bool GpuTimelineWriter::open(const std::string& path, const GpuTimelineMetadata& metadata,
                             std::string& error) {
    close();
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->file = std::fopen(path.c_str(), "wb");
    if (!impl_->file) {
        error = std::string("cannot open timeline: ") + std::strerror(errno);
        return false;
    }
    std::setvbuf(impl_->file, nullptr, _IOFBF, 1u << 20);
    impl_->start = std::chrono::steady_clock::now();
    impl_->next_sequence = 0;
    impl_->records_since_flush = 0;
    Bytes header;
    header.raw(kFileMagic, sizeof kFileMagic);
    header.u32(kVersion);
    header.u32(kEndian);
    if (!write_all(impl_->file, header.data.data(), header.data.size(), error)) {
        std::fclose(impl_->file);
        impl_->file = nullptr;
        return false;
    }
    Bytes payload;
    payload.string(metadata.revision);
    payload.string(metadata.title_id);
    payload.string(metadata.input_route);
    if (!append_record(impl_->file, RecordType::Metadata, impl_->next_sequence++, 0, payload, error) ||
        std::fflush(impl_->file) != 0) {
        if (error.empty()) error = std::string("timeline header flush failed: ") + std::strerror(errno);
        std::fclose(impl_->file);
        impl_->file = nullptr;
        return false;
    }
    return true;
}

bool GpuTimelineWriter::append_submit(const GpuTimelineSubmit& submit, std::string& error) {
    if (submit.depth_surfaces.size() > 65536) {
        error = "timeline submit has too many depth surfaces";
        return false;
    }
    if (submit.target_spans.size() > kMaxTargetSpans) {
        error = "timeline submit has too many target spans";
        return false;
    }
    if (!valid_target_spans(submit)) {
        error = "timeline submit has invalid target spans";
        return false;
    }
    if (submit.dma_copies.size() > kMaxDmaCopies ||
        submit.dma_copy_count != submit.dma_copies.size()) {
        error = "timeline submit has invalid ordered DMA records";
        return false;
    }
    if (submit.dma_data_records.size() > kMaxDmaDataRecords ||
        submit.dma_data_count < submit.dma_data_records.size() ||
        (!submit.dma_data_records_truncated &&
         submit.dma_data_count != submit.dma_data_records.size()) ||
        (submit.dma_data_records_truncated &&
         submit.dma_data_count <= submit.dma_data_records.size())) {
        error = "timeline submit has invalid raw DMA_DATA journal";
        return false;
    }
    Bytes payload;
    payload.u64(submit.submit_no);
    payload.u64(submit.process_command_order);
    payload.u64(submit.first_command_order);
    payload.u64(submit.last_command_order);
    payload.u64(submit.color0_base);
    payload.u32(submit.draw_count);
    payload.u32(submit.dispatch_count);
    payload.u32(submit.color0_width);
    payload.u32(submit.color0_height);
    // v7 prefixes its optional tail with operation support metadata. v8 appends exact DMA records
    // after the v6 target-span suffix, leaving the complete v1-v7 prefix byte-compatible.
    if (!submit.depth_surfaces.empty() || !submit.target_spans.empty() ||
        submit.target_spans_truncated || submit.dma_copy_count || submit.capture_incomplete ||
        !submit.dma_copies.empty() || submit.dma_data_count ||
        !submit.dma_data_records.empty() || submit.dma_data_records_truncated) {
        payload.u32(submit.dma_copy_count);
        payload.u32(submit.capture_incomplete ? 1u : 0u);
        payload.u32(static_cast<uint32_t>(submit.depth_surfaces.size()));
        for (const auto& ds : submit.depth_surfaces) {
            payload.u64(ds.depth_read_base); payload.u64(ds.depth_write_base);
            payload.u64(ds.stencil_read_base); payload.u64(ds.stencil_write_base);
            payload.u64(ds.htile_data_base);
            payload.u32(ds.db_depth_view); payload.u32(ds.db_render_override);
            payload.u32(ds.db_render_override2); payload.u32(ds.db_depth_size_xy);
            payload.u32(ds.db_dfsm_control); payload.u32(ds.db_depth_info);
            payload.u32(ds.db_z_info); payload.u32(ds.db_stencil_info);
            payload.u32(ds.db_depth_size); payload.u32(ds.db_depth_slice);
            payload.u32(ds.db_htile_surface); payload.u32(ds.db_rmi_l2_cache_control);
            payload.u32(ds.target_width); payload.u32(ds.target_height);
            payload.u32(ds.draw_count); payload.u32(ds.depth_test_count);
            payload.u32(ds.depth_write_count); payload.u32(ds.clear_count);
            payload.u32(ds.compare_mask);
            payload.u32(ds.backing_hash_mask); payload.u64(ds.depth_backing_hash);
            payload.u64(ds.stencil_backing_hash); payload.u64(ds.htile_backing_hash);
            payload.u32(ds.backing_writer_kind); payload.u64(ds.backing_writer_sequence);
            payload.u64(ds.backing_writer_addr); payload.u64(ds.backing_writer_size);
            payload.u64(ds.backing_writer_order); payload.u64(ds.backing_writer_identity);
        }
        payload.u32(static_cast<uint32_t>(submit.target_spans.size()));
        for (const auto& span : submit.target_spans) {
            payload.u32(span.first_draw); payload.u32(span.draw_count);
            payload.u32(span.width); payload.u32(span.height);
        }
        payload.u32(submit.target_spans_truncated ? 1u : 0u);
        payload.u32(static_cast<uint32_t>(submit.dma_copies.size()));
        for (const auto& copy : submit.dma_copies) {
            payload.u64(copy.dst); payload.u64(copy.src); payload.u32(copy.bytes);
            payload.u32(copy.sels); payload.u64(copy.command_order);
            payload.u64(copy.packet_addr);
        }
        // v10 appends the raw DMA_DATA census after the v8 address-copy records. `count` is
        // uncapped while the retained vector is bounded, so an absent packet and a truncated
        // instrument can never produce the same evidence.
        payload.u64(submit.dma_data_count);
        payload.u32(submit.dma_data_records_truncated ? 1u : 0u);
        payload.u32(static_cast<uint32_t>(submit.dma_data_records.size()));
        for (const auto& record : submit.dma_data_records) {
            payload.u64(record.dst); payload.u64(record.src); payload.u32(record.bytes);
            payload.u32(record.sels); payload.u64(record.command_order);
            payload.u64(record.packet_addr);
        }
    }
    return impl_->append(RecordType::Submit, payload, error);
}

bool GpuTimelineWriter::append_present(const GpuTimelinePresent& present, std::string& error) {
    Bytes payload;
    payload.u64(present.present_count);
    payload.u64(present.latest_submit_no);
    payload.u32(std::bit_cast<uint32_t>(present.buffer_index));
    payload.u64(std::bit_cast<uint64_t>(present.flip_arg));
    payload.u32(present.width);
    payload.u32(present.height);
    return impl_->append(RecordType::Present, payload, error);
}

bool GpuTimelineWriter::append_detail(const GpuTimelineDetail& detail, std::string& error) {
    Bytes payload;
    payload.u64(detail.submit_no);
    payload.string(detail.capture_path);
    payload.u32(detail.semantic_draw_count);
    payload.u32(detail.semantic_dispatch_count);
    payload.u32(detail.realized_draw_count);
    payload.u32(detail.realized_dispatch_count);
    payload.u32(detail.operation_count);
    payload.u32(detail.missing_operation_count);
    payload.u32(detail.shader_version_count);
    payload.u32(detail.resource_version_count);
    payload.u64(detail.resource_bytes);
    return impl_->append(RecordType::Detail, payload, error);
}

bool GpuTimelineWriter::append_producer(const GpuTimelineProducer& producer, std::string& error) {
    Bytes payload;
    payload.u64(producer.consumer_submit_no);
    payload.u32(producer.consumer_operation);
    payload.u32(producer.future_writer_operation);
    payload.u64(producer.resource_addr);
    payload.u64(producer.resource_size);
    payload.u32(producer.resource_width);
    payload.u32(producer.resource_height);
    payload.u32(producer.resolved ? 1u : 0u);
    payload.u64(producer.producer_submit_no);
    payload.u64(producer.producer_draw_index);
    payload.u64(producer.producer_command_order);
    payload.u64(producer.producer_target_addr);
    payload.u32(producer.producer_width);
    payload.u32(producer.producer_height);
    payload.u32(static_cast<uint32_t>(producer.first_writer_kind));
    payload.u64(producer.history_first_submit_no);
    payload.u64(producer.history_first_draw_index);
    payload.u64(producer.history_first_command_order);
    payload.u64(producer.history_write_count);
    payload.u64(producer.history_submit_count);
    payload.u64(producer.history_window_first_submit_no);
    payload.u32(producer.lifetime_truncated ? 1u : 0u);
    payload.u32(producer.history_window_truncated ? 1u : 0u);
    payload.u32(producer.first_color_has_clear ? 1u : 0u);
    payload.u32(producer.first_color_clear_word0);
    payload.u32(producer.first_color_clear_word1);
    payload.u32(producer.first_color_control);
    payload.u32(producer.first_color_control_mode);
    payload.u32(producer.first_target_mask);
    payload.u32(producer.first_color_format);
    payload.u64(producer.history_lower_bound_submit_no);
    payload.u32(static_cast<uint32_t>(producer.provenance));
    return impl_->append(RecordType::Producer, payload, error);
}

bool GpuTimelineWriter::flush(std::string& error) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->file) return true;
    if (std::fflush(impl_->file) == 0) {
        impl_->records_since_flush = 0;
        return true;
    }
    error = std::string("timeline flush failed: ") + std::strerror(errno);
    return false;
}

void GpuTimelineWriter::close() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->file) return;
    std::fflush(impl_->file);
    std::fclose(impl_->file);
    impl_->file = nullptr;
}

bool read_gpu_timeline(const std::string& path, GpuTimelineFile& timeline, std::string& error) {
    timeline = {};
    error.clear();
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        error = "cannot open timeline";
        return false;
    }
    uint8_t file_header[16];
    bool clean_eof = false;
    if (!read_exact(file, file_header, sizeof file_header, clean_eof)) {
        error = "truncated timeline header";
        return false;
    }
    Cursor header{file_header, sizeof file_header};
    uint8_t magic[8];
    uint32_t version = 0, endian = 0;
    if (!header.take(magic, sizeof magic) || std::memcmp(magic, kFileMagic, sizeof magic) != 0 ||
        !header.u32(version) || !header.u32(endian)) {
        error = "invalid timeline header";
        return false;
    }
    if (version < 1 || version > kVersion) {
        error = "unsupported timeline version " + std::to_string(version);
        return false;
    }
    timeline.version = version;
    if (endian != kEndian) {
        error = "timeline endian marker mismatch";
        return false;
    }

    bool have_metadata = false;
    uint64_t expected_sequence = 0;
    for (;;) {
        uint8_t magic_record[4];
        if (!read_exact(file, magic_record, sizeof magic_record, clean_eof)) {
            if (clean_eof) break;
            timeline.truncated_tail = true;
            break;
        }
        if (std::memcmp(magic_record, kRecordMagic, sizeof magic_record) != 0) {
            error = "invalid timeline record magic";
            return false;
        }
        uint8_t record_header[24];
        if (!read_exact(file, record_header, sizeof record_header, clean_eof)) {
            timeline.truncated_tail = true;
            break;
        }
        Cursor rc{record_header, sizeof record_header};
        uint32_t type_raw = 0, payload_size = 0;
        uint64_t sequence = 0, elapsed_ns = 0;
        if (!rc.u32(type_raw) || !rc.u32(payload_size) || !rc.u64(sequence) || !rc.u64(elapsed_ns) ||
            payload_size > kMaxPayloadBytes) {
            error = "invalid timeline record header";
            return false;
        }
        if (sequence != expected_sequence++) {
            error = "non-contiguous timeline record sequence";
            return false;
        }
        std::vector<uint8_t> payload(payload_size);
        uint8_t checksum_bytes[8];
        if (!read_exact(file, payload.data(), payload.size(), clean_eof) ||
            !read_exact(file, checksum_bytes, sizeof checksum_bytes, clean_eof)) {
            timeline.truncated_tail = true;
            break;
        }
        Cursor checksum_cursor{checksum_bytes, sizeof checksum_bytes};
        uint64_t stored_checksum = 0;
        checksum_cursor.u64(stored_checksum);
        Bytes body;
        body.raw(record_header, sizeof record_header);
        body.raw(payload.data(), payload.size());
        if (hash_bytes(body.data.data(), body.data.size()) != stored_checksum) {
            error = "timeline record checksum mismatch at sequence " + std::to_string(sequence);
            return false;
        }

        Cursor p{payload.data(), payload.size()};
        const RecordType type = static_cast<RecordType>(type_raw);
        if (type == RecordType::Metadata) {
            if (have_metadata || sequence != 0 || !p.string(timeline.metadata.revision) ||
                !p.string(timeline.metadata.title_id) || !p.string(timeline.metadata.input_route) || p.left) {
                error = "invalid timeline metadata record";
                return false;
            }
            have_metadata = true;
        } else if (type == RecordType::Submit) {
            GpuTimelineSubmit submit;
            submit.sequence = sequence;
            submit.elapsed_ns = elapsed_ns;
            if (!p.u64(submit.submit_no) || !p.u64(submit.process_command_order) ||
                !p.u64(submit.first_command_order) || !p.u64(submit.last_command_order) ||
                !p.u64(submit.color0_base) || !p.u32(submit.draw_count) ||
                !p.u32(submit.dispatch_count) || !p.u32(submit.color0_width) ||
                !p.u32(submit.color0_height)) {
                error = "invalid timeline submit record";
                return false;
            }
            const bool have_submit_tail = p.left != 0;
            if (version >= 7 && have_submit_tail) {
                uint32_t incomplete = 0;
                if (!p.u32(submit.dma_copy_count) || !p.u32(incomplete) || incomplete > 1) {
                    error = "invalid timeline unsupported-operation metadata";
                    return false;
                }
                submit.capture_incomplete = incomplete != 0;
            }
            if (version >= 5 && have_submit_tail) {
                uint32_t surface_count = 0;
                if (!p.u32(surface_count) || surface_count > 65536) {
                    error = "invalid timeline depth-surface count";
                    return false;
                }
                submit.depth_surfaces.resize(surface_count);
                for (auto& ds : submit.depth_surfaces) {
                    if (!p.u64(ds.depth_read_base) || !p.u64(ds.depth_write_base) ||
                        !p.u64(ds.stencil_read_base) || !p.u64(ds.stencil_write_base) ||
                        !p.u64(ds.htile_data_base) || !p.u32(ds.db_depth_view) ||
                        !p.u32(ds.db_render_override) || !p.u32(ds.db_render_override2) ||
                        !p.u32(ds.db_depth_size_xy) || !p.u32(ds.db_dfsm_control) ||
                        !p.u32(ds.db_depth_info) || !p.u32(ds.db_z_info) ||
                        !p.u32(ds.db_stencil_info) || !p.u32(ds.db_depth_size) ||
                        !p.u32(ds.db_depth_slice) || !p.u32(ds.db_htile_surface) ||
                        !p.u32(ds.db_rmi_l2_cache_control) || !p.u32(ds.target_width) ||
                        !p.u32(ds.target_height) || !p.u32(ds.draw_count) ||
                        !p.u32(ds.depth_test_count) || !p.u32(ds.depth_write_count) ||
                        !p.u32(ds.clear_count) || !p.u32(ds.compare_mask) ||
                        !p.u32(ds.backing_hash_mask) || !p.u64(ds.depth_backing_hash) ||
                        !p.u64(ds.stencil_backing_hash) || !p.u64(ds.htile_backing_hash) ||
                        !p.u32(ds.backing_writer_kind) || !p.u64(ds.backing_writer_sequence) ||
                        !p.u64(ds.backing_writer_addr) || !p.u64(ds.backing_writer_size) ||
                        !p.u64(ds.backing_writer_order) || !p.u64(ds.backing_writer_identity)) {
                        error = "invalid timeline depth-surface record";
                        return false;
                    }
                }
            }
            if (version >= 6 && have_submit_tail) {
                uint32_t span_count = 0, truncated = 0;
                if (!p.u32(span_count) || span_count > kMaxTargetSpans) {
                    error = "invalid timeline target-span count";
                    return false;
                }
                submit.target_spans.resize(span_count);
                for (auto& span : submit.target_spans) {
                    if (!p.u32(span.first_draw) || !p.u32(span.draw_count) ||
                        !p.u32(span.width) || !p.u32(span.height) || !span.draw_count) {
                        error = "invalid timeline target-span record";
                        return false;
                    }
                }
                if (!p.u32(truncated) || truncated > 1) {
                    error = "invalid timeline target-span truncation flag";
                    return false;
                }
                submit.target_spans_truncated = truncated != 0;
                if (!valid_target_spans(submit)) {
                    error = "invalid timeline target-span coverage";
                    return false;
                }
            }
            if (version >= 8 && have_submit_tail) {
                uint32_t dma_count = 0;
                if (!p.u32(dma_count) || dma_count > kMaxDmaCopies ||
                    dma_count != submit.dma_copy_count) {
                    error = "invalid timeline ordered DMA count";
                    return false;
                }
                submit.dma_copies.resize(dma_count);
                for (auto& copy : submit.dma_copies) {
                    if (!p.u64(copy.dst) || !p.u64(copy.src) || !p.u32(copy.bytes) ||
                        !p.u32(copy.sels) || !p.u64(copy.command_order) ||
                        !p.u64(copy.packet_addr) || !copy.dst || !copy.src || !copy.bytes ||
                        copy.dst > std::numeric_limits<uint64_t>::max() - copy.bytes ||
                        copy.src > std::numeric_limits<uint64_t>::max() - copy.bytes) {
                        error = "invalid timeline ordered DMA record";
                        return false;
                    }
                }
            }
            if (version >= 10 && have_submit_tail) {
                uint32_t truncated = 0, retained_count = 0;
                if (!p.u64(submit.dma_data_count) || !p.u32(truncated) || truncated > 1 ||
                    !p.u32(retained_count) || retained_count > kMaxDmaDataRecords ||
                    submit.dma_data_count < retained_count ||
                    (!truncated && submit.dma_data_count != retained_count) ||
                    (truncated && submit.dma_data_count <= retained_count)) {
                    error = "invalid timeline raw DMA_DATA journal metadata";
                    return false;
                }
                submit.dma_data_records_truncated = truncated != 0;
                submit.dma_data_records.resize(retained_count);
                for (auto& record : submit.dma_data_records) {
                    if (!p.u64(record.dst) || !p.u64(record.src) || !p.u32(record.bytes) ||
                        !p.u32(record.sels) || !p.u64(record.command_order) ||
                        !p.u64(record.packet_addr)) {
                        error = "invalid timeline raw DMA_DATA journal record";
                        return false;
                    }
                }
            }
            if (p.left) {
                error = "invalid timeline submit record size";
                return false;
            }
            timeline.submits.push_back(submit);
        } else if (type == RecordType::Present) {
            GpuTimelinePresent present;
            present.sequence = sequence;
            present.elapsed_ns = elapsed_ns;
            uint32_t buffer_index = 0;
            uint64_t flip_arg = 0;
            if (!p.u64(present.present_count) || !p.u64(present.latest_submit_no) ||
                !p.u32(buffer_index) || !p.u64(flip_arg) || !p.u32(present.width) ||
                !p.u32(present.height) || p.left) {
                error = "invalid timeline present record";
                return false;
            }
            present.buffer_index = std::bit_cast<int32_t>(buffer_index);
            present.flip_arg = std::bit_cast<int64_t>(flip_arg);
            timeline.presents.push_back(present);
        } else if (type == RecordType::Detail && version >= 2) {
            GpuTimelineDetail detail;
            detail.sequence = sequence;
            detail.elapsed_ns = elapsed_ns;
            if (!p.u64(detail.submit_no) || !p.string(detail.capture_path) ||
                !p.u32(detail.semantic_draw_count) || !p.u32(detail.semantic_dispatch_count) ||
                !p.u32(detail.realized_draw_count) || !p.u32(detail.realized_dispatch_count) ||
                !p.u32(detail.operation_count) || !p.u32(detail.missing_operation_count) ||
                !p.u32(detail.shader_version_count) || !p.u32(detail.resource_version_count) ||
                !p.u64(detail.resource_bytes) || p.left) {
                error = "invalid timeline detail record";
                return false;
            }
            timeline.details.push_back(std::move(detail));
        } else if (type == RecordType::Producer && version >= 3) {
            GpuTimelineProducer producer;
            producer.sequence = sequence;
            producer.elapsed_ns = elapsed_ns;
            uint32_t resolved = 0, writer_kind = 0, lifetime_truncated = 0;
            uint32_t window_truncated = 0, has_clear = 0;
            if (!p.u64(producer.consumer_submit_no) || !p.u32(producer.consumer_operation) ||
                !p.u32(producer.future_writer_operation) || !p.u64(producer.resource_addr) ||
                !p.u64(producer.resource_size) || !p.u32(producer.resource_width) ||
                !p.u32(producer.resource_height) || !p.u32(resolved) ||
                !p.u64(producer.producer_submit_no) || !p.u64(producer.producer_draw_index) ||
                !p.u64(producer.producer_command_order) || !p.u64(producer.producer_target_addr) ||
                !p.u32(producer.producer_width) || !p.u32(producer.producer_height) ||
                resolved > 1) {
                error = "invalid timeline producer record";
                return false;
            }
            producer.resolved = resolved != 0;
            if (version >= 4) {
                if (!p.u32(writer_kind) || writer_kind > static_cast<uint32_t>(GpuTimelineWriterKind::WriteData) ||
                    !p.u64(producer.history_first_submit_no) ||
                    !p.u64(producer.history_first_draw_index) ||
                    !p.u64(producer.history_first_command_order) ||
                    !p.u64(producer.history_write_count) || !p.u64(producer.history_submit_count) ||
                    !p.u64(producer.history_window_first_submit_no) || !p.u32(lifetime_truncated) ||
                    !p.u32(window_truncated) ||
                    !p.u32(has_clear) || !p.u32(producer.first_color_clear_word0) ||
                    !p.u32(producer.first_color_clear_word1) || !p.u32(producer.first_color_control) ||
                    !p.u32(producer.first_color_control_mode) || !p.u32(producer.first_target_mask) ||
                    !p.u32(producer.first_color_format) || lifetime_truncated > 1 ||
                    window_truncated > 1 || has_clear > 1) {
                    error = "invalid timeline producer lifetime record";
                    return false;
                }
                producer.first_writer_kind = static_cast<GpuTimelineWriterKind>(writer_kind);
                producer.lifetime_truncated = lifetime_truncated != 0;
                producer.history_window_truncated = window_truncated != 0;
                producer.first_color_has_clear = has_clear != 0;
            }
            if (version >= 9) {
                uint32_t provenance = 0;
                if (!p.u64(producer.history_lower_bound_submit_no) || !p.u32(provenance) ||
                    provenance > static_cast<uint32_t>(
                        GpuTimelineProducerProvenance::PhaseHistoryBounded)) {
                    error = "invalid timeline producer provenance record";
                    return false;
                }
                producer.provenance = static_cast<GpuTimelineProducerProvenance>(provenance);
            } else if (producer.resolved) {
                producer.provenance = GpuTimelineProducerProvenance::ProducerHistory;
            }
            if (p.left) { error = "invalid timeline producer record size"; return false; }
            timeline.producers.push_back(std::move(producer));
        } else {
            error = "unknown timeline record type " + std::to_string(type_raw);
            return false;
        }
    }
    if (!have_metadata) {
        error = "timeline has no metadata record";
        return false;
    }
    return true;
}

bool gpu_timeline_submit_matches(const GpuTimelineSubmit& submit,
                                 const GpuTimelineSelector& selector) {
    if (submit.submit_no < selector.min_submit_no ||
        submit.draw_count < selector.min_draws || submit.draw_count > selector.max_draws ||
        submit.dispatch_count < selector.min_dispatches ||
        submit.dispatch_count > selector.max_dispatches)
        return false;
    if (!selector.target_width) return true;
    if (!selector.target_height || submit.target_spans_truncated) return false;
    for (const auto& span : submit.target_spans) {
        if (span.width != selector.target_width || span.height != selector.target_height ||
            !span.draw_count)
            continue;
        const uint64_t first = span.first_draw;
        const uint64_t last = first + span.draw_count - 1;
        if (last >= selector.target_min_draw && first <= selector.target_max_draw)
            return true;
    }
    return false;
}

// PROSPER_GPU_TIMELINE_MRT_SUBMIT=N, or the MRT_{MIN,MAX}_{DRAWS,DISPATCHES} predicates: print the
// complete raw color-target programming for every semantic draw in one selected submit. Timeline
// target spans intentionally retain only MRT0's extent, which is enough for scene selection but
// cannot prove whether a sampled GPU-only surface was produced through MRT1..7. This bounded
// diagnostic reads the draw-time register snapshots and never realizes shaders, copies resources,
// or invokes Vulkan. Semantic predicates select only their first match so a title loop stays bounded.
bool select_timeline_mrt_submit(const GpuState& state, uint64_t submit_no) {
    struct Config {
        uint64_t exact = 0;
        uint64_t after_ms = 0;
        size_t min_draws = 0, max_draws = std::numeric_limits<size_t>::max();
        size_t min_dispatches = 0, max_dispatches = std::numeric_limits<size_t>::max();
        bool semantic = false;
    };
    static const Config config = [] {
        Config out;
        auto read = [&](const char* name, size_t& field) {
            const char* value = std::getenv(name);
            if (!value || !*value) return;
            field = static_cast<size_t>(std::strtoull(value, nullptr, 0));
            out.semantic = true;
        };
        if (const char* value = std::getenv("PROSPER_GPU_TIMELINE_MRT_SUBMIT"); value && *value)
            out.exact = std::strtoull(value, nullptr, 0);
        if (const char* value = std::getenv("PROSPER_GPU_TIMELINE_MRT_AFTER_MS"); value && *value) {
            out.after_ms = std::strtoull(value, nullptr, 0);
            out.semantic = true;
        }
        read("PROSPER_GPU_TIMELINE_MRT_MIN_DRAWS", out.min_draws);
        read("PROSPER_GPU_TIMELINE_MRT_MAX_DRAWS", out.max_draws);
        read("PROSPER_GPU_TIMELINE_MRT_MIN_DISPATCHES", out.min_dispatches);
        read("PROSPER_GPU_TIMELINE_MRT_MAX_DISPATCHES", out.max_dispatches);
        return out;
    }();
    if (config.exact) return submit_no == config.exact;
    static const auto start = std::chrono::steady_clock::now();
    if (config.after_ms && static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start).count()) < config.after_ms)
        return false;
    if (!config.semantic || state.draws.size() < config.min_draws ||
        state.draws.size() > config.max_draws ||
        state.dispatches.size() < config.min_dispatches ||
        state.dispatches.size() > config.max_dispatches)
        return false;
    static std::atomic<uint64_t> selected{0};
    uint64_t expected = 0;
    selected.compare_exchange_strong(expected, submit_no, std::memory_order_relaxed);
    return selected.load(std::memory_order_relaxed) == submit_no;
}

void log_timeline_mrt_draw(const GpuState& draw_state, uint64_t submit_no,
                           size_t draw_index, uint64_t command_order, bool selected) {
    if (!selected) return;
    namespace P = prosper::agc::Pm4;
    auto read = [&](uint32_t reg) {
        const auto found = draw_state.cx.find(reg);
        return found == draw_state.cx.end() ? 0u : found->second;
    };
    const bool has_target_mask = draw_state.cx.count(P::CB_TARGET_MASK) != 0;
    const bool has_shader_mask = draw_state.cx.count(P::CB_SHADER_MASK) != 0;
    const bool has_color_control = draw_state.cx.count(P::CB_COLOR_CONTROL) != 0;
    const uint32_t target_mask = has_target_mask ? read(P::CB_TARGET_MASK) : 0xffffffffu;
    const uint32_t shader_mask = has_shader_mask ? read(P::CB_SHADER_MASK) : 0xffffffffu;
    const uint32_t color_control = read(P::CB_COLOR_CONTROL);
    const uint32_t color_mode = PM4_FIELD(color_control, CB_COLOR_CONTROL, MODE);

    std::fprintf(stderr,
                 "[timeline-mrt] submit=%llu draw=%zu order=%llu target-mask=%08x%s "
                 "shader-mask=%08x%s color-control=%08x%s mode=%u%s",
                 static_cast<unsigned long long>(submit_no), draw_index,
                 static_cast<unsigned long long>(command_order), target_mask,
                 has_target_mask ? "" : "(default)", shader_mask,
                 has_shader_mask ? "" : "(default)", color_control,
                 has_color_control ? "" : "(absent)", color_mode,
                 has_color_control ? "" : "(legacy-normal)");
    for (uint32_t slot = 0; slot < 8; ++slot) {
        constexpr uint32_t kColorRegisterStride = 0xf;
        const uint32_t base_reg = P::CB_COLOR0_BASE + slot * kColorRegisterStride;
        const uint32_t info_reg = P::CB_COLOR0_INFO + slot * kColorRegisterStride;
        const uint32_t attrib2_reg = P::CB_COLOR0_ATTRIB2 + slot;
        const uint32_t base = read(base_reg);
        const uint32_t base_ext = read(P::CB_COLOR0_BASE_EXT + slot);
        const uint32_t info = read(info_reg);
        const auto attrib2 = draw_state.cx.find(attrib2_reg);
        const uint32_t write_mask = (target_mask >> (slot * 4)) & 0xfu;
        const uint32_t export_mask = (shader_mask >> (slot * 4)) & 0xfu;
        // An absent CB_TARGET_MASK defaults to all ones, but that does not bind seven zero-address
        // targets. Report only a programmed surface or shader export, while still showing its mask.
        if (!base && !base_ext && !info && !export_mask) continue;
        const uint64_t address = (static_cast<uint64_t>(base) << 8) |
                                 (static_cast<uint64_t>(base_ext & 0xffu) << 40);
        const uint32_t format = PM4_FIELD(info, CB_COLOR0_INFO, FORMAT);
        std::fprintf(stderr, " c%u=0x%llx/f%u/w%x/e%x", slot,
                     static_cast<unsigned long long>(address), format, write_mask, export_mask);
        if (attrib2 != draw_state.cx.end()) {
            const uint32_t width = PM4_FIELD(attrib2->second, CB_COLOR0_ATTRIB2, MIP0_WIDTH) + 1u;
            const uint32_t height = PM4_FIELD(attrib2->second, CB_COLOR0_ATTRIB2, MIP0_HEIGHT) + 1u;
            std::fprintf(stderr, "/%ux%u", width, height);
        }
    }
    std::fputc('\n', stderr);
}

bool begin_gpu_timeline_submit(uint64_t submit_no) {
    const bool requested = gpu_timeline_requested();
    if (requested) g_active_submit_no.store(submit_no, std::memory_order_release);
    return requested;
}

namespace {
// Renders a log line or an environment value unambiguously. An exact-match failure — or a rejected
// tunable — is very often caused by a byte the operator cannot see: a trailing tab, a stray CR, a
// BOM, a trailing space. Printing raw would reproduce the very invisibility these reports exist to
// remove. Shared by the guest-log miss report (#1684) and the tunable notices (#2565).
std::string escape_log_line(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (const unsigned char ch : text) {
        if (ch == '\\') {
            out += "\\\\";
        } else if (ch >= 0x20 && ch < 0x7f) {
            out.push_back(static_cast<char>(ch));
        } else {
            char buf[5];
            std::snprintf(buf, sizeof(buf), "\\x%02x", ch);
            out += buf;
        }
    }
    return out;
}

// A tunable's value is a number, never prose, so a SPACE inside one is always a typo — and
// `PROSPER_CAPTURE_MAX_SUBMITS=40 ` is one of the two typos this whole change exists for.
// escape_log_line deliberately leaves 0x20 alone (correct for a guest log line, which is mostly
// spaces; wrong here, where the invisible byte IS the bug), so spaces are escaped on top of it.
std::string escape_tunable_value(const std::string& raw) {
    std::string out = escape_log_line(raw);
    std::string escaped;
    escaped.reserve(out.size());
    for (const char ch : out) {
        if (ch == ' ') escaped += "\\x20";
        else escaped.push_back(ch);
    }
    return escaped;
}
}  // namespace

// ---- Capture tunables: strict parse, and never a silent substitution (#2565) -----------------
// Four capture tunables accepted a malformed or out-of-range value and quietly substituted a
// different policy. None printed anything, so the run still completed and still produced *a* result
// — just not the one that was asked for. The fallbacks are unchanged here; only the silence is.
CaptureTunableParse parse_capture_tunable(const char* raw, uint64_t lo, uint64_t hi) {
    CaptureTunableParse out;
    if (!raw || !*raw) return out;   // Unset
    char* end = nullptr;
    errno = 0;
    const unsigned long long parsed = std::strtoull(raw, &end, 0);
    // Every one of these is deliberate. `end == raw` rejects a value with no digits at all; `*end`
    // rejects trailing bytes, which is what makes `40 ` a rejection rather than a 40; `errno`
    // rejects an overflow that strtoull would otherwise saturate to ULLONG_MAX; a leading '-' is
    // rejected explicitly because strtoull silently NEGATES it into a huge positive number, turning
    // `-1` into an accepted 18446744073709551615; and LEADING whitespace is rejected because
    // strtoull skips it, so ` 40` would otherwise be accepted while `40 ` is not — an asymmetry with
    // no defensible meaning in a value that is supposed to be a number and nothing else.
    if (errno || end == raw || !end || *end || *raw == '-' ||
        std::isspace(static_cast<unsigned char>(*raw))) {
        out.status = CaptureTunableStatus::Malformed;
        return out;
    }
    out.value = static_cast<uint64_t>(parsed);
    out.status = out.value < lo   ? CaptureTunableStatus::BelowRange
                 : out.value > hi ? CaptureTunableStatus::AboveRange
                                  : CaptureTunableStatus::Accepted;
    return out;
}

namespace {
// The shared body of a substitution notice. `in_force` is the load-bearing half: a message that only
// says "rejected" still leaves the operator to guess what the run is actually doing.
std::string capture_tunable_notice(const char* name, const char* raw,
                                   const CaptureTunableParse& parse, uint64_t lo, uint64_t hi,
                                   const std::string& in_force) {
    if (parse.status == CaptureTunableStatus::Unset ||
        parse.status == CaptureTunableStatus::Accepted)
        return {};
    std::string out = "[grab] ";
    out += name;
    out += "=\"" + escape_tunable_value(raw ? raw : "") + "\" ";
    out += parse.status == CaptureTunableStatus::Malformed
               ? "is not a whole number (the entire value must be one, with no trailing bytes — "
                 "not even a space)"
               : "is outside " + std::to_string(lo) + ".." + std::to_string(hi);
    out += "; " + in_force + "\n";
    return out;
}
}  // namespace

std::string format_capture_bundle_max_mb_notice(const char* raw) {
    const CaptureTunableParse parse =
        parse_capture_tunable(raw, kInteractiveBundleMinMb, kInteractiveBundleMaxMb);
    // 0 is this variable's existing sentinel for "keep the built-in default" — every call site has
    // always encoded it that way, and prosper-app's own parse says so in a comment. Honouring it is
    // not a substitution, so it draws no notice.
    if (parse.status == CaptureTunableStatus::BelowRange && parse.value == 0) return {};
    std::string in_force;
    switch (parse.status) {
        case CaptureTunableStatus::BelowRange:
            in_force = "the budget is raised to the " + std::to_string(kInteractiveBundleMinMb) +
                       " MiB minimum";
            break;
        case CaptureTunableStatus::AboveRange:
            in_force = "the budget is capped at the " + std::to_string(kInteractiveBundleMaxMb) +
                       " MiB maximum";
            break;
        default:
            in_force = "the built-in default of " + std::to_string(kInteractiveBundleDefaultMb) +
                       " MiB is in force, so a raise asked for here was DISCARDED and a capture "
                       "that aborted on the budget will abort again";
            break;
    }
    return capture_tunable_notice("PROSPER_CAPTURE_BUNDLE_MAX_MB", raw, parse,
                                  kInteractiveBundleMinMb, kInteractiveBundleMaxMb, in_force);
}

std::string format_capture_frames_notice(const char* raw) {
    const CaptureTunableParse parse =
        parse_capture_tunable(raw, kCaptureFramesMin, kCaptureFramesMax);
    std::string in_force;
    switch (parse.status) {
        case CaptureTunableStatus::BelowRange:
            in_force = "the window is " + std::to_string(kCaptureFramesMin) + " present";
            break;
        case CaptureTunableStatus::AboveRange:
            in_force = "the window is clamped to " + std::to_string(kCaptureFramesMax) +
                       " presents";
            break;
        default:
            in_force = "the window is the default " + std::to_string(kCaptureFramesDefault) +
                       " present — which is the very width the 'window had no submits' message "
                       "tells you to widen, so a mistyped remedy reproduces the original failure "
                       "exactly";
            break;
    }
    return capture_tunable_notice("PROSPER_CAPTURE_FRAMES", raw, parse, kCaptureFramesMin,
                                  kCaptureFramesMax, in_force);
}

std::string format_capture_max_submits_refusal(const char* raw) {
    // 1 is the minimum: a cap of zero submits captures nothing, and "uncapped" is expressible only
    // by leaving the variable unset. Accepting `=0` as "uncapped" would preserve exactly the
    // ambiguity this refusal exists to remove.
    const CaptureTunableParse parse = parse_capture_tunable(raw, 1, UINT64_MAX);
    if (parse.status == CaptureTunableStatus::Unset ||
        parse.status == CaptureTunableStatus::Accepted)
        return {};
    std::string out = "[grab] PROSPER_CAPTURE_MAX_SUBMITS=\"" + escape_tunable_value(raw ? raw : "") +
                      "\" is not a submit count; REFUSING TO RUN.\n";
    out += "[grab]   This variable does not fall back to a default: its fallback is UNCAPPED, which "
           "is the opposite of what a cap is for.\n";
    out += "[grab]   The cap exists because one flip burst appended 3.3 GB in a single window and "
           "blew even the " + std::to_string(kInteractiveBundleMaxMb) +
           " MiB maximum, so proceeding with a typo would remove the only content bound on exactly "
           "the run that needs it.\n";
    out += "[grab]   Give a whole number of submits (1 or more), or unset the variable for an "
           "uncapped capture. The entire value must be a number — `40 ` with a trailing space and "
           "`4O` with a letter O are both rejected here.\n";
    return out;
}

namespace {
// Reported at most once per process. The environment does not change during a run, so a second
// notice would only be noise in a log the first one is competing for attention in.
// Atomic rather than a plain bool: the three gate constructors that resolve the budget are built
// lazily and can be reached from the guest-log, present and render threads.
void report_tunable_once(std::atomic<bool>& reported, const std::string& text) {
    if (text.empty() || reported.exchange(true, std::memory_order_acq_rel)) return;
    std::fputs(text.c_str(), stderr);
}
}  // namespace

uint32_t resolve_capture_bundle_max_mb() {
    const char* raw = std::getenv("PROSPER_CAPTURE_BUNDLE_MAX_MB");
    static std::atomic<bool> reported{false};
    report_tunable_once(reported, format_capture_bundle_max_mb_notice(raw));
    const CaptureTunableParse parse =
        parse_capture_tunable(raw, kInteractiveBundleMinMb, kInteractiveBundleMaxMb);
    switch (parse.status) {
        // 0 has always meant "keep the built-in default" at every call site, and a malformed value
        // has always landed there. That fallback is deliberately unchanged: the defect was silence.
        case CaptureTunableStatus::Unset:
        case CaptureTunableStatus::Malformed: return 0;
        // 0 keeps the built-in default, exactly as it always has; anything else under the minimum is
        // raised to it, exactly as request_interactive_capture_bundle's clamp always has.
        case CaptureTunableStatus::BelowRange:
            return parse.value ? kInteractiveBundleMinMb : 0;
        case CaptureTunableStatus::AboveRange: return kInteractiveBundleMaxMb;
        case CaptureTunableStatus::Accepted: return static_cast<uint32_t>(parse.value);
    }
    return 0;
}

uint32_t resolve_capture_frames() {
    const char* raw = std::getenv("PROSPER_CAPTURE_FRAMES");
    static std::atomic<bool> reported{false};
    report_tunable_once(reported, format_capture_frames_notice(raw));
    const CaptureTunableParse parse =
        parse_capture_tunable(raw, kCaptureFramesMin, kCaptureFramesMax);
    switch (parse.status) {
        case CaptureTunableStatus::Unset:
        case CaptureTunableStatus::Malformed: return kCaptureFramesDefault;
        case CaptureTunableStatus::BelowRange: return kCaptureFramesMin;
        case CaptureTunableStatus::AboveRange: return kCaptureFramesMax;
        case CaptureTunableStatus::Accepted: return static_cast<uint32_t>(parse.value);
    }
    return kCaptureFramesDefault;
}

uint64_t capture_max_submits() {
    // Resolved once, and the resolution can END THE PROCESS. This is the one tunable that refuses
    // rather than substituting, and it refuses at LOAD (the initializer below calls this), so the
    // operator learns before the route runs rather than after a multi-gigabyte capture is underway.
    static const uint64_t value = [] {
        const char* raw = std::getenv("PROSPER_CAPTURE_MAX_SUBMITS");
        const std::string refusal = format_capture_max_submits_refusal(raw);
        if (!refusal.empty()) {
            std::fputs(refusal.c_str(), stderr);
            std::fflush(nullptr);
            std::exit(3);
        }
        const CaptureTunableParse parse = parse_capture_tunable(raw, 1, UINT64_MAX);
        return parse.status == CaptureTunableStatus::Accepted ? parse.value : uint64_t{0};
    }();
    return value;
}

// ---- Interactive frame-bundle capture (prosper-app F9) ---------------------------------------------
// Capture ONE complete displayed frame — every submit between two presents — on demand, so the produced
// .prgbundle replays faithfully (the producer submits re-run and regenerate renderer-owned RTTs a single
// .prgcap leaves black). State machine: F9 arms `armed_path`; the NEXT present promotes it to a fresh
// capturing frame; each submit appends; the following present queues owned writing and disarms. The hot
// per-submit/per-present hooks are guarded by g_interactive_frame_active (one atomic load) so normal
// play pays nothing until F9 is pressed.
namespace {
std::atomic<bool> g_interactive_frame_active{false}; // armed OR collecting guest state
struct InteractiveFrameBundle {
    struct WriteJob {
        GpuCaptureBundle bundle;
        InteractiveGrabOutcome outcome;
        std::function<void()> hook;
    };
    std::mutex mx;
    std::mutex shutdown_mx;
    std::condition_variable wake;
    std::thread writer;
    std::optional<WriteJob> job;
    std::function<void()> writer_hook;
    bool writing = false;
    bool stopping = false;
    ~InteractiveFrameBundle() { shutdown(); }
    void run_writer();
    void shutdown();
    std::string armed_path;      // set by F9; the next present begins the window
    uint32_t arm_delay_presents = 0; // optional complete presents to skip before that boundary
    std::string current_path;    // path for the window currently being captured
    bool capturing = false;
    bool failed = false;
    uint64_t max_unique_bytes = static_cast<uint64_t>(kInteractiveBundleDefaultMb) << 20;
    // Why the CURRENT grab aborted, recorded as it happens. Distinct from the published outcome
    // below: sharing one field let a completed grab's {ok, path} be collected next to a LATER grab's
    // error string, because this one is written while that one is still awaiting collection.
    std::string pending_failure_error;
    // The CURRENT grab reached its closing guest flip, but nothing proves that it holds the commands
    // which made its screenshot. It is written all the same, with the reason in producer_note.
    bool producer_unproven = false;
    // End the capture. A frame that never reached its closing flip lost its later submits, and one
    // that had none at that flip holds only a part of the next frame: both are discarded. Any other
    // closed frame is kept as unproven. The text goes to the log and to the outcome.
    void close_without_producer(std::string why) {
        failed = true;
        producer_unproven = producer_target_flip != 0 && producer_target_submits != 0;
        pending_failure_error = std::move(why);
        if (producer_target_flip && !producer_target_submits)
            pending_failure_error += "; it recorded no submit before its closing flip";
    }
    // Outcome of the last completed grab, awaiting collection by the frontend (#1587).
    bool outcome_pending = false;
    InteractiveGrabOutcome outcome;
    uint32_t frames_wanted = 1;  // one frame suffices: the capture seeds the sampled renderer-owned RTTs
                                 // with their live pixels (#1291), so a deferred/temporal-AA frame replays
                                 // faithfully from a single submit — no need to re-run producers across a
                                 // multi-frame window. Raise PROSPER_CAPTURE_FRAMES only to grab an
                                 // animation over several frames; each extra frame is a full heavy capture.
    uint32_t frames_seen = 0;    // presents observed while capturing
    InteractiveGrabClosure closure = InteractiveGrabClosure::GuestPresent;
    InteractiveGrabProducerLimits producer_limits{};
    uint64_t producer_target_flip = 0; // first one-frame closing flip, before host confirmation
    uint64_t producer_target_submits = 0;
    uint32_t producer_extra_presents = 0;
    std::chrono::steady_clock::time_point producer_wait_started{};
    bool producer_cpu_fallback = false;
    uint64_t window_open_present = 0;
    std::vector<uint64_t> frame_end_presents;
    uint64_t window_open_source_flip = 0;
    std::vector<uint64_t> frame_end_source_flips;
    std::vector<uint64_t> frame_end_submit_counts;
    std::string closed_path;       // last window's owned request, never inferred from a global count
    uint64_t closed_source_flip = 0; // published before its asynchronous writer begins
    uint64_t submits = 0;
    GpuCaptureBundle bundle;
};
InteractiveFrameBundle& interactive_frame_bundle() { static InteractiveFrameBundle b; return b; }
// Latched, never cleared. `g_interactive_frame_active` goes back to false when a window closes, so
// it cannot answer "did anything ever arm?" — which is exactly the question the exit report needs in
// order to say that PROSPER_CAPTURE_BUNDLE was set and nothing ever used it (#2565).
std::atomic<bool> g_interactive_capture_ever_armed{false};

// Append one capture to `bundle` with content dedup, rolling back if it would exceed the byte budget.
bool append_capture_to_frame_bundle(GpuCaptureBundle& bundle, const GpuCaptureFile& capture,
                                    uint64_t max_unique_bytes, std::string& error) {
    const size_t chunks = bundle.chunks.size(), hashes = bundle.chunk_hashes.size(),
                 resources = bundle.resources.size(), submits = bundle.submits.size();
    const uint64_t logical = bundle.logical_bytes;
    if (!append_gpu_capture_bundle(bundle, capture, error)) return false;
    const uint64_t attempted_unique_bytes = gpu_capture_bundle_unique_bytes(bundle);
    if (attempted_unique_bytes <= max_unique_bytes) return true;
    bundle.chunks.resize(chunks); bundle.chunk_hashes.resize(hashes);
    bundle.resources.resize(resources); bundle.submits.resize(submits);
    bundle.logical_bytes = logical;
    bundle.chunk_indices_by_hash.clear(); bundle.resource_indices_by_hash.clear();
    error = "frame bundle unique bytes " + std::to_string(attempted_unique_bytes) +
            " exceeded limit " + std::to_string(max_unique_bytes);
    return false;
}
}  // namespace

InteractiveGrabRequest request_interactive_capture_bundle(const std::string& path, uint32_t max_mb,
                                                          uint32_t delay_presents,
                                                          InteractiveGrabClosure closure,
                                                          InteractiveGrabProducerLimits limits) {
    InteractiveFrameBundle& b = interactive_frame_bundle();
    std::lock_guard<std::mutex> lk(b.mx);
    if (b.stopping) return {false, {}, "capture writer is shutting down"};
    if (b.capturing || b.writing || b.outcome_pending)
        return {false, {}, "previous capture is collecting, writing, or awaiting its result"};
    if (path.empty()) return {false, {}, "capture path is empty"};
    if (!limits.wait_ms || !limits.extra_submits || !limits.extra_presents)
        return {false, {}, "producer closure limits must all be positive"};
    // Start before admitting any guest collection. Failure leaves the previous unstarted arm intact.
    if (!b.writer.joinable()) {
        try { b.writer = std::thread([&b] { b.run_writer(); }); }
        catch (const std::exception& error) { return {false, {}, error.what()}; }
    }
    std::string replaced = std::move(b.armed_path);
    b.armed_path = path;
    b.closed_path.clear();
    b.closed_source_flip = 0;
    b.arm_delay_presents = delay_presents;
    b.producer_target_flip = 0;
    b.producer_target_submits = 0;
    b.producer_extra_presents = 0;
    b.producer_wait_started = {};
    b.producer_cpu_fallback = false;
    b.producer_limits = limits;
    if (max_mb)
        b.max_unique_bytes = static_cast<uint64_t>(std::clamp<uint32_t>(
                                 max_mb, kInteractiveBundleMinMb, kInteractiveBundleMaxMb)) << 20;
    b.frames_wanted = std::getenv("PROSPER_CAPTURE_FRAMES") ? resolve_capture_frames() : 1;
    b.closure = closure == InteractiveGrabClosure::PresentedGpuProducer && b.frames_wanted == 1
        ? closure : InteractiveGrabClosure::GuestPresent;
    g_interactive_frame_active.store(true, std::memory_order_release);
    g_interactive_capture_ever_armed.store(true, std::memory_order_release);
    return {true, std::move(replaced), {}};
}

void InteractiveFrameBundle::run_writer() {
    for (;;) {
        WriteJob work;
        {
            std::unique_lock lock(mx);
            wake.wait(lock, [&] { return job.has_value() || stopping; });
            if (!job) return;
            work = std::move(*job);
            job.reset();
        }
        const auto start = std::chrono::steady_clock::now();
        const size_t submits = work.bundle.submits.size();
        try {
            if (work.hook) work.hook();
            if (work.outcome.error.empty())
                work.outcome.ok = write_gpu_capture_bundle(
                    work.outcome.bundle_path, work.bundle, work.outcome.error);
        } catch (const std::exception& error) {
            work.outcome.ok = false;
            work.outcome.error = error.what();
        } catch (...) {
            work.outcome.ok = false;
            work.outcome.error = "unexpected capture writer exception";
        }
        // Free the potentially gigabyte-sized payload here, before opening admission again.
        work.bundle = {};
        if (work.outcome.ok)
            std::fprintf(stderr, "[grab] frame-bundle written (%zu submits) -> %s\n",
                         submits, work.outcome.bundle_path.c_str());
        else
            std::fprintf(stderr, "[grab] frame-bundle write failed: %s\n",
                         work.outcome.error.c_str());
        // Microseconds as an INTEGER, deliberately. A "%.3f" here deadlocked the process at
        // exit on Windows: MinGW's float formatting lazily registers an atexit handler the first
        // time __gdtoa allocates, which takes the CRT's onexit-table critical section -- and the
        // thread joining this one holds exactly that lock while walking the same table from a
        // static destructor. Integer conversion never reaches __gdtoa (#3470).
        std::fprintf(stderr, "[grab] frame-bundle owned writer finished in %lld us\n",
                     (long long)std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::steady_clock::now() - start).count());
        {
            std::lock_guard lock(mx);
            outcome = std::move(work.outcome);
            outcome_pending = true;
            writing = false;
        }
    }
}

void InteractiveFrameBundle::shutdown() {
    // Serializes joiners without holding the state mutex while the writer publishes its result.
    std::lock_guard shutdown_lock(shutdown_mx);
    GpuCaptureBundle abandoned;                // released after `mx` is dropped; see below
    {
        std::lock_guard lock(mx);
        stopping = true;
        // A cancelled window is reported HERE rather than handed to the writer as a job. Nothing
        // is written for it -- the error is preset, so write_gpu_capture_bundle was never reached
        // -- so the only thing the writer did with it was log and publish, and doing that on the
        // writer while this thread waits inside a static destructor is half of the exit deadlock
        // in #3470. Reporting it inline leaves the writer with nothing to do but return.
        if (capturing || !armed_path.empty()) {
            // Detached under the lock, released outside it. This can be gigabytes, and on the
            // destructor path the thread running it is inside the CRT's exit lock -- the old code
            // freed the payload on the WRITER, outside `mx`, and that property is worth keeping.
            abandoned = std::move(bundle);
            bundle = {};
            InteractiveGrabOutcome cancelled;
            cancelled.bundle_path = capturing ? current_path : armed_path;
            cancelled.max_unique_bytes = max_unique_bytes;
            cancelled.error = "capture window cancelled at shutdown";
            std::fprintf(stderr, "[grab] frame-bundle write failed: %s\n", cancelled.error.c_str());
            outcome = std::move(cancelled);
            outcome_pending = true;
            // `writing` is deliberately NOT touched. This block is reachable only with it already
            // false -- a request is refused while writing (see request_interactive_capture_bundle),
            // and the present handler sets it only while clearing `capturing` and `armed_path`, so
            // a genuinely mid-write window takes neither branch and is joined below exactly as
            // before. Clearing it here would be dead on every real path and would release the busy
            // flag mid-write on any path that ever reached it, letting a new capture race the
            // outcome slot.
            capturing = false;
            armed_path.clear(); current_path.clear();
        }
        g_interactive_frame_active.store(false, std::memory_order_release);
        wake.notify_one();
    }
    abandoned = {};                            // outside `mx`, before the join
    if (writer.joinable()) writer.join();
}

void shutdown_interactive_capture_bundle() { interactive_frame_bundle().shutdown(); }
bool set_interactive_bundle_writer_hook_for_test(std::function<void()> hook) {
    auto& b = interactive_frame_bundle();
    std::lock_guard lock(b.mx);
    if (b.capturing || b.writing || !b.armed_path.empty() || b.stopping) return false;
    b.writer_hook = std::move(hook);
    return true;
}
bool interactive_capture_bundle_active() {
    return g_interactive_frame_active.load(std::memory_order_acquire);
}

namespace {
constexpr const char* kAutomaticCaptureBundleGates[] = {
    "PROSPER_CAPTURE_BUNDLE_AT_PRESENT",
    "PROSPER_CAPTURE_BUNDLE_AFTER_GUEST_LOG",
    "PROSPER_CAPTURE_BUNDLE_TRIGGER_FILE",
};

// Every automatic whole-frame capture gate is armed by an environment variable and fires at most
// once. Until #1684 a gate that never fired said NOTHING: the run completed, exited 0, and simply
// wrote no bundle — an outcome indistinguishable from a run that was never configured, and the only
// way to tell them apart was to notice the absence of a file. These flags live at namespace scope
// rather than inside the gate states because the exit report must stay readable after every static
// destructor has run, and because two of the three states are built lazily on the first present and
// so do not exist at all in a run that never presents.
enum AutomaticCaptureGateIndex : size_t {
    kGateAtPresent = 0,
    kGateGuestLog = 1,
    kGateTriggerFile = 2,
    kGateCount = 3,
};
static_assert(sizeof(kAutomaticCaptureBundleGates) / sizeof(kAutomaticCaptureBundleGates[0]) ==
                  kGateCount,
              "gate indices must line up with kAutomaticCaptureBundleGates");
std::atomic<bool> g_automatic_capture_gate_fired[kGateCount] = {};

// Latched per flip so a gate that never fired can state what the run actually reached, instead of
// only repeating what was asked for. Two relaxed atomics against a whole present.
std::atomic<uint64_t> g_presents_observed{0};
std::atomic<uint64_t> g_last_present_count{0};

// Longest shared prefix, in bytes. Used to pick the observed line closest to an unmatched marker.
size_t common_prefix_bytes(const std::string& a, const std::string& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

bool automatic_capture_bundle_gate_conflicts(const char* selected_gate) {
    uint32_t configured = 0;
    for (const char* gate : kAutomaticCaptureBundleGates) {
        const char* value = std::getenv(gate);
        if (value && *value) ++configured;
    }
    if (configured <= 1) return false;

    std::fprintf(stderr,
                 "[grab] %s disabled: automatic whole-frame capture gates are mutually "
                 "exclusive; configured gates:",
                 selected_gate);
    for (const char* gate : kAutomaticCaptureBundleGates) {
        const char* value = std::getenv(gate);
        if (value && *value) std::fprintf(stderr, " %s", gate);
    }
    std::fputc('\n', stderr);
    return true;
}

struct GuestLogCaptureBundleState {
    bool enabled = false;
    std::string marker;
    std::string path;
    uint32_t max_mb = 0;
    std::atomic<bool> fired{false};
    std::mutex mx;
    std::string line;
    uint32_t line_sources = 0;
    bool discard_line = false;
    bool suppress_lf_after_cr = false;
    // Miss bookkeeping (#1684). Only ever read when the marker never matched, and only written on a
    // completed line while the gate is armed, so it costs one prefix compare per guest log line and
    // nothing at all in a run with no marker configured.
    uint64_t lines_observed = 0;
    uint64_t lines_discarded = 0;
    std::string closest_line;
    size_t closest_prefix_bytes = 0;
    bool has_closest = false;
    bool marker_too_long = false;

    GuestLogCaptureBundleState() {
        const char* marker_env = std::getenv("PROSPER_CAPTURE_BUNDLE_AFTER_GUEST_LOG");
        if (!marker_env || !*marker_env) return;
        if (automatic_capture_bundle_gate_conflicts(
                "PROSPER_CAPTURE_BUNDLE_AFTER_GUEST_LOG"))
            return;
        const char* path_env = std::getenv("PROSPER_CAPTURE_BUNDLE");
        if (!path_env || !*path_env) {
            std::fprintf(stderr,
                         "[grab] PROSPER_CAPTURE_BUNDLE_AFTER_GUEST_LOG requires "
                         "PROSPER_CAPTURE_BUNDLE\n");
            return;
        }
        marker = marker_env;
        path = path_env;
        if (marker.size() > kGuestLogCaptureMaxLineBytes) {
            marker_too_long = true;
            std::fprintf(stderr,
                         "[grab] PROSPER_CAPTURE_BUNDLE_AFTER_GUEST_LOG exceeds the %zu-byte "
                         "line limit\n",
                         kGuestLogCaptureMaxLineBytes);
            return;
        }
        max_mb = resolve_capture_bundle_max_mb();
        line.reserve(std::min<size_t>(marker.size() + 16, kGuestLogCaptureMaxLineBytes));
        enabled = true;
    }
};

GuestLogCaptureBundleState& guest_log_capture_bundle_state() {
    // Deliberately never destroyed. The exit report is registered with std::atexit at load time,
    // and atexit handlers share one LIFO list with static destructors — so a handler registered
    // FIRST runs LAST, after this object's destructor would have ended its lifetime. Leaking a
    // singleton reachable from a static pointer keeps the report legal instead of merely lucky.
    static GuestLogCaptureBundleState* state = new GuestLogCaptureBundleState();
    return *state;
}
} // namespace

bool guest_log_capture_bundle_enabled() {
    const GuestLogCaptureBundleState& state = guest_log_capture_bundle_state();
    return state.enabled && !state.fired.load(std::memory_order_acquire);
}

void observe_guest_log_for_capture(const char* bytes, size_t size,
                                   GuestLogCaptureSource source) {
    GuestLogCaptureBundleState& state = guest_log_capture_bundle_state();
    if (!state.enabled || !bytes || !size || state.fired.load(std::memory_order_acquire)) return;

    bool matched = false;
    uint32_t matched_sources = 0;
    {
        std::lock_guard<std::mutex> lock(state.mx);
        if (state.fired.load(std::memory_order_relaxed)) return;
        auto complete_line = [&] {
            ++state.lines_observed;
            if (state.discard_line) {
                ++state.lines_discarded;
            } else if (state.line == state.marker) {
                state.fired.store(true, std::memory_order_release);
                matched = true;
                matched_sources = state.line_sources;
            } else {
                // Remember the near-miss (#1684). The longest shared prefix is what separates "the
                // marker is wrong" — a line the report can print verbatim for the operator to copy —
                // from "the guest log never reached this code path", where nothing shares anything.
                // Ties keep the FIRST such line, so the answer is deterministic and does not churn.
                const size_t shared = common_prefix_bytes(state.line, state.marker);
                if (!state.has_closest || shared > state.closest_prefix_bytes) {
                    state.closest_line = state.line;
                    state.closest_prefix_bytes = shared;
                    state.has_closest = true;
                }
            }
            state.line.clear();
            state.line_sources = 0;
            state.discard_line = false;
        };
        for (size_t i = 0; i < size && !matched; ++i) {
            const char ch = bytes[i];
            if (state.suppress_lf_after_cr) {
                state.suppress_lf_after_cr = false;
                if (ch == '\n') continue;
            }
            state.line_sources |= uint32_t{1} << static_cast<uint32_t>(source);
            if (ch == '\r') {
                complete_line();
                state.suppress_lf_after_cr = true;
            } else if (ch == '\n') {
                complete_line();
            } else if (!state.discard_line) {
                if (state.line.size() < kGuestLogCaptureMaxLineBytes) {
                    state.line.push_back(ch);
                } else {
                    state.line.clear();
                    state.discard_line = true;
                }
            }
        }
    }
    if (!matched) return;
    g_automatic_capture_gate_fired[kGateGuestLog].store(true, std::memory_order_release);

    // The marker is a phase gate, not a frame oracle. Skip exactly one completed present so the
    // transition boundary cannot be mistaken for the scene it announced, then use the established
    // F9 whole-frame path to retain every submit and persistent RTT/DS boundary seed.
    const auto request = request_interactive_capture_bundle(state.path, state.max_mb, 1);
    if (!request.accepted) {
        std::fprintf(stderr, "[grab] guest-log capture rejected: %s\n", request.error.c_str());
        return;
    }
    const auto& replaced = request.replaced_path;
    std::string source_names;
    constexpr const char* names[] = {
        "unknown", "printf", "puts", "putchar", "fputs", "fwrite", "write",
    };
    for (uint32_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        if (!(matched_sources & (uint32_t{1} << i))) continue;
        if (!source_names.empty()) source_names += ',';
        source_names += names[i];
    }
    std::fprintf(stderr,
                 "[grab] exact guest-log line matched via %s; whole-frame capture armed after "
                 "one completed present; target path %s\n",
                 source_names.empty() ? "unknown" : source_names.c_str(), state.path.c_str());
    // This arm may have replaced an interactive one that had not started. That capture never runs and
    // never reports; whoever reserved its name is the only one who can clean it up, but it must at
    // least not vanish silently.
    if (!replaced.empty())
        std::fprintf(stderr,
                     "[grab] this arm replaced an armed capture that had not started; it will never "
                     "report: %s\n", replaced.c_str());
}

void observe_guest_log_capture_gap() {
    GuestLogCaptureBundleState& state = guest_log_capture_bundle_state();
    if (!state.enabled || state.fired.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(state.mx);
    if (state.fired.load(std::memory_order_relaxed)) return;
    state.line.clear();
    state.line_sources = 0;
    state.discard_line = true;
    state.suppress_lf_after_cr = false;
}

std::string format_guest_log_capture_miss(const GuestLogCaptureMiss& miss) {
    std::string out =
        "[grab] PROSPER_CAPTURE_BUNDLE_AFTER_GUEST_LOG never matched; NO BUNDLE WAS WRITTEN.\n"
        "[grab]   The gate requires the COMPLETE guest-stdout line to EQUAL the marker; it is not "
        "a substring match.\n";
    out += "[grab]   marker: \"" + escape_log_line(miss.marker) + "\" (" +
           std::to_string(miss.marker.size()) + " bytes)\n";
    if (miss.marker_too_long) {
        out += "[grab]   the marker exceeds the " + std::to_string(kGuestLogCaptureMaxLineBytes) +
               "-byte line limit, so the gate was never enabled and could never have matched.\n";
        return out;
    }
    out += "[grab]   observed " + std::to_string(miss.lines_observed) +
           " completed guest-stdout line(s), of which " + std::to_string(miss.lines_discarded) +
           " were discarded (over the " + std::to_string(kGuestLogCaptureMaxLineBytes) +
           "-byte limit, or truncated by a stdout gap).\n";
    if (miss.lines_observed == 0) {
        out += "[grab]   no completed line reached the observer at all, so the marker was never "
               "compared against anything: the route did not reach guest stdout output. That is a "
               "different fault from a wrong marker.\n";
        return out;
    }
    if (miss.lines_observed == miss.lines_discarded) {
        out += "[grab]   every observed line was discarded, so no comparison was ever made.\n";
        return out;
    }
    out += "[grab]   closest observed line: \"" + escape_log_line(miss.closest_line) + "\" (" +
           std::to_string(miss.closest_line.size()) + " bytes, sharing the first " +
           std::to_string(miss.closest_prefix_bytes) + " byte(s) with the marker)\n";
    if (miss.closest_prefix_bytes == miss.marker.size() &&
        miss.closest_line.size() > miss.marker.size()) {
        out += "[grab]   that line BEGINS with the marker and continues past it: the marker is a "
               "PREFIX of the real line. Re-run with the closest line above as the marker, "
               "verbatim.\n";
    } else if (miss.closest_prefix_bytes == 0) {
        out += "[grab]   nothing observed shares even one leading byte with the marker.\n";
    }
    return out;
}

bool guest_log_capture_miss_snapshot(GuestLogCaptureMiss& out) {
    GuestLogCaptureBundleState& state = guest_log_capture_bundle_state();
    // An empty marker means the gate was rejected before the marker was ever parsed (no
    // PROSPER_CAPTURE_BUNDLE, or a gate conflict). Both already printed their own reason, and
    // report_unfired_automatic_capture_gates() handles them ahead of this call.
    if (state.marker.empty()) return false;
    if (state.fired.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::mutex> lock(state.mx);
    out.marker = state.marker;
    out.lines_observed = state.lines_observed;
    out.lines_discarded = state.lines_discarded;
    out.closest_line = state.closest_line;
    out.closest_prefix_bytes = state.closest_prefix_bytes;
    out.marker_too_long = state.marker_too_long;
    return true;
}

void report_unfired_automatic_capture_gates() {
    size_t configured = 0, only = 0;
    const char* only_value = nullptr;
    for (size_t i = 0; i < kGateCount; ++i) {
        const char* value = std::getenv(kAutomaticCaptureBundleGates[i]);
        if (value && *value) {
            ++configured;
            only = i;
            only_value = value;
        }
    }
    if (!configured) {
        // PROSPER_CAPTURE_BUNDLE alone is a COMPLETE no-op (#2565): it is only ever read as the
        // destination of one of the three gates above, and F9 derives its own path from
        // PROSPER_CAPTURE_DIR. "I set the capture path, why is there no bundle?" is a plausible
        // first attempt, and until now it produced no message anywhere. Say nothing when something
        // did arm — an interactive or scheduled grab that used the path is not a misconfiguration.
        const char* only_path = std::getenv("PROSPER_CAPTURE_BUNDLE");
        if (only_path && *only_path &&
            !g_interactive_capture_ever_armed.load(std::memory_order_acquire))
            std::fprintf(stderr,
                         "[grab] PROSPER_CAPTURE_BUNDLE=\"%s\" was set but nothing ever armed a "
                         "capture, and NO BUNDLE WAS WRITTEN. On its own this variable only names a "
                         "DESTINATION; it arms nothing. Add one gate: "
                         "PROSPER_CAPTURE_BUNDLE_AT_PRESENT=N, "
                         "PROSPER_CAPTURE_BUNDLE_AFTER_GUEST_LOG=<exact guest line>, or "
                         "PROSPER_CAPTURE_BUNDLE_TRIGGER_FILE=<path>; or press F9 in prosper-app "
                         "(or schedule it with PROSPER_GRAB_BUNDLE_AT_FRAME / "
                         "PROSPER_GRAB_BUNDLE_AFTER_MS), which name their output through "
                         "PROSPER_CAPTURE_DIR rather than through this variable\n",
                         only_path);
        return;   // nothing else was asked for; silence is the correct answer
    }

    // Reported here as well as at arm time, because a configuration rejected at startup is easy to
    // miss in a route's log and its only other symptom is the same missing file.
    const char* bundle = std::getenv("PROSPER_CAPTURE_BUNDLE");
    if (!bundle || !*bundle) {
        std::fprintf(stderr,
                     "[grab] an automatic whole-frame capture gate was configured without "
                     "PROSPER_CAPTURE_BUNDLE; nothing was ever armed and no bundle was written\n");
        return;
    }
    if (configured > 1) {
        std::fprintf(stderr,
                     "[grab] automatic whole-frame capture gates are mutually exclusive; more than "
                     "one was configured, so none was armed and no bundle was written\n");
        return;
    }
    if (g_automatic_capture_gate_fired[only].load(std::memory_order_acquire)) return;

    const unsigned long long presents = g_presents_observed.load(std::memory_order_relaxed);
    const unsigned long long last_present = g_last_present_count.load(std::memory_order_relaxed);
    switch (only) {
        case kGateGuestLog: {
            GuestLogCaptureMiss miss;
            if (guest_log_capture_miss_snapshot(miss))
                std::fputs(format_guest_log_capture_miss(miss).c_str(), stderr);
            break;
        }
        case kGateAtPresent: {
            char* end = nullptr;
            errno = 0;
            const unsigned long long wanted = std::strtoull(only_value, &end, 0);
            const bool parsed = !errno && end != only_value && end && !*end;
            if (!parsed) {
                std::fprintf(stderr,
                             "[grab] PROSPER_CAPTURE_BUNDLE_AT_PRESENT=\"%s\" is not a number, so "
                             "the gate was never armed and no bundle was written\n",
                             only_value);
                break;
            }
            if (!presents)
                std::fprintf(stderr,
                             "[grab] PROSPER_CAPTURE_BUNDLE_AT_PRESENT=%llu never fired; NO BUNDLE "
                             "WAS WRITTEN. The run never presented at all, so no present ordinal "
                             "could be reached\n",
                             wanted);
            else
                std::fprintf(stderr,
                             "[grab] PROSPER_CAPTURE_BUNDLE_AT_PRESENT=%llu never fired; NO BUNDLE "
                             "WAS WRITTEN. The run observed %llu present(s) and its last present "
                             "count was %llu\n",
                             wanted, presents, last_present);
            break;
        }
        case kGateTriggerFile:
            std::fprintf(stderr,
                         "[grab] PROSPER_CAPTURE_BUNDLE_TRIGGER_FILE=\"%s\" never fired; NO BUNDLE "
                         "WAS WRITTEN. That path was not a regular file at any of the %llu "
                         "present(s) this run observed\n",
                         only_value, presents);
            break;
        default:
            break;
    }
}

namespace {
// The semantic selectors, in the order the request parses them. Read at exit purely to quote back
// what was configured: every one of these is RUN-LOCAL (extents and program addresses both), which
// is exactly why a selector carried over from an earlier run silently matches nothing.
constexpr const char* kTimelineSemanticSelectors[] = {
    "PROSPER_GPU_TIMELINE_CAPTURE_WHEN_TARGET_DIM",
    "PROSPER_GPU_TIMELINE_CAPTURE_TARGET_DRAW_INDEX",
    "PROSPER_GPU_TIMELINE_CAPTURE_MIN_DRAWS",
    "PROSPER_GPU_TIMELINE_CAPTURE_MAX_DRAWS",
    "PROSPER_GPU_TIMELINE_CAPTURE_MIN_DISPATCHES",
    "PROSPER_GPU_TIMELINE_CAPTURE_MAX_DISPATCHES",
    "PROSPER_GPU_TIMELINE_CAPTURE_WHEN_VERTEX_PROGRAM",
    "PROSPER_GPU_TIMELINE_CAPTURE_WHEN_FRAGMENT_PROGRAM",
    "PROSPER_GPU_TIMELINE_CAPTURE_WHEN_COMPUTE_PROGRAM",
    "PROSPER_GPU_TIMELINE_CAPTURE_AFTER_COMPUTE_PROGRAM",
    "PROSPER_GPU_TIMELINE_CAPTURE_WHEN_DISPATCH_DIM",
};
}  // namespace

std::string format_timeline_capture_selector_miss(const TimelineCaptureSelectorMiss& miss) {
    std::string out =
        "[timeline] the detailed capture selector never matched a submit; NO .prgcap WAS WRITTEN.\n";
    out += "[timeline]   PROSPER_GPU_TIMELINE_CAPTURE=\"" + escape_log_line(miss.capture_path) +
           "\" PROSPER_GPU_TIMELINE_CAPTURE_SUBMIT=\"" + escape_log_line(miss.submit_spec) + "\"\n";
    for (const auto& [name, value] : miss.semantic)
        out += "[timeline]   " + name + "=\"" + escape_log_line(value) + "\"\n";

    // Ordered by which fault makes the others unobservable: a timeline that was never recording
    // means no submit was judged no matter what else is set, and no submits at all means the same.
    if (!miss.timeline_requested) {
        out += "[timeline]   PROSPER_GPU_TIMELINE is NOT set, so the recorder never ran and NO "
               "submit was ever judged against this selector. The detailed capture requires it: "
               "record_gpu_timeline_submit returns before reaching the selector when it is absent. "
               "The submit hook itself was reached " +
               std::to_string(miss.submit_hook_reached) + " time(s).\n";
        return out;
    }
    if (!miss.submit_hook_reached) {
        out += "[timeline]   the run produced no GPU submits at all, so the selector was never "
               "tested. That is a routing or boot fault, not a selector fault.\n";
        return out;
    }
    if (!miss.request_built) {
        out += "[timeline]   the capture request was never built: " +
               std::to_string(miss.submit_hook_reached) +
               " submit(s) reached the hook but none reached the recorder, so the timeline writer "
               "was never opened (an unwritable PROSPER_GPU_TIMELINE path reports its own error "
               "above).\n";
        return out;
    }
    if (!miss.request_valid) {
        out += "[timeline]   the capture request was REJECTED when it was built; the [timeline] "
               "line naming the rejected value appears earlier in this log. Nothing was ever armed, "
               "so no submit could match.\n";
        return out;
    }
    if (miss.after_compute_gated && !miss.after_compute_armed) {
        out += "[timeline]   the AFTER_COMPUTE_PROGRAM phase gate never armed, so the endpoint "
               "predicate was never reached: " +
               std::to_string(miss.phase_submits_observed) +
               " submit(s) were scanned for that compute program and none contained it. Program "
               "addresses are RUN-LOCAL — re-derive this one from THIS run before re-using it.\n";
        return out;
    }
    out += "[timeline]   " + std::to_string(miss.submits_examined) +
           " submit(s) were judged against the selector; the last one judged was submit " +
           std::to_string(miss.last_submit_examined) + ".\n";
    if (!miss.submits_examined) {
        out += "[timeline]   none was judged at all, so the selector was never exercised.\n";
        return out;
    }
    if (!miss.semantic_selector) {
        // A bare ordinal selector: the only way to miss is to stop short of it. Note that some of
        // the variables quoted above do NOT make the selector semantic on their own (a program
        // address of 0, or a draw-index range with no target extent), which is why this reads the
        // request's own verdict rather than inferring it from the environment.
        out += "[timeline]   this is an ORDINAL selector, and the run never reached that submit "
               "number. Run the route longer, or pick an ordinal at or below " +
               std::to_string(miss.last_submit_examined) +
               ". Submit ordinals are RUN-LOCAL: re-derive it from this run's own timeline with "
               "`gpu_timeline <file> --records`.\n";
        return out;
    }
    out += "[timeline]   every judged submit satisfied the ordinal floor and none satisfied every "
           "semantic predicate above. Extents, draw indices and program addresses are all "
           "RUN-LOCAL: re-derive the selector against THIS run's timeline with "
           "`gpu_timeline <file> --signatures` / `--select` rather than re-using one from an "
           "earlier run. `--select` exits nonzero when nothing matches, so it answers this "
           "offline in seconds.\n";
    return out;
}

bool timeline_capture_selector_miss_snapshot(TimelineCaptureSelectorMiss& out) {
    const char* path = std::getenv("PROSPER_GPU_TIMELINE_CAPTURE");
    const char* submit = std::getenv("PROSPER_GPU_TIMELINE_CAPTURE_SUBMIT");
    // Either variable alone is already a configuration the operator meant; the request rejects that
    // pairing and this report has to cover it too, not only the complete one.
    if ((!path || !*path) && (!submit || !*submit)) return false;
    if (g_timeline_detail_submits_captured.load(std::memory_order_acquire)) return false;
    out.capture_path = path ? path : "";
    out.submit_spec = submit ? submit : "";
    out.semantic.clear();
    for (const char* name : kTimelineSemanticSelectors)
        if (const char* value = std::getenv(name))
            if (*value) out.semantic.emplace_back(name, value);
    const char* timeline = std::getenv("PROSPER_GPU_TIMELINE");
    out.timeline_requested = timeline && *timeline;
    out.request_built = g_timeline_request_built.load(std::memory_order_acquire);
    out.request_valid = g_timeline_request_valid.load(std::memory_order_acquire);
    out.semantic_selector = g_timeline_selector_semantic.load(std::memory_order_acquire);
    const char* after_compute = std::getenv("PROSPER_GPU_TIMELINE_CAPTURE_AFTER_COMPUTE_PROGRAM");
    // "0" is the documented way to spell "no phase gate", and the request treats it as such.
    out.after_compute_gated = after_compute && *after_compute &&
                              std::strcmp(after_compute, "0") && std::strcmp(after_compute, "0x0");
    out.after_compute_armed = g_timeline_after_compute_armed.load(std::memory_order_acquire);
    out.submit_hook_reached = g_timeline_submit_hook_reached.load(std::memory_order_relaxed);
    out.phase_submits_observed = g_timeline_phase_submits_observed.load(std::memory_order_relaxed);
    out.submits_examined = g_timeline_selector_submits_examined.load(std::memory_order_relaxed);
    out.last_submit_examined =
        g_timeline_selector_last_submit_examined.load(std::memory_order_relaxed);
    out.detail_submits_captured =
        g_timeline_detail_submits_captured.load(std::memory_order_relaxed);
    return true;
}

void report_unfired_timeline_capture_selector() {
    TimelineCaptureSelectorMiss miss;
    if (!timeline_capture_selector_miss_snapshot(miss)) return;
    std::fputs(format_timeline_capture_selector_miss(miss).c_str(), stderr);
}

namespace {
// Registered at load rather than from a gate's constructor: two of the three gate states are built
// lazily on the first present, so a run that never presents would register nothing — and that is
// exactly the run whose silence is hardest to explain. The handler reads only the environment,
// namespace-scope atomics, and the deliberately leaked guest-log state, so it stays valid after
// every static destructor has run.
[[maybe_unused]] const int g_automatic_capture_gate_exit_report = [] {
    // FIRST, and before anything is registered: a malformed PROSPER_CAPTURE_MAX_SUBMITS ends the
    // process here (#2565). Its fallback is "uncapped", so continuing would remove the only content
    // bound on the run, and doing it at load means the operator learns before the route starts
    // rather than after a multi-gigabyte capture is already underway.
    capture_max_submits();
    // Through the exit-report registry, not bare std::atexit: every frontend and the guest's own
    // exit end the process with _Exit/_exit, which skips atexit, so these two reports -- whose
    // whole job is to explain an EMPTY capture -- could not print on any bounded run (#3353).
    prosper::diagnostics::register_exit_report(&report_unfired_automatic_capture_gates);
    // The detailed timeline selector is a separate family with its own state, so it gets its own
    // handler rather than being folded into the gate report (#2564). Registered at load for the
    // same reason: its request object is built lazily on the first recorded submit, and a run that
    // never records one is exactly the run whose silence is hardest to explain.
    prosper::diagnostics::register_exit_report(&report_unfired_timeline_capture_selector);
    return 0;
}();

struct CaptureBundleTriggerFileState {
    bool enabled = false;
    std::string trigger_path;
    std::string bundle_path;
    uint32_t max_mb = 0;
    std::atomic<bool> fired{false};

    CaptureBundleTriggerFileState() {
        const char* trigger_env = std::getenv("PROSPER_CAPTURE_BUNDLE_TRIGGER_FILE");
        if (!trigger_env || !*trigger_env) return;
        if (automatic_capture_bundle_gate_conflicts(
                "PROSPER_CAPTURE_BUNDLE_TRIGGER_FILE"))
            return;
        const char* bundle_env = std::getenv("PROSPER_CAPTURE_BUNDLE");
        if (!bundle_env || !*bundle_env) {
            std::fprintf(stderr,
                         "[grab] PROSPER_CAPTURE_BUNDLE_TRIGGER_FILE requires "
                         "PROSPER_CAPTURE_BUNDLE\n");
            return;
        }
        trigger_path = trigger_env;
        bundle_path = bundle_env;
        max_mb = resolve_capture_bundle_max_mb();
        enabled = true;
    }
};

CaptureBundleTriggerFileState& capture_bundle_trigger_file_state() {
    static CaptureBundleTriggerFileState state;
    return state;
}

void capture_bundle_trigger_file_on_present(uint64_t present_count) {
    CaptureBundleTriggerFileState& state = capture_bundle_trigger_file_state();
    if (!state.enabled || state.fired.load(std::memory_order_acquire)) return;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(state.trigger_path, ec) || ec) return;
    if (state.fired.exchange(true, std::memory_order_acq_rel)) return;
    g_automatic_capture_gate_fired[kGateTriggerFile].store(true, std::memory_order_release);

    const auto request = request_interactive_capture_bundle(state.bundle_path, state.max_mb);
    if (!request.accepted) {
        std::fprintf(stderr, "[grab] trigger-file capture rejected: %s\n", request.error.c_str());
        return;
    }
    const auto& replaced = request.replaced_path;
    std::fprintf(stderr,
                 "[grab] trigger file observed at present %llu; whole-frame capture armed; "
                 "trigger path %s; target path %s\n",
                 static_cast<unsigned long long>(present_count), state.trigger_path.c_str(),
                 state.bundle_path.c_str());
    if (!replaced.empty())
        std::fprintf(stderr,
                     "[grab] this arm replaced an armed capture that had not started; it will never "
                     "report: %s\n", replaced.c_str());
}
} // namespace

bool capture_bundle_trigger_file_enabled() {
    const CaptureBundleTriggerFileState& state = capture_bundle_trigger_file_state();
    return state.enabled && !state.fired.load(std::memory_order_acquire);
}

// Called per submit: when a frame grab is in progress, append this submit's realized state to the bundle.
// "the capture window contained no GPU submits" is reported identically whether the submit hook was
// never reached, was reached before the window opened, or was reached and rejected -- three
// different faults with three different fixes, and the message distinguishes none of them. On GTA V
// the window reports zero at 1, 16 and 48 frames while the same run demonstrably renders. These
// counters make the failure name itself.
std::atomic<uint64_t> g_grab_hook_reached{0};
long long g_grab_window_open_ms = 0;
std::atomic<uint64_t> g_grab_hook_inactive{0};
std::atomic<uint64_t> g_grab_hook_not_capturing{0};
// Baselines taken when a capture window opens. The three counters above are process totals: they
// accumulate from startup and were reported verbatim as evidence about one window, so ordinary
// activity before F9 made a genuinely empty window look as though the hook had been reached during
// it — defeating the single distinction this diagnostic exists to draw. Written and read under the
// bundle mutex, on the same thread that opens and closes the window.
FrameBundleWindowCounters g_grab_hook_at_open{};
FrameBundleWindowCounters grab_hook_totals_now() {
    return {g_grab_hook_reached.load(std::memory_order_relaxed),
            g_grab_hook_inactive.load(std::memory_order_relaxed),
            g_grab_hook_not_capturing.load(std::memory_order_relaxed)};
}

FrameBundleAppendOutcome frame_bundle_append_submit(
    FrameBundleAppendState& state, const std::function<bool()>& capture_step) {
    if (!state.capturing || state.failed) return FrameBundleAppendOutcome::NotCapturing;
    // BEFORE the capture step, never after. Everything below this line costs a full submit capture,
    // and a failure below it marks the whole bundle failed -- so a post-cap submit reaching it
    // discards the very bundle the cap was asked to preserve.
    if (state.max_submits != 0 && state.submits_appended >= state.max_submits)
        return FrameBundleAppendOutcome::Capped;
    if (!capture_step()) {
        state.failed = true;
        return FrameBundleAppendOutcome::Failed;
    }
    ++state.submits_appended;
    return FrameBundleAppendOutcome::Appended;
}

void frame_bundle_open_window(FrameBundleWindowCounters& baseline,
                              const FrameBundleWindowCounters& totals_now) {
    baseline = totals_now;
}

FrameBundleWindowCounters frame_bundle_window_report(
    const FrameBundleWindowCounters& totals_now, const FrameBundleWindowCounters& baseline) {
    auto delta = [](uint64_t now, uint64_t at_open) {
        return now >= at_open ? now - at_open : 0;
    };
    return {delta(totals_now.reached, baseline.reached),
            delta(totals_now.inactive, baseline.inactive),
            delta(totals_now.not_capturing, baseline.not_capturing)};
}

// Called with b.mx held. The selected-front token is published before the asynchronous writer;
// for F9 GPU closure, the captured-submit prefix is finalized only after host presentation.
void finish_interactive_frame_bundle_locked(InteractiveFrameBundle& b,
                                            uint64_t source_flip_seq) {
    // The app must choose pixels while this selected-front image is still available.
    // Waiting for the writer outcome selects a later picture on slow bundles. The
    // path is part of the signal: a second request cannot inherit this target.
    b.closed_path = b.current_path;
    b.closed_source_flip = source_flip_seq;
    InteractiveFrameBundle::WriteJob work;
    work.outcome.bundle_path = b.current_path;
    work.outcome.max_unique_bytes = b.max_unique_bytes;
    work.outcome.opened_present = b.window_open_present;
    work.outcome.closed_presents = std::move(b.frame_end_presents);
    work.outcome.opened_source_flip = b.window_open_source_flip;
    work.outcome.closed_source_flips = std::move(b.frame_end_source_flips);
    work.outcome.closed_submit_counts = std::move(b.frame_end_submit_counts);
    work.outcome.captured_submits.reserve(b.bundle.submits.size());
    for (const GpuCaptureBundleSubmit& submit : b.bundle.submits)
        work.outcome.captured_submits.push_back(submit.submit_index);
    work.hook = b.writer_hook;
    if (b.failed && b.producer_unproven && !b.bundle.submits.empty()) {
        // The frame is whole; only the link to the picture is missing. Reaching such a frame can
        // take ten minutes, so keep it and say what it does not prove, in the file too.
        std::fprintf(stderr,
                     "[grab] frame-bundle: writing it anyway; a replay may show another picture "
                     "than the screenshot: %s\n",
                     b.pending_failure_error.c_str());
        work.outcome.producer_note = b.pending_failure_error;
        b.bundle.producer_note = b.pending_failure_error;
    } else if (b.failed) {
        std::fprintf(stderr, "[grab] frame-bundle aborted (see error above); not written\n");
        work.outcome.error = b.pending_failure_error.empty() ? std::string("grab aborted")
                                                         : b.pending_failure_error;
    } else if (b.producer_cpu_fallback && b.submits) {
        work.outcome.producer_note = b.bundle.producer_note =
            "the screenshot came from the CPU fallback, which names no producing submit";
    } else if (!b.submits) {
        // Names no key: this path is reached by the scheduled triggers too (#2233), where there is
        // no operator. It also points at the actual fix rather than at a repeat -- a
        // single-present window on a title that presents faster than it submits catches
        // zero legitimately, and re-arming the same width is a coin flip (trap 101).
        std::fprintf(stderr, "[grab] frame-bundle: window had no submits; widen it with "
                             "PROSPER_CAPTURE_FRAMES=N (1..240) or re-arm\n");
        const FrameBundleWindowCounters window =
            frame_bundle_window_report(grab_hook_totals_now(), g_grab_hook_at_open);
        std::fprintf(stderr,
                     "[grab] frame-bundle: during this window the submit hook was "
                     "reached=%llu, %llu while inactive, %llu while not capturing; "
                     "window was open %lld ms for %u presents\n",
                     (unsigned long long)window.reached,
                     (unsigned long long)window.inactive,
                     (unsigned long long)window.not_capturing,
                     (long long)(std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::steady_clock::now().time_since_epoch()).count() -
                         g_grab_window_open_ms),
                     b.frames_seen);
        work.outcome.error = "the capture window contained no GPU submits";
    }
    work.bundle = std::move(b.bundle);
    b.job = std::move(work);
    b.writing = true;
    b.wake.notify_one();
    b.capturing = false; b.current_path.clear();
    b.submits = 0;
    b.frames_seen = 0;
    b.failed = false;
    b.producer_unproven = false;
    b.window_open_present = 0; b.frame_end_presents.clear();
    b.window_open_source_flip = 0; b.frame_end_source_flips.clear();
    b.frame_end_submit_counts.clear();
    b.producer_target_flip = 0;
    b.producer_target_submits = 0;
    b.producer_extra_presents = 0;
    b.producer_wait_started = {};
    b.producer_cpu_fallback = false;
    b.pending_failure_error.clear();
    if (b.armed_path.empty()) g_interactive_frame_active.store(false, std::memory_order_release);
}

void interactive_frame_bundle_on_submit(const GpuState& state, uint64_t submit_no) {
    g_grab_hook_reached.fetch_add(1, std::memory_order_relaxed);
    if (!g_interactive_frame_active.load(std::memory_order_acquire)) {
        g_grab_hook_inactive.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    InteractiveFrameBundle& b = interactive_frame_bundle();
    std::lock_guard<std::mutex> lk(b.mx);
    if (!b.capturing || b.failed) {
        g_grab_hook_not_capturing.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if ((b.producer_target_flip || b.producer_cpu_fallback) &&
        b.submits - b.producer_target_submits >= b.producer_limits.extra_submits) {
        b.close_without_producer(
            b.producer_cpu_fallback
                ? "F9 CPU fallback bundle did not close within the submit budget"
                : "F9 target producer did not arrive within the post-flip submit budget");
        std::fprintf(stderr, "[grab] frame-bundle: %s\n", b.pending_failure_error.c_str());
        return;
    }
    // PROSPER_CAPTURE_MAX_SUBMITS=N — stop appending after N submits, keeping what was captured.
    //
    // The window is closed by a PRESENT, so it cannot end mid-burst. GTA V flips in bursts and emits
    // its whole frame's work between two of them: with the window correctly waiting for content, one
    // burst appended 3.3 GB and blew even the 3,072 MB maximum, so no budget setting can capture it.
    // A submit cap bounds the bundle by CONTENT rather than by presents or bytes, which is the only
    // one of the three the caller can reason about ("give me the first 40 submits of this frame").
    //
    // Tested BEFORE any capture work, not after. Capturing a submit and then discarding it paid the
    // full cost of every post-cap submit, and — worse — a post-cap capture FAILURE set `b.failed`
    // and threw away the already-valid capped bundle, which is precisely the outcome the cap exists
    // to prevent.
    //
    // The parse is strict and REFUSES rather than substituting (#2565): `4O` (letter O) and `40 `
    // (trailing space) used to yield 0, and 0 means UNCAPPED — so a typo silently removed the cap on
    // exactly the run the cap exists for, and the symptom was an aborted multi-gigabyte capture
    // rather than a message. capture_max_submits() has already ended the process at load if the
    // value was not a submit count, so by here it is either a real cap or genuinely unset.
    const uint64_t max_submits = capture_max_submits();
    // The whole append policy runs through frame_bundle_append_submit(), with everything below
    // supplied as the injected capture step. That is what makes the ORDERING regressable: a test
    // hands in a step that records whether it ran, so moving the cap check below the capture inside
    // the seam is observable rather than merely wrong.
    FrameBundleAppendState append{b.capturing, b.failed, b.submits, max_submits};
    const FrameBundleAppendOutcome outcome = frame_bundle_append_submit(append, [&]() -> bool {
    GpuCaptureFile capture;
    const GpuCaptureMetadata meta = runtime_capture_metadata(submit_no);
    std::string error;
    // A whole-frame bundle already has an explicit byte budget. Apply the same ceiling to each
    // constituent submit; otherwise the ordinary 512 MiB single-capsule default can abort a bundle
    // that is still comfortably within its deduplicated frame budget.
    if (!capture_gpustate_submit(state, submit_no, meta.width, meta.height, meta, capture, error,
                                 b.max_unique_bytes)) {
        b.pending_failure_error = error;
        std::fprintf(stderr, "[grab] frame-bundle: submit %llu failed (%s); grab aborted\n",
                     static_cast<unsigned long long>(submit_no), error.c_str());
        return false;
    }
    // A persistent shadow atlas may have been produced before the captured frame. Seed that
    // boundary state on the first submit only; later submits observe the replay cache updated by
    // their predecessors instead of resetting it to the live pre-frame snapshot (#1307). This hook
    // runs under hle_agc's submit mutex, before renderer sampling, so the Vulkan DS cache cannot be
    // mutated concurrently as it could from the independent present/flip thread.
    if (!b.submits && gpu_capture_ds_seed_snapshot_available() &&
        !read_all_gpu_capture_ds_seeds(capture.ds_seeds, error)) {
        b.pending_failure_error = error;
        std::fprintf(stderr, "[grab] frame-bundle: initial DS snapshot failed (%s); grab aborted\n",
                     error.c_str());
        return false;
    }
    // F9 is armed from a frame the user has already seen, then captures the next complete GPU frame.
    // With deferred target readback the selected scanout can have been produced before that boundary
    // and remain only in the renderer's persistent image cache. It is not necessarily sampled by any
    // submit in the new window, so the ordinary dependency-driven RTT seed collector cannot discover
    // it. Preserve that one exact VideoOut identity on the first submit; replay metadata selects the
    // same address, giving the bundle a faithful held-frame baseline without snapshotting every live
    // render target or guessing by extent.
    if (!b.submits) {
        const uint64_t scanout_addr = present_front_address();
        if (scanout_addr) {
            const size_t seeds_before = capture.rtt_seeds.size();
            std::string seed_error;
            if (capture_gpu_rtt_seed(capture, scanout_addr, seed_error)) {
                if (capture.rtt_seeds.size() != seeds_before)
                    std::fprintf(stderr,
                                 "[grab] frame-bundle: seeded boundary scanout 0x%llx (%ux%u)\n",
                                 static_cast<unsigned long long>(scanout_addr),
                                 capture.rtt_seeds.back().width, capture.rtt_seeds.back().height);
            } else {
                // Startup, raw-scanout, and renderer-cache-miss frames legitimately have no RTT seed.
                // The captured submits can still produce the next frame, so retain the bundle and make
                // the missing held-frame checkpoint explicit rather than aborting the user's grab.
                std::fprintf(stderr,
                             "[grab] frame-bundle: boundary scanout 0x%llx not seedable (%s)\n",
                             static_cast<unsigned long long>(scanout_addr), seed_error.c_str());
            }
        }
    }
    if (!append_capture_to_frame_bundle(b.bundle, capture, b.max_unique_bytes, error)) {
        b.pending_failure_error = error;
        std::fprintf(stderr, "[grab] frame-bundle: submit %llu failed (%s); grab aborted\n",
                     static_cast<unsigned long long>(submit_no), error.c_str());
        return false;
    }
    return true;
    });
    switch (outcome) {
        case FrameBundleAppendOutcome::Capped: {
            if (b.producer_target_flip) {
                b.close_without_producer(
                    "F9 target producer was not retained before the configured submit cap");
            }
            static std::atomic<int> capped{0};
            if (capped.fetch_add(1) < 2)
                std::fprintf(stderr,
                             "[grab] frame-bundle: submit cap %llu reached; further submits in "
                             "this window are not appended\n",
                             (unsigned long long)max_submits);
            break;
        }
        case FrameBundleAppendOutcome::NotCapturing:
        case FrameBundleAppendOutcome::Appended:
        case FrameBundleAppendOutcome::Failed:
            break;
    }
    b.failed = b.failed || append.failed;
    b.submits = append.submits_appended;
}

// Called per present: opens the window, then transfers its owned payload to the writer at closure.
void interactive_frame_bundle_on_present(uint64_t present_count,
                                         uint64_t source_flip_seq) {
    if (!g_interactive_frame_active.load(std::memory_order_acquire)) return;
    InteractiveFrameBundle& b = interactive_frame_bundle();
    {
        std::lock_guard<std::mutex> lk(b.mx);
        if (b.capturing) {
            if (b.producer_target_flip) {
                // The first closing flip remains the screenshot target. Later guest flips must
                // never relabel it; they only spend the bounded host-presentation wait budget.
                if (++b.producer_extra_presents >= b.producer_limits.extra_presents && !b.failed) {
                    b.close_without_producer(
                        "F9 target flip was not host-presented within the guest-present budget");
                    std::fprintf(stderr, "[grab] frame-bundle: %s\n",
                                 b.pending_failure_error.c_str());
                }
                return;
            }
            ++b.frames_seen;
            b.frame_end_presents.push_back(present_count);
            b.frame_end_source_flips.push_back(source_flip_seq);
            b.frame_end_submit_counts.push_back(b.bundle.submits.size());
            if (!b.bundle.submits.empty())
                std::fprintf(stderr,
                             "[grab] frame-bundle: frame %u ended at submit %llu\n",
                             b.frames_seen,
                             static_cast<unsigned long long>(
                                 b.bundle.submits.back().submit_index));
            // A window that closes having captured NOTHING is never what the caller wanted: it
            // produces a failed grab and a message telling them to widen it by hand. Extend it
            // until at least one submit has been captured, bounded by the same 240-present ceiling
            // the env var accepts.
            //
            // This exists because the window is a PRESENT COUNT, and a present count is not a unit
            // of time. GTA V flips in bursts -- 48 presents in 26 ms, 12 in 7 ms, against a 23/s
            // average -- so the window's wall-clock duration is effectively random and usually far
            // too short to contain a submit. Every frame count from 1 to 48 failed on that title
            // while the run demonstrably rendered (#2549).
            //
            // Bounded, and it never SHORTENS a window: a capture that already has submits closes
            // exactly where it did before, so titles whose present count already works are
            // unaffected.
            // OPT-IN. The default contract -- close after exactly `frames_wanted` presents,
            // whatever was captured -- is deliberate and asserted by gpu_capture_bundle_roundtrip,
            // including that an empty window reports failure promptly rather than hanging on. This
            // does not change it.
            constexpr uint32_t kNoSubmitPresentCeiling = 240u;
            static const bool wait_for_submits =
                std::getenv("PROSPER_CAPTURE_WAIT_FOR_SUBMITS") != nullptr;
            const bool window_complete =
                b.frames_seen >= b.frames_wanted &&
                (b.closure == InteractiveGrabClosure::PresentedGpuProducer ||
                 b.producer_cpu_fallback ||
                 !wait_for_submits || b.submits > 0 ||
                 b.frames_seen >= kNoSubmitPresentCeiling);
            if (b.closure == InteractiveGrabClosure::PresentedGpuProducer &&
                window_complete && !b.failed) {
                if (!source_flip_seq || source_flip_seq <= b.window_open_source_flip) {
                    b.failed = true;
                    b.pending_failure_error = "F9 target has no distinct selected-front flip";
                } else {
                    b.producer_target_flip = source_flip_seq;
                    b.producer_target_submits = b.submits;
                    b.producer_wait_started = std::chrono::steady_clock::now();
                    std::fprintf(stderr,
                                 "[grab] frame-bundle: target flip %llu waits for its host-presented "
                                 "producer after submit %llu\n",
                                 static_cast<unsigned long long>(source_flip_seq),
                                 static_cast<unsigned long long>(
                                     b.bundle.submits.empty() ? 0 :
                                     b.bundle.submits.back().submit_index));
                    return;
                }
            }
            if (b.failed || window_complete) {   // ordinary window complete (or aborted)
                finish_interactive_frame_bundle_locked(b, source_flip_seq);
            }
        } else if (!b.armed_path.empty() && b.arm_delay_presents) {
            --b.arm_delay_presents;
        } else if (!b.armed_path.empty()) {
            b.capturing = true; b.current_path = std::move(b.armed_path); b.armed_path.clear();
            b.window_open_present = present_count;
            b.frame_end_presents.clear();
            b.window_open_source_flip = source_flip_seq;
            b.frame_end_source_flips.clear();
            b.frame_end_submit_counts.clear();
            b.arm_delay_presents = 0;
            g_grab_window_open_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            frame_bundle_open_window(g_grab_hook_at_open, grab_hook_totals_now());
            b.bundle = GpuCaptureBundle{}; b.submits = 0; b.frames_seen = 0; b.failed = false;
            b.producer_unproven = false;
            b.pending_failure_error.clear();
            // No arrow here, deliberately: " -> <path>" is reserved for a line emitted AFTER the
            // file exists (see frame_grab_naming.hpp). This one names a TARGET — the capture can
            // still abort, and a reader scanning for artifacts must not collect it as one.
            std::fprintf(stderr, "[grab] frame-bundle: capturing %u frames; target path %s\n",
                         b.frames_wanted, b.current_path.c_str());
        }
    }
}

bool take_interactive_grab_outcome(InteractiveGrabOutcome& out) {
    InteractiveFrameBundle& b = interactive_frame_bundle();
    std::lock_guard<std::mutex> lk(b.mx);
    if (!b.outcome_pending) return false;
    out = std::move(b.outcome);
    b.outcome_pending = false;
    return true;
}

bool interactive_grab_closed_source_flip(const std::string& bundle_path, uint64_t& source_flip) {
    InteractiveFrameBundle& b = interactive_frame_bundle();
    std::lock_guard<std::mutex> lk(b.mx);
    if (bundle_path.empty() || bundle_path != b.closed_path || !b.closed_source_flip) return false;
    source_flip = b.closed_source_flip;
    return true;
}

bool interactive_grab_pending_source_flip(const std::string& bundle_path,
                                          uint64_t& source_flip) {
    InteractiveFrameBundle& b = interactive_frame_bundle();
    std::lock_guard<std::mutex> lk(b.mx);
    if (!b.capturing || bundle_path.empty() || bundle_path != b.current_path ||
        !b.producer_target_flip) return false;
    source_flip = b.producer_target_flip;
    return true;
}

namespace {
bool producer_wait_expired_locked(const InteractiveFrameBundle& b) {
    return (b.producer_target_flip || b.producer_cpu_fallback) &&
        std::chrono::steady_clock::now() - b.producer_wait_started >=
            std::chrono::milliseconds(b.producer_limits.wait_ms);
}

void finish_presented_producer_wait_locked(InteractiveFrameBundle& b) {
    // For this F9-only mode the prefix is measured at host-presented producer closure, not at
    // the earlier guest flip. That distinction is the exact #3828 race this path resolves.
    if (!b.frame_end_submit_counts.empty())
        b.frame_end_submit_counts.back() = b.bundle.submits.size();
    finish_interactive_frame_bundle_locked(b, b.producer_target_flip);
}
}  // namespace

InteractiveGrabProducerClose interactive_grab_on_host_presented_source(
    const std::string& bundle_path, uint64_t source_flip, bool producer_known,
    uint64_t producer_submit) {
    InteractiveFrameBundle& b = interactive_frame_bundle();
    std::lock_guard<std::mutex> lk(b.mx);
    if (!b.capturing || b.closure != InteractiveGrabClosure::PresentedGpuProducer ||
        bundle_path.empty() || bundle_path != b.current_path || !b.producer_target_flip)
        return InteractiveGrabProducerClose::NotPending;
    if (b.failed || producer_wait_expired_locked(b)) {
        if (!b.failed) {
            b.close_without_producer("F9 target producer wait exceeded its wall-clock budget");
        }
        std::fprintf(stderr, "[grab] frame-bundle: %s\n", b.pending_failure_error.c_str());
        finish_presented_producer_wait_locked(b);
        return InteractiveGrabProducerClose::Refused;
    }
    if (source_flip < b.producer_target_flip)
        return InteractiveGrabProducerClose::WaitingForTarget;
    if (source_flip > b.producer_target_flip) {
        b.close_without_producer("F9 target flip was skipped by host presentation");
    } else if (!producer_known || !producer_submit) {
        b.close_without_producer("F9 target was host-presented without known producer lineage");
    } else if (std::none_of(b.bundle.submits.begin(), b.bundle.submits.end(),
                            [producer_submit](const GpuCaptureBundleSubmit& submit) {
                                return submit.submit_index == producer_submit;
                            })) {
        b.close_without_producer("F9 target producer submit " + std::to_string(producer_submit) +
                                 " is not in its bundle, so a replay cannot show the screenshot");
    }
    if (b.failed)
        std::fprintf(stderr, "[grab] frame-bundle: %s\n", b.pending_failure_error.c_str());
    const bool captured = !b.failed;
    finish_presented_producer_wait_locked(b);
    return captured ? InteractiveGrabProducerClose::Captured
                    : InteractiveGrabProducerClose::Refused;
}

bool interactive_grab_on_cpu_fallback(const std::string& bundle_path) {
    InteractiveFrameBundle& b = interactive_frame_bundle();
    std::lock_guard<std::mutex> lk(b.mx);
    if (bundle_path.empty() || b.closure != InteractiveGrabClosure::PresentedGpuProducer ||
        (bundle_path != b.current_path && bundle_path != b.armed_path)) return false;
    // The CPU BMP remains useful, but it cannot certify GPU scanout lineage. If this request is
    // still armed or collecting, let its ordinary one-frame guest boundary produce a bundle; if
    // the guest boundary has already occurred, close now with the prefix actually captured.
    b.closure = InteractiveGrabClosure::GuestPresent;
    b.producer_cpu_fallback = true;
    b.producer_wait_started = std::chrono::steady_clock::now();
    b.producer_target_submits = b.submits;
    std::fprintf(stderr, "[grab] frame-bundle: CPU fallback; waiting for bounded guest closure\n");
    if (b.capturing && b.producer_target_flip)
        finish_interactive_frame_bundle_locked(b, b.producer_target_flip);
    return true;
}

bool interactive_grab_expire_producer_wait(const std::string& bundle_path) {
    InteractiveFrameBundle& b = interactive_frame_bundle();
    std::lock_guard<std::mutex> lk(b.mx);
    const bool collecting = b.capturing && bundle_path == b.current_path;
    const bool armed_fallback = b.producer_cpu_fallback && !b.armed_path.empty() &&
                                bundle_path == b.armed_path;
    if (bundle_path.empty() || (!collecting && !armed_fallback) ||
        (!b.producer_target_flip && !b.producer_cpu_fallback) ||
        (!b.failed && !producer_wait_expired_locked(b))) return false;
    if (!b.failed) {
        b.close_without_producer(
            b.producer_cpu_fallback
                ? "F9 CPU fallback bundle did not reach a guest close within its wall-clock budget"
                : "F9 target producer wait exceeded its wall-clock budget");
    }
    std::fprintf(stderr, "[grab] frame-bundle: %s\n", b.pending_failure_error.c_str());
    if (armed_fallback) {
        InteractiveGrabOutcome outcome;
        outcome.bundle_path = b.armed_path;
        outcome.max_unique_bytes = b.max_unique_bytes;
        outcome.error = b.pending_failure_error;
        b.outcome = std::move(outcome);
        b.outcome_pending = true;
        b.armed_path.clear();
        b.producer_cpu_fallback = false;
        b.failed = false;   // a second request that falls back before its window opens waits anew
        b.pending_failure_error.clear();
        g_interactive_frame_active.store(false, std::memory_order_release);
    } else if (b.producer_cpu_fallback) {
        finish_interactive_frame_bundle_locked(
            b, b.frame_end_source_flips.empty() ? 0 : b.frame_end_source_flips.back());
    } else {
        finish_presented_producer_wait_locked(b);
    }
    return true;
}

void record_gpu_timeline_submit(const GpuState& state, uint64_t submit_no) {
    // Latched before every early return, so the exit report can separate "the run produced no GPU
    // submits at all" from "it submitted plenty and the timeline was never recording" (#2564). Those
    // have opposite fixes and used to produce the identical observation: a missing .prgcap.
    // Unconditional on purpose: gating it on the selector's environment would make the count itself
    // depend on the thing being diagnosed. The very next line already pays an identical relaxed
    // increment for the grab hook, so the marginal cost of this one is not measurable.
    g_timeline_submit_hook_reached.fetch_add(1, std::memory_order_relaxed);
    interactive_frame_bundle_on_submit(state, submit_no);
    menu_draw_capture_on_submit(state, submit_no);
    if (!gpu_timeline_requested()) return;
    GpuTimelineWriter* writer = runtime_recorder().get();
    if (!writer) return;
    GpuTimelineSubmit submit;
    submit.submit_no = submit_no;
    submit.process_command_order = state.command_order;
    submit.draw_count = static_cast<uint32_t>(std::min<size_t>(state.draws.size(), UINT32_MAX));
    submit.dispatch_count = static_cast<uint32_t>(std::min<size_t>(state.dispatches.size(), UINT32_MAX));
    submit.dma_copy_count = static_cast<uint32_t>(
        std::min<size_t>(state.dma_copies.size(), UINT32_MAX));
    submit.dma_copies.reserve(state.dma_copies.size());
    for (const auto& copy : state.dma_copies)
        submit.dma_copies.push_back({copy.dst, copy.src, copy.bytes, copy.sels,
                                     copy.command_order, copy.packet_addr});
    submit.dma_data_count = state.dma_data_record_count;
    submit.dma_data_records_truncated = state.dma_data_records_truncated;
    submit.dma_data_records.reserve(state.dma_data_records.size());
    for (const auto& record : state.dma_data_records)
        submit.dma_data_records.push_back({record.dst, record.src, record.bytes, record.sels,
                                           record.command_order, record.packet_addr});
    submit.capture_incomplete = false;
    submit.first_command_order = std::numeric_limits<uint64_t>::max();
    const bool log_mrt = select_timeline_mrt_submit(state, submit_no);
    for (size_t draw_index = 0; draw_index < state.draws.size(); ++draw_index) {
        const auto& draw = state.draws[draw_index];
        submit.first_command_order = std::min(submit.first_command_order, draw.command_order);
        submit.last_command_order = std::max(submit.last_command_order, draw.command_order);
        const GpuState& draw_state = draw.state ? *draw.state : state;
        log_timeline_mrt_draw(draw_state, submit_no, draw_index, draw.command_order, log_mrt);
        const RenderState rs = extract_render_state(draw_state);
        if (!submit.target_spans_truncated) {
            if (draw_index > UINT32_MAX) {
                submit.target_spans_truncated = true;
            } else if (!submit.target_spans.empty() &&
                submit.target_spans.back().draw_count < UINT32_MAX &&
                submit.target_spans.back().width == rs.color0_width &&
                submit.target_spans.back().height == rs.color0_height) {
                ++submit.target_spans.back().draw_count;
            } else if (submit.target_spans.size() < kMaxTargetSpans) {
                submit.target_spans.push_back({static_cast<uint32_t>(draw_index), 1,
                                               rs.color0_width, rs.color0_height});
            } else {
                submit.target_spans_truncated = true;
            }
        }
        if (!rs.z_enable && !rs.z_write_enable && !rs.stencil_enable &&
            !rs.depth_clear_enable && !rs.stencil_clear_enable)
            continue;
        GpuTimelineDepthSurface candidate;
        candidate.depth_read_base = rs.depth_read_base;
        candidate.depth_write_base = rs.depth_write_base;
        candidate.stencil_read_base = rs.stencil_read_base;
        candidate.stencil_write_base = rs.stencil_write_base;
        candidate.htile_data_base = rs.htile_data_base;
        candidate.db_depth_view = rs.db_depth_view;
        candidate.db_render_override = rs.db_render_override;
        candidate.db_render_override2 = rs.db_render_override2;
        candidate.db_depth_size_xy = rs.db_depth_size_xy;
        candidate.db_dfsm_control = rs.db_dfsm_control;
        candidate.db_depth_info = rs.db_depth_info;
        candidate.db_z_info = rs.db_z_info;
        candidate.db_stencil_info = rs.db_stencil_info;
        candidate.db_depth_size = rs.db_depth_size;
        candidate.db_depth_slice = rs.db_depth_slice;
        candidate.db_htile_surface = rs.db_htile_surface;
        candidate.db_rmi_l2_cache_control = rs.db_rmi_l2_cache_control;
        candidate.target_width = rs.color0_width;
        candidate.target_height = rs.color0_height;
        auto found = std::find_if(submit.depth_surfaces.begin(), submit.depth_surfaces.end(),
            [&](const auto& existing) { return same_depth_surface(existing, candidate); });
        if (found == submit.depth_surfaces.end()) {
            static const std::pair<uint32_t, uint32_t> hash_dimensions = [] {
                uint32_t width = 0, height = 0;
                const char* value = std::getenv("PROSPER_GPU_TIMELINE_DEPTH_HASH_DIM");
                if (!value || std::sscanf(value, "%ux%u", &width, &height) != 2)
                    width = height = 0;
                return std::pair{width, height};
            }();
            if (candidate.target_width == hash_dimensions.first &&
                candidate.target_height == hash_dimensions.second) {
                const uint64_t pixels = static_cast<uint64_t>(candidate.target_width) *
                                        candidate.target_height;
                if (hash_guest_backing(candidate.depth_read_base, pixels * 4,
                                       candidate.depth_backing_hash))
                    candidate.backing_hash_mask |= 1u;
                if (hash_guest_backing(candidate.stencil_read_base, pixels,
                                       candidate.stencil_backing_hash))
                    candidate.backing_hash_mask |= 2u;
                // One HTILE dword summarizes an 8x8 depth block; guest allocations are 64 KiB
                // aligned/padded. Do not infer its size from the next plane address: allocations can
                // be non-contiguous, and hashing the gap produced a false "HTILE changed" signal.
                const uint64_t blocks = static_cast<uint64_t>((candidate.target_width + 7u) / 8u) *
                                        ((candidate.target_height + 7u) / 8u);
                const uint64_t htile_bytes = (blocks * 4u + 0xffffu) & ~0xffffull;
                if (hash_guest_backing(candidate.htile_data_base, htile_bytes,
                                       candidate.htile_backing_hash))
                    candidate.backing_hash_mask |= 4u;
                auto consider_writer = [&](uint64_t addr, uint64_t size) {
                    const auto writer = last_guest_write_overlap(addr, size);
                    if (!writer || writer->sequence <= candidate.backing_writer_sequence) return;
                    candidate.backing_writer_kind = static_cast<uint32_t>(writer->kind) + 1u;
                    candidate.backing_writer_sequence = writer->sequence;
                    candidate.backing_writer_addr = writer->addr;
                    candidate.backing_writer_size = writer->size;
                    candidate.backing_writer_order = writer->order;
                    candidate.backing_writer_identity = writer->identity;
                };
                consider_writer(candidate.depth_read_base, pixels * 4);
                consider_writer(candidate.stencil_read_base, pixels);
                consider_writer(candidate.htile_data_base, htile_bytes);
            }
            submit.depth_surfaces.push_back(candidate);
            found = std::prev(submit.depth_surfaces.end());
        }
        ++found->draw_count;
        found->depth_test_count += rs.z_enable;
        found->depth_write_count += rs.z_write_enable;
        found->clear_count += rs.depth_clear_enable || rs.stencil_clear_enable;
        if (rs.z_enable && rs.zfunc < 32) found->compare_mask |= 1u << rs.zfunc;
    }
    for (const auto& dispatch : state.dispatches) {
        submit.first_command_order = std::min(submit.first_command_order, dispatch.command_order);
        submit.last_command_order = std::max(submit.last_command_order, dispatch.command_order);
    }
    for (const auto& dma : state.dma_copies) {
        submit.first_command_order = std::min(submit.first_command_order, dma.command_order);
        submit.last_command_order = std::max(submit.last_command_order, dma.command_order);
    }
    for (const auto& dma : state.dma_data_records) {
        submit.first_command_order = std::min(submit.first_command_order, dma.command_order);
        submit.last_command_order = std::max(submit.last_command_order, dma.command_order);
    }
    if (submit.first_command_order == std::numeric_limits<uint64_t>::max())
        submit.first_command_order = submit.last_command_order = 0;
    if (!state.draws.empty()) {
        const RenderState rs = extract_render_state(state.state_at_draw(state.draws.size() - 1));
        submit.color0_base = rs.color0_base;
        submit.color0_width = rs.color0_width;
        submit.color0_height = rs.color0_height;
    }
    std::string error;
    if (!writer->append_submit(submit, error)) {
        runtime_recorder().mark_failed(error);
        return;
    }

    RuntimeDetailRequest& request = runtime_detail_request();
    RuntimeProducerHistory& history = runtime_producer_history();
    const RuntimeCapturePhaseObservation phase = request.valid
        ? observe_runtime_capture_phase(request, state, submit_no)
        : RuntimeCapturePhaseObservation::Ready;
    if (phase == RuntimeCapturePhaseObservation::Waiting) {
        request.prearm_history_submits_skipped.fetch_add(1, std::memory_order_relaxed);
        request.prearm_history_draws_skipped.fetch_add(state.draws.size(),
                                                       std::memory_order_relaxed);
        if (!request.bundle_path.empty())
            request.prearm_bundle_submits_skipped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (phase == RuntimeCapturePhaseObservation::ArmedThisSubmit) {
        history.begin_phase(submit_no);
        request.history_lower_bound_submit_no.store(submit_no, std::memory_order_relaxed);
        request.history_phase_bounded.store(true, std::memory_order_relaxed);
        reset_runtime_capture_bundle();
        // A bundle-start target observed before the semantic phase is not a valid post-phase
        // boundary. Re-evaluate the arming submit below so it can be retained when it is the first
        // valid start and producer.
        request.bundle_start_reached = false;
    }
    if (request.valid && request.bundle_start_target_width && !request.bundle_start_reached &&
        runtime_submit_has_target(state, request.bundle_start_target_width,
                                  request.bundle_start_target_height,
                                  request.bundle_start_target_min_index,
                                  request.bundle_start_target_max_index)) {
        request.bundle_start_reached = true;
        std::fprintf(stderr, "[timeline] capture bundle start reached submit=%llu "
                     "target=%ux%u target-index=%u..%u\n",
                     static_cast<unsigned long long>(submit_no),
                     request.bundle_start_target_width, request.bundle_start_target_height,
                     request.bundle_start_target_min_index,
                     request.bundle_start_target_max_index);
    }
    // Counted here rather than at the top of the function: this is the submit set the endpoint
    // predicate actually judged, which is what separates "nothing matched" from "the predicate was
    // never reached" — the after-compute phase gate returns above without ever getting here (#2564).
    if (request.valid) {
        g_timeline_selector_submits_examined.fetch_add(1, std::memory_order_relaxed);
        g_timeline_selector_last_submit_examined.store(submit_no, std::memory_order_relaxed);
    }
    const bool capture_endpoint = request.valid &&
        runtime_capture_endpoint_matches(request, submit, state);
    const uint64_t bundle_first = request.bundle_depth > request.submit_no
        ? 1 : request.submit_no - request.bundle_depth + 1;
    if (request.valid && !request.bundle_path.empty() &&
        !runtime_capture_bundle().budget_exhausted && !runtime_capture_bundle().failed &&
        submit_no >= bundle_first &&
        (!request.bundle_start_target_width || request.bundle_start_reached) &&
        !capture_endpoint) {
        // Semantic endpoints are not known until they arrive. Keep the rolling predecessor window
        // at depth-2 before appending this submit, so its exact pre-submit DS snapshot can become the
        // boundary if older constituents roll out.
        if (request.semantic_selector)
            trim_runtime_capture_bundle(request.bundle_depth - 2);
        begin_runtime_capture_bundle();
        GpuCaptureFile predecessor;
        const GpuCaptureMetadata metadata = runtime_capture_metadata(submit_no);
        bool captured = request.bundle_target_width
            ? capture_gpustate_target_submit(state, submit_no, metadata.width, metadata.height,
                                             request.bundle_target_width, request.bundle_target_height,
                                             metadata, predecessor, error)
            : capture_gpustate_submit(state, submit_no, metadata.width, metadata.height,
                                      metadata, predecessor, error);
        RuntimeCaptureBundle& bundle_state = runtime_capture_bundle();
        RuntimeCaptureBundle::BoundaryDs boundary_ds;
        if (captured && history.phase_bounded &&
            !snapshot_runtime_bundle_boundary_ds(
                predecessor, submit_no, request.bundle_max_unique_bytes, boundary_ds, error))
            captured = false;
        const bool provenance_was_complete = bundle_state.provenance.complete;
        if (captured && history.phase_bounded) {
            std::string provenance_error;
            if (!observe_runtime_bundle_provenance(
                    predecessor, history, bundle_state.provenance, submit_no,
                    provenance_error)) {
                bundle_state.provenance.complete = false;
                bundle_state.provenance.graph_unavailable = true;
                bundle_state.provenance.first_incomplete_submit_no = submit_no;
                error = "dependency graph unavailable for phase-bounded bundle submit: " +
                        provenance_error;
            } else if (!bundle_state.provenance.complete) {
                error = "phase-bounded producer history leaves temporal image dependencies "
                        "unresolved in bundle submit " + std::to_string(
                            bundle_state.provenance.first_incomplete_submit_no);
            }
            if (provenance_was_complete && !bundle_state.provenance.complete)
                request.bundle_provenance_failures.fetch_add(1, std::memory_order_relaxed);
        }
        if (!captured || !bundle_state.provenance.complete ||
            !append_runtime_capture_bundle(predecessor, request.bundle_max_unique_bytes, error)) {
            bundle_state.failed = !bundle_state.budget_exhausted;
            std::fprintf(stderr, "[timeline] bundle submit %llu capture failed: %s\n",
                         static_cast<unsigned long long>(submit_no), error.c_str());
        } else {
            if (history.phase_bounded) {
                bundle_state.boundary_ds_bytes += boundary_ds.bytes;
                bundle_state.boundary_ds.push_back(std::move(boundary_ds));
            }
            ++bundle_state.captured_submit_count;
            request.bundle_submits_captured.fetch_add(1, std::memory_order_relaxed);
            if (request.bundle_checkpoint_interval &&
                !(bundle_state.captured_submit_count % request.bundle_checkpoint_interval)) {
                if (!write_runtime_capture_bundle_checkpoint(
                        request.bundle_path, request.bundle_max_unique_bytes, error)) {
                    std::fprintf(stderr,
                                 "[timeline] capture bundle checkpoint at submit %llu failed: %s\n",
                                 static_cast<unsigned long long>(submit_no), error.c_str());
                    error.clear();
                } else {
                    std::fprintf(stderr,
                                 "[timeline] checkpointed capture bundle submits=%zu through=%llu -> %s\n",
                                 bundle_state.bundle.submits.size(),
                                 static_cast<unsigned long long>(submit_no),
                                 request.bundle_path.c_str());
                }
            }
            const std::string identity = request.bundle_path + "#submit=" + std::to_string(submit_no);
            const GpuTimelineDetail detail = capture_detail(submit, identity, predecessor);
            if (!writer->append_detail(detail, error)) {
                runtime_recorder().mark_failed(error);
                history.remember(state, submit_no);
                return;
            }
            const uint64_t offset = submit_no - bundle_first;
            if (request.bundle_depth <= 64 || !offset || !(offset % 100) ||
                (!request.semantic_selector && submit_no + 1 == request.submit_no))
                log_capture_detail(detail);
        }
    }
    if (request.valid && !request.semantic_selector && !request.predecessor_path.empty() &&
        request.submit_no > 1 &&
        submit_no == request.submit_no - 1 && !request.predecessor_claimed.exchange(true)) {
        GpuCaptureFile predecessor;
        const GpuCaptureMetadata metadata = runtime_capture_metadata(submit_no);
        if (!capture_gpustate_submit(state, submit_no, metadata.width, metadata.height,
                                     metadata, predecessor, error) ||
            !write_gpu_capture(request.predecessor_path, predecessor, error)) {
            request.predecessor_failed.store(true);
            std::fprintf(stderr, "[timeline] predecessor submit %llu capture failed: %s\n",
                         static_cast<unsigned long long>(submit_no), error.c_str());
        } else {
            const GpuTimelineDetail detail = capture_detail(submit, request.predecessor_path, predecessor);
            if (!writer->append_detail(detail, error)) {
                runtime_recorder().mark_failed(error);
                history.remember(state, submit_no);
                return;
            }
            log_capture_detail(detail);
        }
    }
    if (!capture_endpoint || request.claimed.exchange(true)) {
        history.remember(state, submit_no);
        return;
    }
    const GpuCaptureMetadata metadata = runtime_capture_metadata(submit_no);

    GpuCaptureFile capture;
    if (!request.bundle_path.empty()) begin_runtime_capture_bundle();
    request.detail_submits_captured.fetch_add(1, std::memory_order_relaxed);
    g_timeline_detail_submits_captured.fetch_add(1, std::memory_order_relaxed);
    const auto capture_started = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[timeline] submit %llu detailed capture starting: semantic-draws=%zu "
                         "semantic-dispatches=%zu metadata-only=%s\n",
                 static_cast<unsigned long long>(submit_no), state.draws.size(),
                 state.dispatches.size(),
                 std::getenv("PROSPER_GPU_CAPTURE_METADATA_ONLY") ? "yes" : "no");
    if (!capture_gpustate_submit(state, submit_no, metadata.width, metadata.height,
                                 metadata, capture, error)) {
        std::fprintf(stderr, "[timeline] submit %llu detailed capture failed: %s\n",
                     static_cast<unsigned long long>(submit_no), error.c_str());
        history.remember(state, submit_no);
        if (request.exit_after_capture) {
            std::fprintf(stderr, "[timeline] selected capture failed; exiting nonzero as requested\n");
            close_gpu_timeline();
            std::fflush(nullptr);
            std::exit(2);
        }
        return;
    }
    const auto capture_realized = std::chrono::steady_clock::now();
    const uint64_t realization_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            capture_realized - capture_started).count());
    std::fprintf(stderr, "[timeline] submit %llu detailed capture realized in %llums: "
                         "draws=%zu dispatches=%zu operations=%zu blobs=%zu\n",
                 static_cast<unsigned long long>(submit_no),
                 static_cast<unsigned long long>(realization_ms), capture.draws.size(),
                 capture.computes.size(), capture.operations.size(), capture.blobs.size());
    if (gpu_capture_ds_seed_snapshot_available() &&
        !capture_referenced_gpu_ds_seeds(capture, error)) {
        std::fprintf(stderr, "[timeline] submit %llu DS checkpoint capture failed: %s\n",
                     static_cast<unsigned long long>(submit_no), error.c_str());
        history.remember(state, submit_no);
        if (request.exit_after_capture) {
            std::fprintf(stderr, "[timeline] selected capture failed; exiting nonzero as requested\n");
            close_gpu_timeline();
            std::fflush(nullptr);
            std::exit(2);
        }
        return;
    }
    if (!capture.ds_seeds.empty())
        std::fprintf(stderr, "[timeline] submit %llu retained %zu referenced DS checkpoint(s)\n",
                     static_cast<unsigned long long>(submit_no), capture.ds_seeds.size());
    if (!write_gpu_capture(request.path, capture, error)) {
        std::fprintf(stderr, "[timeline] submit %llu detailed capture write failed: %s\n",
                     static_cast<unsigned long long>(submit_no), error.c_str());
        history.remember(state, submit_no);
        if (request.exit_after_capture) {
            std::fprintf(stderr, "[timeline] selected capture failed; exiting nonzero as requested\n");
            close_gpu_timeline();
            std::fflush(nullptr);
            std::exit(2);
        }
        return;
    }
    const uint64_t total_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - capture_started).count());
    std::fprintf(stderr, "[timeline] submit %llu detailed capture written in %llums -> %s\n",
                 static_cast<unsigned long long>(submit_no),
                 static_cast<unsigned long long>(total_ms), request.path.c_str());
    GpuReplayFrame replay;
    GpuDependencyGraph graph;
    RuntimeCaptureBundle* requested_bundle = request.bundle_path.empty()
        ? nullptr : &runtime_capture_bundle();
    const bool endpoint_provenance_was_complete =
        !requested_bundle || requested_bundle->provenance.complete;
    if (materialize_gpu_replay(capture, replay, error) &&
        build_gpu_dependency_graph(replay, graph, error)) {
        for (const auto& leaf : graph.external_leaves) {
            if (leaf.access.resource_class != ResourceClass::Texture &&
                leaf.access.resource_class != ResourceClass::StorageImage) continue;
            GpuTimelineProducer producer;
            producer.consumer_submit_no = submit_no;
            producer.consumer_operation = leaf.consumer_operations.front();
            producer.future_writer_operation = leaf.first_future_writer;
            producer.resource_addr = leaf.access.addr;
            producer.resource_size = leaf.access.size;
            producer.resource_width = leaf.access.width;
            producer.resource_height = leaf.access.height;
            const RuntimeTargetLifetime lifetime = history.lifetime_image(
                leaf.access.addr, leaf.access.width, leaf.access.height);
            producer.history_window_first_submit_no = history.window_first_submit_no();
            producer.history_lower_bound_submit_no = history.lower_bound_submit_no;
            producer.lifetime_truncated = history.lifetime_truncated;
            producer.history_window_truncated = history.dropped_submits != 0;
            producer.history_write_count = lifetime.write_count;
            producer.history_submit_count = lifetime.submit_count;
            if (lifetime.first) {
                producer.first_writer_kind = GpuTimelineWriterKind::Graphics;
                producer.history_first_submit_no = lifetime.first->submit_no;
                producer.history_first_draw_index = lifetime.first->draw_index;
                producer.history_first_command_order = lifetime.first->command_order;
                producer.first_color_has_clear = lifetime.first->color_has_clear;
                producer.first_color_clear_word0 = lifetime.first->color_clear_word0;
                producer.first_color_clear_word1 = lifetime.first->color_clear_word1;
                producer.first_color_control = lifetime.first->color_control;
                producer.first_color_control_mode =
                    (lifetime.first->color_control >> 4) & 0x7u;
                producer.first_target_mask = lifetime.first->target_mask;
                producer.first_color_format = lifetime.first->color_format;
            }
            const RuntimeTargetWrite* match = lifetime.last
                ? lifetime.last : history.latest_image(
                    leaf.access.addr, leaf.access.width, leaf.access.height);
            producer.provenance = runtime_image_provenance(leaf.access, capture, history);
            if (match) {
                producer.resolved = true;
                producer.producer_submit_no = match->submit_no;
                producer.producer_draw_index = match->draw_index;
                producer.producer_command_order = match->command_order;
                producer.producer_target_addr = match->addr;
                producer.producer_width = match->width;
                producer.producer_height = match->height;
            }
            if (requested_bundle)
                gpu_timeline_observe_bundle_provenance(
                    requested_bundle->provenance, submit_no, producer.provenance,
                    leaf.first_future_writer);
            if (!writer->append_producer(producer, error)) {
                runtime_recorder().mark_failed(error);
                history.remember(state, submit_no);
                return;
            }
            const char* provenance = "unknown";
            switch (producer.provenance) {
                case GpuTimelineProducerProvenance::ProducerHistory:
                    provenance = "producer-history"; break;
                case GpuTimelineProducerProvenance::ExactRttSeed:
                    provenance = "exact-rtt-seed"; break;
                case GpuTimelineProducerProvenance::PhaseHistoryBounded:
                    provenance = "phase-history-bounded/unknown"; break;
                case GpuTimelineProducerProvenance::Unknown: break;
            }
            std::fprintf(stderr, "[timeline] temporal resource 0x%llx/%ux%u op=%u -> %s",
                         static_cast<unsigned long long>(producer.resource_addr),
                         producer.resource_width, producer.resource_height,
                         producer.consumer_operation, provenance);
            if (producer.resolved)
                std::fprintf(stderr, " submit=%llu draw=%llu order=%llu target=0x%llx/%ux%u",
                             static_cast<unsigned long long>(producer.producer_submit_no),
                             static_cast<unsigned long long>(producer.producer_draw_index),
                             static_cast<unsigned long long>(producer.producer_command_order),
                             static_cast<unsigned long long>(producer.producer_target_addr),
                             producer.producer_width, producer.producer_height);
            if (lifetime.first)
                std::fprintf(stderr, " lifetime=%llu..%llu submits=%llu writes=%llu "
                                     "lifetime-truncated=%s window-truncated=%s "
                                     "first-clear=%s mode=%u mask=0x%x fmt=%u",
                             static_cast<unsigned long long>(producer.history_first_submit_no),
                             static_cast<unsigned long long>(producer.producer_submit_no),
                             static_cast<unsigned long long>(producer.history_submit_count),
                             static_cast<unsigned long long>(producer.history_write_count),
                             producer.lifetime_truncated ? "yes" : "no",
                             producer.history_window_truncated ? "yes" : "no",
                             producer.first_color_has_clear ? "programmed" : "absent",
                             producer.first_color_control_mode, producer.first_target_mask,
                             producer.first_color_format);
            if (history.phase_bounded)
                std::fprintf(stderr, " history-lower-bound=%llu",
                             static_cast<unsigned long long>(
                                 producer.history_lower_bound_submit_no));
            std::fprintf(stderr, "\n");
        }
    } else {
        std::fprintf(stderr, "[timeline] dependency graph failed for submit %llu: %s\n",
                     static_cast<unsigned long long>(submit_no), error.c_str());
        if (history.phase_bounded && requested_bundle) {
            if (requested_bundle->provenance.complete)
                requested_bundle->provenance.first_incomplete_submit_no = submit_no;
            requested_bundle->provenance.complete = false;
            requested_bundle->provenance.graph_unavailable = true;
        }
        error.clear();
    }
    if (requested_bundle && endpoint_provenance_was_complete &&
        !requested_bundle->provenance.complete)
        request.bundle_provenance_failures.fetch_add(1, std::memory_order_relaxed);
    const bool predecessor_requested = !request.semantic_selector &&
        !request.predecessor_path.empty() && request.submit_no > 1;
    bool requested_artifacts_written = !predecessor_requested ||
        (request.predecessor_claimed.load() && !request.predecessor_failed.load());
    if (!request.bundle_path.empty()) {
        RuntimeCaptureBundle& state = runtime_capture_bundle();
        GpuCaptureBundle& bundle = state.bundle;
        if (!state.provenance.complete) {
            state.failed = true;
            if (state.provenance.bounded_unknown_leaf_count)
                error = "phase-bounded bundle submit " + std::to_string(
                    state.provenance.first_incomplete_submit_no) + " has " +
                    std::to_string(state.provenance.bounded_unknown_leaf_count) +
                    " unresolved temporal image dependency/dependencies";
            else
                error = "phase-bounded dependency graph unavailable at bundle submit " +
                    std::to_string(state.provenance.first_incomplete_submit_no) +
                    "; temporal closure is unknown";
            std::fprintf(stderr,
                         "[timeline] capture bundle finalization refused: %s; standalone capsule "
                         "remains available at %s\n",
                         error.c_str(), request.path.c_str());
        } else if (state.failed) {
            error = "capture bundle has a failed or missing predecessor submit";
        } else if (state.budget_exhausted) {
            error = "capture bundle unique-byte budget was exhausted before the selected submit";
        }
        const bool phase_bundle = history.phase_bounded;
        std::vector<GpuCaptureDsSeed> standalone_ds;
        RuntimeCaptureBundle::BoundaryDs endpoint_boundary;
        bool endpoint_boundary_ok = true;
        bool captured_endpoint_boundary = false;
        if (phase_bundle) {
            standalone_ds = std::move(capture.ds_seeds);
            endpoint_boundary.submit_no = submit_no;
            if (state.boundary_ds.empty()) {
                captured_endpoint_boundary = true;
                endpoint_boundary_ok = snapshot_runtime_bundle_boundary_ds(
                    capture, submit_no, request.bundle_max_unique_bytes,
                    endpoint_boundary, error);
            }
        }
        const bool appended = !state.failed && !state.budget_exhausted &&
            endpoint_boundary_ok && append_runtime_capture_bundle(
                capture, request.bundle_max_unique_bytes, error);
        if (phase_bundle) capture.ds_seeds = std::move(standalone_ds);
        if (appended && captured_endpoint_boundary) {
            state.boundary_ds_bytes += endpoint_boundary.bytes;
            state.boundary_ds.push_back(std::move(endpoint_boundary));
        }
        if (!appended || !install_runtime_bundle_boundary_ds(error) ||
            !compact_gpu_capture_bundle(bundle, error) ||
            !runtime_capture_bundle_within_budget(request.bundle_max_unique_bytes, error) ||
            !write_gpu_capture_bundle(request.bundle_path, bundle, error)) {
            requested_artifacts_written = false;
            std::fprintf(stderr, "[timeline] capture bundle write failed: %s\n", error.c_str());
        } else {
            request.bundle_submits_captured.fetch_add(1, std::memory_order_relaxed);
            const uint64_t unique_bytes = gpu_capture_bundle_unique_bytes(bundle);
            const GpuCaptureBundleStats stats = gpu_capture_bundle_stats(bundle);
            const uint64_t capture_ms = state.started ? static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - state.started_at).count()) : 0;
            std::fprintf(stderr, "[timeline] capture bundle submits=%zu logical=%llu unique=%llu "
                                 "ratio=%.3f resources=%zu refs=%llu exact-reuse=%llu "
                                 "resource-logical=%llu resource-unique=%llu manifest-unique=%llu "
                                 "guest-copied=%llu capture-ms=%llu -> %s\n",
                         bundle.submits.size(), static_cast<unsigned long long>(bundle.logical_bytes),
                         static_cast<unsigned long long>(unique_bytes),
                         bundle.logical_bytes ? static_cast<double>(unique_bytes) / bundle.logical_bytes : 0.0,
                         bundle.resources.size(),
                         static_cast<unsigned long long>(stats.resource_reference_count),
                         static_cast<unsigned long long>(stats.exact_reuse_count),
                         static_cast<unsigned long long>(stats.resource_logical_bytes),
                         static_cast<unsigned long long>(stats.resource_unique_bytes),
                         static_cast<unsigned long long>(stats.manifest_unique_bytes),
                         static_cast<unsigned long long>(state.captured_resource_bytes),
                         static_cast<unsigned long long>(capture_ms),
                         request.bundle_path.c_str());
        }
    }
    const GpuTimelineDetail detail = capture_detail(submit, request.path, capture);
    if (!writer->append_detail(detail, error)) {
        runtime_recorder().mark_failed(error);
        history.remember(state, submit_no);
        return;
    }
    log_capture_detail(detail);
    history.remember(state, submit_no);
    if (request.exit_after_capture) {
        std::fprintf(stderr, requested_artifacts_written
            ? "[timeline] selected capture complete; exiting as requested\n"
            : "[timeline] one or more requested capture artifacts failed; exiting nonzero\n");
        close_gpu_timeline();
        std::fflush(nullptr);
        std::exit(requested_artifacts_written ? 0 : 2);
    }
}

void record_gpu_timeline_present(uint64_t present_count, int buffer_index, int64_t flip_arg,
                                 uint32_t width, uint32_t height,
                                 uint64_t source_flip_seq) {
    // Latched so an automatic gate that never fired can report what the run actually reached rather
    // than only what was asked for ("you asked for present 5000; the run reached 812"). Two relaxed
    // atomics against the cost of a whole flip.
    g_presents_observed.fetch_add(1, std::memory_order_relaxed);
    g_last_present_count.store(present_count, std::memory_order_relaxed);
    // A remote controller can create this file only after a lightweight screenshot proves the title
    // is in the desired phase. Polling stays entirely absent from normal runs; when configured, the
    // file and this log line independently prove the lever moved before the existing F9 state machine
    // captures the following complete frame.
    capture_bundle_trigger_file_on_present(present_count);
    // Headless/automated equivalent of prosper-app's F9 grab. A known present checkpoint can arm the
    // same complete-frame bundle without an SDL window or synthetic key event, which is essential for
    // long scripted bring-up routes. This retains F9's exact boundary semantics: the matching present
    // starts the window and the following present closes it. Parse strictly and remain inert unless both
    // variables are present; a malformed threshold must never unexpectedly begin a heavyweight capture.
    struct ScheduledBundleConfig {
        std::string path;
        uint64_t present = 0;
        uint32_t max_mb = 0;
        bool valid = false;
    };
    static const ScheduledBundleConfig scheduled = [] {
        ScheduledBundleConfig config;
        const char* path = std::getenv("PROSPER_CAPTURE_BUNDLE");
        const char* at = std::getenv("PROSPER_CAPTURE_BUNDLE_AT_PRESENT");
        if (path && *path && at && *at) {
            if (automatic_capture_bundle_gate_conflicts(
                    "PROSPER_CAPTURE_BUNDLE_AT_PRESENT"))
                return config;
            char* end = nullptr;
            errno = 0;
            const uint64_t wanted = std::strtoull(at, &end, 0);
            if (!errno && end != at && end && !*end) {
                config.path = path;
                config.present = wanted;
                config.valid = true;
                config.max_mb = resolve_capture_bundle_max_mb();
            }
        }
        return config;
    }();
    static std::atomic<bool> scheduled_fired{false};
    if (scheduled.valid && present_count >= scheduled.present &&
        !scheduled_fired.exchange(true, std::memory_order_acq_rel)) {
        g_automatic_capture_gate_fired[kGateAtPresent].store(true, std::memory_order_release);
        const auto request = request_interactive_capture_bundle(scheduled.path, scheduled.max_mb);
        if (!request.accepted)
            std::fprintf(stderr, "[grab] scheduled capture rejected: %s\n", request.error.c_str());
        else {
            const auto& replaced = request.replaced_path;
            std::fprintf(stderr,
                         "[grab] scheduled whole-frame capture armed at present %llu; target path %s\n",
                         static_cast<unsigned long long>(present_count), scheduled.path.c_str());
            if (!replaced.empty())
                std::fprintf(stderr,
                             "[grab] this arm replaced an armed capture that had not started; it will "
                             "never report: %s\n", replaced.c_str());
        }
    }
    interactive_frame_bundle_on_present(present_count, source_flip_seq);
    static const bool requested = [] {
        const char* path = std::getenv("PROSPER_GPU_TIMELINE");
        return path && *path;
    }();
    if (!requested) return;
    GpuTimelineWriter* writer = runtime_recorder().get();
    if (!writer) return;
    GpuTimelinePresent present;
    present.present_count = present_count;
    present.latest_submit_no = g_active_submit_no.load(std::memory_order_acquire);
    present.buffer_index = buffer_index;
    present.flip_arg = flip_arg;
    present.width = width;
    present.height = height;
    std::string error;
    if (!writer->append_present(present, error)) runtime_recorder().mark_failed(error);
}

void flush_gpu_timeline() {
    static const bool requested = [] {
        const char* path = std::getenv("PROSPER_GPU_TIMELINE");
        return path && *path;
    }();
    if (!requested) return;
    GpuTimelineWriter* writer = runtime_recorder().get();
    if (!writer) return;
    std::string error;
    if (!writer->flush(error)) runtime_recorder().mark_failed(error);
}

void close_gpu_timeline() {
    static const bool requested = [] {
        const char* path = std::getenv("PROSPER_GPU_TIMELINE");
        return path && *path;
    }();
    if (requested) runtime_recorder().close();
}

} // namespace prosper::gpu
