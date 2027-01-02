// The store of this process: where it lives, when it may be used, and what it says at exit.
#include "gpu/execute/translation_store.hpp"

#include "build_revision.hpp"
#include "diagnostics/env_cache.hpp"
#include "diagnostics/exit_census.hpp"
#include "gpu/recompiler/float64_support.hpp"
#include "gpu/recompiler/rdna2_arbitrary_placeholder_observation.hpp"
#include "gpu/recompiler/rdna2_missing_register_reads.hpp"
#include "host/platform/cache_directory.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace prosper::gpu {
namespace {

// A dozen large titles (Sifu: 130 MiB). A file of another build is never read again.
constexpr uint64_t kMostBytesKept = 2ull << 30;

// Settings that change what the translator makes, or that want to see it happen. A run with one of
// them translates for itself. A test holds this against the translator's sources.
constexpr std::array<const char*, 24> kReadByTranslations = {
    "PROSPER_CBUFLOG",
    "PROSPER_CFG_TRIP_BOUND",
    "PROSPER_CFG_TRIP_BOUND_ORDINAL",
    "PROSPER_CFG_TRIP_BOUND_PHASE",
    "PROSPER_CFG_TRIP_BOUND_PROGRAM",
    "PROSPER_DBG",
    "PROSPER_DBG_PROGRAM",
    "PROSPER_DISPATCH_SWITCH",
    "PROSPER_FORCE_LAYER",
    "PROSPER_FORCE_W",
    "PROSPER_FRAGMENT_COMPILE_CASE_DIR",
    "PROSPER_FS_TAP",
    "PROSPER_GFXLOG",
    "PROSPER_GTA5_SBUFFER_ACCEPT",
    "PROSPER_GTA5_SBUFFER_REJECT",
    "PROSPER_MIMG_SOFT",
    "PROSPER_NO_DEAD_VARYING_ELIM",
    "PROSPER_NO_NATIVE_SINGLE_LAYER_ARRAY_STORAGE",
    "PROSPER_NO_SHADER_CACHE",
    "PROSPER_NO_UNNORMALIZED_COORD_NORMALIZE",
    "PROSPER_PROLOGLOG",
    "PROSPER_RECORD_COMPILES",
    "PROSPER_SHADER_TAP",
    "PROSPER_VCC_SCALAR_DATA_MERGE",
};

struct Process {
    std::unique_ptr<TranslationStore> store;
    size_t at_start = 0;
    bool verify = false;
    std::atomic<uint64_t> read{0}, saved_us{0}, added{0}, compared{0}, differed{0};
};
Process& process() {
    static auto* const state = new Process;   // the exit report reads it
    return *state;
}

// The oldest go until the rest, without `keep`, fits.
void forget_old_files(const std::filesystem::path& directory, const std::filesystem::path& keep) {
    struct Old {
        std::filesystem::file_time_type used;
        std::filesystem::path path;
        uint64_t bytes;
    };
    std::vector<Old> files;
    std::error_code error;
    for (std::filesystem::directory_iterator at(directory, error), end; !error && at != end;
         at.increment(error)) {
        std::error_code each;
        if (at->path().extension() != ".translations" || at->path() == keep) continue;
        const auto used = at->last_write_time(each);
        const auto bytes = at->file_size(each);
        if (!each) files.push_back({used, at->path(), bytes});
    }
    std::ranges::sort(files, std::ranges::greater{}, &Old::used);
    uint64_t total = 0;
    for (const Old& file : files) {
        total += file.bytes;
        if (total > kMostBytesKept) std::filesystem::remove(file.path, error);
    }
}

bool print_report() {
    const Process& state = process();
    if (!state.store) return false;
    std::fprintf(stderr,
                 "[translations] %zu kept from earlier runs; %llu read, which saved %.1f s of "
                 "translating; %llu added\n",
                 state.at_start, static_cast<unsigned long long>(state.read.load()),
                 static_cast<double>(state.saved_us.load()) / 1e6,
                 static_cast<unsigned long long>(state.added.load()));
    if (state.verify)
        std::fprintf(stderr,
                     "[translations]   compared %llu with a new translation, %llu differed\n",
                     static_cast<unsigned long long>(state.compared.load()),
                     static_cast<unsigned long long>(state.differed.load()));
    return true;
}

}   // namespace

std::span<const char* const> settings_read_by_translations() {
    return kReadByTranslations;
}

void open_translation_store(const std::string& title) {
    Process& state = process();
    if (state.store || title.empty()) return;
    for (const char* const name : kReadByTranslations)
        // NOLINTNEXTLINE(concurrency-mt-unsafe): launch-environment read
        if (std::getenv(name)) {
            std::fprintf(stderr, "[translations] not kept: %s is set\n", name);
            return;
        }
    const auto base = host::cache_directory();
    const std::string source = embedded_build_source_identity();
    const bool unnamed = source.empty() || source == "unknown";   // another build would share it
    if (base.empty() || unnamed) {
        std::fprintf(stderr, "[translations] not kept: no %s\n",
                     base.empty() ? "cache directory" : "build identity");
        return;
    }
    uint64_t name = 0xcbf29ce484222325ull;
    for (const char c : source) name = (name ^ static_cast<uint8_t>(c)) * 0x100000001b3ull;
    char file[64];
    std::snprintf(file, sizeof file, "-%016llx.translations",
                  static_cast<unsigned long long>(name));
    const auto directory = base / "translations";
    const auto path = directory / (title + file);
    forget_old_files(directory, path);
    state.store = TranslationStore::open(
        path, {reinterpret_cast<const uint8_t*>(source.data()), source.size()});
    if (!state.store) {
        std::fprintf(stderr, "[translations] not kept: the file cannot be written\n");
        return;
    }
    // NOLINTNEXTLINE(concurrency-mt-unsafe): launch-environment read
    state.verify = PROSPER_ENV_ON("PROSPER_VERIFY_TRANSLATIONS");
    state.at_start = state.store->entries();
    // By this the files of titles that nobody starts any more are found.
    std::error_code ignored;
    std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ignored);
    std::fprintf(stderr, "[translations] %zu kept from earlier runs\n", state.at_start);
    diagnostics::register_census(nullptr, print_report);
}

namespace detail {

std::optional<std::vector<uint32_t>>
take_stored(const ShaderCompileKey& key, uint64_t program_address, std::vector<uint8_t>& bytes) {
    Process& state = process();
    if (!state.store) return std::nullopt;
    bytes = translation_key_bytes(key);
    if (bytes.empty()) return std::nullopt;
    bytes.push_back(float64_admitted() ? 1 : 0);   // the one device fact that is not in the key
    auto entry = state.store->find(bytes);
    if (!entry) return std::nullopt;
    state.read.fetch_add(1, std::memory_order_relaxed);
    state.saved_us.fetch_add(static_cast<uint64_t>(entry->translate_ms * 1000.0),
                             std::memory_order_relaxed);
    observe_arbitrary_placeholder_check();
    if (!state.verify)
        for (const TranslationReport& report : translation_reports(entry->reports))
            report_translation(program_address, report);
    return std::move(entry->module);
}

bool verifies_stored() {
    return process().verify;
}

void compare_stored(uint64_t program_address, std::span<const uint32_t> stored,
                    std::span<const uint32_t> made) {
    Process& state = process();
    state.compared.fetch_add(1, std::memory_order_relaxed);
    if (std::ranges::equal(stored, made)) return;
    state.differed.fetch_add(1, std::memory_order_relaxed);
    std::fprintf(stderr,
                 "[perf-alarm] rule=stored-translation-differs program=0x%llx stored_words=%zu "
                 "made_words=%zu: something that is not in the key decides this module\n",
                 static_cast<unsigned long long>(program_address), stored.size(), made.size());
}

void keep_translation(std::span<const uint8_t> bytes, std::span<const uint32_t> module,
                      const TranslationReportCapture& said, double translate_ms) {
    Process& state = process();
    if (!state.store || bytes.empty() || module.empty()) return;
    state.store->add(bytes, module, translation_report_bytes(said.reports()), translate_ms);
    state.added.fetch_add(1, std::memory_order_relaxed);
}

double milliseconds_now() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}   // namespace detail
}   // namespace prosper::gpu
