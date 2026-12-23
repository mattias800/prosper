#include "gpu/diagnostics/capture_directory.hpp"

#include "diagnostics/env_cache.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>

namespace prosper::gpu {

std::string create_capture_directory(const std::string& root, const char* prefix,
                                     std::string& error) {
    std::string base = root;
    if (base.empty()) {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): read once; nothing sets it at run time.
        const char* capture = PROSPER_ENV_VALUE("PROSPER_CAPTURE_DIR");
        base = capture && *capture ? capture : ".";
    }
    // UTC from std::chrono's calendar: no localtime (not thread-safe) and no platform #if.
    const auto now = std::chrono::system_clock::now();
    const auto day = std::chrono::floor<std::chrono::days>(now);
    const std::chrono::year_month_day ymd{day};
    const std::chrono::hh_mm_ss hms{std::chrono::floor<std::chrono::seconds>(now - day)};
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::high_resolution_clock::now().time_since_epoch())
                        .count();
    char stamp[64];
    std::snprintf(stamp, sizeof stamp, "_%04d%02u%02u-%02d%02d%02dZ_%06llu",
                  static_cast<int>(ymd.year()), static_cast<unsigned>(ymd.month()),
                  static_cast<unsigned>(ymd.day()), static_cast<int>(hms.hours().count()),
                  static_cast<int>(hms.minutes().count()), static_cast<int>(hms.seconds().count()),
                  static_cast<unsigned long long>(ns % 1000000));
    const std::filesystem::path dir = std::filesystem::path(base) / (std::string(prefix) + stamp);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (!ec) return dir.string();
    error = dir.string() + " (" + ec.message() + ")";
    return {};
}

}   // namespace prosper::gpu
