#include "host/platform/cache_directory.hpp"

#include <cstdlib>

namespace prosper::host {
namespace {
std::filesystem::path named_by(const char* variable) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): launch-environment read; no concurrent edits.
    const char* const value = std::getenv(variable);
    return value ? std::filesystem::path(value) : std::filesystem::path();
}
}   // namespace

std::filesystem::path cache_directory() {
#ifdef _WIN32
    const std::filesystem::path base = named_by("LOCALAPPDATA");
#else
    std::filesystem::path base = named_by("XDG_CACHE_HOME");
    if (base.empty())
        if (const auto home = named_by("HOME"); !home.empty()) base = home / ".cache";
#endif
    return base.empty() ? base : base / "prosper";
}
}   // namespace prosper::host
