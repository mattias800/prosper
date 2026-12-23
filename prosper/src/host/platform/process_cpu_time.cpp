#include "host/platform/process_cpu_time.hpp"

#include <cerrno>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/resource.h>
#endif

namespace prosper::host {

#ifdef _WIN32
int read_process_cpu_time(ProcessCpuTime& out) {
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) return EINVAL;
    const auto ns = [](const FILETIME& t) {   // counted in 100 ns units
        return ((uint64_t)t.dwHighDateTime << 32 | t.dwLowDateTime) * 100ull;
    };
    out = {ns(user), ns(kernel)};
    return 0;
}
#else
int read_process_cpu_time(ProcessCpuTime& out) {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) return errno ? errno : EINVAL;
    const auto ns = [](const timeval& t) {
        return (uint64_t)t.tv_sec * 1'000'000'000ull + (uint64_t)t.tv_usec * 1'000ull;
    };
    out = {ns(usage.ru_utime), ns(usage.ru_stime)};
    return 0;
}
#endif

}  // namespace prosper::host
