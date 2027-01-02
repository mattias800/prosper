#include "host/platform/file_lock.hpp"

#include <cerrno>

#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <sys/file.h>
#endif

namespace prosper::host {

#ifdef _WIN32

int lock_open_file(int descriptor, FileLock lock, bool wait) {
    const intptr_t raw = ::_get_osfhandle(descriptor);
    if (raw == -1) {
        errno = EBADF;
        return -1;
    }
    const auto file = reinterpret_cast<HANDLE>(raw);
    // One byte far past any file's end: Windows locks also stop reads and writes, flock's do not.
    OVERLAPPED place{};
    place.Offset = 0xfffffffe;
    place.OffsetHigh = 0x7fffffff;
    // flock replaces the lock that the descriptor holds; LockFileEx would wait for it.
    ::UnlockFileEx(file, 0, 1, 0, &place);
    if (lock == FileLock::Release) return 0;
    const DWORD flags = (lock == FileLock::Exclusive ? LOCKFILE_EXCLUSIVE_LOCK : 0) |
                        (wait ? 0 : LOCKFILE_FAIL_IMMEDIATELY);
    if (::LockFileEx(file, flags, 0, 1, 0, &place)) return 0;
    errno = ::GetLastError() == ERROR_LOCK_VIOLATION ? EWOULDBLOCK : EINVAL;
    return -1;
}

#else

int lock_open_file(int descriptor, FileLock lock, bool wait) {
    const int kind = lock == FileLock::Release  ? LOCK_UN
                     : lock == FileLock::Shared ? LOCK_SH
                                                : LOCK_EX;
    int result = 0;
    do result = ::flock(descriptor, kind | (wait ? 0 : LOCK_NB));
    while (result < 0 && errno == EINTR);
    return result;
}

#endif

}   // namespace prosper::host
