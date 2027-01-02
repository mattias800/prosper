// flock(2) on an open descriptor: a lock on the whole file, held by the open file description.
#pragma once

namespace prosper::host {

enum class FileLock { Shared, Exclusive, Release };

// 0, or -1 with errno set. With `wait` false a lock that is held elsewhere is EWOULDBLOCK at once.
int lock_open_file(int descriptor, FileLock lock, bool wait);

}   // namespace prosper::host
