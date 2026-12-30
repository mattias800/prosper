// Host allocator settings for a process that renders. Call once, early in main.
#pragma once

namespace prosper::host {

// Freed memory stays with the process, so the buffers that every frame allocates and frees again do
// not page-fault each time. Returns false where the C library has no such setting (only glibc's is
// known), or when PROSPER_NO_ALLOCATOR_TUNING is set.
bool keep_freed_memory();

}   // namespace prosper::host
