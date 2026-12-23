// capture_directory.hpp -- a new directory for one run's shader records.
#pragma once

#include <string>

namespace prosper::gpu {

// Creates `<root>/<prefix>_<UTC date>-<time>Z_<n>` and returns its path. An empty `root` is
// PROSPER_CAPTURE_DIR, or the working directory. On failure returns "" and puts the path and the
// system's reason in `error`.
std::string create_capture_directory(const std::string& root, const char* prefix,
                                     std::string& error);

}   // namespace prosper::gpu
