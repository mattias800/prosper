// Where this user's caches live: %LOCALAPPDATA%\prosper on Windows, $XDG_CACHE_HOME/prosper or
// ~/.cache/prosper elsewhere. Empty where the host names no such place.
#pragma once

#include <filesystem>

namespace prosper::host {
std::filesystem::path cache_directory();
}
