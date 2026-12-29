// save_search.hpp -- which of a title's saves sceSaveDataDirNameSearch reports, and in what order.
#pragma once

#include "hle/fs/save_capacity.hpp"
#include "hle/fs/save_param.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace prosper {

// The search condition's dirName is a pattern: '%' stands for any run of characters, '_' for one.
// The games of the RE Engine look for "SAVESERVICE-LINE-0-%".
bool save_name_matches(std::string_view pattern, std::string_view name);

struct FoundSave {
    std::string name;
    SaveDataParam param;
    SaveCapacity capacity;
};

// SceSaveDataSortKey and SceSaveDataSortOrder.
enum class SaveSortKey : uint32_t {
    DirName = 0,
    UserParam = 1,
    Blocks = 2,
    Mtime = 3,
    FreeBlocks = 5
};
void sort_saves(std::vector<FoundSave>& saves, uint32_t key, bool descending);

}   // namespace prosper
