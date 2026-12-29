#include "hle/fs/save_search.hpp"

#include <algorithm>
#include <compare>

namespace prosper {

bool save_name_matches(std::string_view pattern, std::string_view name) {
    size_t p = 0, n = 0;
    // Where the last '%' stands, and the first character it does not cover yet.
    size_t any = std::string_view::npos, resume = 0;
    while (n < name.size()) {
        if (p < pattern.size() && pattern[p] == '%') {
            any = p++;
            resume = n;
        } else if (p < pattern.size() && (pattern[p] == '_' || pattern[p] == name[n])) {
            ++p;
            ++n;
        } else if (any != std::string_view::npos) {
            p = any + 1;
            n = ++resume;
        } else {
            return false;
        }
    }
    return pattern.find_first_not_of('%', p) == std::string_view::npos;
}

void sort_saves(std::vector<FoundSave>& saves, uint32_t key, bool descending) {
    const auto order = [&](const FoundSave& a, const FoundSave& b) -> std::weak_ordering {
        switch (static_cast<SaveSortKey>(key)) {
            case SaveSortKey::UserParam: return a.param.user_param <=> b.param.user_param;
            case SaveSortKey::Blocks: return a.capacity.blocks <=> b.capacity.blocks;
            case SaveSortKey::Mtime: return a.param.mtime <=> b.param.mtime;
            case SaveSortKey::FreeBlocks: return a.capacity.free_blocks <=> b.capacity.free_blocks;
            case SaveSortKey::DirName: break;
        }
        return a.name <=> b.name;
    };
    std::ranges::stable_sort(saves, [&](const FoundSave& a, const FoundSave& b) {
        return std::is_lt(descending ? order(b, a) : order(a, b));
    });
}

}   // namespace prosper
