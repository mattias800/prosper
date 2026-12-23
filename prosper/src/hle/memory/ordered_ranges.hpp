// ordered_ranges.hpp -- lookup in a table of address ranges kept in order of their start.
#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>

namespace prosper {

// The last entry that starts at or below `at`, or end(). In a table without overlaps it is the only
// one that can hold `at`; the caller still checks that it does.
template <typename Table, typename Start>
auto holding_entry(Table& table, uint64_t at, Start start) {
    const auto after =
        std::upper_bound(table.begin(), table.end(), at,
                         [&](uint64_t value, const auto& entry) { return value < entry.*start; });
    return after == table.begin() ? table.end() : std::prev(after);
}

}   // namespace prosper
