#include "gpu/pm4/register_watch.hpp"

#include "diagnostics/env_cache.hpp"
#include "gpu/pm4/command_processor.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace prosper::gpu {

std::vector<RegWatchEntry> parse_reg_watch(const char* setting) {
    std::vector<RegWatchEntry> entries;
    if (!setting || !*setting) return entries;
    const std::string text(setting);
    size_t start = 0;
    while (start <= text.size()) {
        const size_t comma = text.find(',', start);
        std::string item =
            text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        start = comma == std::string::npos ? text.size() + 1 : comma + 1;
        // Trim surrounding spaces so a human-written list stays forgiving.
        while (!item.empty() && std::isspace(static_cast<unsigned char>(item.front())))
            item.erase(item.begin());
        while (!item.empty() && std::isspace(static_cast<unsigned char>(item.back())))
            item.pop_back();
        if (item.empty()) continue;
        RegWatchEntry entry;
        const size_t colon = item.find(':');
        if (colon != std::string::npos) {
            const std::string cls = item.substr(0, colon);
            if (cls == "Cx" || cls == "cx")
                entry.reg_class = RegClass::Cx;
            else if (cls == "Sh" || cls == "sh")
                entry.reg_class = RegClass::Sh;
            else if (cls == "Uc" || cls == "uc")
                entry.reg_class = RegClass::Uc;
            else
                continue;   // unknown class: skip this entry, keep the rest of the list
            item = item.substr(colon + 1);
            if (item.empty()) continue;
        }
        if (item == "*") {
            // Whole-class watch; only meaningful with an explicit class prefix (a bare "*" would
            // not say which file to watch, so it is skipped like any other unparsable entry).
            if (colon == std::string::npos) continue;
            entry.all_offsets = true;
            if (std::find(entries.begin(), entries.end(), entry) == entries.end())
                entries.push_back(entry);
            continue;
        }
        char* end = nullptr;
        errno = 0;
        const unsigned long parsed = std::strtoul(item.c_str(), &end, 0);
        if (errno || !end || *end || parsed > 0xFFFFFFFFul) continue;
        entry.offset = static_cast<uint32_t>(parsed);
        if (std::find(entries.begin(), entries.end(), entry) == entries.end())
            entries.push_back(entry);
    }
    return entries;
}

namespace {
const std::vector<RegWatchEntry>& reg_watch_entries() {
    static const std::vector<RegWatchEntry> entries =
        // NOLINTNEXTLINE(concurrency-mt-unsafe): read once; nothing changes the environment.
        parse_reg_watch(PROSPER_ENV_VALUE("PROSPER_REGWATCH"));
    return entries;
}
}   // namespace

// One line per watched write. `values`/`count` describe a direct multi-register span so a watched
// offset inside a larger SET_*_REG range still reports the dword that actually landed on it.
void reg_watch_report(RegClass reg_class, uint32_t offset, uint32_t value, uint32_t count,
                      const uint32_t* values, const char* path, uint64_t command_order) {
    const auto& entries = reg_watch_entries();
    if (entries.empty()) return;
    for (const auto& entry : entries) {
        if (entry.reg_class != reg_class) continue;
        // A whole-class watch reports every offset of the reported span; a single-offset watch
        // reports only its own dword within that span.
        const uint32_t span = count ? count : 1u;
        const uint32_t first = entry.all_offsets ? 0u : entry.offset - offset;
        if (!entry.all_offsets && (entry.offset < offset || entry.offset >= offset + span))
            continue;
        for (uint32_t index = first; index < (entry.all_offsets ? span : first + 1u); ++index) {
            const uint32_t written = values && index < count ? values[index] : value;
            static std::atomic<int> emitted{0};
            if (emitted.fetch_add(1) >= 400000) return;
            const char* cn = reg_class == RegClass::Cx   ? "Cx"
                             : reg_class == RegClass::Sh ? "Sh"
                                                         : "Uc";
            std::fprintf(
                stderr, "[regwatch] class=%s off=0x%x val=0x%08x path=%s span=0x%x+%u order=%llu\n",
                cn, offset + index, written, path, offset, count,
                static_cast<unsigned long long>(command_order));
        }
    }
}

}   // namespace prosper::gpu
