#include "shared/live/image_compares.hpp"

#include "diagnostics/exit_census.hpp"
#include "gpu/diagnostics/recent_guest_writes.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace prosper::frontend {
namespace {

struct Row {
    ImageCompare first;
    uint64_t times = 0, bytes = 0, unchanged = 0, no_watch = 0, written = 0;
    std::string writer;   // of the bytes, once the image has been compared often
};
struct Census {
    std::mutex mutex;
    std::map<uint64_t, Row> rows;   // by address
};

void print(Census& census) {
    const std::scoped_lock lock(census.mutex);
    std::vector<Row> rows;
    uint64_t times = 0, bytes = 0;
    for (const auto& [address, row] : census.rows) {
        rows.push_back(row);
        times += row.times, bytes += row.bytes;
    }
    if (rows.empty()) return;
    std::ranges::sort(rows, std::ranges::greater{}, &Row::bytes);
    std::fprintf(
        stderr,
        "[image-compares] %llu kept images were compared with guest memory: %llu MiB; most "
        "bytes first:\n",
        static_cast<unsigned long long>(times), static_cast<unsigned long long>(bytes >> 20));
    for (size_t i = 0; i < std::min<size_t>(rows.size(), 12); ++i) {
        const Row& row = rows[i];
        std::fprintf(stderr,
                     "[image-compares]   image 0x%llx %ux%ux%u %s, %llu KiB: %llu times, %llu "
                     "unchanged; %llu without a write watch, %llu with a watch that saw a write; "
                     "last written: %s\n",
                     static_cast<unsigned long long>(row.first.address), row.first.width,
                     row.first.height, row.first.depth, row.first.storage ? "stored to" : "sampled",
                     static_cast<unsigned long long>(row.first.bytes >> 10),
                     static_cast<unsigned long long>(row.times),
                     static_cast<unsigned long long>(row.unchanged),
                     static_cast<unsigned long long>(row.no_watch),
                     static_cast<unsigned long long>(row.written),
                     row.writer.empty() ? "not looked up" : row.writer.c_str());
    }
}

Census& census() {
    static auto* const all = [] {
        auto* made = new Census;   // read by an exit report, so never destroyed
        prosper::diagnostics::register_census(nullptr, [made] {
            print(*made);
            return true;
        });
        return made;
    }();
    return *all;
}

}   // namespace

void note_image_compare(const ImageCompare& compare) {
    Census& all = census();
    const std::scoped_lock lock(all.mutex);
    if (all.rows.size() >= 4096 && !all.rows.contains(compare.address)) return;
    Row& row = all.rows[compare.address];
    if (!row.times++) row.first = compare;
    constexpr uint64_t kSettled = 50;
    if (row.times == kSettled)
        row.writer = prosper::gpu::describe_recent_guest_write(compare.address, compare.bytes);
    row.bytes += compare.bytes;
    row.unchanged += compare.unchanged;
    row.no_watch += compare.watch == 'n';
    row.written += compare.watch == 'd';
}

}   // namespace prosper::frontend
