#include "shared/live/renderer_cpu_copies.hpp"

#include "diagnostics/exit_census.hpp"
#include "shared/live/live_target_format.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace prosper::frontend {
namespace {

struct Row {
    std::string what;
    uint64_t times = 0, bytes = 0, nanoseconds = 0;
};
struct Census {
    std::mutex mutex;
    std::map<std::pair<uint64_t, uint64_t>, Row> rows;   // by program (0: a draw) and address
};

void print(Census& census) {
    const std::scoped_lock lock(census.mutex);
    std::vector<Row> rows;
    uint64_t times = 0, bytes = 0, nanoseconds = 0;
    for (const auto& [key, row] : census.rows) {
        rows.push_back(row);
        times += row.times, bytes += row.bytes, nanoseconds += row.nanoseconds;
    }
    if (rows.empty()) return;
    std::ranges::sort(rows, std::ranges::greater{}, &Row::nanoseconds);
    std::fprintf(stderr,
                 "[renderer-cpu-copies] %llu renderer images came through the CPU: %.1f s, %llu MiB; "
                 "costliest first:\n",
                 static_cast<unsigned long long>(times), static_cast<double>(nanoseconds) / 1e9,
                 static_cast<unsigned long long>(bytes >> 20));
    for (size_t i = 0; i < std::min<size_t>(rows.size(), 12); ++i)
        std::fprintf(stderr, "[renderer-cpu-copies]   %llu times, %.2f s, %llu MiB: %s\n",
                     static_cast<unsigned long long>(rows[i].times),
                     static_cast<double>(rows[i].nanoseconds) / 1e9,
                     static_cast<unsigned long long>(rows[i].bytes >> 20), rows[i].what.c_str());
}

struct Reader {
    uint64_t program = 0, view = 0;
    const char* use = nullptr;
};
thread_local Reader t_reader;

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

// Returns the row's text when this is its first time.
template <class Describe>
std::string add(uint64_t program, uint64_t address, uint64_t bytes, std::chrono::nanoseconds took,
                const Describe& describe) {
    Census& all = census();
    const std::scoped_lock lock(all.mutex);
    if (all.rows.size() >= 1024 && !all.rows.contains({program, address})) return {};
    Row& row = all.rows[{program, address}];
    row.bytes += bytes;
    row.nanoseconds += static_cast<uint64_t>(took.count());
    if (row.times++) return {};
    return row.what = describe();
}

}   // namespace

void note_renderer_image_cpu_copy(const prosper::gpu::ShaderResource& view,
                                  const prosper::gpu::LiveTargetSnapshot& held, uint64_t program,
                                  bool storage, const char* why_not_in_place,
                                  std::chrono::nanoseconds took) {
    const std::string first = add(
        program, view.gpu_addr, held.pixels ? held.pixels->size() : 0, took, [&] {
            char text[400];
            std::snprintf(text, sizeof(text),
                          "program 0x%llx %s image 0x%llx %ux%u fmt=%u x%u through a CPU copy of the "
                          "renderer's %ux%u %s target (guest VkFormat %u): not bound on the GPU "
                          "because %s",
                          static_cast<unsigned long long>(program),
                          storage ? "stores to" : "samples",
                          static_cast<unsigned long long>(view.gpu_addr), view.width, view.height,
                          static_cast<unsigned>(view.format), view.num_components, held.width,
                          held.height, live_target_pixel_format_name(held.format),
                          held.guest_format, why_not_in_place);
            return std::string(text);
        });
    if (!first.empty()) std::fprintf(stderr, "[compute] %s\n", first.c_str());
}

RendererCopyReader::RendererCopyReader(uint64_t program, uint64_t view_address, const char* use) {
    t_reader = {program, view_address, use};
}
RendererCopyReader::~RendererCopyReader() {
    t_reader = {};
}

void note_volume_cpu_copy(uint64_t address, uint32_t width, uint32_t height, uint32_t depth,
                          uint64_t bytes, std::chrono::nanoseconds took) {
    add(t_reader.program, address, bytes, took, [&] {
        char text[300];
        const int size = std::snprintf(
            text, sizeof(text), "the drawn volume 0x%llx %ux%ux%u was read back and tiled for ",
            static_cast<unsigned long long>(address), width, height, depth);
        if (t_reader.program)
            std::snprintf(text + size, sizeof(text) - size, "program 0x%llx, image 0x%llx: %s",
                          static_cast<unsigned long long>(t_reader.program),
                          static_cast<unsigned long long>(t_reader.view), t_reader.use);
        else
            std::snprintf(text + size, sizeof(text) - size, "a draw");
        return std::string(text);
    });
}

}   // namespace prosper::frontend
