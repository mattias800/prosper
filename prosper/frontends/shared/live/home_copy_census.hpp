// home_copy_census.hpp -- which dispatches made the CPU copy a kept compute result back to guest
// memory (host/memory/deferred_guest_result.hpp), and for what. Each such copy also waits for the
// dispatch that made the result.
#pragma once
#include "diagnostics/exit_census.hpp"
#include "gpu/resources/shader_resources.hpp"
#include "host/memory/deferred_guest_result.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace prosper::frontend {

struct HomeCopyCensus {
    struct Row {
        uint64_t times = 0, bytes = 0, addr = 0;
        std::string first;   // what the binding was the first time
    };
    std::mutex mutex;
    std::map<std::pair<uint64_t, uint32_t>, Row> rows;   // by program and binding

    void print() {
        const std::lock_guard<std::mutex> lock(mutex);
        std::vector<std::pair<std::pair<uint64_t, uint32_t>, Row>> top(rows.begin(), rows.end());
        std::ranges::sort(
            top, [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
        if (top.size() > 8) top.resize(8);
        for (const auto& [key, row] : top)
            std::fprintf(
                stderr,
                "[kept-result-copied] cs 0x%llx binding=%u: %llu times, %llu MiB, e.g. 0x%llx %s\n",
                static_cast<unsigned long long>(key.first), key.second,
                static_cast<unsigned long long>(row.times),
                static_cast<unsigned long long>(row.bytes >> 20),
                static_cast<unsigned long long>(row.addr), row.first.c_str());
    }
};

inline HomeCopyCensus& home_copy_census() {
    static HomeCopyCensus* const census = [] {
        auto* made = new HomeCopyCensus;   // read by an exit report, so never destroyed
        prosper::diagnostics::register_census(nullptr, [made] {
            made->print();
            return true;
        });
        return made;
    }();
    return *census;
}

// Counts what goes home for one binding while it is set up.
class HomeCopyScope {
public:
    HomeCopyScope(uint64_t program, uint32_t binding, const gpu::ShaderResource* resource,
                  const char* use)
        : program_(program), resource_(resource), use_(use), binding_(binding),
          before_(host::guest_result_bytes_copied_home()) {}
    ~HomeCopyScope() {
        const uint64_t bytes = host::guest_result_bytes_copied_home() - before_;
        if (!bytes || !resource_) return;
        HomeCopyCensus& census = home_copy_census();
        const std::lock_guard<std::mutex> lock(census.mutex);
        auto& row = census.rows[{program_, binding_}];
        ++row.times;
        row.bytes += bytes;
        if (!row.first.empty()) return;
        row.addr = resource_->gpu_addr;
        const auto& r = *resource_;
        row.first =
            std::string(use_) + " " + std::to_string(r.width) + "x" + std::to_string(r.height) +
            "x" + std::to_string(r.depth) + " size=" + std::to_string(r.size) +
            " fmt=" + std::to_string(static_cast<unsigned>(r.format)) + "x" +
            std::to_string(r.num_components) + " tile=" + std::to_string(r.tile_mode) +
            " dim=" + std::to_string(r.img_dim) + " mips=" + std::to_string(r.declared_mip_levels) +
            (r.in_mip_tail ? " tail" : "") + (r.compression_enabled ? " dcc" : "");
    }
    HomeCopyScope(const HomeCopyScope&) = delete;
    HomeCopyScope& operator=(const HomeCopyScope&) = delete;

private:
    uint64_t program_;
    const gpu::ShaderResource* resource_;
    const char* use_;
    uint32_t binding_;
    uint64_t before_;
};

}   // namespace prosper::frontend
