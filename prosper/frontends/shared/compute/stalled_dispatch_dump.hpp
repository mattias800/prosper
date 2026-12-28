// What a dispatch that hung the GPU was given, written beside the refused-shader dumps.
//
// A hang is rare and leaves nothing behind: the reset loses the device, and the game goes on to
// overwrite the memory. A loop that never ends is usually explained by the bytes it walked (a cycle
// in a tree's parent links), so those are what this keeps: the program, its user data, and each
// buffer it was bound to. Outputs are included; they show how far it came.
#pragma once
#include "gpu/diagnostics/refused_shader_dump.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "host/memory/deferred_guest_result.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace prosper::frontend {

// The kernel ends a job after about two seconds; nothing healthy comes near one.
inline constexpr std::chrono::milliseconds kStalledDispatch{1000};
inline constexpr uint32_t kStalledBufferBytes = 64u << 20;

// Returns the directory it wrote, or "" when it could not.
inline std::string write_stalled_dispatch(const gpu::ComputeItem& item, const std::string& root) {
    namespace fs = std::filesystem;
    char name[96];
    std::snprintf(name, sizeof name, "stalled_cs_%llx_order%llu",
                  static_cast<unsigned long long>(item.code_addr),
                  static_cast<unsigned long long>(item.command_order));
    const fs::path directory = fs::path(root) / name;
    std::error_code error;
    fs::create_directories(directory, error);
    if (error) return {};
    const auto save = [&](const std::string& file, uint64_t address, uint32_t bytes) {
        // An earlier pass's result may still be with the GPU: the pages would read as before it.
        host::bring_guest_bytes_home(address, bytes, host::GuestResultReader::Compute);
        if (!gpu::guest_readable(address, bytes)) return false;
        std::ofstream out(directory / file, std::ios::binary);
        // NOLINTNEXTLINE(performance-no-int-to-ptr): a guest address, checked just above.
        out.write(reinterpret_cast<const char*>(address), bytes);
        return out.good();
    };
    // The program that hung, as the GPU got it.
    {
        std::ofstream module(directory / "module.spv", std::ios::binary);
        const std::vector<uint32_t>& words = item.spirv;
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): the words' own bytes.
        module.write(reinterpret_cast<const char*>(words.data()),
                     static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
    }
    std::ofstream text(directory / "dispatch.txt");
    text << std::hex << "program 0x" << item.code_addr << std::dec << " submit " << item.submit_no
         << " dispatch " << item.dispatch_index << " order " << item.command_order << "\ngroups "
         << item.launch.groups_x << ' ' << item.launch.groups_y << ' ' << item.launch.groups_z
         << "\nuser data" << std::hex;
    for (const uint32_t word : item.user_sgprs) text << " 0x" << word;
    text << '\n';
    if (item.resources) {
        for (const auto& r : item.resources->resources) {
            const bool image = r.cls == gpu::ResourceClass::Texture ||
                               r.cls == gpu::ResourceClass::StorageImage ||
                               r.cls == gpu::ResourceClass::Sampler;
            text << std::dec << "binding " << r.binding << (image ? " image" : " buffer") << " s"
                 << r.sgpr_base << std::hex << " 0x" << r.gpu_addr << std::dec << " bytes "
                 << r.size << " stride " << r.stride;
            if (!image && r.size) {
                const uint32_t bytes = std::min(r.size, kStalledBufferBytes);
                const std::string file = "binding" + std::to_string(r.binding) + ".bin";
                text << (save(file, r.gpu_addr, bytes) ? " -> " + file : " not readable");
                if (bytes < r.size) text << " (first " << bytes << ')';
            }
            text << '\n';
        }
    }
    text.close();
    return text.good() ? directory.string() : std::string{};
}

inline void note_stalled_dispatch(const gpu::ComputeItem& item, std::chrono::nanoseconds waited) {
    if (waited < kStalledDispatch) return;
    static std::atomic<int> dumps{0};
    if (dumps.fetch_add(1) >= 4) return;
    const std::string root = gpu::open_refused_shader_dump_directory();
    const std::string where = root.empty() ? std::string{} : write_stalled_dispatch(item, root);
    std::fprintf(stderr, "[compute] a dispatch of 0x%llx hung the GPU; its inputs: %s\n",
                 static_cast<unsigned long long>(item.code_addr),
                 where.empty() ? "could not be written" : where.c_str());
}
}   // namespace prosper::frontend
