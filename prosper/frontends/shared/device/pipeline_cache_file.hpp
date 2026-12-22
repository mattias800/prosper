#pragma once
#include <vulkan/vulkan.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace prosper::frontend {

// Store the original driver bytes inside a checked envelope. Only those original bytes may be
// supplied to VkPipelineCacheCreateInfo; a compatible header alone cannot detect a truncated body.
struct PipelineCacheFile {
    static constexpr size_t max_bytes = 256u * 1024u * 1024u;
    std::filesystem::path path;
    VkPhysicalDeviceProperties device{};

    static uint64_t checksum(std::span<const uint8_t> bytes) {
        uint64_t h = 14695981039346656037ull;
        for (uint8_t b : bytes) { h ^= b; h *= 1099511628211ull; }
        return h;
    }
    static uint64_t read_le(const uint8_t* p, size_t n) {
        uint64_t v = 0;
        for (size_t i = 0; i < n; ++i) v |= uint64_t(p[i]) << (8 * i);
        return v;
    }
    static void write_le(uint8_t* p, uint64_t v, size_t n) {
        for (size_t i = 0; i < n; ++i) p[i] = uint8_t(v >> (8 * i));
    }
    bool compatible(std::span<const uint8_t> blob) const {
        return blob.size() >= 32 && blob.size() <= max_bytes &&
            read_le(blob.data(), 4) >= 32 && read_le(blob.data(), 4) <= blob.size() &&
            read_le(blob.data() + 4, 4) == VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
            read_le(blob.data() + 8, 4) == device.vendorID &&
            read_le(blob.data() + 12, 4) == device.deviceID &&
            std::memcmp(blob.data() + 16, device.pipelineCacheUUID, VK_UUID_SIZE) == 0;
    }
    // Reads a driver's cache data through `get_data(size_t*, void*)`, the two-call form of
    // vkGetPipelineCacheData. Empty means there is nothing that may be saved.
    //
    // Mesa 26.2.4's lavapipe writes the whole 32-byte header of an empty cache but reports 20 bytes
    // written. The header states its own length, so when it is complete and names this device, that
    // length is the size. The buffer starts zeroed, so a matching header proves the driver wrote it.
    // A short count over a cache with a body stays refused: how much of the body is real is unknown.
    template <typename GetData>
    std::vector<uint8_t> read_driver_data(GetData&& get_data) const {
        size_t queried = 0;
        if (get_data(&queried, nullptr) != VK_SUCCESS || !queried || queried > max_bytes) return {};
        std::vector<uint8_t> blob(queried);
        size_t written = queried;
        if (get_data(&written, blob.data()) != VK_SUCCESS || written > queried) return {};
        const bool header_only = compatible(blob) && read_le(blob.data(), 4) == queried;
        if (!header_only) blob.resize(written);
        return blob;
    }
    // `stage_prefix` separates the graphics and compute blobs: a VkPipelineCache is per-device, not
    // per-stage, but the two live on different VkDevices whenever compute runs on its own device,
    // and mixing them would make one context's save clobber the other's.
    static PipelineCacheFile for_stage(const VkPhysicalDeviceProperties& properties,
                                       const char* stage_prefix, const char* explicit_path_env) {
        PipelineCacheFile file;
        file.device = properties;
        if (std::getenv("PROSPER_NO_DISK_PIPELINE_CACHE")) return file;
        // Explicit paths also count as opt-in, matching the existing compute policy. This is
        // deliberately not default-on: identity checks do not cure the NVIDIA blob-load crash.
        if (const char* p = std::getenv(explicit_path_env)) {
            file.path = p;
            return file;
        }
        if (!std::getenv("PROSPER_DISK_PIPELINE_CACHE")) return file;
#ifdef _WIN32
        const char* base = std::getenv("LOCALAPPDATA");
        if (!base || !*base) return file;
        std::filesystem::path directory(base);
#else
        const char* base = std::getenv("XDG_CACHE_HOME");
        std::filesystem::path directory;
        if (base && *base) directory = base;
        else {
            base = std::getenv("HOME");
            if (!base || !*base) return file;
            directory = std::filesystem::path(base) / ".cache";
        }
#endif
        char name[192];
        if (std::snprintf(name, sizeof(name), "%s-%08x-%08x-%08x-", stage_prefix,
                          properties.vendorID, properties.deviceID,
                          properties.driverVersion) >= int(sizeof(name)))
            return file;
        std::string identity(name);
        for (uint8_t b : properties.pipelineCacheUUID) {
            char hex[3]; std::snprintf(hex, sizeof(hex), "%02x", b); identity += hex;
        }
        file.path = directory / "prosper" / identity;
        return file;
    }
    static PipelineCacheFile graphics(const VkPhysicalDeviceProperties& properties) {
        return for_stage(properties, "graphics-vkcache-v1",
                         "PROSPER_GRAPHICS_PIPELINE_CACHE_PATH");
    }
    // v2, not v1: the compute backend used to write the driver blob to this directory RAW, with no
    // envelope, so a header check alone could not tell a truncated file from a good one (#3425). A
    // separate identity means an older build's v1 file and this one never overwrite each other.
    static PipelineCacheFile compute(const VkPhysicalDeviceProperties& properties) {
        return for_stage(properties, "compute-vkcache-v2",
                         "PROSPER_COMPUTE_PIPELINE_CACHE_PATH");
    }
    std::vector<uint8_t> load() const {
        if (path.empty()) return {};
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) return {};
        const auto bytes = in.tellg();
        if (bytes < 64 || bytes > std::streamoff(max_bytes + 32)) return {};
        in.seekg(0);
        std::array<uint8_t, 32> header{};
        in.read(reinterpret_cast<char*>(header.data()), header.size());
        if (!in || std::memcmp(header.data(), "PRVKC01\0", 8) ||
            read_le(header.data() + 8, 4) != device.driverVersion ||
            read_le(header.data() + 12, 4) != sizeof(void*) ||
            read_le(header.data() + 16, 8) != uint64_t(bytes) - header.size()) return {};
        std::vector<uint8_t> blob(size_t(bytes) - header.size());
        in.read(reinterpret_cast<char*>(blob.data()), blob.size());
        if (!in || !compatible(blob) ||
            checksum(blob) != read_le(header.data() + 24, 8)) return {};
        return blob;
    }
    bool save(std::span<const uint8_t> blob) const {
        if (path.empty() || !compatible(blob)) return false;
        std::error_code ec;
        auto parent = path.parent_path();
        if (parent.empty()) parent = ".";
        std::filesystem::create_directories(parent, ec);
        if (ec) return false;
        // Atomically reserve a private sibling directory, including across concurrent processes.
        // No writer truncates another writer's temporary or deletes the previous good cache.
        static std::atomic<uint64_t> serial{0};
        std::filesystem::path temporary;
        for (unsigned attempt = 0; attempt < 16; ++attempt) {
            temporary = path;
            temporary += ".tmp-" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()) + "-" +
                std::to_string(serial.fetch_add(1));
            if (std::filesystem::create_directory(temporary, ec)) break;
            if (ec || attempt == 15) return false;
        }
        struct Cleanup {
            std::filesystem::path directory;
            ~Cleanup() { std::error_code ignored; std::filesystem::remove_all(directory, ignored); }
        } cleanup{temporary};
        auto payload = temporary / "cache";
        std::array<uint8_t, 32> header{};
        std::memcpy(header.data(), "PRVKC01\0", 8);
        write_le(header.data() + 8, device.driverVersion, 4);
        write_le(header.data() + 12, sizeof(void*), 4);
        write_le(header.data() + 16, blob.size(), 8);
        write_le(header.data() + 24, checksum(blob), 8);
        std::ofstream out(payload, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(header.data()), header.size());
        out.write(reinterpret_cast<const char*>(blob.data()), blob.size());
        out.close();
        if (!out) return false;
#ifdef _WIN32
        // MoveFileExW cannot replace a file a peer has open or is itself replacing: it fails with
        // ACCESS_DENIED / SHARING_VIOLATION until that handle closes. Concurrent prosper processes
        // (and a scanner touching the fresh file) make that routine, and each such failure lost a
        // cache the process had computed. The conditions are transient, so wait them out for a
        // bounded time; a destination that stays obstructed (a directory) still fails.
        for (unsigned attempt = 0; attempt < 200; ++attempt) {
            if (MoveFileExW(payload.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING) != 0)
                return true;
            const DWORD error = GetLastError();
            if (error != ERROR_ACCESS_DENIED && error != ERROR_SHARING_VIOLATION &&
                error != ERROR_LOCK_VIOLATION)
                return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(1 + attempt / 20));
        }
        return false;
#else
        std::filesystem::rename(payload, path, ec);
        return !ec;
#endif
    }
};
} // namespace prosper::frontend
