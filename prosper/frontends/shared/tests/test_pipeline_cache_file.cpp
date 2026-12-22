#include "shared/device/pipeline_cache_file.hpp"
#include <atomic>
#include <thread>
#include <cassert>

// Keep assertions active in Release, like the surrounding standalone policy checks.
#undef assert
#define assert(condition) do { if (!(condition)) { std::fprintf(stderr, "failed: %s\n", #condition); return 1; } } while (0)

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    using prosper::frontend::PipelineCacheFile;
    PipelineCacheFile file;
    file.path = std::filesystem::path(argv[1]) / "cache";
    file.device.vendorID = 123;
    file.device.deviceID = 456;
    file.device.driverVersion = 789;
    file.device.pipelineCacheUUID[0] = 42;
    std::vector<uint8_t> blob(64, 0);
    PipelineCacheFile::write_le(blob.data(), 32, 4);
    PipelineCacheFile::write_le(blob.data() + 4, 1, 4);
    PipelineCacheFile::write_le(blob.data() + 8, 123, 4);
    PipelineCacheFile::write_le(blob.data() + 12, 456, 4);
    blob[16] = 42;
    assert(file.save(blob));
    assert(file.load() == blob);
    // Reading the driver's data. `source` is what the driver holds, `reported` the count it returns.
    {
        const auto read = [&](const std::vector<uint8_t>& source, size_t reported) {
            return file.read_driver_data([&](size_t* bytes, void* data) {
                *bytes = data ? reported : source.size();
                if (data) std::memcpy(data, source.data(), source.size());
                return VK_SUCCESS;
            });
        };
        const std::vector<uint8_t> header(blob.begin(), blob.begin() + 32);
        assert(read(blob, 64) == blob);
        assert(read(header, 32) == header);
        // Mesa 26.2.4 lavapipe: a complete header, reported as 20 bytes.
        assert(read(header, 20) == header);
        assert(file.save(read(header, 20)));
        assert(file.save(blob));
        // A short count over a body, and a header for another device, are not repaired.
        assert(!file.save(read(blob, 20)));
        auto foreign = header;
        foreign[31] ^= 1;
        assert(!file.save(read(foreign, 20)));
        assert(read(header, 33).empty());
        assert(read({}, 0).empty());
        assert(file.load() == blob);
    }
    auto other = file;
    other.device.driverVersion++;
    assert(other.load().empty());
    other = file; other.device.deviceID++;
    assert(other.load().empty());
    other = file; other.device.pipelineCacheUUID[0]++;
    assert(other.load().empty());
    auto second = blob; second.back() = 17;
    bool a = false, b = false;
    std::thread first([&] { a = file.save(blob); });
    std::thread last([&] { b = file.save(second); });
    first.join(); last.join();
    assert(a && b);
    auto loaded = file.load();
    assert(loaded == blob || loaded == second);
    // Savers racing a loader and each other on ONE destination must all succeed. On Windows the
    // replacement fails transiently while a peer holds the destination open; that lost a cache in
    // the concurrent compute_cache_persistence arm (a second flush reporting failure).
    {
        std::atomic<bool> stop{false};
        std::atomic<unsigned> failures{0};
        std::thread reader([&] { while (!stop.load()) (void)file.load(); });
        std::vector<std::thread> savers;
        for (unsigned t = 0; t < 4; ++t)
            savers.emplace_back([&] {
                for (unsigned i = 0; i < 100; ++i)
                    if (!file.save(blob)) failures.fetch_add(1);
            });
        for (auto& t : savers) t.join();
        stop = true;
        reader.join();
        assert(failures.load() == 0);
        assert(file.load() == blob);
    }
    // A failed replacement must leave the destination intact, including non-file destinations.
    auto obstructed = file; obstructed.path += ".directory";
    std::filesystem::create_directories(obstructed.path);
    std::ofstream(obstructed.path / "marker") << "keep";
    assert(!obstructed.save(blob));
    assert(std::filesystem::exists(obstructed.path / "marker"));
    for (const auto& entry : std::filesystem::directory_iterator(file.path.parent_path()))
        assert(entry.path().filename().string().find(".tmp-") == std::string::npos);
    return 0;
}
