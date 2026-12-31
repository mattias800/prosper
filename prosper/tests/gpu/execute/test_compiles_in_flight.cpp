// Modules compile outside the shader cache's lock: different ones side by side, equal ones once.
#include "gpu/execute/compiles_in_flight.hpp"
#include "gpu/execute/gpu_execute.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <gtest/gtest.h>
#include <shared_mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using Flight = prosper::gpu::CompilesInFlight<int, std::shared_mutex>;

// Neither thread gets past the barrier unless both are compiling at the same time.
TEST(CompilesInFlight, DifferentKeysCompileAtTheSameTime) {
    std::shared_mutex cache;
    Flight flight;
    std::barrier both(2);
    const auto compile = [&](int key) {
        std::unique_lock lock(cache);
        flight.wait(lock, key);
        Flight::Turn turn(flight, cache, key);
        lock.unlock();
        both.arrive_and_wait();
        lock.lock();
        turn.finish();
    };
    std::jthread other(compile, 1);
    compile(2);
}

TEST(CompilesInFlight, AnEqualKeyWaitsAndFindsTheResult) {
    std::shared_mutex cache;
    Flight flight;
    int compiled = 0;
    bool stored = false;
    std::vector<std::jthread> threads;
    threads.reserve(8);
    for (int i = 0; i < 8; ++i)
        threads.emplace_back([&] {
            const int key = 7;
            std::unique_lock lock(cache);
            flight.wait(lock, key);
            if (stored) return;
            Flight::Turn turn(flight, cache, key);
            lock.unlock();
            std::this_thread::yield();
            lock.lock();
            turn.finish();
            ++compiled;
            stored = true;
        });
    threads.clear();
    EXPECT_EQ(compiled, 1);
}

TEST(CompilesInFlight, ACompileThatThrowsLetsTheNextOneTry) {
    std::shared_mutex cache;
    Flight flight;
    const int key = 7;
    try {
        std::unique_lock lock(cache);
        const Flight::Turn turn(flight, cache, key);
        lock.unlock();
        throw std::runtime_error("compile");
    } catch (const std::runtime_error& error) { EXPECT_STREQ(error.what(), "compile"); }
    std::unique_lock lock(cache);
    flight.wait(lock, key);   // does not wait for ever
}

// v_mov_b32 v0, <literal>; exp mrt0 v0, v0, v0, v0 done vm; s_endpgm
std::array<uint32_t, 5> program(uint32_t literal) {
    return {0x7e0002ffu, literal, 0xf800180fu, 0u, 0xbf810000u};
}

TEST(ShaderCache, ThreadsShareTheirModules) {
    using namespace prosper::gpu;
    clear_shader_recompile_cache();
    constexpr size_t kPrograms = 24, kThreads = 8;
    std::vector<std::array<uint32_t, 5>> programs;
    programs.reserve(kPrograms);
    for (uint32_t i = 0; i < kPrograms; ++i) programs.push_back(program(0x3f000000u + i));
    const auto compile = [&](size_t i, uint64_t& identity) {
        return recompile_graphics_shader_cached_shared(ShaderProgramStage::Fragment,
                                                       programs[i].data(), programs[i].size(),
                                                       nullptr, nullptr, nullptr, &identity);
    };
    std::array<std::array<uint64_t, kPrograms>, kThreads> identities{};
    std::array<std::array<SharedShaderWords, kPrograms>, kThreads> modules;
    {
        std::barrier start(kThreads);
        std::vector<std::jthread> threads;
        threads.reserve(kThreads);
        for (size_t t = 0; t < kThreads; ++t)
            threads.emplace_back([&, t] {
                start.arrive_and_wait();
                for (size_t i = 0; i < kPrograms; ++i) modules[t][i] = compile(i, identities[t][i]);
            });
    }
    EXPECT_EQ(shader_recompile_cache_stats().misses, kPrograms);
    EXPECT_EQ(shader_recompile_cache_stats().hits, kPrograms * (kThreads - 1));
    clear_shader_recompile_cache();
    for (size_t i = 0; i < kPrograms; ++i) {
        uint64_t identity = 0;
        const SharedShaderWords alone = compile(i, identity);
        ASSERT_TRUE(alone && !alone->empty());
        for (size_t t = 0; t < kThreads; ++t) {
            EXPECT_EQ(*modules[t][i], *alone);
            EXPECT_EQ(identities[t][i], identities[0][i]);
        }
    }
}
}   // namespace
