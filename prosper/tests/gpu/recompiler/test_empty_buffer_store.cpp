// A typed store into a buffer without records is dropped, and the rest of the program runs.
// Kena's 0x5008b40000 copies indices into an output whose V# is all zero in most dispatches.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

namespace prosper::gpu {
namespace {

constexpr uint32_t kFormatStorePc = 3;
constexpr uint32_t kRawStorePc = 5;

// v_mov_b32 v1, v0; buffer_load_format_x v3, v1, s[0:3] idxen;
// buffer_store_format_x v3, v1, s[8:11] idxen; buffer_store_dword v3, v1, s[4:7] idxen; s_endpgm
constexpr std::array<uint32_t, 8> kProgram = {0x7e020300u, 0xe0002000u, 0x80000301u, 0xe0102000u,
                                              0x80020301u, 0xe0702000u, 0x80010301u, 0xbf810000u};

struct Memory {
    alignas(256) std::array<uint32_t, 64> in{};
    alignas(256) std::array<uint32_t, 64> out{};
};

std::array<uint32_t, 12> launch(const Memory& memory) {
    std::array<uint32_t, 12> words{};   // s[8:11] stay zero: no buffer
    const auto describe = [&](size_t first, const void* data) {
        const auto address = uint64_t{reinterpret_cast<uintptr_t>(data)};
        words[first] = static_cast<uint32_t>(address);
        words[first + 1] = static_cast<uint32_t>(address >> 32u) | 4u << 16u;
        words[first + 2] = 64;
        words[first + 3] = 0x00014204u;   // R32_UINT, X001
    };
    describe(0, memory.in.data());
    describe(4, memory.out.data());
    return words;
}

TEST(EmptyBufferStore, ATypedStoreIsDroppedAndTheProgramCompiles) {
    static const Memory memory;
    const auto words = launch(memory);
    ShaderResourceTable table;
    add_compute_buffer_resources(table, kProgram.data(), kProgram.size(), words.data(),
                                 words.size());
    const ShaderResource* store = table.by_fetch_pc(kFormatStorePc);
    ASSERT_NE(store, nullptr);
    EXPECT_TRUE(is_zero_record_raw_buffer(*store));
    const ShaderResource* raw = table.by_fetch_pc(kRawStorePc);
    if (!raw) raw = table.by_sgpr_base(4);
    ASSERT_NE(raw, nullptr);
    EXPECT_FALSE(is_zero_record_raw_buffer(*raw));

    assign_convention_bindings(table, 2);
    ComputeShaderConfig config;
    config.user_sgprs.assign(words.begin(), words.end());
    config.local_x = config.local_y = config.local_z = 1;
    EXPECT_FALSE(recompile_compute(kProgram.data(), kProgram.size(), &table, config).empty());
}

TEST(EmptyBufferStore, AStoreWithRecordsAndNoAddressStaysUnresolved) {
    static const Memory memory;
    auto words = launch(memory);
    words[10] = 64;
    ShaderResourceTable table;
    add_compute_buffer_resources(table, kProgram.data(), kProgram.size(), words.data(),
                                 words.size());
    EXPECT_EQ(table.by_fetch_pc(kFormatStorePc), nullptr);
}

}  // namespace
}  // namespace prosper::gpu
