// A 64-bit buffer atomic at a constant offset of record 0, from the front end to memory. Little
// Nightmares III 0x4186c2200 marks its ray-tracing tree header this way, at byte 24 of a 256-byte record.
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "shared/live/live_compute.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <iterator>
#include <memory>
#include <vector>

namespace gpu = prosper::gpu;

namespace {
constexpr uint32_t kOrAtByte24[] = {
    0x7e000285u,   // v_mov_b32 v0, 5
    0x7e0202ffu, 0x00000700u,   // v_mov_b32 v1, 0x700
    0xe1684018u, 0x80000000u,   // buffer_atomic_or_x2 v[0:1], off, s[0:3], 0 offset:24 glc
    0xbf8c3f70u,   // s_waitcnt vmcnt(0)
    0xbf810000u};
constexpr uint32_t kRawWords = 0x16204u;   // DST_SEL X001, FORMAT 32_UINT, OOB_SELECT 0

struct Case {
    alignas(256) std::array<uint32_t, 128> memory{};
    gpu::ShaderResourceTable table;
    std::vector<uint32_t> sgprs;

    Case(uint32_t stride, uint32_t records) : sgprs(4) {
        const auto base = reinterpret_cast<uint64_t>(memory.data());
        sgprs = {static_cast<uint32_t>(base), static_cast<uint32_t>(base >> 32) | stride << 16,
                 records, kRawWords};
        gpu::add_compute_buffer_resources(table, kOrAtByte24, std::size(kOrAtByte24), sgprs.data(),
                                          sgprs.size());
        gpu::assign_convention_bindings(table, 2);
    }
    [[nodiscard]] std::vector<uint32_t> compile() const {
        gpu::ComputeShaderConfig config;
        config.user_sgprs = sgprs;
        config.storage_buffer_int64_atomics = true;
        return gpu::recompile_compute(kOrAtByte24, std::size(kOrAtByte24), &table, config);
    }
};
}   // namespace

TEST(ConstantQwordAtomic, ChangesTheQwordAtItsOffset) {
    Case one(256, 1);
    ASSERT_EQ(one.table.resources.size(), 1u);
    EXPECT_EQ(one.table.resources[0].gpu_addr, reinterpret_cast<uint64_t>(&one.memory[6]));
    EXPECT_EQ(one.table.resources[0].size, 8u);
    gpu::ComputeItem item;
    item.spirv = one.compile();
    ASSERT_FALSE(item.spirv.empty());
    item.user_sgprs = one.sgprs;
    item.code_addr = 0x1b22;
    item.resources = std::make_shared<gpu::ShaderResourceTable>(one.table);
    item.launch.threads_x = item.launch.threads_y = item.launch.threads_z = 1;
    item.launch.local_x = item.launch.local_y = item.launch.local_z = 1;
    item.launch.groups_x = item.launch.groups_y = item.launch.groups_z = 1;
    one.memory[6] = 0x10;
    one.memory[7] = 0x20;
    auto expected = one.memory;
    expected[6] = 0x15;
    expected[7] = 0x720;
    ASSERT_TRUE(prosper::frontend::execute_live_compute_items({item}));
    EXPECT_EQ(one.memory, expected);
}

TEST(ConstantQwordAtomic, AnOffsetPastTheRecordIsNotTranslated) {
    EXPECT_TRUE(Case(8, 25).compile().empty());   // byte 24 of an 8-byte record is out of range
    EXPECT_TRUE(Case(28, 1).compile().empty());   // only half of the qword is in the record
    EXPECT_TRUE(Case(256, 0).compile().empty());
}
