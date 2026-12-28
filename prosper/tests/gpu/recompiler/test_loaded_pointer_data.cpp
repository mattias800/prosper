// Data behind a pointer the program loads itself: `s8 = *s0; count = *s8`. The count has to come from
// the buffer bound for that very load, whatever shape the program that uses it has. Demon's Souls
// loops `count` times; reading another buffer there made a pointer the count and hung the GPU.
#include "bpermute_spirv_oracle.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <map>
#include <vector>

using namespace prosper::gpu;

namespace {

// s8 = *s0, s16:17 = s8[0..1], s20:23 = s8[2..5]; v1 = s16 times s17, plus s23; out[0] = v1.
const std::vector<uint32_t>& program() {
    static const auto* words = new std::vector<uint32_t>{
        0xf4040200u, 0xfa000000u, 0xbf8cc07fu, 0xf4040404u, 0xfa000000u, 0xf4080504u, 0xfa000008u,
        0xbf8cc07fu, 0xbe920380u, 0x7e020280u, 0xbf0a1012u, 0xbf840003u, 0x4a020211u, 0x81128112u,
        0xbf82fffbu, 0x4a020217u, 0x7e040280u, 0xe0702000u, 0x80010102u, 0xbf810000u};
    return *words;
}
constexpr uint32_t kCountPc = 3;
constexpr uint32_t kWidePc = 5;

uint32_t low(uint64_t address) {
    return static_cast<uint32_t>(address);
}
uint32_t high(uint64_t address) {
    return static_cast<uint32_t>(address >> 32u);
}

class LoadedPointerData : public testing::Test {
protected:
    LoadedPointerData() {
        // NOLINTBEGIN(cppcoreguidelines-pro-type-reinterpret-cast): guest addresses of the arrays.
        root = reinterpret_cast<uint64_t>(data.data());
        const auto root_address = reinterpret_cast<uint64_t>(&root);
        const auto out_address = reinterpret_cast<uint64_t>(out.data());
        // NOLINTEND(cppcoreguidelines-pro-type-reinterpret-cast)
        config.user_sgprs = {low(root_address),
                             high(root_address),
                             0,
                             0,
                             low(out_address),
                             high(out_address) | (4u << 16u),
                             64,
                             0x00004fac};
        config.local_x = 64;
        add_compute_buffer_resources(table, program().data(), program().size(),
                                     config.user_sgprs.data(),
                                     static_cast<uint32_t>(config.user_sgprs.size()));
        assign_convention_bindings(table, 2);
    }

    std::vector<uint32_t> module() const {
        return recompile_compute(program().data(), program().size(), &table, config);
    }

    alignas(16) std::array<uint32_t, 6> data{2, 7, 10, 20, 30, 100};
    alignas(16) std::array<uint32_t, 64> out{};
    uint64_t root = 0;
    ComputeShaderConfig config;
    ShaderResourceTable table;
};

}   // namespace

TEST_F(LoadedPointerData, EveryLoadUsedAsDataHasItsOwnBuffer) {
    for (const uint32_t pc : {kCountPc, kWidePc}) {
        const ShaderResource* bound = table.by_fetch_pc(pc);
        ASSERT_NE(bound, nullptr) << pc;
        EXPECT_EQ(bound->gpu_addr, root) << pc;
        EXPECT_GE(bound->size, pc == kCountPc ? 8u : 24u) << pc;
    }
}

TEST_F(LoadedPointerData, TheLoopRunsAsOftenAsTheLoadedCountSays) {
    const auto spirv = module();
    ASSERT_FALSE(spirv.empty());
    std::map<uint32_t, std::vector<uint32_t>> buffers;
    uint32_t store = 0;
    for (const ShaderResource& resource : table.resources) {
        std::vector<uint32_t>& words = buffers[resource.binding];
        if (resource.gpu_addr == root) {
            words.assign(data.begin(), data.end());
        } else if (resource.size == sizeof out) {
            words.assign(out.size(), 0);
            store = resource.binding;
        } else {
            // The root table, whose words would be a very large count.
            words = {low(root), high(root)};
        }
    }
    ASSERT_NE(store, 0u);
    bpermute_oracle::Interpreter vm(spirv);
    vm.native_subgroup_width = 64;
    vm.supplied_push_constants = config.user_sgprs;
    const auto result = vm.run_buffers(64, buffers, store);
    ASSERT_TRUE(vm.error.empty()) << vm.error;
    ASSERT_FALSE(result.empty());
    EXPECT_EQ(result[0], 2u * 7u + 100u);
}

// No other buffer stands in for it, above all not the launch's first one.
TEST_F(LoadedPointerData, ALoadWithoutItsBufferIsRefused) {
    for (const uint32_t pc : {kCountPc, kWidePc}) {
        ShaderResourceTable without = table;
        ShaderResource first{};
        first.cls = ResourceClass::ConstantBuffer;
        first.binding = 2;
        first.size = 256;
        first.stride = 4;
        first.gpu_addr = root;
        std::erase_if(without.resources, [&](const ShaderResource& resource) {
            return resource.fetch_pc == pc || resource.binding == first.binding;
        });
        without.resources.insert(without.resources.begin(), first);
        EXPECT_TRUE(recompile_compute(program().data(), program().size(), &without, config).empty())
            << pc;
    }
}

namespace {

// s8 = *s0; v0 = v0 & 3; s16 = v0 of the first lane, times 16; s20:23 = s8[s16 bytes + 8];
// v1 = global_load s8 + v2 + 4, v2 = local id & 3 times 4; v1 += s20; out[lane] = v1.
const std::vector<uint32_t>& indexed_program() {
    static const auto* words = new std::vector<uint32_t>{
        0xf4040200u, 0xfa000000u,   // s_load_dwordx2 s[8:9], s[0:1], null
        0xbf8cc07fu,   // s_waitcnt lgkmcnt(0)
        0x36040083u,   // v_and_b32 v2, 3, v0
        0x34040482u,   // v_lshlrev_b32 v2, 2, v2
        0x7e200502u,   // v_readfirstlane_b32 s16, v2
        0xf4080504u, 0x20000008u,   // s_load_dwordx4 s[20:23], s[8:9], s16 offset:8
        0xdc308004u, 0x01080002u,   // global_load_dword v1, v2, s[8:9] offset:4
        0xbf8c0000u, 0xbfa3ffe3u,   // s_waitcnt 0, s_waitcnt_depctr
        0x4a020214u,   // v_add_nc_u32 v1, s20, v1
        0xe0702000u, 0x80010100u,   // buffer_store_dword v1, v0, s[4:7], 0 idxen
        0xbf810000u};
    return *words;
}
constexpr uint32_t kIndexedPc = 6;
constexpr uint32_t kGlobalPc = 8;

}   // namespace

// The program picks the offset, so the buffer has to reach past what the first pass reads.
TEST_F(LoadedPointerData, ARuntimeOffsetReadsTheMemoryBehindThePointer) {
    const auto& code = indexed_program();
    ShaderResourceTable found;
    add_compute_buffer_resources(found, code.data(), code.size(), config.user_sgprs.data(),
                                 static_cast<uint32_t>(config.user_sgprs.size()));
    assign_convention_bindings(found, 2);
    const ShaderResource* indexed = found.by_fetch_pc(kIndexedPc);
    const ShaderResource* global = found.by_fetch_pc(kGlobalPc);
    ASSERT_NE(indexed, nullptr);
    ASSERT_NE(global, nullptr);
    EXPECT_EQ(indexed->gpu_addr, root);
    EXPECT_GT(indexed->size, sizeof data);
    EXPECT_EQ(global->gpu_addr, root + 4u) << "the immediate is part of the buffer's address";
    const auto spirv = recompile_compute(code.data(), code.size(), &found, config);
    ASSERT_FALSE(spirv.empty());
    std::map<uint32_t, std::vector<uint32_t>> buffers;
    uint32_t store = 0;
    for (const ShaderResource& resource : found.resources) {
        std::vector<uint32_t>& words = buffers[resource.binding];
        words.assign(64, 0);
        if (&resource == indexed)
            words = {0, 0, 1000, 0, 0, 0, 0, 0, 0};
        else if (&resource == global)
            words = {1, 2, 3, 4};
        else if (resource.size == sizeof out)
            store = resource.binding;
    }
    ASSERT_NE(store, 0u);
    bpermute_oracle::Interpreter vm(spirv);
    vm.native_subgroup_width = 64;
    vm.supplied_push_constants = config.user_sgprs;
    const auto result = vm.run_buffers(64, buffers, store);
    ASSERT_TRUE(vm.error.empty()) << vm.error;
    ASSERT_EQ(result.size(), 64u);
    for (uint32_t lane = 0; lane < 64; ++lane)
        EXPECT_EQ(result[lane], 1000u + 1u + lane % 4u) << lane;
}

TEST_F(LoadedPointerData, ARuntimeOffsetWithoutItsBufferIsRefused) {
    const auto& code = indexed_program();
    for (const uint32_t pc : {kIndexedPc, kGlobalPc}) {
        ShaderResourceTable without;
        add_compute_buffer_resources(without, code.data(), code.size(), config.user_sgprs.data(),
                                     static_cast<uint32_t>(config.user_sgprs.size()));
        assign_convention_bindings(without, 2);
        std::erase_if(without.resources,
                      [&](const ShaderResource& resource) { return resource.fetch_pc == pc; });
        EXPECT_TRUE(recompile_compute(code.data(), code.size(), &without, config).empty()) << pc;
    }
}

// s8:9 = *s0; if (s8:9 != 0) v1 = s8[6]; out[0] = v1. Astro Bot's lighting guards its ray-tracing scene
// like this, and the title draws without one.
TEST(LoadedNullPointer, AGuardedLoadBehindItNeedsNoBuffer) {
    static const std::vector<uint32_t> code{
        0xf4040200u, 0xfa000000u, 0xbf8c0000u, 0x7e040280u, 0x7e020287u, 0xbf128008u, 0xbf850004u,
        0xf4000284u, 0xfa000018u, 0xbf8c0000u, 0x7e02020au, 0xe0702000u, 0x80010102u, 0xbf810000u};
    constexpr uint32_t kGuardedPc = 7;
    alignas(16) std::array<uint32_t, 8> behind{0, 0, 0, 0, 0, 0, 55, 0};
    alignas(16) std::array<uint32_t, 64> out{};
    // NOLINTBEGIN(cppcoreguidelines-pro-type-reinterpret-cast): guest addresses of the arrays.
    const auto behind_address = reinterpret_cast<uint64_t>(behind.data());
    const auto out_address = reinterpret_cast<uint64_t>(out.data());
    for (const uint64_t pointer : {uint64_t{0}, behind_address}) {
        const uint64_t root = pointer;
        const auto root_address = reinterpret_cast<uint64_t>(&root);
        // NOLINTEND(cppcoreguidelines-pro-type-reinterpret-cast)
        ComputeShaderConfig config;
        config.user_sgprs = {low(root_address),
                             high(root_address),
                             0,
                             0,
                             low(out_address),
                             high(out_address) | (4u << 16u),
                             64,
                             0x00004fac};
        config.local_x = 64;
        ShaderResourceTable table;
        add_compute_buffer_resources(table, code.data(), code.size(), config.user_sgprs.data(),
                                     static_cast<uint32_t>(config.user_sgprs.size()));
        assign_convention_bindings(table, 2);
        const ShaderResource* bound = table.by_fetch_pc(kGuardedPc);
        ASSERT_NE(bound, nullptr) << pointer;
        EXPECT_EQ(is_zero_record_raw_buffer(*bound), pointer == 0) << pointer;
        EXPECT_EQ(bound->gpu_addr, pointer);
        EXPECT_FALSE(recompile_compute(code.data(), code.size(), &table, config).empty())
            << pointer;
    }
}
