// Which T# loads of a loop pick another table element in another pass (looped_descriptor_loads.hpp).
#include "gpu/execute/looped_descriptor_loads.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <initializer_list>
#include <vector>

namespace {
using namespace prosper::gpu;

constexpr uint32_t kRecord = 0x936ab00au;   // s_mul_i32 vcc_lo, s10, 48
constexpr uint32_t kCount = 0x81028102u;   // s_add_i32 s2, s2, 1
constexpr uint32_t kMore = 0xbf0a0302u;   // s_cmp_lt_u32 s2, s3
constexpr uint32_t kEnd = 0xbf810000u;

// `before`, then a loop of `in_loop`, the record's offset, and an x8 load at it.
std::vector<uint32_t> found(std::initializer_list<uint32_t> before,
                            std::initializer_list<uint32_t> in_loop, bool loop = true) {
    std::vector<uint32_t> code(before);
    const auto head = static_cast<uint32_t>(code.size());
    code.insert(code.end(), in_loop);
    code.push_back(kRecord);
    const auto load = static_cast<uint32_t>(code.size());
    code.insert(code.end(),
                {0xf42c0816u, 0xd4000010u});   // s_buffer_load_dwordx8 s[32:39], s[44:47], vcc_lo
    code.insert(code.end(), {kCount, kMore});
    const auto branch = static_cast<uint32_t>(code.size());
    if (loop) code.push_back(0xbf850000u | ((head - branch - 1u) & 0xffffu));   // s_cbranch_scc1
    code.push_back(kEnd);
    std::vector<Rdna2Inst> program;
    rdna2_walk(code.data(), code.size(), program);
    auto pcs = looped_descriptor_loads(program);
    for (uint32_t& pc : pcs) pc -= load;   // 0: the one load
    return pcs;
}
std::vector<uint32_t> it() {
    return {0u};
}
std::vector<uint32_t> none() {
    return {};
}
}   // namespace

// Requiem's lights: the record of pass s2 names the shadow map.
TEST(LoopedDescriptorLoads, AnIndexFromThePassesOwnRecordChanges) {
    EXPECT_EQ(found({}, {0x93048602u, 0xf4200296u, 0x08000000u}),
              it());   // s4 = s2*6; s10 = buf[s4]
    EXPECT_EQ(found({}, {0xbe8a0302u}), it());   // s10 = s2, counted after the load
    EXPECT_EQ(found({}, {0x810a810au}), it());   // s10 += 1
    EXPECT_EQ(found({}, {0xb78a0001u}), it());   // s_addk_i32 s10, 1
    EXPECT_EQ(found({}, {0x7e140500u}), it());   // v_readfirstlane_b32 s10, v0
    EXPECT_EQ(found({}, {0x850a8180u}), it());   // s_cselect_b32 s10, 0, 1
}
TEST(LoopedDescriptorLoads, OneThatEveryPassSharesDoesNot) {
    EXPECT_EQ(found({0xbe8a0302u}, {}), none());   // s10 = s2 before the loop
    EXPECT_EQ(found({}, {0xbe8a0305u}), none());   // s10 = s5
    EXPECT_EQ(found({}, {0xb00a0007u}), none());   // s_movk_i32 s10, 7
    EXPECT_EQ(found({}, {0xf4200296u, 0xfa000020u}), none());   // s10 = buf[0x20]
    EXPECT_EQ(found({}, {0xbe8a0302u}, false), none()) << "no loop";
}
