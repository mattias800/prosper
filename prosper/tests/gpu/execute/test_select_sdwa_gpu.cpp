// V_CNDMASK_B32 with SDWA source selects and a dword result, against the value computed here.
#include "fixtures/allocated_movrels.hpp"
#include "fixtures/compute_runner.h"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace {

namespace fixture = prosper::test::allocated_movrels;

constexpr uint32_t kLanes = 64;

// v1 = lane * 0x01030507, v2 = v1 ^ 0x80f0a5c3, VCC = the odd lanes; `select` writes v4; stores v4.
std::vector<uint32_t> selected(std::vector<uint32_t> select, uint64_t address) {
    std::vector<uint32_t> program = {0xd5690001u, 0x0001ff00u, 0x01030507u, 0x3a0402ffu,
                                     0x80f0a5c3u, 0x36060081u, 0x7d8a0680u};
    program.insert(program.end(), select.begin(), select.end());
    for (uint32_t word : {0xe0702000u, 0x80020400u, 0xbf810000u}) program.push_back(word);
    const auto resources = prosper::test::arbitrary_placeholder::table();
    auto config = fixture::config(0, 64);
    config.local_x = kLanes;
    prosper::test::complete_compute_launch(config);
    const auto module =
        prosper::gpu::recompile_compute(program.data(), program.size(), &resources, config,
                                        {prosper::gpu::RecompileDiagnosticStage::Compute, address});
    EXPECT_FALSE(module.empty()) << prosper::gpu::last_terminal_reject_reason(address);
    std::vector<uint32_t> output;
    if (!module.empty())
        prosper::test::run_compute(module, {0.0f}, kLanes, 1, {},
                                   std::vector<uint32_t>(kLanes, 0xdeadbeefu), &output, kLanes,
                                   nullptr, nullptr, nullptr, 64, nullptr, config.user_sgprs);
    return output;
}

template <class Value>
std::vector<uint32_t> expected(Value value) {
    std::vector<uint32_t> words;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
        const uint32_t v1 = lane * 0x01030507u, v2 = v1 ^ 0x80f0a5c3u;
        words.push_back(value(lane % 2 != 0, v1, v2));
    }
    return words;
}

TEST(SelectSdwaGpu, EachSourceIsTheFieldItsSelectNames) {
    if (!prosper::test::default_compute_required_subgroup_supported(64, kLanes))
        GTEST_SKIP() << "native Wave64 compute unavailable";
    // src0_sel:WORD_0 src1_sel:DWORD
    EXPECT_EQ(selected({0x020804f9u, 0x06040601u}, 0x5d001),
              expected([](bool odd, uint32_t v1, uint32_t v2) { return odd ? v2 : v1 & 0xffffu; }));
    // src0_sel:BYTE_3 src1_sel:WORD_1
    EXPECT_EQ(
        selected({0x020804f9u, 0x05030601u}, 0x5d002),
        expected([](bool odd, uint32_t v1, uint32_t v2) { return odd ? v2 >> 16 : v1 >> 24; }));
}

}   // namespace
