// A depth pass and its colour pass place a surface with two programs. Where the guest multiplies
// and then adds, the host may not fuse the two in one of them only: the depths then differ in the
// last bit and the colour pass loses patches of the surface (The Plucky Squire's book page).
#include "fixtures/ngg_lane_slots.hpp"
#include "gpu/recompiler/ngg_subgroup_shell.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <set>
#include <string>
#include <vector>

using namespace prosper::gpu;
namespace f = prosper::test::ngg_slots;

namespace {
constexpr uint32_t kMulV1 = 0x10020501u;   // v_mul_f32 v1, v1, v2
constexpr uint32_t kAddV1 = 0x06020701u;   // v_add_f32 v1, v1, v3
constexpr uint32_t kSubV1 = 0x08020701u;   // v_sub_f32 v1, v1, v3

struct Arithmetic {
    int separate = 0, fusable = 0;
    bool invariant_position = false;
};

Arithmetic arithmetic_of(const std::vector<uint32_t>& spirv) {
    Arithmetic out;
    std::set<uint32_t> exact;
    for (size_t i = 5; i < spirv.size(); i += spirv[i] >> 16) {
        const uint32_t op = spirv[i] & 0xffffu;
        if (op == 71 && spirv[i + 2] == 42) exact.insert(spirv[i + 1]);   // NoContraction
        if (op == 72 && spirv[i + 2] == 0 && spirv[i + 3] == 18) out.invariant_position = true;
        if (op == 129 || op == 131 || op == 133)   // OpFAdd, OpFSub, OpFMul
            ++(exact.contains(spirv[i + 2]) ? out.separate : out.fusable);
    }
    return out;
}
}   // namespace

TEST(PositionAgreement, AVertexProgramKeepsItsProductsSeparate) {
    const std::vector<uint32_t> code{kMulV1,      kAddV1,     kSubV1, 0xf80008cfu,
                                     0x01010101u, 0xbf810000u};   // exp pos0 v1, v1, v1, v1 done
    const auto found = arithmetic_of(recompile_vertex(code.data(), code.size(), nullptr));
    EXPECT_EQ(found.separate, 3);
    EXPECT_EQ(found.fusable, 0);
    EXPECT_TRUE(found.invariant_position);
}

TEST(PositionAgreement, SoDoesAMergedPrimitiveProgram) {
    auto code = f::begin();
    f::scalar(code, 21, f::kFirst);   // the primitive word
    f::append(code, {kMulV1, kAddV1, kSubV1});
    f::finish(code);
    NggSubgroupShellConfig config;
    config.waves = 4;
    config.wave_lanes = 64;
    config.native_wave64 = true;
    config.rsrc2_gs_lds_size = 1;
    std::string refusal;
    const auto found =
        arithmetic_of(recompile_ngg_subgroup(code.data(), code.size(), nullptr, config, nullptr,
                                             {RecompileDiagnosticStage::Vertex, 0}, &refusal));
    EXPECT_EQ(refusal, "");
    EXPECT_EQ(found.separate, 3);
    EXPECT_EQ(found.fusable, 0);
}
