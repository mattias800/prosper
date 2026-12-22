// The flat texel index and bound of a buffer-backed image atomic, per lane through the recompiler:
// each lane names its own texel, some of them outside the image at coordinates whose unbounded
// index would be a texel inside it.
#include "gpu/recompiler/bpermute_spirv_oracle.hpp"
#include "gpu/recompiler/ir/vector_lane_harness.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/resources/shader_resources.hpp"
#include <gtest/gtest.h>
#include <cstdint>
#include <vector>
using namespace prosper::gpu;
using namespace prosper::test::ir;
namespace {
constexpr uint32_t kWidth = 5, kHeight = 7, kLayers = 3, kImageBinding = 4;
struct Texel {
    uint32_t x, y, z;
    bool inside(bool arrayed) const {
        return x < kWidth && y < kHeight && (!arrayed || z < kLayers);
    }
};
// Lane L names texel 11 * L of the image, so no two lanes share one; every fourth lane is outside.
Texel texel(uint32_t lane, bool arrayed) {
    const uint32_t count = kWidth * kHeight * (arrayed ? kLayers : 1);
    if (lane % 4 == 3) {
        const Texel outside[] = {{kWidth, 1, 0}, {1, kHeight, 0}, {2, 3, kLayers}, {~0u, 2, 1}};
        const Texel t = outside[(lane / 4) % 4];
        return arrayed || t.z != kLayers ? t : Texel{2, kHeight, 0};
    }
    const uint32_t flat = (11 * lane) % count;
    return {flat % kWidth, flat / kWidth % kHeight, flat / (kWidth * kHeight)};
}
ShaderResource image(bool arrayed) {
    ShaderResource r;
    r.cls = ResourceClass::StorageImage;
    r.format = DataFormat::Uint32;
    r.num_components = 1;
    r.binding = kImageBinding;
    r.img_dim = arrayed ? 5 : 1;
    r.width = kWidth;
    r.height = kHeight;
    r.depth = arrayed ? kLayers : 1;
    r.sgpr_base = 16;
    r.size = kWidth * kHeight * r.depth * 4;
    return r;
}
}   // namespace
TEST(IrImageLinearIndexExecution, AtomicAddChangesExactlyTheNamedTexels) {
    for (bool arrayed : {false, true})
        for (uint32_t wave : {64u, 32u}) {
            const uint32_t count = kWidth * kHeight * (arrayed ? kLayers : 1);
            auto in = lane_inputs(2265);
            in.s2.resize(in.lanes());
            for (uint32_t lane = 0; lane < in.lanes(); ++lane) {
                const auto t = texel(lane, arrayed);
                in.s0[lane] = t.x;
                in.s1[lane] = t.y;
                in.s2[lane] = t.z;
                // A 2D image has fewer texels than there are lanes; let each be named once.
                if (lane >= count) in.active[lane] = false;
            }
            // v_mov_b32 v6..v8 = x, y, z; image_atomic_add v1, v6, s[16:23] dmask:1 glc
            auto p = lane_program({vop1(1, 6, 256 + kVsrc0), vop1(1, 7, 256 + kVsrc1),
                                   vop1(1, 8, 256 + kVsrc2), arrayed ? 0xf0442128u : 0xf0442108u,
                                   6u | (kVdst << 8) | (4u << 16)},
                                  64, wave, true);
            p.table.resources.push_back(image(arrayed));
            const auto module = recompile_compute(p.code.data(), p.code.size(), &p.table, p.config);
            ASSERT_FALSE(module.empty());
            std::vector<uint32_t> texels(count);
            for (uint32_t k = 0; k < count; ++k) texels[k] = 0x01000000u + k;
            const auto run = [&](uint32_t sink) {
                bpermute_oracle::Interpreter vm(module);
                vm.allow_buffer_u32_atomics = true;
                vm.extra_writable_bindings = {sink == 3 ? kImageBinding : 3u};
                auto out =
                    vm.run_buffers(64, {{3, lane_buffer(in)}, {kImageBinding, texels}}, sink);
                EXPECT_TRUE(vm.error.empty()) << vm.error;
                return out;
            };
            const auto returned = run(3), memory = run(kImageBinding);
            ASSERT_GE(returned.size(), 64u);
            ASSERT_EQ(memory.size(), count);
            auto want = texels;
            uint32_t changed = 0, outside = 0;
            for (uint32_t lane = 0; lane < 64; ++lane) {
                const auto t = texel(lane, arrayed);
                if (!in.active[lane]) {
                    EXPECT_EQ(returned[lane], in.old_d[lane]) << "lane " << lane;
                } else if (t.inside(arrayed)) {
                    const uint32_t flat = (t.z * kHeight + t.y) * kWidth + t.x;
                    EXPECT_EQ(returned[lane], texels[flat]) << "lane " << lane;
                    want[flat] += in.old_d[lane];
                    ++changed;
                } else {
                    ++outside;
                }
            }
            EXPECT_GT(changed, 15u);
            EXPECT_GT(outside, 4u);
            EXPECT_EQ(memory, want) << "arrayed " << arrayed << " wave " << wave;
        }
}
