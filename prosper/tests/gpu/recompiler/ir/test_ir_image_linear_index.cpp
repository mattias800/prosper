// The flat index and bound of a buffer-backed storage image (ir/ops/image_linear_index.hpp):
// evaluated over every texel of small extents and one past each edge, then run as SPIR-V.
#include "gpu/recompiler/bpermute_spirv_oracle.hpp"
#include "gpu/recompiler/ir/eval.hpp"
#include "gpu/recompiler/ir/ops/image_linear_index.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

using namespace prosper::gpu;
using namespace prosper::gpu::ir;
namespace {
struct Texel {
    uint32_t x, y, z;
};
void evaluate_one(const LinearImage& image, const Texel& t, Known& index, Known& in_bounds) {
    Block block;
    Builder ir(block);
    const std::array<Value, 3> xyz{ir.input(Type::U32), ir.input(Type::U32), ir.input(Type::U32)};
    const LinearTexel texel = linear_texel(ir, xyz, image);
    const auto values = evaluate(block, std::vector<Known>{t.x, t.y, t.z});
    index = values[texel.index.index];
    in_bounds = values[texel.in_bounds.index];
}
// Every texel is at the next free position, in x, then y, then z order.
void check_extent(const LinearImage& image) {
    uint32_t next = 0;
    const uint32_t layers = image.layers ? image.layers : 1;
    for (uint32_t z = 0; z < layers; ++z)
        for (uint32_t y = 0; y < image.height; ++y)
            for (uint32_t x = 0; x < image.width; ++x) {
                Known index, in_bounds;
                evaluate_one(image, {x, y, z}, index, in_bounds);
                EXPECT_EQ(index, Known(next++)) << x << "," << y << "," << z;
                EXPECT_EQ(in_bounds, Known(1u));
            }
}
}   // namespace

TEST(IrImageLinearIndex, TexelsArePackedInOrder) {
    check_extent({5, 3, 0});
    check_extent({5, 3, 4});
    check_extent({1, 1, 1});
}

TEST(IrImageLinearIndex, EachEdgeIsOutside) {
    const auto inside = [](const LinearImage& image, const Texel& t) {
        Known index, in_bounds;
        evaluate_one(image, t, index, in_bounds);
        return in_bounds;
    };
    const LinearImage image{5, 3, 4};
    EXPECT_EQ(inside(image, {4, 2, 3}), Known(1u));
    EXPECT_EQ(inside(image, {5, 0, 0}), Known(0u));
    EXPECT_EQ(inside(image, {0, 3, 0}), Known(0u));
    EXPECT_EQ(inside(image, {0, 0, 4}), Known(0u));
    EXPECT_EQ(inside(image, {0xffffffffu, 0, 0}), Known(0u));   // negative, or a wrapped index
    EXPECT_EQ(inside(image, {0, 0, 0xffffffffu}), Known(0u));
}

TEST(IrImageLinearIndex, SpirvRunsLikeTheEvaluation) {
    const std::vector<Texel> texels = {{0, 0, 0}, {4, 2, 3}, {5, 0, 0},           {0, 3, 0},
                                       {1, 1, 4}, {3, 1, 2}, {0xffffffffu, 0, 0}, {2, 2, 1}};
    for (const LinearImage& image : {LinearImage{5, 3, 0}, LinearImage{5, 3, 4}}) {
        const uint32_t lanes = static_cast<uint32_t>(texels.size());
        SpirvCompute b;
        b.begin(3, nullptr, lanes, 1, 1, lanes, 0, true, true);
        const std::array<uint32_t, 3> xyz{b.load_input(0), b.load_input(1), b.load_input(2)};
        const LinearTexelIds ids = emit_linear_texel(b, xyz, image);
        b.store_output_word(ids.index, 2, 0);
        b.store_output_word(b.sel(ids.in_bounds, b.uconst(1), b.uconst(0)), 2, 1);
        std::vector<uint32_t> buffer;
        for (const Texel& t : texels) buffer.insert(buffer.end(), {t.x, t.y, t.z});
        bpermute_oracle::Interpreter vm(b.finish());
        const auto out =
            vm.run_buffers(lanes, {{0, buffer}, {1, std::vector<uint32_t>(size_t{lanes} * 2)}}, 1);
        ASSERT_TRUE(vm.error.empty()) << vm.error;
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            Known index, in_bounds;
            evaluate_one(image, texels[lane], index, in_bounds);
            EXPECT_EQ(out.at(size_t{lane} * 2), index) << lane;
            EXPECT_EQ(out.at(size_t{lane} * 2 + 1), in_bounds) << lane;
        }
    }
}
