// When live compute samples a guest FP16 texture natively rather than through the RGBA8
// conversion (frontends/shared/compute/sampled_float16_view.hpp).
#include "shared/compute/sampled_float16_view.hpp"

#include <gtest/gtest.h>

using prosper::frontend::sample_float16_natively;
using prosper::frontend::SampledFloat16Source;

TEST(SampledFloat16View, GuestMemoryKeepsItsFormat) {
    for (const uint32_t components : {1u, 2u, 4u})
        EXPECT_TRUE(sample_float16_natively({.components = components})) << components;
    EXPECT_FALSE(sample_float16_natively({.components = 3}));
}

TEST(SampledFloat16View, RendererPixelsMustBeInThatFormat) {
    for (const uint32_t components : {1u, 2u, 4u}) {
        EXPECT_TRUE(sample_float16_natively({components, true, true})) << components;
        EXPECT_FALSE(sample_float16_natively({components, true, false})) << components;
    }
    EXPECT_TRUE(sample_float16_natively({4, true, false, true}));
    EXPECT_FALSE(sample_float16_natively({2, true, false, true}));
}
