#pragma once
#include "spirv_fragment_vote_fixtures.hpp"

namespace prosper::test::fragment_lanes {
// Hand-built modules for the lane certificate (#5580). The mask is `FragCoord.x < 3`, the setting is
// word 0 of the read-only buffer at binding 5, and the output's red channel is `state / 255`:
//   if (any(mask && setting != 0)) state = mask ? 200 : 64; else state = mask ? 100 : 64;
enum class Shape {
    TwoArms,
    SelectPredicate,   // P = mask ? setting : false
    VaryingSetting,   // the setting is FragCoord.y < 3
    UnmaskedElse,   // else state = 100
    ElseLoad,   // the else side reads the buffer
    ElseDerivative,   // the else side takes a derivative
    ElseDivide,   // the else side divides
    ElseModf,   // the else side writes through Modf's pointer
    ElseAndShift,   // else state = (mask && (1 << word) == 0) ? 100 : 64
    ElseSelectShift,   // the same with the shift masked by a Select
    SkipHeldAnd,   // one arm; the header's edge publishes `mask && (1 << word) == 0`
    SkipHeldSelect,   // the same with the shift masked by a Select
    // Reads (ADR 0039). One arm unless stated; `word` is the buffer's word 0, so the setting itself.
    ThenLoad,   // two arms; the first is `state = mask ? word : 64`
    SkipLoad,   // state = mask ? word : 64, else 64; the address is formed inside the skip
    SkipLoadUnmasked,   // state = word
    SkipVolatileLoad,
    SkipVolatileBuffer,   // the buffer is decorated Volatile, the load is not marked
    SkipInputLoad,   // state = mask ? uint(FragCoord.y) : 64, FragCoord loaded inside the skip
    ElseInputLoad,   // the else side does that instead
    SkipFetch,   // state = mask ? texel (word, 0) of level 0 : 64
    SkipFetchVolatile,   // the same with an image operand the proof does not know
    ElseFetch,   // the else side fetches from an image loaded in the header
    SkipSampleLod,   // state = mask ? texel : 64, with an explicit LOD
    SkipSampleImplicit,   // the same with an implicit LOD
    SkipImageSize,   // state = mask ? the texture's width : 64
    ElseImageSize,   // the else side asks for the width of an image loaded in the header
    SkipStorageImageSize,   // SkipImageSize for a storage image, which has no levels
    SkipQueryLod,   // state = mask ? the level an implicit sample would use : 64
    SkipDivide,   // state = mask ? min(uint(FragCoord.x / (1 / 255)), 255) : 64
    SkipQuadBroadcast,   // state = mask ? word of the quad's first pixel : 64
    SkipDemote,   // the skipped side also demotes the pixel
    NestedLoads,   // if (any(mask)) { word in one arm, word + 100 in the other; no masks inside }
};
struct Fixture {
    const char* name;
    Shape shape;
    bool admitted;
    uint32_t votes = 1;
};
inline std::vector<Fixture> fixtures() {
    return {{"two_arms", Shape::TwoArms, true},
            {"select_predicate", Shape::SelectPredicate, true},
            {"varying_setting", Shape::VaryingSetting, false},
            {"unmasked_else", Shape::UnmaskedElse, false},
            {"else_load", Shape::ElseLoad, false},
            {"else_derivative", Shape::ElseDerivative, false},
            {"else_divide", Shape::ElseDivide, false},
            {"else_modf", Shape::ElseModf, false},
            {"else_and_shift", Shape::ElseAndShift, false},
            {"else_select_shift", Shape::ElseSelectShift, true},
            {"skip_held_and", Shape::SkipHeldAnd, false},
            {"skip_held_select", Shape::SkipHeldSelect, true},
            {"then_load", Shape::ThenLoad, false},
            {"skip_load", Shape::SkipLoad, true},
            {"skip_load_unmasked", Shape::SkipLoadUnmasked, false},
            {"skip_volatile_load", Shape::SkipVolatileLoad, false},
            {"skip_volatile_buffer", Shape::SkipVolatileBuffer, false},
            {"skip_input_load", Shape::SkipInputLoad, true},
            {"else_input_load", Shape::ElseInputLoad, false},
            {"skip_fetch", Shape::SkipFetch, true},
            {"skip_fetch_volatile", Shape::SkipFetchVolatile, false},
            {"else_fetch", Shape::ElseFetch, false},
            {"skip_sample_lod", Shape::SkipSampleLod, true},
            {"skip_sample_implicit", Shape::SkipSampleImplicit, false},
            {"skip_image_size", Shape::SkipImageSize, true},
            {"else_image_size", Shape::ElseImageSize, false},
            {"skip_storage_image_size", Shape::SkipStorageImageSize, true},
            {"skip_query_lod", Shape::SkipQueryLod, false},
            {"skip_divide", Shape::SkipDivide, true},
            {"skip_quad_broadcast", Shape::SkipQuadBroadcast, false},
            {"skip_demote", Shape::SkipDemote, false},
            {"nested_loads", Shape::NestedLoads, true, 2}};
}

inline std::vector<uint32_t> make_module(Shape shape) {
    std::vector<uint32_t> w{0x07230203u, 0x00010300u, 0, 120, 0};
    const auto op = [&](uint32_t code, std::initializer_list<uint32_t> args) {
        wave_width::instruction(w, code, args);
    };
    const bool held = shape == Shape::SkipHeldAnd || shape == Shape::SkipHeldSelect;
    const bool storage = shape == Shape::SkipStorageImageSize;
    const bool size = storage || shape == Shape::SkipImageSize || shape == Shape::ElseImageSize ||
                      shape == Shape::SkipQueryLod;
    const bool fetch = shape == Shape::SkipFetch || shape == Shape::SkipFetchVolatile ||
                       shape == Shape::ElseFetch;
    const bool sample = size || fetch || shape == Shape::SkipSampleLod || shape == Shape::SkipSampleImplicit;
    const bool quad = shape == Shape::SkipQuadBroadcast, demote = shape == Shape::SkipDemote;
    const bool local_chain =
        quad || demote || shape == Shape::SkipLoad || shape == Shape::SkipVolatileBuffer;
    const bool skip = held || (sample && shape != Shape::ElseImageSize && shape != Shape::ElseFetch) ||
                      shape == Shape::SkipDivide || local_chain ||
                      shape == Shape::SkipLoadUnmasked || shape == Shape::SkipVolatileLoad ||
                      shape == Shape::SkipInputLoad;
    const bool nested = shape == Shape::NestedLoads;
    op(17, {1});
    if (size) op(17, {50});
    op(17, {61});
    op(17, {62});
    if (quad) op(17, {68});
    if (demote) {
        op(17, {5379});
        wave_width::extension(w, "SPV_EXT_demote_to_helper_invocation");
    }
    if (shape == Shape::SkipFetchVolatile) {
        op(17, {5345});
        wave_width::extension(w, "SPV_KHR_vulkan_memory_model");
    }
    op(11, {90, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0});
    op(14, {0, shape == Shape::SkipFetchVolatile ? 3u : 1u});
    op(15, {4, 40, 0x6e69616du, 0, 22, 23});
    op(16, {40, 7});
    op(71, {22, 11, 15});
    op(71, {23, 30, 0});
    op(71, {30, 6, 4});
    op(71, {31, 2});
    op(72, {31, 0, 35, 0});
    op(71, {35, 34, 0});
    op(71, {35, 33, 5});
    if (shape == Shape::SkipVolatileBuffer) op(71, {35, 21});
    if (sample) {
        op(71, {94, 34, 0});
        op(71, {94, 33, 6});
    }
    op(19, {1});
    op(20, {2});
    op(21, {3, 32, 0});
    op(22, {4, 32});
    op(33, {5, 1});
    op(23, {6, 4, 4});
    op(32, {7, 1, 6});
    op(32, {18, 3, 6});
    op(32, {19, 7, 4});
    op(29, {30, 3});
    op(30, {31, 30});
    op(32, {32, 12, 31});
    op(32, {33, 12, 3});
    op(43, {3, 8, 0});
    op(43, {3, 9, 1});
    op(43, {3, 10, 64});
    op(43, {3, 11, 3});
    op(43, {3, 12, 100});
    op(43, {3, 13, 200});
    op(43, {4, 14, 0});
    op(43, {4, 15, 0x3f800000u});
    op(43, {4, 16, 0x40400000u});
    op(43, {4, 17, 0x3b808081u});
    op(42, {2, 20});
    op(59, {7, 22, 1});
    op(59, {18, 23, 3});
    op(59, {32, 35, 12});
    if (sample) {
        op(25, {91, 4, 1, 0, 0, 0, storage ? 2u : 1u, storage ? 1u : 0u});
        if (!storage) op(27, {92, 91});
        op(32, {93, 0, storage ? 91u : 92u});
        op(59, {93, 94, 0});
        op(23, {95, 4, 2});
        op(23, {100, 3, 2});
    }
    op(54, {1, 40, 0, 5});
    op(248, {41});
    if (shape == Shape::ElseModf) op(59, {19, 25, 7});
    op(61, {6, 50, 22});
    op(81, {4, 51, 50, 0});
    op(81, {4, 52, 50, 1});
    op(184, {2, 53, 51, 16});   // mask
    op(65, {33, 54, 35, 8, 8});
    op(61, {3, 55, 54});
    op(171, {2, 56, 55, 8});
    op(184, {2, 57, 52, 16});
    op(196, {3, 58, 9, 55});
    op(170, {2, 59, 58, 8});   // undefined for a word above 31
    if (shape == Shape::SkipHeldAnd) op(167, {2, 60, 53, 59});
    if (shape == Shape::SkipHeldSelect) op(169, {2, 60, 53, 59, 20});
    const uint32_t setting = shape == Shape::VaryingSetting ? 57u : 56u;
    if (shape == Shape::SelectPredicate)
        op(169, {2, 61, 53, setting, 20});
    else
        op(167, {2, 61, 53, setting});
    if (nested) {
        op(335, {2, 75, 11, 53});
        op(247, {48, 0});
        op(250, {75, 49, 48});
        op(248, {49});
    }
    if (shape == Shape::ElseImageSize || shape == Shape::ElseFetch) op(61, {92, 78, 94});
    if (shape == Shape::ElseFetch) op(100, {91, 101, 78});
    op(335, {2, 62, 11, 61});
    op(247, {44, 0});
    op(250, {62, 42, skip ? 44u : 43u});
    op(248, {42});
    uint32_t then_value = 13;
    if (nested || shape == Shape::ThenLoad || shape == Shape::SkipLoadUnmasked) {
        op(61, {3, 77, 54});
        then_value = 77;
    }
    if (local_chain) {
        op(65, {33, 98, 35, 8, 8});
        op(61, {3, 77, 98});
        then_value = 77;
    }
    if (quad) {
        op(365, {3, 99, 11, 77, 8});
        then_value = 99;
    }
    if (demote) op(5380, {});
    if (shape == Shape::SkipVolatileLoad) {
        op(61, {3, 77, 54, 1});
        then_value = 77;
    }
    const auto row = [&] {
        op(61, {6, 78, 22});
        op(81, {4, 79, 78, 1});
        op(109, {3, 77, 79});
        return 77u;
    };
    if (shape == Shape::SkipInputLoad) then_value = row();
    const auto texel = [&] {
        if (skip) {
            op(61, {92, 78, 94});
            op(100, {91, 101, 78});
        }
        op(80, {100, 96, 55, 8});
        if (shape == Shape::SkipFetchVolatile)
            op(95, {6, 97, 101, 96, 2 | 2048, 8});   // VolatileTexel
        else
            op(95, {6, 97, 101, 96, 2, 8});
        op(81, {4, 79, 97, 0});
        op(109, {3, 77, 79});
        return 77u;
    };
    if (fetch && skip) then_value = texel();
    const auto width = [&] {
        if (skip) op(61, {storage ? 91u : 92u, 78, 94});
        if (storage) {
            op(104, {100, 102, 78});
        } else {
            op(100, {91, 101, 78});
            op(103, {100, 102, 101, 8});
        }
        op(81, {3, 77, 102, 0});
        return 77u;
    };
    if (shape == Shape::SkipDivide) {
        op(136, {4, 79, 51, 17});
        op(109, {3, 77, 79});
        then_value = 77;
    }
    if (shape == Shape::SkipQueryLod) {
        op(80, {95, 96, 51, 52});
        op(61, {92, 78, 94});
        op(105, {95, 97, 78, 96});
        op(81, {4, 79, 97, 0});
        op(109, {3, 77, 79});
        then_value = 77;
    }
    if (storage || shape == Shape::SkipImageSize) then_value = width();
    if (sample && !size && !fetch) {
        op(80, {95, 96, 51, 52});
        op(61, {92, 78, 94});
        if (shape == Shape::SkipSampleLod)
            op(88, {6, 97, 78, 96, 2, 14});
        else
            op(87, {6, 97, 78, 96});
        op(81, {4, 79, 97, 0});
        op(109, {3, 77, 79});
        then_value = 77;
    }
    if (nested || shape == Shape::SkipLoadUnmasked)
        op(83, {3, 63, then_value});
    else
        op(169, {3, 63, 53, then_value, 10});
    op(249, {44});
    if (!skip) {
        op(248, {43});
        uint32_t condition = 53, value = 12;
        if (shape == Shape::ElseLoad) {
            op(61, {3, 70, 54});
            value = 70;
        }
        if (shape == Shape::ElseImageSize) value = width();
        if (shape == Shape::ElseInputLoad) value = row();
        if (shape == Shape::ElseFetch) value = texel();
        if (shape == Shape::ElseDerivative) {
            op(207, {4, 70, 51});
            op(124, {3, 71, 70});
            value = 71;
        }
        if (shape == Shape::ElseDivide) {
            op(134, {3, 70, 12, 55});
            value = 70;
        }
        if (shape == Shape::ElseModf) {
            op(12, {4, 70, 90, 35, 51, 25});
            op(124, {3, 71, 70});
            value = 71;
        }
        if (shape == Shape::ElseAndShift) {
            op(167, {2, 72, 53, 59});
            condition = 72;
        }
        if (shape == Shape::ElseSelectShift) {
            op(169, {2, 72, 53, 59, 20});
            condition = 72;
        }
        if (nested) {
            op(61, {3, 70, 54});
            op(128, {3, 71, 70, 12});
            value = 71;
        }
        if (nested || shape == Shape::UnmaskedElse)
            op(83, {3, 64, value});
        else
            op(169, {3, 64, condition, value, 10});
        op(249, {44});
    }
    op(248, {44});
    if (held) {
        op(245, {2, 73, 20, 42, 60, 41});
        op(169, {3, 65, 73, 12, 10});
    } else if (skip) {
        op(245, {3, 65, 63, 42, 10, 41});
    } else if (nested) {
        op(245, {3, 76, 63, 42, 64, 43});
        op(169, {3, 74, 53, 76, 10});
        op(249, {48});
        op(248, {48});
        op(245, {3, 65, 74, 44, 10, 41});
    } else {
        op(245, {3, 65, 63, 42, 64, 43});
    }
    op(112, {4, 66, 65});
    op(133, {4, 67, 66, 17});
    op(80, {6, 68, 67, 14, 14, 15});
    op(62, {23, 68});
    op(253, {});
    op(56, {});
    return fragment_votes::contract(std::move(w));
}
}   // namespace prosper::test::fragment_lanes
