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
};
struct Fixture {
    const char* name;
    Shape shape;
    bool admitted;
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
            {"skip_held_select", Shape::SkipHeldSelect, true}};
}

inline std::vector<uint32_t> make_module(Shape shape) {
    std::vector<uint32_t> w{0x07230203u, 0x00010300u, 0, 120, 0};
    const auto op = [&](uint32_t code, std::initializer_list<uint32_t> args) {
        wave_width::instruction(w, code, args);
    };
    const bool skip = shape == Shape::SkipHeldAnd || shape == Shape::SkipHeldSelect;
    op(17, {1});
    op(17, {61});
    op(17, {62});
    op(11, {90, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0});
    op(14, {0, 1});
    op(15, {4, 40, 0x6e69616du, 0, 22, 23});
    op(16, {40, 7});
    op(71, {22, 11, 15});
    op(71, {23, 30, 0});
    op(71, {30, 6, 4});
    op(71, {31, 2});
    op(72, {31, 0, 35, 0});
    op(71, {35, 34, 0});
    op(71, {35, 33, 5});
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
    op(335, {2, 62, 11, 61});
    op(247, {44, 0});
    op(250, {62, 42, skip ? 44u : 43u});
    op(248, {42});
    op(169, {3, 63, 53, 13, 10});
    op(249, {44});
    if (!skip) {
        op(248, {43});
        uint32_t condition = 53, value = 12;
        if (shape == Shape::ElseLoad) {
            op(61, {3, 70, 54});
            value = 70;
        }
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
        if (shape == Shape::UnmaskedElse)
            op(83, {3, 64, value});
        else
            op(169, {3, 64, condition, value, 10});
        op(249, {44});
    }
    op(248, {44});
    if (skip) {
        op(245, {2, 73, 20, 42, 60, 41});
        op(169, {3, 65, 73, 12, 10});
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
