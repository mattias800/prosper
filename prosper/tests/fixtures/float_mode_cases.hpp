// Operations whose result tells the FLOAT_MODE settings apart, with hand-worked answers
// (AMD 70648 6.4, Table 24). Denormal answers are for the two settings SPIR-V can declare:
// flush both (0) and allow both (3). Rounding answers are for nearest-even (0) and toward zero (3).
#pragma once

#include <cstdint>
#include <vector>

namespace prosper::test::float_mode {

enum class Field { Denorm32, Denorm16, Round32, Round16 };

struct Case {
    const char* name;
    uint32_t op;   // VOP2 opcode
    uint32_t a, b;
    Field field;
    uint32_t zero, three;   // the answer when `field` is 0 or 3
};

inline const std::vector<Case>& cases() {
    static const std::vector<Case> all = {
        {"MUL_F32 subnormal in", 0x08, 0x00400000, 0x40000000, Field::Denorm32, 0, 0x00800000},
        {"MUL_F32 subnormal out", 0x08, 0x00800000, 0x3f000000, Field::Denorm32, 0, 0x00400000},
        {"ADD_F32 subnormal in", 0x03, 0x007fffff, 0x00800000, Field::Denorm32, 0x00800000,
         0x00ffffff},
        {"ADD_F32 subnormal out", 0x03, 0x00800001, 0x80800000, Field::Denorm32, 0, 1},
        {"ADD_F32 inexact", 0x03, 0x3f800000, 0x33c00000, Field::Round32, 0x3f800001, 0x3f800000},
        {"ADD_F32 inexact, negative", 0x03, 0xbf800000, 0xb3c00000, Field::Round32, 0xbf800001,
         0xbf800000},
        {"MUL_F32 inexact", 0x08, 0x3f800001, 0x3fc00000, Field::Round32, 0x3fc00002, 0x3fc00001},
        {"ADD_F16 subnormal in", 0x32, 0x0200, 0x0400, Field::Denorm16, 0x0400, 0x0600},
        {"ADD_F16 inexact", 0x32, 0x3c00, 0x1200, Field::Round16, 0x3c01, 0x3c00},
        {"MUL_F16 subnormal out", 0x35, 0x0400, 0x3800, Field::Denorm16, 0, 0x0200},
    };
    return all;
}

inline uint32_t setting(uint32_t mode, Field field) {
    switch (field) {
        case Field::Round32: return mode & 3;
        case Field::Round16: return (mode >> 2) & 3;
        case Field::Denorm32: return (mode >> 4) & 3;
        case Field::Denorm16: return (mode >> 6) & 3;
    }
    return 0;
}
inline uint32_t answer(const Case& c, uint32_t mode) {
    return setting(mode, c.field) == 3 ? c.three : c.zero;
}
// op vdst, vsrc0, vsrc1
inline uint32_t word(const Case& c, uint32_t vdst, uint32_t vsrc0, uint32_t vsrc1) {
    return (c.op << 25) | (vdst << 17) | (vsrc1 << 9) | (256 + vsrc0);
}

}   // namespace prosper::test::float_mode
