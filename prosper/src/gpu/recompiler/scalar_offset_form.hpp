// What a computed scalar byte offset is made of: index * multiple + constant.
//
// A guest that picks one record of a table computes the offset as `index * record size`, plus the
// place of the wanted field in the record. The index is only known on the GPU; the rest is in code.
#pragma once
#include "gpu/recompiler/rdna2_decode.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace prosper::gpu {
struct ScalarOffsetForm {
    uint32_t multiple = 1;   // 0: the offset is the constant alone
    uint32_t constant = 0;   // modulo 2^32, as the hardware adds
    // The constant, which may be negative, as a place in a record of `stride` bytes.
    uint32_t constant_in(uint32_t stride) const {
        const int64_t rest = static_cast<int32_t>(constant) % int64_t{stride};
        return static_cast<uint32_t>(rest < 0 ? rest + stride : rest);
    }
    bool operator==(const ScalarOffsetForm&) const = default;
};
// The form of scalar register `reg` where instruction `at` reads it. The search stays in that
// instruction's basic block, so a register written before it is {1, 0}: any value. In Wave32 a compare
// writes only VCC_LO.
ScalarOffsetForm scalar_offset_form(std::span<const Rdna2Inst> ins, size_t at, int reg,
                                    bool wave32);

// The forms of the offsets of a program's scalar loads of four and eight dwords. Finding one takes a
// search, and the register walk asks again for every draw and dispatch: work them out once.
class ScalarLoadOffsets {
public:
    ScalarLoadOffsets() = default;
    explicit ScalarLoadOffsets(std::span<const Rdna2Inst> ins);
    // Any value, {1, 0}, for an instruction that is no such load.
    ScalarOffsetForm at(size_t instruction, bool wave32) const;
    uint64_t allocated_bytes() const { return loads_.capacity() * sizeof(Load); }

private:
    struct Load {
        uint32_t instruction = 0;
        std::array<ScalarOffsetForm, 2> forms;   // in a wave of 64, of 32
    };
    std::vector<Load> loads_;   // in program order, without those of any value
};
}   // namespace prosper::gpu
