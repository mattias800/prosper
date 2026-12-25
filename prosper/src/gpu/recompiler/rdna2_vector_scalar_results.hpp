// The SGPRs a vector instruction writes: a lane read, a compare's mask, a carry. An evaluator that
// tracks scalar values and does not model those results has to drop what the registers held.
#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace prosper::gpu {
struct Rdna2Inst;

struct ScalarResults {
    struct Range {
        int base = 0;
        uint32_t width = 0;
    };
    std::array<Range, 3> ranges{};
    uint32_t count = 0;
    const Range* begin() const { return ranges.data(); }
    const Range* end() const { return ranges.data() + count; }
};
// VCC and EXEC included, named or not. Empty for every other format. In Wave32 a mask is one register.
ScalarResults vector_scalar_results(const Rdna2Inst& in, bool wave32);

// The SGPRs that can hold a number such an evaluator knows: those a launch or scalar code writes.
class ScalarValueRegisters {
public:
    explicit ScalarValueRegisters(const std::vector<Rdna2Inst>& program);
    // Does this vector instruction overwrite one of them? At either wave width.
    bool replaced_by(const Rdna2Inst& in) const;

private:
    std::array<bool, 128> holds_{};
};
}   // namespace prosper::gpu
