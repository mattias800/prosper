#include "gpu/recompiler/spirv_fragment_guarded_conversion.hpp"

namespace prosper::gpu {
namespace {

constexpr uint32_t kExtInst = 12, kConstant = 43, kConvertFToU = 109, kBitcast = 124, kISub = 130;
constexpr uint32_t kSelect = 169, kFUnordNotEqual = 183, kFOrdLessThan = 184,
                   kFOrdGreaterThanEqual = 190;
constexpr uint32_t kGlslFAbs = 4, kGlslFMin = 37, kGlslFMax = 40;

constexpr uint32_t kZero = 0;
constexpr uint32_t kTwoPow31 = 0x4f000000U, kTwoPow32 = 0x4f800000U,
                   kLargestBelowTwoPow32 = 0x4f7fffffU;

class Matcher {
public:
    explicit Matcher(const GuardedConversionInput& input) : in_(input) {}

    std::optional<uint32_t> source(uint32_t result) const {
        // select(x >= bound, saturated, converted)
        const uint32_t* outer = integer(result, kSelect, 6);
        if (!outer) return std::nullopt;
        const uint32_t* over = instruction(outer[3], kFOrdGreaterThanEqual, 5);
        if (!over) return std::nullopt;
        const uint32_t x = over[3];
        const uint32_t* transport = instruction(x, kBitcast, 4);
        if (!transport || !in_.exact_bitcasts.contains(x) ||
            !in_.float32_types.contains(transport[1]))
            return std::nullopt;
        if (float_constant(over[4], kTwoPow31) && int_constant(outer[4], 0x7fffffffU) &&
            signed_value(outer[5], x))
            return transport[3];
        if (float_constant(over[4], kTwoPow32) && int_constant(outer[4], 0xffffffffU) &&
            unsigned_value(outer[5], x))
            return transport[3];
        return std::nullopt;
    }

private:
    // The instruction's words when `id` is defined by exactly this opcode and length.
    const uint32_t* instruction(uint32_t id, uint32_t op, uint32_t count) const {
        const auto found = in_.definitions.find(id);
        if (found == in_.definitions.end() || found->second >= in_.words.size()) return nullptr;
        const uint32_t* words = in_.words.data() + found->second;
        if ((words[0] & 0xffffU) != op || (words[0] >> 16) != count ||
            count > in_.words.size() - found->second)
            return nullptr;
        return words;
    }
    const uint32_t* integer(uint32_t id, uint32_t op, uint32_t count) const {
        const uint32_t* words = instruction(id, op, count);
        return words && in_.int32_types.contains(words[1]) ? words : nullptr;
    }
    const uint32_t* floating(uint32_t id, uint32_t op, uint32_t count) const {
        const uint32_t* words = instruction(id, op, count);
        return words && in_.float32_types.contains(words[1]) ? words : nullptr;
    }
    bool int_constant(uint32_t id, uint32_t value) const {
        const uint32_t* words = integer(id, kConstant, 4);
        return words && words[3] == value;
    }
    bool float_constant(uint32_t id, uint32_t bits) const {
        const uint32_t* words = floating(id, kConstant, 4);
        return words && words[3] == bits;
    }
    // The first operand of `function(value, constant)`.
    std::optional<uint32_t> bounded(uint32_t id, uint32_t function, uint32_t bits) const {
        const uint32_t* words = floating(id, kExtInst, 7);
        if (!words || !in_.glsl_sets.contains(words[3]) || words[4] != function ||
            !float_constant(words[6], bits))
            return std::nullopt;
        return words[5];
    }
    // select(isnan(x), 0.0, x)
    bool without_nan(uint32_t id, uint32_t x) const {
        const uint32_t* words = floating(id, kSelect, 6);
        if (!words || !float_constant(words[4], kZero) || words[5] != x) return false;
        const uint32_t* nan = instruction(words[3], kFUnordNotEqual, 5);
        return nan && nan[3] == x && nan[4] == x;
    }
    // ConvertFToU(min(abs(without_nan(x)), 2^31))
    bool magnitude(uint32_t id, uint32_t x) const {
        const uint32_t* convert = integer(id, kConvertFToU, 4);
        if (!convert) return false;
        const auto clamped = bounded(convert[3], kGlslFMin, kTwoPow31);
        if (!clamped) return false;
        const uint32_t* absolute = floating(*clamped, kExtInst, 6);
        return absolute && in_.glsl_sets.contains(absolute[3]) && absolute[4] == kGlslFAbs &&
               without_nan(absolute[5], x);
    }
    // select(x < 0, 0 - m, m)
    bool signed_value(uint32_t id, uint32_t x) const {
        const uint32_t* choice = integer(id, kSelect, 6);
        if (!choice || !magnitude(choice[5], x)) return false;
        const uint32_t* negative = instruction(choice[3], kFOrdLessThan, 5);
        const uint32_t* negated = integer(choice[4], kISub, 5);
        return negative && negative[3] == x && float_constant(negative[4], kZero) && negated &&
               int_constant(negated[3], 0) && negated[4] == choice[5];
    }
    // ConvertFToU(min(max(without_nan(x), 0), largest float below 2^32))
    bool unsigned_value(uint32_t id, uint32_t x) const {
        const uint32_t* convert = integer(id, kConvertFToU, 4);
        if (!convert) return false;
        const auto upper = bounded(convert[3], kGlslFMin, kLargestBelowTwoPow32);
        if (!upper) return false;
        const auto lower = bounded(*upper, kGlslFMax, kZero);
        return lower && without_nan(*lower, x);
    }

    const GuardedConversionInput& in_;
};

}  // namespace

std::optional<uint32_t> guarded_conversion_source(const GuardedConversionInput& input,
                                                  uint32_t result) {
    return Matcher(input).source(result);
}

}  // namespace prosper::gpu
