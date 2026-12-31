// The FORMAT and DST_SEL of a buffer descriptor that only the running shader knows. The formats come
// from rdna2_buffer_format, so this route and the one with a known descriptor cannot disagree.
#include "gpu/recompiler/ir/lower/loaded_buffer_format.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <optional>

namespace prosper::gpu::ir {
namespace {
enum Kind : uint32_t { kUint, kSint, kUnorm, kSnorm, kFloat };
enum Layout : uint32_t { k8, k16, k32, k10_11_11, k2_10_10_10 };
constexpr uint32_t kFormats = 128, kLayouts = 5;

struct Shape {
    Kind kind;
    Layout layout;
};
std::optional<Shape> shape_of(DataFormat format) {
    switch (format) {
        case DataFormat::Uint8: return Shape{kUint, k8};
        case DataFormat::Sint8: return Shape{kSint, k8};
        case DataFormat::Unorm8: return Shape{kUnorm, k8};
        case DataFormat::Snorm8: return Shape{kSnorm, k8};
        case DataFormat::Uint16: return Shape{kUint, k16};
        case DataFormat::Sint16: return Shape{kSint, k16};
        case DataFormat::Unorm16: return Shape{kUnorm, k16};
        case DataFormat::Snorm16: return Shape{kSnorm, k16};
        case DataFormat::Float16: return Shape{kFloat, k16};
        case DataFormat::Uint32: return Shape{kUint, k32};
        case DataFormat::Sint32: return Shape{kSint, k32};
        case DataFormat::Float32: return Shape{kFloat, k32};
        case DataFormat::Float10_11_11: return Shape{kFloat, k10_11_11};
        case DataFormat::Uint2_10_10_10: return Shape{kUint, k2_10_10_10};
        case DataFormat::Sint2_10_10_10: return Shape{kSint, k2_10_10_10};
        case DataFormat::Unorm2_10_10_10: return Shape{kUnorm, k2_10_10_10};
        case DataFormat::Snorm2_10_10_10: return Shape{kSnorm, k2_10_10_10};
        default: return std::nullopt;
    }
}

// Bits 0-2 the components, or 0 for a format that is not translated; 3-5 the kind; 6-8 the layout;
// from 9 on the bytes of an element.
constexpr uint32_t kKindBit = 3, kLayoutBit = 6, kBytesBit = 9;
std::array<uint32_t, kFormats> make_formats() {
    std::array<uint32_t, kFormats> all{};
    for (uint32_t number = 0; number < kFormats; ++number) {
        DataFormat format{};
        uint32_t components = 0;
        rdna2_buffer_format(number, &format, &components);
        const auto shape = shape_of(format);
        if (!shape) continue;
        const uint32_t bytes = shape->layout > k32 ? 4 : components << shape->layout;
        all.at(number) = components | shape->kind << kKindBit | shape->layout << kLayoutBit |
                         bytes << kBytesBit;
    }
    return all;
}

// Where component `layout * 4 + c` is: bits 0-7 the byte in the element, 8-15 the first bit from
// there, 16-23 the width, 24-31 how far a small float has to go up to be a half.
struct Field {
    uint32_t byte, bit, width;
};
constexpr Field field_of(uint32_t layout, uint32_t c) {
    if (layout <= k32) return {c << layout, 0, 8u << layout};
    if (layout == k10_11_11) return {0, c * 11, c == 2 ? 10u : 11u};
    return {0, c * 10, c == 3 ? 2u : 10u};
}
template <class Fn> std::array<uint32_t, kLayouts * 4> for_fields(Fn&& fn) {
    std::array<uint32_t, kLayouts * 4> all{};
    for (uint32_t i = 0; i < all.size(); ++i) all.at(i) = fn(field_of(i / 4, i % 4));
    return all;
}
}   // namespace

LoadedBufferFormat::LoadedBufferFormat(SpirvCompute& builder, uint32_t descriptor_word3)
    : b(builder), word3(descriptor_word3) {
    static const auto formats = make_formats();
    format = b.constant_table_word(formats, field(word3, 12, 7));
    count = field(format, 0, 3);
    kind = field(format, kKindBit, 3);
    layout = field(format, kLayoutBit, 3);
    bytes_ = field(format, kBytesBit, 5);
    known_ = b.ucmp(Op_INotEqual, count, b.uconst(0));
    one = b.sel(b.ucmp(Op_ULessThan, kind, b.uconst(kUnorm)), b.uconst(1), b.uconst(0x3f800000u));
}

uint32_t LoadedBufferFormat::field(uint32_t word, uint32_t offset, uint32_t bits) const {
    return b.bfe_u(word, b.uconst(offset), b.uconst(bits));
}

uint32_t
LoadedBufferFormat::component(uint32_t k, uint32_t start,
                              const std::function<uint32_t(uint32_t)>& load) const {
    static const auto places = for_fields([](Field f) {
        return f.byte | f.bit << 8u | f.width << 16u | (f.width == 11   ? 4u
                                                        : f.width == 10 ? 5u
                                                                        : 0u)
                                                           << 24u;
    });
    static const auto unorms = for_fields([](Field f) {
        return std::bit_cast<uint32_t>(
            static_cast<float>(1.0 / static_cast<double>((uint64_t{1} << f.width) - 1)));
    });
    static const auto snorms = for_fields([](Field f) {
        return std::bit_cast<uint32_t>(
            static_cast<float>(1.0 / static_cast<double>((uint64_t{1} << (f.width - 1)) - 1)));
    });
    const auto is = [&](uint32_t value, uint32_t what) {
        return b.ucmp(Op_IEqual, value, b.uconst(what));
    };
    // SQ_SEL_0 and _1, then from 4 on the component of the element.
    const uint32_t chosen = field(word3, k * 3, 3);
    const uint32_t of_element = b.ucmp(Op_UGreaterThanEqual, chosen, b.uconst(4));
    const uint32_t source = b.ibin(Op_BitwiseAnd, chosen, b.uconst(3));
    const uint32_t at =
        b.ibin(Op_IAdd, b.ibin(Op_ShiftLeftLogical, layout, b.uconst(2)), source);
    const uint32_t place = b.constant_table_word(places, at);
    const uint32_t byte = field(place, 0, 8);
    const uint32_t word = load(byte);
    // Only 8 and 16 bits can begin inside a dword.
    const uint32_t begins =
        b.sel(b.ucmp(Op_ULessThan, layout, b.uconst(k32)),
              b.ibin(Op_ShiftLeftLogical,
                     b.ibin(Op_BitwiseAnd, b.ibin(Op_IAdd, start, byte), b.uconst(3)), b.uconst(3)),
              field(place, 8, 8));
    const uint32_t width = field(place, 16, 8);
    const uint32_t number = b.bfe_u(word, begins, width);
    const uint32_t integer = b.bfe_s(word, begins, width);
    const uint32_t unorm = b.fbin(Op_FMul, b.cvt_u2f(number), b.constant_table_word(unorms, at));
    const uint32_t snorm =
        b.fext2(Glsl_FMax, b.fbin(Op_FMul, b.cvt_i2f(integer), b.constant_table_word(snorms, at)),
                b.uconst(0xbf800000u));
    const uint32_t half = b.unpack_format_half(
        b.ibin(Op_ShiftLeftLogical, number, field(place, 24, 8)), 0);
    const uint32_t real = b.sel(is(layout, k32), number, half);
    const uint32_t value =
        b.sel(is(kind, kUint), number,
              b.sel(is(kind, kSint), integer,
                    b.sel(is(kind, kUnorm), unorm, b.sel(is(kind, kSnorm), snorm, real))));
    // A component that the format lacks is 0, and the fourth is 1.
    const uint32_t lacking = b.sel(is(source, 3), one, b.uconst(0));
    const uint32_t constant = b.sel(is(chosen, 1), one, b.uconst(0));
    return b.sel(of_element, b.sel(b.ucmp(Op_ULessThan, source, count), value, lacking), constant);
}
}   // namespace prosper::gpu::ir
