#include "gpu/recompiler/float_mode_support.hpp"

#include "gpu/recompiler/compiler_choices.hpp"

#include <algorithm>
#include <atomic>

namespace prosper::gpu {
namespace {
constexpr uint32_t kUnpublished = 1u << 31;
std::atomic<uint32_t> g_support{kUnpublished};

struct Control {
    const char* field;               // of FLOAT_MODE
    uint32_t mode;                   // the execution mode asked for, 0 when SPIR-V has none
    const char* property;            // "shader...Float", without the width
    uint32_t bit16, bit32, bit64;
    uint32_t independent32, independent_all;
    const char* independence;
};

Control denorm_control(uint32_t field) {
    // 1 and 2 treat inputs and outputs differently; one SPIR-V mode covers both.
    if (field == 0)
        return {"FP_DENORM",
                kModeDenormFlushToZero,
                "shaderDenormFlushToZeroFloat",
                kFloatFlush16,
                kFloatFlush32,
                kFloatFlush64,
                kFloatDenorm32Independent,
                kFloatDenormAllIndependent,
                "denormBehaviorIndependence"};
    return {"FP_DENORM",
            field == 3 ? kModeDenormPreserve : 0,
            "shaderDenormPreserveFloat",
            kFloatPreserve16,
            kFloatPreserve32,
            kFloatPreserve64,
            kFloatDenorm32Independent,
            kFloatDenormAllIndependent,
            "denormBehaviorIndependence"};
}

Control round_control(uint32_t field) {
    // 1 and 2 round to an infinity, which SPIR-V execution modes do not offer.
    if (field == 0)
        return {"FP_ROUND",
                kModeRoundingRte,
                "shaderRoundingModeRTEFloat",
                kFloatRte16,
                kFloatRte32,
                kFloatRte64,
                kFloatRound32Independent,
                kFloatRoundAllIndependent,
                "roundingModeIndependence"};
    return {"FP_ROUND",
            field == 3 ? kModeRoundingRtz : 0,
            "shaderRoundingModeRTZFloat",
            kFloatRtz16,
            kFloatRtz32,
            kFloatRtz64,
            kFloatRound32Independent,
            kFloatRoundAllIndependent,
            "roundingModeIndependence"};
}

class Planner {
public:
    explicit Planner(uint32_t support) : support_(support) {}

    void add(const FloatModeRequest& request, const Control& single, const Control& other) {
        if (request.uses32) add32(single, other);
        if (request.uses16 || request.converts_formats) add16(other);
    }
    void miss(const std::string& why) {
        if (plan_.missing.find(why) != std::string::npos) return;
        if (!plan_.missing.empty()) plan_.missing += ',';
        plan_.missing += why;
    }
    bool declares(uint32_t mode, uint32_t width) const {
        return std::ranges::find(plan_.declarations, FloatModeDeclaration{mode, width}) !=
               plan_.declarations.end();
    }
    FloatModePlan take() { return std::move(plan_); }

private:
    bool usable(const Control& control, uint32_t bit, int width) {
        if (!control.mode) {
            miss(control.field + std::to_string(width) + "-has-no-execution-mode");
            return false;
        }
        if (support_ & bit) return true;
        miss(control.property + std::to_string(width));
        return false;
    }
    void add32(const Control& control, const Control& other) {
        if (!usable(control, control.bit32, 32)) return;
        // VUID-RuntimeSpirv 06289..06292: without independence every width has the same mode.
        if (!(support_ & control.independent32) &&
            (control.mode != other.mode || !(support_ & control.bit16) ||
             !(support_ & control.bit64)))
            return miss(control.independence);
        plan_.declarations.push_back({control.mode, 32});
        if (support_ & control.independent32) return;
        plan_.declarations.push_back({control.mode, 16});
        plan_.declarations.push_back({control.mode, 64});
        wide_done_ |= control.bit16;
    }
    void add16(const Control& control) {
        if (wide_done_ & control.bit16) return;
        if (!usable(control, control.bit16, 16)) return;
        if (support_ & control.independent_all)
            return plan_.declarations.push_back({control.mode, 16});
        // 32_BIT_ONLY: 16 and 64 bits share one mode, as they share one FLOAT_MODE field.
        if (!(support_ & control.independent32) || !(support_ & control.bit64))
            return miss(control.independence);
        plan_.declarations.push_back({control.mode, 16});
        plan_.declarations.push_back({control.mode, 64});
    }

    uint32_t support_;
    uint32_t wide_done_ = 0;
    FloatModePlan plan_;
};

constexpr uint32_t kModeSpecials = 4461;   // SignedZeroInfNanPreserve

// Whether `mode` at `width` is one of the modes here, and which support bit it needs.
uint32_t required_bit(uint32_t mode, uint32_t width) {
    const uint32_t step = width == 16 ? 0 : width == 32 ? 1 : 2;
    switch (mode) {
        case kModeDenormFlushToZero: return kFloatFlush16 << step;
        case kModeDenormPreserve: return kFloatPreserve16 << step;
        case kModeRoundingRte: return kFloatRte16 << step;
        case kModeRoundingRtz: return kFloatRtz16 << step;
        // At 32 and 64 bits it belongs to the float transport and binary64 contracts.
        case kModeSpecials: return width == 16 ? kFloatSpecials16 : 0;
        default: return 0;
    }
}
}   // namespace

void publish_float_mode_support(uint32_t bits) {
    uint32_t before = g_support.load(std::memory_order_relaxed);
    uint32_t after = 0;
    do after = (before & kUnpublished ? kFloatModeSupportAll : before) & bits;
    while (!g_support.compare_exchange_weak(before, after, std::memory_order_release,
                                            std::memory_order_relaxed));
}

uint32_t published_float_mode_support() {
    const uint32_t bits = g_support.load(std::memory_order_acquire);
    return bits & kUnpublished ? 0 : bits;
}

uint32_t requested_float_mode_support() {
    // Not a recorded choice: a recorded sequence must match read for read, and one more read would
    // make every existing recording diverge. A replay therefore uses its own target's answer.
    int64_t value = 0;
    if (supplied_compiler_choice(CompilerChoice::FloatModeSupport, value))
        return static_cast<uint32_t>(value);
    return published_float_mode_support();
}

void reset_float_mode_support_for_test() {
    g_support.store(kUnpublished, std::memory_order_release);
}

FloatModePlan plan_float_mode(const FloatModeRequest& request, uint32_t support) {
    if (!request.uses32 && !request.uses16 && !request.converts_formats) return {};
    if (!request.available)
        return {{}, request.converts_to_half && (support & kFloatSpecials16), "launch-FLOAT_MODE"};
    Planner planner(support);
    const uint32_t denorm32 = (request.mode >> 4) & 3, round32 = request.mode & 3;
    // A width that nothing uses follows the 32-bit field, so that a device whose widths depend on
    // each other can still declare it. Format conversions alone keep their denormals.
    uint32_t denorm16 = denorm32, round16 = round32;
    if (request.uses16 || request.converts_formats) {
        denorm16 = request.uses16 ? (request.mode >> 6) & 3 : 3;
        round16 = (request.mode >> 2) & 3;
    }
    planner.add(request, denorm_control(denorm32), denorm_control(denorm16));
    planner.add(request, round_control(round32), round_control(round16));
    if (request.uses16 && request.converts_formats && planner.declares(kModeDenormFlushToZero, 16))
        planner.miss("format-conversion-under-FP_DENORM16-flush");
    // Without it an overflow to infinity, a NaN and a negative zero are the driver's to choose.
    if (request.converts_to_half && !(support & kFloatSpecials16))
        planner.miss("shaderSignedZeroInfNanPreserveFloat16");
    if (request.rounds_through_pack) planner.miss("shaderFloat16");
    FloatModePlan plan = planner.take();
    plan.half_specials = request.converts_to_half && (support & kFloatSpecials16);
    return plan;
}

bool computes_in_f32(std::span<const uint32_t> words, uint32_t glsl_set) {
    for (size_t at = 0; at < words.size();) {
        const uint32_t length = words[at] >> 16, op = words[at] & 0xffffu;
        if (!length || length > words.size() - at) return true;   // unreadable: assume it does
        // OpConvertFToU..OpQuantizeToF16 (not the two integer width changes), OpFNegate, the
        // OpF* arithmetic, the vector products, the OpFOrd/OpFUnord relations, the derivatives.
        if ((op >= 109 && op <= 116 && op != 113 && op != 114) || op == 127 || op == 129 ||
            op == 131 || op == 133 || op == 136 || op == 140 || op == 141 ||
            (op >= 142 && op <= 148) || (op >= 180 && op <= 191) || (op >= 207 && op <= 215))
            return true;
        if (op == 12 && length >= 5 && words[at + 3] == glsl_set) {
            const uint32_t inst = words[at + 4];
            // GLSL.std.450 instructions on integers: SAbs, SSign, the U/S min, max and clamp, the
            // bit searches. The packs and unpacks are the 16-bit width's.
            static constexpr std::array<uint32_t, 13> kInteger = {5,  7,  38, 39, 41, 42, 44,
                                                                  45, 73, 74, 75, 58, 62};
            if (std::ranges::find(kInteger, inst) == kInteger.end()) return true;
        }
        at += length;
    }
    return false;
}

namespace {
constexpr uint32_t kOpExecutionMode = 16, kOpCapability = 17;

// The declarations of the module's preamble, in order. Stops at the first instruction that can
// only follow the execution modes, so the module body is not walked.
std::vector<FloatModeDeclaration> declared_float_modes(std::span<const uint32_t> spirv) {
    std::vector<FloatModeDeclaration> out;
    for (size_t at = 5; at < spirv.size();) {
        const uint32_t length = spirv[at] >> 16, op = spirv[at] & 0xffffu;
        // OpExtension, OpExtInstImport, OpMemoryModel, OpEntryPoint, the two mode instructions.
        if (!length || length > spirv.size() - at ||
            (op != kOpCapability && op != 10 && op != 11 && op != 14 && op != 15 &&
             op != kOpExecutionMode && op != 331))
            break;
        if (op == kOpExecutionMode && length == 4 && required_bit(spirv[at + 2], spirv[at + 3]))
            out.push_back({spirv[at + 2], spirv[at + 3]});
        at += length;
    }
    return out;
}

enum class Field { Denorm, Rounding, Specials };
Field field_of(uint32_t mode) {
    if (mode == kModeSpecials) return Field::Specials;
    return mode == kModeRoundingRte || mode == kModeRoundingRtz ? Field::Rounding : Field::Denorm;
}

// Leaves what the device takes: a mode it has, and modes that differ only where it lets them.
std::vector<FloatModeDeclaration> admissible(std::vector<FloatModeDeclaration> modes,
                                             uint32_t support) {
    std::erase_if(
        modes, [&](const auto& m) { return !(support & required_bit(m.execution_mode, m.width)); });
    const auto declared = modes;
    std::erase_if(modes, [&](const auto& m) {
        const Field field = field_of(m.execution_mode);
        const bool round = field == Field::Rounding;
        const uint32_t independent32 = round ? kFloatRound32Independent : kFloatDenorm32Independent;
        const uint32_t independent_all =
            round ? kFloatRoundAllIndependent : kFloatDenormAllIndependent;
        return std::ranges::any_of(declared, [&](const auto& other) {
            if (field_of(other.execution_mode) != field ||
                other.execution_mode == m.execution_mode || other.width == m.width)
                return false;
            return !(support &
                     (m.width == 32 || other.width == 32 ? independent32 : independent_all));
        });
    });
    return modes;
}

// Whether a width that this contract does not own also needs SignedZeroInfNanPreserve.
bool wide_specials(std::span<const uint32_t> spirv, uint32_t mode) {
    if (mode != kModeSpecials) return false;
    for (size_t at = 5; at < spirv.size() && (spirv[at] >> 16); at += spirv[at] >> 16)
        if (spirv[at] == (4u << 16 | kOpExecutionMode) && at + 3 < spirv.size() &&
            spirv[at + 2] == mode && spirv[at + 3] != 16)
            return true;
    return false;
}
}   // namespace

size_t strip_unsupported_float_modes(std::vector<uint32_t>& spirv, uint32_t support) {
    const auto declared = declared_float_modes(spirv);
    const auto kept = admissible(declared, support);
    if (kept.size() == declared.size()) return 0;
    std::vector<uint32_t> out(spirv.begin(), spirv.begin() + 5);
    for (size_t at = 5; at < spirv.size();) {
        const uint32_t length = spirv[at] >> 16, op = spirv[at] & 0xffffu;
        if (!length || length > spirv.size() - at) return 0;   // malformed: leave it alone
        bool keep = true;
        if (op == kOpExecutionMode && length == 4 && required_bit(spirv[at + 2], spirv[at + 3]))
            keep = std::ranges::find(kept, FloatModeDeclaration{spirv[at + 2], spirv[at + 3]}) !=
                   kept.end();
        if (op == kOpCapability && length == 2)
            for (const auto& mode : declared)
                if (spirv[at + 1] == float_mode_capability(mode.execution_mode))
                    keep = wide_specials(spirv, mode.execution_mode) ||
                           std::ranges::find(kept, mode.execution_mode,
                                             &FloatModeDeclaration::execution_mode) != kept.end();
        if (keep) out.insert(out.end(), spirv.begin() + at, spirv.begin() + at + length);
        at += length;
    }
    spirv = std::move(out);
    return declared.size() - kept.size();
}

const char* missing_float_feature(std::span<const uint32_t> spirv, uint32_t support) {
    constexpr uint32_t kCapFloat16 = 9;
    if (support & kFloatConvert16) return nullptr;
    // Capabilities come first in a module.
    for (size_t at = 5; at + 1 < spirv.size() && spirv[at] == (2u << 16 | kOpCapability); at += 2)
        if (spirv[at + 1] == kCapFloat16) return "shaderFloat16";
    return nullptr;
}

}   // namespace prosper::gpu
