#include "gpu/recompiler/dispatcher/partial_wave_masks.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>

namespace prosper::gpu::dispatcher {

namespace {

constexpr int kExecLo = 126, kExecHi = 127;

// Can this 64-bit source have a bit set above the launched lanes? A register is judged where it is
// written.
bool constant_above(const Rdna2Inst& in, int source, uint32_t launched) {
    const Operand& from = in.src[source];
    int64_t bits = 0;
    switch (from.kind) {
        case OperandKind::InlineInt: bits = from.value; break;
        case OperandKind::Literal: bits = static_cast<int32_t>(in.literal); break;
        case OperandKind::InlineFloat: return true;
        default: return false;
    }
    return (static_cast<uint64_t>(bits) >> launched) != 0;
}

bool writes_exec(const Rdna2Inst& in) {
    return in.dst.kind != OperandKind::VGPR && in.dst.kind != OperandKind::None &&
           (in.dst.value == kExecLo || in.dst.value == kExecHi);
}

// CONFIDENCE: HIGH -- ISA 70648 12.2/12.3: what each of these does to every bit.
bool sop1_reaches_absent_lanes(const Rdna2Inst& in, uint32_t launched) {
    constexpr uint32_t kXorSaveexec = 0x26u, kAndn2Saveexec = 0x27u;
    switch (in.opcode) {
        case kSop1OpcodeAndSaveexecB64:
        case kSop1OpcodeAndn1SaveexecB64:
        case kSop1OpcodeAndn1WrexecB64: return false;   // a subset of EXEC
        case kSop1OpcodeMovB64:
        case kSop1OpcodeCmovB64:
        case kSop1OpcodeOrSaveexecB64:
        case kXorSaveexec:
        case kAndn2Saveexec:
        case kSop1OpcodeAndn2WrexecB64: return constant_above(in, 0, launched);
        case kSop1OpcodeNotB64:
        case kSop1OpcodeWqmB64: return true;
        default: break;
    }
    // The other S_*_SAVEEXEC and S_*_WREXEC forms invert a source.
    return (in.opcode >= kSop1OpcodeAndSaveexecB64 && in.opcode <= kSop1OpcodeXnorSaveexecB64) ||
           (in.opcode >= kSop1OpcodeAndn1SaveexecB64 &&
            in.opcode <= kSop1OpcodeAndn2WrexecB32) ||
           writes_exec(in);
}

bool sop2_reaches_absent_lanes(const Rdna2Inst& in, uint32_t launched) {
    constexpr uint32_t kXorB64 = 0x13u, kOrn2B64 = 0x17u, kNandB64 = 0x19u, kXnorB64 = 0x1du;
    const auto above = [&](int source) { return constant_above(in, source, launched); };
    switch (in.opcode) {
        case kSop2OpcodeAndB64: return above(0) && above(1);
        case kSop2OpcodeAndn2B64: return above(0);
        case kSop2OpcodeOrB64:
        case kXorB64:
        case kSop2OpcodeCselectB64: return above(0) || above(1);
        case kOrn2B64:
        case kNandB64:
        case kSop2OpcodeNorB64:
        case kXnorB64: return true;
        default: return writes_exec(in);
    }
}

}   // namespace

bool masks_name_launched_lanes_only(const std::vector<Rdna2Inst>& ins, uint32_t launched) {
    return std::ranges::none_of(ins, [&](const Rdna2Inst& in) {
        if (in.fmt == Rdna2Format::SOP1) return sop1_reaches_absent_lanes(in, launched);
        if (in.fmt == Rdna2Format::SOP2) return sop2_reaches_absent_lanes(in, launched);
        return (in.fmt == Rdna2Format::SOPK || in.fmt == Rdna2Format::SMEM) && writes_exec(in);
    });
}

bool mask_counts_exact(const SpirvCompute& b) {
    return b.local_count && (b.local_count % 64u == 0 || b.masks_name_launched_lanes);
}

}   // namespace prosper::gpu::dispatcher
