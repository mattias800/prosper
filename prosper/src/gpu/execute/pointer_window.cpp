#include "gpu/execute/pointer_window.hpp"

#include "gpu/execute/gpu_execute.hpp"
#include "gpu/recompiler/sopp_cfg.hpp"

#include <algorithm>

namespace prosper::gpu {
namespace {

constexpr uint64_t kFirstGuestAddress = 0x10000;
constexpr uint32_t kNullOffsetField = 125;

SrtUse buffer_at(uint64_t address, uint32_t bytes, uint32_t pc) {
    SrtUse use;
    use.kind = 1;
    use.key = UINT32_MAX;   // no descriptor-table slot: the load's own pc names it
    use.v4 = {static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32u), 0u, 0u};
    use.required_size = bytes;
    use.use_pc = pc;
    return use;
}

}   // namespace

uint32_t pointer_window_bytes(uint64_t address, uint32_t at_least) {
    if (address > UINT64_MAX - kPointerWindowBytes) return 0;
    for (uint32_t bytes = kPointerWindowBytes; bytes > at_least && bytes >= 0x1000u; bytes >>= 1u)
        if (guest_readable(address, bytes)) return bytes;
    return at_least && guest_readable(address, at_least) ? at_least : 0u;
}

bool scalar_offset_varies(const std::vector<Rdna2Inst>& ins, const Rdna2Inst& load,
                          bool offset_known) {
    const Operand& offset = load.src[1];
    if (offset.kind == OperandKind::InlineInt ||
        (offset.kind == OperandKind::Special && offset.value == kNullOffsetField))
        return false;
    if (!offset_known) return true;
    return std::any_of(ins.begin(), ins.end(), [&](const Rdna2Inst& in) {
        return in.pc >= load.pc && sopp_is_branch(in) && sopp_branch_target(in) <= load.pc;
    });
}

std::optional<SrtUse> scalar_pointer_use(const std::vector<Rdna2Inst>& ins, const Rdna2Inst& load,
                                         uint32_t dwords, uint64_t pointer, bool offset_known) {
    if (pointer <= kFirstGuestAddress) return std::nullopt;
    const uint32_t bytes = dwords * static_cast<uint32_t>(sizeof(uint32_t));
    const bool varies = scalar_offset_varies(ins, load, offset_known);
    const uint64_t span = static_cast<uint64_t>(load.literal) + bytes;
    const bool plain = static_cast<int32_t>(load.literal) >= 0 && (load.literal & 3u) == 0u &&
                       (pointer & 3u) == 0u && pointer <= UINT64_MAX - span &&
                       span <= kPointerWindowBytes;
    if (varies) {
        const uint32_t window =
            plain ? pointer_window_bytes(pointer, static_cast<uint32_t>(span)) : 0u;
        if (window) return buffer_at(pointer, window, load.pc);
        if (dwords > 1u) return std::nullopt;
    } else if (dwords >= 4u && (!plain || !guest_readable(pointer, static_cast<uint32_t>(span)))) {
        return std::nullopt;
    }
    return buffer_at(pointer, 0u, load.pc);   // the walk measures the bytes the load reaches
}

SrtUse null_pointer_use(uint32_t pc) {
    SrtUse use = buffer_at(0u, 0u, pc);
    use.zero_record_raw = true;
    return use;
}

bool global_load_has_scalar_base(const Rdna2Inst& in) {
    const bool base = in.src[1].kind == OperandKind::SGPR ||
                      (in.src[1].kind == OperandKind::Special && in.src[1].value == 106);
    return in.fmt == Rdna2Format::FLAT && in.flat_segment == 2u && !in.flat_lds &&
           in.opcode >= 0x08u && in.opcode <= 0x0fu && in.src[0].kind == OperandKind::VGPR && base;
}

std::optional<SrtUse> global_pointer_use(const Rdna2Inst& load, uint64_t pointer) {
    const uint64_t address =
        pointer + static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(load.literal)));
    if (!global_load_has_scalar_base(load) || pointer <= kFirstGuestAddress ||
        address <= kFirstGuestAddress || (address & 3u))
        return std::nullopt;
    const uint32_t window = pointer_window_bytes(address, sizeof(uint32_t));
    if (!window) return std::nullopt;
    return buffer_at(address, window, load.pc);
}

}   // namespace prosper::gpu
