// A load by guest address that no window covers, through the guest memory table (ADR 0042).
#include "gpu/memory/guest_memory_table.hpp"
#include "gpu/recompiler/ir/lower/guest_table_load.hpp"
#include "gpu/recompiler/ir/lower/flat_case_routes.hpp"
#include "gpu/recompiler/rdna2_loaded_arbitrary.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <array>
#include <cstdint>
#include <optional>

namespace prosper::gpu::ir {
GuestAddress GuestAddress::plus(SpirvCompute& b, uint32_t low, uint32_t high) const {
    const uint32_t sum = b.ibin(Op_IAdd, lo, low);
    const uint32_t carry = b.sel(b.ucmp(Op_ULessThan, sum, lo), b.uconst(1), b.uconst(0));
    return {sum, b.ibin(Op_IAdd, b.ibin(Op_IAdd, hi, high), carry)};
}

std::optional<GuestTableReader> GuestTableReader::of(SpirvCompute& b,
                                                     const ShaderResourceTable& resources) {
    const auto* directory = guest_table_resource(resources, GuestTableResource::Directory);
    const auto* memory = guest_table_resource(resources, GuestTableResource::Memory);
    const auto* misses = guest_table_resource(resources, GuestTableResource::Misses);
    if (!directory || !memory) return std::nullopt;
    return GuestTableReader{b, directory->binding, memory->binding,
                            misses ? std::optional(misses->binding) : std::nullopt};
}

GuestTableReader::Place GuestTableReader::find(GuestAddress at) const {
    using Layout = GuestMemoryTableLayout;
    const auto shr = [&](uint32_t value, uint32_t by) {
        return b.ibin(Op_ShiftRightLogical, value, b.uconst(by));
    };
    const uint32_t region = b.ibin(
        Op_BitwiseOr, b.ibin(Op_ShiftLeftLogical, at.hi, b.uconst(32 - Layout::kRegionShift)),
        shr(at.lo, Layout::kRegionShift));
    const uint32_t from_first = b.ibin(Op_ISub, region, b.cbuf_load(b.uconst(0), directory));
    const uint32_t known =
        b.land(b.ucmp(Op_IEqual, shr(at.hi, Layout::kRegionShift), b.uconst(0)),
               b.ucmp(Op_ULessThan, from_first, b.cbuf_load(b.uconst(1), directory)));
    // OpSelect does not skip a load, so the index is made safe first.
    const uint32_t list = b.cbuf_load(
        b.ibin(Op_IAdd, b.sel(known, from_first, b.uconst(0)), b.uconst(Layout::kHeaderDwords)),
        directory);
    const uint32_t page = b.ibin(Op_BitwiseAnd, shr(at.lo, Layout::kPageShift),
                                 b.uconst(Layout::kPagesPerRegion - 1));
    const uint32_t entry =
        b.sel(known, b.cbuf_load(b.ibin(Op_IAdd, list, page), directory), b.uconst(0));
    const uint32_t page_in_element =
        b.ibin(Op_BitwiseAnd, entry, b.uconst((1u << Layout::kElementShift) - 1));
    return {
        .present = b.ucmp(Op_UGreaterThanEqual, entry, b.uconst(Layout::kPresent)),
        .element = shr(b.ibin(Op_BitwiseAnd, entry, b.uconst(Layout::kPresent - 1)),
                       Layout::kElementShift),
        .index = b.ibin(
            Op_BitwiseOr,
            b.ibin(Op_ShiftLeftLogical, page_in_element, b.uconst(Layout::kPageShift - 2)),
            b.ibin(Op_BitwiseAnd, shr(at.lo, 2), b.uconst((1u << (Layout::kPageShift - 2)) - 1)))};
}

uint32_t GuestTableReader::load(const Place& place, uint32_t dword, bool coherent) const {
    b.choose_table_element(memory, place.element);
    const uint32_t index = dword ? b.ibin(Op_IAdd, place.index, b.uconst(dword)) : place.index;
    return b.sel(place.present, b.cbuf_load(index, memory, coherent), b.uconst(0));
}

void GuestTableReader::note(const RegState& rs, uint32_t when, GuestTableNote what, GuestAddress at,
                            uint32_t pc) const {
    if (!misses) return;
    // Lanes that do not run may hold anything as an address.
    const uint32_t noted = rs.exec_narrowed ? b.land(rs.exec, when) : when;
    const std::array<uint32_t, 4> words{b.uconst(static_cast<uint32_t>(what)), at.lo, at.hi,
                                        b.uconst(pc)};
    for (uint32_t i = 0; i < words.size(); ++i)
        b.cbuf_store(b.uconst(i), words[i], *misses, true, noted);
}

std::optional<bool> FlatCaseRoutes::guest_table() {
    if (!rt || !access.valid || access.store || in.flat_lds ||
        in.src[0].kind != OperandKind::VGPR)
        return std::nullopt;
    const bool global = in.flat_segment == 2u;
    const bool no_scalar = in.src[1].kind == OperandKind::Special && in.src[1].value == 125;
    const bool scalar =
        global && (in.src[1].kind == OperandKind::SGPR ||
                   (in.src[1].kind == OperandKind::Special && in.src[1].value == 106));
    // FLAT ignores its offset on this hardware generation, so one that has an offset stays refused.
    if (!scalar && !(no_scalar && (global || (in.flat_segment == 0u && !in.literal))))
        return std::nullopt;
    const auto table = GuestTableReader::of(b, *rt);
    if (!table) return std::nullopt;

    const int vaddr = in.src[0].value;
    GuestAddress base{val(in.src[0]), b.uconst(0)};
    if (scalar) {
        Operand high = in.src[1];
        ++high.value;
        base = base.plus(b, val(in.src[1]), val(high));
    } else {
        base.hi = read_vector_for_arbitrary_retry(b, rs, in, vaddr + 1, ok);
    }
    if (in.literal)
        base = base.plus(b, b.uconst(in.literal),
                         b.uconst(static_cast<int32_t>(in.literal) < 0 ? ~0u : 0u));
    uint32_t missed = b.bfalse();
    const auto dword = [&](GuestAddress at) {
        const auto place = table->find(at);
        missed = b.lor(missed, b.logical_not(place.present));
        return table->load(place, 0, in.flat_glc || in.flat_dlc);
    };
    std::array<uint32_t, 4> values{};
    for (uint32_t c = 0; c < access.components; ++c) {
        const GuestAddress at = c ? base.plus(b, b.uconst(c * 4), b.uconst(0)) : base;
        values[c] = dword(at);
        if (access.bits == 32) continue;
        // A halfword at byte 3 continues in the next dword.
        const uint32_t next =
            access.bits == 16 ? dword(at.plus(b, b.uconst(1), b.uconst(0))) : b.uconst(0);
        const uint32_t shift =
            b.ibin(Op_ShiftLeftLogical, b.ibin(Op_BitwiseAnd, at.lo, b.uconst(3)), b.uconst(3));
        const uint32_t from_next =
            b.sel(b.ucmp(Op_IEqual, shift, b.uconst(24)),
                  b.ibin(Op_ShiftLeftLogical, next, b.uconst(8)), b.uconst(0));
        const uint32_t joined =
            b.ibin(Op_BitwiseOr, b.ibin(Op_ShiftRightLogical, values[c], shift), from_next);
        values[c] = access.sign_extend ? b.bfe_s(joined, b.uconst(0), b.uconst(access.bits))
                                       : b.bfe_u(joined, b.uconst(0), b.uconst(access.bits));
    }
    table->note(rs, missed, GuestTableNote::NoMemory, base, in.pc);
    for (uint32_t c = 0; c < access.components; ++c) {
        const int reg = in.dst.value + static_cast<int>(c);
        const uint32_t old_value = vreg_old(b, rs, reg);
        rs.vreg[reg] = values[c];
        predicate_write(b, rs, reg, old_value);
    }
    return true;
}
}   // namespace prosper::gpu::ir
