// Loads and stores by guest address that no window covers, through the guest memory table (ADR 0042).
#include "gpu/memory/guest_memory_table.hpp"
#include "gpu/recompiler/ir/lower/guest_table_load.hpp"
#include "gpu/recompiler/ir/lower/buffer_case_routes.hpp"
#include "gpu/recompiler/ir/lower/flat_case_routes.hpp"
#include "gpu/recompiler/ir/lower/loaded_buffer_format.hpp"
#include "gpu/recompiler/ir/lower/smem_case_routes.hpp"
#include "gpu/recompiler/rdna2_loaded_arbitrary.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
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
    if (!directory || !memory) return std::nullopt;
    const auto binding = [&](GuestTableResource which) -> std::optional<uint32_t> {
        const auto* resource = guest_table_resource(resources, which);
        return resource ? std::optional(resource->binding) : std::nullopt;
    };
    return GuestTableReader{b, directory->binding, memory->binding,
                            binding(GuestTableResource::Misses),
                            binding(GuestTableResource::Written)};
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

// The lanes that write at `place`, after the bit of its page is set.
uint32_t GuestTableReader::mark_written(const RegState& rs, const Place& place,
                                        uint32_t when) const {
    using Layout = GuestMemoryTableLayout;
    const uint32_t wanted = b.land(when, place.present);
    const uint32_t happens = rs.exec_narrowed ? b.land(rs.exec, wanted) : wanted;
    const uint32_t block =
        b.ibin(Op_BitwiseOr,
               b.ibin(Op_ShiftLeftLogical, place.element,
                      b.uconst(Layout::kElementBytesShift - Layout::kWrittenShift)),
               b.ibin(Op_ShiftRightLogical, place.index, b.uconst(Layout::kWrittenShift - 2)));
    b.cbuf_atomic_rtn(
        Op_AtomicOr, b.ibin(Op_ShiftRightLogical, block, b.uconst(5)),
        b.ibin(Op_ShiftLeftLogical, b.uconst(1), b.ibin(Op_BitwiseAnd, block, b.uconst(31))),
        *written, true, happens, b.uconst(0));
    return happens;
}

void GuestTableReader::store(const RegState& rs, const Place& place, uint32_t when, uint32_t value,
                             bool coherent) const {
    if (!written) return;   // a program without it is refused before this
    const uint32_t happens = mark_written(rs, place, when);
    b.cbuf_store_in_element(place.element, place.index, value, memory, happens, coherent);
}

uint32_t GuestTableReader::atomic(const RegState& rs, const Place& place, uint32_t when,
                                  uint32_t op, uint32_t value, uint32_t compare) const {
    if (!written) return b.uconst(0);
    const uint32_t happens = mark_written(rs, place, when);
    return b.cbuf_atomic_in_element(op, place.element, place.index, value, compare, memory,
                                    happens);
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

void note_beyond_scratch(SpirvCompute& b, const ShaderResourceTable* rt, const RegState& rs,
                         uint32_t when, uint32_t first, uint32_t components, uint32_t pc) {
    const auto table = rt ? GuestTableReader::of(b, *rt) : std::nullopt;
    if (!table) return;
    const auto beyond = [&](uint32_t index) {
        return b.logical_not(b.ucmp(Op_ULessThan, index, b.uconst(b.guest_scratch_dwords)));
    };
    uint32_t outside = beyond(first);
    if (components > 1)
        outside = b.lor(outside, beyond(b.ibin(Op_IAdd, first, b.uconst(components - 1))));
    table->note(rs, b.land(when, outside), GuestTableNote::BeyondScratch,
                {b.ibin(Op_ShiftLeftLogical, first, b.uconst(2)), b.uconst(0x70000000u)}, pc);
}

namespace {
// The byte or halfword at byte address `lo` of the dword `word`. A halfword at byte 3 goes on in `next`.
uint32_t narrow_word(SpirvCompute& b, uint32_t word, uint32_t next, uint32_t lo, uint32_t bits,
                     bool sign_extend) {
    const uint32_t shift =
        b.ibin(Op_ShiftLeftLogical, b.ibin(Op_BitwiseAnd, lo, b.uconst(3)), b.uconst(3));
    const uint32_t from_next = b.sel(b.ucmp(Op_IEqual, shift, b.uconst(24)),
                                     b.ibin(Op_ShiftLeftLogical, next, b.uconst(8)), b.uconst(0));
    const uint32_t joined =
        b.ibin(Op_BitwiseOr, b.ibin(Op_ShiftRightLogical, word, shift), from_next);
    return sign_extend ? b.bfe_s(joined, b.uconst(0), b.uconst(bits))
                       : b.bfe_u(joined, b.uconst(0), b.uconst(bits));
}

// What the program or the launch left in a scalar register. sreg_word_may_be_fabricated is no guide
// here: Astro Bot's cs_500571000 writes both words on every path, and they still carry its mark. An
// address that is wrong finds no memory and is noted.
std::optional<uint32_t> scalar_number(const RegState& rs, int reg) {
    for (const auto* words : {&rs.sreg, &rs.sreg_input})
        if (const auto value = words->find(reg); value != words->end()) return value->second;
    return std::nullopt;
}

// A buffer by the descriptor words that the program loaded itself.
struct LoadedBuffer {
    SpirvCompute& b;
    GuestTableReader table;
    std::array<uint32_t, 4> word;
    uint32_t stride, dwords;
    GuestAddress bytes;   // the size
    uint32_t missed;   // some dword in range is not in memory

    static std::optional<LoadedBuffer> of(SpirvCompute& b, const RegState& rs,
                                          const ShaderResourceTable& resources, uint32_t pc,
                                          int descriptor) {
        if (!rs.loads_by_address || !rs.loads_by_address->contains(pc)) return std::nullopt;
        const auto table = GuestTableReader::of(b, resources);
        if (!table) return std::nullopt;
        std::array<uint32_t, 4> word{};
        for (int k = 0; k < 4; ++k) {
            const auto value = scalar_number(rs, descriptor + k);
            if (!value) return std::nullopt;
            word[k] = *value;
        }
        const uint32_t stride = b.bfe_u(word[1], b.uconst(16), b.uconst(14));
        const uint32_t unit = b.sel(b.ucmp(Op_IEqual, stride, b.uconst(0)), b.uconst(1), stride);
        // The size as scalar_buffer_dword_count has it. 2^34 bytes or more is no limit.
        const uint32_t high = b.umul_hi(unit, word[2]);
        const uint32_t low = b.ibin(Op_IMul, unit, word[2]);
        const uint32_t dwords =
            b.sel(b.ucmp(Op_ULessThan, high, b.uconst(4)),
                  b.ibin(Op_BitwiseOr, b.ibin(Op_ShiftRightLogical, low, b.uconst(2)),
                         b.ibin(Op_ShiftLeftLogical, high, b.uconst(30))),
                  b.uconst(~0u));
        return LoadedBuffer{b, *table, word, stride, dwords, {low, high}, b.bfalse()};
    }
    [[nodiscard]] GuestAddress base() const {
        return {word[0], b.ibin(Op_BitwiseAnd, word[1], b.uconst(0xffff))};
    }
    // The dword at `at`, or zero when it is not `inside`.
    uint32_t load(GuestAddress at, uint32_t inside, bool coherent) {
        const auto place = table.find(at);
        missed = b.lor(missed, b.land(inside, b.logical_not(place.present)));
        return b.sel(inside, table.load(place, 0, coherent), b.uconst(0));
    }
    void store(const RegState& rs, GuestAddress at, uint32_t inside, uint32_t value,
               bool coherent) {
        const auto place = table.find(at);
        missed = b.lor(missed, b.land(inside, b.logical_not(place.present)));
        table.store(rs, place, inside, value, coherent);
    }
    uint32_t atomic(const RegState& rs, GuestAddress at, uint32_t inside, uint32_t op,
                    uint32_t value, uint32_t compare) {
        const auto place = table.find(at);
        missed = b.lor(missed, b.land(inside, b.logical_not(place.present)));
        return table.atomic(rs, place, inside, op, value, compare);
    }
    void note(const RegState& rs, uint32_t pc) const {
        table.note(rs, missed, GuestTableNote::NoMemory, base(), pc);
    }
};
}   // namespace

bool SmemCaseRoutes::through_loaded_descriptor(uint32_t n, uint32_t byte_offset) {
    auto buffer = LoadedBuffer::of(b, rs, *rt, in.pc, in.src[0].value);
    if (!buffer) return false;
    const uint32_t first = b.ibin(Op_ShiftRightLogical,
                                  b.ibin(Op_IAdd, byte_offset, b.uconst(in.literal)), b.uconst(2));
    std::array<uint32_t, 16> values{};
    for (uint32_t k = 0; k < n; ++k) {
        const uint32_t dword = k ? b.ibin(Op_IAdd, first, b.uconst(k)) : first;
        const GuestAddress at =
            buffer->base().plus(b, b.ibin(Op_ShiftLeftLogical, dword, b.uconst(2)),
                                b.ibin(Op_ShiftRightLogical, dword, b.uconst(30)));
        values[k] = buffer->load(at, b.ucmp(Op_ULessThan, dword, buffer->dwords), false);
    }
    buffer->note(rs, in.pc);
    for (uint32_t k = 0; k < n; ++k) {
        rs.sreg[in.dst.value + static_cast<int>(k)] = values[k];
        rs.sreg_srt.erase(in.dst.value + static_cast<int>(k));
    }
    end_smem_vcc_data_lifetime(rs, in, n);
    return true;
}

bool SmemCaseRoutes::by_address(uint32_t n) {
    if (!rt || !goes_by_address()) return false;
    const auto table = GuestTableReader::of(b, *rt);
    if (!table) return false;
    std::optional<uint32_t> offset;
    if (in.src[1].kind == OperandKind::InlineInt)
        offset = b.uconst(static_cast<uint32_t>(in.src[1].value));
    else if (in.src[1].kind != OperandKind::Special || in.src[1].value != 125)
        offset = scalar_number(rs, in.src[1].value);
    else
        offset = b.uconst(0);
    if (!offset) return false;
    // The base of an S_BUFFER_LOAD is a descriptor, not an address.
    if (in.opcode >= 0x8) return through_loaded_descriptor(n, *offset);
    const auto lo = scalar_number(rs, in.src[0].value), hi = scalar_number(rs, in.src[0].value + 1);
    if (!lo || !hi) return false;
    const auto start = GuestAddress{*lo, *hi}
                           .plus(b, b.uconst(in.literal),
                                 b.uconst(static_cast<int32_t>(in.literal) < 0 ? ~0u : 0u))
                           .plus(b, *offset, b.uconst(0));
    // At most two pages: those of the first and the last dword.
    const auto first = table->find(start);
    const auto last =
        n > 1 ? table->find(start.plus(b, b.uconst((n - 1) * 4), b.uconst(0))) : first;
    const uint32_t missed = b.logical_not(b.land(first.present, last.present));
    std::array<uint32_t, 16> values{};
    values[0] = table->load(first, 0);
    for (uint32_t k = 1; k < n; ++k) {
        const uint32_t from_last = b.ibin(Op_ISub, last.index, b.uconst(n - 1 - k));
        // The dword is in the first page when it does not wrap within one.
        constexpr uint32_t kInPage = (1u << (GuestMemoryTableLayout::kPageShift - 2)) - 1;
        const uint32_t next_page = b.ucmp(
            Op_UGreaterThan,
            b.ibin(Op_IAdd, b.ibin(Op_BitwiseAnd, first.index, b.uconst(kInPage)), b.uconst(k)),
            b.uconst(kInPage));
        values[k] = table->load(
            {.present = b.bsel(next_page, last.present, first.present),
             .element = b.sel(next_page, last.element, first.element),
             .index = b.sel(next_page, from_last, b.ibin(Op_IAdd, first.index, b.uconst(k)))},
            0);
    }
    table->note(rs, missed, GuestTableNote::NoMemory, start, in.pc);
    // Another use of the same words may be one that the front half looked up.
    const bool descriptor = (in.opcode == 0x2 || in.opcode == 0x3) &&
                            in.src[1].kind == OperandKind::Special && in.src[1].value == 125 &&
                            !rs.smem_raw_wide_data_loads.contains(in.pc);
    for (uint32_t k = 0; k < n; ++k) {
        const int reg = in.dst.value + static_cast<int>(k);
        rs.sreg[reg] = values[k];
        if (descriptor)
            rs.sreg_srt[reg] = in.literal;
        else
            rs.sreg_srt.erase(reg);
    }
    end_smem_vcc_data_lifetime(rs, in, n);
    return true;
}

// Through a descriptor that swizzles (word 1 bit 31) or adds the thread id (word 3 bit 23) nothing is
// stored and a load gives zero, with a note.
bool BufferCaseRoutes::through_loaded_descriptor() {
    if (is_atomic_x2 || is_atomic_fminmax ||
        (is_format && (is_store || in.fmt != Rdna2Format::MUBUF)) || (is_store && raw_subword))
        return false;
    auto buffer = LoadedBuffer::of(b, rs, *rt, in.pc, in.src[1].value);
    if (!buffer || ((is_store || is_atomic) && !buffer->table.written)) return false;
    const uint32_t index = idxen ? val(in.src[0]) : b.uconst(0);
    uint32_t within = b.uconst(offset);   // the part of the address that a record holds
    if (offen)
        within = b.ibin(Op_IAdd, within,
                        val(Operand{OperandKind::VGPR, in.src[0].value + (idxen ? 1 : 0)}));
    const uint32_t from_base = b.ibin(Op_IAdd, within, val(in.src[2]));
    const uint32_t records = b.ibin(Op_IMul, index, buffer->stride);
    const GuestAddress in_buffer =
        GuestAddress{records, b.umul_hi(index, buffer->stride)}.plus(b, from_base, b.uconst(0));
    const GuestAddress start = buffer->base().plus(b, in_buffer.lo, in_buffer.hi);
    // OOB_SELECT 0 and 1 count records, and 0 also keeps an access inside its record.
    const uint32_t oob = b.bfe_u(buffer->word[3], b.uconst(28), b.uconst(2));
    const uint32_t by_record = b.land(b.ucmp(Op_INotEqual, buffer->stride, b.uconst(0)),
                                      b.ucmp(Op_ULessThan, oob, b.uconst(2)));
    const uint32_t record_exists = b.ucmp(Op_ULessThan, index, buffer->word[2]);
    const uint32_t first =
        b.ibin(Op_BitwiseOr, b.ibin(Op_ShiftRightLogical, in_buffer.lo, b.uconst(2)),
               b.ibin(Op_ShiftLeftLogical, in_buffer.hi, b.uconst(30)));
    const uint32_t linear =
        b.ucmp(Op_IEqual,
               b.ibin(Op_BitwiseOr, b.ibin(Op_BitwiseAnd, buffer->word[1], b.uconst(1u << 31)),
                      b.ibin(Op_BitwiseAnd, buffer->word[3], b.uconst(1u << 23))),
               b.uconst(0));
    const uint32_t addressable = b.ucmp(Op_ULessThan, in_buffer.hi, b.uconst(4));
    std::array<uint32_t, 4> values{};
    // Whether an access up to its byte `last` lies in the buffer as a whole.
    const auto holds = [&](uint32_t last) {
        const uint32_t in_record =
            b.lor(b.ucmp(Op_IEqual, oob, b.uconst(1)),
                  b.ucmp(Op_ULessThan, b.ibin(Op_IAdd, within, last), buffer->stride));
        const GuestAddress end = in_buffer.plus(b, last, b.uconst(0));
        const uint32_t in_bytes = b.lor(b.ucmp(Op_ULessThan, end.hi, buffer->bytes.hi),
                                        b.land(b.ucmp(Op_IEqual, end.hi, buffer->bytes.hi),
                                               b.ucmp(Op_ULessThan, end.lo, buffer->bytes.lo)));
        return b.land(linear, b.bsel(by_record, b.land(record_exists, in_record), in_bytes));
    };
    if (is_format) {
        const LoadedBufferFormat format{b, buffer->word[3]};
        const uint32_t inside = holds(b.ibin(Op_ISub, format.bytes(), b.uconst(1)));
        for (uint32_t k = 0; k < n; ++k)
            values[k] = format.component(k, start.lo, [&](uint32_t byte) {
                return buffer->load(start.plus(b, byte, b.uconst(0)),
                                    b.land(inside, format.known()), coherent_load);
            });
        const uint32_t used = b.ucmp(Op_INotEqual, buffer->word[2], b.uconst(0));
        buffer->table.note(rs, b.land(used, b.logical_not(format.known())),
                           GuestTableNote::UnknownFormat, buffer->base(), in.pc);
    }
    if (raw_subword) {
        const uint32_t last = b.uconst(raw_bits / 8 - 1);
        const uint32_t inside = holds(last);
        const uint32_t word = buffer->load(start, inside, coherent_load);
        const uint32_t next =
            raw_bits == 16 ? buffer->load(start.plus(b, last, b.uconst(0)), inside, coherent_load)
                           : b.uconst(0);
        values[0] = narrow_word(b, word, next, start.lo, raw_bits, raw_signed);
    }
    for (uint32_t k = 0; k < n && !raw_subword && !is_format; ++k) {
        const uint32_t in_record =
            b.lor(b.ucmp(Op_IEqual, oob, b.uconst(1)),
                  b.ucmp(Op_ULessThan, b.ibin(Op_IAdd, within, b.uconst(k * 4)), buffer->stride));
        const uint32_t in_bytes = b.land(
            addressable, b.ucmp(Op_ULessThan, b.ibin(Op_IAdd, first, b.uconst(k)), buffer->dwords));
        const uint32_t inside =
            b.land(linear, b.bsel(by_record, b.land(record_exists, in_record), in_bytes));
        const GuestAddress at = start.plus(b, b.uconst(k * 4), b.uconst(0));
        if (is_store)
            buffer->store(
                rs, at, inside,
                read_vector_for_arbitrary_retry(b, rs, in, in.dst.value + static_cast<int>(k), ok),
                coherent_store);
        else if (is_atomic)
            values[k] = buffer->atomic(
                rs, at, inside, atomic_op,
                read_vector_for_arbitrary_retry(b, rs, in, in.dst.value, ok),
                atomic_op == Op_AtomicCompareExchange
                    ? read_vector_for_arbitrary_retry(b, rs, in, in.dst.value + 1, ok)
                    : 0);
        else
            values[k] = buffer->load(at, inside, coherent_load);
    }
    buffer->note(rs, in.pc);
    buffer->table.note(rs, b.logical_not(linear), GuestTableNote::SwizzledBuffer, buffer->base(),
                       in.pc);
    // An atomic gives back what memory held only when GLC asks for it.
    if (is_store || (is_atomic && !in.mubuf_glc)) return true;
    for (uint32_t k = 0; k < n; ++k) {
        const int reg = in.dst.value + static_cast<int>(k);
        const uint32_t old_value = vreg_old(b, rs, reg);
        rs.vreg[reg] = values[k];
        predicate_write(b, rs, reg, old_value);
    }
    return true;
}

std::optional<bool> FlatCaseRoutes::guest_table() {
    if (!rt || !access.valid || in.flat_lds || in.src[0].kind != OperandKind::VGPR ||
        (access.store && access.bits != 32))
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
    if (!table || (access.store && !table->written)) return std::nullopt;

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
    // A flat address may lie in the window of the lane's scratch or of the workgroup's shared memory;
    // a global one may not. CONFIDENCE: HIGH for the two windows. A ray traversal of Little Nightmares
    // III and of Metal Gear Solid Delta pushes with flat_store_dword to 0x70000000 or 0x80000000 in the
    // high dword, and pops the same entries with scratch_load_dword and ds_read_b32.
    const auto window = [&](bool exists, uint32_t high) {
        return !global && exists ? b.ucmp(Op_IEqual, base.hi, b.uconst(high)) : 0u;
    };
    const uint32_t scratch = window(b.guest_scratch && b.guest_scratch_dynamic, 0x70000000u);
    // The pushes of a traversal stand before its first ds_read_b32, which used to declare the memory.
    if (!global && b.launch_reserves_lds) b.declare_lds();
    const uint32_t shared = window(b.lds_var != 0, 0x80000000u);
    uint32_t in_guest_memory = b.btrue();
    for (const uint32_t other : {scratch, shared})
        if (other) in_guest_memory = b.land(in_guest_memory, b.logical_not(other));
    const auto word_index = [&](GuestAddress at) {
        return b.ibin(Op_ShiftRightLogical, at.lo, b.uconst(2));
    };
    // Shared memory has an end as well. The flag stands for this instruction.
    if (shared) b.lds_bounded = true;
    if (scratch)
        note_beyond_scratch(b, rt, rs, scratch, word_index(base), access.components, in.pc);
    uint32_t missed = b.bfalse();
    const auto dword = [&](GuestAddress at) {
        const auto place = table->find(at);
        missed = b.lor(missed, b.land(in_guest_memory, b.logical_not(place.present)));
        uint32_t value = table->load(place, 0, in.flat_glc || in.flat_dlc);
        if (scratch) value = b.sel(scratch, b.guest_scratch_load_at(word_index(at)), value);
        if (shared) value = b.lds_load(word_index(at), true, b.land(rs.exec, shared), value);
        return value;
    };
    std::array<uint32_t, 4> values{};
    for (uint32_t c = 0; c < access.components; ++c) {
        const GuestAddress at = c ? base.plus(b, b.uconst(c * 4), b.uconst(0)) : base;
        if (access.store) {
            const auto place = table->find(at);
            const uint32_t value =
                read_vector_for_arbitrary_retry(b, rs, in, in.dst.value + static_cast<int>(c), ok);
            missed = b.lor(missed, b.land(in_guest_memory, b.logical_not(place.present)));
            table->store(rs, place, in_guest_memory, value, in.flat_glc || in.flat_dlc);
            if (scratch) b.guest_scratch_store_at(word_index(at), value, b.land(rs.exec, scratch));
            if (shared) b.lds_store(word_index(at), value, true, b.land(rs.exec, shared));
            continue;
        }
        values[c] = dword(at);
        if (access.bits == 32) continue;
        const uint32_t next =
            access.bits == 16 ? dword(at.plus(b, b.uconst(1), b.uconst(0))) : b.uconst(0);
        values[c] = narrow_word(b, values[c], next, at.lo, access.bits, access.sign_extend);
    }
    table->note(rs, missed, GuestTableNote::NoMemory, base, in.pc);
    for (uint32_t c = 0; c < access.components && !access.store; ++c) {
        const int reg = in.dst.value + static_cast<int>(c);
        const uint32_t old_value = vreg_old(b, rs, reg);
        rs.vreg[reg] = values[c];
        predicate_write(b, rs, reg, old_value);
    }
    return true;
}
}   // namespace prosper::gpu::ir
