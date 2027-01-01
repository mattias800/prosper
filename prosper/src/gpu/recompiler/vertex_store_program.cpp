#include "gpu/recompiler/vertex_store_program.hpp"

#include "gpu/recompiler/rdna2_cfg_support.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <array>

namespace prosper::gpu {
namespace {
constexpr uint32_t kNop = 0xbf800000u;

bool in_range(uint32_t value, uint32_t first, uint32_t last) {
    return value >= first && value <= last;
}

// rdna2_instruction_may_write_memory counts what it does not know as a store. These only read, or only
// touch a cache.
bool only_reads(const Rdna2Inst& in) {
    if (in.fmt == Rdna2Format::MUBUF)
        return in_range(in.opcode, 0x20, 0x25) || in_range(in.opcode, 0x80, 0x83) ||
               in_range(in.opcode, 0x71, 0x72);
    if (in.fmt == Rdna2Format::MTBUF) return in_range(in.opcode, 0x08, 0x0b);
    if (in.fmt == Rdna2Format::FLAT) return in_range(in.opcode, 0x20, 0x25);
    return in.fmt == Rdna2Format::SMEM;   // RDNA 2 has no scalar stores
}

bool stores(const Rdna2Inst& in) {
    return rdna2_instruction_may_write_memory(in) && !only_reads(in);
}

// The whole program, or nothing: with the blocks that lie past its first end.
std::vector<Rdna2Inst> whole(std::span<const uint32_t> code) {
    std::vector<Rdna2Inst> program;
    rdna2_walk(code.data(), code.size(), program);
    if (program.empty() || !program.back().is_end ||
        !rdna2_append_closed_tail_blocks(code.data(), code.size(), program))
        return {};
    return program;
}

const char* refusal_of(const Rdna2Inst& in) {
    if (in.fmt == Rdna2Format::Unknown) return "stores-without-target:unknown-instruction";
    if (in.fmt == Rdna2Format::DS) return "stores-without-target:group-memory";
    // s_getpc, s_setpc, s_swappc, s_rfe: the program goes on somewhere else, or reads its own text.
    if (in.fmt == Rdna2Format::SOP1 && in_range(in.opcode, 0x1f, 0x22))
        return "stores-without-target:program-counter";
    constexpr uint32_t kAllocateOutput = 9;
    if (in.fmt == Rdna2Format::SOPP && in_range(in.opcode, 0x10, 0x11) &&
        in.simm16 != kAllocateOutput)
        return "stores-without-target:message";
    return nullptr;
}

std::vector<uint32_t> entry(const VertexStoreLaunch& launch) {
    const uint32_t group = VertexStoreRegisters::kGuestUser + launch.guest_user_registers;
    const uint32_t lanes = 0x80u + launch.lanes();   // the inline constant 32 or 64
    // s_lshl_b32 s5, group, 5 or 6: the first vertex
    const uint32_t first = 0x8f058000u | ((launch.wave32 ? 0x85u : 0x86u) << 8u) | group;
    std::vector<uint32_t> words{
        first,
        0x4a020005u,   // v_add_nc_u32 v1, s5, v0
    };
    if (launch.indexed)
        words.insert(words.end(), {
                                      0xbe850302u,   // s_mov_b32 s5, s2
                                      0xbe820304u,   // s_mov_b32 s2, s4
                                      0xe0002000u,
                                      0x80000501u,   // buffer_load_format_x v5, v1, s[0:3], 0 idxen
                                      0xbf8c0000u,   // s_waitcnt 0
                                      0xbe800305u,   // s_mov_b32 s0, s5
                                      0xbe810307u,   // s_mov_b32 s1, s7
                                      first,
                                  });
    else
        words.push_back(0x7e0a0301u);   // v_mov_b32 v5, v1
    words.insert(words.end(), {
                                  0x4a0a0a06u,   // v_add_nc_u32 v5, s6, v5
                                  0x7e100200u | (group + 1),   // v_mov_b32 v8, instance
                                  0x80850504u,   // s_sub_u32 s5, s4, s5
                                  0x83850005u | (lanes << 8u),   // s_min_u32 s5, s5, lanes
                                  0x9302ff05u,
                                  0x00401000u,   // s_mul_i32 s2, s5, 1 << 22 | 1 << 12
                                  0x9303ff05u,
                                  0x00000101u,   // s_mul_i32 s3, s5, 1 << 8 | 1
                                  0x8803ff03u,
                                  0x10000000u,   // s_or_b32 s3, s3, one wave
                                  0x80850500u | lanes,   // s_sub_u32 s5, lanes, s5
                                  // s_lshr_b32 exec_lo, -1, s5 or s_lshr_b64 exec, -1, s5
                                  launch.wave32 ? 0x907e05c1u : 0x90fe05c1u,
                                  0x7e000280u,   // v_mov_b32 v0, 0
                                  0x7e020280u,   // v_mov_b32 v1, 0
                              });
    return words;
}
}   // namespace

bool program_stores_to_memory(std::span<const uint32_t> code) {
    std::vector<Rdna2Inst> program;
    rdna2_walk(code.data(), code.size(), program);
    if (!program.empty() && program.back().is_end)
        rdna2_append_closed_tail_blocks(code.data(), code.size(), program);
    return std::ranges::any_of(program, stores);
}

std::optional<uint32_t> program_reads_user_data_address(std::span<const uint32_t> code) {
    std::vector<Rdna2Inst> program;
    rdna2_walk(code.data(), code.size(), program);
    bool written[2] = {};
    for (const Rdna2Inst& in : program) {
        for (uint32_t source = 0; source < in.n_src; ++source) {
            const Operand& read = in.src[source];
            if (read.kind != OperandKind::SGPR || read.value > 1) continue;
            const bool wide = in.fmt == Rdna2Format::SMEM
                                  ? source == 0   // its base, not its offset
                                  : scalar_alu_source_words(in, source) > 1;
            const bool pair = wide && read.value == 0;
            if (!written[read.value] || (pair && !written[1])) return in.pc;
        }
        for_each_scalar_write(in, [&](int first, uint32_t width) {
            for (int reg = first; reg < 2 && reg < first + static_cast<int>(width); ++reg)
                if (reg >= 0) written[reg] = true;
        });
    }
    return std::nullopt;
}

VertexStoreProgram vertex_program_as_dispatch(std::span<const uint32_t> code,
                                              const VertexStoreLaunch& launch) {
    if (launch.guest_user_registers > VertexStoreRegisters::kMostGuestUser)
        return {{}, "stores-without-target:user-registers"};
    const std::vector<Rdna2Inst> program = whole(code);
    if (program.empty()) return {{}, "stores-without-target:no-end"};
    for (const Rdna2Inst& in : program)
        if (const char* const refusal = refusal_of(in)) return {{}, refusal};

    VertexStoreProgram out{entry(launch)};
    const size_t body = out.words.size();
    out.words.insert(out.words.end(), code.begin(), code.end());
    // Branches are relative, so what is replaced keeps its length.
    for (const Rdna2Inst& in : program)
        if (in.fmt == Rdna2Format::EXP || (in.fmt == Rdna2Format::SOPP && in.opcode == 0x10))
            std::fill_n(out.words.begin() + static_cast<std::ptrdiff_t>(body + in.pc),
                        in.len_dwords, kNop);
    return out;
}

}   // namespace prosper::gpu
