// Calls between compute programs, resolved before translation (#5721).
//
// A ray-tracing program does not contain the hit and miss functions it runs. It loads a 16-byte record
// {function address, data address} from a table with s_buffer_load_dwordx4, moves the function address
// into a register pair, and jumps there with `s_swappc_b64 pair, pair`; the function ends in
// `s_setpc_b64 pair`. Registers are shared: the arguments and results are where both sides put them.
//
// The CPU writes the table, so the functions in it are known when the dispatch is realized. The program
// stays as it is, at the same pcs, and the functions follow it, one copy for each call that can reach them:
//
//     the program; `s_swappc` is now a branch to the first function of its call
//     s_cmp_eq_u32 pair, address        (its low dword, which tells the functions of one table apart)
//     s_cbranch_scc0 next function
//     the function; its return is a branch behind the call
//     s_endpgm                          (the program's own has become a branch to here: it is the end)
//
// A copy for each call, because a shared one would seem to return to every call with the registers of any
// other. The GPU reads the record, so its data is any number to the translation. A function that loads
// descriptors from its data address needs that number known, and has a copy for each record instead:
//
//     s_cmp_eq_u32 offset, 16 * r
//     s_cbranch_scc0 next function
//     s_buffer_load_dwordx4 dst, table, 16 * r     (the record again, now at a constant offset)
//     s_mov_b32 ...                                (the program's own moves out of dst)
//     the function
//
// The resource fold follows those. No address of data is written into the text, because the data moves
// from frame to frame while the functions stay.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace prosper::gpu {
struct Rdna2Inst;

inline constexpr uint32_t kShaderCallRecordBytes = 16;

struct ShaderCall {
    uint32_t call_pc = 0;
    uint32_t load_pc = 0;   // of the record; the table's V# is the one that is live there
    int data =
        -1;   // the register pair that has the record's data address at the call, if one does
};
// The calls of a program, in order. Empty when it makes none; `refusal` says why one is not of the shape
// above.
std::vector<ShaderCall> find_shader_calls(std::span<const Rdna2Inst> program, std::string& refusal);

// Whether a function may load a descriptor through the data address it finds in `data`.
bool function_loads_through(std::span<const uint32_t> words, int data);

struct ShaderCallFunction {
    uint32_t address = 0;   // the low dword
    std::optional<uint32_t> record = {};   // for this one alone
    std::span<const uint32_t> words;   // from its first on
};
struct ShaderCallTarget {
    ShaderCall call;
    // Those in the table, each once or once for each of its records. A call of a record that has none is
    // not expected: it does nothing.
    std::vector<ShaderCallFunction> functions;
};
// The program with every call replaced. Empty, with the reason, when that is not possible.
std::vector<uint32_t> inline_shader_calls(std::span<const uint32_t> program,
                                          std::span<const ShaderCallTarget> calls,
                                          std::string& refusal);
}   // namespace prosper::gpu
