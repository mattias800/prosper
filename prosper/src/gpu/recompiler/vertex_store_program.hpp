#pragma once
// A vertex program as a compute program, for a draw that shows nothing and only stores to memory.
// Ninja Gaiden 4 animates its meshes that way: no target, no depth, and a vertex program that writes
// each finished vertex to a buffer. Dispatches have everything a store needs (order, caches, stores by
// address), a draw here has not.

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace prosper::gpu {

// Whether a program of any stage stores to guest memory.
bool program_stores_to_memory(std::span<const uint32_t> code);

// Where the text reads s0 or s1 before it writes them: an NGG program finds the address of its user
// data there. Nothing when it does not.
std::optional<uint32_t> program_reads_user_data_address(std::span<const uint32_t> code);

// What the dispatch must bring. s0..s7 of an NGG vertex program are the hardware's, so they carry:
struct VertexStoreRegisters {
    static constexpr uint32_t kIndexBuffer =
        0;   // s0..s3, the descriptor; not read without indices
    // The address of the guest's user data, which the program finds in s0 and s1. With indices those
    // are taken until the index is read, and s2 repeats the vertex count, so it comes in s2 and s7.
    static constexpr uint32_t kUserDataLow = 0, kUserDataHigh = 1;
    static constexpr uint32_t kIndexedUserDataLow = 2, kIndexedUserDataHigh = 7;
    static constexpr uint32_t kVertexCount = 4;   // of one instance
    static constexpr uint32_t kVertexOffset = 6;   // added to every vertex number
    static constexpr uint32_t kGuestUser =
        8;   // the draw's user registers, as the program has them
    // Group number x counts groups of vertices and y instances. They follow the user registers, and
    // COMPUTE_PGM_RSRC2 can count 31 of those.
    static constexpr uint32_t kMostGuestUser = 31 - kGuestUser;
};

struct VertexStoreLaunch {
    uint32_t guest_user_registers = 0;
    bool indexed = false;
    bool wave32 = false;
    [[nodiscard]] uint32_t lanes() const { return wave32 ? 32 : 64; }
};

struct VertexStoreProgram {
    std::vector<uint32_t> words;
    const char* refusal = nullptr;   // why there are none
};

// `code` is the program of an NGG draw without a geometry stage. One group runs one wave of its
// vertices: an entry sets s0 to s3, v5 (vertex number), v8 (instance) and EXEC as the hardware does, and
// exports become nothing. A vertex that is named twice is run twice, as the hardware may.
VertexStoreProgram vertex_program_as_dispatch(std::span<const uint32_t> code,
                                              const VertexStoreLaunch& launch);

}   // namespace prosper::gpu
