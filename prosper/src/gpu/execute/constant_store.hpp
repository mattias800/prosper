// constant_store.hpp -- compute programs whose every thread stores the same record: the "clear this
// buffer" programs that engines ship. prosper then knows what the GPU is about to write, and need not
// wait for it to read the value back (gpu/memory/known_fills.hpp).
#pragma once
#include "gpu/recompiler/rdna2_decode.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>

namespace prosper::gpu {

// buffer[first + thread] = value, for the threads with first + thread < limit.
struct ConstantStore {
    struct Word {
        enum class Kind : uint8_t { Constant, UserSgpr, Buffer } kind = Kind::Constant;
        uint32_t value = 0;   // the constant, the register, or a byte offset into the buffer
        uint32_t descriptor = 0;   // the first register of the buffer's V#
        bool operator==(const Word&) const = default;
    };
    uint32_t target = 0;   // the first register of the V# stored to
    uint32_t group_sgpr = 0;   // has to hold the number of the workgroup
    uint32_t words = 0;   // per record
    bool formatted = false;   // the store converts to the descriptor's format
    std::array<Word, 4> value{};
    std::optional<Word> first, limit;
};

// Empty for any program that does, or may do, something else.
std::optional<ConstantStore> constant_store(std::span<const Rdna2Inst> program);

// What a dispatch of such a program writes.
struct GuestFill {
    uint64_t address = 0, bytes = 0;
    uint32_t word = 0;
};
// Empty when a part of the answer is not known: memory that cannot be read now, records with gaps, or
// words that differ. One row of workgroups of 64 threads; `threads` is 0 when all of them are launched.
std::optional<GuestFill> guest_fill(const ConstantStore& store,
                                    std::span<const uint32_t> user_sgprs, uint32_t groups,
                                    uint32_t threads);

}   // namespace prosper::gpu
