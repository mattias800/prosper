// Which loads and stores can go by guest address (ADR 0042): the program has the address, or the
// descriptor, as numbers of its own.
#pragma once
#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <optional>
#include <set>
#include <unordered_set>
#include <vector>

namespace prosper::gpu {
struct ShaderResourceTable;

struct AddressLoad {   // or a store
    uint32_t pc = 0;
    // The descriptor comes from one immediate load on every path: the offset it is published under.
    std::optional<uint32_t> descriptor_key;
    // The scalar loads that the address comes from, and theirs. Each must leave what memory holds, not
    // a placeholder for something that the front half looked up.
    std::set<uint32_t> through;
};

// FLAT and GLOBAL loads and stores, ray tests, and the scalar loads, buffer_load*, buffer_store_dword* and
// 32-bit buffer_atomic_* whose pointer or descriptor the program computed or loaded. Not the tables inside the program itself.
std::vector<AddressLoad> address_loads(const std::vector<Rdna2Inst>& program);

// Whether one of them has no buffer of its own in the table.
bool has_unresolved_address_load(const std::vector<AddressLoad>& loads,
                                 const ShaderResourceTable& resources);

// Those without a buffer and the loads they go through, by pc. `descriptor_fragments`: x2 loads whose
// words are known to end in descriptors that all have a buffer.
std::set<uint32_t>
unresolved_address_loads(const std::vector<AddressLoad>& loads,
                         const ShaderResourceTable& resources,
                         const std::unordered_set<uint32_t>& descriptor_fragments);
}   // namespace prosper::gpu
