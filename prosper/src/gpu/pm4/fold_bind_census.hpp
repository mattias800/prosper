// PROSPER_BINDTRACE: which registers and draws each top-level command stream holds.
#pragma once
#include "gpu/pm4/pm4_decode.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace prosper::gpu {
void report_fold_binds(const std::vector<Pm4Command>& ops, size_t dwords, uint32_t fold,
                       uint8_t origin);
}   // namespace prosper::gpu
