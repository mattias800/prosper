#pragma once

#include "gpu/resources/shader_resources.hpp"

#include <cstdint>

namespace prosper::gpu {

// Lets a program load from any address in direct memory (ADR 0042), where the device can bind it. Also
// reports what earlier programs did not find there.
void offer_guest_memory_table(ShaderResourceTable& resources, uint64_t program);
// The same for the pixel program of a draw. What it does not find reads as zero without a report.
void offer_guest_memory_table_to_draw(ShaderResourceTable& resources);

}   // namespace prosper::gpu
