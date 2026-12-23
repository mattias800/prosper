#pragma once
// Modules of the programs in tests/fixtures/lost_scalar_words.hpp.
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace prosper::spv_validation {
// An empty module: the program was refused.
std::vector<std::pair<std::string, std::vector<uint32_t>>> lost_scalar_word_witnesses();
}   // namespace prosper::spv_validation
