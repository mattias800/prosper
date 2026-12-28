// Current numeric word provenance beside the independent Wave32 mask-domain facts.
#pragma once
#include "gpu/recompiler/rdna2_decode.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <unordered_set>
#include <vector>
namespace prosper::gpu {
class GuestWordValidity;
struct SpirvCompute;
struct RegState;
struct Wave32DispatchWords {
    std::vector<std::set<int>> masks, ambiguous, pairs, ambiguous_pairs, scalar_words;
    std::vector<bool> reachable, scalar_scc;
    std::unordered_set<uint32_t> scalar_scc_branches;
    // Spill slots (VGPR, lane) that hold data on every path, and the words a V_READLANE of any other
    // slot may have given: those may be a mask, whose data word is a placeholder.
    std::vector<std::set<std::pair<int, int>>> data_slots, mask_slots;
    std::vector<std::set<int>> untyped_reloads;
    std::unordered_set<uint32_t> data_writelanes;   // V_WRITELANE that stores data on every path
    std::unordered_set<uint32_t> mbcnt_words;   // V_MBCNT whose source is a number on every path
    explicit Wave32DispatchWords(std::size_t count);
};
// Whether a branch on VCC leaves VCC_LO's word zero where it finds the mask empty (case_exit.cpp).
// Without the guest's wave as the subgroup, only the common phase after the case knows the answer.
bool keeps_zero_vcc_word(const SpirvCompute& b);
// `guest` answers whether a word is genuine. Null for a vertex program, whose words are not tracked.
bool analyze_wave32_dispatch_words(
    const SpirvCompute& b, const std::vector<Rdna2Inst>& ins, const RegState& initial,
    const std::vector<uint32_t>& starts, const std::vector<std::vector<uint32_t>>& successors,
    const std::set<int>& direct_descriptor_sregs, Wave32DispatchWords& words,
    std::set<int>& static_mask_keys, std::unordered_set<uint32_t>& proven_pair_compares,
    const std::function<std::array<int, 2>(const Rdna2Inst&)>& pair_compare_sources,
    const std::unordered_set<uint32_t>& native_mask_scc_vote_pcs, const GuestWordValidity* guest);
} // namespace prosper::gpu
