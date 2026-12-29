// guest_validity.hpp -- DispatchValidity answered by the validity analysis (plan step 9).
//
// The tags come from the plan's own solvers, which ask `defined` whether a word is genuine. The block
// entries are published from the same facts.
#pragma once

#include "gpu/recompiler/dispatcher/region_facts.hpp"
#include "gpu/recompiler/rdna2_guest_word_validity.hpp"

#include <bitset>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <unordered_set>
#include <vector>

namespace prosper::gpu::dispatcher {

class GuestValidity final : public GuestWordValidity {
public:
    GuestValidity(const SpirvCompute& b, const DispatchRequest& request, const RegState& initial,
                  const DispatchPlan& plan);

    bool defined(const Rdna2Inst& in, int word) const override;
    // Fills validity.in and exec_vectors_after. The tags of `plan` are complete by then.
    void publish(DispatchPlan& plan) const;

private:
    using Scalars = std::bitset<256>;   // by scalar register number; SCC is kSccOperand
    void replay_block(uint32_t block);
    EntryValidity entry(uint32_t block, const BlockTags& tags,
                        const DispatchRegisters& registers) const;
    void keep_unnamed(const RegState& initial, const DispatchRegisters& registers);
    void find_nonempty();
    void name_addtid_slots();
    int slot_word(ir::analysis::WordId slot) const;
    // The number EntryValidity::exec_vectors has for a VGPR or an ADDTID slot, or -1.
    int vector_number(ir::analysis::WordId word) const;
    void add_slots(const ir::analysis::FactState& state, uint32_t block, const BlockTags& tags,
                   EntryValidity& result) const;
    bool scalar_defined(const ir::analysis::WordFact& fact, uint32_t block) const;
    // Whether only a reader in the lanes of `exec` may have it (EntryValidity::exec_scalars).
    bool scalar_scoped(const ir::analysis::WordFact& fact, uint32_t block,
                       ir::analysis::LaneSet exec) const;
    void update_scalars(uint32_t block, const ir::analysis::FactState& state, Scalars& known) const;

    const std::vector<Rdna2Inst>& ins_;
    RegionFacts region_;
    bool mask_words_;   // mask_gives_words
    EntryValidity unnamed_;   // what is known of the registers the region does not name
    // Per block: the lane sets that a branch above it proved not empty.
    std::vector<std::vector<ir::analysis::LaneSet>> nonempty_;
    std::vector<Scalars> before_;   // per instruction
    std::map<uint32_t, std::set<int>> exec_vectors_after_, exec_scalars_after_;
    // The one constant M0 of every ADDTID access. Without one, no slot is named.
    std::optional<uint32_t> addtid_m0_;
    std::unordered_set<uint32_t> addtid_reloads_;   // PcValidity::addtid_reload
    std::unordered_set<uint32_t> arbitrary_addtid_reloads_;   // PcValidity::addtid_reload_arbitrary
    std::unordered_set<uint32_t> first_lanes_defined_;   // PcValidity::first_lane_defined
    std::unordered_set<uint32_t> first_lanes_arbitrary_;   // PcValidity::first_lane_arbitrary
    std::unordered_set<uint32_t> arbitrary_scalar_reads_;   // PcValidity::arbitrary_scalar_read
};

}   // namespace prosper::gpu::dispatcher
