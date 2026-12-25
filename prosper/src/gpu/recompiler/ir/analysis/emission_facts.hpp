// emission_facts.hpp -- what the validity analysis says of a word at the instruction being emitted,
// for a reader about to refuse it (IR_CONTROL_FLOW_PLAN.md step 10).
//
// The placeholder retry (ADR 0038) refuses a VGPR its marks call hard. The marks forget what the
// analysis keeps: an EXEC restored after a loop, lanes another arm covers. While a scope is active
// the emitter's hooks tell it the start states and the programs; it solves a program the first time
// somebody asks, so a compile that refuses nothing pays for no analysis.
//
// CONFIDENCE: HIGH -- a Defined fact is about the guest's word, and the caller needs prosper's. The
// structured route carries a VGPR through every merge and loop by its value, so the two agree but
// for one instruction: v_writelane keeps the lane and drops the VGPR (its slots replace it), and the
// next merge fills the gap with zero. WordFactOptions::lane_write_drops_vgpr says so in the facts.
// Some routes give every lane its own value for v_readfirstlane_b32, so whoever asks says which
// (EmittedRoutes), and what such a read writes is unknown (WordFactOptions::own_lane_readfirsts).
// The same goes for a 32-bit logical op on half of VCC, kept as a number or as lanes.
// The CFG dispatcher also leaves out words its plan calls missing, so nothing is answered there.
#pragma once

#include "gpu/recompiler/ir/analysis/word_facts.hpp"
#include "gpu/recompiler/ir/cfg/exec_value_census.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <unordered_set>
#include <vector>

namespace prosper::gpu::ir::analysis {

// What the emitter has made of the instructions whose result depends on the route it took.
struct EmittedRoutes {
    // v_readfirstlane_b32 (rdna2_readfirst_route.hpp): pcs already emitted with each lane's own
    // value, and whether one at this pc gets the first active lane's. Unset: none does.
    std::vector<uint32_t> own_lane;
    std::function<bool(uint32_t pc)> first_lane;
    // Null or WordFactOptions::never_empty_readfirsts.
    const std::unordered_set<uint32_t>* never_empty = nullptr;
    // WordFactOptions::bool_vcc_halves so far. One emitted later must not become one if an answer
    // counted on its dword: EmissionFacts::counts_on_dword.
    std::vector<uint32_t> bool_vcc_halves;
    uint32_t allocated_vgprs = 0;   // WordFactOptions::allocated_vgprs
    std::vector<uint32_t> chosen_buffer_reads;   // WordFactOptions::chosen_buffer_reads
};

class EmissionFacts final : public cfg::EmissionObserver {
public:
    EmissionFacts() : previous_(cfg::set_emission_consumer(this)) {}
    ~EmissionFacts() override { cfg::set_emission_consumer(previous_); }
    EmissionFacts(const EmissionFacts&) = delete;
    EmissionFacts& operator=(const EmissionFacts&) = delete;
    static EmissionFacts* active();   // null inside an ExecCensusSuspend

    void seed(const WordLaunch& launch, bool begins_program);
    // Whether every value `in` reads in this VGPR is Defined in the lanes it reads it from. False
    // for anything the analysis was not told of.
    bool reads_defined(const Rdna2Inst& in, int vgpr, const EmittedRoutes& routes);
    // Calls `visit` for each VGPR that `in` reads, or writes only a part of, and `wanted` accepts,
    // with what it holds then.
    struct Held {
        Validity in_exec = Validity::Hard;   // in the lanes EXEC has on
        Validity every_lane = Validity::Hard;
    };
    void read_vgprs(const Rdna2Inst& in, const EmittedRoutes& routes,
                    const std::function<bool(int vgpr)>& wanted,
                    const std::function<void(int vgpr, Held)>& visit);
    // Whether answers already given took the result of `in`, a 32-bit logical op on a half of VCC,
    // for a number.
    bool counts_on_dword(const Rdna2Inst& in) const;

private:
    struct Program {
        std::vector<Rdna2Inst> ins;
        cfg::GuestCfg cfg;
        WordLaunch launch;
        bool dispatcher = false;
        bool resumed = false;   // a phase that begins with the emitter's marks, not a launch
        std::vector<uint32_t> readfirsts;   // the pcs of its v_readfirstlane_b32
        cfg::ExecValues values;
        std::unique_ptr<WordFacts> facts;   // null until asked
    };
    void program(const cfg::GuestCfg& cfg, std::span<const Rdna2Inst> ins,
                 bool dispatcher) override;
    void instruction(const Rdna2Inst&) override {}
    static bool begins_with_own_lane_scalars(const Program& program, const EmittedRoutes& routes);
    const WordFacts& solved(Program& program, const EmittedRoutes& routes) const;

    std::vector<std::unique_ptr<Program>> programs_;   // since the last launch, in order
    WordLaunch launch_;
    bool seeded_ = false, resumed_ = false;
    cfg::EmissionObserver* previous_;
};

// Whether the active facts prove a VGPR read that the marks call hard. The caller has made sure that
// prosper holds an SSA value for the register.
bool hard_read_proven(const Rdna2Inst& in, int vgpr, const EmittedRoutes& routes);

}   // namespace prosper::gpu::ir::analysis
