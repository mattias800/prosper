// dispatch_emission.hpp -- what every part of the dispatcher's emission shares.
//
// SPIR-V ids are allocated in call order, so the order of SpirvCompute calls, including calls inside
// one argument list, is part of the emitted module.
#pragma once

#include "gpu/recompiler/dispatcher/dispatch_plan.hpp"
#include "gpu/recompiler/dispatcher/service_recognizers.hpp"
#include "gpu/recompiler/dispatcher/written_words.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/recompiler/unused_scalars.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <utility>

namespace prosper::gpu::dispatcher {

struct DispatchEmission;

// The guest register file between two cases, one Function variable per persisted word or mask.
struct RegisterVariables {
    std::map<int, uint32_t> vgprs, sgprs;
    std::map<int, uint32_t> masks;   // saved wave masks, by low SGPR
    std::map<int, uint32_t> mask_halves;   // reloaded Wave64 mask halves
    std::map<std::pair<int, int>, uint32_t> lane_words, lane_masks;   // (VGPR, lane) spill slots
    std::map<uint32_t, uint32_t> addtid_words;   // ADDTID spill slots, by offset
    uint32_t scc = 0, vcc = 0, exec = 0;
    uint32_t pc = 0;   // the next switch case, NOT a guest pc
    uint32_t active = 0;   // false once this invocation's wave has ended
    uint32_t parked =
        0;   // the wave waits at a barrier; 0 without DispatchShape::has_guest_barrier

    void declare(DispatchEmission& e);
    // Refuses when the caller has no entry VCC and a read could observe that.
    bool initialize(DispatchEmission& e);
};

struct DispatchEmission {
    DispatchEmission(SpirvCompute& builder, RegState& entry, const DispatchRequest& r,
                     const DispatchPlan& p, const ServiceRecognizers& rec)
        : b(builder), initial(entry), request(r), plan(p), recognize(rec), written(p.blocks) {}

    SpirvCompute& b;
    RegState& initial;   // the caller's state; replaced by the terminal state at the end
    const DispatchRequest& request;
    const DispatchPlan& plan;
    const ServiceRecognizers& recognize;
    const WrittenWords written;

    RegisterVariables vars;
    uint32_t zero = 0, no = 0, yes = 0;   // constants shared by all cases
    std::optional<UnreadScalarWords> unread;   // made at the first question
    uint32_t ptr_u32 = 0, ptr_bool = 0;   // cached Function pointer types

    uint32_t word_var() { return b.function_var(b.t_u32, ptr_u32); }
    uint32_t bool_var() { return b.function_var(b.t_bool, ptr_bool); }
};

// The VGPR a service of `in` reads: zero, and noted, when the state holds no value for it.
uint32_t vgpr_or_zero(DispatchEmission& e, const RegState& state, const Rdna2Inst& in, int reg);

constexpr uint32_t kTerminalState = UINT32_MAX;

// Rebuilds the RegState a case starts from. A Function variable holds a value and no validity, so
// the plan's facts decide which reloaded words and masks the case may use. kTerminalState reads the
// state after the loop.
RegState load_state(DispatchEmission& e, uint32_t dispatch = kTerminalState);
// Stores what the case wrote. `service_words`: the scalar words its service writes later, kLostScc
// for SCC. False: refused.
bool save_state(DispatchEmission& e, RegState& state, uint32_t dispatch,
                const std::set<int>& service_words);

}   // namespace prosper::gpu::dispatcher
