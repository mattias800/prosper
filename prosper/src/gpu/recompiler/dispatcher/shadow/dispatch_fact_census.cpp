// dispatch_fact_census.cpp -- see dispatch_fact_census.hpp.
#include "gpu/recompiler/dispatcher/shadow/dispatch_fact_census.hpp"

#include "gpu/recompiler/dispatcher/shadow/region_comparison.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace prosper::gpu::dispatcher::shadow {

namespace {

thread_local DispatchFactCensus* g_census = nullptr;

// Where plan_facts tracks word validity at all. Elsewhere load_state keeps every reloaded word.
bool plan_tracks_words(const SpirvCompute& b) {
    if (!b.is_compute && !b.is_fragment) return false;
    return b.wave_size == 64 || (b.wave_size == 32 && b.allow_b32_masks);
}

}   // namespace

const char* fact_gap_name(FactGap gap) {
    switch (gap) {
        case FactGap::None: return "none";
        case FactGap::SpillSlot: return "spill-slot";
        case FactGap::MaskHalf: return "mask-half";
        case FactGap::Addtid: return "addtid";
    }
    return "?";
}

const char* fact_effect_name(FactEffect effect) {
    switch (effect) {
        case FactEffect::None: return "none";
        case FactEffect::Admits: return "admits";
        case FactEffect::Refuses: return "refuses";
    }
    return "?";
}

FactEffect fact_effect(const FactCase& c) {
    if (!c.strict || c.resource) return FactEffect::None;
    const auto refused = [&](Validity value) {
        return value == Validity::Hard || (value == Validity::Arbitrary && c.must_be_defined);
    };
    if (refused(c.plan) == refused(c.analysis)) return FactEffect::None;
    return refused(c.plan) ? FactEffect::Admits : FactEffect::Refuses;
}

DispatchFactCensus::DispatchFactCensus() : previous_(std::exchange(g_census, this)) {}

DispatchFactCensus::~DispatchFactCensus() {
    g_census = previous_;
}

DispatchFactCensus* DispatchFactCensus::active() {
    return g_census;
}

DispatchFactCensus::Suspend::Suspend() : suspended_(std::exchange(g_census, nullptr)) {}

DispatchFactCensus::Suspend::~Suspend() {
    g_census = suspended_;
}

size_t DispatchFactCensus::count(FactField field, WordCompare compare, FactGap gap) const {
    return static_cast<size_t>(std::ranges::count_if(cases_, [&](const FactCase& c) {
        return c.field == field && c.compare == compare && c.gap == gap;
    }));
}

void DispatchFactCensus::region(const SpirvCompute& b, const DispatchRequest& request,
                                const RegState& initial, const DispatchPlan& plan, bool solved) {
    FactRegion& record = regions_.emplace_back();
    record.pc = request.ins.front().pc;
    record.blocks = static_cast<uint32_t>(plan.blocks.starts.size());
    record.wave_size = b.wave_size;
    record.resumed = record.pc != 0;
    record.refused = !solved;
    if (!solved || !plan_tracks_words(b)) return;
    const auto start = std::chrono::steady_clock::now();
    const RegionFacts facts(b, request, initial, plan, /*guest_words*/ false);
    record.microseconds =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    if (!facts.facts) return;
    record.compared = true;
    RegionComparison comparison(facts, plan, *this, record);
    comparison.block_entries();
    comparison.pc_proofs();
}

void observe_plan_facts(const SpirvCompute& b, const DispatchRequest& request,
                        const RegState& initial, const DispatchPlan& plan, bool solved) {
    if (g_census) g_census->region(b, request, initial, plan, solved);
}

}   // namespace prosper::gpu::dispatcher::shadow
