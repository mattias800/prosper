// The two default steps: prosper's recompiler, and the test suite's SPIR-V interpreter as the machine.
#include "target.hpp"

#include "fixtures/arbitrary_placeholder.hpp"
#include "fixtures/native_fragment_spirv_oracle.hpp"
#include "gpu/recompiler/bpermute_spirv_oracle.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace prosper::shader_fuzz {
namespace {
using bpermute_oracle::CollectiveSite;
using bpermute_oracle::Interpreter;
using bpermute_oracle::Lane;
constexpr uint32_t kOutputBinding = 3;
constexpr uint32_t kAll = 334, kAny = 335, kBallot = 339, kShuffle = 345, kQuadAny = 5111;
constexpr uint32_t kQuadBroadcast = 365, kSum = 349, kExclusiveScan = 2;

// One subgroup operation of a pixel module, done by the lanes that are at it. The others have left the
// loop or the module; a real subgroup operation leaves them out too.
void collective(Interpreter& vm, std::vector<Lane>& lanes, const CollectiveSite& site) {
    const auto& inst = vm.ins.at(site.pc());
    const auto& a = inst.a;
    std::vector<bool> at_site(lanes.size());
    for (size_t i = 0; i < lanes.size(); ++i) at_site[i] = site.has(lanes[i]);
    const auto here = [&](const Lane& lane) { return at_site.at(&lane - lanes.data()); };
    std::vector<Words> results(lanes.size());
    if (inst.op == kShuffle || inst.op == kQuadBroadcast) {
        for (size_t i = 0; i < lanes.size(); ++i) {
            if (!here(lanes[i])) continue;
            const size_t base = inst.op == kQuadBroadcast ? i - i % 4 : 0;
            const auto from = base + vm.word(lanes[i], a.at(4));
            if (from >= lanes.size() || !here(lanes[from]))
                throw std::runtime_error("shuffle from an absent lane");
            results[i] = vm.value(lanes[from], a.at(3)).words;
        }
    } else if (inst.op == kSum) {
        if (a.at(3) != kExclusiveScan) throw std::runtime_error("unsupported pixel sum");
        uint32_t sum = 0;
        for (size_t i = 0; i < lanes.size(); ++i) {
            if (!here(lanes[i])) continue;
            results[i] = {sum};
            sum += vm.word(lanes[i], a.at(4));
        }
    } else {
        const auto operand = a.at(inst.op == kQuadAny ? 2 : 3);
        const size_t group = inst.op == kQuadAny ? 4 : lanes.size();
        for (size_t base = 0; base < lanes.size(); base += group) {
            Words ballot(4);
            bool all = true, any = false;
            for (size_t i = base; i < base + group; ++i) {
                if (!here(lanes[i])) continue;
                const bool value = vm.boolean(lanes[i], operand);
                ballot[i / 32] |= uint32_t{value} << (i % 32);
                all = all && value;
                any = any || value;
            }
            for (size_t i = base; i < base + group; ++i)
                results[i] = inst.op == kBallot ? ballot : Words{inst.op == kAll ? all : any};
        }
    }
    for (size_t i = 0; i < lanes.size(); ++i) {
        if (!here(lanes[i])) continue;
        vm.set(lanes[i], a.at(1), a.at(0), results[i]);
        ++lanes[i].pc;
    }
}

Words run_pixel(const Words& module, uint32_t count) {
    Interpreter vm(module, 4);
    if (!vm.error.empty()) throw std::runtime_error(vm.error);
    std::vector<Lane> lanes;
    uint32_t output = 0;
    for (uint32_t i = 0; i < count; ++i) {
        auto [lane, sink] = test::native_fragment_lane(
            vm, {},
            {{15, {0x3f000000u, 0x3f000000u, 0, 0x3f800000u}},   // FragCoord
             {23, {}},   // HelperInvocation
             {36, {count, 0, 0, 0}},
             {41, {i, 0, 0, 0}}});
        lanes.push_back(std::move(lane));
        output = sink;
    }
    for (size_t phase = 0; phase < 20000; ++phase) {
        for (auto& lane : lanes) vm.advance(lane);
        const CollectiveSite site(lanes);
        if (site.none()) break;
        const auto op = vm.ins.at(site.pc()).op;
        if (op != kAll && op != kAny && op != kBallot && op != kShuffle && op != kQuadAny &&
            op != kQuadBroadcast && op != kSum)
            throw std::runtime_error("unsupported pixel barrier " + std::to_string(op));
        collective(vm, lanes, site);
    }
    Words out;
    for (const auto& lane : lanes) {
        const auto& colour = lane.memory.at(output);
        if (!lane.done || !colour.valid.at(0)) throw std::runtime_error("a lane exports nothing");
        out.push_back(colour.words.at(0));
    }
    return out;
}

// A module may ask for the lane number of a native subgroup although the target has none. The renderer
// refuses such a module on a host without one, so here it counts as a refusal too.
bool needs_native_subgroup(const Words& module) {
    constexpr uint32_t kOpDecorate = 71, kBuiltIn = 11, kSubgroupId = 40, kSubgroupLane = 41;
    for (size_t at = 5; at + 3 < module.size(); at += std::max(module[at] >> 16, 1u))
        if (module[at] == (4u << 16 | kOpDecorate) && module[at + 2] == kBuiltIn &&
            (module[at + 3] == kSubgroupId || module[at + 3] == kSubgroupLane))
            return true;
    return false;
}

gpu::ComputeShaderConfig compute_config(Target target) {
    auto config = test::arbitrary_placeholder::config();
    config.native_subgroup_size = target == Target::Compute0 ? 0 : kLanes;
    config.only_mask_words_by_ballot = target == Target::Ballot64;
    config.mask_words_retry = true;   // as in a game
    return config;
}
}   // namespace

Words recompile(const Words& code, Target target, std::string& reason) {
    // The refusal table is keyed by address; one address a target keeps it from filling up.
    const uint64_t address = 0x5f00000000ull + (static_cast<uint64_t>(target) << 8);
    Words module;
    if (is_pixel(target)) {
        module = gpu::recompile_fragment(code.data(), code.size(), nullptr, nullptr, UINT32_MAX,
                                         nullptr, lanes(target) == 32,
                                         {gpu::RecompileDiagnosticStage::Fragment, address});
    } else {
        auto resources = test::arbitrary_placeholder::table();
        resources.resources.at(0).size = size_t{kSlots} * kLanes * sizeof(uint32_t);
        module =
            gpu::recompile_compute(code.data(), code.size(), &resources, compute_config(target),
                                   {gpu::RecompileDiagnosticStage::Compute, address});
    }
    if (module.empty()) reason = gpu::last_terminal_reject_reason(address);
    if (target == Target::Compute0 && needs_native_subgroup(module)) {
        reason = "reason=needs-a-native-subgroup";
        module.clear();
    }
    return module;
}

Execution interpret(const Words& module, Target target) {
    if (is_pixel(target)) {
        try {
            return {run_pixel(module, lanes(target)), {}};
        } catch (const std::exception& error) { return {{}, error.what()}; }
    }
    Interpreter vm(module);
    vm.native_subgroup_width = target == Target::Compute0 ? 0 : kLanes;
    vm.partial_collectives = true;   // lanes leave a loop one by one
    vm.supplied_push_constants = compute_config(target).user_sgprs;
    auto words = vm.run(kLanes, Words(size_t{kSlots} * kLanes, 0xdeadbeefu));
    return {std::move(words), vm.error};
}

}   // namespace prosper::shader_fuzz
