// rdna2_readfirst_route.hpp -- how each V_READFIRSTLANE_B32 of a module got its value.
//
// RDNA2 ISA 70648, VOP1 opcode 2: D = S0 of lane FindFirst1fromLSB(exec), or of lane 0 when EXEC is
// zero. Where the emitter has the whole guest wave (a host subgroup of its size, or a synchronized
// dispatcher phase) it reads that lane. Where it does not, the result is this lane's own value,
// which is the same value only when the active lanes agree. This names each site's case, so that a
// result that can be wrong is reported instead of looking like the others. It observes only: no
// emitted word depends on it.
#pragma once

#include "gpu/recompiler/rdna2_decode.hpp"

#include <cstdint>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace prosper::gpu::ir::analysis {
struct EmittedRoutes;
}

namespace prosper::gpu {
struct SpirvCompute;
struct SpirvCompute;

enum class ReadfirstRoute : uint8_t {
    Wave,   // the first active lane's value
    // This lane's value, and every active lane holds the same one; no lane that was off uses it.
    EqualLanes,
    Waterfall,   // this lane's value inside an index waterfall: each lane runs the body that hardware
    // runs for the lanes holding its value (waterfall_branches)
    OwnLane,   // this lane's value, and nothing shows that the active lanes agree
};
inline constexpr uint32_t kReadfirstRoutes = 4;
const char* readfirst_route_name(ReadfirstRoute route);

struct ReadfirstSite {
    uint32_t pc = 0;
    int dst = 0, src = 0;   // SGPR and VGPR numbers
    ReadfirstRoute route = ReadfirstRoute::OwnLane;
    auto operator<=>(const ReadfirstSite&) const = default;
};

// The emitter's side: `wave` when the value is the first active lane's.
void note_readfirst(SpirvCompute& b, const Rdna2Inst& in, bool wave);

// The read stands in a loop that visits each distinct value once: hardware compares the result with
// the register it came from and runs the body for the lanes that hold it.
bool readfirst_in_waterfall(const std::vector<Rdna2Inst>& ins, uint32_t read_pc);

// Some V_READFIRSTLANE_B32 of the program needs the wave's value. An index waterfall whose back edge is
// dropped (waterfall_branches) gives each lane its own; any other read beside it does not (Little
// Nightmares III's compute program 0x418795600 has one of each, pc 189 and 50).
bool reads_the_waves_first_lane(const std::vector<Rdna2Inst>& ins);

// The structured emitters and the pixel and vertex dispatcher drop an index waterfall's back edge
// (waterfall_branches), so that each lane runs the body once, with its own index: a
// V_READFIRSTLANE_B32 in such a loop has to give the lane its own value. This tells the lowering
// which reads those are while a body is emitted that way. The compute dispatcher takes the back edge,
// and needs hardware's value: its scope is empty.
class LinearizedWaterfalls {
public:
    explicit LinearizedWaterfalls(SpirvCompute& b);   // none
    LinearizedWaterfalls(SpirvCompute& b, const std::vector<Rdna2Inst>& ins,
                         const std::unordered_set<uint32_t>& dropped_branches);
    ~LinearizedWaterfalls();
    LinearizedWaterfalls(const LinearizedWaterfalls&) = delete;
    LinearizedWaterfalls& operator=(const LinearizedWaterfalls&) = delete;

private:
    SpirvCompute& b_;
    std::unordered_set<uint32_t> outer_;
    std::vector<std::pair<uint32_t, uint32_t>> outer_loops_;
};
// Whether `pc` is in the body of such a loop. Every lane compares equal there, each in what is another
// iteration to the guest: a ballot of the result names lanes that the guest's mask does not have.
bool in_linearized_waterfall(const SpirvCompute& b, uint32_t pc);

// Sorted, without duplicates, each with its route. `entry_full` as in LaneAgreement: no instruction
// can switch on a lane that was off at the entry. Not so in a fragment program, which can widen EXEC
// to helper lanes. The proof takes every scalar register for one value of the wave, so what an
// own-lane result feeds is not reported again.
std::vector<ReadfirstSite> explain_readfirst_sites(std::vector<ReadfirstSite> sites,
                                                   const std::vector<Rdna2Inst>& ins,
                                                   uint32_t wave_size, bool entry_full);

// The V_READFIRSTLANE_B32 for which each lane's own value is right, by pc: the active lanes agree
// (EqualLanes), or the read opens an index waterfall (Waterfall). `entry_full` as above.
std::unordered_map<uint32_t, ReadfirstRoute>
exact_own_lane_readfirst(const std::vector<Rdna2Inst>& ins, uint32_t wave_size, bool entry_full);

// Collects the sites of the modules the outermost compiler requests on this thread return.
class ReadfirstCapture {
public:
    ReadfirstCapture();
    ~ReadfirstCapture();
    ReadfirstCapture(const ReadfirstCapture&) = delete;
    ReadfirstCapture& operator=(const ReadfirstCapture&) = delete;
    const std::vector<ReadfirstSite>& sites() const { return sites_; }

private:
    friend void report_readfirst_sites(std::span<const ReadfirstSite> sites);
    std::vector<ReadfirstSite> sites_;
    ReadfirstCapture* previous_;
};
// The compiler has returned the module these sites belong to.
void report_readfirst_sites(std::span<const ReadfirstSite> sites);

// Output-only port, implemented in gpu/diagnostics: announces the own-lane sites.
void observe_readfirst_sites(const char* stage, uint64_t program, uint32_t wave_size,
                             std::span<const ReadfirstSite> sites);

// The same for the validity analysis, while `b` is being emitted (ir/analysis/emission_facts.hpp).
ir::analysis::EmittedRoutes emitted_routes(const SpirvCompute& b);

}   // namespace prosper::gpu
