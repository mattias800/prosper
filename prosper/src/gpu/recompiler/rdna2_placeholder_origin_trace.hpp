// Typed backward root slice for diagnostics and the ADR 0038 admission boundary.
#pragma once
#include "gpu/recompiler/rdna2_decode.hpp"
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <unordered_map>
#include <vector>
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/ir/cfg/exec_values.hpp"
#include "gpu/recompiler/ir/cfg/guest_cfg.hpp"

namespace prosper::gpu::detail {
// What a trace needs of the program and never changes while it is compiled. A big program asks for
// thousands of traces, so it is built once and kept with the program.
struct PlaceholderTraceShape {
    explicit PlaceholderTraceShape(const PlaceholderOriginProgram&);
    bool describes(const PlaceholderOriginProgram&) const;
    // The instructions that write `word`, in program order.
    const std::vector<uint32_t>& writers(const struct PlaceholderOriginTrace&,
                                         PlaceholderWord) const;
    // Whether a store to this constant lane may run before the instruction does.
    bool stored_before(const struct PlaceholderOriginTrace&, PlaceholderWord slot,
                       uint32_t index) const;
    // The lane masks of the program and which holds which.
    const ir::cfg::ExecValues& masks() const;

    ir::cfg::GuestCfg cfg;
    std::vector<std::vector<uint32_t>> predecessors;
    std::vector<bool> full_exec;
    std::vector<uint32_t> block_of;
    std::unordered_map<uint32_t, uint32_t> at_pc;
    std::set<int> writelane_destinations;
    // Every DS access is an ADDTID spill or reload, and no two of their offsets share memory.
    bool addtid_spills_only = false;

private:
    const Rdna2Inst* instructions_;
    size_t count_;
    uint32_t wave_size_;
    bool native_interpolation_, entry_full_exec_;
    mutable std::map<PlaceholderWord, std::vector<uint32_t>> writers_;
    mutable std::optional<ir::cfg::ExecValues> masks_;
};

struct PlaceholderOriginTrace {
    const PlaceholderOriginProgram& program;
    std::shared_ptr<const PlaceholderTraceShape> shape;
    const std::vector<std::vector<uint32_t>>& predecessors = shape->predecessors;
    const std::vector<bool>& full_exec = shape->full_exec;
    const std::set<int>& writelane_destinations = shape->writelane_destinations;
    const bool addtid_spills_only = shape->addtid_spills_only;
    explicit PlaceholderOriginTrace(const PlaceholderOriginProgram&);
    bool writes(const Rdna2Inst&, PlaceholderWord) const;
    std::set<int> image_addresses(const Rdna2Inst&) const;
    std::vector<PlaceholderWord> sources(const Rdna2Inst&, PlaceholderWord) const;
    PlaceholderRoots entry(PlaceholderWord) const;
    // Lanes::Active leaves out what a vector write keeps in the lanes EXEC excludes: the roots of what
    // the instructions computed, not of a lane that a later, wider EXEC might read.
    enum class Lanes { All, Active };
    PlaceholderRoots before(uint32_t pc, const std::vector<PlaceholderWord>&,
                            uint32_t work_limit = 1000000, Lanes lanes = Lanes::All) const;
};
} // namespace prosper::gpu::detail
