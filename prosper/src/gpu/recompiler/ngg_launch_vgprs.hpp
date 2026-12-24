// ngg_launch_vgprs.hpp -- whether a merged NGG program can read a launch VGPR nobody supplies.
#pragma once

#include "gpu/recompiler/ir/analysis/word_facts.hpp"

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <vector>

namespace prosper::gpu {

// The per-word facts (ir/analysis) of a program whose `unsupplied` VGPRs hold nothing at launch. They
// follow which lanes a write covered through an if/else, whose second arm runs under
// `saved & ~exec`: Silent Hill 2's vertex programs load v6 in both arms and read it after them.
// Solved at the first question.
class NggLaunchVgprs {
public:
    // `ins` must outlive this.
    NggLaunchVgprs(std::span<const Rdna2Inst> ins, bool wave32,
                   std::initializer_list<int> unsupplied);
    ~NggLaunchVgprs();
    NggLaunchVgprs(const NggLaunchVgprs&) = delete;
    NggLaunchVgprs& operator=(const NggLaunchVgprs&) = delete;

    // Whether every lane that instruction `inst` takes `vgpr` from has been written by then. False
    // when the analysis does not know the read.
    bool reads_written(uint32_t inst, int vgpr);

private:
    struct Solution;
    std::span<const Rdna2Inst> ins_;
    bool wave32_;
    std::vector<int> unsupplied_;
    std::unique_ptr<Solution> solution_;
};

}   // namespace prosper::gpu
