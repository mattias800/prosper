// Reads back from a merged-NGG draw's launch records what the plan put into one of its subgroups.
#pragma once

#include "gpu/execute/ngg_subgroup_draw.hpp"

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace prosper::test {

struct NggLaunchedSubgroup {
    uint32_t waves = 0, instance = 0;
    std::vector<uint32_t> es_vertex;   // the vertex index of each vertex-stage thread
};

inline NggLaunchedSubgroup ngg_launched_subgroup(const prosper::gpu::NggSubgroupDraw& draw,
                                                 uint32_t subgroup) {
    using namespace prosper::gpu;
    uint32_t left = subgroup;
    for (const NggSubgroupRun& run : draw.runs) {
        if (left >= run.blocks) {
            left -= run.blocks;
            continue;
        }
        const NggSubgroupWaveGroup& group = draw.groups.at(run.group);
        NggLaunchedSubgroup found{.waves = group.waves, .instance = 0, .es_vertex = {}};
        const size_t first_wave = size_t{run.first_block + left} * group.waves;
        for (uint32_t wave = 0; wave < group.waves; ++wave)
            for (uint32_t lane = 0; lane < draw.wave_lanes; ++lane) {
                const size_t at =
                    ((first_wave + wave) * draw.wave_lanes + lane) * size_t{kNggLaunchWordsPerLane};
                // s3 bits 0..7: the vertex-stage threads of this wave.
                if (lane >= (group.launch->words.at(at + kNggLaunchS3Word) & 0xffu)) continue;
                found.es_vertex.push_back(group.launch->words.at(at + 5u));
                found.instance = group.launch->words.at(at + 8u);
            }
        return found;
    }
    throw std::out_of_range("no such subgroup");
}

}   // namespace prosper::test
