// Actual bounded SMEM loads must retain scalar-offset, per-component, PC-table and EXEC contracts.
#include "gpu/recompiler/ir/smem_index_cases.hpp"
#include "gpu/recompiler/ir/vector_compare_harness.hpp"
#include "gpu/recompiler/bpermute_spirv_oracle.hpp"
#include "gpu/diagnostics/refused_shader_inputs.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "fixtures/compute_runner.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ios>
#include <string>
#include <system_error>
#include <vector>
using namespace prosper::gpu;
namespace fixture = prosper::test::ir::smem_index;
namespace {
bool save(const std::filesystem::path& path, const std::vector<uint32_t>& words) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(words.data()),
              static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
    out.close();
    return out.good();
}
TEST(IrSmemIndexExecution, ExportsReplaysAndExecutesEveryWitnessBesideMatchedRefusals) {
    namespace fs = std::filesystem;
    using namespace prosper::test::ir;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): the process does not mutate its launch environment.
    const bool configured = std::getenv("PROSPER_IR_WITNESS_DIR") != nullptr;
    const fs::path root = compare_witness_root("ir_smem_index_witness");
    if (!configured) {
        std::error_code ignored;
        fs::remove_all(root, ignored);
    }
    ASSERT_FALSE(fs::exists(root)) << "witness export requires a new directory";
    const fs::path dump = compare_witness_dump("ir_smem_index_witness");
    ASSERT_TRUE(fs::create_directories(dump));
    std::ofstream attributes(root / "attributes.jsonl");
    size_t index = 0, accepted = 0, refused = 0;
    for (const auto& c : fixture::cases()) {
        SCOPED_TRACE(index);
        const auto p = fixture::program(c);
        const uint64_t site = 0x5389000000ull + index * 0x1000;
        const auto module = recompile_compute(p.code.data(), p.code.size(), &p.table, p.config,
                                              {RecompileDiagnosticStage::Compute, site});
        ASSERT_EQ(!module.empty(), c.admitted()) << last_terminal_reject_reason(site);
        const std::string reason = c.admitted() ? "synthetic-witness (no live refusal)"
                                                : last_terminal_reject_reason(site);
        const fs::path stem = dump / ("cs_" + std::to_string(site) + "_" + std::to_string(index));
        ASSERT_TRUE(save(stem.string() + ".bin", p.code));
        ASSERT_TRUE(write_refused_compute_inputs(stem.string() + ".inputs", site, &p.table,
                                                 p.config, reason));
        const auto replay = replay_refused_shader_inputs(
            p.code, read_refused_shader_inputs(stem.string() + ".inputs"));
        ASSERT_EQ(replay.produced, c.admitted()) << replay.reject << " " << replay.incomplete;
        if (c.admitted()) {
            ASSERT_EQ(replay.spirv, module);
            ASSERT_TRUE(save(stem.string() + ".spv", module));
            const auto d = fixture::data(c);
            bpermute_oracle::Interpreter vm(module);
            const auto interpreted = vm.run_buffers(c.wave, {{2, d.cbuf}, {3, d.input}}, 3);
            ASSERT_TRUE(vm.error.empty()) << vm.error;
            ASSERT_EQ(interpreted, d.expected);
            std::vector<uint32_t> actual;
            const auto dummy =
                prosper::test::run_compute(module, std::vector<float>(c.wave), c.wave, c.wave,
                                           d.cbuf, d.input, &actual, c.wave);
            ASSERT_EQ(dummy.size(), c.wave);
            ASSERT_TRUE(save(stem.string() + ".buffer2", d.cbuf));
            ASSERT_TRUE(save(stem.string() + ".buffer3", d.input));
            ASSERT_TRUE(save(stem.string() + ".actual", actual));
            ASSERT_TRUE(save(stem.string() + ".expected", d.expected));
            ASSERT_EQ(actual, d.expected);
            ++accepted;
        } else {
            ASSERT_FALSE(reason.empty());
            ASSERT_EQ(replay.reject, reason);
            ++refused;
        }
        attributes << "{\"index\":" << index++ << ",\"pcrel\":" << c.pcrel << ",\"wave\":" << c.wave
                   << ",\"width\":" << c.width << ",\"component\":" << c.component
                   << ",\"soffset\":" << c.soffset << ",\"immediate\":" << c.immediate
                   << ",\"invalid\":" << int(c.invalid) << ",\"accepted\":" << c.admitted()
                   << ",\"stem\":\"" << stem.filename().string() << "\"}\n";
    }
    attributes.close();
    ASSERT_TRUE(attributes.good());
    EXPECT_EQ(index, 628u);
    EXPECT_EQ(accepted, 620u);
    EXPECT_EQ(refused, 8u);
}
// Super Meat Boy 3D, 007 First Light and Syberia: The World Before carry tables of 1.6 to 2 KiB.
TEST(IrSmemIndexExecution, ALargeTableBehindTheCodeIsReadByIndexAndEndsInZeros) {
    using namespace prosper::test::ir;
    constexpr uint32_t kWords = 448, kLanes = 64;
    constexpr uint32_t kIndices[] = {0, 1, 63, 64, 255, 256, 257, 300, 446, 447, 448, 449, 5000};
    for (uint32_t component = 0; component < 2; ++component) {
        // s[20:23] = {pc + distance, 0, bytes, a buffer of 32-bit words}; v[1:2] = load at v2.
        LaneProgram p = lane_program({0xbe941f00u, 0x801414ffu, 0u, 0x82151580u, 0xbe9603ffu,
                                      kWords * 4u, 0xbe9703ffu, 0x10005004u, 0xe0341000u,
                                      0x80050102u, 0xbf8c3f70u, vop1(1u, 1u, 257u + component)},
                                     kLanes, 64);
        const auto getpc = std::ranges::find(p.code, 0xbe941f00u) - p.code.begin();
        const size_t first = p.code.size();
        p.code[static_cast<size_t>(getpc) + 2] =
            static_cast<uint32_t>((first - static_cast<size_t>(getpc) - 1) * 4u);
        for (uint32_t i = 0; i < kWords; ++i) p.code.push_back(0x5a000000u + i * 7u);
        const auto module = recompile_compute(p.code.data(), p.code.size(), &p.table, p.config);
        ASSERT_FALSE(module.empty());

        LaneInputs in = lane_inputs(0x1a730002u, kLanes);
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
            in.s0[lane] = kIndices[lane % std::size(kIndices)] * 4u;
            in.active[lane] = true;
        }
        std::vector<uint32_t> actual;
        prosper::test::run_compute(module, std::vector<float>(kLanes), kLanes, kLanes, {},
                                   lane_buffer(in), &actual, kLanes);
        ASSERT_GE(actual.size(), kLanes);
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
            const uint32_t word = kIndices[lane % std::size(kIndices)] + component;
            EXPECT_EQ(actual[lane], word < kWords ? 0x5a000000u + word * 7u : 0u)
                << "component " << component << " word " << word;
        }
    }
}
}   // namespace
