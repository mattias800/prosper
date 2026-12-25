// #5225: actual guest-module half FMA results, source selectors and EXEC publication.
// Runtime ineligible arithmetic keeps the original graph; statically ineligible MODEs
// are also exported for an immutable-BASE byte comparison outside this test.
#include <algorithm>
#include <random>
#include <vector>
#include "fixtures/half_fma_reference.hpp"
#include <ios>
#include "fixtures/half_fma_finite.hpp"
#include "fixtures/test_scratch.h"
#include "gpu/diagnostics/refused_shader_inputs.hpp"
#include <gtest/gtest.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
using namespace prosper::test::half_fma;
using namespace prosper::gpu;
namespace {
void check(Kind kind, Shape shape, uint32_t wave, uint32_t offset = 0, uint32_t rsrc1 = 0xc0000) {
    SCOPED_TRACE(std::string(name(kind)) + " wave=" + std::to_string(wave) +
                 " selectors=" + std::to_string(shape.low) + "/" + std::to_string(shape.high) +
                 " form=" + std::to_string(shape.form));
    const auto in = inputs(kind, offset);
    const auto old = compile(kind, shape, wave, legacy_mode(rsrc1));
    const auto module = compile(kind, shape, wave, rsrc1);
    ASSERT_FALSE(old.empty());
    ASSERT_FALSE(module.empty());
    std::string error;
    const auto fallback = execute(old, in, error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_EQ(fallback.size(), 64u);
    const auto out = execute(module, in, error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_EQ(out.size(), 64u);
    for (size_t lane = 0; lane < in.lanes(); ++lane)
        EXPECT_EQ(out[lane], profile(rsrc1, shape) ? expected(kind, shape, in, lane, fallback[lane])
                                                   : fallback[lane])
            << "lane=" << lane;
}
std::vector<Shape> shapes(Kind kind) {
    std::vector<Shape> out = {{}};
    for (uint32_t form = 1; form <= (kind == Kind::PackedMac ? 5u : 6u); ++form) {
        Shape shape;
        shape.form = form;
        out.push_back(shape);
    }
    if (kind != Kind::PackedMac)
        for (uint32_t k = 1; k <= 7; ++k) {
            Shape shape;
            shape.low = k | (kind == Kind::Native ? (k & 1) << 3 : 0);
            shape.high = 7 - k;
            shape.neg_low = k;
            shape.neg_high = 7 - k;
            if (kind == Kind::Native) shape.absolute = (k + 1) & 7;
            out.push_back(shape);
        }
    if (kind == Kind::Native)
        for (uint32_t omod : {1u, 2u, 3u}) {
            Shape s;
            s.omod = omod;
            out.push_back(s);
        }
    if (kind != Kind::PackedMac) {
        Shape s;
        s.clamp = true;
        out.push_back(s);
    }
    return out;
}
}   // namespace
TEST(IrHalfFmaFiniteExecution, BothKnownWitnessesChangeTheActualGuestResult) {
    EXPECT_EQ(reference(0xb838, 0x0b96, 0x36dc).bits, 0x36db);
    EXPECT_EQ(reference(0x3c01, 0x3e00, 0x8001).bits, 0x3e01);
    for (uint32_t wave : {32u, 64u}) {
        for (Kind kind : {Kind::Packed, Kind::PackedMac}) {
            std::string error;
            const auto old = execute(compile(kind, {}, wave, 0), inputs(kind), error);
            ASSERT_TRUE(error.empty()) << error;
            const auto out = execute(compile(kind, {}, wave), inputs(kind), error);
            ASSERT_TRUE(error.empty()) << error;
            ASSERT_EQ(old.size(), 64u);
            ASSERT_EQ(out.size(), 64u);
            EXPECT_EQ(out[4], 0x3e0136dbu);
            EXPECT_EQ(old[4], 0x3e0236dcu);
            EXPECT_EQ(out[0], inputs(kind).old_d[0]);
        }
        Shape s;
        s.low = 7;
        std::string error;
        const auto out = execute(compile(Kind::Native, s, wave), inputs(Kind::Native), error);
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_EQ(out.size(), 64u);
        EXPECT_EQ(out[4] & 0xffffu, 0x3e01u);
        EXPECT_EQ(out[4] & 0xffff0000u, inputs(Kind::Native).old_d[4] & 0xffff0000u);
    }
}
TEST(IrHalfFmaFiniteExecution, ClampAppliesToTheOnceRoundedHalf) {
    // Lane 4, low half: the exact sum is just below the 36db/36dc midpoint, inside [0, 1]. The
    // high half's 3e01 (1.5009765625) clamps to 1.0. The old graph rounds the low half twice.
    Shape s;
    s.clamp = true;
    for (uint32_t wave : {32u, 64u}) {
        std::string error;
        const auto old = execute(compile(Kind::Packed, s, wave, 0), inputs(Kind::Packed), error);
        ASSERT_TRUE(error.empty()) << error;
        const auto out = execute(compile(Kind::Packed, s, wave), inputs(Kind::Packed), error);
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_EQ(old.size(), 64u);
        ASSERT_EQ(out.size(), 64u);
        EXPECT_EQ(old[4], 0x3c0036dcu);
        EXPECT_EQ(out[4], 0x3c0036dbu);
        for (Kind kind : {Kind::Native, Kind::Packed})
            for (uint32_t offset : {0u, 64u}) check(kind, s, wave, offset);
    }
}
// The VOP2 forms: V_FMAC_F16 (0x36), V_FMAMK_F16 (0x37) and V_FMAAK_F16 (0x38).
TEST(IrHalfFmaFiniteExecution, TheTwoSourceFormsPlaceTheirConstantAndKeepTheHighHalf) {
    constexpr uint16_t kConstant = 0x3a01;   // about 0.75; the high half of the literal is not read
    const auto in = inputs(Kind::PackedMac);
    for (uint32_t op : {0x36u, 0x37u, 0x38u})
        for (uint32_t src0 : {256u + kVsrc0, 242u})   // a register, and 1.0
            for (uint32_t wave : {32u, 64u}) {
                SCOPED_TRACE(::testing::Message() << op << " src0=" << src0 << " wave=" << wave);
                std::vector<uint32_t> code = {vop2(op, kVdst, src0)};
                if (op != 0x36u) code.push_back(0x45670000u | kConstant);
                auto p = lane_program(code, 64, wave, false);
                p.config.compute_pgm_rsrc1 = 0xc0000;
                const auto module =
                    recompile_compute(p.code.data(), p.code.size(), &p.table, p.config);
                ASSERT_FALSE(module.empty());
                std::string error;
                const auto out = execute(module, in, error);
                ASSERT_TRUE(error.empty()) << error;
                ASSERT_EQ(out.size(), 64u);
                size_t compared = 0;
                for (size_t lane = 0; lane < in.lanes(); ++lane) {
                    const uint32_t old = in.old_d[lane];
                    if (!in.active[lane]) {
                        EXPECT_EQ(out[lane], old) << "lane=" << lane;
                        continue;
                    }
                    EXPECT_EQ(out[lane] >> 16, old >> 16) << "lane=" << lane;
                    const auto s0 = src0 == 242u ? uint16_t(0x3c00) : uint16_t(in.s0[lane]);
                    const auto s1 = uint16_t(in.s1[lane]);
                    const auto want = op == 0x36u   ? reference(s0, s1, uint16_t(old))
                                      : op == 0x37u ? reference(s0, kConstant, s1)
                                                    : reference(s0, s1, kConstant);
                    if (!want.eligible) continue;
                    EXPECT_EQ(out[lane] & 0xffffu, want.bits) << "lane=" << lane;
                    ++compared;
                }
                EXPECT_GT(compared, 8u);
            }
}
TEST(IrHalfFmaFiniteExecution, VaryingLanesBothWavesAndInactiveDestinationsUseIndependentAnswers) {
    for (Kind kind : kKinds)
        for (uint32_t wave : {32u, 64u})
            for (uint32_t offset : {0u, 64u}) check(kind, {}, wave, offset);
}
TEST(IrHalfFmaFiniteExecution, NativeSourceSelectorsAndBothDestinationHalvesStayIndependent) {
    for (uint32_t sel = 0; sel < 16; ++sel)
        for (uint32_t wave : {32u, 64u}) {
            Shape s;
            s.low = sel;
            check(Kind::Native, s, wave);
        }
}
TEST(IrHalfFmaFiniteExecution, PackedLowAndHighSelectorsNegationAndSourceAliasesKeepTheirOwners) {
    for (Kind kind : kKinds)
        for (const auto shape : shapes(kind))
            for (uint32_t wave : {32u, 64u}) check(kind, shape, wave);
}
TEST(IrHalfFmaFiniteExecution, F32ModeBitsAreIndependentAndOtherHalfProfilesKeepTheLegacyGraph) {
    for (Kind kind : kKinds)
        for (uint32_t mode :
             {0u, 0x30u, 0x40u, 0x80u, 0xc0u, 0xc3u, 0xf0u, 0xf3u, 0xc4u, 0xc8u, 0xccu})
            check(kind, {}, 64, 0, mode << 12);
    for (Kind kind : kKinds) check(kind, {}, 64, 0, UINT32_MAX);
}
TEST(IrHalfFmaFiniteExecution, PackedRuntimeEligibilityIsSelectedSeparatelyForEachHalf) {
    for (Kind kind : {Kind::Packed, Kind::PackedMac})
        for (bool high_fallback : {false, true}) {
            auto in = inputs(kind);
            const uint32_t shift = high_fallback ? 16 : 0;
            for (size_t lane = 0; lane < in.lanes(); ++lane) {
                // Exact cancellation is outside the new contract. The other half
                // retains the known double-rounding witness, in the same word.
                in.s0[lane] = (in.s0[lane] & ~(0xffffu << shift)) | (0x3c00u << shift);
                in.s1[lane] = (in.s1[lane] & ~(0xffffu << shift)) | (0x3c00u << shift);
                auto& c = kind == Kind::PackedMac ? in.old_d[lane] : in.s2[lane];
                c = (c & ~(0xffffu << shift)) | (0xbc00u << shift);
            }
            std::string error;
            const auto old = execute(compile(kind, {}, 64, 0), in, error);
            ASSERT_TRUE(error.empty()) << error;
            const auto out = execute(compile(kind, {}, 64), in, error);
            ASSERT_TRUE(error.empty()) << error;
            ASSERT_EQ(out.size(), 64u);
            ASSERT_EQ(old.size(), 64u);
            for (size_t lane = 0; lane < in.lanes(); ++lane)
                EXPECT_EQ(out[lane], expected(kind, {}, in, lane, old[lane]));
        }
}
// Random triples, with exponents drawn close together half of the time: that is where a product and
// an addend cancel, carry and leave a residue below the rounding position.
TEST(IrHalfFmaFiniteExecution, RandomHalvesMatchTheExactOracle) {
    const auto module = compile(Kind::Packed, {}, 64);
    ASSERT_FALSE(module.empty());
    const auto old = compile(Kind::Packed, {}, 64, legacy_mode(0xc0000));
    // NOLINTNEXTLINE(bugprone-random-generator-seed): a failure must be reproducible.
    std::mt19937 random(5686);
    size_t inexact = 0;
    for (int round = 0; round < 256; ++round) {
        auto in = inputs(Kind::Packed);
        for (size_t lane = 0; lane < in.lanes(); ++lane) {
            in.active[lane] = true;
            uint32_t word[3] = {};
            for (uint32_t half = 0; half < 2; ++half) {
                const uint32_t bits = random(), bits2 = random();
                uint16_t a = bits & 0xffff, b = bits >> 16, c = bits2 & 0xffff;
                if (bits2 & 0x10000) {
                    const int near = ((a >> 10) & 31) + ((b >> 10) & 31) - 15 +
                                     static_cast<int>((bits2 >> 20) % 27) - 13;
                    c = (c & 0x83ff) | static_cast<uint16_t>(std::clamp(near, 0, 30) << 10);
                }
                for (uint16_t* source : {&a, &b, &c})   // finite
                    if (((*source >> 10) & 31) == 31) *source &= 0xfbff;
                word[0] |= uint32_t(a) << (16 * half);
                word[1] |= uint32_t(b) << (16 * half);
                word[2] |= uint32_t(c) << (16 * half);
            }
            in.s0[lane] = word[0];
            in.s1[lane] = word[1];
            in.s2[lane] = word[2];
        }
        std::string error;
        const auto out = execute(module, in, error);
        ASSERT_TRUE(error.empty()) << error;
        const auto fallback = execute(old, in, error);
        ASSERT_TRUE(error.empty()) << error;
        for (size_t lane = 0; lane < in.lanes(); ++lane) {
            ASSERT_EQ(out[lane], expected(Kind::Packed, {}, in, lane, fallback[lane]))
                << std::hex << in.s0[lane] << " " << in.s1[lane] << " " << in.s2[lane];
            inexact += out[lane] != fallback[lane];
        }
    }
    EXPECT_GT(inexact, 0u) << "no triple tells one rounding from two";
}
TEST(IrHalfFmaFiniteExecution, ExportsReplayedWitnessesAndExecutesThoseExactModules) {
    namespace fs = std::filesystem;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): fixed launch input.
    const char* configured = std::getenv("PROSPER_IR_WITNESS_DIR");
    const fs::path root =
        configured ? fs::path(configured) : prosper_test::test_scratch_dir() / "half-fma-witness";
    if (!configured) {
        std::error_code error;
        fs::remove_all(root, error);
        ASSERT_FALSE(error);
    }
    ASSERT_FALSE(fs::exists(root)) << root << " must not exist; the export refuses to overwrite";
    const auto dump = root / "refused_shaders_20000101-000000Z_synthetic";
    ASSERT_TRUE(fs::create_directories(dump));
    std::ofstream manifest(root / "manifest.tsv");
    manifest << "stem\tkind\twave\tlow\thigh\tabs\tneg_low\tneg_high\tform\tomod\tclamp\trsrc1\n";
    size_t count = 0;
    for (Kind kind : kKinds)
        for (const auto shape : shapes(kind))
            for (uint32_t rsrc1 : {0u, 0xc0000u, 0xf3000u, UINT32_MAX})
                for (uint32_t wave : {32u, 64u}) {
                    if ((shape.clamp || shape.omod) && rsrc1 != 0xc0000u) continue;
                    const auto p = program(kind, shape, wave, rsrc1);
                    const uint64_t address = 0x5225b00000ull + count * 0x100;
                    const auto stem = "cs_" + std::to_string(address) + "_" + std::to_string(count);
                    std::ofstream bin(dump / (stem + ".bin"), std::ios::binary);
                    bin.write(reinterpret_cast<const char*>(p.code.data()), p.code.size() * 4);
                    bin.close();
                    ASSERT_TRUE(bin.good());
                    ASSERT_TRUE(write_refused_compute_inputs(dump / (stem + ".inputs"), address,
                                                             &p.table, p.config,
                                                             "synthetic-half-fma-finite-witness"));
                    const auto read = read_refused_shader_inputs(dump / (stem + ".inputs"));
                    const auto replay = replay_refused_shader_inputs(p.code, read);
                    ASSERT_TRUE(read.incomplete.empty());
                    ASSERT_TRUE(replay.produced) << replay.reject;
                    ASSERT_TRUE(replay.incomplete.empty());
                    std::ofstream spv(root / (stem + ".spv"), std::ios::binary);
                    spv.write(reinterpret_cast<const char*>(replay.spirv.data()),
                              replay.spirv.size() * 4);
                    spv.close();
                    ASSERT_TRUE(spv.good());
                    std::string error;
                    const auto in = inputs(kind);
                    const auto out = execute(replay.spirv, in, error);
                    ASSERT_TRUE(error.empty()) << error;
                    const auto old =
                        execute(compile(kind, shape, wave, legacy_mode(rsrc1)), in, error);
                    ASSERT_TRUE(error.empty()) << error;
                    ASSERT_EQ(out.size(), 64u);
                    ASSERT_EQ(old.size(), 64u);
                    for (size_t lane = 0; lane < 64; ++lane)
                        EXPECT_EQ(out[lane], !profile(rsrc1, shape)
                                                 ? old[lane]
                                                 : expected(kind, shape, in, lane, old[lane]));
                    manifest << stem << '\t' << name(kind) << '\t' << wave << '\t' << shape.low
                             << '\t' << shape.high << '\t' << shape.absolute << '\t'
                             << shape.neg_low << '\t' << shape.neg_high << '\t' << shape.form
                             << '\t' << shape.omod << '\t' << shape.clamp << '\t' << rsrc1 << '\n';
                    ++count;
                }
    manifest.close();
    ASSERT_TRUE(manifest.good());
    EXPECT_EQ(count, 282u);
}
