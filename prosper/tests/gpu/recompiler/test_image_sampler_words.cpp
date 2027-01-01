// #5616: an image sample binds the sampler the resource table resolved, whatever the guest's S#
// words hold at the instruction. A program that replaced one of them by a word nothing defines
// must not compile to a sample with a guessed sampler; a word computed from the launch may.
#include "fixtures/dispatcher_route.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/recompiler/ir/lower/image_sampler_words.hpp"
#include "gpu/recompiler/rdna2_decode.hpp"
#include "gpu/recompiler/rdna2_placeholder_origins.hpp"
#include "gpu/recompiler/rdna2_to_spirv.hpp"
#include "gpu/recompiler/rdna2_to_spirv_internal.hpp"
#include "gpu/resources/shader_resources.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

// Encodings from llvm-mc -mcpu=gfx1013 -mattr=+wavefrontsize64.
constexpr uint32_t kLastWordFromS60 = 0xbe93033cu;   // s_mov_b32 s19, s60 (never written)
constexpr uint32_t kLastWordOrS20 = 0x88131413u;   // s_or_b32 s19, s19, s20 (user data)
constexpr uint32_t kUpperWordsFromS20 = 0xbe920414u;   // s_mov_b64 s[18:19], s[20:21] (user data)
constexpr uint32_t kLastWordIsZero = 0xbe930380u;   // s_mov_b32 s19, 0
constexpr uint32_t kLastWordFromV60 = 0x7e26053cu;   // v_readfirstlane_b32 s19, v60 (never loaded)
constexpr uint32_t kLastWordFromV4 = 0x7e260504u;   // v_readfirstlane_b32 s19, v4
constexpr uint32_t kLastWordFromScc = 0x85138180u;   // s_cselect_b32 s19, 0, 1
constexpr uint32_t kWholeQuads = 0xbefe0a7eu;   // s_wqm_b64 exec, exec
constexpr uint32_t kLoadV60 = 0x7e780304u;   // v_mov_b32 v60, v4
constexpr uint32_t kSetScc = 0xbf068080u;   // s_cmp_eq_u32 0, 0
constexpr uint32_t kSkipOne = 0xbf850001u;   // s_cbranch_scc1 +1
constexpr uint32_t kSamplePc = 2;

// `replace` some words of s[16:19]; v[0:3] = sample(s[8:15], s[16:19]) at (0, 0); export it. The
// dispatcher form has an irreducible loop after the sample.
Words sampled(const Words& replace, bool dispatcher) {
    Words code{0x7e080280u, 0x7e0a0280u};   // v4 = 0, v5 = 0
    code.insert(code.end(), replace.begin(), replace.end());
    const Words sample{0xf0800f08u, 0x00820004u};
    code.insert(code.end(), sample.begin(), sample.end());
    if (dispatcher) {
        const Words loop{0x7e100280u, 0x7e120280u,   // v8 = 0, v9 = 0
                         0x7e140280u, 0x7c021308u, 0xbf860001u, 0x7e140281u,
                         0x7d841108u, 0xbf870001u, 0xbf82fffdu};
        code.insert(code.end(), loop.begin(), loop.end());
    }
    const Words end{0xf800180fu, 0x03020100u, 0xbf810000u};
    code.insert(code.end(), end.begin(), end.end());
    return code;
}

struct Result {
    Words module;
    std::string reason;
};

// s[0:31] are user data.
Result compile(const Words& code) {
    namespace P = prosper::agc::Pm4;
    static uint64_t address = 0x5616000000ull;
    address += 0x100;
    ShaderResource texture;
    texture.cls = ResourceClass::Texture;
    texture.binding = 4;
    texture.img_dim = 1;
    texture.width = texture.height = texture.declared_mip_levels = 1;
    texture.format = DataFormat::Float32;
    texture.num_components = 4;
    texture.sgpr_base = 8;
    texture.sampler_sgpr_base = 16;
    ShaderResourceTable table;
    table.resources.push_back(texture);
    PixelSystemInputMapping inputs;
    inputs.ena = inputs.addr = 2u;   // PERSP_CENTER in v[0:1]
    inputs.parameter_launch = {true, 1u << P::SPI_SHADER_PGM_RSRC2_PS_USER_SGPR_MSB_SHIFT};
    Result result;
    result.module =
        recompile_fragment(code.data(), code.size(), &table, &inputs, UINT32_MAX, nullptr, false,
                           {RecompileDiagnosticStage::Fragment, address});
    result.reason = last_terminal_reject_reason(address);
    return result;
}

class ImageSamplerWords : public testing::TestWithParam<bool> {
protected:
    Result compile_with(const Words& replace) { return compile(sampled(replace, GetParam())); }
    void refuses(const Words& replace) {
        const auto result = compile_with(replace);
        EXPECT_TRUE(result.module.empty());
        EXPECT_NE(result.reason.find("missing-sampler-word"), std::string::npos) << result.reason;
        const auto pc = " pc=" + std::to_string(kSamplePc + replace.size()) + " ";
        EXPECT_NE(result.reason.find(pc), std::string::npos) << result.reason;
    }
    void accepts(const Words& replace) {
        const auto result = compile_with(replace);
        ASSERT_FALSE(result.module.empty()) << result.reason;
        EXPECT_EQ(prosper::test::uses_dispatcher(result.module), GetParam());
    }
};

TEST_P(ImageSamplerWords, AWordNothingDefinesRefusesTheSample) {
    refuses({kLastWordFromS60});
}

TEST_P(ImageSamplerWords, AWordNothingDefinesOnOnePathRefusesTheSample) {
    refuses({kSetScc, kSkipOne, kLastWordFromS60});
}

// The way around the instruction that writes a sampler word leaves the register as it was launched.
TEST(ImageSamplerWordsAtS60, AWordLeftUnwrittenOnOneWayIsTheWrittenOne) {
    // image_sample v[0:3], v[4:5], s[8:15], s[60:63]
    const auto sample_at_s60 = [](const Words& replace, bool dispatcher = false) {
        Words code = sampled(replace, dispatcher);
        code[kSamplePc + replace.size() + 1] = 0x01e20004u;
        return compile(code);
    };
    const Words copies{0xbebc0410u, 0xbebe0412u};   // s[60:61] = s[16:17], s[62:63] = s[18:19]
    constexpr uint32_t kSkipTwo = 0xbf850002u;   // s_cbranch_scc1 +2
    const auto loaded = sample_at_s60(copies);
    EXPECT_FALSE(loaded.module.empty()) << loaded.reason;
    const auto around = sample_at_s60({kSetScc, kSkipTwo, copies[0], copies[1]});
    EXPECT_FALSE(around.module.empty()) << around.reason;
    // The other way copies a word nothing defines: s_mov_b32 s63, s70.
    const auto copied = sample_at_s60({copies[0], copies[1], kSetScc, kSkipOne, 0xbebf0346u});
    EXPECT_TRUE(copied.module.empty());
    EXPECT_NE(copied.reason.find("missing-sampler-word"), std::string::npos) << copied.reason;
    // The other way takes s63 from whichever lane an EXEC picks that comes from a word nothing defines:
    // v_cmpx_ne_u32 0, v60; v_readfirstlane_b32 s63, v4. The program did write that word.
    const auto picked =
        sample_at_s60({copies[0], copies[1], kSetScc, kSkipTwo, 0x7daa7880u, 0x7e7e0504u}, true);
    EXPECT_TRUE(picked.module.empty());
    EXPECT_NE(picked.reason.find("missing-sampler-word"), std::string::npos) << picked.reason;
}

TEST_P(ImageSamplerWords, AWordFromAVgprNothingLoadsRefusesTheSample) {
    refuses({kLastWordFromV60});
    accepts({kLastWordFromV4});
}

// GTA V: s95 |= quadmask(compare) << 12, where the compare's EXEC and operands come from VGPRs that
// were written under whole quads. The lanes outside keep what v60 held at launch, and nothing reads
// them.
TEST_P(ImageSamplerWords, AVgprWrittenUnderWholeQuadsIsLoaded) {
    const Words quad_bit{0xd40d0014u, 0x0001013cu,   // v_cmp_neq_f32 s[20:21], v60, 0
                         0xbe942d14u, 0x8f148c14u, 0x88131413u};   // s19 |= quadmask << 12
    Words written{kWholeQuads, kLoadV60};
    written.insert(written.end(), quad_bit.begin(), quad_bit.end());
    accepts(written);
    accepts({kWholeQuads, kLoadV60, kLastWordFromV60});
    refuses({kWholeQuads, kLastWordFromV60});
}

TEST_P(ImageSamplerWords, AWordFromAnUnsetSccRefusesTheSample) {
    refuses({kLastWordFromScc});
    accepts({kSetScc, kLastWordFromScc});
}

// GTA V patches word 3 per quad: s_or_b32 word3, word3, vcc_lo.
TEST_P(ImageSamplerWords, AWordComputedFromTheLaunchIsAccepted) {
    accepts({kLastWordOrS20});
}

TEST_P(ImageSamplerWords, AWordCopiedFromTheLaunchIsAccepted) {
    accepts({kUpperWordsFromS20});
}

TEST_P(ImageSamplerWords, UntouchedAndConstantWordsAreAccepted) {
    accepts({});
    accepts({kLastWordIsZero});
}

INSTANTIATE_TEST_SUITE_P(StructuredAndDispatcher, ImageSamplerWords, testing::Bool());

// The word had a value and the emitter no longer holds it.
TEST(ImageSamplerWordRule, AWrittenWordTheEmitterLostIsUndefined) {
    const auto code = sampled({kLastWordIsZero}, false);
    std::vector<Rdna2Inst> instructions;
    ASSERT_EQ(rdna2_walk(code.data(), code.size(), instructions), code.size());
    SpirvCompute b;
    auto program = std::make_shared<PlaceholderOriginProgram>();
    program->instructions = instructions;
    b.placeholder_origin_program = std::move(program);
    RegState rs;
    rs.sreg_written.insert(19);
    const Rdna2Inst* sample = nullptr;
    for (const auto& in : instructions)
        if (in.fmt == Rdna2Format::MIMG) sample = &in;
    ASSERT_NE(sample, nullptr);
    EXPECT_TRUE(ir::samples_with_an_undefined_word(b, rs, *sample));
    rs.sreg[19] = 1;
    EXPECT_FALSE(ir::samples_with_an_undefined_word(b, rs, *sample));
}
}   // namespace
