// A pixel shader spills one register to its lane slot in every lane, then another to the same slot
// in half of them. Hardware's slot keeps the first word in the lanes that skipped the second spill,
// so the reload must too. Drawn on the GPU: the emitter used to hand every lane the second word. In
// the dispatcher the two spills and the reload may also be in different cases. Where no first word is
// left to keep, the reload is refused.
#include "fixtures/dispatcher_route.hpp"
#include "fixtures/render_runner.h"
#include "fixtures/spirv_triangle.h"
#include "gpu/recompiler/rdna2_to_spirv.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;
constexpr uint32_t kWidth = 64, kHeight = 64;

enum class First : uint8_t {
    Kept,
    Overlapped,   // reloaded once, then lane k of a spill 4 bytes on lands in lane k + 1's slot
    None,
};

struct Form {
    bool dispatcher = false;
    bool splits_spills = false;   // a new case before the second spill
    bool splits_reload = false;   // and before the reload
    First first = First::Kept;
};

// Red is the reloaded word and green the one hardware reloads: 0 in lanes 0..31 and 1.0 above, or
// 0.5 where the first word was overlapped.
Words two_spills_one_slot(const Form& form) {
    Words code{
        0xd7650007u, 0x000100c1u,   // v_mbcnt_lo_u32_b32 v7, -1, 0
        0xd7660007u, 0x00020ec1u,   // v_mbcnt_hi_u32_b32 v7, -1, v7: the lane number
        0x7e000280u,   // v_mov_b32 v0, 0
        0x7e0a02f2u,   // v_mov_b32 v5, 1.0
        0x7e0c0280u,   // v_mov_b32 v6, 0
        0xbefc0380u,   // s_mov_b32 m0, 0
        0x7e0402f0u,   // v_mov_b32 v2, 0.5
    };
    const auto new_case = [&](bool wanted) {   // s_cmp_eq_u32 0, 0; s_cbranch_scc0 +0
        if (wanted) code.insert(code.end(), {0xbf068080u, 0xbf840000u});
    };
    if (form.first != First::None)
        code.insert(code.end(), {0xdac00000u, 0x00000500u});   // ds_write_addtid_b32 v5
    if (form.first == First::Overlapped) {
        new_case(form.splits_spills);
        code.insert(code.end(), {0xdac40000u, 0x01000000u});   // ds_read_addtid_b32 v1
        new_case(form.splits_spills);
        code.insert(code.end(), {0xdac00004u, 0x00000200u});   // ds_write_addtid_b32 v2, offset 4
    }
    const uint32_t kept = form.first == First::Overlapped ? 0xf0u : 0xf2u;   // 0.5 : 1.0
    const Words narrow{
        0xd4c1006au, 0x107u | (0xa0u << 9u),   // v_cmp_lt_u32 vcc, v7, 32
        0xd5010003u, kept | (0x80u << 9u) | (106u << 18u),   // v3 = vcc ? 0 : kept
        0xbea8246au,   // s_and_saveexec_b64 s[40:41], vcc
    };
    code.insert(code.end(), narrow.begin(), narrow.end());
    new_case(form.splits_spills && form.first == First::Kept);
    code.insert(code.end(), {0xdac00000u, 0x00000600u});   // ds_write_addtid_b32 v6
    new_case(form.splits_reload);
    code.insert(code.end(), {0xbefe0428u,   // s_mov_b64 exec, s[40:41]
                             0xdac40000u, 0x01000000u});   // ds_read_addtid_b32 v1
    if (form.dispatcher)   // a loop with two entries, which has no structured form
        for (const uint32_t word : {0x7e100280u, 0x7e120280u, 0x7e140280u, 0x7c021308u, 0xbf860001u,
                                    0x7e140281u, 0x7d841108u, 0xbf870001u, 0xbf82fffdu})
            code.push_back(word);
    code.insert(code.end(), {0xf800180fu, 0x05000301u, 0xbf810000u});   // exp mrt0 v1, v3, v0, v5
    return code;
}

bool draws_fragment_wave64() {
    const auto& ctx = prosper::test::render_vk_ctx();
    return ctx.subgroup_size_control && ctx.min_subgroup_size <= 64 &&
           ctx.max_subgroup_size >= 64 &&
           (ctx.required_subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) &&
           (ctx.subgroup_stages & VK_SHADER_STAGE_FRAGMENT_BIT) &&
           (ctx.subgroup_operations & VK_SUBGROUP_FEATURE_VOTE_BIT);
}

class AddtidSpillGpu : public testing::TestWithParam<Form> {};
}   // namespace

// A slot whose only spill is in a loop, on its first trip: the second trip reloads that word (1.0),
// not what the wave found in the slot's memory.
Words spill_on_the_first_trip(bool narrowed, bool dispatcher, bool changes) {
    Words code{0x7e000280u, 0x7e020280u, 0x7e0602f2u,   // v0 = v1 = 0; v3 = 1.0
               0xbefc0380u, 0x7e0a02f2u, 0xbe940380u,   // m0 = 0; v5 = 1.0; s20 = 0
               0xbf078014u};   // loop: s_cmp_lg_u32 s20, 0
    if (narrowed)
        // s_cselect_b64 s[10:11], 0, -1; s_and_saveexec_b64 s[40:41], s[10:11]; ds_write_addtid_b32
        // v5; s_mov_b64 exec, s[40:41]
        code.insert(code.end(), {0x858ac180u, 0xbea8240au, 0xdac00000u, 0x00000500u, 0xbefe0428u});
    else   // s_cbranch_scc1 +2; ds_write_addtid_b32 v5
        code.insert(code.end(), {0xbf850002u, 0xdac00000u, 0x00000500u});
    // ds_read_addtid_b32 v6; v5 = 0.5 or s_nop 0; s20 += 1; s_cmp_lt_u32 s20, 2; s_cbranch_scc1 loop
    const Words rest{0xdac40000u, 0x06000000u, changes ? 0x7e0a02f0u : 0xbf800000u, 0x80148114u,
                     0xbf0a8214u};
    code.insert(code.end(), rest.begin(), rest.end());
    code.push_back(0xbf850000u | ((6u - static_cast<uint32_t>(code.size()) - 1u) & 0xffffu));
    if (dispatcher)   // a loop with two entries, which has no structured form
        for (const uint32_t word : {0x7e100280u, 0x7e120280u, 0x7e140280u, 0x7c021308u, 0xbf860001u,
                                    0x7e140281u, 0x7d841108u, 0xbf870001u, 0xbf82fffdu})
            code.push_back(word);
    code.insert(code.end(), {0xf800180fu, 0x03000106u, 0xbf810000u});   // exp mrt0 v6, v1, v0, v3
    return code;
}

TEST(AddtidSpillLoop, ALaterTripReloadsWhatAnEarlierOneSpilled) {
    unsigned drawn = 0;
    for (const unsigned form : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u}) {
        const bool narrowed = form & 1u, dispatcher = form & 2u, changes = form & 4u;
        SCOPED_TRACE(form);
        const auto code = spill_on_the_first_trip(narrowed, dispatcher, changes);
        constexpr uint64_t address = 0x7d2e000000ull;
        const auto fragment =
            recompile_fragment(code.data(), code.size(), nullptr, nullptr, UINT32_MAX, nullptr,
                               false, {RecompileDiagnosticStage::Fragment, address});
        std::printf("form=%u: %s\n", form,
                    fragment.empty() ? last_terminal_reject_reason(address).c_str() : "accepted");
        if (fragment.empty()) continue;   // never the wrong word, but not every form is supported
        ++drawn;
        if (!draws_fragment_wave64()) continue;
        const Words vertex(std::begin(kTriVertSpv), std::end(kTriVertSpv));
        const auto pixels = prosper::test::render_triangle_rgba(vertex, fragment, kWidth, kHeight);
        size_t covered = 0, wrong = 0;
        for (size_t i = 0; i + 3 < pixels.size(); i += 4) {
            if (pixels[i + 2] != 0) continue;   // the clear colour is blue
            ++covered;
            wrong += pixels[i] != 255;
        }
        EXPECT_GT(covered, 128u);
        EXPECT_EQ(wrong, 0u);
    }
    EXPECT_GE(drawn, 3u);
}

TEST_P(AddtidSpillGpu, ALaneThatSkipsTheSecondSpillReloadsTheFirst) {
    const auto code = two_spills_one_slot(GetParam());
    constexpr uint64_t address = 0x7d2d000000ull;
    const auto fragment =
        recompile_fragment(code.data(), code.size(), nullptr, nullptr, UINT32_MAX, nullptr, false,
                           {RecompileDiagnosticStage::Fragment, address});
    if (GetParam().first != First::Kept && fragment.empty()) {
        EXPECT_NE(last_terminal_reject_reason(address).find("addtid-reload-without-a-proven-spill"),
                  std::string::npos)
            << last_terminal_reject_reason(address);
        return;
    }
    ASSERT_FALSE(fragment.empty()) << last_terminal_reject_reason(address);
    // Lanes 32..63 reload memory nothing wrote: an arbitrary word, with no picture to expect.
    if (GetParam().first == First::None) return;
    EXPECT_EQ(prosper::test::uses_dispatcher(fragment), GetParam().dispatcher);
    if (!draws_fragment_wave64()) GTEST_SKIP() << "no fragment subgroup of 64 lanes";
    const Words vertex(std::begin(kTriVertSpv), std::end(kTriVertSpv));
    const auto pixels = prosper::test::render_triangle_rgba(vertex, fragment, kWidth, kHeight);
    ASSERT_EQ(pixels.size(), size_t{kWidth} * kHeight * 4);
    // The clear colour is blue, so the same triangle drawn in green says which pixels to look at.
    constexpr uint32_t green[] = {0x7e000280u, 0x7e0202f2u, 0xf800080fu, 0x01000100u, 0xbf810000u};
    const auto covered = prosper::test::render_triangle_rgba(
        vertex, recompile_fragment(green, std::size(green)), kWidth, kHeight);
    ASSERT_EQ(covered.size(), pixels.size());
    unsigned second = 0, first = 0, wrong = 0;
    for (size_t i = 0; i < pixels.size(); i += 4) {
        if (covered[i + 1] != 255) continue;
        ++(pixels[i + 1] == 0 ? second : first);
        if (pixels[i] != pixels[i + 1] || pixels[i + 2] != 0) ++wrong;
    }
    EXPECT_GT(second, 64u);
    EXPECT_GT(first, 64u);
    EXPECT_EQ(wrong, 0u);
}

INSTANTIATE_TEST_SUITE_P(Forms, AddtidSpillGpu,
                         testing::Values(Form{}, Form{true}, Form{true, true},
                                         Form{true, false, true}, Form{true, true, true},
                                         Form{true, true, false, First::Overlapped},
                                         Form{true, true, true, First::Overlapped},
                                         Form{false, false, false, First::Overlapped},
                                         Form{true, false, false, First::None},
                                         Form{false, false, false, First::None}));
