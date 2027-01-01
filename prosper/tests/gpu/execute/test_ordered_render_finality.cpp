// The flush before an owned-wave draw is a producer boundary, not a submit end. A premature final
// callback can publish an earlier draw and suppress the terminal scanout/timing callback for later
// work.
#include "diagnostics/env_submit.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/owned_graphics_waves.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "gpu/present/videoout_present.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "shared/present/single_framebuffer_submit_policy.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace {
using namespace prosper::gpu;
namespace P = prosper::agc::Pm4;

struct Program {
    alignas(256) std::array<uint32_t, 32> code{};
    AgcShaderHeader header{};
    AgcShaderSpecials specials{};
    std::array<ShaderReg, 2> registers{};
};

class OrderedRenderFinality : public testing::Test {
protected:
    static void SetUpTestSuite() {
        prosper::register_builtin_hle();
        const std::vector<uint32_t> vs{
            0x36020081u, 0x2c040081u, 0x7e020d01u, 0x7e040d02u, 0x7e0a02f6u,
            0x7e0c02f2u, 0x10020b01u, 0x08020d01u, 0x10040b02u, 0x08040d02u,
            0x7e060280u, 0x7e0802f2u, 0xf80008cfu, 0x04030201u, 0xbf810000u,
        };
        // The load's offset comes from the first live lane, so this program runs as owned waves: its
        // guest bytes are copied while the draw is prepared, after the earlier draws have finished.
        const std::vector<uint32_t> ps{
            0x7e280501u, 0x90149714u, 0x87148314u, 0x8f148414u,   // s20 = 16 * (v1's exponent & 3)
            0xf4080600u, 0x28000000u,   // s[24:27] from entry s[0:1] + s20
            0x7e00021bu,   // numeric consumer of the final word s27
            0x7e0202f2u, 0x7e040280u, 0x7e0602f2u, 0xf800180fu, 0x03020100u, 0xbf810000u,
        };
        // The same export with no scalar loads: v0 = 1.0 instead of the loaded word, so a draw
        // using it needs no owned waves and can take the graphics-only (unordered) path.
        const std::vector<uint32_t> flat_ps{
            0x7e0002f2u, 0x7e0202f2u, 0x7e040280u, 0x7e0602f2u,
            0xf800180fu, 0x03020100u, 0xbf810000u,
        };
        const std::vector<uint32_t> cs{0x7e000280u, 0xbf810000u};
        const std::vector<uint32_t> nested_cs{
            0xf40c0600u, 0xfa000040u,   // T# s[24:31] from entry s[0:1]+64
            0xf4080a00u, 0xfa000004u,   // the child's address, then its words
            0xf4080b14u, 0xfa000010u, 0x7e00022fu, 0x7e020280u, 0x7e040280u,
            0x7e060280u,   // v0 = s47
            0x7e080280u, 0x7e0a0280u, 0xf0200f08u, 0x00060004u, 0xbf810000u};   // image_store 0,0
        const auto create = prosper::Hle::lookup("f3dg2CSgRKY");
        ASSERT_TRUE(create);
        const auto register_program = [&](Program& program, const auto& code, uint32_t type,
                                          uint32_t lo, uint32_t hi) {
            std::copy(code.begin(), code.end(), program.code.begin());
            program.registers = {{{lo, 0}, {hi, 0}}};
            program.header.file_header = 0x34333231u;
            program.header.version = 0x18u;
            program.header.type = type;
            program.header.shader_size = static_cast<uint32_t>(code.size() * sizeof(uint32_t));
            // Static test storage can live below 4 GiB, where CreateShader expects a self-relative
            // SDK pointer. Put registers after the header and use that actual constructor format.
            program.header.sh_registers = reinterpret_cast<const void*>(
                reinterpret_cast<uintptr_t>(program.registers.data()) -
                reinterpret_cast<uintptr_t>(&program.header.sh_registers));
            program.header.num_sh_registers = 2;
            program.specials.user_data_range_end = 2u;
            program.header.specials = reinterpret_cast<AgcShaderSpecials*>(
                reinterpret_cast<uintptr_t>(&program.specials) -
                reinterpret_cast<uintptr_t>(&program.header.specials));
            void* registered = nullptr;
            EXPECT_EQ(create(reinterpret_cast<uint64_t>(&registered),
                             reinterpret_cast<uint64_t>(&program.header),
                             reinterpret_cast<uint64_t>(program.code.data()), 0, 0, 0),
                      0u);
            EXPECT_EQ(registered, &program.header);
            EXPECT_EQ(program.header.sh_registers, program.registers.data());
            EXPECT_EQ(program.header.specials, &program.specials);
            const uint64_t address = reinterpret_cast<uint64_t>(program.code.data());
            EXPECT_EQ(program.registers[0].value, static_cast<uint32_t>(address >> 8u));
            EXPECT_EQ(program.registers[1].value, static_cast<uint32_t>((address >> 40u) & 0xffu));
        };
        register_program(vertex_, vs, 2, P::SPI_SHADER_PGM_LO_ES, P::SPI_SHADER_PGM_HI_ES);
        register_program(fragment_, ps, 1, P::SPI_SHADER_PGM_LO_PS, P::SPI_SHADER_PGM_HI_PS);
        register_program(compute_, cs, 0, P::COMPUTE_PGM_LO, P::COMPUTE_PGM_HI);
        register_program(nested_compute_, nested_cs, 0, P::COMPUTE_PGM_LO, P::COMPUTE_PGM_HI);
        register_program(flat_fragment_, flat_ps, 1, P::SPI_SHADER_PGM_LO_PS,
                         P::SPI_SHADER_PGM_HI_PS);
    }

    void SetUp() override {
        active_ = this;
        const auto allocate =
            prosper::Hle::lookup(prosper::nid_hash("sceKernelAllocateDirectMemory"));
        const auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapDirectMemory"));
        ASSERT_TRUE(allocate && map);
        ASSERT_EQ(
            allocate(0, 0x200000000ull, page_, page_, 0, reinterpret_cast<uint64_t>(&physical_)),
            0u);
        allocated_ = true;
        ASSERT_EQ(map(reinterpret_cast<uint64_t>(&guest_), page_, 3, 0, physical_, page_), 0u);
        ASSERT_NE(guest_, 0u);
        const uint64_t child = guest_ + 0x1000u;
        std::memcpy(reinterpret_cast<void*>(guest_ + 4u), &child, sizeof(child));
        *child_word() = 0x3e800000u;   // 0.25, copied while each draw is prepared
        set_graphics_producer_status_query(
            [&] { return GraphicsProducerStatus{true, pending_, 0}; });
        set_graphics_raw_source_authority(
            [](const prosper::GuestMappingLease& lease, uint64_t address, uint32_t bytes) {
                return prosper::guest_memory_direct_allocation_relation(lease, address, bytes,
                                                                        address, bytes) ==
                       prosper::GuestMemoryTopologyRelation::Overlap;
            });
        set_deferred_graphics_retirer(+[] {
            active_->pending_ = false;
            active_->events_.push_back('T');
        });
        set_graphics_deferred_wait_for_test(0);
        present_reset();
        set_submit_renderer([&](const std::vector<DrawItem>& items, uint32_t w, uint32_t h) {
            Observation observed{live_render_phase(), {}, {}};
            single_frame_.begin_span(observed.phase.first_span, observed.phase.source_submit, w, h);
            for (const auto& item : items) {
                observed.draws.push_back(item.draw_index);
                const bool copied = item.owned_waves &&
                                    item.owned_waves->fragment_windows.size() == 1u &&
                                    item.owned_waves->fragment_windows[0].words.size() == 16u;
                EXPECT_TRUE(copied) << "the draw must own the bytes its load reads";
                if (copied)
                    observed.words.push_back(item.owned_waves->fragment_windows[0].words[7]);
            }
            if (observed.phase.final_span) EXPECT_FALSE(pending_);
            pending_ = observed.phase.defer_batch_completion;
            events_.push_back(observed.phase.final_span ? 'F' : 'R');
            observations_.push_back(std::move(observed));
            if (mutate_after_first_ && observations_.size() == 1u) *child_word() = 0x3f400000u;
            prosper::frontend::PixelSourceCandidate current;
            if (!items.empty()) {
                // Only an actual nonempty producer supplies pixels. The empty terminal cannot
                // fabricate its own frame; it must recover this exact immutable owner and source.
                const auto value = static_cast<uint8_t>(items.back().draw_index + 1u);
                current = {std::make_shared<const std::vector<uint8_t>>(
                               std::initializer_list<uint8_t>{value, 2, 3, 255}),
                           live_render_phase().source_submit};
                produced_pixels_.push_back(current.pixels);
            }
            auto selected = single_frame_.select(live_render_phase().final_span, !items.empty(),
                                                 std::move(current));
            if (selected.pixels) {
                selected_pixels_ = selected.pixels;
                selected_source_ = selected.source_submit;
            }
            RenderedFrame frame(std::move(selected.pixels));
            frame.source_submit = selected.source_submit;
            return frame;
        });
        set_submit_compute([&](const std::vector<ComputeItem>& items) {
            EXPECT_EQ(items.size(), 1u);
            ++compute_calls_;
            events_.push_back('C');
            return compute_succeeds_;
        });
    }

    void TearDown() override {
        set_submit_renderer({});
        set_submit_compute({});
        set_graphics_producer_status_query({});
        set_graphics_raw_source_authority({});
        set_deferred_graphics_retirer(nullptr);
        set_graphics_deferred_wait_for_test(-1);
        present_reset();
        if (guest_) {
            const auto unmap = prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap"));
            EXPECT_EQ(unmap(guest_, page_, 0, 0, 0, 0), 0u);
        }
        if (allocated_) {
            const auto release =
                prosper::Hle::lookup(prosper::nid_hash("sceKernelReleaseDirectMemory"));
            EXPECT_EQ(release(physical_, page_, 0, 0, 0, 0), 0u);
        }
        active_ = nullptr;
    }

    GpuState two_draws() const {
        GpuState state;
        for (const Program* program : {&vertex_, &fragment_, &compute_})
            for (const auto& reg : program->registers) state.sh[reg.offset] = reg.value;
        state.uc[P::VGT_PRIMITIVE_TYPE] = 4;
        state.cx[P::CB_TARGET_MASK] = state.cx[P::CB_SHADER_MASK] = 15;
        const uint64_t child = guest_ + 0x1000u;
        state.sh[P::SPI_SHADER_USER_DATA_PS_0] = static_cast<uint32_t>(child);
        state.sh[P::SPI_SHADER_USER_DATA_PS_0 + 1u] = static_cast<uint32_t>(child >> 32u);
        state.sh[P::SPI_SHADER_PGM_RSRC1_PS] = 0;
        state.sh[P::SPI_SHADER_PGM_RSRC2_PS] = 2u << P::SPI_SHADER_PGM_RSRC2_GS_USER_SGPR_SHIFT;
        for (uint64_t order : {100u, 200u}) {
            GpuState::Draw draw;
            draw.index_count = 3;
            draw.instance_count = 1;
            draw.command_order = order;
            state.draws.push_back(draw);
        }
        return state;
    }

    void execute(const GpuState& state) {
        EXPECT_TRUE(draw_requires_owned_waves(state));
        EXPECT_TRUE(execute_ordered_and_present(state, 1, 1, submit_, true));
        ASSERT_FALSE(observations_.empty());
        EXPECT_TRUE(observations_.front().phase.first_span);
        for (size_t i = 0; i < observations_.size(); ++i) {
            EXPECT_EQ(observations_[i].phase.final_span, i + 1u == observations_.size());
            EXPECT_EQ(observations_[i].phase.first_span, i == 0u);
            EXPECT_EQ(observations_[i].phase.source_submit, submit_);
        }
        EXPECT_FALSE(pending_);
        EXPECT_FALSE(live_render_phase().defer_batch_completion);
        ASSERT_FALSE(produced_pixels_.empty());
        EXPECT_EQ(selected_pixels_, produced_pixels_.back());
        EXPECT_EQ(selected_source_, submit_);
        EXPECT_EQ(present_frame_seq(), 1u) << "only the actual final callback publishes";
        PresentFrameLease published;
        ASSERT_TRUE(present_acquire_rendered_frame(published));
        EXPECT_EQ(published.rgba, produced_pixels_.back());
        EXPECT_EQ(*published.rgba, (std::vector<uint8_t>{2, 2, 3, 255}));
    }

    uint32_t* child_word() const { return reinterpret_cast<uint32_t*>(guest_ + 0x1000u + 28u); }
    struct Observation {
        LiveRenderPhase phase;
        std::vector<uint32_t> draws;
        std::vector<uint32_t> words;
    };
    static inline Program vertex_, fragment_, compute_, nested_compute_, flat_fragment_;
    static inline OrderedRenderFinality* active_ = nullptr;
    static constexpr uint64_t page_ = 0x10000u;
    static constexpr uint64_t submit_ = 4280u;
    uint64_t guest_ = 0, physical_ = 0;
    bool allocated_ = false, pending_ = false, mutate_after_first_ = false;
    bool compute_succeeds_ = true;
    size_t compute_calls_ = 0;
    std::vector<Observation> observations_;
    std::vector<char> events_;
    prosper::frontend::SingleFramebufferSubmitFrame single_frame_;
    std::vector<std::shared_ptr<const std::vector<uint8_t>>> produced_pixels_;
    std::shared_ptr<const std::vector<uint8_t>> selected_pixels_;
    uint64_t selected_source_ = 0;
};

// A submission that stopped at a wait shows its picture later, perhaps after a part without draws.
TEST_F(OrderedRenderFinality, AnUnpublishedPictureIsHandedToTheCaller) {
    RenderedFrame held;
    EXPECT_FALSE(execute_ordered_and_present(two_draws(), 1, 1, submit_, false, &held));
    EXPECT_EQ(present_frame_seq(), 0u);
    ASSERT_TRUE(held.storage);
    ASSERT_FALSE(produced_pixels_.empty());
    EXPECT_EQ(held.storage, produced_pixels_.back());
}

TEST_F(OrderedRenderFinality, AdjacentOwnedWaveDrawsFinalizeTheSecondDraw) {
    mutate_after_first_ = true;
    execute(two_draws());
    ASSERT_EQ(observations_.size(), 2u);
    EXPECT_EQ(observations_[0].draws, std::vector<uint32_t>{0});
    EXPECT_EQ(observations_[1].draws, std::vector<uint32_t>{1});
    EXPECT_EQ(observations_[0].words, std::vector<uint32_t>{0x3e800000u});
    EXPECT_EQ(observations_[1].words, std::vector<uint32_t>{0x3f400000u});
    EXPECT_TRUE(observations_[0].phase.authoritative_readback);
    EXPECT_FALSE(observations_[1].phase.authoritative_readback);
}

TEST_F(OrderedRenderFinality, TrailingRefusedDrawUsesOneEmptyTerminalCallback) {
    auto state = two_draws();
    auto refused = state.draws.back();
    refused.command_order = 300;
    auto missing_parent = std::make_shared<GpuState>(state);
    missing_parent->sh[P::SPI_SHADER_USER_DATA_PS_0] = 0;
    missing_parent->sh[P::SPI_SHADER_USER_DATA_PS_0 + 1u] = 0;
    refused.state = missing_parent;   // actual backing refusal, with a nonzero draw count
    state.draws.push_back(refused);
    execute(state);
    ASSERT_EQ(observations_.size(), 3u);
    EXPECT_EQ(observations_[0].draws, std::vector<uint32_t>{0});
    EXPECT_EQ(observations_[1].draws, std::vector<uint32_t>{1});
    EXPECT_TRUE(observations_[2].draws.empty());
    EXPECT_TRUE(observations_[1].phase.authoritative_readback);
    EXPECT_FALSE(observations_[2].phase.authoritative_readback);
}

TEST_F(OrderedRenderFinality, TrailingNoopDispatchDoesNotInventAnotherSpan) {
    auto state = two_draws();
    GpuState::Dispatch noop;
    noop.command_order = 300;
    state.dispatches.push_back(noop);   // zero group extent is a proven no-op
    execute(state);
    ASSERT_EQ(observations_.size(), 2u);
    EXPECT_EQ(observations_.back().draws, std::vector<uint32_t>{1});
    EXPECT_EQ(compute_calls_, 0u);
}

TEST_F(OrderedRenderFinality, DispatchTailRetiresBeforeEmptyFinalPublication) {
    auto state = two_draws();
    GpuState::Dispatch dispatch;
    dispatch.threads_x = dispatch.threads_y = dispatch.threads_z = 1;
    dispatch.command_order = 300;
    state.dispatches.push_back(dispatch);
    set_graphics_deferred_wait_for_test(1);
    execute(state);
    ASSERT_EQ(observations_.size(), 3u);
    EXPECT_EQ(compute_calls_, 1u);
    EXPECT_TRUE(observations_[1].phase.defer_batch_completion);
    EXPECT_FALSE(observations_[1].phase.authoritative_readback);
    EXPECT_TRUE(observations_[2].draws.empty());
    EXPECT_FALSE(observations_[2].phase.defer_batch_completion);
    const auto compute = std::find(events_.begin(), events_.end(), 'C');
    ASSERT_NE(compute, events_.end());
    const auto retired = std::find(compute + 1, events_.end(), 'T');
    ASSERT_NE(retired, events_.end());
    const auto final = std::find(events_.begin(), events_.end(), 'F');
    ASSERT_NE(final, events_.end());
    EXPECT_LT(retired, final);
}

// An owned-wave draw copies guest bytes while it is prepared. When an earlier producer of the same
// submit failed, is still running, or cannot report a result, those bytes may be old.
TEST_F(OrderedRenderFinality, AnOwnedWaveDrawAfterAnUnprovenProducerIsRefused) {
    const auto drawn = [&](const GpuState& state) {
        observations_.clear();
        (void)execute_ordered_and_present(state, 1, 1, submit_, false);
        std::vector<uint32_t> draws;
        for (const auto& observed : observations_)
            draws.insert(draws.end(), observed.draws.begin(), observed.draws.end());
        return draws;
    };
    const std::vector<uint32_t> both{0, 1}, first{0};

    auto dispatched = two_draws();
    GpuState::Dispatch dispatch;
    dispatch.threads_x = dispatch.threads_y = dispatch.threads_z = 1;
    dispatch.command_order = 150;
    dispatched.dispatches.push_back(dispatch);
    EXPECT_EQ(drawn(dispatched), both);
    compute_succeeds_ = false;
    EXPECT_EQ(drawn(dispatched), first) << "the dispatch before the second draw was declined";
    compute_succeeds_ = true;

    // A memory write in the command stream has no result to report.
    auto written = two_draws();
    const uint32_t word = 0x3f400000u;
    Pm4Command write{};
    write.kind = Pm4Command::Kind::WriteData;
    write.wd_addr = reinterpret_cast<uint64_t>(child_word());
    write.wd_declared_num = write.wd_num = 1;
    write.wd_data = &word;
    write.wd_valid = true;
    written.ordered_memory_effects.emplace_back(write, 150);
    written.parser_stalls.push_back({175});
    EXPECT_EQ(drawn(written), first);
    EXPECT_EQ(*child_word(), word) << "the write itself still runs";

    uint64_t failures = 0;
    bool busy = false;
    set_graphics_producer_status_query(
        [&] { return GraphicsProducerStatus{true, busy, failures}; });
    failures = 7;   // failures of earlier submits do not count
    EXPECT_EQ(drawn(two_draws()), both);
    busy = true;
    EXPECT_TRUE(drawn(two_draws()).empty()) << "work that is still running after the wait";
}

// Such a program is answered from bytes copied while its dispatch is prepared, and the draws before
// it may still be writing them.
TEST_F(OrderedRenderFinality, ADispatchThatCopiesGuestMemoryRunsAfterTheDeferredDraws) {
    auto state = two_draws();
    for (const auto& reg : nested_compute_.registers) state.sh[reg.offset] = reg.value;
    state.sh[P::COMPUTE_USER_DATA_0] = static_cast<uint32_t>(guest_);
    state.sh[P::COMPUTE_USER_DATA_0 + 1u] = static_cast<uint32_t>(guest_ >> 32u);
    state.sh[P::COMPUTE_PGM_RSRC2] = 2u << P::COMPUTE_PGM_RSRC2_USER_SGPR_SHIFT;
    const uint64_t image = guest_ + 0x3000u;   // RGBA8 4x4, 4 KiB tiles
    const std::array<uint32_t, 8> descriptor{static_cast<uint32_t>(image >> 8u),
                                             static_cast<uint32_t>(image >> 40u) | 56u << 20u |
                                                 3u << 30u,
                                             3u << 14u, 0xfacu | 5u << 20u | 9u << 28u};
    std::memcpy(reinterpret_cast<void*>(guest_ + 64u), descriptor.data(), sizeof descriptor);
    GpuState::Dispatch dispatch;
    dispatch.threads_x = dispatch.threads_y = dispatch.threads_z = 1;
    dispatch.command_order = 300;
    state.dispatches.push_back(dispatch);
    bool copied = false;
    set_submit_compute([&](const std::vector<ComputeItem>& items) {
        events_.push_back('C');
        const ShaderResource* child =
            items.front().resources ? items.front().resources->by_fetch_pc(4) : nullptr;
        copied = child && child->host_data;
        return true;
    });
    set_graphics_deferred_wait_for_test(1);
    execute(state);
    ASSERT_GE(observations_.size(), 2u);
    EXPECT_TRUE(observations_[1].phase.defer_batch_completion);
    const auto compute = std::find(events_.begin(), events_.end(), 'C');
    ASSERT_NE(compute, events_.end());
    EXPECT_EQ(*(compute - 1), 'T') << "the draws were still running";
    EXPECT_TRUE(copied) << "the program's nested load has no source";
}

TEST_F(OrderedRenderFinality, RefusedDispatchTailStillFinalizesEarlierDraws) {
    auto state = two_draws();
    state.sh.erase(P::COMPUTE_PGM_LO);
    state.sh.erase(P::COMPUTE_PGM_HI);
    GpuState::Dispatch dispatch;
    dispatch.threads_x = dispatch.threads_y = dispatch.threads_z = 1;
    dispatch.command_order = 300;
    state.dispatches.push_back(dispatch);
    execute(state);
    ASSERT_EQ(observations_.size(), 3u);
    EXPECT_TRUE(observations_.back().draws.empty());
    EXPECT_EQ(compute_calls_, 0u);
}

TEST_F(OrderedRenderFinality, DeclinedDeferredDispatchStillRetiresBeforeFinalPublication) {
    auto state = two_draws();
    GpuState::Dispatch dispatch;
    dispatch.threads_x = dispatch.threads_y = dispatch.threads_z = 1;
    dispatch.command_order = 300;
    state.dispatches.push_back(dispatch);
    compute_succeeds_ = false;
    set_graphics_deferred_wait_for_test(1);
    execute(state);
    ASSERT_EQ(observations_.size(), 3u);
    EXPECT_TRUE(observations_[1].phase.defer_batch_completion);
    EXPECT_TRUE(observations_[2].draws.empty());
    EXPECT_EQ(compute_calls_, 1u);
    const auto compute = std::find(events_.begin(), events_.end(), 'C');
    ASSERT_NE(compute, events_.end());
    const auto retired = std::find(compute + 1, events_.end(), 'T');
    const auto final = std::find(events_.begin(), events_.end(), 'F');
    ASSERT_NE(retired, events_.end());
    ASSERT_NE(final, events_.end());
    EXPECT_LT(retired, final);
}

TEST_F(OrderedRenderFinality, DmaTailRetainsAuthoritativeReadbackBeforeFinalizing) {
    auto state = two_draws();
    // #4439: the tail copy lands inside the span's 16x8 RGBA8 colour target, so the span before
    // it must still be published authoritatively. The target gets its own direct allocation: the
    // owned waves refuse an output that shares the allocation of their scalar inputs.
    struct TargetPage {
        uint64_t physical = 0, address = 0;
        ~TargetPage() {
            if (address)
                prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap"))(address, page_, 0, 0, 0, 0);
            if (physical)
                prosper::Hle::lookup(prosper::nid_hash("sceKernelReleaseDirectMemory"))(
                    physical, page_, 0, 0, 0, 0);
        }
    } page;
    ASSERT_EQ(prosper::Hle::lookup(prosper::nid_hash("sceKernelAllocateDirectMemory"))(
                  0, 0x200000000ull, page_, page_, 0, reinterpret_cast<uint64_t>(&page.physical)),
              0u);
    ASSERT_EQ(prosper::Hle::lookup(prosper::nid_hash("sceKernelMapDirectMemory"))(
                  reinterpret_cast<uint64_t>(&page.address), page_, 3, 0, page.physical, page_),
              0u);
    const uint64_t rt = page.address;
    state.cx[P::CB_COLOR0_BASE] = static_cast<uint32_t>(rt >> 8u);
    state.cx[P::CB_COLOR0_BASE_EXT] = static_cast<uint32_t>(rt >> 40u);
    state.cx[P::CB_COLOR0_INFO] = 0xau << P::CB_COLOR0_INFO_FORMAT_SHIFT;
    state.cx[P::CB_COLOR0_ATTRIB2] = (15u << P::CB_COLOR0_ATTRIB2_MIP0_WIDTH_SHIFT) | 7u;
    state.cx[P::CB_COLOR0_ATTRIB3] = 1u << P::CB_COLOR0_ATTRIB3_RESOURCE_TYPE_SHIFT;
    uint32_t source = 0x4280u;
    auto* destination = reinterpret_cast<uint32_t*>(rt + 16u);
    *destination = 0;
    state.dma_copies.push_back({rt + 16u, reinterpret_cast<uint64_t>(&source), sizeof(source),
                                0, 300, 0});
    execute(state);
    ASSERT_EQ(observations_.size(), 3u);
    EXPECT_TRUE(observations_[1].phase.authoritative_readback);
    EXPECT_TRUE(observations_[2].draws.empty());
    EXPECT_FALSE(observations_[2].phase.authoritative_readback);
    EXPECT_EQ(*destination, source);
}

// #4439: the span renders no colour target, so a tail copy can neither observe nor overwrite
// rendered bytes: the span flushes without the authoritative readback and the copy still lands.
TEST_F(OrderedRenderFinality, DmaTailTouchingNoTargetSkipsAuthoritativeReadback) {
    auto state = two_draws();
    uint32_t source = 0x4439u, destination = 0;
    state.dma_copies.push_back({reinterpret_cast<uint64_t>(&destination),
                                reinterpret_cast<uint64_t>(&source), sizeof(source), 0, 300, 0});
    execute(state);
    ASSERT_EQ(observations_.size(), 3u);
    EXPECT_FALSE(observations_[1].phase.authoritative_readback);
    EXPECT_TRUE(observations_[2].draws.empty());
    EXPECT_EQ(destination, source);
}

TEST_F(OrderedRenderFinality, NoSuccessfulDrawDoesNotPublishAnEmptyFinalCallback) {
    auto state = two_draws();
    for (auto& draw : state.draws) draw.index_count = 0;
    EXPECT_FALSE(execute_ordered_and_present(state, 1, 1, submit_, true));
    EXPECT_TRUE(observations_.empty());
    EXPECT_FALSE(present_has_frame());
}

// #4677: execute_ordered_and_present opens ONE per-submit env window around both branches. A
// graphics-only submit (no dispatch, DMA, indirect, owned-wave or scalar-bank input) renders through
// execute_ordered_guest_items, outside the window realize_gpustate_draws opens and closes, so
// without the outer scope every PROSPER_ENV_ON_PER_SUBMIT site in the backend read getenv live per
// pass. Mutation: delete that scope and the window observed inside the render callback is 0.
TEST_F(OrderedRenderFinality, GraphicsOnlySubmitRendersInsideOneEnvWindow) {
    GpuState state;
    for (const Program* program : {&vertex_, &flat_fragment_})
        for (const auto& reg : program->registers) state.sh[reg.offset] = reg.value;
    state.uc[P::VGT_PRIMITIVE_TYPE] = 4;
    state.cx[P::CB_TARGET_MASK] = state.cx[P::CB_SHADER_MASK] = 15;
    // Observed Wave32 launch metadata: without it the draw is routed ordered for the scalar bank.
    state.cx[P::SPI_PS_IN_CONTROL] = 1u << P::SPI_PS_IN_CONTROL_PS_W32_EN_SHIFT;
    GpuState::Draw draw;
    draw.index_count = 3;
    draw.instance_count = 1;
    draw.command_order = 100;
    state.draws.push_back(draw);
    // Preconditions for the graphics-only branch (needs_ordered_realization false).
    ASSERT_FALSE(draw_requires_owned_waves(state));
    ASSERT_FALSE(draw_requires_original_scalar_bank(state));
    ASSERT_EQ(prosper::diag::submit_env_window(), 0u) << "no submit may be open before the call";

    std::vector<uint64_t> windows;
    size_t rendered_items = 0;
    set_submit_renderer([&](const std::vector<DrawItem>& items, uint32_t, uint32_t) {
        windows.push_back(prosper::diag::submit_env_window());
        rendered_items += items.size();
        return RenderedFrame{};
    });
    (void)execute_ordered_and_present(state, 1, 1, submit_, false);
    ASSERT_FALSE(windows.empty()) << "the graphics-only submit never reached the renderer";
    EXPECT_GT(rendered_items, 0u) << "the draw must actually be handed to the renderer";
    for (const uint64_t window : windows)
        EXPECT_NE(window, 0u) << "the backend rendered with no per-submit env window open";
    EXPECT_EQ(prosper::diag::submit_env_window(), 0u) << "the window must close with the submit";
}

TEST(SingleFramebufferSubmitFrame, FinalConsumesExactProducerOnce) {
    prosper::frontend::SingleFramebufferSubmitFrame frame;
    const auto pixels = std::make_shared<const std::vector<uint8_t>>(8u, 42u);
    frame.begin_span(true, 4280u, 2u, 1u);
    EXPECT_FALSE(frame.select(false, true, {pixels, 4280u}).pixels);
    frame.begin_span(false, 4280u, 2u, 1u);
    const auto selected = frame.select(true, false, {});
    EXPECT_EQ(selected.pixels, pixels);
    EXPECT_EQ(selected.source_submit, 4280u);
    EXPECT_FALSE(frame.select(true, false, {}).pixels);
}

TEST(SingleFramebufferSubmitFrame, NewFirstDropsAbandonedPriorSubmit) {
    prosper::frontend::SingleFramebufferSubmitFrame frame;
    const auto pixels = std::make_shared<const std::vector<uint8_t>>(4u, 42u);
    frame.begin_span(true, 4280u, 1u, 1u);
    frame.select(false, true, {pixels, 4280u});
    frame.begin_span(true, 4281u, 1u, 1u);   // also reached before render-window early returns
    EXPECT_FALSE(frame.select(true, false, {}).pixels);
}

TEST(SingleFramebufferSubmitFrame, BufferedFinalOwnPixelsReplaceEarlierSpan) {
    prosper::frontend::SingleFramebufferSubmitFrame frame;
    const auto earlier = std::make_shared<const std::vector<uint8_t>>(4u, 42u);
    const auto final = std::make_shared<const std::vector<uint8_t>>(4u, 43u);
    frame.begin_span(true, 4280u, 1u, 1u);
    frame.select(false, true, {earlier, 4280u});
    frame.begin_span(false, 4280u, 1u, 1u);
    EXPECT_EQ(frame.select(true, true, {final, 4280u}).pixels, final);
}

TEST(SingleFramebufferSubmitFrame, RefusesMismatchedExtentSourceAndEmptyProducer) {
    prosper::frontend::SingleFramebufferSubmitFrame frame;
    const auto pixels = std::make_shared<const std::vector<uint8_t>>(8u, 42u);
    frame.begin_span(true, 4280u, 2u, 1u);
    frame.select(false, true, {pixels, 4280u});
    frame.begin_span(false, 4280u, 1u, 2u);   // equal byte count is not the same image extent
    EXPECT_FALSE(frame.select(true, false, {}).pixels);
    frame.begin_span(true, 4280u, 2u, 1u);
    EXPECT_FALSE(frame.select(true, true, {pixels, 4281u}).pixels);
    frame.begin_span(true, 4280u, 1u, 1u);
    EXPECT_FALSE(frame.select(true, true, {pixels, 4280u}).pixels);
    frame.begin_span(true, 4280u, 2u, 1u);
    EXPECT_FALSE(frame.select(true, false, {pixels, 4280u}).pixels);
}
// A run of draws with no writer between them is realized on the worker pool (OrderedDrawRun). Each
// draw here copies its index buffer when it is realized, so the copies show which bytes it saw.
class OrderedDrawRuns : public OrderedRenderFinality {
protected:
    static constexpr size_t kRun = 12;   // above OrderedDrawRun::kMinimumDraws

    void SetUp() override {
        OrderedRenderFinality::SetUp();
        write_indices({0, 1, 2});
        set_submit_renderer([&](const std::vector<DrawItem>& items, uint32_t, uint32_t) {
            for (const auto& item : items) {
                order_.push_back(item.draw_index);
                indices_.push_back(item.indices);
            }
            ++spans_;
            if (on_span_) std::exchange(on_span_, {})();
            return RenderedFrame{};
        });
        realized_before_ = parallel_draw_realization_stats().semantic_draws;
    }
    void write_indices(std::array<uint16_t, 3> values) const {
        std::memcpy(reinterpret_cast<void*>(index_buffer()), values.data(), sizeof(values));
    }
    uint64_t index_buffer() const { return guest_ + 0x2000u; }
    uint64_t realized_on_pool() const {
        return parallel_draw_realization_stats().semantic_draws - realized_before_;
    }
    GpuState flat_state() const {
        GpuState state = two_draws();
        state.draws.clear();
        for (const auto& reg : flat_fragment_.registers) state.sh[reg.offset] = reg.value;
        state.index_type = 0;
        return state;
    }
    void add_run(GpuState& state, uint64_t first_order) const {
        for (size_t i = 0; i < kRun; ++i) {
            GpuState::Draw draw;
            draw.index_count = 3;
            draw.instance_count = 1;
            draw.indexed = true;
            draw.index_addr = index_buffer();
            draw.command_order = first_order + i;
            state.draws.push_back(draw);
        }
    }
    static void add_dispatch(GpuState& state, uint64_t order) {
        GpuState::Dispatch dispatch;
        dispatch.threads_x = dispatch.threads_y = dispatch.threads_z = 1;
        dispatch.command_order = order;
        state.dispatches.push_back(dispatch);
    }

    // Queues the packet as the command stream does, at `order`. Needs an open submit scope, or the
    // queue's own thread lands it.
    static void queue(uint64_t order, std::vector<uint32_t> body, uint32_t reg) {
        std::vector<uint32_t> packet{0xC0000000u | static_cast<uint32_t>(body.size() - 1u) << 16u |
                                     (IT_NOP << 8u) | ((reg & (R_NUM - 1u)) << 2u)};
        packet.insert(packet.end(), body.begin(), body.end());
        GpuState stream;
        stream.command_order = order - 1;
        ASSERT_EQ(run_command_buffer(packet.data(), packet.size(), stream), 1u);
    }
    static void queue_write(uint64_t order, uint64_t to, uint32_t value) {
        queue(order, {0u, static_cast<uint32_t>(to), static_cast<uint32_t>(to >> 32u), 1u, value},
              R_WRITE_DATA);
    }
    static void queue_label(uint64_t order, uint64_t to, uint32_t value) {
        queue(order,
              {static_cast<uint32_t>(to), static_cast<uint32_t>(to >> 32u), 2u, value, 0u, 0x04u},
              R_RELEASE_MEM);
    }
    size_t spans_ = 0;

    std::vector<size_t> order_;
    std::vector<std::vector<uint32_t>> indices_;
    std::function<void()> on_span_;
    uint64_t realized_before_ = 0;
};

TEST_F(OrderedDrawRuns, ADispatchThatWritesTheirInputSeparatesTwoRuns) {
    auto state = flat_state();
    add_run(state, 100);
    add_dispatch(state, 200);
    add_run(state, 300);
    set_submit_compute([&](const std::vector<ComputeItem>&) {
        write_indices({2, 1, 0});
        return true;
    });
    execute_ordered_and_present(state, 1, 1, submit_, false);
    ASSERT_EQ(indices_.size(), 2 * kRun);
    for (size_t i = 0; i < indices_.size(); ++i) {
        EXPECT_EQ(order_[i], i);
        EXPECT_EQ(indices_[i],
                  i < kRun ? (std::vector<uint32_t>{0, 1, 2}) : (std::vector<uint32_t>{2, 1, 0}))
            << "draw " << i;
    }
    EXPECT_EQ(realized_on_pool(), 2 * kRun);
}

// A memory write of the command stream lands at its own place, also when the submit draws.
TEST_F(OrderedDrawRuns, AWriteOfTheStreamLandsBetweenTheDrawsAroundIt) {
    GpuState state = flat_state();
    add_run(state, 100);
    add_run(state, 200);
    prosper_gpu_submit_scope_begin();
    queue_write(50, index_buffer(), 0x00020002u);
    queue_write(150, index_buffer(), 0x00010001u);
    (void)execute_ordered_and_present(state, 1, 1, submit_, false);
    prosper_gpu_submit_scope_end();
    prosper_gpu_drain_completion_writes();
    EXPECT_EQ(spans_, 2u);
    ASSERT_EQ(indices_.size(), 2 * kRun);
    for (size_t i = 0; i < indices_.size(); ++i)
        EXPECT_EQ(indices_[i].front(), i < kRun ? 2u : 1u) << "draw " << i;
}

// The count of a series of draws may come from a packet of the same stream.
TEST_F(OrderedDrawRuns, ACountOfTheStreamLandsBeforeItsDrawsAreCounted) {
    const uint64_t count = guest_ + 0x3000u;
    GpuState state = flat_state();
    add_run(state, 100);
    add_run(state, 200);
    for (size_t i = 0; i < kRun; ++i) {
        GpuState::Draw& draw = state.draws[kRun + i];
        draw.series_count_addr = count;
        draw.series_index = static_cast<uint32_t>(i);
    }
    prosper_gpu_submit_scope_begin();
    queue_write(150, count, 2u);
    (void)execute_ordered_and_present(state, 1, 1, submit_, false);
    prosper_gpu_submit_scope_end();
    prosper_gpu_drain_completion_writes();
    EXPECT_EQ(indices_.size(), kRun + 2u);
}

// The sort of Silent Hill 2's ray trees: two dispatches still use the memory in which the packet
// behind them puts the table of the next one. The sort read the old words and never finished.
TEST_F(OrderedDrawRuns, ATableWrittenBehindTwoDispatchesIsNotOverwrittenByThem) {
    const uint64_t table = guest_ + 0x3000u;
    GpuState state = flat_state();
    add_run(state, 100);
    for (const uint64_t order : {10u, 20u, 40u}) add_dispatch(state, order);
    std::vector<uint32_t> seen;
    set_submit_compute([&](const std::vector<ComputeItem>&) {
        seen.push_back(*reinterpret_cast<const uint32_t*>(table));
        if (seen.size() < 3u) *reinterpret_cast<uint32_t*>(table) = 0x400u + seen.size();
        return true;
    });
    prosper_gpu_submit_scope_begin();
    queue_write(30, table, 0x40060u);
    (void)execute_ordered_and_present(state, 1, 1, submit_, false);
    prosper_gpu_submit_scope_end();
    prosper_gpu_drain_completion_writes();
    EXPECT_EQ(seen, (std::vector<uint32_t>{0u, 0x401u, 0x40060u}));
}

// Kena clears each label right before the packet that sets it. Such a write stays with its label, so
// it is no reason to split the draws around it.
TEST_F(OrderedDrawRuns, AWriteThatStaysBehindItsLabelSplitsNothing) {
    const uint64_t label = guest_ + 0x3000u;
    GpuState state = flat_state();
    add_run(state, 100);
    add_run(state, 200);
    prosper_gpu_submit_scope_begin();
    queue_write(150, label, 0u);
    queue_label(151, label, 7u);
    (void)execute_ordered_and_present(state, 1, 1, submit_, false);
    EXPECT_EQ(spans_, 1u);
    EXPECT_EQ(*reinterpret_cast<const uint32_t*>(label), 0u);
    prosper_gpu_submit_scope_end();
    prosper_gpu_drain_completion_writes();
    EXPECT_EQ(*reinterpret_cast<const uint32_t*>(label), 7u);
}

TEST_F(OrderedDrawRuns, AnOwnedWaveDrawEndsTheRunBecauseItsFlushPublishesTheEarlierDraws) {
    // An indirect draw is never part of a run, and its flush ends the run all the same.
    for (const bool indirect : {false, true}) {
        SCOPED_TRACE(indirect ? "indirect" : "direct");
        write_indices({0, 1, 2});
        order_.clear();
        indices_.clear();
        const uint64_t before = realized_on_pool();
        auto state = flat_state();
        add_run(state, 100);
        GpuState::Draw owned;
        owned.index_count = 3;
        owned.instance_count = 1;
        owned.command_order = 200;
        owned.state = std::make_shared<GpuState>(two_draws());
        owned.indirect = indirect;
        owned.indirect_args_addr = guest_ + 0x3000u;
        const std::array<uint32_t, 4> arguments{3, 1, 0, 0};
        std::memcpy(reinterpret_cast<void*>(owned.indirect_args_addr), arguments.data(),
                    sizeof(arguments));
        ASSERT_TRUE(draw_requires_owned_waves(*owned.state));
        state.draws.push_back(owned);
        add_run(state, 300);
        on_span_ = [&] { write_indices({2, 1, 0}); };
        execute_ordered_and_present(state, 1, 1, submit_, false);
        ASSERT_EQ(indices_.size(), 2 * kRun + 1);
        for (size_t i = 0; i < indices_.size(); ++i) {
            EXPECT_EQ(order_[i], i);
            if (i == kRun) continue;   // the owned-wave draw itself has no index buffer
            EXPECT_EQ(indices_[i], i < kRun ? (std::vector<uint32_t>{0, 1, 2})
                                            : (std::vector<uint32_t>{2, 1, 0}))
                << "draw " << i;
        }
        EXPECT_EQ(realized_on_pool() - before, 2 * kRun);
    }
}

TEST_F(OrderedDrawRuns, ARefusedDrawInsideARunLeavesTheOthersInOrder) {
    auto state = flat_state();
    add_run(state, 100);
    add_dispatch(state, 200);   // makes the submit take the ordered path
    auto unregistered = std::make_shared<GpuState>(state);
    unregistered->sh.erase(P::SPI_SHADER_PGM_LO_ES);
    unregistered->sh.erase(P::SPI_SHADER_PGM_HI_ES);
    state.draws[3].state = unregistered;
    execute_ordered_and_present(state, 1, 1, submit_, false);
    ASSERT_EQ(order_.size(), kRun - 1);
    for (size_t i = 0; i < order_.size(); ++i) EXPECT_EQ(order_[i], i < 3 ? i : i + 1);
    EXPECT_EQ(realized_on_pool(), kRun);
}

// A failed producer stops an indirect launch only where it may have written the launch's arguments.
TEST_F(OrderedDrawRuns, AnIndirectDispatchRunsUnlessAFailedCopyShouldHaveWrittenItsArguments) {
    const uint64_t arguments = guest_ + 0x3000u;
    const std::array<uint32_t, 3> groups{1, 1, 1};
    std::memcpy(reinterpret_cast<void*>(arguments), groups.data(), sizeof(groups));
    for (const uint64_t destination : {arguments - 0x100u, arguments}) {
        SCOPED_TRACE(destination == arguments ? "the arguments" : "elsewhere");
        auto state = flat_state();
        add_run(state, 100);
        GpuState::DmaCopy unreadable;
        unreadable.src = 0xdead00000000ull;
        unreadable.dst = destination;
        unreadable.bytes = 16;
        unreadable.command_order = 200;
        state.dma_copies.push_back(unreadable);
        add_dispatch(state, 300);
        state.dispatches.back().indirect = true;
        state.dispatches.back().indirect_args_addr = arguments;
        int launched = 0;
        set_submit_compute([&](const std::vector<ComputeItem>& items) {
            launched += static_cast<int>(items.size());
            return true;
        });
        execute_ordered_and_present(state, 1, 1, submit_, false);
        EXPECT_EQ(launched, destination == arguments ? 0 : 1);
    }
}

}   // namespace
