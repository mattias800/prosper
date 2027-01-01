// The guest's queues wait for each other (submit_scheduler.hpp): real packets, folded for real, with
// the clock in the test's hand.
#include "gpu/pm4/submit_scheduler.hpp"

#include "gpu/execute/gpu_execute.hpp"
#include "gpu/pm4/command_processor.hpp"
#include "gpu/pm4/cond_indirect_buffer.hpp"
#include "gpu/pm4/pm4_decode.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "host/memory/guest_memory_topology.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace {
using namespace prosper::gpu;
using Words = std::vector<uint32_t>;

constexpr uint64_t kGraphics = 0, kCompute = 0x100, kOther = 0x200;

uint32_t header(uint32_t length, uint32_t kind) {
    return 0xC0000000u | ((length - 2u) << 16u) | (IT_NOP << 8u) | (kind << 2u);
}
uint32_t low(const uint64_t* address) {
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(address));
}
uint32_t high(const uint64_t* address) {
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(address) >> 32u);
}

// A command buffer: labels it writes and labels it waits for.
struct Buffer {
    Words words;
    Buffer& write(const uint64_t* label, uint32_t value) {
        words.insert(words.end(),
                     {header(7, R_RELEASE_MEM), low(label), high(label), 1u, value, 0u, 0x2du});
        return *this;
    }
    Buffer& write_data(const uint64_t* to, const Words& values) {
        const auto count = static_cast<uint32_t>(values.size());
        words.insert(words.end(), {header(5 + count, R_WRITE_DATA), 0u, low(to), high(to), count});
        words.insert(words.end(), values.begin(), values.end());
        return *this;
    }
    Buffer& wait(const uint64_t* label, uint32_t value) {
        words.insert(words.end(), {header(8, R_WAIT_MEM_64), low(label), high(label), 0xffffffffu,
                                   0u, value, 0u, 3u});
        return *this;
    }
    // DMA_DATA of four bytes, memory to memory.
    Buffer& copy(const uint64_t* to, const uint64_t* from) {
        words.insert(words.end(), {header(7, R_DMA_DATA), low(to), high(to), low(from), high(from),
                                   4u, kDmaDataAddressSource});
        return *this;
    }
    // STALL_COMMAND_BUFFER_PARSER
    Buffer& stall() {
        words.insert(words.end(), {0xC0000000u | (0x42u << 8u), 0u});
        return *this;
    }
};

// A jump runs `target` and then goes on behind itself.
Buffer& jump(Buffer& from, const Buffer& target) {
    const auto* words = reinterpret_cast<const uint64_t*>(target.words.data());
    from.words.insert(from.words.end(), {header(4, R_JUMP), low(words), high(words),
                                         static_cast<uint32_t>(target.words.size())});
    return from;
}

// The same jump, run only when the qword at `condition` is not zero.
Buffer& jump_if(Buffer& from, const uint64_t* condition, const Buffer& target) {
    from.words.insert(from.words.end(), {header(4, R_SET_PRED), low(condition), high(condition),
                                         pack_set_predication_control(3, 1, 1)});
    const size_t at = from.words.size();
    jump(from, target);
    from.words[at] |= 1u;   // the packet's PREDICATE bit
    return from;
}

// To the graphics queue, or to the compute queue of that number.
void submit_through_the_driver(const Buffer& buffer, uint64_t queue = 0) {
    prosper::register_builtin_hle();
    const char* const nid = queue ? "gSRnr79F8tQ" : "UglJIZjGssM";   // sceAgcDriverSubmitAcb, Dcb
    const auto submit =
        reinterpret_cast<uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)>(
            prosper::Hle::lookup(nid));
    ASSERT_NE(submit, nullptr);
    struct {
        const uint32_t* address;
        uint32_t dwords, pad;
    } const packet{buffer.words.data(), static_cast<uint32_t>(buffer.words.size()), 0};
    const auto at = reinterpret_cast<uintptr_t>(&packet);
    submit(queue ? queue : at, queue ? at : 0, 0, 0, 0, 0);
    prosper::Hle::return_hook_of(nid)();   // the import's return: its writes may come out
    prosper_gpu_drain_completion_writes();
}

class SubmitSchedulerTest : public testing::Test {
protected:
    // What the guest sees: a label is written once the queued completion writes are out.
    void submit(uint64_t queue, const std::vector<const Buffer*>& buffers) {
        SubmitStream stream;
        stream.queue = queue;
        stream.entry = "test";
        for (const Buffer* buffer : buffers)
            stream.rest.push_back({buffer->words.data(), buffer->words.size()});
        scheduler.submit(std::move(stream), now);
        prosper_gpu_drain_completion_writes();
    }
    void poll_at(uint64_t ms) {
        now = ms;
        scheduler.poll(now);
        prosper_gpu_drain_completion_writes();
    }
    void run(SubmitStream& stream, WaitPause& pause) {
        ASSERT_LT(++pieces, 1000) << "the scheduler runs the same piece for ever";
        GpuState& state = states[stream.queue];
        state.wait_pause = &pause;
        run_command_buffers(stream.rest.data(), stream.rest.size(), state);
        state.wait_pause = nullptr;
    }

    std::map<uint64_t, GpuState> states;
    int pieces = 0;
    uint64_t now = 1000;
    SubmitScheduler scheduler{
        [this](SubmitStream& stream, WaitPause& pause) { run(stream, pause); },
        [](const Pm4Command& wait) { return parked_wait_satisfied(wait); },
        {.idle_ms = 250, .parked_ms = 2000, .give_up_after = 3, .give_up_ms = 5000}};
    alignas(8) uint64_t a = 0, b = 0, c = 0;
};

TEST_F(SubmitSchedulerTest, AWaitThatHoldsStopsNothing) {
    a = 1;
    const auto buffer = Buffer{}.wait(&a, 1).write(&b, 1);
    submit(kGraphics, {&buffer});
    EXPECT_EQ(b, 1u);
    EXPECT_FALSE(scheduler.parked());
    EXPECT_EQ(scheduler.resumed(), 0u);
}

// Graphics writes A, waits for compute's answer B, and only then writes C; compute waits for A. Each
// has work on both sides of the other's.
TEST_F(SubmitSchedulerTest, TwoQueuesThatWaitForEachOtherRunInTheirOrder) {
    const auto graphics = Buffer{}.write(&a, 1).wait(&b, 1).write(&c, 1);
    const auto compute = Buffer{}.wait(&a, 1).write(&c, 7).write(&b, 1);
    submit(kGraphics, {&graphics});
    EXPECT_EQ(a, 1u);
    EXPECT_EQ(c, 0u) << "graphics ran past its wait";
    EXPECT_TRUE(scheduler.parked());
    submit(kCompute, {&compute});
    EXPECT_FALSE(scheduler.parked());
    EXPECT_EQ(b, 1u);
    EXPECT_EQ(c, 1u) << "compute's write came last";
    EXPECT_EQ(scheduler.resumed(), 1u);
    EXPECT_EQ(scheduler.timeouts(), 0u);
}

TEST_F(SubmitSchedulerTest, ALaterSubmissionOfAParkedQueueStaysBehindIt) {
    const auto first = Buffer{}.wait(&a, 1).write(&b, 1);
    const auto second = Buffer{}.write(&b, 2);
    const auto writer = Buffer{}.write(&a, 1);
    submit(kGraphics, {&first});
    submit(kGraphics, {&second});
    EXPECT_EQ(b, 0u);
    submit(kCompute, {&writer});
    EXPECT_EQ(b, 2u) << "the first submission ran last";
    EXPECT_FALSE(scheduler.parked());
}

TEST_F(SubmitSchedulerTest, TheBuffersAfterTheWaitingOneAreKept) {
    const auto first = Buffer{}.write(&c, 1).wait(&a, 1);
    const auto second = Buffer{}.write(&b, 5);
    submit(kGraphics, {&first, &second});
    EXPECT_EQ(c, 1u);
    EXPECT_EQ(b, 0u);
    a = 1;   // the CPU writes labels too
    poll_at(now + 1);
    EXPECT_EQ(b, 5u);
    EXPECT_EQ(scheduler.timeouts(), 0u);
}

// What follows the wait inside the jump's target runs before what follows the jump.
TEST_F(SubmitSchedulerTest, AWaitInsideAJumpResumesThereAndThenReturns) {
    const auto inner = Buffer{}.write(&c, 1).wait(&a, 1).write(&b, 3);
    Buffer outer;
    jump(outer, inner).wait(&b, 3).write(&b, 4);
    submit(kGraphics, {&outer});
    EXPECT_EQ(c, 1u);
    EXPECT_EQ(b, 0u);
    c = 0;
    a = 1;
    poll_at(now + 1);
    EXPECT_EQ(b, 4u);
    EXPECT_EQ(c, 0u) << "the work before the wait ran twice";
}

TEST_F(SubmitSchedulerTest, OneSubmissionMayStopAtSeveralWaits) {
    const auto graphics = Buffer{}.wait(&a, 1).write(&b, 1).wait(&a, 2).write(&b, 2);
    const auto one = Buffer{}.write(&a, 1), two = Buffer{}.write(&a, 2);
    submit(kGraphics, {&graphics});
    submit(kCompute, {&one});
    EXPECT_EQ(b, 1u);
    EXPECT_TRUE(scheduler.parked());
    submit(kOther, {&two});
    EXPECT_EQ(b, 2u);
    EXPECT_FALSE(scheduler.parked());
}

// What the first part of a submission decides holds for the rest of it, and for no other.
TEST(SubmitScheduler, ASubmissionKeepsItsDecisionsAcrossAWait) {
    alignas(8) static uint64_t label = 0;
    label = 0;
    std::vector<std::optional<bool>> seen;
    prosper::gpu::GpuState state;
    prosper::gpu::SubmitScheduler scheduler(
        [&](prosper::gpu::SubmitStream& stream, prosper::gpu::WaitPause& pause) {
            seen.push_back(stream.sampled_in);
            stream.sampled_in = false;
            state.wait_pause = &pause;
            prosper::gpu::run_command_buffers(stream.rest.data(), stream.rest.size(), state,
                                              nullptr);
            state.wait_pause = nullptr;
        },
        prosper::gpu::parked_wait_satisfied);
    const auto waits = Buffer{}.wait(&label, 1), plain = Buffer{}.wait(&label, 1);
    for (const Buffer* buffer : {&waits, &plain})
        scheduler.submit({.rest = {{buffer->words.data(), buffer->words.size()}}}, 0);
    label = 1;
    scheduler.poll(1);
    EXPECT_FALSE(scheduler.parked());
    EXPECT_EQ(seen, (std::vector<std::optional<bool>>{std::nullopt, false, std::nullopt}));
}

// A submission that stopped only for its earlier work goes on, also in front of an address without memory.
TEST(SubmitScheduler, AWaitForNothingNeedsNoMemory) {
    prosper::gpu::Pm4Command wait{};
    wait.kind = prosper::gpu::Pm4Command::Kind::WaitRegMem;
    wait.wm_valid = true;
    wait.wm_addr = 0x40;
    wait.wm_func = 0;
    EXPECT_TRUE(prosper::gpu::parked_wait_satisfied(wait));
    wait.wm_func = 3;
    EXPECT_FALSE(prosper::gpu::parked_wait_satisfied(wait));
}

// The worker takes a write out of the queue before it lands. It must not be missed in between.
TEST(SubmitScheduler, AQueuedLabelIsSeenWhileTheWorkerWritesIt) {
    alignas(8) static uint64_t label = 0;
    label = 0;
    prosper::gpu::GpuState state;
    int missed = 0;
    for (uint32_t value = 1; value <= 20000; ++value) {
        const auto write = Buffer{}.write(&label, value);
        prosper::gpu::run_command_buffer(write.words.data(), write.words.size(), state);
        prosper::gpu::Pm4Command wait{};
        wait.kind = prosper::gpu::Pm4Command::Kind::WaitRegMem;
        wait.wm_valid = true;
        wait.wm_addr = reinterpret_cast<uintptr_t>(&label);
        wait.wm_mask = 0xffffffffu;
        wait.wm_ref = value;
        wait.wm_func = 3;
        for (int n = 0; n < 4; ++n) missed += !prosper::gpu::parked_wait_satisfied(wait);
    }
    prosper_gpu_drain_completion_writes();
    EXPECT_EQ(missed, 0);
}

// Each stall is one step of its own submission. They were kept, and walked again, for as long as the
// game ran.
TEST(SubmitSchedulerDriver, ASubmissionDoesNotRepeatTheStallsOfEarlierOnes) {
    prosper::register_builtin_hle();
    const auto submit =
        reinterpret_cast<uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)>(
            prosper::Hle::lookup("UglJIZjGssM"));   // sceAgcDriverSubmitDcb
    ASSERT_NE(submit, nullptr);
    alignas(8) static uint64_t from = 1, to = 0;
    const auto buffer = Buffer{}.copy(&to, &from).stall().stall();
    struct {
        const uint32_t* address;
        uint32_t dwords, pad;
    } const packet{buffer.words.data(), static_cast<uint32_t>(buffer.words.size()), 0};
    static int steps;   // the executor finishes earlier drawing at every stall
    set_deferred_graphics_retirer([] { ++steps; });
    const auto steps_of_a_submission = [&] {
        steps = 0;
        submit(reinterpret_cast<uintptr_t>(&packet), 0, 0, 0, 0, 0);
        prosper::Hle::return_hook_of("UglJIZjGssM")();
        prosper_gpu_drain_completion_writes();
        return steps;
    };
    const int first = steps_of_a_submission();
    EXPECT_GE(first, 2);
    EXPECT_EQ(steps_of_a_submission(), first);
    EXPECT_EQ(steps_of_a_submission(), first);
    set_deferred_graphics_retirer(nullptr);
}

// Through the driver's own entry, whose executor runs the copy: it is still unordered with the pipe
// when the wait on its destination is reached.
TEST(SubmitSchedulerDriver, AQueueCanWaitForItsOwnCopy) {
    prosper::register_builtin_hle();
    const auto submit =
        reinterpret_cast<uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)>(
            prosper::Hle::lookup("UglJIZjGssM"));   // sceAgcDriverSubmitDcb
    ASSERT_NE(submit, nullptr);
    alignas(8) static uint64_t from = 1, to = 0, after = 0;
    const auto buffer = Buffer{}.copy(&to, &from).wait(&to, 1).write(&after, 1);
    struct {
        const uint32_t* address;
        uint32_t dwords, pad;
    } const packet{buffer.words.data(), static_cast<uint32_t>(buffer.words.size()), 0};
    submit(reinterpret_cast<uintptr_t>(&packet), 0, 0, 0, 0, 0);
    prosper::Hle::return_hook_of("UglJIZjGssM")();   // the import's return: its writes may come out
    prosper_gpu_drain_completion_writes();
    EXPECT_EQ(to, 1u);
    EXPECT_EQ(after, 1u) << "the submission stood at a wait its own copy satisfies";
}

// The packets that dispatch one group of a program which ends at once.
Words dispatch_packets() {
    namespace P = prosper::agc::Pm4;
    alignas(256) static const uint32_t code[] = {0xbf810000u};
    static ShaderReg registers[] = {{P::COMPUTE_PGM_LO, 0}, {P::COMPUTE_PGM_HI, 0}};
    static AgcShaderHeader shader{};
    shader.file_header = 0x34333231u;
    shader.version = 0x18;
    shader.sh_registers = registers;
    shader.shader_size = sizeof(code);
    shader.num_sh_registers = 2;
    void* registered = nullptr;
    EXPECT_EQ(prosper::Hle::lookup("f3dg2CSgRKY")(reinterpret_cast<uint64_t>(&registered),
                                                  reinterpret_cast<uint64_t>(&shader),
                                                  reinterpret_cast<uint64_t>(code), 0, 0, 0),
              0u);
    return {0xc0020000u | IT_SET_SH_REG << 8u,
            P::COMPUTE_PGM_LO,
            registers[0].value,
            registers[1].value,
            0xc0030000u | IT_SET_SH_REG << 8u,
            P::COMPUTE_NUM_THREAD_X,
            1u,
            1u,
            1u,
            0xc0030000u | IT_DISPATCH_DIRECT << 8u,
            1u,
            1u,
            1u,
            1u};
}

struct WatchedDispatches {
    explicit WatchedDispatches(const uint64_t& word) {
        set_submit_compute([&](const std::vector<ComputeItem>&) {
            seen.push_back(word);
            return true;
        });
        set_submit_renderer([](const std::vector<DrawItem>&, uint32_t, uint32_t) {
            return std::vector<uint8_t>{};
        });
    }
    WatchedDispatches(const WatchedDispatches&) = delete;
    WatchedDispatches& operator=(const WatchedDispatches&) = delete;
    ~WatchedDispatches() {
        set_submit_compute({});
        set_submit_renderer({});
    }
    std::vector<uint64_t> seen;
};

// One call runs a submission that waits on another queue together with the one that ends its wait. What
// the first left behind its last operation is earlier work for the second, whatever its packets' numbers.
TEST(SubmitSchedulerDriver, APieceOfAnotherQueueInTheSameCallFindsWhatTheFirstLeft) {
    prosper::register_builtin_hle();
    prosper_gpu_drain_completion_writes();
    alignas(8) static uint64_t go, constants, other;
    go = constants = other = 0;
    auto waiting = Buffer{}.wait(&go, 1);
    const Words dispatch = dispatch_packets();
    waiting.words.insert(waiting.words.end(), dispatch.begin(), dispatch.end());
    Buffer releasing;
    for (int i = 0; i < 16; ++i) releasing.write_data(&other, {1});
    releasing.write_data(&constants, {7}).write(&go, 1);
    const WatchedDispatches watched(constants);
    submit_through_the_driver(waiting, 1);
    EXPECT_TRUE(watched.seen.empty());
    submit_through_the_driver(releasing);
    EXPECT_EQ(watched.seen, std::vector<uint64_t>{7u});
}

// Silent Hill 2 draws in the submit whose dispatches still use the memory that a later packet fills.
TEST(SubmitSchedulerDriver, ASubmitThatAlsoDrawsKeepsAnUploadBehindItsDispatch) {
    prosper::register_builtin_hle();
    prosper_gpu_drain_completion_writes();
    alignas(8) static uint64_t table;
    table = 5;
    Buffer stream{dispatch_packets()};
    stream.words.insert(stream.words.end(), {0xc0010000u | IT_DRAW_INDEX_AUTO << 8u, 3u, 2u});
    stream.write_data(&table, {9});
    const WatchedDispatches watched(table);
    submit_through_the_driver(stream);
    EXPECT_EQ(watched.seen, std::vector<uint64_t>{5u});
    EXPECT_EQ(table, 9u);
}

struct JumpConditionCase {
    const char* name;
    bool after_a_copy;   // the write then stays with the submission until the executor runs it
    uint32_t before;   // in memory when the submission arrives
    bool wide;   // the write covers more than the condition: only its execution tells
    uint32_t written;
    bool runs;
};

class JumpConditionTest : public testing::TestWithParam<JumpConditionCase> {
protected:
    // The buffers here are not guest mappings: only their addresses can tell them apart.
    void SetUp() override { prosper::guest_addresses_name_memory() = true; }
    void TearDown() override { prosper::guest_addresses_name_memory() = false; }
};

// The jump reads its condition after the write in front of it, and the rest of the submission is
// not lost (Dawnwalker's opening stopped for good on that).
TEST_P(JumpConditionTest, IsWhatTheSubmissionWroteBeforeIt) {
    const JumpConditionCase& test = GetParam();
    alignas(8) static uint64_t from = 1, to = 0, inside = 0, after = 0;
    alignas(8) static std::array<uint64_t, 2> block{};   // the condition and what follows it
    const uint64_t* const condition = block.data();
    to = inside = after = 0;
    block = {test.before, 0};
    const auto target = Buffer{}.write(&inside, 1);
    Buffer buffer;
    if (test.after_a_copy) buffer.copy(&to, &from);
    if (test.wide)
        buffer.write_data(condition, {test.written, 0, 7, 0});
    else
        buffer.write(condition, test.written);
    jump_if(buffer, condition, target).write(&after, 1);
    submit_through_the_driver(buffer);
    EXPECT_EQ(inside, test.runs ? 1u : 0u);
    EXPECT_EQ(after, 1u) << "the submission was thrown away";
    EXPECT_EQ(to, test.after_a_copy ? 1u : 0u);
}

INSTANTIATE_TEST_SUITE_P(
    Writes, JumpConditionTest,
    testing::Values(JumpConditionCase{"SetByAQueuedWrite", false, 0, false, 1, true},
                    JumpConditionCase{"ClearedByAQueuedWrite", false, 1, false, 0, false},
                    JumpConditionCase{"SetBehindACopy", true, 0, false, 1, true},
                    JumpConditionCase{"ClearedBehindACopy", true, 1, false, 0, false},
                    JumpConditionCase{"SetByAWideWriteBehindACopy", true, 0, true, 1, true},
                    JumpConditionCase{"ClearedByAWideWriteBehindACopy", true, 1, true, 0, false}),
    [](const auto& info) { return std::string(info.param.name); });

// Copies and other writes to one condition: the last one in the stream decides, and stays in memory.
class JumpBehindACopyOfItsCondition : public testing::Test {
protected:
    void SetUp() override {
        prosper::guest_addresses_name_memory() = true;
        block = {0, 0};
        other = inside = after = 0;
    }
    void TearDown() override { prosper::guest_addresses_name_memory() = false; }
    void expect(Buffer& before, bool runs) {
        const auto target = Buffer{}.write(&inside, 1);
        jump_if(before, block.data(), target).write(&after, 1);
        submit_through_the_driver(before);
        EXPECT_EQ(inside, runs ? 1u : 0u);
        EXPECT_EQ(after, 1u) << "the submission was thrown away";
        EXPECT_EQ(static_cast<uint32_t>(block[0]), runs ? 1u : 0u);
    }

    alignas(8) static inline std::array<uint64_t, 2> block;   // the condition and what follows it
    alignas(8) static inline uint64_t zero = 0, one = 1, other = 0, inside = 0, after = 0;
};

TEST_F(JumpBehindACopyOfItsCondition, TheCopyIsLast) {
    auto buffer = Buffer{}.copy(&other, &one).write(block.data(), 1).copy(block.data(), &zero);
    expect(buffer, false);
}

TEST_F(JumpBehindACopyOfItsCondition, TheCopyIsLastBehindAWideWrite) {
    auto buffer = Buffer{}
                      .copy(&other, &one)
                      .write_data(block.data(), {1, 0, 7, 0})
                      .copy(block.data(), &zero);
    expect(buffer, false);
}

TEST_F(JumpBehindACopyOfItsCondition, TheWriteIsLast) {
    auto buffer = Buffer{}.copy(block.data(), &zero).write(block.data(), 1);
    expect(buffer, true);
}

TEST_F(JumpBehindACopyOfItsCondition, OnlyTheCopyWritesIt) {
    auto buffer = Buffer{}.copy(block.data(), &one);
    expect(buffer, true);
}

// The register block is read in between, and is itself what the copy wrote.
TEST_F(JumpBehindACopyOfItsCondition, ARegisterBlockIsReadBetweenTheWrites) {
    alignas(8) static uint64_t registers = 0;
    auto buffer = Buffer{}.copy(&registers, &zero).write(block.data(), 1);
    buffer.words.insert(buffer.words.end(),
                        {header(4, R_CX_REGS_INDIRECT), 1u, low(&registers), high(&registers)});
    buffer.write(block.data(), 0);
    expect(buffer, false);
}

TEST_F(SubmitSchedulerTest, AWaitNothingSatisfiesIsPassedAfterAWhile) {
    const auto buffer = Buffer{}.wait(&a, 1).write(&b, 1).wait(&a, 1).write(&c, 1);
    submit(kGraphics, {&buffer});
    poll_at(now + 249);
    EXPECT_EQ(b, 0u);
    poll_at(now + 1);
    EXPECT_EQ(b, 1u);
    EXPECT_EQ(c, 0u) << "only the wait that ran out is passed";
    EXPECT_EQ(scheduler.timeouts(), 1u);
    poll_at(now + 250);
    EXPECT_EQ(c, 1u);
    EXPECT_FALSE(scheduler.parked());
}

// While other queues run, theirs may be the write this one waits for.
TEST_F(SubmitSchedulerTest, ABusyMachineIsGivenLongerThanAnIdleOne) {
    const auto stuck = Buffer{}.wait(&a, 1).write(&b, 1);
    const auto busy = Buffer{}.write(&c, 1);
    submit(kGraphics, {&stuck});
    for (int i = 0; i < 19; ++i) {
        now += 100;
        submit(kCompute, {&busy});
    }
    EXPECT_EQ(b, 0u);
    EXPECT_EQ(scheduler.timeouts(), 0u);
    now += 100;
    submit(kCompute, {&busy});
    EXPECT_EQ(b, 1u);
    EXPECT_EQ(scheduler.timeouts(), 1u);
}

// Labels prosper never writes must cost a title a few waits, not one per frame.
TEST_F(SubmitSchedulerTest, AQueueWhoseWaitsKeepRunningOutIsNotStoppedForAWhile) {
    const auto buffer = Buffer{}.wait(&a, 1).write(&b, 1);
    for (int i = 0; i < 3; ++i) {
        b = 0;
        submit(kGraphics, {&buffer});
        EXPECT_EQ(b, 0u);
        poll_at(now + 250);
        EXPECT_EQ(b, 1u);
    }
    EXPECT_EQ(scheduler.timeouts(), 3u);
    b = 0;
    submit(kGraphics, {&buffer});
    EXPECT_EQ(b, 1u) << "the fourth is not stopped";
    now += 5001;
    b = 0;
    submit(kGraphics, {&buffer});
    EXPECT_EQ(b, 0u) << "and later it is again";
}
}   // namespace
