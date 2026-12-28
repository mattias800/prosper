// test_eop_write — Stage B of docs/gpu/GPU_EXECUTOR_DESIGN.md: the CommandProcessor honors the Dcb's
// memory-side effects. RELEASE_MEM / EVENT_WRITE_EOP label writes ride a completion queue and a
// WRITE_DATA is applied at the renderer/drain boundary — correct end-of-pipe semantics, not a shim.
// This hand-builds the exact packet layout hle_agc.cpp's builders emit (the
// builders themselves read SysV stack args via __builtin_frame_address, only valid under the loaded
// game) and asserts run_command_buffer writes the right bytes to the target address.
#include "gpu/pm4/command_processor.hpp"
#include <gtest/gtest.h>
#include "gpu/pm4/pending_write_snapshot.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/execute/mb3_freelist.hpp"
#include "gpu/pm4/pm4_decode.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/memory/guest_memory_topology.hpp"
#include "host/memory/guest_write_watch.hpp"
#include "host/image/exec_image.hpp"
#include "hle/dispatch/nid.hpp"
#include <cstdio>
#include <cstdint>
#include <cstdlib>   // setenv/_putenv_s: arm the #1226-retired suppression guards for this test
#include <cstring>
#include <array>
#include <atomic>
#include <chrono>
#include <initializer_list>
#include <future>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

using namespace prosper::gpu;

// The guest TSC clock the GPU EOP timestamp shares (hle_kernel_time.cpp) — same source as
// sceKernelReadTsc, so a GPU fence timestamp and a CPU TSC read lie on one timeline (#156).
extern "C" uint64_t prosper_guest_tsc_ns();
extern "C" void prosper_label_hist_dma_built(uint64_t addr, uint64_t cb, uint32_t src, uint8_t builder);
extern "C" void prosper_label_hist_dump(uint64_t addr, char* out, unsigned cap);
// #1226: uncapped total of PROSPER_WRITE_TRAP payload matches (see command_processor.cpp).
extern "C" uint64_t prosper_gpu_write_trap_matches();
extern "C" void prosper_dma_backing_write_fail_once_for_test();
extern "C" void prosper_rel1_forge_suppress_all_override_for_test(int value);
extern "C" void prosper_rel1_forge_decision_reset_for_test();
extern "C" void prosper_rel1_forge_decision_totals(uint64_t* candidates, uint64_t* suppressed,
                                                     uint64_t* landed);
extern "C" bool prosper_rel1_forge_report_due_for_test(uint64_t candidates);
// #1226: the forge-shape predicates, split into the DECISION window the default guards use and the
// REPORT window a census must use. Returns the narrow (guard-reachable) verdict; *wide receives the
// report verdict.
extern "C" int prosper_forge_predicate_for_test(uint64_t pre, uint64_t width, uint64_t value,
                                                int* wide);
// #1226: the windowless live-pointer shape behind PROSPER_LIVEPTR_TRIP / PROSPER_NONHEAP_PTR_GUARD,
// and the guard's own narrower content decision (the shape PLUS `!heap_ptr_like`).
extern "C" int prosper_liveptr_shape_for_test(uint64_t pre, uint64_t width, uint64_t value);
extern "C" int prosper_nonheap_guard_content_for_test(uint64_t pre, uint64_t width, uint64_t value);

#define CHECK(c, m) EXPECT_TRUE(c) << (m)

#ifdef _WIN32
static int test_fileno(FILE* stream) { return _fileno(stream); }
static int test_dup(int descriptor) { return _dup(descriptor); }
static int test_dup2(int source, int destination) { return _dup2(source, destination); }
static void test_close(int descriptor) { _close(descriptor); }
#else
static int test_fileno(FILE* stream) { return fileno(stream); }
static int test_dup(int descriptor) { return dup(descriptor); }
static int test_dup2(int source, int destination) { return dup2(source, destination); }
static void test_close(int descriptor) { close(descriptor); }
#endif

template <typename Fn>
static std::string capture_stderr(Fn&& action) {
    FILE* capture = std::tmpfile();
    if (!capture) return {};
    std::fflush(stderr);
    const int stderr_fd = test_fileno(stderr);
    const int saved_fd = test_dup(stderr_fd);
    if (saved_fd < 0 || test_dup2(test_fileno(capture), stderr_fd) < 0) {
        if (saved_fd >= 0) test_close(saved_fd);
        std::fclose(capture);
        return {};
    }
    action();
    std::fflush(stderr);
    test_dup2(saved_fd, stderr_fd);
    test_close(saved_fd);
    std::rewind(capture);
    std::string output;
    char chunk[2048];
    while (const size_t bytes = std::fread(chunk, 1, sizeof(chunk), capture))
        output.append(chunk, bytes);
    std::fclose(capture);
    return output;
}

// PM4 type-3 NOP-wrapped header, identical to hle_agc.cpp PM4(): len = total dwords incl. header.
static uint32_t PM4(uint32_t len, uint32_t op, uint32_t r) {
    return 0xC0000000u | (((len - 2u) & 0x3fffu) << 16u) | ((op & 0xffu) << 8u) | ((r & (R_NUM - 1u)) << 2u);
}

// Fold + drain: completion writes ride the modeled pipe-drain queue (#312) and become
// guest-visible at a drain point — tests assert the guest-visible (post-drain) state.
static size_t run_cb(const uint32_t* buf, size_t dwords, GpuState& st) {
    size_t n = run_command_buffer(buf, dwords, st);
    execute_nonrender_submit_work(st);
    prosper_gpu_drain_completion_writes();
    return n;
}

TEST(EopWrite, Contract) {
    // Keep an inherited developer environment from turning this unit test into the destructive
    // #1226 all-forge-suppressed arm. Individual checks opt into that arm below.
    prosper_rel1_forge_suppress_all_override_for_test(0);
    prosper_rel1_forge_decision_reset_for_test();
    printf("== test_eop_write ==\n");

    // The default-off ordered-wait diagnostic must distinguish the exact effects that are safe to
    // overlay from the ones that explain a fail-closed submit. These checks exercise the same
    // classifier the live GFXLOG reporter uses. Reporter spelling is asserted separately against
    // captured stderr, so a reporter-only mutation cannot hide behind these behavioral checks.
    {
        uint64_t label = 0xaaaabbbbccccddddull;
        const uint64_t address = reinterpret_cast<uint64_t>(&label);

        Pm4Command immediate{};
        immediate.kind = Pm4Command::Kind::DmaData;
        immediate.dd_dst = address;
        immediate.dd_src = 0x11223344u;
        immediate.dd_bytes = sizeof(label);
        immediate.dd_valid = true;
        GpuState::MemoryEffect immediate_effect(immediate, 11);
        const OrderedWaitEffectDiagnostic immediate_diag =
            diagnose_ordered_wait_effect(immediate_effect, address, label);
        CHECK(immediate_diag.effect_class == OrderedWaitEffectClass::ImmediateDma &&
                  immediate_diag.overlay == OrderedWaitEffectOverlay::Applied &&
                  immediate_diag.value_after == 0x1122334411223344ull,
              "ordered-wait diagnostic identifies an exact immediate DMA overlay");

        Pm4Command release32{};
        release32.kind = Pm4Command::Kind::ReleaseMem;
        release32.rel_addr = address;
        release32.rel_data_sel = 1;
        release32.rel_value = 0x55667788u;
        release32.rel_value_valid = true;
        GpuState::MemoryEffect release32_effect(release32, 12);
        const OrderedWaitEffectDiagnostic release32_diag =
            diagnose_ordered_wait_effect(release32_effect, address, label);
        CHECK(release32_diag.effect_class == OrderedWaitEffectClass::FixedRelease32 &&
                  release32_diag.overlay == OrderedWaitEffectOverlay::Applied &&
                  release32_diag.value_after == 0xaaaabbbb55667788ull,
              "ordered-wait diagnostic identifies an exact fixed 32-bit release overlay");

        Pm4Command release64 = release32;
        release64.rel_data_sel = 2;
        release64.rel_value = 0x0123456789abcdefull;
        GpuState::MemoryEffect release64_effect(release64, 13);
        const OrderedWaitEffectDiagnostic release64_diag =
            diagnose_ordered_wait_effect(release64_effect, address, label);
        CHECK(release64_diag.effect_class == OrderedWaitEffectClass::FixedRelease64 &&
                  release64_diag.overlay == OrderedWaitEffectOverlay::Applied &&
                  release64_diag.value_after == release64.rel_value,
              "ordered-wait diagnostic identifies an exact fixed 64-bit release overlay");

        const uint32_t write_words[] = {0x10203040u, 0x50607080u};
        Pm4Command write{};
        write.kind = Pm4Command::Kind::WriteData;
        write.wd_addr = address;
        write.wd_declared_num = 2;
        write.wd_num = 2;
        write.wd_data = write_words;
        write.wd_valid = true;
        GpuState::MemoryEffect write_effect(write, 14);
        const OrderedWaitEffectDiagnostic write_diag =
            diagnose_ordered_wait_effect(write_effect, address, label);
        CHECK(write_diag.effect_class == OrderedWaitEffectClass::WriteData &&
                  write_diag.overlay == OrderedWaitEffectOverlay::Applied &&
                  write_diag.value_after == 0x5060708010203040ull,
              "ordered-wait overlay preserves WRITE_DATA low/high dword order");

        GpuState::MemoryEffect unowned_write_effect(write, 16);
        unowned_write_effect.cmd.wd_data = write_words;
        const OrderedWaitEffectDiagnostic unowned_write_diag =
            diagnose_ordered_wait_effect(unowned_write_effect, address, label);
        CHECK(unowned_write_diag.effect_class == OrderedWaitEffectClass::WriteDataUnowned &&
                  unowned_write_diag.overlay == OrderedWaitEffectOverlay::Ambiguous &&
                  unowned_write_diag.value_after == label,
              "ordered-wait overlay rejects a WRITE_DATA payload outside its owned snapshot");

        const uint32_t oversized_words[] = {0x10203040u, 0x50607080u, 0x90a0b0c0u};
        Pm4Command oversized_write = write;
        oversized_write.wd_declared_num = 3;
        oversized_write.wd_num = 3;
        oversized_write.wd_data = oversized_words;
        GpuState::MemoryEffect oversized_write_effect(oversized_write, 17);
        const OrderedWaitEffectDiagnostic oversized_write_diag =
            diagnose_ordered_wait_effect(oversized_write_effect, address, label);
        CHECK(oversized_write_diag.effect_class == OrderedWaitEffectClass::WriteDataOversized &&
                  oversized_write_diag.overlay == OrderedWaitEffectOverlay::Ambiguous &&
                  oversized_write_diag.value_after == label,
              "ordered-wait overlay rejects WRITE_DATA wider than the waited qword");

        uint64_t copy_source = 0;
        Pm4Command address_dma = immediate;
        address_dma.dd_src = reinterpret_cast<uint64_t>(&copy_source);
        address_dma.dd_sels = kDmaDataAddressSource;
        GpuState::MemoryEffect address_effect(address_dma, 18);
        const OrderedWaitEffectDiagnostic address_diag =
            diagnose_ordered_wait_effect(address_effect, address, label);
        CHECK(address_diag.effect_class == OrderedWaitEffectClass::AddressDma &&
                  address_diag.overlay == OrderedWaitEffectOverlay::Ambiguous,
              "ordered-wait diagnostic keeps an address DMA dependency ambiguous");

        Pm4Command timestamp{};
        timestamp.kind = Pm4Command::Kind::EventWrite;
        timestamp.event_addr = address;
        GpuState::MemoryEffect timestamp_effect(timestamp, 19);
        const OrderedWaitEffectDiagnostic timestamp_diag =
            diagnose_ordered_wait_effect(timestamp_effect, address, label);
        CHECK(timestamp_diag.effect_class == OrderedWaitEffectClass::EventTimestamp &&
                  timestamp_diag.overlay == OrderedWaitEffectOverlay::Ambiguous,
              "ordered-wait diagnostic keeps an event timestamp dependency ambiguous");

        Pm4Command dynamic_release = release32;
        dynamic_release.rel_data_sel = 3;
        dynamic_release.rel_value_valid = false;
        GpuState::MemoryEffect dynamic_effect(dynamic_release, 20);
        const OrderedWaitEffectDiagnostic dynamic_diag =
            diagnose_ordered_wait_effect(dynamic_effect, address, label);
        CHECK(dynamic_diag.effect_class == OrderedWaitEffectClass::DynamicRelease &&
                  dynamic_diag.overlay == OrderedWaitEffectOverlay::Ambiguous,
              "ordered-wait diagnostic keeps a timestamp release dependency ambiguous");

        Pm4Command offset_release = release32;
        offset_release.rel_addr = address + sizeof(uint32_t);
        GpuState::MemoryEffect offset_effect(offset_release, 21);
        const OrderedWaitEffectDiagnostic offset_diag =
            diagnose_ordered_wait_effect(offset_effect, address, label);
        CHECK(offset_diag.effect_class == OrderedWaitEffectClass::OffsetOverlap &&
                  offset_diag.overlay == OrderedWaitEffectOverlay::Ambiguous,
              "ordered-wait diagnostic keeps a partial offset overlap ambiguous");
    }

    // #1226: the generation and MB3-freelist suppression families are OFF by default (their
    // content/membership premises misfire on live protocols — see generation_guard() /
    // mb3_freelist_guard() in command_processor.cpp). This test verifies the suppression
    // MECHANISMS, so arm them explicitly; the env is read once before any fold below.
#ifdef _WIN32
    _putenv_s("PROSPER_GENERATION_GUARD", "1");
    _putenv_s("PROSPER_MB3_FREELIST_GUARD", "1");
    _putenv_s("PROSPER_WRITE_TRAP", "0x5a5a0001");
    _putenv_s("PROSPER_GFXLOG", "");
#else
    setenv("PROSPER_GENERATION_GUARD", "1", 1);
    setenv("PROSPER_MB3_FREELIST_GUARD", "1", 1);
    setenv("PROSPER_WRITE_TRAP", "0x5a5a0001", 1);
    unsetenv("PROSPER_GFXLOG");
#endif

    // SDK-13 completion writes must remain invisible for the entire guest submit import. The
    // synchronous renderer may consume an unrelated resource upload, but it must not expose either
    // half of an ordered label initialization -> release pair. A drain after scope end publishes the
    // pair; an early publication could let another guest thread recycle the label while the submitter
    // is still updating its allocation lists.
    {
        uint64_t label = 0xaaaaaaaa55555555ull;
        uint32_t resource = 0;
        uint32_t buf[19]{};
        const uint64_t label_addr = (uint64_t)(uintptr_t)&label;
        const uint64_t resource_addr = (uint64_t)(uintptr_t)&resource;
        buf[0] = PM4(6, IT_NOP, R_WRITE_DATA);
        buf[1] = 0;
        buf[2] = (uint32_t)label_addr; buf[3] = (uint32_t)(label_addr >> 32);
        buf[4] = 1; buf[5] = 0;                       // ordered label initialization
        buf[6] = PM4(7, IT_NOP, R_RELEASE_MEM);
        buf[7] = (uint32_t)label_addr; buf[8] = (uint32_t)(label_addr >> 32);
        buf[9] = 2;
        buf[10] = 0x76543210u; buf[11] = 0xfedcba98u;
        buf[12] = 0x04;
        buf[13] = PM4(6, IT_NOP, R_WRITE_DATA);
        buf[14] = 0;
        buf[15] = (uint32_t)resource_addr; buf[16] = (uint32_t)(resource_addr >> 32);
        buf[17] = 1; buf[18] = 0x13579bdfu;           // renderer resource upload
        GpuState st;
        prosper_gpu_submit_scope_begin();
        const auto observe_queue = [] {
            std::optional<PendingWriteSnapshot> snapshot;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
            do {
                snapshot = try_pending_write_snapshot();
                if (snapshot) break;
                std::this_thread::yield();
            } while (std::chrono::steady_clock::now() < deadline);
            return snapshot;
        };
        const auto scope_start = observe_queue();
        const size_t n = run_command_buffer(buf, 19, st);
        const auto queued = observe_queue();
        CHECK(queued && queued->queued == 3 && queued->active_submits == 1 &&
              queued->inflight_batches == 0 && queued->scope_begins == queued->scope_ends + 1,
              "pending snapshot observes three real queued writes inside the submit");
        prosper_gpu_drain_renderer_writes();
        const auto retained = observe_queue();
        CHECK(retained && retained->queued == 2 && retained->active_submits == 1,
              "pending snapshot observes the selective resource drain without draining labels");
        CHECK(n == 3 && prosper_gpu_submit_scope_active(),
              "SDK-13 submit scope retains queued label writes");
        CHECK(resource == 0x13579bdfu,
              "renderer drain applies an unrelated resource upload inside the submit");
        CHECK(label == 0xaaaaaaaa55555555ull,
              "renderer drain keeps an overlapping label init and fence private");
        // Every submit NID has a return hook, including invalid calls that return before scope_begin.
        // Model one of those rejected calls on a second guest thread while this valid submit remains
        // stalled: its unmatched hook must not consume this thread's token or expose this label.
        std::thread rejected_submit_return([] { prosper_gpu_submit_scope_end(); });
        rejected_submit_return.join();
        CHECK(prosper_gpu_submit_scope_active() && label == 0xaaaaaaaa55555555ull,
              "unmatched return hook cannot retire another thread's active submit");
        // A different submitter may enter while this outer scope is still active. Requiring an
        // empty queue unconditionally would block a producer needed by the active submit (#3674).
        std::promise<void> concurrent_returned;
        auto returned = concurrent_returned.get_future();
        std::thread concurrent_submit([&] {
            prosper_gpu_submit_scope_begin();
            prosper_gpu_submit_scope_end();
            concurrent_returned.set_value();
        });
        const bool concurrent_admitted =
            returned.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
        CHECK(concurrent_admitted, "a concurrent active submit bypasses retired-queue admission");
        if (!concurrent_admitted) {
            // Release the outer scope so a broken admission predicate fails rather than hanging
            // the test. Re-enter after joining to keep the remaining lifecycle checks bounded.
            prosper_gpu_submit_scope_end();
            concurrent_submit.join();
            prosper_gpu_submit_scope_begin();
        } else concurrent_submit.join();
        const auto after_concurrent = observe_queue();
        CHECK(after_concurrent && after_concurrent->active_submits == 1 &&
              after_concurrent->queued == 2 && label == 0xaaaaaaaa55555555ull,
              "concurrent return keeps the outer submit's completion label private");
        // A same-thread re-entrant tagged import opens its own scope before validation. Its return
        // checkpoint consumes only that nested token, leaving the outer invocation active.
        prosper_gpu_submit_scope_begin();
        prosper_gpu_submit_scope_end();
        CHECK(prosper_gpu_submit_scope_active() && label == 0xaaaaaaaa55555555ull,
              "matched nested return hook preserves the outer same-thread submit");
        // Model an arbitrarily descheduled submit handler after all HLE work is complete but before
        // its generated import trampoline reaches the return checkpoint. This exceeds the old 1 ms
        // grace timer and proves elapsed time cannot publish a label while the scope is still active.
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(prosper_gpu_submit_scope_active() && label == 0xaaaaaaaa55555555ull,
              "completion stays private across a stalled pre-return checkpoint");
        prosper_gpu_submit_scope_end();
        prosper_gpu_drain_completion_writes();
        CHECK(label == 0xfedcba9876543210ull,
              "ordered label initialization and fence become visible after submit scope end");
        const auto drained = observe_queue();
        CHECK(scope_start && drained && drained->queued == 0 && drained->active_submits == 0 &&
              drained->front_item_age_ns == 0 && drained->scope_begins == drained->scope_ends &&
              drained->deadline_resets == scope_start->deadline_resets + 1,
              "nested and unmatched returns preserve snapshot balance and reset only at final return");
    }

    // A fast sequence of outer submit calls must not postpone retired completion labels forever
    // by repeatedly resetting the 1 ms worker deadline. The next outer admission is a safe point:
    // the previous import has returned, while none of the new submit's labels exist yet (#3674).
    {
        uint64_t label = 0;
        const uint64_t address = reinterpret_cast<uintptr_t>(&label);
        // The caller lands them itself whenever it gets there before the worker thread has woken.
        std::atomic<uint32_t> landed_by_caller{0};
        set_guest_gpu_write_observer(
            [&, caller = std::this_thread::get_id()](uint64_t at, uint64_t, const char*) {
                landed_by_caller += at == address && std::this_thread::get_id() == caller;
            });
        for (uint32_t value = 1; value <= 200; ++value) {
            const uint32_t stream[] = {
                PM4(7, IT_NOP, R_RELEASE_MEM), static_cast<uint32_t>(address),
                static_cast<uint32_t>(address >> 32), 2, value, 0, 0x04};
            GpuState st;
            prosper_gpu_submit_scope_begin();
            CHECK(run_command_buffer(stream, 7, st) == 1,
                  "consecutive-scope fixture queues a real completion label");
            CHECK(label == value - 1,
                  "current submit completion remains private before its return");
            prosper_gpu_submit_scope_end();
            prosper_gpu_submit_scope_begin();
            CHECK(label == value,
                  "next outer submit admits only after retired completion writes drain");
            prosper_gpu_submit_scope_end();
        }
        prosper_gpu_drain_completion_writes();
        set_guest_gpu_write_observer({});
        CHECK(landed_by_caller > 0, "the next submitter does not wait for the worker to wake");
    }

    // An event is delivered behind the writes of the submit that raised it, also behind those the
    // submit queues after the delivery thread began to wait.
    {
        std::array<uint64_t, 256>
            labels{};   // many: delivery would have to win a race to miss none
        std::vector<uint32_t> stream;
        for (const uint64_t& label : labels) {
            const uint64_t address = reinterpret_cast<uintptr_t>(&label);
            stream.insert(stream.end(),
                          {PM4(7, IT_NOP, R_RELEASE_MEM), static_cast<uint32_t>(address),
                           static_cast<uint32_t>(address >> 32), 2, 9, 0, 0x04});
        }
        prosper_gpu_submit_scope_begin();
        std::atomic<bool> returned{false};
        uint64_t seen = 0;
        std::thread delivery([&] {
            prosper_gpu_drain_completion_writes();
            seen = labels.back();
            returned = true;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        GpuState st;
        CHECK(run_command_buffer(stream.data(), stream.size(), st) == labels.size(),
              "the active submit queues its labels late");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(!returned && labels.front() == 0,
              "delivery waits while the submit that raised it is active");
        prosper_gpu_submit_scope_end();
        delivery.join();
        CHECK(seen == 9, "delivery saw the last label that was queued after it began to wait");
    }

    // Hold an actual worker effect outside p.mx so the next caller deterministically enters
    // admission wait. No assertion depends on winning a race against the modeled grace timer.
    {
        uint64_t labels[2] = {};
        std::promise<void> worker_entered, release_worker;
        auto entered = worker_entered.get_future();
        auto release = release_worker.get_future().share();
        const auto observe_until = [](auto predicate) {
            std::optional<PendingWriteSnapshot> state;
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            do {
                state = try_pending_write_snapshot();
                if (state && predicate(*state)) return state;
                std::this_thread::yield();
            } while (std::chrono::steady_clock::now() < until);
            return std::optional<PendingWriteSnapshot>{};
        };
        prosper_gpu_drain_completion_writes();
        const auto before = observe_until([](const auto&) { return true; });
        set_guest_gpu_write_observer([&](uint64_t address, uint64_t, const char*) {
            if (address == reinterpret_cast<uint64_t>(&labels[0])) {
                worker_entered.set_value();
                release.wait();
            }
        });
        std::vector<uint32_t> stream;
        for (unsigned i = 0; i < 2; ++i) {
            const auto address = reinterpret_cast<uint64_t>(&labels[i]);
            const uint32_t command[] = {PM4(7, IT_NOP, R_RELEASE_MEM),
                static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32),
                2, 0x61000000u + i, 0, 0x04};
            stream.insert(stream.end(), std::begin(command), std::end(command));
        }
        GpuState state;
        prosper_gpu_submit_scope_begin();
        CHECK(run_command_buffer(stream.data(), stream.size(), state) == 2,
              "observer fixture queues two real completion writes");
        prosper_gpu_submit_scope_end();
        const bool held = entered.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
        CHECK(held, "worker reached the held completion effect");
        std::promise<bool> admitted;
        auto result = admitted.get_future();
        std::thread caller;
        if (held) {
            caller = std::thread([&] {
                prosper_gpu_submit_scope_begin();
                const bool ready = labels[0] == 0x61000000u && labels[1] == 0x61000001u;
                prosper_gpu_submit_scope_end();
                admitted.set_value(ready);
            });
            const auto waiting = observe_until([](const auto& q) { return q.admission_waiters == 1; });
            CHECK(waiting && waiting->active_submits == 0 && waiting->inflight_batches == 1 &&
                  waiting->queued == 1 && before && waiting->admission_wait_count == before->admission_wait_count,
                  "live waiter is observable before completed counters advance");
        }
        release_worker.set_value(); // always release before cleanup, including timeout paths
        if (caller.joinable()) {
            if (result.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
                std::fprintf(stderr, "admission observer fixture failed to unblock after worker release\n");
                std::exit(2); // bounded failure; never destroy references retained by a stuck worker
            }
            CHECK(result.get(), "both held and queued labels land before the waiting caller admits");
            caller.join();
        }
        prosper_gpu_drain_completion_writes();
        set_guest_gpu_write_observer({});
        const auto after = observe_until([](const auto&) { return true; });
        CHECK(before && after && after->admission_waiters == 0 &&
              after->admission_wait_count == before->admission_wait_count + 1 &&
              after->admission_retired_wait_count == before->admission_retired_wait_count + 1 &&
              after->admission_wait_ns > before->admission_wait_ns &&
              after->admission_retired_wait_ns > before->admission_retired_wait_ns &&
              after->admission_wait_ns - before->admission_wait_ns ==
                  after->admission_retired_wait_ns - before->admission_retired_wait_ns &&
              after->admission_wait_max_ns >= after->admission_wait_ns - before->admission_wait_ns,
              "one completed real admission wait records its elapsed and retired-subset cost");
        prosper_gpu_submit_scope_begin();
        prosper_gpu_submit_scope_end();
        const auto empty = observe_until([](const auto&) { return true; });
        CHECK(after && empty && empty->admission_wait_count == after->admission_wait_count &&
              empty->admission_wait_ns == after->admission_wait_ns,
              "empty-queue admission does not invent a timed wait");
    }

    // Renderer drains routinely encounter hundreds of resource uploads behind thousands of private
    // completion labels. Exercise the stable batched extraction: every unrelated write must land in
    // packet order while the overlapping label initialization/release pair remains hidden.
    {
        constexpr uint32_t resource_count = 256;
        uint64_t label = 0x123456789abcdef0ull;
        std::vector<uint32_t> resources(resource_count, 0);
        std::vector<uint32_t> stream;
        stream.reserve(13u + resource_count * 6u);
        auto append_write = [&](uint64_t addr, uint32_t value) {
            stream.push_back(PM4(6, IT_NOP, R_WRITE_DATA));
            stream.push_back(0);
            stream.push_back(static_cast<uint32_t>(addr));
            stream.push_back(static_cast<uint32_t>(addr >> 32));
            stream.push_back(1);
            stream.push_back(value);
        };
        append_write(reinterpret_cast<uint64_t>(&label), 0);
        stream.push_back(PM4(7, IT_NOP, R_RELEASE_MEM));
        stream.push_back(static_cast<uint32_t>(reinterpret_cast<uint64_t>(&label)));
        stream.push_back(static_cast<uint32_t>(reinterpret_cast<uint64_t>(&label) >> 32));
        stream.push_back(2);
        stream.push_back(0x76543210u);
        stream.push_back(0xfedcba98u);
        stream.push_back(0x04);
        for (uint32_t i = 0; i < resource_count; ++i)
            append_write(reinterpret_cast<uint64_t>(&resources[i]), 0x61000000u + i);

        GpuState st;
        prosper_gpu_submit_scope_begin();
        const size_t n = run_command_buffer(stream.data(), stream.size(), st);
        prosper_gpu_drain_renderer_writes();
        bool resources_ready = true;
        for (uint32_t i = 0; i < resource_count; ++i)
            resources_ready &= resources[i] == 0x61000000u + i;
        CHECK(n == resource_count + 2u && resources_ready,
              "batched renderer drain applies every unrelated resource write");
        CHECK(label == 0x123456789abcdef0ull,
              "batched renderer drain keeps overlapping completion writes private");
        prosper_gpu_submit_scope_end();
        prosper_gpu_drain_completion_writes();
        CHECK(label == 0xfedcba9876543210ull,
              "batched drain preserves the private label pair's completion order");
    }

    // A RELEASE_MEM writing a 64-bit fence value (data_sel==2) to a label, exactly as agc_cb_release_mem
    // lays it out: [0]=hdr [1..2]=addr [3]=data_sel [4..5]=value lo/hi [6]=action.
    {
        uint64_t label = 0;
        uint32_t buf[7];
        uint64_t addr = (uint64_t)(uintptr_t)&label;
        buf[0] = PM4(7, IT_NOP, R_RELEASE_MEM);
        buf[1] = (uint32_t)(addr & 0xffffffffu); buf[2] = (uint32_t)(addr >> 32);
        buf[3] = 2;                                   // data_sel = Data64
        buf[4] = 0xF00DBEEFu; buf[5] = 0x12345678u;   // value = 0x12345678F00DBEEF
        buf[6] = 0x04;                                // event action
        GpuState st;
        size_t n = run_cb(buf, 7, st);
        CHECK(n == 1, "RELEASE_MEM decoded as one packet");
        CHECK(label == 0x12345678F00DBEEFull, "RELEASE_MEM (data_sel=2) wrote the 64-bit fence value to the label");
    }

    // data_sel==1 -> 32-bit write; the upper 32 bits of the label must be untouched.
    {
        uint64_t label = 0xAAAAAAAAAAAAAAAAull;
        uint32_t buf[7];
        uint64_t addr = (uint64_t)(uintptr_t)&label;
        buf[0] = PM4(7, IT_NOP, R_RELEASE_MEM);
        buf[1] = (uint32_t)(addr & 0xffffffffu); buf[2] = (uint32_t)(addr >> 32);
        buf[3] = 1;                                   // data_sel = Data32Low
        buf[4] = 0x0000CAFEu; buf[5] = 0;
        buf[6] = 0x04;
        GpuState st; run_cb(buf, 7, st);
        CHECK((label & 0xffffffffu) == 0x0000CAFEu, "RELEASE_MEM (data_sel=1) wrote the low 32 bits");
        CHECK((label >> 32) == 0xAAAAAAAAu, "RELEASE_MEM (data_sel=1) left the upper 32 bits untouched");
    }

    // data_sel==3 -> monotonic GPU clock: two successive writes must not decrease.
    {
        uint64_t l1 = 0, l2 = 0;
        auto build = [](uint32_t* buf, uint64_t addr) {
            buf[0] = PM4(7, IT_NOP, R_RELEASE_MEM);
            buf[1] = (uint32_t)(addr & 0xffffffffu); buf[2] = (uint32_t)(addr >> 32);
            buf[3] = 3; buf[4] = 0; buf[5] = 0; buf[6] = 0x04;
        };
        uint32_t b1[7], b2[7];
        build(b1, (uint64_t)(uintptr_t)&l1); build(b2, (uint64_t)(uintptr_t)&l2);
        GpuState st; run_cb(b1, 7, st); run_cb(b2, 7, st);
        CHECK(l1 != 0 && l2 >= l1, "RELEASE_MEM (data_sel=3) wrote a monotonic non-zero GPU clock");
    }

    // #156: the GPU EOP timestamp must share the guest TSC timeline (sceKernelReadTsc) — on real
    // hardware they are the SAME counter. A data_sel=3 fence value must fall between a TSC read
    // taken just before and just after the submit (the old steady_clock had a disjoint epoch, so
    // it would land far outside this window).
    {
        uint64_t label = 0;
        uint32_t buf[7];
        uint64_t addr = (uint64_t)(uintptr_t)&label;
        buf[0] = PM4(7, IT_NOP, R_RELEASE_MEM);
        buf[1] = (uint32_t)(addr & 0xffffffffu); buf[2] = (uint32_t)(addr >> 32);
        buf[3] = 3; buf[4] = 0; buf[5] = 0; buf[6] = 0x04;
        uint64_t before = prosper_guest_tsc_ns();
        GpuState st; run_cb(buf, 7, st);
        uint64_t after = prosper_guest_tsc_ns();
        CHECK(label >= before && label <= after,
              "data_sel=3 fence lies on the sceKernelReadTsc timeline (shared guest TSC, not steady_clock)");
    }

    // WRITE_DATA: [0]=hdr [1]=dst [2..3]=addr [4]=num_dwords [5..]=data.
    {
        uint32_t target[3] = {0, 0, 0};
        uint32_t buf[8];
        uint64_t addr = (uint64_t)(uintptr_t)target;
        buf[0] = PM4(8, IT_NOP, R_WRITE_DATA);
        buf[1] = 0;                                   // dst
        buf[2] = (uint32_t)(addr & 0xffffffffu); buf[3] = (uint32_t)(addr >> 32);
        buf[4] = 3;                                   // num_dwords
        buf[5] = 0x11111111u; buf[6] = 0x22222222u; buf[7] = 0x33333333u;
        GpuState st; run_cb(buf, 8, st);
        CHECK(target[0] == 0x11111111u && target[1] == 0x22222222u && target[2] == 0x33333333u,
              "WRITE_DATA copied all 3 inline dwords to the destination");
    }

    // A WRITE_DATA claiming more dwords than the packet holds must never read past the packet or
    // manufacture a shorter valid write. Keep the bounded available count for diagnostics, reject
    // the whole malformed effect, and say why.
    {
        uint32_t target[4] = {0, 0, 0, 0};
        uint32_t buf[7];
        uint64_t addr = (uint64_t)(uintptr_t)target;
        buf[0] = PM4(7, IT_NOP, R_WRITE_DATA);
        buf[1] = 0; buf[2] = (uint32_t)(addr & 0xffffffffu); buf[3] = (uint32_t)(addr >> 32);
        buf[4] = 99;                                  // lies: claims 99 dwords, only 2 present (buf[5],buf[6])
        buf[5] = 0xDEADu; buf[6] = 0xBEEFu;
        GpuState st;
        const std::string diagnostic = capture_stderr([&] { run_cb(buf, 7, st); });
        CHECK(target[0] == 0 && target[1] == 0 && target[2] == 0 && target[3] == 0 &&
                  diagnostic.find("WRITE_DATA payload incomplete") != std::string::npos &&
                  diagnostic.find("declared=99 available=2") != std::string::npos,
              "WRITE_DATA rejects and reports a truncated payload without landing its prefix");
    }

    // Address-carrying EVENT_WRITE (#132): the widened packet ([0]=hdr [1]=event_type [2..3]=addr)
    // writes a monotonic completion value to its address so a guest waiting on that label unblocks
    // (the old 2-dword packet discarded the address -> the CommandProcessor no-op'd -> wait forever).
    {
        uint64_t label = 0;
        uint32_t buf[4];
        uint64_t addr = (uint64_t)(uintptr_t)&label;
        buf[0] = PM4(4, IT_EVENT_WRITE, 0);
        buf[1] = 0x14;                                // some event_type
        buf[2] = (uint32_t)(addr & 0xffffffffu); buf[3] = (uint32_t)(addr >> 32);
        GpuState st; run_cb(buf, 4, st);
        CHECK(label != 0, "address-carrying EVENT_WRITE wrote a completion value to the label (was dropped)");
    }
    // An address-LESS EVENT_WRITE (event_addr == 0, a pipeline-sync event) must remain a no-op.
    {
        uint32_t buf[4];
        buf[0] = PM4(4, IT_EVENT_WRITE, 0);
        buf[1] = 0x16; buf[2] = 0; buf[3] = 0;        // no address
        GpuState st;
        size_t n = run_cb(buf, 4, st);    // must not fault / write anywhere
        CHECK(n == 1, "address-less EVENT_WRITE decodes and is a harmless no-op");
    }

    // #189: an address-backed DMA_DATA packet copies the exact requested byte span at submit.
    // Use deliberately unaligned byte ranges so this covers the API's byte-count contract rather
    // than accidentally depending on dword-sized data.
    {
        alignas(8) uint8_t source[24] = {};
        alignas(8) uint8_t target[24];
        for (uint32_t i = 0; i < sizeof(source); ++i) source[i] = (uint8_t)(0x30u + i);
        memset(target, 0xCC, sizeof(target));
        const uint64_t src = (uint64_t)(uintptr_t)(source + 1);
        const uint64_t dst = (uint64_t)(uintptr_t)(target + 3);
        uint32_t dma[7] = {};
        dma[0] = PM4(7, IT_NOP, R_DMA_DATA);
        dma[1] = (uint32_t)dst; dma[2] = (uint32_t)(dst >> 32);
        dma[3] = (uint32_t)src; dma[4] = (uint32_t)(src >> 32);
        dma[5] = 17;
        dma[6] = 0; // selectors are retained for diagnostics; both endpoints are mapped memory

        uint64_t observed_addr = 0, observed_size = 0;
        set_guest_gpu_write_observer([&](uint64_t addr, uint64_t size, const char*) {
            observed_addr = addr; observed_size = size;
        });
        GpuState st; run_cb(dma, 7, st);
        set_guest_gpu_write_observer({});

        CHECK(st.dma_copies.size() == 1 && st.dma_copies[0].command_order > 0,
              "address-backed DMA_DATA is retained as an ordered submit operation");
        CHECK(memcmp(target + 3, source + 1, 17) == 0,
              "DMA_DATA copied the exact address-backed byte span");
        CHECK(target[2] == 0xCC && target[20] == 0xCC,
              "DMA_DATA did not write before or after the requested byte span");
        CHECK(observed_addr == dst && observed_size == 17,
              "DMA_DATA notified renderer caches about the guest-memory write");
    }

    // #1742: a DMA_DATA whose destination selector is GDS names an OFFSET into the 64 KiB Global
    // Data Share, not a guest address. Such a destination is legitimately below the 0x10000 floor
    // that rejects malformed guest pointers, so every one of these writes used to be discarded as
    // "invalid/unmapped form" — silently, since the report is capped at 24 lines per run. Astro Bot
    // resets its GDS append counters this way, and the drop is a real loss of guest state.
    {
        uint8_t* gds = compute_gds_backing();
        const uint32_t offset = 0xc68;   // an offset this title actually uses
        memset(gds + offset, 0xAB, 8);
        uint32_t dma[7] = {};
        dma[0] = PM4(7, IT_NOP, R_DMA_DATA);
        dma[1] = offset; dma[2] = 0;     // destination is a GDS offset, well below 0x10000
        dma[3] = 0;      dma[4] = 0;     // 32-bit immediate source: zero the counter
        dma[5] = 4;
        dma[6] = 1;                      // dst_sel (low byte) == 1 == GDS
        GpuState st; run_cb(dma, 7, st);
        uint32_t written = 0xFFFFFFFFu;
        memcpy(&written, gds + offset, sizeof written);
        CHECK(written == 0, "DMA_DATA with a GDS destination selector zeroes the GDS counter");
        CHECK(gds[offset + 4] == 0xAB, "GDS fill wrote exactly the requested byte span");
    }

    // #1732: Astro Bot's world-map loader emits the address-backed sibling with the exact contract
    // dstSel=GDS, srcSel=memory, sourceKind=address. Preserve it in the ordered timeline and copy
    // mapped source bytes into the private GDS share without publishing a fictitious guest write to
    // address 0x24. Each assertion has a distinct mutation target: form selection, payload, bounds,
    // and destination-domain notification.
    {
        uint8_t* gds = compute_gds_backing();
        const uint32_t offset = 0x24;
        alignas(4) uint32_t source[2] = {0xA1B2C3D4u, 0x55667788u};
        memset(gds + offset, 0xCC, 12);
        const uint64_t src = reinterpret_cast<uint64_t>(source);
        uint32_t dma[7] = {};
        dma[0] = PM4(7, IT_NOP, R_DMA_DATA);
        dma[1] = offset; dma[2] = 0;
        dma[3] = static_cast<uint32_t>(src); dma[4] = static_cast<uint32_t>(src >> 32);
        dma[5] = sizeof(source);
        dma[6] = 1u | (3u << 8) | kDmaDataAddressSource;
        bool notified = false;
        set_guest_gpu_write_observer([&](uint64_t, uint64_t, const char*) { notified = true; });
        GpuState st; run_cb(dma, 7, st);
        set_guest_gpu_write_observer({});
        CHECK(st.dma_copies.size() == 1 && st.dma_copies[0].dst == offset &&
                  st.dma_copies[0].src == src && st.dma_copies[0].sels == dma[6],
              "memory-to-GDS DMA is retained with its exact address and selector contract");
        CHECK(memcmp(gds + offset, source, sizeof(source)) == 0 &&
                  gds[offset + sizeof(source)] == 0xCC,
              "memory-to-GDS DMA copies the exact mapped source span in order");
        CHECK(!notified,
              "memory-to-GDS DMA does not publish its GDS offset as a guest-memory write");
    }

    // The exact source selector is part of the supported direction. A valid host address paired
    // with any other source domain must not be enough to opt an unknown form into GDS execution.
    {
        uint8_t* gds = compute_gds_backing();
        const uint32_t offset = 0x34;
        uint32_t source = 0x10203040u;
        memset(gds + offset, 0x5A, 4);
        const uint64_t src = reinterpret_cast<uint64_t>(&source);
        uint32_t dma[7] = {PM4(7, IT_NOP, R_DMA_DATA), offset, 0,
                           static_cast<uint32_t>(src), static_cast<uint32_t>(src >> 32), 4,
                           1u | (2u << 8) | kDmaDataAddressSource};
        GpuState st; run_cb(dma, 7, st);
        CHECK(gds[offset] == 0x5A,
              "memory-to-GDS DMA rejects an unrecognised source selector");
    }

    // sourceKind is authoritative: an unmapped address must remain an address and fail closed, not
    // become a repeated immediate merely because its numeric value fits in 32 bits.
    {
        uint8_t* gds = compute_gds_backing();
        const uint32_t offset = 0x38;
        memset(gds + offset, 0x6B, 4);
        uint32_t dma[7] = {PM4(7, IT_NOP, R_DMA_DATA), offset, 0, 0x4000u, 0, 4,
                           1u | (3u << 8) | kDmaDataAddressSource};
        GpuState st; run_cb(dma, 7, st);
        CHECK(st.dma_copies.size() == 1 && gds[offset] == 0x6B,
              "memory-to-GDS DMA retains and rejects an unmapped asserted address source");
    }

    // GDS copy validation is exact, not a clamping path: reject a span crossing the 64 KiB share,
    // a non-dword byte count, and a misaligned offset without changing any in-range sentinel.
    {
        uint8_t* gds = compute_gds_backing();
        uint32_t source[2] = {0xDEADBEEFu, 0xCAFEBABEu};
        const uint64_t src = reinterpret_cast<uint64_t>(source);
        auto run_invalid_gds_copy = [&](uint32_t offset, uint32_t bytes, uint8_t sentinel) {
            memset(gds + offset, sentinel, std::min<size_t>(4, compute_gds_size() - offset));
            uint32_t dma[7] = {PM4(7, IT_NOP, R_DMA_DATA), offset, 0,
                               static_cast<uint32_t>(src), static_cast<uint32_t>(src >> 32), bytes,
                               1u | (3u << 8) | kDmaDataAddressSource};
            GpuState st; run_cb(dma, 7, st);
            return gds[offset] == sentinel;
        };
        CHECK(run_invalid_gds_copy(static_cast<uint32_t>(compute_gds_size()) - 4, 8, 0x71),
              "memory-to-GDS DMA rejects an out-of-range destination span");
        CHECK(run_invalid_gds_copy(0x44, 6, 0x72),
              "memory-to-GDS DMA rejects a non-dword byte count");
        CHECK(run_invalid_gds_copy(0x4A, 4, 0x73),
              "memory-to-GDS DMA rejects a misaligned destination offset");
    }

    // Exact live defect shape from #1927: the GDS copy is unrelated to this guest label, then an
    // owned WRITE_DATA/release pair satisfies the eager wait. GDS+0x24 used to be classified as an
    // unknown guest address and therefore poisoned every such wait. The diagnostic is an independent
    // positive witness that the new execution arm actually ran, rather than merely skipping overlap.
    {
        uint8_t* gds = compute_gds_backing();
        const uint32_t offset = 0x24;
        uint32_t source = 0x89ABCDEFu;
        uint64_t label = 0;
        const uint64_t src = reinterpret_cast<uint64_t>(&source);
        const uint64_t label_addr = reinterpret_cast<uint64_t>(&label);
        std::vector<uint32_t> stream;
        stream.reserve(28);
        stream.insert(stream.end(), {PM4(7, IT_NOP, R_DMA_DATA), offset, 0,
                                     static_cast<uint32_t>(src), static_cast<uint32_t>(src >> 32),
                                     4, 1u | (3u << 8) | kDmaDataAddressSource});
        stream.insert(stream.end(), {PM4(6, IT_NOP, R_WRITE_DATA), 0,
                                     static_cast<uint32_t>(label_addr),
                                     static_cast<uint32_t>(label_addr >> 32), 1, 0});
        stream.insert(stream.end(), {PM4(7, IT_NOP, R_RELEASE_MEM),
                                     static_cast<uint32_t>(label_addr),
                                     static_cast<uint32_t>(label_addr >> 32), 1, 1, 0, 0});
        stream.insert(stream.end(), {PM4(8, IT_NOP, R_WAIT_MEM_64),
                                     static_cast<uint32_t>(label_addr),
                                     static_cast<uint32_t>(label_addr >> 32),
                                     0xffffffffu, 0, 1, 0, 3});
#ifdef _WIN32
        _putenv_s("PROSPER_GDSLOG", "1");
#else
        setenv("PROSPER_GDSLOG", "1", 1);
#endif
        GpuState st;
        const std::string diagnostic = capture_stderr(
            [&] { run_cb(stream.data(), stream.size(), st); });
#ifdef _WIN32
        _putenv_s("PROSPER_GDSLOG", "");
#else
        unsetenv("PROSPER_GDSLOG");
#endif
        uint32_t copied = 0;
        memcpy(&copied, gds + offset, sizeof(copied));
        CHECK(!st.dma_execution_rejected && st.dma_copies.size() == 1 &&
                  st.ordered_memory_effects.size() == 2,
              "GDS destination does not poison an unrelated retained label wait");
        CHECK(st.dma_copies[0].command_order <
                      st.ordered_memory_effects[0].cmd.stream_order &&
                  st.ordered_memory_effects[0].cmd.stream_order <
                      st.ordered_memory_effects[1].cmd.stream_order &&
                  copied == source && label == 1,
              "memory-to-GDS, WRITE_DATA, and release execute in retained stream order");
        CHECK(diagnostic.find("DmaData memory-to-GDS #1") != std::string::npos &&
                  diagnostic.find("[gds+0x24]") != std::string::npos &&
                  diagnostic.find("sels=0x10301") != std::string::npos,
              "memory-to-GDS reporter proves the exact execution arm moved");
    }

    // ...and the guard that made it fail-closed still rejects a genuinely malformed guest pointer:
    // a sub-0x10000 destination WITHOUT the GDS selector must remain unwritten, or the fix above
    // would have turned every malformed packet into a wild write at a low address. Assert on GDS
    // CONTENT, not on survival: if the selector test were dropped and the range check alone routed
    // the packet, it would land in GDS and a non-crash assertion would still pass.
    {
        uint8_t* gds = compute_gds_backing();
        gds[0xc68] = 0x77;
        uint32_t dma[7] = {};
        dma[0] = PM4(7, IT_NOP, R_DMA_DATA);
        dma[1] = 0xc68; dma[2] = 0;
        dma[3] = 0;     dma[4] = 0;
        dma[5] = 4;
        dma[6] = 3;                      // dst_sel == 3 == memory: 0xc68 is not a valid address
        GpuState st; run_cb(dma, 7, st);
        CHECK(gds[0xc68] == 0x77,
              "a low destination without the GDS selector is not routed into GDS");
    }

    // An append counter goes back to memory: the source is a GDS offset, never a value or an address.
    {
        uint8_t* gds = compute_gds_backing();
        const uint32_t counter = 0x00012345u;
        std::memcpy(gds + 0xc68, &counter, sizeof counter);
        alignas(8) uint32_t target[2] = {0xDEADBEEFu, 0xDEADBEEFu};
        const auto copy = [&](uint32_t offset) {
            const uint64_t dst = (uint64_t)(uintptr_t)&target[0];
            uint32_t dma[7] = {};
            dma[0] = PM4(7, IT_NOP, R_DMA_DATA);
            dma[1] = (uint32_t)dst;
            dma[2] = (uint32_t)(dst >> 32);
            dma[3] = offset;
            dma[5] = 4;
            dma[6] = 3u | (1u << 8) | kDmaDataAddressSource;
            GpuState st;
            run_cb(dma, 7, st);
            CHECK(st.dma_copies.size() == 1, "a GDS source is kept in order with the draws");
            for (const auto& c : st.dma_copies) execute_ordered_dma_copy(c, nullptr);
        };
        copy(0xc68);
        CHECK(target[0] == counter && target[1] == 0xDEADBEEFu,
              "a GDS source copies the counter's value to memory");
        copy(uint32_t(compute_gds_size()) - 2u);
        CHECK(target[0] == counter, "a GDS source that leaves the share copies nothing");
    }

    // Destination select 2 is "nowhere": a prefetch. The bytes named as destination stay as they are.
    {
        alignas(8) uint32_t target[2] = {0xDEADBEEFu, 0xDEADBEEFu};
        const uint64_t dst = (uint64_t)(uintptr_t)&target[0];
        uint32_t dma[7] = {};
        dma[0] = PM4(7, IT_NOP, R_DMA_DATA);
        dma[1] = (uint32_t)dst; dma[2] = (uint32_t)(dst >> 32);
        dma[5] = 4;
        dma[6] = 2u | (2u << 8);
        GpuState st; run_cb(dma, 7, st);
        CHECK(target[0] == 0xDEADBEEFu && st.dma_copies.empty(),
              "a DMA to nowhere changes no memory");
    }

    // The alignment guards were both deletable with every case green. The byte-count one matters:
    // without it a 6-byte fill writes 4 and silently drops a 2-byte tail — the same truncation this
    // change argues against elsewhere. A partial span must be REJECTED, not written short.
    {
        uint8_t* gds = compute_gds_backing();
        const uint32_t offset = 0x80;
        memset(gds + offset, 0x22, 8);
        uint32_t dma[7] = {};
        dma[0] = PM4(7, IT_NOP, R_DMA_DATA);
        dma[1] = offset; dma[2] = 0;
        dma[3] = 0;      dma[4] = 0;
        dma[5] = 6;                      // not a whole number of dwords
        dma[6] = 1;
        GpuState st; run_cb(dma, 7, st);
        CHECK(gds[offset] == 0x22 && gds[offset + 4] == 0x22,
              "a GDS fill whose byte count is not dword-aligned is rejected, not truncated");
    }

    // A misaligned GDS offset is equally a decode error: the share is addressed in dwords.
    {
        uint8_t* gds = compute_gds_backing();
        const uint32_t offset = 0x92;    // not dword-aligned
        memset(gds + offset, 0x33, 4);
        uint32_t dma[7] = {};
        dma[0] = PM4(7, IT_NOP, R_DMA_DATA);
        dma[1] = offset; dma[2] = 0;
        dma[3] = 0;      dma[4] = 0;
        dma[5] = 4;
        dma[6] = 1;
        GpuState st; run_cb(dma, 7, st);
        CHECK(gds[offset] == 0x33, "a misaligned GDS offset is rejected");
    }

    // The replication loop is only ever exercised at 4 bytes by the title, so cover a multi-dword
    // non-zero fill here: every dword must carry the value and the span must stop exactly.
    {
        uint8_t* gds = compute_gds_backing();
        const uint32_t offset = 0x40;
        memset(gds + offset, 0x11, 20);
        uint32_t dma[7] = {};
        dma[0] = PM4(7, IT_NOP, R_DMA_DATA);
        dma[1] = offset; dma[2] = 0;
        dma[3] = 0xA5A5A5A5u; dma[4] = 0;
        dma[5] = 12;
        dma[6] = 1;
        GpuState st; run_cb(dma, 7, st);
        uint32_t words[3] = {};
        memcpy(words, gds + offset, sizeof words);
        CHECK(words[0] == 0xA5A5A5A5u && words[1] == 0xA5A5A5A5u && words[2] == 0xA5A5A5A5u,
              "a multi-dword non-zero GDS fill replicates the value across the span");
        CHECK(gds[offset + 12] == 0x11, "a multi-dword GDS fill stops exactly at its span");
    }

    // A GDS offset that would run past the 64 KiB share must be rejected rather than clamped —
    // an out-of-range offset is a decode error, and writing a truncated span would corrupt state
    // the shaders read.
    {
        uint8_t* gds = compute_gds_backing();
        const uint32_t offset = (uint32_t)compute_gds_size() - 4;
        memset(gds + offset, 0x5A, 4);
        uint32_t dma[7] = {};
        dma[0] = PM4(7, IT_NOP, R_DMA_DATA);
        dma[1] = offset; dma[2] = 0;
        dma[3] = 0;      dma[4] = 0;
        dma[5] = 16;                     // 16 bytes from 4 bytes before the end: out of range
        dma[6] = 1;
        GpuState st; run_cb(dma, 7, st);
        CHECK(gds[offset] == 0x5A, "an out-of-range GDS span is rejected, not clamped");
    }

    // A queued upload before an address copy is the copy's ordered prefix. The first retained copy
    // must drain it before execution; otherwise a compute-only/non-render submit can copy stale bytes.
    {
        uint32_t source = 0;
        uint32_t target = 0;
        const uint64_t src = (uint64_t)(uintptr_t)&source;
        const uint64_t dst = (uint64_t)(uintptr_t)&target;
        uint32_t stream[13] = {};
        stream[0] = PM4(6, IT_NOP, R_WRITE_DATA);
        stream[1] = 0;
        stream[2] = (uint32_t)src; stream[3] = (uint32_t)(src >> 32);
        stream[4] = 1; stream[5] = 0x13579BDFu;
        stream[6] = PM4(7, IT_NOP, R_DMA_DATA);
        stream[7] = (uint32_t)dst; stream[8] = (uint32_t)(dst >> 32);
        stream[9] = (uint32_t)src; stream[10] = (uint32_t)(src >> 32);
        stream[11] = sizeof(source); stream[12] = 0;
        bool source_invalidated = false;
        set_guest_gpu_write_observer([&](uint64_t addr, uint64_t, const char*) {
            if (addr == src) source_invalidated = true;
        });
        set_live_target_byte_range_reader(
            [&](uint64_t addr, uint32_t bytes, std::vector<uint8_t>& output) {
                if (addr != src || bytes != sizeof(source))
                    return LiveTargetByteReadResult::NotFound;
                if (source_invalidated) return LiveTargetByteReadResult::NotFound;
                const uint32_t stale = 0xAAAAAAAAu;
                const auto* begin = reinterpret_cast<const uint8_t*>(&stale);
                output.assign(begin, begin + sizeof(stale));
                return LiveTargetByteReadResult::Success;
            });
        GpuState st; run_cb(stream, 13, st);
        set_live_target_byte_range_reader({});
        set_guest_gpu_write_observer({});
        CHECK(source_invalidated && source == 0x13579BDFu && target == source,
              "WRITE_DATA prefix invalidates a renderer-owned source before later address DMA");
    }

    // Guest-memory consumers that are folded eagerly cannot observe a preceding retained DMA.
    // Preserve the DMA in diagnostics, but reject the entire submit instead of snapshotting stale
    // indirect registers and then executing a misleading partial timeline.
    {
        ShaderReg source_reg{0x44, 0xA1B2C3D4u};
        ShaderReg target_reg{0x44, 0x11111111u};
        const uint64_t src = (uint64_t)(uintptr_t)&source_reg;
        const uint64_t dst = (uint64_t)(uintptr_t)&target_reg;
        uint32_t stream[11] = {};
        stream[0] = PM4(7, IT_NOP, R_DMA_DATA);
        stream[1] = (uint32_t)dst; stream[2] = (uint32_t)(dst >> 32);
        stream[3] = (uint32_t)src; stream[4] = (uint32_t)(src >> 32);
        stream[5] = sizeof(source_reg); stream[6] = 0;
        stream[7] = PM4(4, IT_NOP, R_SH_REGS_INDIRECT);
        stream[8] = 1; stream[9] = (uint32_t)dst; stream[10] = (uint32_t)(dst >> 32);
        GpuState st; run_cb(stream, 11, st);
        CHECK(st.dma_copies.empty() && !st.dma_execution_rejected,
              "DMA before indirect registers applies the copy and proceeds (#2975)");
        CHECK(target_reg.value == 0xA1B2C3D4u && st.sh.find(0x44) != st.sh.end() &&
                  st.sh[0x44] == 0xA1B2C3D4u,
              "applied DMA lands the copy and the register fold reads the copied bytes");
    }

    // VA-disjoint ranges outside the authoritative guest mapping table are not evidence of physical
    // disjointness. Keep unknown topology fail-closed rather than assuming ordinary host layout.
    {
        struct {
            ShaderReg target{0x47, 0x11111111u};
            uint8_t separation[64]{};
            ShaderReg independent{0x48, 0x22222222u};
        } untracked;
        ShaderReg source{0x47, 0xAABBCCDDu};
        const uint64_t src = (uint64_t)(uintptr_t)&source;
        const uint64_t dst = (uint64_t)(uintptr_t)&untracked.target;
        const uint64_t regs = (uint64_t)(uintptr_t)&untracked.independent;
        uint32_t stream[11] = {};
        stream[0] = PM4(7, IT_NOP, R_DMA_DATA);
        stream[1] = (uint32_t)dst; stream[2] = (uint32_t)(dst >> 32);
        stream[3] = (uint32_t)src; stream[4] = (uint32_t)(src >> 32);
        stream[5] = sizeof(source); stream[6] = 0;
        stream[7] = PM4(4, IT_NOP, R_SH_REGS_INDIRECT);
        stream[8] = 1; stream[9] = (uint32_t)regs; stream[10] = (uint32_t)(regs >> 32);
        GpuState st; run_cb(stream, 11, st);
        CHECK(!st.dma_execution_rejected && untracked.target.value == 0xAABBCCDDu &&
                  st.sh.find(untracked.independent.offset) != st.sh.end() &&
                  st.sh[untracked.independent.offset] == 0x22222222u,
              "VA-disjoint untracked topology: DMA applies and the register fold reads it");
    }

    // Tactics Ogre uploads movie rows and later reads unrelated command arrays/fence labels in the
    // same submit. The distinction must use physical topology, not VA intervals: two separate guest
    // direct-memory views can alias the same physical pages. Build both views through the real HLE
    // and prove disjoint physical offsets execute while equal-physical aliases remain fail-closed.
    {
        prosper::register_builtin_hle();
        auto alloc = prosper::Hle::lookup(prosper::nid_hash("sceKernelAllocateDirectMemory"));
        auto map = prosper::Hle::lookup(prosper::nid_hash("sceKernelMapDirectMemory"));
        auto protect = prosper::Hle::lookup(prosper::nid_hash("sceKernelMprotect"));
        auto unmap = prosper::Hle::lookup(prosper::nid_hash("sceKernelMunmap"));
        auto release = prosper::Hle::lookup(prosper::nid_hash("sceKernelReleaseDirectMemory"));
        constexpr uint64_t direct_len = 0x10000;
        // The advertised budget, NOT a hand-copy of `kDmemBase + kDmemTotal`. Only the size is a
        // guest-visible fact; where the pool sits inside it is prosper's business and has moved
        // (#2934). dmem_take clamps the window anyway, so this was harmless -- it is corrected
        // because it is the same base-coupling class the fix exists to remove.
        constexpr uint64_t direct_end = 16ull * 1024 * 1024 * 1024;
        uint64_t physical = 0, first_view = 0, second_view = 0;
        const bool mapped = alloc && map && unmap && release &&
            alloc(0, direct_end, direct_len, direct_len, 0,
                  (uint64_t)(uintptr_t)&physical) == 0 &&
            map((uint64_t)(uintptr_t)&first_view, direct_len, 0x2, 0,
                physical, direct_len) == 0 && first_view &&
            map((uint64_t)(uintptr_t)&second_view, direct_len, 0x2, 0,
                physical, direct_len) == 0 && second_view && second_view != first_view;
        CHECK(mapped, "mapped two virtual views of one direct-memory range for DMA alias guards");
        if (mapped) {
            uint64_t source = 0xA1B2C3D4E5F60718ull;
            auto* target = (uint64_t*)(uintptr_t)(first_view + 0x100);
            auto* independent_reg = (ShaderReg*)(uintptr_t)(second_view + 0x4000);
            *target = 0;
            *independent_reg = {0x45, 0x55667788u};
            const uint64_t src = (uint64_t)(uintptr_t)&source;
            const uint64_t dst = (uint64_t)(uintptr_t)target;
            const uint64_t regs = (uint64_t)(uintptr_t)independent_reg;
            uint32_t stream[11] = {};
            stream[0] = PM4(7, IT_NOP, R_DMA_DATA);
            stream[1] = (uint32_t)dst; stream[2] = (uint32_t)(dst >> 32);
            stream[3] = (uint32_t)src; stream[4] = (uint32_t)(src >> 32);
            stream[5] = sizeof(source); stream[6] = 0;
            stream[7] = PM4(4, IT_NOP, R_SH_REGS_INDIRECT);
            stream[8] = 1; stream[9] = (uint32_t)regs; stream[10] = (uint32_t)(regs >> 32);
            GpuState disjoint_regs; run_cb(stream, 11, disjoint_regs);
            CHECK(!disjoint_regs.dma_execution_rejected && *target == source &&
                      disjoint_regs.sh.count(independent_reg->offset) &&
                      disjoint_regs.sh[independent_reg->offset] == independent_reg->value,
                  "physically disjoint indirect registers allow the retained DMA submit");

            ShaderReg copied_reg{0x46, 0x99AABBCCu};
            auto* alias_reg = (ShaderReg*)(uintptr_t)(second_view + 0x100);
            *target = 0x1111111100000046ull;
            memset(stream, 0, sizeof stream);
            stream[0] = PM4(7, IT_NOP, R_DMA_DATA);
            stream[1] = (uint32_t)dst; stream[2] = (uint32_t)(dst >> 32);
            const uint64_t copied_src = (uint64_t)(uintptr_t)&copied_reg;
            stream[3] = (uint32_t)copied_src; stream[4] = (uint32_t)(copied_src >> 32);
            stream[5] = sizeof(copied_reg); stream[6] = 0;
            stream[7] = PM4(4, IT_NOP, R_SH_REGS_INDIRECT);
            const uint64_t alias_regs = (uint64_t)(uintptr_t)alias_reg;
            stream[8] = 1; stream[9] = (uint32_t)alias_regs;
            stream[10] = (uint32_t)(alias_regs >> 32);
            GpuState aliased_regs; run_cb(stream, 11, aliased_regs);
            CHECK(!aliased_regs.dma_execution_rejected &&
                      aliased_regs.sh.find(0x46) != aliased_regs.sh.end() &&
                      aliased_regs.sh[0x46] == copied_reg.value,
                  "VA-disjoint same-physical indirect registers: DMA applies, register fold reads it");

            auto emit_wait = [&](uint64_t condition_address, uint64_t destination_address,
                                 uint64_t source_address, uint32_t* wait_stream) {
                memset(wait_stream, 0, 15 * sizeof(uint32_t));
                wait_stream[0] = PM4(7, IT_NOP, R_DMA_DATA);
                wait_stream[1] = (uint32_t)destination_address;
                wait_stream[2] = (uint32_t)(destination_address >> 32);
                wait_stream[3] = (uint32_t)source_address;
                wait_stream[4] = (uint32_t)(source_address >> 32);
                wait_stream[5] = sizeof(uint64_t);
                wait_stream[7] = PM4(8, IT_NOP, R_WAIT_MEM_64);
                wait_stream[8] = (uint32_t)condition_address;
                wait_stream[9] = (uint32_t)(condition_address >> 32);
                wait_stream[10] = 0xffffffffu;
                wait_stream[12] = 1;
                wait_stream[14] = 3;
            };
            uint64_t wait_source = 1;
            auto* wait_target = (uint64_t*)(uintptr_t)(first_view + 0x200);
            auto* disjoint_condition = (uint64_t*)(uintptr_t)(second_view + 0x5000);
            *wait_target = 0; *disjoint_condition = 1;
            uint32_t wait_stream[15];
            emit_wait((uint64_t)(uintptr_t)disjoint_condition,
                      (uint64_t)(uintptr_t)wait_target,
                      (uint64_t)(uintptr_t)&wait_source, wait_stream);
            GpuState disjoint_wait; run_cb(wait_stream, 15, disjoint_wait);
            CHECK(!disjoint_wait.dma_execution_rejected && *wait_target == 1,
                  "physically disjoint satisfied wait allows the retained DMA submit");

            wait_target = (uint64_t*)(uintptr_t)(first_view + 0x300);
            auto* alias_condition = (uint64_t*)(uintptr_t)(second_view + 0x300);
            *wait_target = 0;
            emit_wait((uint64_t)(uintptr_t)alias_condition,
                      (uint64_t)(uintptr_t)wait_target,
                      (uint64_t)(uintptr_t)&wait_source, wait_stream);
            GpuState aliased_wait; run_cb(wait_stream, 15, aliased_wait);
            CHECK(!aliased_wait.dma_execution_rejected && *wait_target == 1,
                  "VA-disjoint same-physical wait: DMA applies and the wait is satisfied");

            // Retained effects after the first address copy are earlier producers too. Prove the
            // original copy is physically disjoint from B, then write B and eagerly read B through
            // indirect registers. Folding the old bytes would execute a stale register snapshot.
            auto* effect_dma_target = (uint64_t*)(uintptr_t)(first_view + 0x800);
            auto* effect_reg = (ShaderReg*)(uintptr_t)(first_view + 0x5000);
            *effect_dma_target = 0;
            *effect_reg = {0x4a, 0x11111111u};
            uint64_t effect_source = 0x8877665544332211ull;
            const uint64_t effect_src = (uint64_t)(uintptr_t)&effect_source;
            const uint64_t effect_dst = (uint64_t)(uintptr_t)effect_dma_target;
            const uint64_t effect_reg_addr = (uint64_t)(uintptr_t)effect_reg;
            uint32_t effect_reg_stream[18] = {};
            effect_reg_stream[0] = PM4(7, IT_NOP, R_DMA_DATA);
            effect_reg_stream[1] = (uint32_t)effect_dst;
            effect_reg_stream[2] = (uint32_t)(effect_dst >> 32);
            effect_reg_stream[3] = (uint32_t)effect_src;
            effect_reg_stream[4] = (uint32_t)(effect_src >> 32);
            effect_reg_stream[5] = sizeof(effect_source);
            effect_reg_stream[7] = PM4(7, IT_NOP, R_WRITE_DATA);
            effect_reg_stream[8] = 0;
            effect_reg_stream[9] = (uint32_t)effect_reg_addr;
            effect_reg_stream[10] = (uint32_t)(effect_reg_addr >> 32);
            effect_reg_stream[11] = 2;
            effect_reg_stream[12] = 0x4b;
            effect_reg_stream[13] = 0xAABBCCDDu;
            effect_reg_stream[14] = PM4(4, IT_NOP, R_SH_REGS_INDIRECT);
            effect_reg_stream[15] = 1;
            effect_reg_stream[16] = (uint32_t)effect_reg_addr;
            effect_reg_stream[17] = (uint32_t)(effect_reg_addr >> 32);
            GpuState effect_regs; run_cb(effect_reg_stream, 18, effect_regs);
            CHECK(effect_regs.dma_execution_rejected && *effect_dma_target == 0 &&
                      effect_reg->offset == 0x4a && effect_reg->value == 0x11111111u &&
                      effect_regs.sh.find(0x4a) == effect_regs.sh.end() &&
                      effect_regs.sh.find(0x4b) == effect_regs.sh.end(),
                  "indirect registers reject an overlapping earlier retained WRITE_DATA effect");

            // Same dependency shape through the other eager reader: an immediate DMA to B follows
            // the disjoint address copy, then WAIT_REG_MEM consumes B. The fill cannot enter the
            // ordered timeline while the wait is evaluated from stale guest memory.
            auto* effect_wait = (uint64_t*)(uintptr_t)(first_view + 0x5100);
            *effect_dma_target = 0;
            *effect_wait = 0;
            const uint64_t effect_wait_addr = (uint64_t)(uintptr_t)effect_wait;
            uint32_t effect_wait_stream[22] = {};
            memcpy(effect_wait_stream, effect_reg_stream, 7 * sizeof(uint32_t));
            effect_wait_stream[7] = PM4(7, IT_NOP, R_DMA_DATA);
            effect_wait_stream[8] = (uint32_t)effect_wait_addr;
            effect_wait_stream[9] = (uint32_t)(effect_wait_addr >> 32);
            effect_wait_stream[10] = 1;
            effect_wait_stream[11] = 0;
            effect_wait_stream[12] = sizeof(uint64_t);
            effect_wait_stream[14] = PM4(8, IT_NOP, R_WAIT_MEM_64);
            effect_wait_stream[15] = (uint32_t)effect_wait_addr;
            effect_wait_stream[16] = (uint32_t)(effect_wait_addr >> 32);
            effect_wait_stream[17] = 0xffffffffu;
            effect_wait_stream[19] = 1;
            effect_wait_stream[21] = 3;
            GpuState effect_wait_state; run_cb(effect_wait_stream, 22, effect_wait_state);
            CHECK(!effect_wait_state.dma_execution_rejected,
                  "WAIT_REG_MEM accepts a satisfying retained immediate DMA overlay");
            CHECK(effect_wait_state.ordered_memory_effects.size() == 1,
                  "the accepted immediate DMA remains ordered after the address copy");
            CHECK(*effect_dma_target == effect_source,
                  "the accepted address copy executes before the wait");
            CHECK(*effect_wait == 0x0000000100000001ull,
                  "the accepted immediate DMA executes before the wait");

            // The same overlay must not turn every retained fill into a satisfied wait. A fill of 1
            // cannot satisfy equality with 2, so the submit remains fail-closed and lands nothing.
            *effect_dma_target = 0;
            *effect_wait = 0;
            effect_wait_stream[19] = 2;
            GpuState unsatisfied_effect_wait; run_cb(effect_wait_stream, 22,
                                                     unsatisfied_effect_wait);
            CHECK(unsatisfied_effect_wait.dma_execution_rejected &&
                      *effect_dma_target == 0 && *effect_wait == 0,
                  "WAIT_REG_MEM rejects an unsatisfied retained immediate DMA overlay");

            auto make_declared_write_wait = [&](uint64_t write_address,
                                                std::initializer_list<uint32_t> words,
                                                uint32_t declared_words,
                                                uint64_t wait_address, uint64_t mask,
                                                uint64_t reference) {
                std::vector<uint32_t> stream(effect_reg_stream, effect_reg_stream + 7);
                stream.push_back(PM4(5 + words.size(), IT_NOP, R_WRITE_DATA));
                stream.push_back(0);
                stream.push_back((uint32_t)write_address);
                stream.push_back((uint32_t)(write_address >> 32));
                stream.push_back(declared_words);
                stream.insert(stream.end(), words.begin(), words.end());
                stream.push_back(PM4(8, IT_NOP, R_WAIT_MEM_64));
                stream.push_back((uint32_t)wait_address);
                stream.push_back((uint32_t)(wait_address >> 32));
                stream.push_back((uint32_t)mask);
                stream.push_back((uint32_t)(mask >> 32));
                stream.push_back((uint32_t)reference);
                stream.push_back((uint32_t)(reference >> 32));
                stream.push_back(3);
                return stream;
            };
            auto make_write_wait = [&](uint64_t write_address,
                                       std::initializer_list<uint32_t> words,
                                       uint64_t wait_address, uint64_t mask, uint64_t reference) {
                return make_declared_write_wait(
                    write_address, words, (uint32_t)words.size(),
                    wait_address, mask, reference);
            };

            // A retained exact-base WRITE_DATA owns its inline payload after command-buffer decode.
            // Overlay that bounded payload in little-endian dword order before evaluating the eager
            // wait, then execute the original copy and write in their real order.
            *effect_dma_target = 0;
            *effect_wait = 0;
            std::vector<uint32_t> write_wait_stream =
                make_write_wait(effect_wait_addr, {1}, effect_wait_addr, 0xffffffffu, 1);
            GpuState write_wait_state;
            run_cb(write_wait_stream.data(), write_wait_stream.size(), write_wait_state);
            CHECK(!write_wait_state.dma_execution_rejected &&
                      write_wait_state.ordered_memory_effects.size() == 1 &&
                      *effect_dma_target == effect_source && *effect_wait == 1,
                  "WAIT_REG_MEM accepts a satisfying exact owned WRITE_DATA overlay");

            // The producer being deterministic is not enough: its concrete payload still has to
            // satisfy the packet's comparison. An unsatisfied value rejects the whole submit.
            *effect_dma_target = 0;
            *effect_wait = 0;
            write_wait_stream =
                make_write_wait(effect_wait_addr, {0}, effect_wait_addr, 0xffffffffu, 1);
            GpuState unsatisfied_write_wait;
            run_cb(write_wait_stream.data(), write_wait_stream.size(), unsatisfied_write_wait);
            CHECK(unsatisfied_write_wait.dma_execution_rejected &&
                      *effect_dma_target == 0 && *effect_wait == 0,
                  "WAIT_REG_MEM rejects an unsatisfied exact owned WRITE_DATA overlay");

            // The real decoder must preserve that this six-dword packet declares two inline words
            // but carries only one. Clipping to the available word is necessary for memory safety,
            // but must not manufacture a complete one-word producer that satisfies this wait.
            *effect_dma_target = 0;
            *effect_wait = 0;
            write_wait_stream = make_declared_write_wait(
                effect_wait_addr, {1}, 2, effect_wait_addr, 0xffffffffu, 1);
            GpuState truncated_write_wait;
            run_cb(write_wait_stream.data(), write_wait_stream.size(), truncated_write_wait);
            const bool truncated_journal_preserved =
                truncated_write_wait.ordered_memory_effects.size() == 1 &&
                truncated_write_wait.ordered_memory_effects[0].cmd.wd_declared_num == 2 &&
                truncated_write_wait.ordered_memory_effects[0].cmd.wd_num == 1 &&
                !truncated_write_wait.ordered_memory_effects[0].cmd.wd_valid;
            CHECK(truncated_write_wait.dma_execution_rejected && truncated_journal_preserved &&
                      *effect_dma_target == 0 && *effect_wait == 0,
                  "WAIT_REG_MEM rejects a real truncated WRITE_DATA before its satisfying word lands");

            // Exact-base does not mean arbitrary-width. A write extending beyond the scalar qword
            // remains fail-closed, even when its first dword would make the wait look satisfied.
            // Arm GFXLOG only for this run so the reporter assertion is independent of semantics.
            *effect_dma_target = 0;
            *effect_wait = 0;
            write_wait_stream = make_write_wait(
                effect_wait_addr, {1, 0, 0xdeadbeefu}, effect_wait_addr, 0xffffffffu, 1);
#ifdef _WIN32
            _putenv_s("PROSPER_GFXLOG", "1");
#else
            setenv("PROSPER_GFXLOG", "1", 1);
#endif
            GpuState oversized_write_wait;
            const std::string oversized_write_wait_diagnostic = capture_stderr([&] {
                run_cb(write_wait_stream.data(), write_wait_stream.size(), oversized_write_wait);
            });
#ifdef _WIN32
            _putenv_s("PROSPER_GFXLOG", "");
#else
            unsetenv("PROSPER_GFXLOG");
#endif
            CHECK(oversized_write_wait.dma_execution_rejected &&
                      *effect_dma_target == 0 && *effect_wait == 0,
                  "WAIT_REG_MEM rejects WRITE_DATA wider than its waited qword");
            CHECK(oversized_write_wait_diagnostic.find("ordered-wait rejection #1") !=
                          std::string::npos &&
                      oversized_write_wait_diagnostic.find(
                          "reason=write-data-oversized") != std::string::npos &&
                      oversized_write_wait_diagnostic.find(
                          "dma-overlaps=0 effect-overlaps=1") !=
                          std::string::npos &&
                      oversized_write_wait_diagnostic.find(
                          "effect[1] kind=write-data-oversized overlay=ambiguous") !=
                          std::string::npos,
                  "ordered-wait reporter names and counts the oversized WRITE_DATA blocker");

            // A write at +4 overlaps only the high dword and cannot satisfy this low-half wait.
            // Blindly treating it as an exact-base scalar replacement would accept the submit, so
            // rejection proves the offset guard moved.
            *effect_dma_target = 0;
            *effect_wait = 0;
            write_wait_stream = make_write_wait(
                effect_wait_addr + sizeof(uint32_t), {1}, effect_wait_addr,
                0xffffffffu, 1);
            GpuState offset_write_wait;
            run_cb(write_wait_stream.data(), write_wait_stream.size(), offset_write_wait);
            CHECK(offset_write_wait.dma_execution_rejected &&
                      *effect_dma_target == 0 && *effect_wait == 0,
                  "WAIT_REG_MEM rejects a satisfying partial-offset WRITE_DATA overlap");

            // Distinct virtual views can name the same direct-memory qword. Do not infer the
            // WRITE_DATA byte order across that alias: the scalar model is exact-VA only.
            auto* alias_wait = (uint64_t*)(uintptr_t)(first_view + 0x5200);
            const uint64_t alias_write_addr = second_view + 0x5200;
            *effect_dma_target = 0;
            *alias_wait = 0;
            write_wait_stream = make_write_wait(
                alias_write_addr, {1}, (uint64_t)(uintptr_t)alias_wait, 0xffffffffu, 1);
            GpuState aliased_write_wait;
            run_cb(write_wait_stream.data(), write_wait_stream.size(), aliased_write_wait);
            CHECK(aliased_write_wait.dma_execution_rejected &&
                      *effect_dma_target == 0 && *alias_wait == 0,
                  "WAIT_REG_MEM rejects a physically aliased WRITE_DATA overlap");

            // Tactics Ogre's movie submits add the completion leg between the label init and the
            // wait: copy(A), write(B, 0), release32(B, 1), wait(B == 1). Both fixed values are
            // ordered and deterministic, so evaluate them before the eager
            // wait instead of rejecting the whole decoded-frame upload.
            *effect_dma_target = 0;
            *effect_wait = 0;
            std::vector<uint32_t> release_wait_stream(effect_reg_stream, effect_reg_stream + 7);
            release_wait_stream.push_back(PM4(6, IT_NOP, R_WRITE_DATA));
            release_wait_stream.push_back(0);
            release_wait_stream.push_back((uint32_t)effect_wait_addr);
            release_wait_stream.push_back((uint32_t)(effect_wait_addr >> 32));
            release_wait_stream.push_back(1);
            release_wait_stream.push_back(0);
            release_wait_stream.push_back(PM4(7, IT_NOP, R_RELEASE_MEM));
            release_wait_stream.push_back((uint32_t)effect_wait_addr);
            release_wait_stream.push_back((uint32_t)(effect_wait_addr >> 32));
            release_wait_stream.push_back(1);
            release_wait_stream.push_back(1);
            release_wait_stream.push_back(0);
            release_wait_stream.push_back(0);
            release_wait_stream.push_back(PM4(8, IT_NOP, R_WAIT_MEM_64));
            release_wait_stream.push_back((uint32_t)effect_wait_addr);
            release_wait_stream.push_back((uint32_t)(effect_wait_addr >> 32));
            release_wait_stream.push_back(0xffffffffu);
            release_wait_stream.push_back(0);
            release_wait_stream.push_back(1);
            release_wait_stream.push_back(0);
            release_wait_stream.push_back(3);
#ifdef _WIN32
            _putenv_s("PROSPER_GFXLOG", "1");
#else
            setenv("PROSPER_GFXLOG", "1", 1);
#endif
            GpuState release_wait_state;
            const std::string release_wait_diagnostic = capture_stderr([&] {
                run_cb(release_wait_stream.data(), release_wait_stream.size(), release_wait_state);
            });
#ifdef _WIN32
            _putenv_s("PROSPER_GFXLOG", "");
#else
            unsetenv("PROSPER_GFXLOG");
#endif
            CHECK(!release_wait_state.dma_execution_rejected &&
                      release_wait_state.ordered_memory_effects.size() == 2,
                  "WAIT_REG_MEM accepts the retained WRITE_DATA-release label protocol");
            CHECK(*effect_dma_target == effect_source && *effect_wait == 1,
                  "the accepted copy, WRITE_DATA, and release execute in command order");
            CHECK(release_wait_diagnostic.find("ordered-wait acceptance #1") !=
                          std::string::npos &&
                      release_wait_diagnostic.find("final=fixed-release32") !=
                          std::string::npos &&
                      release_wait_diagnostic.find(
                          "write-data-overlays=1 effect-count=2") != std::string::npos,
                  "ordered-wait acceptance reporter proves the WRITE_DATA overlay ran");

            // Both guest views are writable here, but their VA-disjoint spans overlap in the same
            // physical direct backing. Exercise both destructive physical directions; a plain VA
            // memmove can coincidentally choose correctly for one virtual-address ordering, so the
            // backing-path success counter independently proves the intended lever moved twice.
            auto* writable_overlap_source = (uint8_t*)(uintptr_t)(first_view + 0x1000);
            auto* writable_overlap_alias = (uint8_t*)(uintptr_t)(second_view + 0x1000);
            constexpr size_t writable_overlap_bytes = 0x8000;
            std::vector<uint8_t> writable_expected(writable_overlap_bytes + 4);
            auto run_writable_overlap = [&](size_t source_offset, size_t destination_offset,
                                            bool include_trap_marker) {
                for (size_t i = 0; i < writable_expected.size(); ++i)
                    writable_overlap_source[i] = writable_expected[i] =
                        (uint8_t)(i * 37u + 11u);
                if (include_trap_marker) {
                    constexpr uint32_t trap_marker = 0x5a5a0001u;
                    constexpr size_t trap_offset = 4092;
                    memcpy(writable_overlap_source + source_offset + trap_offset, &trap_marker,
                           sizeof trap_marker);
                    memcpy(writable_expected.data() + source_offset + trap_offset, &trap_marker,
                           sizeof trap_marker);
                }
                memmove(writable_expected.data() + destination_offset,
                        writable_expected.data() + source_offset, writable_overlap_bytes);
                uint32_t dma[7] = {};
                const uint64_t overlap_src = first_view + 0x1000 + source_offset;
                const uint64_t overlap_dst = second_view + 0x1000 + destination_offset;
                dma[0] = PM4(7, IT_NOP, R_DMA_DATA);
                dma[1] = (uint32_t)overlap_dst;
                dma[2] = (uint32_t)(overlap_dst >> 32);
                dma[3] = (uint32_t)overlap_src;
                dma[4] = (uint32_t)(overlap_src >> 32);
                dma[5] = writable_overlap_bytes;
                GpuState writable_overlap; run_cb(dma, 7, writable_overlap);
                return memcmp(writable_overlap_alias, writable_expected.data(),
                              writable_expected.size()) == 0 &&
                       guest_writable(overlap_dst, writable_overlap_bytes);
            };
            const uint64_t backing_writes_before =
                prosper::guest_memory_gpu_write_successes_for_test();
            const uint64_t overlap_trap_before = prosper_gpu_write_trap_matches();
            const bool destructive_forward = run_writable_overlap(0, 4, true);
            const bool destructive_backward = run_writable_overlap(4, 0, false);
            CHECK(destructive_forward && destructive_backward,
                  "GPU DMA preserves both memmove directions across writable physical aliases");
            CHECK(prosper_gpu_write_trap_matches() == overlap_trap_before + 1,
                  "overlapping DMA reports the bounded pre-copy payload after a successful store");
            CHECK(prosper::guest_memory_gpu_write_successes_for_test() ==
                      backing_writes_before + 2,
                  "writable physical aliases prove both copies used the backing-aware path");

#ifdef __linux__
            // The private writer alias must update both direct VAs while leaving the watched
            // guest page read-only. Replacing its pre-notification with the ordinary physical
            // notifier dirties the watch too, but this protection assertion catches the regression.
            // This test mapped direct memory before installing the fault handler, so publish its
            // already-existing aliases to the watch table after enabling the real on-stack handler.
            prosper::install_trap_handler();
            prosper::host::guest_write_watch_set_fault_onstack(true);
            prosper::host::guest_write_watch_notify_direct_mapping_added(
                first_view, direct_len, physical, 0x3);
            prosper::host::guest_write_watch_notify_direct_mapping_added(
                second_view, direct_len, physical, 0x3);
            const uint64_t alias_copy_dst = second_view + 0x9000;
            auto alias_copy_watch = prosper::host::GuestWriteWatch::create(
                first_view + 0x9000, 0x1000);
            CHECK(static_cast<bool>(alias_copy_watch),
                  "private-alias copy has a complete watched physical alias");
            if (alias_copy_watch) {
                const auto host_page_read_only = [](uint64_t address) {
                    FILE* maps = std::fopen("/proc/self/maps", "r");
                    if (!maps) return false;
                    char line[512], permissions[5] = {};
                    unsigned long long begin = 0, end = 0;
                    bool read_only = false;
                    while (std::fgets(line, sizeof(line), maps)) {
                        if (std::sscanf(line, "%llx-%llx %4s", &begin, &end, permissions) == 3 &&
                            address >= begin && address < end) {
                            read_only = permissions[0] == 'r' && permissions[1] != 'w';
                            break;
                        }
                    }
                    std::fclose(maps);
                    return read_only;
                };
                CHECK(host_page_read_only(first_view + 0x9000) &&
                          host_page_read_only(alias_copy_dst),
                      "the direct aliases start host-read-only under the watch");
                uint8_t alias_copy_payload[64];
                for (size_t i = 0; i < sizeof(alias_copy_payload); ++i)
                    alias_copy_payload[i] = static_cast<uint8_t>(i * 7u + 3u);
                const auto before_alias_copy =
                    prosper::guest_memory_gpu_alias_write_successes_for_test();
                const bool alias_copied = prosper::guest_memory_gpu_write_alias(
                    alias_copy_dst, alias_copy_payload, sizeof(alias_copy_payload),
                    [](void* dst, const void* src, size_t length) {
                        std::memcpy(dst, src, length);
                    });
                CHECK(alias_copied &&
                          prosper::guest_memory_gpu_alias_write_successes_for_test() ==
                              before_alias_copy + 1 &&
                          std::memcmp(reinterpret_cast<const void*>(first_view + 0x9000),
                                      alias_copy_payload, sizeof(alias_copy_payload)) == 0 &&
                          std::memcmp(reinterpret_cast<const void*>(alias_copy_dst),
                                      alias_copy_payload, sizeof(alias_copy_payload)) == 0,
                      "private-alias copy publishes exact bytes to both direct VAs");
                CHECK(alias_copy_watch.query() == prosper::host::GuestWriteWatchQuery::Dirty &&
                          host_page_read_only(first_view + 0x9000) &&
                          host_page_read_only(alias_copy_dst),
                      "device copy marks physical watches dirty without disarming guest pages");
                CHECK(alias_copy_watch.rearm() &&
                          alias_copy_watch.query() ==
                              prosper::host::GuestWriteWatchQuery::Unchanged,
                      "private-alias result can be revalidated without losing protection");
                // A byte-correct snapshot alone cannot catch a rearm landing between the dirty
                // announcement and the private-alias write: that leaves a protected Clean watch
                // over changed physical bytes. The control uses the guest VA, so it proves the
                // timing gap, while the first arm proves the alias path excludes that gap.
                struct RearmRace {
                    uint8_t bytes[64]{};
                    std::atomic<bool> copy_entered{false};
                    std::atomic<bool> rearm_attempted{false};
                    std::atomic<bool> rearm_done{false};
                    std::atomic<bool> done_during_copy{false};
                    bool rearm_ok = false;
                } race;
                std::memcpy(race.bytes, alias_copy_payload, sizeof(race.bytes));
                const auto delayed_copy = [](void* dst, const void* src, size_t length) {
                    auto* state = const_cast<RearmRace*>(static_cast<const RearmRace*>(src));
                    state->copy_entered.store(true, std::memory_order_release);
                    const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::seconds(2);
                    while (!state->rearm_attempted.load(std::memory_order_acquire) &&
                           std::chrono::steady_clock::now() < deadline)
                        std::this_thread::yield();
                    std::this_thread::sleep_for(std::chrono::milliseconds(30));
                    state->done_during_copy.store(
                        state->rearm_done.load(std::memory_order_acquire),
                        std::memory_order_release);
                    std::memcpy(dst, state->bytes, length);
                };
                const auto run_rearm_race = [&](bool locked_copy) {
                    race.copy_entered = false;
                    race.rearm_attempted = false;
                    race.rearm_done = false;
                    race.done_during_copy = false;
                    race.rearm_ok = false;
                    std::thread rearm_worker([&] {
                        const auto deadline = std::chrono::steady_clock::now() +
                            std::chrono::seconds(2);
                        while (!race.copy_entered.load(std::memory_order_acquire) &&
                               std::chrono::steady_clock::now() < deadline)
                            std::this_thread::yield();
                        if (!race.copy_entered.load(std::memory_order_acquire)) return;
                        race.rearm_attempted.store(true, std::memory_order_release);
                        race.rearm_ok = alias_copy_watch.rearm();
                        race.rearm_done.store(true, std::memory_order_release);
                    });
                    bool copied = false;
                    if (locked_copy)
                        copied = prosper::guest_memory_gpu_write_alias(
                            alias_copy_dst, &race, sizeof(race.bytes), delayed_copy);
                    else {
                        prosper::host::guest_write_watch_notify_gpu_write(
                            alias_copy_dst, sizeof(race.bytes));
                        delayed_copy(reinterpret_cast<void*>(alias_copy_dst), &race,
                                     sizeof(race.bytes));
                        copied = true;
                    }
                    rearm_worker.join();
                    return copied && race.rearm_attempted.load(std::memory_order_acquire) &&
                           race.rearm_ok &&
                           std::memcmp(reinterpret_cast<const void*>(alias_copy_dst),
                                       race.bytes, sizeof(race.bytes)) == 0;
                };
                CHECK(run_rearm_race(true) &&
                          !race.done_during_copy.load(std::memory_order_acquire),
                      "private-alias copy excludes a competing watch rearm until bytes land");
                CHECK(run_rearm_race(false) &&
                          race.done_during_copy.load(std::memory_order_acquire),
                      "control: early dirty mark alone lets rearm race the copy");
                CHECK(alias_copy_watch.rearm() && host_page_read_only(alias_copy_dst),
                      "race control restores watched guest protection for subsequent refusals");
                // Five distinct page windows force the four-entry alias cache to evict. Returning
                // to the watched original page then proves the remap still reaches the same backing.
                const auto before_cache_eviction =
                    prosper::guest_memory_gpu_alias_write_successes_for_test();
                bool evicted_copy_exact = true;
                uint8_t eviction_payload[64];
                for (uint64_t page = 1; page <= 5; ++page) {
                    std::memset(eviction_payload, static_cast<int>(page * 17u),
                                sizeof(eviction_payload));
                    const uint64_t offset = page * 0x1000;
                    evicted_copy_exact &= prosper::guest_memory_gpu_write_alias(
                        second_view + offset, eviction_payload, sizeof(eviction_payload),
                        [](void* dst, const void* src, size_t length) {
                            std::memcpy(dst, src, length);
                        });
                    evicted_copy_exact &=
                        std::memcmp(reinterpret_cast<const void*>(first_view + offset),
                                    eviction_payload, sizeof(eviction_payload)) == 0;
                }
                evicted_copy_exact &= alias_copy_watch.query() ==
                    prosper::host::GuestWriteWatchQuery::Unchanged;
                evicted_copy_exact &= prosper::guest_memory_gpu_write_alias(
                    alias_copy_dst, alias_copy_payload, sizeof(alias_copy_payload),
                    [](void* dst, const void* src, size_t length) {
                        std::memcpy(dst, src, length);
                    });
                CHECK(evicted_copy_exact &&
                          prosper::guest_memory_gpu_alias_write_successes_for_test() ==
                              before_cache_eviction + 6 &&
                          std::memcmp(reinterpret_cast<const void*>(first_view + 0x9000),
                                      alias_copy_payload, sizeof(alias_copy_payload)) == 0 &&
                          alias_copy_watch.query() ==
                              prosper::host::GuestWriteWatchQuery::Dirty,
                      "writer-alias eviction and remap preserve exact backing and watch scope");
                const auto before_overlap_refusal =
                    prosper::guest_memory_gpu_alias_write_successes_for_test();
                CHECK(!prosper::guest_memory_gpu_write_alias(
                          alias_copy_dst + 1,
                          reinterpret_cast<const void*>(first_view + 0x9000),
                          sizeof(alias_copy_payload) - 1,
                          [](void* dst, const void* src, size_t length) {
                              std::memcpy(dst, src, length);
                          }) &&
                          prosper::guest_memory_gpu_alias_write_successes_for_test() ==
                              before_overlap_refusal &&
                          host_page_read_only(alias_copy_dst),
                      "overlapping physical source declines before touching watched backing");
                const auto before_partial_copy =
                    prosper::guest_memory_gpu_alias_write_successes_for_test();
                CHECK(!prosper::guest_memory_gpu_write_alias(
                          alias_copy_dst, alias_copy_payload, sizeof(alias_copy_payload),
                          [](void* dst, const void*, size_t) {
                              *static_cast<uint8_t*>(dst) = 0xe7;
                              throw 1;
                          }) &&
                          *reinterpret_cast<const uint8_t*>(first_view + 0x9000) == 0xe7 &&
                          prosper::guest_memory_gpu_alias_write_successes_for_test() ==
                              before_partial_copy &&
                          alias_copy_watch.query() ==
                              prosper::host::GuestWriteWatchQuery::Dirty &&
                          host_page_read_only(alias_copy_dst),
                      "partial alias copy stays dirty and unclaimed for caller fallback");
                CHECK(alias_copy_watch.rearm(),
                      "partial-copy control rearms before the disarming-notifier control");
                prosper::host::guest_write_watch_notify_physical_write(
                    physical + 0x9000, sizeof(alias_copy_payload));
                CHECK(!host_page_read_only(first_view + 0x9000) &&
                          !host_page_read_only(alias_copy_dst),
                      "control: disarming physical notifier visibly differs from alias copy");
                alias_copy_watch.reset();
            }
            prosper::host::guest_write_watch_notify_direct_mapping_removed(
                second_view, direct_len);
            prosper::host::guest_write_watch_notify_direct_mapping_removed(
                first_view, direct_len);
            prosper::host::guest_write_watch_set_fault_onstack(false);
#endif

            // A GPU can write direct memory whose guest VA is CPU-read-only. Preserve that CPU
            // protection and update the shared physical backing instead of weakening mprotect or
            // blindly memmoving through the protected VA. Protect both aliases so this exercises
            // the backing write itself, not an incidental writable alias.
            auto* read_only_target = (uint64_t*)(uintptr_t)(second_view + 0x7000);
            auto* read_only_alias = (uint64_t*)(uintptr_t)(first_view + 0x7000);
            auto* overlap_source = (uint8_t*)(uintptr_t)(first_view + 0x7200);
            auto* overlap_alias = (uint8_t*)(uintptr_t)(second_view + 0x7200);
            auto* boundary_marker = (uint32_t*)(uintptr_t)(first_view + direct_len - 4);
            *read_only_target = 0;
            uint8_t overlap_expected[32] = {};
            for (uint8_t i = 0; i < sizeof overlap_expected; ++i)
                overlap_source[i] = overlap_expected[i] = i;
            memmove(overlap_expected + 4, overlap_expected, 16);
            *boundary_marker = 0x55667788u;
            const bool protected_read_only = protect &&
                protect(first_view, direct_len, 0x1, 0, 0, 0) == 0 &&
                protect(second_view, direct_len, 0x1, 0, 0, 0) == 0;
            CHECK(protected_read_only &&
                      !guest_writable((uint64_t)(uintptr_t)read_only_target,
                                      sizeof(*read_only_target)),
                  "direct-memory DMA destination remains CPU-read-only");
            if (protected_read_only) {
                uint64_t gpu_source = 0x0F1E2D3C4B5A6978ull;
                uint32_t gpu_stream[7] = {};
                gpu_stream[0] = PM4(7, IT_NOP, R_DMA_DATA);
                const uint64_t gpu_dst = (uint64_t)(uintptr_t)read_only_target;
                const uint64_t gpu_src = (uint64_t)(uintptr_t)&gpu_source;
                gpu_stream[1] = (uint32_t)gpu_dst;
                gpu_stream[2] = (uint32_t)(gpu_dst >> 32);
                gpu_stream[3] = (uint32_t)gpu_src;
                gpu_stream[4] = (uint32_t)(gpu_src >> 32);
                gpu_stream[5] = sizeof(gpu_source);
                bool notified = false;
                set_guest_gpu_write_observer(
                    [&](uint64_t address, uint64_t size, const char*) {
                        notified |= address == gpu_dst && size == sizeof(gpu_source);
                    });
                GpuState read_only_dma; run_cb(gpu_stream, 7, read_only_dma);
                set_guest_gpu_write_observer({});
                CHECK(*read_only_target == gpu_source && *read_only_alias == gpu_source &&
                          notified && !guest_writable(gpu_dst, sizeof(gpu_source)),
                      "GPU DMA updates CPU-read-only direct backing and every physical alias");

                // Validation and backing publication are separate operations. Force the latter to
                // fail after the former accepted this exact direct range and prove neither write
                // provenance nor renderer notification claims the payload landed.
                uint64_t failed_gpu_source = 0x012345675a5a0001ull;
                const uint64_t failed_gpu_src = (uint64_t)(uintptr_t)&failed_gpu_source;
                gpu_stream[3] = (uint32_t)failed_gpu_src;
                gpu_stream[4] = (uint32_t)(failed_gpu_src >> 32);
                gpu_stream[5] = sizeof(failed_gpu_source);
                notified = false;
                set_guest_gpu_write_observer(
                    [&](uint64_t, uint64_t, const char*) { notified = true; });
                const uint64_t trap_before_failed_write = prosper_gpu_write_trap_matches();
                prosper_dma_backing_write_fail_once_for_test();
                GpuState failed_backing_dma; run_cb(gpu_stream, 7, failed_backing_dma);
                set_guest_gpu_write_observer({});
                CHECK(*read_only_target == gpu_source && *read_only_alias == gpu_source &&
                          !notified,
                      "a failed direct-backing DMA copy leaves aliases unchanged and unnotified");
                CHECK(prosper_gpu_write_trap_matches() == trap_before_failed_write,
                      "a failed direct-backing DMA copy records no full-write provenance");

                constexpr uint32_t fill_value = 0xA5B6C7D8u;
                gpu_stream[3] = fill_value;
                gpu_stream[4] = 0;
                gpu_stream[5] = 3 * sizeof(uint32_t);
                notified = false;
                set_guest_gpu_write_observer(
                    [&](uint64_t address, uint64_t size, const char*) {
                        notified |= address == gpu_dst && size == 3 * sizeof(uint32_t);
                    });
                GpuState read_only_fill; run_cb(gpu_stream, 7, read_only_fill);
                set_guest_gpu_write_observer({});
                const auto* target_words = reinterpret_cast<const uint32_t*>(read_only_target);
                const auto* alias_words = reinterpret_cast<const uint32_t*>(read_only_alias);
                CHECK(target_words[0] == fill_value && target_words[1] == fill_value &&
                          target_words[2] == fill_value && alias_words[0] == fill_value &&
                          alias_words[1] == fill_value && alias_words[2] == fill_value &&
                          notified && !guest_writable(gpu_dst, 3 * sizeof(uint32_t)),
                      "GPU immediate fill updates CPU-read-only direct backing without relaxing protection");

                // Two virtual aliases can hide physical overlap from std::memmove. Exercise the
                // destructive direction (destination starts after source) and require physical
                // memmove semantics through the protected-backing path.
                const uint64_t overlap_src = first_view + 0x7200;
                const uint64_t overlap_dst = second_view + 0x7204;
                gpu_stream[1] = (uint32_t)overlap_dst;
                gpu_stream[2] = (uint32_t)(overlap_dst >> 32);
                gpu_stream[3] = (uint32_t)overlap_src;
                gpu_stream[4] = (uint32_t)(overlap_src >> 32);
                gpu_stream[5] = 16;
                notified = false;
                set_guest_gpu_write_observer(
                    [&](uint64_t address, uint64_t size, const char*) {
                        notified |= address == overlap_dst && size == 16;
                    });
                GpuState overlapping_dma; run_cb(gpu_stream, 7, overlapping_dma);
                set_guest_gpu_write_observer({});
                CHECK(memcmp(overlap_alias, overlap_expected, sizeof overlap_expected) == 0 &&
                          notified && !guest_writable(overlap_dst, 16),
                      "GPU DMA preserves memmove semantics across physical direct-memory aliases");

                const uint64_t crossing_dst = second_view + direct_len - 4;
                gpu_stream[1] = (uint32_t)crossing_dst;
                gpu_stream[2] = (uint32_t)(crossing_dst >> 32);
                gpu_stream[3] = (uint32_t)gpu_src;
                gpu_stream[4] = (uint32_t)(gpu_src >> 32);
                gpu_stream[5] = sizeof(gpu_source);
                notified = false;
                set_guest_gpu_write_observer(
                    [&](uint64_t, uint64_t, const char*) { notified = true; });
                GpuState crossing_dma; run_cb(gpu_stream, 7, crossing_dma);
                set_guest_gpu_write_observer({});
                CHECK(*boundary_marker == 0x55667788u && !notified,
                      "GPU DMA rejects a destination crossing its direct mapping boundary");
            }
        }
        if (first_view) unmap(first_view, direct_len, 0, 0, 0, 0);
        if (second_view) unmap(second_view, direct_len, 0, 0, 0, 0);
        if (physical) release(physical, direct_len, 0, 0, 0, 0);
    }

    // Conversely, a later immediate DMA fill must not enter the completion FIFO and overtake an
    // earlier retained copy. Keeping the suffix in command_order leaves the destination filled.
    {
        uint32_t source = 0xA5C31E79u;
        uint32_t target = 0xFFFFFFFFu;
        const uint64_t src = (uint64_t)(uintptr_t)&source;
        const uint64_t dst = (uint64_t)(uintptr_t)&target;
        uint32_t stream[14] = {};
        stream[0] = PM4(7, IT_NOP, R_DMA_DATA);
        stream[1] = (uint32_t)dst; stream[2] = (uint32_t)(dst >> 32);
        stream[3] = (uint32_t)src; stream[4] = (uint32_t)(src >> 32);
        stream[5] = sizeof(source); stream[6] = 0;
        stream[7] = PM4(7, IT_NOP, R_DMA_DATA);
        stream[8] = (uint32_t)dst; stream[9] = (uint32_t)(dst >> 32);
        stream[10] = 0; stream[11] = 0;
        stream[12] = sizeof(target); stream[13] = 0;
        GpuState st; run_cb(stream, 14, st);
        CHECK(st.ordered_memory_effects.size() == 1 && target == 0,
              "immediate DMA suffix executes after an earlier address copy without FIFO reversal");
    }

    // A malformed/unmapped address source is not an immediate value merely because the destination
    // is valid. It must fail closed without touching the target or notifying renderer caches.
    {
        uint64_t target = 0x8877665544332211ull;
        const uint64_t dst = (uint64_t)(uintptr_t)&target;
        const uint64_t bad_src = 0x00000DEADBEEF000ull;
        uint32_t dma[7] = {};
        dma[0] = PM4(7, IT_NOP, R_DMA_DATA);
        dma[1] = (uint32_t)dst; dma[2] = (uint32_t)(dst >> 32);
        dma[3] = (uint32_t)bad_src; dma[4] = (uint32_t)(bad_src >> 32);
        dma[5] = 8;
        bool notified = false;
        set_guest_gpu_write_observer([&](uint64_t, uint64_t, const char*) { notified = true; });
        GpuState st; run_cb(dma, 7, st);
        set_guest_gpu_write_observer({});
        CHECK(target == 0x8877665544332211ull,
              "DMA_DATA skips an unmapped address source without modifying the destination");
        CHECK(!notified, "a skipped DMA_DATA copy does not report a guest-memory write");
    }

    // The HLE's sourceKind=2 can assert an address whose numeric value lies inside the 32-bit
    // immediate domain. Preserve that form through decode and reject the unmapped low address;
    // discarding the metadata would fill the destination with 0x4000 instead.
    {
        uint64_t target = 0x1122334455667788ull;
        const uint64_t dst = (uint64_t)(uintptr_t)&target;
        uint32_t dma[7] = {};
        dma[0] = PM4(7, IT_NOP, R_DMA_DATA);
        dma[1] = (uint32_t)dst; dma[2] = (uint32_t)(dst >> 32);
        dma[3] = 0x4000; dma[4] = 0;
        dma[5] = sizeof(target);
        dma[6] = kDmaDataAddressSource;
        bool notified = false;
        set_guest_gpu_write_observer([&](uint64_t, uint64_t, const char*) { notified = true; });
        GpuState st; run_cb(dma, 7, st);
        set_guest_gpu_write_observer({});
        CHECK(st.dma_copies.size() == 1 && target == 0x1122334455667788ull && !notified,
              "asserted low address source fails visibly instead of becoming an immediate fill");
    }

    // A mapped but read-only destination is readable, so source/destination mappedness alone is
    // insufficient. The executor must reject it before memmove instead of taking a host fault.
    {
#ifdef _WIN32
        SYSTEM_INFO sys{}; GetSystemInfo(&sys);
        const size_t page_size = sys.dwPageSize;
        uint8_t* page = (uint8_t*)VirtualAlloc(nullptr, page_size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
        const size_t page_size = (size_t)sysconf(_SC_PAGESIZE);
        uint8_t* page = (uint8_t*)mmap(nullptr, page_size, PROT_READ | PROT_WRITE,
                                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (page == MAP_FAILED) page = nullptr;
#endif
        CHECK(page != nullptr, "allocated a page for the read-only DMA destination guard");
        if (page) {
            memset(page, 0x5A, page_size);
#ifdef _WIN32
            DWORD old_protect = 0;
            const bool protected_read_only =
                VirtualProtect(page, page_size, PAGE_READONLY, &old_protect) != 0;
#else
            const bool protected_read_only = mprotect(page, page_size, PROT_READ) == 0;
#endif
            CHECK(protected_read_only, "made the DMA destination page read-only");
            if (protected_read_only) {
                uint64_t source = 0x0123456789ABCDEFull;
                const uint64_t src = (uint64_t)(uintptr_t)&source;
                const uint64_t dst = (uint64_t)(uintptr_t)page;
                uint32_t dma[7] = {};
                dma[0] = PM4(7, IT_NOP, R_DMA_DATA);
                dma[1] = (uint32_t)dst; dma[2] = (uint32_t)(dst >> 32);
                dma[3] = (uint32_t)src; dma[4] = (uint32_t)(src >> 32);
                dma[5] = sizeof(source);
                bool notified = false;
                set_guest_gpu_write_observer([&](uint64_t, uint64_t, const char*) { notified = true; });
                GpuState st; run_cb(dma, 7, st);
                set_guest_gpu_write_observer({});
                CHECK(page[0] == 0x5A && page[sizeof(source) - 1] == 0x5A,
                      "DMA_DATA skips a read-only destination without modifying it");
                CHECK(!notified, "a read-only DMA destination does not report a guest-memory write");

                dma[3] = 0xA5B6C7D8u;
                dma[4] = 0;
                dma[5] = 3 * sizeof(uint32_t);
                notified = false;
                set_guest_gpu_write_observer([&](uint64_t, uint64_t, const char*) { notified = true; });
                GpuState fill; run_cb(dma, 7, fill);
                set_guest_gpu_write_observer({});
                CHECK(page[0] == 0x5A && page[3 * sizeof(uint32_t) - 1] == 0x5A,
                      "DMA_DATA skips an immediate fill into private read-only memory");
                CHECK(!notified,
                      "a rejected private read-only immediate fill does not report a write");
            }
#ifdef _WIN32
            DWORD ignored = 0; VirtualProtect(page, page_size, PAGE_READWRITE, &ignored);
            VirtualFree(page, 0, MEM_RELEASE);
#else
            mprotect(page, page_size, PROT_READ | PROT_WRITE);
            munmap(page, page_size);
#endif
        }
    }

    // #312: learn a per-thread MB3 pool array from pthread TLS and detect a 0x20-byte block in both
    // of size-class idx=1's freelists. The descriptor address is dynamic; no DOLL address is baked in.
    // Real MB3 pool arrays are 64 KiB allocations, so mb3_note_tls_pool_candidate only accepts a
    // 64-KiB-aligned base ((base & 0xffff) == 0). alignas(0x10000) on a STATIC can't guarantee that:
    // linkers cap static alignment below 64 KiB (macOS reduces __bss to 4 KiB, MinGW rejects > 8 KiB),
    // so the buffer may land off a 64-KiB boundary and the candidate is silently dropped — the four MB3
    // membership subtests then fail on macOS/Windows while passing on Linux. Over-allocate and carve a
    // 64-KiB-aligned 64-KiB window at runtime, which is honored everywhere. Production MB3 logic is
    // unchanged; only the test's backing memory is.
    static uint8_t mb3_pool_backing[0x20000] = {};
    uint8_t* mb3_pool = (uint8_t*)(((uintptr_t)mb3_pool_backing + 0xffffull) & ~0xffffull);
    struct alignas(0x20) FreeNode { uint64_t next; uint64_t pad[3]; };
    static FreeNode free_label{}, free_tail{}, secondary_label{}, live_label{};
    uint64_t* bin = (uint64_t*)(mb3_pool + 0x20);
    mb3_reset_pool_candidates_for_test();
    mb3_note_tls_pool_candidate((uint64_t)(uintptr_t)mb3_pool);
    free_label.next = (uint64_t)(uintptr_t)&free_tail;
    free_tail.next = 0;
    bin[0] = (uint64_t)(uintptr_t)&free_label; bin[1] = 2;
    bin[2] = (uint64_t)(uintptr_t)&secondary_label; bin[3] = 1;
    Mb3FreelistMatch match{};
    CHECK(mb3_freelist_contains_stable((uint64_t)(uintptr_t)&free_tail, &match) &&
          match.list == 1 && match.hops == 1,
          "MB3 membership walks the dynamic primary size-class freelist");
    CHECK(mb3_freelist_contains_stable((uint64_t)(uintptr_t)&secondary_label, &match) &&
          match.list == 2,
          "MB3 membership checks the secondary size-class freelist");
    CHECK(!mb3_freelist_contains_stable((uint64_t)(uintptr_t)&live_label, nullptr),
          "an allocated block absent from both freelists is not classified free");

    // #1226: the self-test that licenses reading that `false` as evidence. Both heads above are, by
    // construction, the first node of their own chain, so the walk must find both — and when the
    // registry is empty it must report probes=0 rather than a confident-looking positives=0. This
    // matters because ArcRunner's whole init/fence conclusion rests on `member=0` readings, and an
    // unarmed walk produces exactly the same zero.
    {
        char self[256] = {};
        const int deep_positives = mb3_freelist_selftest(self, sizeof self);
        CHECK(strstr(self, "probes=2") && strstr(self, "positives=2"),
              "MB3 self-test finds every learned bin head in its own chain");
        // The primary chain is head -> free_tail, so exactly one interior node is reachable; the
        // secondary head has no successor. A head matches at hop 0, so without this the control
        // would pass on a walk that cannot traverse at all.
        CHECK(deep_positives == 1 && strstr(self, "deep=1") && strstr(self, "deep_positives=1"),
              "MB3 self-test reaches an interior node, not just the head");
        CHECK(!strstr(self, "BLIND") && !strstr(self, "NO HEADS") && !strstr(self, "SHALLOW"),
              "MB3 self-test reports no blindness while the walk is working");
        mb3_reset_pool_candidates_for_test();
        char empty[192] = {};
        CHECK(mb3_freelist_selftest(empty, sizeof empty) == 0 && strstr(empty, "probes=0") &&
              strstr(empty, "NO HEADS"),
              "MB3 self-test flags an empty registry instead of reporting a clean zero");
        mb3_note_tls_pool_candidate((uint64_t)(uintptr_t)mb3_pool);   // restore for the tests below
    }

    // Full bundles leave the per-thread secondary root and move into one of eight lock-free global
    // recycler slots. Membership must continue to see those nodes until the slot is popped.
    static uint64_t global_slots[8] = {};
    static FreeNode global_label{}, global_tail{};
    global_label.next = (uint64_t)(uintptr_t)&global_tail;
    global_tail.next = 0;
    global_slots[5] = (uint64_t)(uintptr_t)&global_label;
    mb3_note_global_recycler_bin((uint64_t)(uintptr_t)global_slots);
    CHECK(mb3_freelist_contains_stable((uint64_t)(uintptr_t)&global_tail, &match) &&
          match.list == 8 && match.hops == 1,
          "MB3 membership walks a bundle held in a global recycler slot");
    global_slots[5] = 0;
    CHECK(!mb3_freelist_contains_stable((uint64_t)(uintptr_t)&global_tail, nullptr),
          "a bundle removed from the global recycler is no longer classified free");

    // Once all eight global recycler slots are occupied, MB3 returns a bundle to the central page
    // structure. FFreeBlock is an in-place header at the low end of its contiguous free run. Detect
    // an interior 0x20-byte block without knowing the title-specific FPoolInfoSmall table address.
    static uint8_t central_backing[0x20000] = {};
    uint8_t* central_page =
        (uint8_t*)(((uintptr_t)central_backing + 0xffffull) & ~0xffffull);
    uint32_t* central_header = (uint32_t*)(central_page + 0x2000);
    central_header[0] = 0xe3010002; // DOLL: BlockSizeShifted=2, PoolIndex=1, Canary=0xe3
    central_header[1] = 4;          // four free blocks in [header, header + 4*0x20)
    central_header[2] = ~0u;        // end of the central free-run index chain
    uint64_t central_free = (uint64_t)(uintptr_t)(central_page + 0x2040);
    CHECK(mb3_freelist_contains_stable(central_free, &match) &&
          match.list == 11 && match.pool_base == (uint64_t)(uintptr_t)central_page &&
          match.head == (uint64_t)(uintptr_t)(central_page + 0x2000) && match.hops == 2,
          "MB3 membership detects an interior block in a central in-page free run");
    CHECK(!mb3_freelist_contains_stable((uint64_t)(uintptr_t)(central_page + 0x2080), nullptr),
          "a block immediately outside a central free run is not classified free");
    central_header[0] = 0xe2010002;
    CHECK(!mb3_freelist_contains_stable(central_free, nullptr),
          "a central-run lookalike with the wrong MB3 canary is rejected");
    central_header[0] = 0xe7010002;
    CHECK(mb3_freelist_contains_stable(central_free, nullptr),
          "MB3 membership accepts the newer UE central-run canary");

    // A command packet can outlive the 0x20-byte label generation it captured. If that block was
    // reused, executing the stale DmaData(0) would overwrite its new owner's first dword (observed
    // live as a C++ vtable becoming 0x400000000). Key the build snapshot by the exact packet.
    {
        struct alignas(0x20) ReusedLabel { uint64_t value; uint64_t pad[3]; } reused{};
        reused.value = 0x1020304050607080ull;
        uint64_t addr = (uint64_t)(uintptr_t)&reused;
        prosper_label_hist_dma_built(addr, 0x3000, 0, 1);
        // The HISTORICAL 9-dword packet, deliberately: the generation check reads a build snapshot
        // that only that shape carries. Every capture recorded before #1756 contains it, so this is
        // the compatibility leg — the live shape is exercised immediately below.
        uint32_t dma[9] = {};
        dma[0] = PM4(9, IT_NOP, R_DMA_DATA);
        dma[1] = (uint32_t)addr; dma[2] = (uint32_t)(addr >> 32);
        dma[5] = 4; dma[6] = 0x303;
        dma[7] = (uint32_t)reused.value; dma[8] = (uint32_t)(reused.value >> 32);
        reused.value = 0x409123458ull; // a different owner replaced the build-time label residue
        GpuState st; run_cb(dma, 9, st);
        CHECK(reused.value == 0x409123458ull,
              "stale DmaData does not overwrite a label block reused after packet build");

        uint32_t rel[7] = {};
        rel[0] = PM4(7, IT_NOP, R_RELEASE_MEM);
        rel[1] = (uint32_t)addr; rel[2] = (uint32_t)(addr >> 32);
        rel[3] = 1; rel[4] = 1; rel[6] = 4;
        run_cb(rel, 7, st);
        CHECK(reused.value == 0x409123458ull,
              "the paired stale ReleaseMem does not overwrite the reused block either");
    }

    // ReleaseMem also carries its own build snapshot. Cover that guard without a preceding
    // suppressed DmaData (and therefore without relying on the one-generation suppression debt).
    {
        struct alignas(0x20) ReusedLabel { uint64_t value; uint64_t pad[3]; } reused{};
        reused.value = 0x1020304050607080ull;
        uint64_t addr = (uint64_t)(uintptr_t)&reused;
        prosper_label_hist_dma_built(addr, 0x4000, 0, 1);
        uint32_t rel[9] = {};
        rel[0] = PM4(9, IT_NOP, R_RELEASE_MEM);
        rel[1] = (uint32_t)addr; rel[2] = (uint32_t)(addr >> 32);
        rel[3] = 1; rel[4] = 1; rel[6] = 4;
        rel[7] = (uint32_t)reused.value; rel[8] = (uint32_t)(reused.value >> 32);
        reused.value = 0x409abcdefull;
        GpuState st; run_cb(rel, 9, st);
        CHECK(reused.value == 0x409abcdefull,
              "packet-local ReleaseMem identity protects a reused label without DmaData debt");
    }

    // The free label's DmaData(:=0) must be skipped before it erases NextFreeBlock. Then simulate an
    // allocator pop/reuse before ReleaseMem(<-1): the one-generation debt must still suppress that
    // old fence even though direct membership has become false.
    {
        uint64_t addr = (uint64_t)(uintptr_t)&free_label;
        prosper_label_hist_dma_built(addr, 0x1000, 0, 1);
        uint32_t dma[7] = {};
        dma[0] = PM4(7, IT_NOP, R_DMA_DATA);
        dma[1] = (uint32_t)addr; dma[2] = (uint32_t)(addr >> 32);
        dma[3] = 0; dma[4] = 0; dma[5] = 4; dma[6] = 0x303;
        uint64_t next_before = free_label.next;
        GpuState st; run_cb(dma, 7, st);
        CHECK(free_label.next == next_before,
              "DmaData zero-init does not overwrite a block currently on the MB3 freelist");

        bin[0] = 0; bin[1] = 0;                    // allocator popped/reused it after the skipped init
        free_label.next = 0x1122334455667788ull;   // observable data belonging to the new owner
        uint32_t rel[7] = {};
        rel[0] = PM4(7, IT_NOP, R_RELEASE_MEM);
        rel[1] = (uint32_t)addr; rel[2] = (uint32_t)(addr >> 32);
        rel[3] = 1; rel[4] = 1; rel[5] = 0; rel[6] = 4;
        run_cb(rel, 7, st);
        CHECK(free_label.next == 0x1122334455667788ull,
              "paired ReleaseMem remains suppressed after the free block is popped/reused");
    }

    // A normal consumed-marker label that is not on a freelist must retain the real protocol: init
    // low dword to 0, then signal it to 1. This is the false-positive/liveness side of the guard.
    {
        bin[2] = 0; bin[3] = 0;
        live_label.next = 0xAABBCCDDFFFFFFFFull;
        uint64_t addr = (uint64_t)(uintptr_t)&live_label;
        prosper_label_hist_dma_built(addr, 0x2000, 0, 1);
        uint32_t stream[14] = {};
        stream[0] = PM4(7, IT_NOP, R_DMA_DATA);
        stream[1] = (uint32_t)addr; stream[2] = (uint32_t)(addr >> 32);
        stream[3] = 0; stream[4] = 0; stream[5] = 4; stream[6] = 0x303;
        stream[7] = PM4(7, IT_NOP, R_RELEASE_MEM);
        stream[8] = (uint32_t)addr; stream[9] = (uint32_t)(addr >> 32);
        stream[10] = 1; stream[11] = 1; stream[12] = 0; stream[13] = 4;
        GpuState st; run_cb(stream, 14, st);
        CHECK((uint32_t)live_label.next == 1,
              "live consumed-marker labels still execute DmaData(0) then ReleaseMem(1)");
    }

    // Plain EOP labels have no DmaData-init lifecycle. Their untouched high dword may look like a
    // heap pointer while the low dword is the legitimate fence payload; the consumed-marker forge
    // guard must not permanently suppress that ordinary 32-bit completion write.
    {
        static struct alignas(0x20) PlainLabel { uint64_t value; uint64_t pad[3]; } label{};
        label.value = 0x1000000000ull;
        const uint64_t addr = (uint64_t)(uintptr_t)&label;
        uint32_t rel[7] = {};
        rel[0] = PM4(7, IT_NOP, R_RELEASE_MEM);
        rel[1] = (uint32_t)addr; rel[2] = (uint32_t)(addr >> 32);
        rel[3] = 1; rel[4] = 1; rel[6] = 4;
        GpuState st; run_cb(rel, 7, st);
        CHECK(label.value == 0x1000000001ull,
              "plain pointer-shaped fence label is not treated as a consumed-marker forge");
    }

    // A suppressed LIVE fence must not count as a completed generation. If an earlier generation's
    // init never executes, its pointer-valued REL1/REL2 is suppressed; the next generation's real
    // DmaData(0)+ReleaseMem(1) must still see an outstanding init and signal the label. Counting the
    // suppressed fence makes dma_exec_n == rel_exec_n and the forge guard suppresses this real fence.
    for (uint32_t stale_sel : {1u, 2u}) {
        struct alignas(0x20) Label { uint64_t value; uint64_t pad[3]; } label{};
        const uint64_t addr = (uint64_t)(uintptr_t)&label;
        GpuState st;

        prosper_label_hist_dma_built(addr, 0x5000 + stale_sel, 0, 1);
        label.value = 0x1000000008ull; // freed/relinked pointer: missing init for generation 1
        uint32_t stale_rel[7] = {};
        stale_rel[0] = PM4(7, IT_NOP, R_RELEASE_MEM);
        stale_rel[1] = (uint32_t)addr; stale_rel[2] = (uint32_t)(addr >> 32);
        stale_rel[3] = stale_sel; stale_rel[4] = 1; stale_rel[6] = 4;
        run_cb(stale_rel, 7, st);
        CHECK(label.value == 0x1000000008ull,
              stale_sel == 1 ? "REL1-LIVE stale fence is suppressed"
                             : "REL2-LIVE stale fence is suppressed");

        prosper_label_hist_dma_built(addr, 0x6000 + stale_sel, 0, 1);
        uint32_t live_pair[14] = {};
        live_pair[0] = PM4(7, IT_NOP, R_DMA_DATA);
        live_pair[1] = (uint32_t)addr; live_pair[2] = (uint32_t)(addr >> 32);
        live_pair[3] = 0; live_pair[4] = 0; live_pair[5] = 4; live_pair[6] = 0x303;
        live_pair[7] = PM4(7, IT_NOP, R_RELEASE_MEM);
        live_pair[8] = (uint32_t)addr; live_pair[9] = (uint32_t)(addr >> 32);
        live_pair[10] = 1; live_pair[11] = 1; live_pair[13] = 4;
        run_cb(live_pair, 14, st);
        CHECK((uint32_t)label.value == 1,
              stale_sel == 1 ? "REL1-LIVE suppression does not consume the next generation"
                             : "REL2-LIVE suppression does not consume the next generation");
    }
    mb3_reset_pool_candidates_for_test();

    // #1226 — ArcRunner's exact observed shape, both arms. Its AGC fence labels are 0x20-byte blocks
    // from a pool whose free list is threaded through each block's first qword, so a label handed to
    // the GPU still holds a `0x20xxxxxxxx` link to another label. The guest's own 4-byte DmaData
    // init zeroes only the LOW dword, leaving exactly 0x2000000000 — byte-identical to a freed
    // FFreeBlock — and the paired 4-byte ReleaseMem(<-1) then produces 0x2000000001. That composite
    // is what `forges_freelist_ptr` matches, and performing the write is CORRECT: real hardware
    // writes 32 bits and the consumer polls only the low dword. Suppressing it is the #1245
    // regression (every consumer wait then reads an unsatisfiable 0). So: with the paired init
    // outstanding the fence MUST land, and with no init outstanding the same packet MUST be
    // suppressed. Both arms are asserted here so that widening any guard to make the ArcRunner
    // FORGE-STOMP tripwire fall silent breaks this test rather than the title.
    // The two packets run as SEPARATE folds with an assertion in between. Submitting them together
    // and checking only the end state would accept the wrong path: 0x2020f3d5a0 with its low dword
    // replaced by 1 is ALSO 0x2000000001, so "the init never ran and the fence landed anyway"
    // produces the same final value. Asserting the intermediate 0x2000000000 pins the composition.
    {
        struct alignas(0x20) PoolLabel { uint64_t link; uint64_t pad[3]; } label{};
        const uint64_t addr = (uint64_t)(uintptr_t)&label;
        label.link = 0x2020f3d5a0ull;   // a pool link to a neighbouring label, as the rings record it
        prosper_label_hist_dma_built(addr, 0x7000, 0, 1);
        GpuState st;
        uint32_t init[7] = {PM4(7, IT_NOP, R_DMA_DATA), (uint32_t)addr, (uint32_t)(addr >> 32),
                            0, 0, 4, 0x303};
        run_cb(init, 7, st);
        CHECK(label.link == 0x2000000000ull,
              "ArcRunner shape: the 4-byte init zeroes only the low dword of the pool link");
        uint32_t rel[7] = {PM4(7, IT_NOP, R_RELEASE_MEM), (uint32_t)addr, (uint32_t)(addr >> 32),
                           1, 1, 0, 4};
        run_cb(rel, 7, st);
        CHECK(label.link == 0x2000000001ull,
              "ArcRunner shape: a live paired fence still writes over a pool-link residue");
    }
    {
        // The counter arm. A fresh label reaches the same post-init CONTENT with no executed init
        // behind it, so dma_exec_n == rel_exec_n == 0 and `live_pair` is false. (The built-but-never-
        // executed init is one of the two shapes that gives !live_pair; the other is "the previous
        // generation completed". Both must suppress, and the assertion holds for either.)
        struct alignas(0x20) PoolLabel { uint64_t link; uint64_t pad[3]; } label{};
        const uint64_t addr = (uint64_t)(uintptr_t)&label;
        label.link = 0x2000000000ull;
        prosper_label_hist_dma_built(addr, 0x7008, 0, 1);
        GpuState st;
        uint32_t rel[7] = {PM4(7, IT_NOP, R_RELEASE_MEM), (uint32_t)addr, (uint32_t)(addr >> 32),
                           1, 1, 0, 4};
        run_cb(rel, 7, st);
        CHECK(label.link == 0x2000000000ull,
              "ArcRunner shape: the same fence with no outstanding init is suppressed");
    }
    {
        uint64_t candidates = 99, suppressed = 99, landed = 99;
        prosper_rel1_forge_decision_totals(&candidates, &suppressed, &landed);
        CHECK(candidates == 0 && suppressed == 0 && landed == 0,
              "ArcRunner diagnostic: default-off mode records no suppression decisions");
        CHECK(prosper_rel1_forge_report_due_for_test(1) &&
              prosper_rel1_forge_report_due_for_test(64) &&
              prosper_rel1_forge_report_due_for_test(127) &&
              prosper_rel1_forge_report_due_for_test(256),
              "ArcRunner diagnostic: dense census reports every possible sub-256 terminal total");
        CHECK(!prosper_rel1_forge_report_due_for_test(257) &&
              prosper_rel1_forge_report_due_for_test(512),
              "ArcRunner diagnostic: census tail remains bounded to each 256th candidate");

        // Positive-control every reported number through the real store site. Observe-only mode is
        // test-private: it counts the candidate but deliberately lets it land, proving `landed` can
        // become nonzero before the experiment relies on zero.
        static struct alignas(0x20) PoolLabel { uint64_t link; uint64_t pad[3]; } label{};
        const uint64_t addr = (uint64_t)(uintptr_t)&label;
        label.link = 0x2020f3d5a0ull;
        prosper_label_hist_dma_built(addr, 0x7010, 0, 1);
        GpuState st;
        uint32_t init[7] = {PM4(7, IT_NOP, R_DMA_DATA), (uint32_t)addr, (uint32_t)(addr >> 32),
                            0, 0, 4, 0x303};
        run_cb(init, 7, st);
        CHECK(label.link == 0x2000000000ull,
              "ArcRunner diagnostic: observed candidate begins from the real post-init shape");

        prosper_rel1_forge_decision_reset_for_test();
        prosper_rel1_forge_suppress_all_override_for_test(2);
        uint32_t rel[7] = {PM4(7, IT_NOP, R_RELEASE_MEM), (uint32_t)addr, (uint32_t)(addr >> 32),
                           1, 1, 0, 4};
        run_cb(rel, 7, st);
        prosper_rel1_forge_decision_totals(&candidates, &suppressed, &landed);
        CHECK(label.link == 0x2000000001ull,
              "ArcRunner diagnostic: observe-only positive control reaches the real store");
        CHECK(candidates == 1 && suppressed == 0 && landed == 1,
              "ArcRunner diagnostic: candidate and landed totals have a positive control");

        // The decisive experiment's first half: repeat the SAME live paired candidate and require
        // all mode to stop it. Re-init the next generation while the destructive mode is off.
        prosper_rel1_forge_suppress_all_override_for_test(0);
        label.link = 0x2020f3d5a0ull;
        prosper_label_hist_dma_built(addr, 0x7018, 0, 1);
        run_cb(init, 7, st);
        CHECK(label.link == 0x2000000000ull,
              "ArcRunner diagnostic: all-suppress candidate repeats the real post-init shape");

        prosper_rel1_forge_decision_reset_for_test();
        prosper_rel1_forge_suppress_all_override_for_test(1);
        run_cb(rel, 7, st);
        prosper_rel1_forge_decision_totals(&candidates, &suppressed, &landed);
        CHECK(label.link == 0x2000000000ull,
              "ArcRunner diagnostic: all mode suppresses the live paired forge candidate");
        CHECK(candidates == 1 && suppressed == 1 && landed == 0,
              "ArcRunner diagnostic: all-mode totals prove one candidate suppressed and none landed");

        // Scope the lever to the exact forge predicate: an ordinary non-forging REL1 completion
        // must still land, and it must not change the experiment's candidate totals.
        static struct alignas(0x20) PlainLabel { uint64_t value; uint64_t pad[3]; } plain{};
        const uint64_t plain_addr = (uint64_t)(uintptr_t)&plain;
        plain.value = 0;
        uint32_t plain_rel[7] = {PM4(7, IT_NOP, R_RELEASE_MEM), (uint32_t)plain_addr,
                                 (uint32_t)(plain_addr >> 32), 1, 7, 0, 4};
        run_cb(plain_rel, 7, st);
        prosper_rel1_forge_decision_totals(&candidates, &suppressed, &landed);
        CHECK((uint32_t)plain.value == 7,
              "ArcRunner diagnostic: all mode leaves a non-forging REL1 completion intact");
        CHECK(candidates == 1 && suppressed == 1 && landed == 0,
              "ArcRunner diagnostic: non-forging writes do not enter all-mode totals");
        prosper_rel1_forge_suppress_all_override_for_test(0);
    }

    // #1226 PROSPER_WRITE_TRAP, both arms on every payload-carrying scan site. A hard negative from
    // this instrument is only meaningful if a match would have counted, so assert that the armed
    // value counts on each path and that an adjacent value does not — a refactor that drops one call
    // site otherwise leaves the documented coverage silently false. REL3 and EVENT_WRITE are the two
    // sites deliberately not covered: both store gpu_clock64(), so a test cannot choose their value.
    {
        struct alignas(0x20) TrapLabel { uint64_t value; uint64_t pad[3]; } label{};
        const uint64_t addr = (uint64_t)(uintptr_t)&label;
        uint64_t copy_source = 0;
        const uint64_t src = (uint64_t)(uintptr_t)&copy_source;
        // The scanned payload is the same low dword each path stores, so a hit also pins the store.
        auto rel1 = [&](uint32_t v) {
            GpuState st;
            uint32_t p[7] = {PM4(7, IT_NOP, R_RELEASE_MEM), (uint32_t)addr, (uint32_t)(addr >> 32),
                             1, v, 0, 4};
            run_cb(p, 7, st);
        };
        auto rel2 = [&](uint32_t v) {   // data_sel 2: the 64-bit fence leg
            GpuState st;
            uint32_t p[7] = {PM4(7, IT_NOP, R_RELEASE_MEM), (uint32_t)addr, (uint32_t)(addr >> 32),
                             2, v, 0, 4};
            run_cb(p, 7, st);
        };
        auto dma_imm = [&](uint32_t v) {
            GpuState st;
            uint32_t p[7] = {PM4(7, IT_NOP, R_DMA_DATA), (uint32_t)addr, (uint32_t)(addr >> 32),
                             v, 0, 4, 0x303};
            run_cb(p, 7, st);
        };
        auto dma_copy = [&](uint32_t v) {   // a 64-bit source address selects the copy form
            copy_source = v;
            GpuState st;
            uint32_t p[7] = {PM4(7, IT_NOP, R_DMA_DATA), (uint32_t)addr, (uint32_t)(addr >> 32),
                             (uint32_t)src, (uint32_t)(src >> 32), 4, 0};
            run_cb(p, 7, st);
        };
        auto wdata = [&](uint32_t v) {
            GpuState st;
            uint32_t p[6] = {PM4(6, IT_NOP, R_WRITE_DATA), 0, (uint32_t)addr,
                             (uint32_t)(addr >> 32), 1, v};
            run_cb(p, 6, st);
        };
        auto both_arms = [&](const char* ignores, const char* counts, auto&& emit) {
            label.value = 0;
            const uint64_t before = prosper_gpu_write_trap_matches();
            emit(0x5a5a0000u);                                     // adjacent value: must not match
            CHECK(prosper_gpu_write_trap_matches() == before, ignores);
            emit(0x5a5a0001u);                                     // armed value: must match once
            CHECK(prosper_gpu_write_trap_matches() == before + 1 &&
                  (uint32_t)label.value == 0x5a5a0001u, counts);
        };
        both_arms("PROSPER_WRITE_TRAP/REL1 ignores a value adjacent to the armed one",
                  "PROSPER_WRITE_TRAP/REL1 counts the armed value, and the store lands", rel1);
        both_arms("PROSPER_WRITE_TRAP/REL2 ignores a value adjacent to the armed one",
                  "PROSPER_WRITE_TRAP/REL2 counts the armed value, and the store lands", rel2);
        both_arms("PROSPER_WRITE_TRAP/DMA-imm ignores a value adjacent to the armed one",
                  "PROSPER_WRITE_TRAP/DMA-imm counts the armed value, and the store lands", dma_imm);
        both_arms("PROSPER_WRITE_TRAP/DMA-copy ignores a value adjacent to the armed one",
                  "PROSPER_WRITE_TRAP/DMA-copy counts the armed value, and the store lands", dma_copy);
        both_arms("PROSPER_WRITE_TRAP/WDATA ignores a value adjacent to the armed one",
                  "PROSPER_WRITE_TRAP/WDATA counts the armed value, and the store lands", wdata);
    }

    // #1226: pin the exact bound that made ArcRunner's own address range unmeasurable. The default
    // guard window (ptr_like_narrow) stops at 0x2100000000 while the title's MallocBinned3 arena is
    // [0x2000000000, 0xa000000000), so a forge whose destination holds a 0x21xxxxxxxx-shaped pointer
    // is invisible to the DECISION predicate. The REPORT predicate must see it, otherwise a census
    // measures the predicate instead of the title — and this is how "wide_only=0" became a usable
    // negative for ArcRunner rather than an artifact.
    //
    // Both arms are asserted on every case: a test that only checked the wide verdict would pass
    // just as well if the two predicates had been collapsed into one, which is the change this
    // deliberately does NOT make (rel1_stomp_guard() is default-ON; widening it is an unmeasured
    // suppression over 500 GiB, so it stays behind PROSPER_PTRLIKE_WIDE).
    {
        struct Case { uint64_t pre; uint64_t width; uint64_t value; int narrow; int wide;
                      const char* what; };
        const Case cases[] = {
            // Inside both windows — the shape #312/#1226 already guarded on DOLL and ArcRunner.
            {0x2000000000ull, 4, 1, 1, 1, "0x2000000000 (arena base half) is narrow AND wide"},
            {0x1000000000ull, 4, 1, 1, 1, "0x1000000000 (DOLL arena) is narrow AND wide"},
            // Exactly one byte above the narrow bound: ArcRunner's terminal `addr=(nil)` fault
            // dereferences 0x2100000001, whose pre is this value.
            {0x2100000000ull, 4, 1, 0, 1, "0x2100000000 is WIDE-ONLY -- the #1226 blind spot"},
            {0x9f00000000ull, 4, 1, 0, 1, "0x9f00000000 (arena top) is WIDE-ONLY"},
            // Outside the guest VA window entirely: neither predicate may claim it.
            {0x0000000000ull, 4, 1, 0, 0, "a null pre is neither narrow nor wide"},
            {0xa000000000ull, 4, 1, 0, 0, "0xa000000000 (past the arena) is neither"},
            // Shape rules are shared by both windows and must not drift apart. These use a pre that
            // is INSIDE the narrow window, so each rejection is attributable to the shape rule under
            // test; the same case with a 0x21… pre would be rejected by the window on the narrow arm
            // and prove nothing about the rule.
            {0x2000000005ull, 4, 1, 0, 0, "a nonzero low dword is not a forge on either window"},
            {0x2000000000ull, 8, 1, 0, 0, "a full-width write replaces the qword -- not a forge"},
            {0x2000000000ull, 4, 0, 0, 0, "a zero value cannot forge a nonzero low dword"},
            // …and once more above the narrow bound, so a shape rule that is accidentally applied
            // only inside the narrow window is still caught.
            {0x2100000005ull, 4, 1, 0, 0, "a nonzero low dword is not a forge above the narrow bound"},
        };
        for (const auto& c : cases) {
            int wide = -1;
            const int narrow = prosper_forge_predicate_for_test(c.pre, c.width, c.value, &wide);
            char msg[192];
            snprintf(msg, sizeof msg, "forge predicate: %s", c.what);
            CHECK(narrow == c.narrow && wide == c.wide, msg);
        }
    }

    // #1226 — the live-pointer shape predicate behind PROSPER_LIVEPTR_TRIP and
    // PROSPER_NONHEAP_PTR_GUARD. The case this exists for is the one BOTH forge predicates above
    // reject on their window: `pre` is a module-image vtable pointer, which sits below
    // `heap_ptr_like`'s 0x1000000000 floor (by a factor of about four -- an earlier draft said
    // "three orders of magnitude", which is wrong; the structural fact is what matters).
    // Measured on ArcRunner: the label ring at the
    // faulting register recorded `dmaX(D):0x41700f1e8` then `relX(D):0x400000000`, so prosper's own
    // 4-byte init and 4-byte fence composed `0x400000001` out of the vptr `eboot+0x700f1e8`, and the
    // guest's next `call [rax+0x20]` jumped to 0.
    //
    // The window cases are deliberately paired with the forge table above: the same `pre` that the
    // forge predicate must REJECT for being outside its window must be ACCEPTED here, or the two
    // have silently collapsed into one and the blind spot is back.
    {
        struct Case { uint64_t pre; uint64_t width; uint64_t value; int want; const char* what; };
        const Case cases[] = {
            // The measured ArcRunner cases, all three composition instances.
            {0x000000041700f1e8ull, 4, 0, 1, "a module-image vptr is a live-pointer stomp (0x400000001)"},
            {0x00000021c1388890ull, 4, 0, 1, "a heap object pointer with a live low dword is a stomp"},
            {0x00000021c0e182d0ull, 4, 0, 1, "the second measured heap instance is a stomp"},
            // Free-list residue: identical SHAPE, and deliberately still reported. The census must
            // see this population — it is what makes a zero readable — while the guard excludes it
            // separately by window, because content cannot separate residue from a live pointer.
            {0x0000002020e39fc0ull, 4, 0, 1, "free-list residue has the same shape and is reported"},
            // The #1245 regression shape must NEVER match: a correctly initialised label reads
            // {stale malloc residue high, low dword ZERO}, and suppressing those desynchronised the
            // guest's fence protocol. This is the one case whose misclassification is destructive.
            {0x0000000400000000ull, 4, 1, 0, "an already-initialised label ({high,0}) is NOT a stomp"},
            {0x0000002000000000ull, 4, 1, 0, "the #1245 shape is NOT a stomp on the heap window either"},
            // Remaining shape rules.
            {0x0000000000000001ull, 4, 0, 0, "a small integer (no high dword) is not a pointer"},
            {0x000000041700f1e8ull, 8, 0, 0, "a full-width write replaces the qword -- not a stomp"},
            {0x000000041700f1e8ull, 4, 0x1700f1e8ull, 0, "a write that does not change the low dword is not a stomp"},
        };
        for (const auto& c : cases) {
            const int got = prosper_liveptr_shape_for_test(c.pre, c.width, c.value);
            char msg[192];
            snprintf(msg, sizeof msg, "liveptr shape: %s", c.what);
            CHECK(got == c.want, msg);
        }
        // Cross-check against the forge predicate — the module-image blind spot this whole predicate
        // exists for. The discriminating input MUST have a ZERO low dword. `forges_freelist_ptr`
        // rejects on two independent grounds (`!ptr_like(pre)` AND `(uint32_t)pre != 0`), so asking
        // it about a vptr like 0x41700f1e8 is answered by the LOW-DWORD rule and says nothing about
        // the window: widening `heap_ptr_like` to the image range would leave such a check passing
        // unchanged. That is a tautology with respect to its own stated purpose — the exact trap
        // command_processor.cpp warns about beside `prosper_forge_predicate_for_test`, and it is what
        // the first version of this block did. (Reported in review of #2077.)
        //
        // `0x400000000` is the post-init state of a stomped vptr and has low dword 0, so only the
        // window can reject it. Today `heap_ptr_like(0x400000000)` is false → wide == 0; drop the
        // floor below the image range and `forges_freelist_ptr_wide` returns true, failing this.
        {
            int wide = -1;
            const int narrow = prosper_forge_predicate_for_test(0x0000000400000000ull, 4, 1, &wide);
            CHECK(narrow == 0 && wide == 0,
                  "liveptr shape: an image-range pre with a ZERO low dword is outside BOTH forge "
                  "windows (the blind spot; fails if heap_ptr_like's floor is dropped)");
        }
        // Kept for completeness with a correct justification: the live vptr shape reaches neither
        // forge predicate at all, here because its low dword is nonzero rather than because of any
        // window. That is precisely why `stomps_live_ptr_shape` had to be written.
        {
            int wide = -1;
            const int narrow = prosper_forge_predicate_for_test(0x000000041700f1e8ull, 4, 1, &wide);
            CHECK(narrow == 0 && wide == 0 &&
                      prosper_liveptr_shape_for_test(0x000000041700f1e8ull, 4, 1) == 1,
                  "liveptr shape: a live vptr is rejected by both forge predicates (nonzero low "
                  "dword) and caught only by the liveptr shape");
        }
        // The GUARD's content decision, which the census shape alone does not pin. The single line
        // `!heap_ptr_like(pre)` is what stops the arm from declining the ~1,280 free-list-residue
        // writes an ArcRunner run makes — i.e. from being #1245 again. `declines_nonheap_ptr()` calls
        // the same `nonheap_guard_content()` this exports, so deleting that term now fails the rows
        // below; a first version exported a private copy and the deletion passed. (Review of #2077.)
        //
        // Rows 1-3 are the discriminating set: they differ ONLY in whether `heap_ptr_like` holds, so
        // each one flips when the term goes. Rows 4-5 pin the two boundaries the guard inherits from
        // the shape predicate, both with a NON-heap `pre` so they cannot be satisfied by the window.
        {
            struct GCase { uint64_t pre; uint64_t width; uint64_t value; int want; const char* what; };
            const GCase gcases[] = {
                {0x000000041700f1e8ull, 4, 0, 1, "declines a module-image vptr"},
                {0x0000002020e39fc0ull, 4, 0, 0, "does NOT decline free-list residue (that is #1245)"},
                {0x00000021c1388890ull, 4, 0, 0, "does NOT decline a live heap pointer either"},
                // Non-heap AND zero low dword: only the shape's `pre_low == 0` line can reject it, so
                // this stays 0 even with the window term deleted — the #1245 shape, guarded twice.
                {0x0000000400000000ull, 4, 1, 0, "does NOT decline an already-initialised label"},
                // Non-heap AND a no-op write: only the shape's `pre_low != value` line rejects it.
                {0x000000041700f1e8ull, 4, 0x1700f1e8ull, 0, "does NOT decline a write that changes nothing"},
            };
            for (const auto& g : gcases) {
                const int got = prosper_nonheap_guard_content_for_test(g.pre, g.width, g.value);
                char msg[192];
                snprintf(msg, sizeof msg, "nonheap guard content: %s", g.what);
                CHECK(got == g.want, msg);
            }
        }
    }

    // #2192: label_hist_report reserved 52 bytes per entry while one entry reaches 63, so the
    // last admitted iteration truncated MID-ENTRY -- a half-written field, with nothing to tell
    // the reader the remaining events were dropped rather than absent. This report is read from
    // the fault handler, so "looks complete but is not" is the worst outcome available here.
    //
    // Two properties are asserted, and MEASURED AGAINST THE OLD CODE only one of them
    // discriminates. Recorded here because it corrects the issue rather than confirming it:
    //
    //   1. no partial entry survives          -- PASSES on the unfixed code too
    //   2. when entries are dropped, say so   -- FAILS on the unfixed code  <-- the real arm
    //
    // Why (1) does not fire: an entry is " %s%s@%llu/f%u:0x%llx", and reaching the 63-byte
    // maximum needs a 20-digit `t_ms`. Through this API `t_ms` is a real millisecond clock, so an
    // entry is ~44 bytes and the old 52-byte reserve was adequate for every REACHABLE input. The
    // mid-entry truncation the issue describes is real arithmetic and unreachable in practice.
    //
    // So what this fix buys is the LEGIBILITY half, and that is worth having on its own: the old
    // code stopped without saying it had stopped, and this report is read from the fault handler
    // where "looks complete but is not" is the worst available outcome. (1) is kept as a
    // regression guard for a future format that does reach the maximum -- not as a demonstration
    // that it did.
    {
        const uint64_t addr = 0xdead0000ull;
        for (int i = 0; i < 16; ++i)
            prosper_label_hist_dma_built(addr, 0xfedcba9876543210ull, 0, 1);
        char small[160];
        prosper_label_hist_dump(addr, small, sizeof small);
        const size_t len = strlen(small);
        CHECK(len < sizeof small, "label_hist_report terminates inside its buffer");

        // Every event this formatter emits carries ":0x" before its hex aux. A field cut
        // mid-write does not -- which is exactly what a partial entry looks like.
        bool partial = false;
        for (size_t i = 0; i < len; ++i) {
            if (small[i] != ' ') continue;
            const char* field = small + i + 1;
            const char* end = strchr(field, ' ');
            const size_t flen = end ? (size_t)(end - field) : len - (i + 1);
            if (flen == 0) continue;
            if (field[0] == '+') break;      // the "+N more" marker is not an event
            const char* colon = (const char*)memchr(field, ':', flen);
            if (!colon || (size_t)(colon - field) + 3 > flen ||
                colon[1] != '0' || colon[2] != 'x')
                partial = true;
        }
        CHECK(!partial, "label_hist_report never emits a half-written event entry");
        CHECK(strstr(small, "more") != nullptr,
              "label_hist_report says how many events it dropped rather than ending silently");

        // Control: with room for every entry the marker must NOT appear, so the assertion above
        // cannot be satisfied by a formatter that always claims to have dropped something.
        char roomy[2048];
        prosper_label_hist_dump(addr, roomy, sizeof roomy);
        CHECK(strstr(roomy, "more") == nullptr,
              "label_hist_report claims no drops when everything fit");

        // SWEEP the cap, rather than testing one. A single cap exercises one relationship between
        // the marker and the last admitted entry, and WHICH one depends on how long an entry
        // happens to be -- which depends on t_ms, a real millisecond clock. So the boundary case
        // fires on some platforms and not others.
        //
        // That is not hypothetical: the first version of this fix placed the marker at
        // min(off, cap - 24), which lands INSIDE the last complete entry when the buffer is nearly
        // full -- clipping a good entry to write the notice that entries were clipped. Every arm
        // above passed on Windows and the partial-entry arm FAILED on macOS CI, on a platform
        // neither this author nor the reviewer runs. The sweep makes the boundary reachable
        // everywhere instead of leaving it to the clock.
        for (size_t cap = 40; cap <= 400; ++cap) {
            std::vector<char> buf(cap, '');
            prosper_label_hist_dump(addr, buf.data(), (unsigned)cap);
            const size_t len = strnlen(buf.data(), cap);
            if (len >= cap) { CHECK(false, "label_hist_report left its buffer unterminated"); break; }
            bool bad = false;
            for (size_t i = 0; i < len; ++i) {
                if (buf[i] != ' ') continue;
                const char* field = buf.data() + i + 1;
                const char* end = strchr(field, ' ');
                const size_t flen = end ? (size_t)(end - field) : len - (i + 1);
                // The marker is " +N more" -- TWO space-separated tokens, so stop at the '+'
                // rather than skipping it, or "more" is scanned as an event and reported as a
                // partial one. The sweep caught that within seconds of being added, which is the
                // argument for sweeping: a single cap had never produced a line with a marker AND
                // a following token.
                if (flen == 0) continue;
                if (field[0] == '+') break;
                const char* colon = (const char*)memchr(field, ':', flen);
                if (!colon || (size_t)(colon - field) + 3 > flen ||
                    colon[1] != '0' || colon[2] != 'x')
                    bad = true;
            }
            if (bad) {
                char msg[128];
                snprintf(msg, sizeof msg,
                         "label_hist_report emitted a partial entry at cap=%zu: \"%s\"",
                         cap, buf.data());
                CHECK(false, msg);
                break;
            }
        }
        CHECK(true, "label_hist_report keeps every entry whole across caps 40..400");
    }

    // The guest-write ORIGIN must cross the notification/observer boundary AS DATA. The observer may
    // queue the write for a drain that happens later, on another thread, where the producer's
    // thread-local is long gone -- so anything the notifier knows and does not hand over is lost.
    //
    // This is a regression for a defect that was invisible to the immediate view: the byte-preserving
    // notifier printed `gpu-preserving` to the watch and then called the observer with only
    // (addr, size), so every byte-preserving compute writeback reached the queue as the unattributed
    // default. A census then reported those as genuine guest writes -- the exact distinction the field
    // exists to draw.
    {
        struct Seen { uint64_t addr = 0, size = 0; std::string origin; };
        std::vector<Seen> queued;
        set_guest_gpu_write_observer(
            [&](uint64_t addr, uint64_t size, const char* origin) {
                // Model the delayed consumer: copy what was handed over, and never consult the
                // thread-local. A drain reading the thread-local is precisely the bug.
                queued.push_back(Seen{addr, size, origin ? origin : "<null>"});
            });

        set_guest_gpu_write_origin("test-tagged-writer");
        notify_guest_gpu_write(0x1000, 64);
        set_guest_gpu_write_origin(nullptr);          // producer's tag is gone before we read

        notify_guest_gpu_write_preserving_bytes(0x2000, 128);
        notify_guest_gpu_write(0x3000, 32);           // untagged: must be unattributed, not a producer

        set_guest_gpu_write_observer({});

        CHECK(queued.size() == 3, "every notification reaches the observer");
        CHECK(queued.size() == 3 && queued[0].origin == "test-tagged-writer",
              "a tagged write carries its producer's origin across the observer boundary");
        CHECK(queued.size() == 3 && queued[1].origin == "gpu-preserving",
              "the byte-preserving notifier forwards its own classification rather than dropping it");
        CHECK(queued.size() == 3 && queued[2].origin == std::string("unknown"),
              "an untagged write is UNATTRIBUTED, never named after a producer");
        CHECK(queued.size() == 3 && queued[1].addr == 0x2000 && queued[1].size == 128,
              "the preserving notification keeps its exact range");
    }

}
