// Which GPU work a device loss came from. Vulkan reports a loss at the NEXT call, and after a ring
// reset the kernel completes the fence of the work it killed, so that work looks like a slow
// success. This keeps the last fence waits and names the likely work once, at the first loss.
#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace prosper::diagnostics::perf {
struct AlarmFiring;
struct WindowSample;

// One queue submission, as its caller identifies it.
struct GpuWork {
    enum class Kind : uint8_t { Dispatch, Draws };
    Kind kind = Kind::Dispatch;
    uint64_t program = 0;   // the compute program, or the pixel program of the first draw
    uint64_t last_program = 0;   // draws: the pixel program of the last draw
    uint64_t submit = 0;   // the guest submit
    uint64_t index = 0;   // the dispatch, or the first draw, in that submit
    uint64_t order = 0;   // command order; 0 = not known
    uint32_t groups[3] = {};
    uint64_t draws = 0;
};

struct GpuWait {
    GpuWork work;
    double ms = 0;
    bool completed = false;   // the fence reported success
};

// A wait this long is what a kernel ring reset looks like (amdgpu and the Windows TDR use 2 s).
constexpr double kGpuResetWaitMs = 1000.0;
constexpr size_t kGpuWaitHistory = 16;
constexpr size_t kGpuStartedHistory = 256;

// `history` is oldest first. `reporter` is the call that returned the loss.
std::string format_gpu_loss(std::span<const GpuWait> history, const GpuWork& reporter,
                            const char* stage);

// A dispatch that nobody waits for goes to the queue under a number that the GPU writes when it ends.
void note_gpu_work_started(const GpuWork& work, uint64_t number);

// After each fence wait of a dispatch or a batch of draws.
void note_gpu_wait(const GpuWork& work, double ms, bool completed);
// At a call that returned VK_ERROR_DEVICE_LOST. Prints for the first loss of the process only,
// and says whether it did. `last_number` is the newest number that the GPU wrote: the dispatches after
// it never ended, and the first of them, or draws in front of it, is what the GPU was busy with.
bool note_gpu_loss(const GpuWork& reporter, const char* stage, uint64_t last_number = 0);
// While prosper closes, its own submit gate refuses work with the error of a loss, which is none.
void note_submissions_closed(bool closed);
// After it nothing runs, so work that the backend then declines says nothing about its program.
bool gpu_was_lost();

// The newest wait, when it looks like a reset and no loss was reported; empty otherwise. The exit
// report prints it: a run that ends right after the hang never makes the call that returns the loss.
// A later wait that finished quickly proves that the device survived.
std::string suspected_gpu_loss();

void append_gpu_loss_alarm(std::vector<AlarmFiring>&, const WindowSample&);
void reset_gpu_loss_for_test();
}   // namespace prosper::diagnostics::perf
