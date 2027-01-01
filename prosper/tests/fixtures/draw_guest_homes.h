// draw_guest_homes.h -- compute results kept outside guest memory that the draws being recorded read
// from the guest's own pages. The GPU copies them there right ahead of the batch; for a batch that has
// no completion number the CPU does it, before the batch is submitted.
//
// A result cannot appear behind these pages in between: the executor submits the draws before it runs
// the next dispatch.
//
// Same-TU companion of render_runner.h, included inside prosper::test.
#pragma once

class DrawGuestHomes {
public:
    void add(prosper::gpu::GuestMemoryImport& memory, uint64_t address, uint64_t bytes) {
        if (!prosper::host::guest_pages_hide_results(address, bytes)) return;
        const std::scoped_lock lock(mutex_);
        needed_.add(memory, address, bytes, false);
    }
    // A draw that loads by address may read any of guest memory.
    void add_all(prosper::gpu::GuestMemoryImport& memory) {
        if (!prosper::host::guest_results_may_be_hidden()) return;
        const std::scoped_lock lock(mutex_);
        needed_.add_all(memory);
    }
    bool empty() {
        const std::scoped_lock lock(mutex_);
        return needed_.empty();
    }
    void bring_home_by_cpu() {
        const std::scoped_lock lock(mutex_);
        needed_.bring_home_by_cpu();
    }
    // See GuestPagesNeeded: the submit as `number` has to follow at once.
    bool record(VkCommandBuffer command, uint32_t number,
                std::vector<std::shared_ptr<void>>& owners) {
        const std::scoped_lock lock(mutex_);
        return needed_.record(command, number, owners);
    }
    void submitted(bool succeeded) {
        const std::scoped_lock lock(mutex_);
        needed_.submitted(succeeded);
    }

private:
    friend DrawGuestHomes& draw_guest_homes();
    DrawGuestHomes() { needed_.begin(true); }
    std::mutex mutex_;
    prosper::frontend::GuestPagesNeeded needed_{prosper::host::GuestResultReader::Graphics};
};
inline DrawGuestHomes& draw_guest_homes() {
    static DrawGuestHomes& homes = *new DrawGuestHomes();   // outlives every batch
    return homes;
}
