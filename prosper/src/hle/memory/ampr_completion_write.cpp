// ampr_completion_write.cpp: the word that a guest polls to learn that its file reads are done.
//
// sceAmprCommandBufferWriteAddressOnCompletion(cb, uint64_t* address, uint64_t value) is the name under
// which later SDKs have j0+3uJMxYJY, whose contract stands at k_ampr_write_address in
// hle_kernel_mem.cpp. Judgment sets the word to 0, appends its reads and a write of 1, submits, and
// asks each frame whether the word is 1. Without this write it stayed black for good.
#include "hle/dispatch/dispatch.hpp"
#include "hle/memory/ampr_command_buffer_internal.hpp"

namespace prosper {
namespace {
// The guest reserves what the measure function says, so the two must agree. 0x20 is what the other
// completion command takes in this SDK; the length of this one was not seen. CONFIDENCE: MED.
constexpr uint64_t kCommandBytes = 0x20;

PROSPER_SYSV_ABI uint64_t measure_write_address(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                                uint64_t) {
    return kCommandBytes;
}

PROSPER_SYSV_ABI uint64_t write_address(uint64_t cb, uint64_t address, uint64_t value, uint64_t,
                                        uint64_t, uint64_t) {
    prosper_ampr_advance(cb, kCommandBytes);
    static const HleFn write = Hle::lookup("j0+3uJMxYJY");
    return write(cb, address, value, 0, 0, 0);
}
}   // namespace

void register_ampr_completion_write_hle() {
    Hle::register_fn("sJXyWHjP-F8", static_cast<HleFn>(write_address),
                     "sceAmprCommandBufferWriteAddressOnCompletion");
    Hle::register_fn("C+IEj+BsAFM", static_cast<HleFn>(measure_write_address),
                     "sceAmprMeasureCommandSizeWriteAddressOnCompletion");
}
}   // namespace prosper
