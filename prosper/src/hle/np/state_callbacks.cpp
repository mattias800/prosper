// state_callbacks.cpp — see state_callbacks.hpp.
//
// Evidence for the contracts below:
//  * Guest call sites (Dragon Quest VII Reimagined eboot, read by disassembly):
//    sceNetCtlRegisterCallback(fn, arg, &cid) once at boot, with a writable int for the id;
//    sceNetCtlCheckCallback() once per frame with no arguments;
//    sceNpRegisterStateCallbackA(fn, userdata) whose result is sign-tested (`js` -> failure path)
//    and kept as the callback id. The NpA callback reads (edi=userId, esi=state, rdx=userdata) and
//    branches on state 2 versus 1, so SIGNED_IN=2 and SIGNED_OUT=1; any other value is an error
//    branch for it.
//  * Both libraries are PS4-inherited; the PS5 3.20 library stubs export the same names and NIDs.
//  * Capacities, ids, duplicate handling and error codes: the shipped libSceNetCtl.sprx and
//    libSceNpManager.sprx (no .native variant exists for either), disassembled at the export RVAs
//    cited beside each handler.
#include "hle/np/state_callbacks.hpp"
#include "hle/np/user_sign_in.hpp"

#include "hle/dispatch/callback_fs.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "hle/service/service_trace.hpp"
#include "host/abi/guest_callback.hpp"

#include <cstdio>

namespace prosper::np {

int StateCallbackTable::add(uint64_t fn, uint64_t arg, bool refuse_duplicate) {
    std::lock_guard<std::mutex> lk(mx_);
    if (refuse_duplicate) {
        for (const Slot& s : slots_)
            if (s.used && s.fn == fn) return kDuplicate;
    }
    for (int i = 0; i < kCapacity; ++i) {
        if (slots_[i].used) continue;
        slots_[i] = Slot{true, false, fn, arg};
        return i;
    }
    return kFull;
}

bool StateCallbackTable::remove(int slot) {
    std::lock_guard<std::mutex> lk(mx_);
    if (slot < 0 || slot >= kCapacity || !slots_[slot].used) return false;
    slots_[slot] = Slot{};
    return true;
}

int StateCallbackTable::size() const {
    std::lock_guard<std::mutex> lk(mx_);
    int n = 0;
    for (const Slot& s : slots_) n += s.used ? 1 : 0;
    return n;
}

void StateCallbackTable::clear() {
    std::lock_guard<std::mutex> lk(mx_);
    slots_ = {};
}

namespace {

#define HLE(name)                                                                                  \
    static PROSPER_SYSV_ABI uint64_t name(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3,      \
                                          uint64_t a4, uint64_t a5)

// SCE errors are negative int32 in eax; sign-extend so an int32 and an int64 read both see them.
constexpr uint64_t sce_err(uint32_t code) {
    return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(code)));
}

// ---- libSceNetCtl ------------------------------------------------------------------------------
// The console is network-DISCONNECTED, and that is the single answer sceNetCtlGetState,
// sceNetCtlGetInfo and the callback event below all give. Callback prototype:
// void cb(int eventType, void* arg) -- the module's pump (RVA 0x2680) calls it as
// `mov edi,eventType; mov rsi,[slot+0x10]; call [slot+8]`. SCE_NET_CTL_EVENT_TYPE_DISCONNECTED = 1
// and SCE_NET_CTL_STATE_DISCONNECTED = 0 are PS4-inherited constants. CONFIDENCE: HIGH on the
// contract, MED on the PS5 numeric values of the event and state (the guest's callback was not
// decoded). The error codes and the id contract are read from libSceNetCtl.sprx: HIGH.
// Not modelled: the module's not-initialised answer (0x80412101 when sceNetCtlInit has not run);
// prosper has no NetCtl init state to consult.
constexpr int32_t kNetCtlStateDisconnected = 0;
constexpr uint64_t kNetCtlEventDisconnected = 1;
constexpr uint32_t kNetCtlErrCallbackMax = 0x80412103u;
constexpr uint32_t kNetCtlErrIdNotFound = 0x80412104u;
constexpr uint32_t kNetCtlErrInvalidId = 0x80412105u;
constexpr uint32_t kNetCtlErrInvalidAddr = 0x80412107u;

StateCallbackTable g_netctl_callbacks;
StateCallbackTable g_np_callbacks;

// sceNetCtlRegisterCallback(func, arg, int* cid) -> SCE_OK, writing the callback id to *cid.
// libSceNetCtl.sprx RVA 0x2010: a null func or a null cid is INVALID_ADDR (0x80412107) and registers
// nothing; otherwise the lowest of 8 free slots is taken and its 0-BASED index is the id
// (`xor ecx,ecx` for slot 0 ... `mov ecx,7`, then `mov [r15],ecx`), so the first registration on a
// console gets id 0. All 8 taken is CALLBACK_MAX (0x80412103). No duplicate check: the same func may
// hold several slots.
HLE(netctl_register_callback) {
    svc_log("sceNetCtlRegisterCallback", a0, a1, a2, a3, a4, a5);
    if (!svc_ptrish(a0) || !svc_ptrish(a2)) return sce_err(kNetCtlErrInvalidAddr);
    const int slot = g_netctl_callbacks.add(a0, a1);
    if (slot < 0) return sce_err(kNetCtlErrCallbackMax);
    const int32_t cid = slot;
    if (!svc_write_bytes(a2, &cid, sizeof cid)) {
        g_netctl_callbacks.remove(slot);
        return sce_err(kNetCtlErrInvalidAddr);
    }
    return 0;
}

// sceNetCtlUnregisterCallback(int cid) -> SCE_OK, freeing the slot for a later registration.
// libSceNetCtl.sprx RVA 0x2450: `cmp r14d,7; ja` -- an id outside 0..7 (compared unsigned, so a
// negative one too) is INVALID_ID (0x80412105); an empty slot is ID_NOT_FOUND (0x80412104).
HLE(netctl_unregister_callback) {
    svc_log("sceNetCtlUnregisterCallback", a0, a1, a2, a3, a4, a5);
    const uint32_t cid = static_cast<uint32_t>(a0);
    if (cid >= static_cast<uint32_t>(StateCallbackTable::kCapacity))
        return sce_err(kNetCtlErrInvalidId);
    if (!g_netctl_callbacks.remove(static_cast<int>(cid))) return sce_err(kNetCtlErrIdNotFound);
    return 0;
}

HLE(netctl_get_state) {
    svc_log("sceNetCtlGetState", a0, a1, a2, a3, a4, a5);
    if (!svc_ptrish(a0)) return sce_err(kNetCtlErrInvalidAddr);
    const int32_t state = kNetCtlStateDisconnected;
    if (!svc_write_bytes(a0, &state, sizeof state)) return sce_err(kNetCtlErrInvalidAddr);
    return 0;
}

// sceNetCtlCheckCallback(): runs on the caller's thread and delivers each registration its pending
// state event. A console with no link still owes the initial DISCONNECTED event.
extern "C" uint64_t prosper_netctl_check_callback_c(uint64_t a0, uint64_t a1, uint64_t a2,
                                                    uint64_t a3, uint64_t a4, uint64_t a5,
                                                    uint64_t entry_rsp) {
    svc_log("sceNetCtlCheckCallback", a0, a1, a2, a3, a4, a5);
    const uint64_t gfs = callback_guest_fs_from_entry_stack(entry_rsp);
    const int n = g_netctl_callbacks.pump([&](uint64_t fn, uint64_t arg) {
        call_guest_callback(fn, kNetCtlEventDisconnected, arg, 0, gfs);
    });
    // Log only after the host %fs is back: host libc reads %fs-based TLS.
    if (n) std::fprintf(stderr, "[svc] NetCtl state callback DELIVERED x%d (DISCONNECTED)\n", n);
    return 0;
}
PROSPER_HLE_ENTRY_WITH_GUEST_FS(prosper_netctl_check_callback_entry,
                                prosper_netctl_check_callback_c)

// ---- libSceNpManager ---------------------------------------------------------------------------
// Callback-A prototype: void cb(int32 userId, int32 state, void* userdata); SCE_NP_STATE_UNKNOWN=0,
// SIGNED_OUT=1, SIGNED_IN=2 (the guest above branches on exactly 1 and 2). The one user
// the console models is the initial user (id 1); user_sign_in.hpp says whether it is signed in, by
// default not. CONFIDENCE: HIGH.
// The error codes and id contract below are read from libSceNpManager.sprx. CONFIDENCE: HIGH.
// Not modelled: the module's 0x80550002 refusal when its own readiness check fails (the call at
// RVA 0x15597 / 0x15b22); prosper's NpManager is always ready.
constexpr uint32_t kNpErrInvalidArgument = 0x80550003u;
constexpr uint32_t kNpErrCallbackAlreadyRegistered = 0x80550008u;
constexpr uint32_t kNpErrCallbackNotRegistered = 0x80550009u;
constexpr uint32_t kNpErrInvalidCallbackId = 0x80550015u;
constexpr uint32_t kNpErrCallbackMax = 0x8055001Du;
constexpr uint64_t kNpInitialUserId = 1;

// sceNpRegisterStateCallbackA(func, userdata) -> callback id (> 0), or a negative SCE error.
// libSceNpManager.sprx RVA 0x15580: a null func is INVALID_ARGUMENT (0x80550003); a func already in
// any of the 8 slots is ALREADY_REGISTERED (0x80550008), checked before fullness; all 8 taken is
// CALLBACK_MAX (0x8055001D). Otherwise the lowest free slot is taken, marked pending
// (`mov byte [slot+0x10],1`, the "owed one delivery" this table models), and slot+1 is returned
// (`inc r12d`), so ids run 1..8.
HLE(np_register_state_callback_a) {
    svc_log("sceNpRegisterStateCallbackA", a0, a1, a2, a3, a4, a5);
    if (!a0) return sce_err(kNpErrInvalidArgument);
    const int slot = g_np_callbacks.add(a0, a1, /*refuse_duplicate=*/true);
    if (slot == StateCallbackTable::kDuplicate) return sce_err(kNpErrCallbackAlreadyRegistered);
    if (slot < 0) return sce_err(kNpErrCallbackMax);
    return static_cast<uint64_t>(slot) + 1;
}

// sceNpUnregisterStateCallbackA(int id) -> SCE_OK, freeing the slot.
// libSceNpManager.sprx RVA 0x15b10: `dec r14d; cmp r14d,7; jbe` -- an id outside 1..8 (0 and
// negatives included, by the unsigned compare) is 0x80550015; an empty slot is
// CALLBACK_NOT_REGISTERED (0x80550009).
HLE(np_unregister_state_callback_a) {
    svc_log("sceNpUnregisterStateCallbackA", a0, a1, a2, a3, a4, a5);
    const uint32_t slot = static_cast<uint32_t>(a0) - 1u;
    if (slot >= static_cast<uint32_t>(StateCallbackTable::kCapacity))
        return sce_err(kNpErrInvalidCallbackId);
    if (!g_np_callbacks.remove(static_cast<int>(slot))) return sce_err(kNpErrCallbackNotRegistered);
    return 0;
}

extern "C" uint64_t prosper_np_check_callback_c(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3,
                                                uint64_t a4, uint64_t a5, uint64_t entry_rsp) {
    svc_log("sceNpCheckCallback", a0, a1, a2, a3, a4, a5);
    const uint64_t gfs = callback_guest_fs_from_entry_stack(entry_rsp);
    const uint64_t state = static_cast<uint64_t>(user_sign_in_state());
    const int n = g_np_callbacks.pump([&](uint64_t fn, uint64_t arg) {
        call_guest_callback(fn, kNpInitialUserId, state, arg, gfs);
    });
    if (n)
        std::fprintf(stderr, "[svc] Np state callback DELIVERED x%d (%s)\n", n,
                     state == 2 ? "SIGNED_IN" : "SIGNED_OUT");
    return 0;
}
PROSPER_HLE_ENTRY_WITH_GUEST_FS(prosper_np_check_callback_entry, prosper_np_check_callback_c)

#undef HLE

}   // namespace

void register_state_callbacks_hle() {
    auto reg = [](const char* name, HleFn fn) { Hle::register_fn(nid_hash(name), fn, name); };
    reg("sceNetCtlRegisterCallback",
        reinterpret_cast<HleFn>(netctl_register_callback));   // UJ+Z7Q+4ck0
    reg("sceNetCtlUnregisterCallback",
        reinterpret_cast<HleFn>(netctl_unregister_callback));   // Rqm2OnZMCz0
    reg("sceNetCtlCheckCallback",
        reinterpret_cast<HleFn>(prosper_netctl_check_callback_entry));   // iQw3iQPhvUQ
    reg("sceNetCtlGetState", reinterpret_cast<HleFn>(netctl_get_state));   // uBPlr0lbuiI
    reg("sceNpRegisterStateCallbackA",
        reinterpret_cast<HleFn>(np_register_state_callback_a));   // qQJfO8HAiaY
    reg("sceNpUnregisterStateCallbackA",
        reinterpret_cast<HleFn>(np_unregister_state_callback_a));   // M3wFXbYQtAA
    reg("sceNpCheckCallback",
        reinterpret_cast<HleFn>(prosper_np_check_callback_entry));   // 3Zl8BePTh9Y
}

void reset_state_callbacks_for_test() {
    g_netctl_callbacks.clear();
    g_np_callbacks.clear();
}

}   // namespace prosper::np
