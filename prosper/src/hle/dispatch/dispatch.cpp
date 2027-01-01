#include "hle/dispatch/dispatch.hpp"
#include "host/image/boot_program.hpp"   // #1659
#include "diagnostics/perf/perf_ledger.hpp"   // #3891: unimplemented-hle-calls alarm
#include <algorithm>
#include <cstdlib>
#include <unordered_map>
#include <mutex>
#ifdef _WIN32
#include <windows.h>
#endif

namespace prosper {

namespace {
    // `placeholder` marks a deliberately-overridable registration (e.g. hle_graphics' per-NID glog
    // tracing thunks, which a real handler in hle_agc is EXPECTED to replace later). Overwriting a
    // placeholder is intended and not flagged; overwriting a REAL handler with a different fn is the
    // accidental-shadow class (#330) that register_fn records.
    struct Reg {
        HleFn fn;
        std::string name;
        bool placeholder = false;
        HleReturnHook return_hook = nullptr;
        abi::CallSignature signature{};   // #2955: only ever set for a float/double-bearing handler
        GuestThreadWord thread_word = GuestThreadWord::kNone;
        bool guest_abi = false;           // #3246: handler compiled in the guest's own convention
    };
    std::unordered_map<std::string, Reg>& registry() {
        static std::unordered_map<std::string, Reg> r; return r;
    }
    const std::vector<ImportSlot>* g_slots = nullptr;
    NidDb*        g_db  = nullptr;

    // unimplemented-call bookkeeping
    std::vector<uint32_t>            g_order;      // first-seen import indices
    // Call count per import index. A pre-sized VECTOR (not an unordered_map): indexed directly by idx, it
    // never hashes or rehash-allocates on the hot path. The map form crashed inside prosper_on_unimpl on a
    // worker thread (a rehash allocation racing under heavy concurrent unimpl traffic during live render);
    // a fixed vector eliminates that whole class. Sized once from the import table (dispatch_init).
    std::vector<uint64_t>            g_count;      // index -> call count (index-addressed, no alloc after init)
    volatile int*                    g_progress = nullptr;
    // Guards g_order/g_count/g_progress against concurrent worker-thread unimpl calls (many under
    // -force-gfx-direct/guest-fs). The lock is cheap; the state changes are tiny.
    std::mutex                       g_unimpl_mx;

#ifdef _WIN32
    bool executable_guest_address(uint64_t address) {
        // #1659: module range, not the pre-#825 literal (which admitted the DMEM aperture).
        if (!prosper::guest_va_in_module_code(address)) return false;
        MEMORY_BASIC_INFORMATION memory{};
        if (!VirtualQuery((const void*)(uintptr_t)address, &memory, sizeof(memory)) ||
            memory.State != MEM_COMMIT || (memory.Protect & PAGE_GUARD)) return false;
        const DWORD protection = memory.Protect & 0xff;
        return protection == PAGE_EXECUTE || protection == PAGE_EXECUTE_READ ||
               protection == PAGE_EXECUTE_READWRITE || protection == PAGE_EXECUTE_WRITECOPY;
    }

    void format_unimplemented_guest_stack(uint64_t guest_rsp, char* output, size_t capacity) {
        if (!capacity) return;
        output[0] = '-';
        if (capacity > 1) output[1] = '\0';
        else output[0] = '\0';
        if (!guest_rsp || (guest_rsp & 7)) return;
        MEMORY_BASIC_INFORMATION memory{};
        if (!VirtualQuery((const void*)(uintptr_t)guest_rsp, &memory, sizeof(memory)) ||
            memory.State != MEM_COMMIT || (memory.Protect & PAGE_GUARD) ||
            memory.Protect == PAGE_NOACCESS) return;
        const uint64_t region_end = (uint64_t)(uintptr_t)memory.BaseAddress + memory.RegionSize;
        size_t words = (size_t)((region_end - guest_rsp) / sizeof(uint64_t));
        if (words > 256) words = 256;
        const auto* stack = (const uint64_t*)(uintptr_t)guest_rsp;
        size_t used = 0;
        unsigned count = 0;
        for (size_t i = 0; i < words && count < 8; ++i) {
            const uint64_t candidate = stack[i];
            if (!executable_guest_address(candidate)) continue;
            bool duplicate = false;
            for (size_t j = 0; j < i; ++j) duplicate |= stack[j] == candidate;
            if (duplicate) continue;
            const int appended = std::snprintf(output + used, capacity - used,
                                               count ? ",0x%llx" : "0x%llx",
                                               (unsigned long long)candidate);
            if (appended <= 0 || (size_t)appended >= capacity - used) break;
            used += (size_t)appended;
            ++count;
        }
        if (!count) {
            output[0] = '-';
            if (capacity > 1) output[1] = '\0';
        }
    }
#endif
}

void dispatch_set_progress(volatile int* counter) { g_progress = counter; }

void (*g_hwwatch_hook)(uint64_t) = nullptr;   // set by the Linux exec harness (perf HW watchpoints)
void (*g_mb3_arm_hook)(uint64_t) = nullptr;   // #312: set by the Linux exec harness (PROSPER_MB3WATCH)

namespace { std::vector<ShadowedReg>& shadow_list() { static std::vector<ShadowedReg> s; return s; } }

void Hle::register_fn(const std::string& nid, HleFn fn, const char* name,
                      HleReturnHook return_hook) {
    auto& reg = registry();
    auto it = reg.find(nid);
    // A second registration of the same NID with a DIFFERENT handler silently shadows the first
    // (last-write-wins). Record it so a test can flag the real-impl-shadowed-by-stub class (#330) —
    // UNLESS the existing entry is a deliberately-overridable placeholder (that override is intended).
    // A re-registration with the SAME fn (harmless dedup) is not recorded.
    if (it != reg.end() && it->second.fn != fn && !it->second.placeholder)
        shadow_list().push_back({ nid, it->second.name, name ? name : "" });
    reg[nid] = {fn, name ? name : "", false, return_hook, {}, GuestThreadWord::kNone, false};
}
void Hle::register_fn_with_signature(const std::string& nid, HleFn fn, const char* name,
                                     const abi::CallSignature& signature,
                                     HleReturnHook return_hook) {
    register_fn(nid, fn, name, return_hook);
    // Record the signature only when the two conventions actually place it differently. An
    // integer/pointer handler is placed identically by both, so leaving it undeclared keeps the
    // Windows bridge on its historical bytes and makes typed registration a no-op for the ~700
    // handlers that do not involve a float — the property that bounds this change (#2955).
    // A later plain register_fn on the same NID replaces the whole entry and so drops the signature
    // with the handler it described, which is the safe direction: an unknown handler falls back to
    // the fixed integer bridge rather than being placed as though it were the one it displaced. Such
    // an overwrite is already the #330 shadow class and is recorded above.
    if (signature.needs_conversion()) registry()[nid].signature = signature;
}
void Hle::register_guest_abi_fn(const std::string& nid, HleFn fn, const char* name) {
    register_fn(nid, fn, name);
    // Set AFTER register_fn, which rewrites the whole entry. As with a declared signature, a later
    // plain register_fn on the same NID drops the flag along with the handler it described — the safe
    // direction, since an unknown handler is then reached through the converting bridge rather than
    // through a tail-jump that would hand it the guest's frame raw.
    registry()[nid].guest_abi = true;
}
bool Hle::guest_abi_nid(const std::string& nid) {
    auto it = registry().find(nid);
    return it != registry().end() && it->second.guest_abi;
}
abi::CallSignature Hle::signature_of_nid(const std::string& nid) {
    auto it = registry().find(nid);
    return it == registry().end() ? abi::CallSignature{} : it->second.signature;
}
void Hle::register_placeholder(const std::string& nid, HleFn fn, const char* name) {
    // Same as register_fn but marks the entry overridable, so a later real handler replacing it is
    // not flagged as an accidental shadow. Does NOT itself overwrite a real (non-placeholder) entry
    // silently: if one already exists with a different fn, that's still recorded.
    auto& reg = registry();
    auto it = reg.find(nid);
    if (it != reg.end() && it->second.fn != fn && !it->second.placeholder)
        shadow_list().push_back({ nid, it->second.name, name ? name : "" });
    reg[nid] = {fn, name ? name : "", true, nullptr, {}, GuestThreadWord::kNone, false};
}
const std::vector<ShadowedReg>& Hle::shadowed_registrations() { return shadow_list(); }
std::vector<RegisteredFn> Hle::registrations() {
    std::vector<RegisteredFn> out;
    out.reserve(registry().size());
    for (const auto& kv : registry())
        out.push_back({ kv.first, kv.second.name, (const void*)kv.second.fn, kv.second.placeholder,
                        kv.second.signature, kv.second.guest_abi });
    return out;
}
bool Hle::registered(const std::string& nid) {
    return registry().find(nid) != registry().end();
}
const void* Hle::lookup_address(const std::string& nid) {
    auto it = registry().find(nid);
    return it == registry().end() ? nullptr : reinterpret_cast<const void*>(it->second.fn);
}
HleFn Hle::lookup(const std::string& nid) {
    auto it = registry().find(nid);
    if (it == registry().end()) return nullptr;
    if (it->second.guest_abi) {
        // A programming error, not a runtime condition (#3272). Handing the address back would give
        // the caller a pointer whose type describes the wrong calling convention, and on every
        // platform but Windows that compiles and behaves correctly -- so the mistake stays invisible
        // until the MinGW job dereferences a wild pointer. Refuse, loudly, and name the way out.
        //
        // Loud ONCE per NID: this can be reached from a per-import-slot loop, and a message per call
        // would bury the first one. `nullptr` is deliberately NOT the same answer as "unimplemented"
        // in the log, because a caller that only checks for null would otherwise report a registered
        // handler as missing.
        static std::mutex mx;
        static std::unordered_map<std::string, bool> warned;
        bool first = false;
        {
            std::lock_guard<std::mutex> lk(mx);
            first = warned.emplace(nid, true).second;
        }
        if (first)
            fprintf(stderr,
                    "[prosper] Hle::lookup refused %s (%s): it is a guest-ABI handler and HleFn is "
                    "the wrong type for one. Call it with Hle::lookup_guest_abi<R, Args...>(nid), or "
                    "use Hle::lookup_address(nid) if you only need the address.\n",
                    it->second.name.c_str(), nid.c_str());
        return nullptr;
    }
    return it->second.fn;
}
void Hle::set_thread_word(const std::string& nid, GuestThreadWord word) {
    const auto it = registry().find(nid);
    if (it != registry().end()) it->second.thread_word = word;
}
GuestThreadWord Hle::thread_word_of(const std::string& nid) {
    const auto it = registry().find(nid);
    return it == registry().end() ? GuestThreadWord::kNone : it->second.thread_word;
}
HleReturnHook Hle::return_hook_of(const std::string& nid) {
    auto it = registry().find(nid);
    return it == registry().end() ? nullptr : it->second.return_hook;
}
const char* Hle::name_of(const std::string& nid) {
    auto it = registry().find(nid);
    return it == registry().end() ? "" : it->second.name.c_str();
}

void dispatch_init(const std::vector<ImportSlot>* slots, NidDb* db) {
    g_slots = slots; g_db = db;
    // Pre-size the call-count vector to the import table so prosper_on_unimpl never allocates.
    if (slots) { std::lock_guard<std::mutex> lk(g_unimpl_mx); g_count.assign(slots->size(), 0); }
}
void dispatch_grow_slots(const std::vector<ImportSlot>* slots) {
    if (!slots) { std::lock_guard<std::mutex> lk(g_unimpl_mx); g_slots = nullptr; return; }
    // resize(), not assign(): the run is already under way and the counts of the pre-linked slots
    // are live census data. New slots start at zero like every other slot did. Both the pointer and
    // the count vector are published UNDER the lock prosper_on_unimpl reads them under.
    std::lock_guard<std::mutex> lk(g_unimpl_mx);
    g_slots = slots;
    if (g_count.size() < slots->size()) g_count.resize(slots->size(), 0);
}
size_t dispatch_append_slots(std::vector<ImportSlot>* slots, const std::vector<ImportSlot>& add) {
    std::lock_guard<std::mutex> lk(g_unimpl_mx);
    const size_t first = slots->size();
    slots->insert(slots->end(), add.begin(), add.end());
    g_slots = slots;
    if (g_count.size() < slots->size()) g_count.resize(slots->size(), 0);
    return first;
}
void dispatch_rollback_slots(std::vector<ImportSlot>* slots, size_t first_new) {
    std::lock_guard<std::mutex> lk(g_unimpl_mx);
    if (!slots || slots != g_slots || first_new > slots->size() || first_new > g_count.size()) return;
    slots->resize(first_new);
    g_count.resize(first_new);
    g_order.erase(std::remove_if(g_order.begin(), g_order.end(),
                                 [first_new](uint32_t idx) { return idx >= first_new; }),
                  g_order.end());
}
void reset_call_log() { std::lock_guard<std::mutex> lk(g_unimpl_mx); g_order.clear();
                        for (auto& c : g_count) c = 0; }
const std::vector<uint32_t>& call_order() { return g_order; }

extern "C" uint64_t prosper_on_unimpl(uint64_t import_index, uint64_t guest_return,
                                        uint64_t guest_rsp) {
    uint32_t idx = (uint32_t)import_index;
    std::lock_guard<std::mutex> lk(g_unimpl_mx);   // serialize concurrent worker-thread unimpl calls
    if (idx >= g_count.size()) return 0;           // out-of-range import index: ignore (no alloc, no fault)
    uint64_t c = ++g_count[idx];
    // #3891 unimplemented-hle-calls: every call, and the first call of each distinct import.
    prosper::diagnostics::perf::add(prosper::diagnostics::perf::Counter::HleUnimplementedCalls);
    if (c == 1)
        prosper::diagnostics::perf::add(prosper::diagnostics::perf::Counter::HleUnimplementedFirst);
    if (c == 1) {
        g_order.push_back(idx);
        if (g_progress) (*g_progress)++;
        if (g_slots && idx < g_slots->size()) {
            const auto& im = (*g_slots)[idx];
            std::string nm = g_db ? g_db->resolve(im.nid) : std::string();
#ifdef _WIN32
            static const bool trace_stack = getenv("PROSPER_UNIMPL_STACK") != nullptr;
            char guest_stack[224] = "-";
            if (trace_stack)
                format_unimplemented_guest_stack(guest_rsp, guest_stack, sizeof(guest_stack));
            fprintf(stderr, "[prosper] unimplemented: %s::%s%s%s%s tid=%lu caller=0x%llx%s%s  -> returning 0\n",
                    im.lib.c_str(), im.nid.c_str(),
                    nm.empty() ? "" : " [", nm.c_str(), nm.empty() ? "" : "]",
                    (unsigned long)GetCurrentThreadId(), (unsigned long long)guest_return,
                    trace_stack ? " guest-stack=" : "", trace_stack ? guest_stack : "");
#else
            fprintf(stderr, "[prosper] unimplemented: %s::%s%s%s%s  -> returning 0\n",
                    im.lib.c_str(), im.nid.c_str(),
                    nm.empty() ? "" : " [", nm.c_str(), nm.empty() ? "" : "]");
#endif
        }
    }
    return 0; // let the guest proceed so we can discover the next call
}

void dump_call_log(FILE* f) {
    fprintf(f, "\n=== unimplemented Sony calls (first-seen order) ===\n");
    for (uint32_t idx : g_order) {
        const char* lib = "?"; std::string nid, nm;
        if (g_slots && idx < g_slots->size()) {
            lib = (*g_slots)[idx].lib.c_str();
            nid = (*g_slots)[idx].nid;
            if (g_db) nm = g_db->resolve(nid);
        }
        fprintf(f, "  %4u x  %-24s %s%s%s%s\n", (unsigned)g_count[idx], lib,
                nid.c_str(), nm.empty() ? "" : "  [", nm.c_str(), nm.empty() ? "" : "]");
    }
    fprintf(f, "  (%zu distinct unimplemented functions)\n", g_order.size());
    // libSceUlt is registered (hle_ult.cpp) precisely so its calls do NOT land in the deduped table
    // above, which reported one line for 1,005,742 sceUltMutexLock calls. Its own per-call table
    // follows, and prints nothing when the title never touched Ult.
    ult_dump_call_log(f);
}

} // namespace prosper
