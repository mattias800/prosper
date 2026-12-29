// thread_local storage for the MinGW GCC toolchain, in place of libgcc's.
//
// GCC on Windows has no native thread_local here: every access calls __emutls_get_address. libgcc's
// version frees a thread's variables in a pthread key destructor, and winpthreads runs those BEFORE
// the thread ends for Windows, which is when the C++ destructors of the same variables run. So each
// thread_local object with a destructor was destroyed in freed memory, and a thread that ended while
// others allocated damaged the heap (0xc0000374, #4078).
//
// This version frees them in a thread-exit callback that comes after the C++ destructors. It is also
// faster: the thread's own block is read from its environment block, not through pthread_getspecific.
//
// It is used because CMakeLists.txt asks the linker for the symbol before libgcc is searched.
// The native-TLS Clang profile does not call it.
#if defined(_WIN32) && defined(__GNUC__) && !defined(__clang__)
#include <windows.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

// What the compiler emits for each thread_local variable: a fixed layout, `index` is ours to fill.
struct Variable {
    size_t size;
    size_t align;
    std::atomic<uintptr_t> index;   // 0 until the first use in the process
    const void* initial;   // null: zero-filled
};
static_assert(sizeof(Variable) == 32);

// One thread's variables, by index - 1.
struct Block {
    uintptr_t capacity;
    void* slots[1];
};

std::atomic<DWORD> g_tls_slot{0};   // slot + 1
std::atomic<uintptr_t> g_variables{0};
SRWLOCK g_lock = SRWLOCK_INIT;

constexpr DWORD kInlineSlots = 64;   // TEB::TlsSlots, at 0x1480

// TlsGetValue clears the thread's last-error value, which code between a failed call and
// GetLastError() must not lose to a mere variable access.
Block* current_block(DWORD slot) {
    if (slot < kInlineSlots) return reinterpret_cast<Block*>(__readgsqword(0x1480 + slot * 8));
    const DWORD error = GetLastError();
    void* block = TlsGetValue(slot);
    SetLastError(error);
    return static_cast<Block*>(block);
}

void* allocate_value(const Variable& v) {
    const size_t align = v.align < sizeof(void*) ? sizeof(void*) : v.align;
    char* raw = static_cast<char*>(std::malloc(v.size + align - 1 + sizeof(void*)));
    if (!raw) std::abort();
    const uintptr_t first = reinterpret_cast<uintptr_t>(raw) + sizeof(void*);
    void* value = reinterpret_cast<void*>((first + align - 1) & ~(uintptr_t{align} - 1));
    static_cast<void**>(value)[-1] = raw;
    if (v.initial)
        std::memcpy(value, v.initial, v.size);
    else
        std::memset(value, 0, v.size);
    return value;
}

// Gives the variable its index, once in the process.
void name_variable(Variable& v) {
    AcquireSRWLockExclusive(&g_lock);
    if (g_tls_slot.load(std::memory_order_relaxed) == 0) {
        const DWORD slot = TlsAlloc();
        if (slot == TLS_OUT_OF_INDEXES) std::abort();
        g_tls_slot.store(slot + 1, std::memory_order_release);
    }
    if (v.index.load(std::memory_order_relaxed) == 0)
        v.index.store(g_variables.fetch_add(1) + 1, std::memory_order_release);
    ReleaseSRWLockExclusive(&g_lock);
}

// This thread's first use of the variable.
[[gnu::noinline]] void* first_use(Variable& v) {
    const DWORD error = GetLastError();
    // The lock only for a variable nobody has used: prosper stops threads wherever they are.
    if (v.index.load(std::memory_order_acquire) == 0) name_variable(v);
    const DWORD slot = g_tls_slot.load(std::memory_order_acquire) - 1;
    const uintptr_t index = v.index.load(std::memory_order_relaxed);
    Block* block = current_block(slot);
    if (!block || block->capacity < index) {
        const uintptr_t old = block ? block->capacity : 0;
        const uintptr_t capacity = index + 32;
        block =
            static_cast<Block*>(std::realloc(block, sizeof(uintptr_t) + capacity * sizeof(void*)));
        if (!block) std::abort();
        std::memset(block->slots + old, 0, (capacity - old) * sizeof(void*));
        block->capacity = capacity;
        TlsSetValue(slot, block);
    }
    void* value = block->slots[index - 1] = allocate_value(v);
    SetLastError(error);
    return value;
}

// Only when a thread ends. At process exit nothing is freed: destructors of statics may still read a
// value.
void NTAPI free_thread_values(void*, DWORD reason, void*) {
    if (reason != DLL_THREAD_DETACH) return;
    const DWORD slot = g_tls_slot.load(std::memory_order_acquire);
    if (!slot) return;
    Block* block = current_block(slot - 1);
    if (!block) return;
    TlsSetValue(slot - 1, nullptr);
    for (uintptr_t i = 0; i < block->capacity; ++i)
        if (block->slots[i]) std::free(static_cast<void**>(block->slots[i])[-1]);
    std::free(block);
}

}   // namespace

extern "C" {

void* __emutls_get_address(void* variable) {
    Variable& v = *static_cast<Variable*>(variable);
    const uintptr_t index = v.index.load(std::memory_order_acquire);
    if (index) [[likely]] {
        const DWORD slot = g_tls_slot.load(std::memory_order_relaxed);
        Block* block = current_block(slot - 1);
        if (block && index <= block->capacity) [[likely]]
            if (void* value = block->slots[index - 1]) [[likely]]
                return value;
    }
    return first_use(v);
}

// Merges the descriptions that several objects give of one `common` variable.
void __emutls_register_common(void* variable, size_t size, size_t align, void* initial) {
    Variable& v = *static_cast<Variable*>(variable);
    if (v.size < size) {
        v.size = size;
        v.initial = nullptr;
    }
    if (v.align < align) v.align = align;
    if (initial && size == v.size) v.initial = initial;
}

// Windows calls these in section order when a thread ends. The C++ destructors are in .CRT$XLB.
[[gnu::section(".CRT$XLY"), gnu::used]] const PIMAGE_TLS_CALLBACK prosper_emutls_callback =
    free_thread_values;

}   // extern "C"

#endif
