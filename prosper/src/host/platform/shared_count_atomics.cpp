// Reference counts of std::shared_ptr, where libstdc++ was built without atomic word builtins.
//
// Such a build (the WinLibs MinGW toolchain, GCC 16.1) sends every shared_ptr copy and release to two
// library functions that take ONE process-wide pthread mutex and then add with a plain load and store.
// weak_ptr::lock() does not take that mutex: the header updates the same count with a lock-free
// compare-exchange. Between the plain load and the plain store its update is lost, the count ends one
// too low, and the object is freed while somebody still holds it. The mutex is also a cost: threads
// that copy unrelated pointers wait for each other.
//
// These definitions replace the library's two. They are found first because the static libstdc++ is
// searched after the program's own objects. A toolchain with the builtins defines both inline, so this
// file must be empty there. GCC 16 renamed the macro that says so; GCC 15 and older use the first name.
#include <cstddef>   // defines __GLIBCXX__

#if defined(__GLIBCXX__) && !defined(_GLIBCXX_ATOMIC_BUILTINS) &&                                  \
    !defined(_GLIBCXX_ATOMIC_WORD_BUILTINS)
#include <ext/atomicity.h>

namespace __gnu_cxx {

_Atomic_word __exchange_and_add(volatile _Atomic_word* count, int value) noexcept {
    return __atomic_fetch_add(count, value, __ATOMIC_ACQ_REL);
}

void __atomic_add(volatile _Atomic_word* count, int value) noexcept {
    __atomic_fetch_add(count, value, __ATOMIC_ACQ_REL);
}

}   // namespace __gnu_cxx

#endif
