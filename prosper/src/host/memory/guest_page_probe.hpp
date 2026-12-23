#pragma once

#include "host/memory/guest_memory_map.hpp"

#include <cstdint>

// "May the guest read or write this page?", asked of the operating system.
namespace prosper::host {

// The operating system says no for a page closed over a kept compute result
// (deferred_guest_result.hpp), and whether it is closed is a second question. A page that opened or
// closed between the two gets both wrong, so no is only an answer when no page changed its
// protection meanwhile. `ask` puts both questions.
template <class Ask>
bool settled_permission(Ask&& ask) {
    for (;;) {
        const uint64_t generation = guest_mapping_generation();
        if (ask()) return true;
        if (generation == guest_mapping_generation()) return false;
    }
}

#ifndef _WIN32
// May the guest read the byte at `at`, and so the rest of its page? Does not touch errno.
bool guest_page_readable(uint64_t at);
#endif

}   // namespace prosper::host
