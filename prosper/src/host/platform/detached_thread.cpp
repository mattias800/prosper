// detached_thread.cpp: see detached_thread.hpp for why the thread must be CREATED detached (#5630).
#include "host/platform/detached_thread.hpp"

#include <pthread.h>

#include <memory>
#include <system_error>
#include <utility>

namespace prosper::host {
namespace {

void* run_detached(void* opaque) noexcept {
    const std::unique_ptr<std::function<void()>> body(static_cast<std::function<void()>*>(opaque));
    (*body)();
    return nullptr;
}

}   // namespace

void start_detached_thread(std::function<void()> body) {
    auto owned = std::make_unique<std::function<void()>>(std::move(body));
    pthread_attr_t attr;
    int rc = pthread_attr_init(&attr);
    if (rc == 0) {
        rc = pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        pthread_t thread{};
        if (rc == 0) rc = pthread_create(&thread, &attr, run_detached, owned.get());
        pthread_attr_destroy(&attr);
    }
    if (rc != 0) throw std::system_error(rc, std::generic_category(), "start_detached_thread");
    // The new thread owns it now.
    static_cast<void>(owned.release());   // NOLINT(bugprone-unused-return-value)
}

}   // namespace prosper::host
