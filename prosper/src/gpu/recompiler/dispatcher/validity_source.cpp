// validity_source.cpp -- see validity_source.hpp.
#include "gpu/recompiler/dispatcher/validity_source.hpp"

#include <utility>

namespace prosper::gpu::dispatcher {

namespace {
thread_local ValiditySourceScope* g_scope = nullptr;
}

ValiditySourceScope::ValiditySourceScope(ValiditySource source)
    : source_(source), previous_(std::exchange(g_scope, this)) {}

ValiditySourceScope::~ValiditySourceScope() {
    g_scope = previous_;
}

ValiditySourceScope* ValiditySourceScope::active() {
    return g_scope;
}

}   // namespace prosper::gpu::dispatcher
