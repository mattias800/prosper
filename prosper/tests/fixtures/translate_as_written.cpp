// translate_as_written.cpp -- linked into the tests of PROSPER_ROUTE_REFUSAL_TESTS
// (cmake/ProsperGTest.cmake): a refused program is not tried again without its unused scalar work.
#include "gpu/recompiler/unused_scalars.hpp"

namespace {
[[maybe_unused]] const bool as_written = [] noexcept {
    prosper::gpu::translate_programs_as_written();
    return true;
}();
}   // namespace
