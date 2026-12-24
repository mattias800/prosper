#include "gpu/recompiler/rdna2_diagnostic_identity.hpp"
#include <string_view>

namespace prosper::gpu {
std::string_view recompile_refusal_identity(std::string_view reason) {
    // Why the retry of a refused program failed too is told for a reader.
    reason = reason.substr(0, reason.find(" retry=arbitrary-placeholders["));
    // The unresolved operand explains the refusal at the same pc; it is not part of its identity,
    // and records made before it was added must still compare equal.
    if (const auto named = reason.rfind(" unresolved=[");
        named != std::string_view::npos && reason.ends_with(']'))
        return reason.substr(0, named);
    const auto at = reason.rfind(" placeholder-roots=[");
    if (at == std::string_view::npos || !reason.ends_with(']')) return reason;
    const auto identity = reason.substr(0, at);
    if (identity.find("fabricated-fresh-mask-source") != std::string_view::npos ||
        identity.find("is fabricated on the back edge") != std::string_view::npos ||
        identity.find("unmodelled-scalar-publication") != std::string_view::npos ||
        identity.find("hard-placeholder-read") != std::string_view::npos)
        return identity;
    return reason;
}
} // namespace prosper::gpu
