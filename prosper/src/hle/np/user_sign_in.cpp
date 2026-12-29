// user_sign_in.cpp — see user_sign_in.hpp.
#include "hle/np/user_sign_in.hpp"

#include "diagnostics/env_cache.hpp"

#include <cstring>

namespace prosper::np {

namespace {
std::optional<bool> g_override;
}

bool user_signed_in() {
    if (g_override) return *g_override;
    const char* value = PROSPER_ENV_VALUE("PROSPER_NP_SIGNED_IN");
    return value && std::strcmp(value, "1") == 0;
}

int32_t user_sign_in_state() {
    return user_signed_in() ? 2 : 1;
}

NpOnlineId local_online_id() {
    NpOnlineId id{};
    std::memcpy(id.data, kLocalOnlineId, sizeof kLocalOnlineId - 1);
    return id;
}

void set_user_signed_in_for_test(std::optional<bool> signed_in) {
    g_override = signed_in;
}

}   // namespace prosper::np
