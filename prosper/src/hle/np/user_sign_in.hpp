// user_sign_in.hpp — whether the console's one user is signed in to an online account, and who.
//
// These NpManager answers ask here, so they cannot disagree: the state callback, sceNpGetState,
// sceNpHasSignedUp, and the account id, online id, NP id and country getters. The account's age and
// language, the availability checks and everything that needs the service still answer "signed out".
//
// The default is signed OUT. Dragon Quest VII, given a half-faked online user, waited for the online
// service for ever (#306). PROSPER_NP_SIGNED_IN=1 models the other console, a user with an account
// whose service cannot be reached: Monument Valley 3 starts only after it hears SIGNED_IN (#5756).
//
// Ownership is not part of this. Entitlement, add-content and premium answers come from the local
// inventory (hle/service/) and do not read it.
#pragma once

#include <cstdint>
#include <optional>

namespace prosper::np {

bool user_signed_in();

// SCE_NP_STATE_SIGNED_OUT = 1 or SCE_NP_STATE_SIGNED_IN = 2.
int32_t user_sign_in_state();

// The made-up local account. It belongs to nobody: no request ever leaves the machine with it.
constexpr uint64_t kLocalAccountId = 1;
constexpr char kLocalOnlineId[] = "Player";
constexpr char kLocalCountry[] = "us";

// SceNpOnlineId, SceNpId and SceNpCountryCode, PS4-inherited. CONFIDENCE: MED on PS5 being unchanged.
struct NpOnlineId {
    char data[16];
    char term;
    char dummy[3];
};
struct NpId {
    NpOnlineId handle;
    uint8_t opt[8];
    uint8_t reserved[8];
};
struct NpCountryCode {
    char data[2];
    char term;
    char padding[1];
};
static_assert(sizeof(NpOnlineId) == 20 && sizeof(NpId) == 36 && sizeof(NpCountryCode) == 4);

NpOnlineId local_online_id();

// Overrides the switch; nullopt goes back to it.
void set_user_signed_in_for_test(std::optional<bool> signed_in);

}   // namespace prosper::np
