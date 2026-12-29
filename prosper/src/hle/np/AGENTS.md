# `np` — the online account, network and trophy libraries

One honest, consistent answer to "is this console online and signed in?", which is **no**.

`user_sign_in.hpp` holds the sign-in half of that answer. `PROSPER_NP_SIGNED_IN=1` changes it to a
user with a local account whose online service cannot be reached (#5756: *Monument Valley 3* waits
for such a user for ever). An answer that states the sign-in or names the account asks there. An
answer about ownership or premium must not.

- `np` — libSceNpManager (sign-in state and its callbacks), libSceNpTrophy2, libSceNetCtl,
  libSceNpUniversalDataSystem, libSceShare / libSceGameLiveStreaming, and libSceSigninDialog —
  the system sign-in prompt a signed-out console raises, which ends dismissed (#3784). Split out
  of `hle/service/hle_service.cpp` in #3735.

The libraries are together because they answer one question between them and must not disagree: a
title that reads SIGNED_OUT from NpManager and then gets a connected state from NetCtl takes a path
no real console produces. NetCtl is here rather than in `hle/net/` for the same reason — it shares
the guest-callback delivery discipline with the Np state callbacks, and `hle/net/` is about HTTP.

## What is deliberately NOT here

- **libSceNpEntitlementAccess and libSceGameUpdate** stay with app content in `hle/service/`. They
  answer whether add-on content is owned, from the **same local inventory** `hle_addcontent.cpp`
  reads. The charter requires the same question to be answered the same way through every library
  exposing it — #1873 is the case where `sceAppContentAppParamGetInt` and
  `sceNpEntitlementAccessGetSkuFlag` disagreed and the answer depended on which library the guest
  asked through. Keeping them in one file is what stops that reappearing.
- **sceNpGameIntent** stays with the system service. The intent is *delivered* through the
  system-service event queue — `s_sysservice_receiveevent` reads `g_gameintent_*` — so the two are
  one mechanism, not two libraries that happen to share a prefix.

Both boundaries are about behaviour, not convenience: each was measured as real coupling before it
was drawn.

## The guest-callback discipline

The NetCtl and NpManager state callbacks live in `state_callbacks.cpp` and are **portable**: a
`StateCallbackTable` records registrations, each owed one delivery of the state the library's other
entry points report (offline, signed out), and the pump (`sceNetCtlCheckCallback`,
`sceNpCheckCallback`) delivers on the caller's thread. Slot count, id base, duplicate rule and
error codes follow the shipped `libSceNetCtl.sprx` and `libSceNpManager.sprx` (8 slots each;
NetCtl ids are 0-based, Np ids 1-based; NpManager refuses a function already registered), with
the module RVAs cited in the code. How a guest function is actually entered
is per host and lives in `src/host/abi/guest_callback.*` -- the guest `%fs` restore on Linux/macOS,
the System V call trampoline on Windows -- so nothing here carries a platform `#if`. These exports
used to be registered on POSIX only, which left a Windows title's boot-time registration answering
`0` over an unwritten callback id.

## Registration

`register_np_hle()`, declared in `hle/dispatch/dispatch.hpp` and called by
`register_builtin_hle()`; it also calls `np::register_state_callbacks_hle()`.
Every handler stays `static` to this file, including its own `s_np_ok` success stub — that per-file
copy is why the split needed nothing promoted.

A test calling `register_service_hle()` directly will not see these NIDs; prefer
`register_builtin_hle()`.
