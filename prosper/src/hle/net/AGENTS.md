# `src/hle/net` — Sony networking libraries

Reimplementations of the PS5 networking libraries that prosper answers itself. Today that is
**libSceHttp** (`hle_http.cpp`): the URI helper family, the local object graph (library contexts,
templates, connections, requests) and the request path -- split between what is answerable offline
and what has to fail honestly, per the policy below. **libSceHttp2** (`hle_http2.cpp`): the whole
v2 library, split the same way, between a local object graph (contexts, templates, requests, cookie
boxes, and the settings recorded on them) and an honest offline failure on everything from
`sceHttp2SendRequest` onwards. **libSceNet** (`hle_net.cpp`): the socket layer underneath both,
split the same way -- byte-order helpers and AF_INET/AF_INET6 text conversion computed for real, a
local socket-id table, and an honest offline failure on every operation that would move a packet. It
also covers the epoll set (local ids; a wait answers 0 events after a bounded sleep), the resolver
(local ids with a real create/destroy lifecycle; a lookup fails with ENETUNREACH), and the hardware
introspection calls (refused rather than fabricated). **libSceRudp** (`hle_rudp.cpp`): the
reliable-UDP setup calls, acknowledged with nothing stored; `sceRudpInit` is not yet modelled.
**libScePosix's BSD sockets** (`hle_posix_socket.cpp`) are real descriptors that reach this machine only:
a guest that connects to itself gets a working pair (that is how libcurl and libevent wake a thread),
and another address answers ENETUNREACH.

## The policy this folder exists to hold

**prosper has no network, and acquiring one is not the plan.** That makes the interesting question
per entry point *"is this answerable from local state?"* rather than *"can we connect?"* — and the
two halves of the answer are both obligations:

- **Anything computable offline is implemented, not stubbed.** The URI helpers are ordinary string
  code; there is no network anywhere in parsing or rebuilding a URI, so leaving them to the
  dispatcher is a false success rather than a limitation. Same for id lifecycles: a template really
  is allocated locally, so it gets a real id from a real table.
- **Anything that genuinely needs a network answer must FAIL, and fail loudly.** The dispatcher's
  unregistered default is `0`, which is `SCE_OK` — so an unregistered send path reports that a
  request nobody sent succeeded, and a response getter reports success while writing nothing to its
  out-parameters. That is the specific shape that crashes callers (#2894), and it is worse than a
  reported error, because the guest's own error handling never runs.

Registering a NID can therefore be worse than leaving it unregistered, and the deciding question is
what the guest does with the *value*. An **id**-returning contract must never answer `0` — that is a
plausible-looking handle the guest will carry into later calls — and must never answer a
zero-extended error either; sign-extend so `int32` and `int64` reads both see it as negative. An
**SCE_OK-or-error** contract keeps the 32-bit form the library returns in `eax`. Both conventions
live in `hle_http.cpp` with comments saying which is which.

## Where the evidence comes from

Contracts here are read off the shipped modules rather than guessed. `<DUMP_ROOT>/sprx/` carries
`libSceHttp.sprx`, `libSceHttp2.sprx`, `libSceNet.sprx` and `libSceRudp.sprx` as **plain ELF** — nothing is decrypted to read them — so
argument shapes, per-component length caps, emission order and error constants can be derived
directly, and a claim in this folder should cite the offset it came from. Two facts worth not
re-deriving: **libSceHttp2's error facility is `0x817b____`, not v1's `0x8043____`** (the low code
bytes are shared, so the v1 constants are not reusable across the two), and on a connect failure the
library propagates the **raw libSceNet error**, encoded `0x80410100 | BSD errno`. See #2894.
That encoding belongs to libSceNet, not to either HTTP library, and lives in `sce_net_errors.hpp`
(#3545): take a constant from there rather than writing a `0x8041____` literal at a call site.

## The boundary against its siblings

This folder is smaller than "prosper's networking" — several networking surfaces are answered
elsewhere, and looking for them here is the mistake to avoid:

- **`sceNetCtlGetState`, `sceNetPoolCreate`, `sceSslInit` and the rest of the NetCtl/NP service
  surface live in `../service/hle_service.cpp`**, not here. `sceHttp2Init` used to be on that list
  and is not any more (#2894): it moved into `hle_http2.cpp` with the rest of its library, because
  the context id it returns has to be a slot that `sceHttp2CreateTemplate` can validate against.
- Answers must not contradict each other across that boundary. prosper already tells the guest it
  is offline there — `sceNetCtlGetState` writes `SCE_NET_CTL_STATE_DISCONNECTED` and
  `sceNetCtlGetInfo` returns `SCE_NET_CTL_ERROR_NOT_CONNECTED` (`hle_service.cpp:4795`, `:4830`) —
  so an HTTP layer that reported a successful request would be telling the same guest two
  incompatible things.

New Sony networking libraries that prosper answers itself belong here, one file per library.
