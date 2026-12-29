# `fs` — the guest's filesystem and its save data

Two subjects that share a root: what the guest reads and writes through file descriptors, and the
save data the platform layers on top of it.

- `hle_file` — the POSIX and `sceKernel*` file surface, with the guest mount table (`/app0`,
  `/temp0`, `/savedata0`, `/download0`). The largest thing here and still per-platform in one
  file; see the note below.
- `guest_fopen_mode` — the guest's `fopen` mode grammar (Dinkumware `_Foprep`, read from the
  shipped libc.prx), re-spelled for the host C library; on Windows a verbatim mode opened guest
  binary files in text mode. Only titles that ship no libc.prx reach it.
- `guest_path_lexical` — the path resolver's lexical normalization, mount-boundary and dot-component
  helpers. They do no host I/O and own no mount state; mapping and namespace policy stay in
  `hle_file.cpp`. The private header declares the shared helpers without inline bodies.
- `guest_devices` — the device nodes the guest namespace serves itself: `/dev/urandom` and
  `/dev/random`, read by every IL2CPP title's crypto provider. Reads come from the host CSPRNG on a
  descriptor backed by the host null device; the guest's spelling never reaches the host. Nothing
  else under `/dev` is served.
- `guest_sync` — the POSIX descriptor-free durability barrier, bounded to retained guest
  storage filesystems. Private filesystem handles outlive guest closes and save unmounts;
  writable guest stdio is flushed first.
- `save_paths` — where a title's saves live on the host, per title id (#2734).
- `save_param` — the save's parameter block, the metadata a title attaches to a slot (#2786).
- `save_capacity` — a save's allocation (the blocks its creating mount asked for) and how much of it
  its files use, for `sceSaveDataGetMountInfo` (#3654). The accounting rule and how sure each part is
  are in its header; the records live in a dot-directory beside the saves, never inside one.
- `savedata` — libSceSaveData and libSceSaveDataDialog: mounts, transaction resources, the
  save-data memory API, the two umount entry points, and SetParam/GetParam. Split out of
  `hle/service/hle_service.cpp` in #3735, into the folder that already held the two helpers above.

## What belongs here

A Sony library whose subject is a file or a save. libScePlayGo is **not** here even though it
answers questions about installed content — it is about *distribution*, not storage, and it stays
with app content in `hle/service/`.

## The thing to know before editing `hle_file.cpp`

It is ~4,500 lines of which roughly a fifth is behind an inactive `#if` on any one platform, so an
AST tool reading it on Linux is answering about four fifths of the file. Splitting it per platform
(`*_linux.cpp` / `*_win.cpp` beside a shared header) is tracked separately; until then, check which
arm you are reading.

## Guest paths never reach the host unmapped

Every path-taking entry point resolves its guest path through `resolve_guest()` in `hle_file.cpp`,
and only a mapped result carries a host path. A path no served mount owns — an absolute path
outside the mounts, a relative path, `/app0` before a root is set, `/savedata0` with no save
mounted — is answered from the guest namespace model (EROFS for a root-level create/remove/rename,
ENOENT otherwise) and never touches the host (#4782). The served device nodes (`guest_devices`) are
the one exception to "nothing exists outside the mounts", and they have no host path either. A new entry point takes a `GuestPath`, checks
`mapped()`, and only then calls the host; `resolve_guest_path()` is the same rule for code outside
this file and returns an empty string for an unmapped path. A test fixture is reached through
`/app0` rooted at its scratch directory, never by its host path.

## Registration

Each library file owns a `register_<lib>_hle()` that `register_builtin_hle()` calls, declared in
`hle/dispatch/dispatch.hpp`. That keeps every handler `static` to the file implementing it.

**A test that calls `register_service_hle()` directly will not see these NIDs.** Two did, and both
had to be corrected when the split landed — `test_psml_unimplemented` and
`test_savedata_event_drain`. Prefer `register_builtin_hle()` in a new test unless you specifically
mean one library.

`save_search` decides which saves `sceSaveDataDirNameSearch` reports and in what order. The name in the
search condition is a pattern (`%` any run, `_` one character), not a literal name.
