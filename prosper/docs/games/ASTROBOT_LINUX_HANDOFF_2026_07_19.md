---
kind: investigation
status: current
---

# Astro Bot native-Linux graphics handoff (2026-07-19)

> **Draft handoff — documentation only. Do not merge yet.** Tracks #1054 and continues the visual
> correctness work after #825. The functional PC-relative scalar-table fix still belongs on this branch.

This document hands the active Astro Bot (`PPSA21564`) graphics investigation from the Windows/WSL
host to a native Linux development machine. It records the exact merged frontier, the currently proven
failure, local-only evidence, dead ends and diagnostic caveats, a concrete implementation direction,
and the acceptance checks for the real goal.

The active focused tracker item is [#1054](https://github.com/mattias800/ps5ys/issues/1054). The
historical umbrella [#825](https://github.com/mattias800/ps5ys/issues/825) is closed because control-flow
progression through the first-level hub was achieved on Linux and Windows. That closure did **not** mean
the native title graphics were complete. The current goal is stricter: obtain genuine nonblack Astro
graphics from the normal Linux headless renderer, then validate the Linux app and cross-check Windows
headless/app behavior.

## Executive status

- Start from remote `master`. At final handoff publication it is
  `9d3c02e3eef467345e72ce2b391ad572d411ad02`, including PR #1030 plus the subsequently merged
  compute-shader and AudioIn work in PRs #1053 and #1055.
- The handoff branch is `fix/issue-1054-astro-pcrel`. It is already pushed and claimed on #1054.
- Astro reaches `title_controller_ship` and the title level starts on the established Linux diagnostic
  route. Guest execution, input scripting, VideoOut flips, and substantial GPU submission all advance.
- The current raw/composited headless title captures are still entirely black. This is not a screenshot
  timing problem: manifests show thousands of presents and hundreds of composited frame publications
  while every pixel remains black.
- PR #1030 removed the immediately preceding pixel-shader resource failure at PC 137. The main title PS
  `0x5002af200` now reaches PC 221 and rejects `s_getpc_b64 s[0:1]`.
- PC 221 is **not** an indirect branch. It is the first of six compiler-generated constructions of the
  same PC-relative 64-byte scalar constant buffer. The table is loaded with
  `s_buffer_load_dwordx4` using a dynamically computed scalar byte offset.
- A live `/proc/<pid>/mem` probe proves that the table begins at `code + 0x15f0`, 20 bytes after the
  reported instruction blob ends at `code + 0x15dc`. The 64-byte payload is present and readable in the
  guest mapping.
- prosper already folds the analogous PC-relative **MUBUF** embedded-table idiom and already retains its
  proven post-`s_endpgm` tail in shader cache keys. It does not recognize or fold this **SMEM scalar
  buffer-load** form. Extending that narrowly proven mechanism is the next implementation, not adding a
  generic `s_getpc_b64` no-op.
- No functional #1054 fix has been written on this branch yet. This draft is deliberately a handoff,
  not a claim that the shader or black output is fixed.

## Repository and coordination state

At the time this handoff was written:

- `origin/master`: `9d3c02e` (`Merge pull request #1055 ... audioin-core`)
- active branch: `fix/issue-1054-astro-pcrel`
- active issue: #1054, labeled `bug`, `area:infra`, `in-progress`, and `agent:astro-title`
- no other open PR carries the `agent:astro-title` label
- open PR #1052 (`perf(executor): reuse analyzed shader content hashes`) is green and clean, and touches:
  - `prosper/src/gpu/execute/gpu_executor.cpp`
  - `prosper/tests/gpu/execute/test_shader_recompile_cache.cpp`

The branch was rebased onto that exact master tip immediately before publication. Fetch again before
editing because this repository moves frequently. If #1052 has merged, rebase the handoff branch and
inspect its cache-key/span changes before implementing #1054. The expected core #1054 work is mostly in
`rdna2_to_spirv.cpp`, but cache-span regression coverage naturally overlaps
`test_shader_recompile_cache.cpp`.

Do not create a duplicate issue or branch. Continue #1054 on this branch and update the existing draft
PR. This repository is an agent project; the owner explicitly requested that agents not request reviews
from real people. Perform exact-head author verification and use CI, focused negative controls, and
programmatic image evidence. Keep the PR draft until it contains a real fix and its required renderer
verification.

## What is already working

The original #825 bring-up is extensive and should not be restarted:

- SELF/ELF load and linking, guest `main`, worker threads, fibers, VideoOut, input, save data, and the
  native ASOBI engine boot path work far beyond the issue's original fiber crash.
- PR #837 reached the loading screen.
- PR #842 advanced through title/world-map control flow.
- PR #852 reached the title with native Windows video.
- PR #876 established scripted Linux and Windows progression through the first-level hub.
- PRs #922 and #961 restored/rendered the opening video surface.
- PR #884 fixed Windows directory enumeration needed by Astro cinematics.
- PR #970 fixed compute raw-buffer provenance across CFG joins for the Astro title path.
- PR #1023 implemented the RDNA2 unsigned-byte conversion operations exposed by Astro.
- PR #1030 recovered direct scalar-buffer resources, removing the title PS's PC 137 rejection.
- The wider RDNA2 audit in PR #889 and subsequent shader fixes are on master. Treat current code and
  the AMD RDNA 2 ISA guide as authoritative; do not revive old assumptions from pre-audit logs.

The route documentation and committed app screenshots are in:

- `scripts/astrobot/README.md`
- `scripts/astrobot/reach-first-level.pad`
- `scripts/astrobot/reach-first-level-windows.pad`
- `docs/screenshots/issue-825-astrobot-linux-sony-presents.webp`
- `docs/screenshots/issue-825-astrobot-windows-sony-presents.webp`
- `docs/screenshots/issue-825-astrobot-windows-title.webp`

Those screenshots prove frontend/video/control-flow milestones. They do not prove that the current
headless title render is correct.

## Current proven rendering failure

The strongest exact-head diagnostic for PR #1030 used:

```sh
PROSPER_GUEST_ARGS=-force-gfx-direct \
PROSPER_NO_COMPUTE=1 \
PROSPER_AVP_SYNTH_FRAMES=120 \
PROSPER_PAD_SCRIPT=@scripts/astrobot/reach-first-level.pad \
PROSPER_PAD_SCRIPT_LOG=1 \
PROSPER_DBG=1 \
PROSPER_RENDER_SCALE=4 \
  ./build-linux/screenshot /path/to/PPSA21564-app0 \
    --output-dir /path/to/output --count 1 --seconds 1 --warmup-seconds 78
```

This was a **control-flow/shader diagnostic only**:

- `PROSPER_NO_COMPUTE=1` deliberately disables guest compute.
- `PROSPER_AVP_SYNTH_FRAMES=120` is synthetic video, not decoder acceptance.
- `PROSPER_RENDER_SCALE=4` reduces resolution.

It reached:

```text
LevelDocument Loaded: title_controller_ship [title]
GAME: Level has started: title_controller_ship
```

and recorded:

- present count: 3995
- PC 137 rejects for title PS `0x5002af200`: 0
- PC 221 rejects for that PS: 6
- PC 221 word: `0xbe801f00` (`s_getpc_b64 s[0:1]`)
- screenshot source: `raw_scanout`
- `source_seq=3995`, `frame_seq=0`
- `distinct_rgb_colors=1`, `nonblack_rgb_pixels=0`
- CRC32 `08ed2210` (black 3840x2160 scanout)

The earlier 60-image Linux run is also useful evidence. It began with raw scanout samples and later
published composited frames. Its summary reported:

- 60/60 requested images saved
- 60 distinct source publications
- 57 rendered/composited samples
- maximum composited `frame_seq=621`
- maximum present count 5551
- all retained frames black (`nonblack_rgb_pixels=0`, one distinct RGB color)
- pixel content remained identical for the final 56.14 seconds

Therefore the black result is not explained by a dead flip loop or by sampling only before compositor
publication. Real shader/draw failures remain.

The diagnostic log is noisy: a long `PROSPER_DBG=1` run printed roughly 260,000 repeated
`[exec-recompile-reject]` lines. Use a bounded run or filter/narrow diagnostics; do not repeat that
volume unnecessarily.

## PR #1030: the completed predecessor

PR #1030 merged as `6c43138`. Its branch exact head was
`23f8cc4589f4a20982a5eaa7ef4e422c20d76226`.

The title PS instruction at dword PC 137 is:

```text
s_buffer_load_dwordx2 s[0:1], s[24:27], vcc_lo offset:4
```

The V# was directly placed in entry SGPRs, while the dynamic offset was held in VCC_LO. The resource
fold knew the V# value but previously published an `SrtUse` only when it also had an SRT key. The fix
allows a fully known entry V# to be published as a keyless exact-consumer-PC resource. A production-path
regression verifies resource creation, binding, and compute recompilation, and a negative control showed
that reverting the production condition makes both new assertions fail.

Verification recorded on the exact PR head:

- Linux build: pass
- Linux ctest: 121/121 pass
- native Windows focused `agc_shader_create` and `dynfetch_fold`: 2/2 pass
- hosted Linux, Linux App, Windows MinGW, Windows App, macOS, and macOS App: pass
- Messenger snapshot: 29/29 qualifying and structural/nonblack, 8 pixel changes
- Evergate: 9/9 qualifying and structural/nonblack, 8 pixel changes
- Dead Cells: 44/44 qualifying and structural/nonblack, 43 pixel changes
- Blasphemous II: 98/98 qualifying and structural/nonblack, 97 pixel changes

The final merge combined #1030 with later master shader changes (#1041 and #1044). Those merges were
textually clean, but the full four-title snapshot matrix was not rerun on merge commit `6c43138`.
Run current-master/current-branch guards before publishing the next renderer change.

## Exact PC-relative scalar-table evidence

The failed raw shader is the pixel shader at guest address `0x5002af200`.

The original failure dump is 5596 bytes / 1399 dwords and ends at:

```text
pc=1394 len=2 EXP
pc=1396 len=2 EXP
pc=1398 len=1 s_endpgm
```

There are six `s_getpc_b64 s[0:1]` sites at dword PCs:

```text
221, 349, 402, 530, 583, 710
```

Each computes the **same** absolute table base relative to the next instruction, exactly matching the
AMD ISA's `D.u64 = PC + 4` contract:

| getpc PC | next-PC byte | added byte literal | resolved byte offset |
|---:|---:|---:|---:|
| 221 | `222*4 = 0x378` | `0x1278` | `0x15f0` |
| 349 | `350*4 = 0x578` | `0x1078` | `0x15f0` |
| 402 | `403*4 = 0x64c` | `0x0fa4` | `0x15f0` |
| 530 | `531*4 = 0x84c` | `0x0da4` | `0x15f0` |
| 583 | `584*4 = 0x920` | `0x0cd0` | `0x15f0` |
| 710 | `711*4 = 0xb1c` | `0x0ad4` | `0x15f0` |

The first sequence is:

```text
pc=221  s_getpc_b64 s[0:1]
pc=222  s_add_u32  s0, 0x1278, s0
pc=224  s_addc_u32 s1, 0, s1
pc=225  s_mov_b32  s2, 64
pc=226  s_mov_b32  s3, 0x10005004
...
pc=233  s_buffer_load_dwordx4 s[4:7], s[0:3], s107
...
pc=241  s_buffer_load_dwordx4 s[8:11], s[0:3], s106
```

The scalar offsets are computed by preceding scalar bitfield/multiply operations and select rows from
the 64-byte buffer. Other branches repeat the same descriptor construction and use the same pool.

### Live guest-memory proof

A one-off WSL diagnostic started the renderer, then read 8 KiB at guest address `0x5002af200` through
the running process's `/proc/<pid>/mem`. This did not modify the emulator. The probe did not reach the
title marker during its 110-second bound, so it is **memory-layout evidence only**, not a new progression
run.

Facts from the dump:

- full dump SHA-256:
  `CD5D7FA63E730F2860EE31F50ADA314FE32F43A941F093E9188155CF1B2F4AA6`
- the first 5596 bytes are byte-for-byte equal to the existing failed shader dump
- failed shader dump SHA-256:
  `C51E9F8CD8D652728721EF6B868E548098ABF0E274B59BC26060ABBEE641ED6D`
- `s_endpgm` finishes at byte `0x15dc`
- bytes `0x15dc..0x15ef` are a 20-byte post-program/alignment region
- the table starts at byte `0x15f0`
- the table is exactly 16 dwords / 64 bytes

Table words:

```text
00000000 00000000 3f800000 00000000
3f800000 00000000 00000000 00000000
3f800000 3f800000 00000000 00000000
00000000 3f800000 00000000 00000000
```

Interpreted as floats:

```text
0 0 1 0
1 0 0 0
1 1 0 0
0 1 0 0
```

The local-only artifacts on the originating Windows machine are:

```text
%USERPROFILE%\Downloads\AstroBot-Linux-handoff-tail-probe.bin
%USERPROFILE%\Downloads\AstroBot-Linux-handoff-tail-probe.log
%USERPROFILE%\Downloads\AstroBot-shaders-current\exec_ps_5002af200.bin
%USERPROFILE%\Downloads\AstroBot-Linux-1030-title-diag.log
%USERPROFILE%\Downloads\AstroBot-Linux-1030-title-diag\
%USERPROFILE%\Downloads\AstroBot-linux-60-20260719-183308\
```

These contain title-derived data and remain gitignored/local-only. Do not commit them. Transfer the
8 KiB probe privately to the Linux host if useful, or reproduce the bounded memory probe there.

## AMD primary-source contracts

Use the AMD RDNA 2 ISA guide linked from `CLAUDE.md` (document 70648), not a secondary emulator, for
instruction semantics.

Relevant contracts from the guide:

- `S_GETPC_B64`: destination receives the byte address of the next instruction (`D.u64 = PC + 4`).
- SMEM reads consecutive dwords into SGPRs without format conversion.
- for scalar buffer reads, the descriptor contributes base, stride, and `num_records`.
- the effective scalar address is descriptor base + instruction OFFSET + SOFFSET.
- SOFFSET is an unsigned byte offset; the two low address bits are ignored for dword alignment.
- for scalar buffer operations the instruction offset must be positive.
- stride participates in bounds checking, not address multiplication.

KytyPS5 is available as a secondary behavioral reference but was neither needed nor consulted for this
failure. The live Astro bytes plus AMD semantics fully establish the current table shape. Do not copy
code, tests, comments, or prose from another emulator.

## Why the current recompiler rejects

The existing implementation is deliberately fail-closed:

- `detect_pcrel_tables` in `src/gpu/recompiler/rdna2_to_spirv.cpp` recognizes a proven
  `s_getpc_b64 -> add/addc -> V# -> MUBUF raw load` embedded-table idiom.
- It records `MUBUF instruction PC -> copied table dwords` in
  `RegState::mubuf_pcrel_tables`.
- MUBUF emission folds the runtime index to a bounded SPIR-V select chain, returning zero out of bounds.
- the fold runs before external-resource gating, because self-contained shader data needs no Vulkan
  descriptor.
- `rdna2_recompile_code_span` includes only the proven table tail, so cache ownership and identity retain
  exactly the bytes that affect generated SPIR-V.
- `s_getpc_b64` is accepted only when the prepass found such a table; otherwise it rejects rather than
  allowing a PC value to leak into unmodeled address math.

Astro's title PS uses the same address construction but consumes it with SMEM
`s_buffer_load_dwordx4`, not MUBUF. The current prepass's SMEM case only kills overwritten scalar facts;
it never records a PC-relative scalar table. `RegState::mubuf_pcrel_tables` stays empty, so the SOP1
handler rejects at the first `s_getpc_b64` (PC 221).

This explains both the exact failure and why generic support is unsafe: making `s_getpc_b64` a no-op
would leave later address arithmetic operating on fabricated zeros and could emit plausible but wrong
constants.

## Recommended implementation shape

This is a proposed design, not yet code. Preserve fail-visible behavior outside the fully proven idiom.

1. Generalize PC-relative table analysis so it can return both:
   - current MUBUF table loads (`instruction PC -> table dwords`)
   - scalar-buffer SMEM table loads (`instruction PC -> table dwords`)

   A small result struct is clearer than adding another output parameter to the existing unordered map.
   Keep the code-blob required span alongside or continue reporting it through `required_dwords`.

2. In the scalar-analysis walk, inspect SMEM **before** killing its destination facts. Recognize only
   buffer-load opcodes `0x8..0xC`, initially only those exercised and tested. Require:
   - SBASE low word has a live `s_getpc_b64`-derived byte offset
   - the matching high word is proven by the paired `s_addc_u32 ... + 0`
   - descriptor word 2 (`num_records`) is a known, nonzero, dword-aligned constant
   - table base and length are dword aligned
   - the table length is narrowly bounded (the existing 1024-byte ceiling is reasonable)
   - no branch enters between the newest contributing fact and the load, using the existing entry
     soundness rule
   - the required tail is within the caller-provided readable code window before copying bytes

   Descriptor word 3 need not affect address calculation per AMD, but recognizing the exact observed
   `0x10005004` form can be an additional conservative gate if desired. Do not make the implementation
   title-address-specific.

3. Store each proven scalar load's table by its exact instruction PC. Multiple loads and all six Astro
   setup sites may point to the same copied 16-dword payload.

4. In SMEM emission, check the proven scalar-table map **before** `allow_smem` and external resource
   binding. For a matched load:
   - obtain the tracked SOFFSET scalar SSA value using the existing register-offset logic
   - compute `(SOFFSET + instruction_offset) >> 2`
   - for each returned dword, select the corresponding literal-pool word with the same bounded-select
     pattern already used by MUBUF folding
   - return zero for out-of-bounds indices, matching the bounded V# contract
   - write the results to consecutive `rs.sreg` entries
   - clear any stale `rs.sreg_srt` descriptor provenance on those data destinations

5. Accept `s_getpc_b64` when **any** proven PC-relative table consumer exists, not only when the MUBUF
   map is nonempty. Continue erasing the architectural PC pair instead of fabricating host/guest
   addresses; the proven consumer is folded independently.

6. Ensure `rdna2_recompile_code_span` includes byte `0x15f0 + 64 = 0x1630` for the live shape when its
   caller supplies a sufficiently large readable window. This is critical:
   - the owning cache copy must contain the literal pool
   - table bytes must participate in the shader cache key
   - failed/successful shader dumps should retain the proven tail
   - changing a table word must invalidate/recompile rather than hit stale SPIR-V

7. Do **not** broaden `registered_shader_dwords` or the dynamic descriptor fold to scan arbitrary bytes
   after AGC `shader_size`. `tests/gpu/test_agc_shader.cpp` intentionally proves that descriptor discovery
   cannot inspect a valid-looking fetch outside the registered header size. The graphics recompiler is
   already called with a bounded readable maximum window and its span analysis can retain a narrowly
   proven tail. Keep the generic AGC metadata safety contract intact.

8. Keep arbitrary `s_getpc_b64`, PC-derived external pointers, unbounded tables, non-buffer SMEM forms,
   unsupported address arithmetic, and untracked SOFFSET values rejected.

## Required focused tests

Add tests that prove behavior rather than mere decode acceptance:

1. A compact synthetic program with:
   - `s_getpc_b64`
   - `s_add_u32` + `s_addc_u32`
   - `num_records=64`
   - a descriptor configuration word
   - a tracked scalar byte offset
   - `s_buffer_load_dwordx4`
   - an observable scalar-to-vector/output use
   - `s_endpgm`, alignment gap, and a 16-dword table tail

   Execute the generated SPIR-V and assert selected table contents, not just nonempty output.

2. Use at least two offsets (or two loads) so a broken implementation that always chooses table element
   zero cannot pass.

3. Assert `rdna2_recompile_code_span` includes the alignment gap and full table.

4. Recompile through the graphics shader cache, mutate a table word, and assert a cache miss plus changed
   SPIR-V/output. This proves the tail is in the owning key.

5. Negative controls should reject:
   - a bare `s_getpc_b64` with no proven table consumer
   - omitted/truncated table tail
   - an out-of-bound/unreasonably large `num_records`
   - a broken high-half `s_addc` chain
   - an unsupported/untracked scalar offset if it reaches emission

6. Run a production negative control before publishing: temporarily disable only the new scalar-table
   match and verify the new positive test and live shader fail at the expected frontier; restore it and
   verify both pass.

The existing MUBUF PC-relative tests around T12 in `test_rdna2_to_spirv.cpp` and the cache tests in
`test_shader_recompile_cache.cpp` are the closest templates. Extend the project-owned mechanism; do not
paste title shader bytes into the repository.

## Native Linux execution plan

### 1. Establish a clean native baseline

> **This recipe no longer runs as written (checked 2026-09-05).** Its branch
> `fix/issue-1054-astro-pcrel` no longer exists on the remote, and the `master` it rebased onto was
> deleted (#3333). Both lines are kept because they record what the handoff did; start from
> `origin/main` and the tracker instead of running them.

```sh
git fetch origin --prune
git switch fix/issue-1054-astro-pcrel   # HISTORICAL: this branch is gone
git rebase origin/master                # HISTORICAL: master was deleted -- use origin/main

cd prosper
cmake -S . -B build-linux -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build-linux -j"$(nproc)"
ctest --test-dir build-linux --output-on-failure
```

Confirm Vulkan uses the intended hardware device, not llvmpipe, unless software rendering is an explicit
A/B. Record GPU, driver, Vulkan implementation, and video decode path in the eventual PR evidence.

### 2. Reproduce the exact shader frontier cheaply

For rapid control-flow iteration, the documented synthetic/no-compute route is acceptable:

```sh
cd prosper
PROSPER_GUEST_ARGS=-force-gfx-direct \
PROSPER_NO_COMPUTE=1 \
PROSPER_AVP_SYNTH_FRAMES=120 \
PROSPER_PAD_SCRIPT=@scripts/astrobot/reach-first-level.pad \
PROSPER_PAD_SCRIPT_LOG=1 \
PROSPER_DBG=1 \
  timeout 180 ./build-linux/boot_trace /path/to/PPSA21564-app0 \
  2>&1 | tee /tmp/astro-title-diag.log
```

Bound or filter debug logging. Prove the route reaches `title_controller_ship`, PC 221 disappears, and
record the **next** exact `[recompile-reject]` PC/opcode. A successful fix to #1054 is not the final goal
if another stage/op remains.

### 3. Run the real Linux path

Final correctness must remove the diagnostic shortcuts:

- omit `PROSPER_NO_COMPUTE`
- omit `PROSPER_AVP_SYNTH_FRAMES` on a host with working VA-API decode
- keep `PROSPER_RENDER_SCALE=1`
- keep `PROSPER_RENDER_EVERY=1`
- do not use a timed sampling skip for acceptance

Start with headless `screenshot`, then the Linux SDL app. The exact CLI options may evolve; consult
`tools/screenshot/README.md` and `scripts/astrobot/README.md` on current master.

### 4. Linux visual acceptance

A genuine Linux headless success requires all of the following in one unmodified route:

- expected guest checkpoint markers (title, main menu, or first level as targeted)
- real renderer enabled and guest compute enabled
- real Linux video decode where the captured phase depends on video
- no forced guest-state patch or synthetic visual substitute
- saved PNG from the normal screenshot frontend
- manifest reports advancing source/presents
- `nonblack_rgb_pixels > 0`
- more than one distinct RGB color
- visible title/scene content rather than a diagnostic clear/test pattern
- no exercised shader/GPU operation left silently skipped

Store representative images in the user's normal Downloads folder during iteration. When the draft PR
becomes a real game-progress PR, attach representative direct screenshots and caption title, platform,
frontend, route, and checkpoint as required by `CLAUDE.md`.

### 5. Regression checks after renderer changes

At minimum:

```sh
ctest --test-dir build-linux --output-on-failure
python3 tools/snapshot/snapshot.py check
```

Run all configured known-title guards (Messenger, Evergate, Dead Cells, Blasphemous II), inspect their
retained images, and record exact counts. Use `tools/verify-pr.ps1 renderer` only from a clean pushed
head if the native Linux host can run PowerShell; otherwise perform and document equivalent commands.

### 6. Cross-platform sequence after Linux is genuinely nonblack

Only after the normal Linux headless result is real:

1. Linux SDL app at the same checkpoint.
2. Windows headless with the normal Windows route.
3. Windows app with Media Foundation/DXVA, synthetic fallback unset.
4. Compare manifests and screenshots, then isolate frontend-only differences from shared renderer
   failures.

Windows acceptance should log `decoder=hardware DXVA MFT` for the real video path. The existing Windows
title screenshot is historical evidence, not proof that the current merged renderer matches Linux.

## Diagnostic caveats and rejected shortcuts

- A synthetic AVPlayer frame is useful for reaching later guest code but is not video-decode evidence.
- `PROSPER_NO_COMPUTE=1` is useful for shader/control-flow diagnostics but cannot be used for graphics
  acceptance; Astro has real compute producers in its composition chain.
- `PROSPER_RENDER_SCALE>1` and `PROSPER_RENDER_EVERY>1` intentionally reduce work and are not final visual
  correctness settings.
- A rising present count does not prove pixels changed. Use manifest pixel metrics.
- `source=raw_scanout` with `frame_seq=0` can still show that flips advance while no composited renderer
  frame exists. It is not nonblack graphics evidence.
- A black capture is diagnostic evidence only and must not be attached or described as progress.
- Do not make unknown GPU operations return success/no-op. The charter treats every exercised unsupported
  shader/GPU operation as the next fatal gap to implement.
- Do not hard-code shader address `0x5002af200`, table offset `0x15f0`, or Astro-specific data in
  production. Recognize the general compiler idiom with bounded evidence.
- Do not read arbitrary post-header guest memory in dynamic descriptor folding. Retain only the exact
  literal-pool span proven by the PC-relative analysis in the already bounded recompiler window.

## Likely later shader frontiers

Earlier logs have contained MIMG opcode `0x27` variants and VOP3/V_MBCNT-related failures after other
shader fixes. The current title PS itself contains MIMG opcode `0x27` near PC 1367. Recent master changes
have already implemented many operations, so do not assume an old log's order remains current. After
each fix, rerun a bounded live diagnostic and take the next exact first failure from current master.

The #1054 scalar table is the only currently proven immediate blocker. Avoid speculative implementation
of later operations until the live frontier advances.

## Handoff checklist

- [ ] Fetch/rebase against current remote master and inspect newly merged GPU work.
- [ ] Confirm #1054 and this branch still own the work; do not duplicate.
- [ ] Build and run full tests natively on Linux.
- [ ] Reproduce PC 221 on the diagnostic route.
- [ ] Implement narrowly proven PC-relative SMEM scalar-table folding.
- [ ] Add execution, span/cache, and fail-closed negative tests.
- [ ] Demonstrate negative control.
- [ ] Confirm PC 221 is gone and record the next live frontier.
- [ ] Continue implementing every exercised GPU gap until real Linux pixels appear.
- [ ] Run all known-title snapshot guards after each render-affecting change.
- [ ] Capture genuine nonblack Linux headless PNGs and manifest evidence with normal settings.
- [ ] Validate the Linux app.
- [ ] Cross-check Windows headless and Windows app; fix frontend discrepancies.
- [ ] Add direct screenshots to the progress PR when there is visible progress.
- [ ] Keep the draft PR owned through verification and merge; do not leave a straggler.

## Definition of done for the broader goal

Do not close the broader visual task merely because #1054 recompiles. Completion requires current,
direct evidence of:

1. genuine nonblack Astro Bot graphics in Linux headless from the normal renderer;
2. raw screenshot/manifest evidence stored and inspected;
3. equivalent Linux app output;
4. Windows headless/app cross-checks;
5. any frontend discrepancy identified and fixed or explicitly tracked with exact evidence;
6. applicable tests, all-title renderer guards, hosted CI, screenshots, and the final PR merged.

Until those conditions hold, keep advancing the live failure frontier.

## GDS M0 post-v10 result (2026-08-03)

The retained high-half/low-half comparison now clears the old frame-17 stall confound; see the new
`## Ruled out` entry below and #1732. Branch `fix/issue-1732-astro-post-v10` implements the narrow
architectural change at both DS_APPEND/DS_CONSUME emission sites:

- GDS derives its 16-bit byte base from `M0[31:16]`; `M0[15:0]` is the allocation size.
- LDS still derives its byte base from `M0[15:0]`.
- ADDTID is untouched.
- Base plus instruction offset wraps at the 64 KiB LDS/GDS boundary in both straight-line and CFG
  emission paths.

The controls are mechanism-sensitive:

- The CPU-only structural test compiles the same nonzero M0 value once as GDS and once as LDS, then
  proves that the GDS module consumes it through shift-right-by-16 while the LDS module consumes it
  through an `0xffff` mask.
- Mutating only the GDS arm back to the old low-half extraction leaves DS_APPEND present but makes
  the named GDS structural check fail. This reproduces the old address selection instead of deleting
  the mechanism.
- The production Vulkan backend executes Astro's exact `M0=0x0c600020`, offset `0x10` append plus a
  boundary-wrap append. Its authoritative host words are
  `[0]=0 [0x20]=1 [0x30]=0 [0x50]=0 [0xc70]=1`: the live counter lands at `0xc70`, the boundary
  wraps to `0x20`, and neither old low-half alias is written. `test_game_compute` passes all 281
  assertions; `test_rdna2_to_spirv` also passes, including its nonzero-high-half LDS control.

The one authorized 150-second rendered title run also passes every declared mechanism criterion; full
evidence is on #1732. The actual dumped producer module shifts SGPR-14 M0 right by 16 before each of
its four GDS atomics. All 938 producer executions succeed, all 938 writeback blocks contain the four
expected slots, and no Vulkan failure occurs through targeted submit 7,069. Progress reaches 924 guest
flips and 2,773 live presents. The first argument ranges from 1 to 3,346 with both rises and falls;
the third ranges from 1 to 10, while the other two remain one. This clears the historical producer-330
/ submit-2349 device-loss boundary and the frame-17 stall confound by a wide margin.

This is live acceptance of the GDS M0 mechanism, not a full Astro visual or performance claim. The
run enabled extremely verbose graphics diagnostics and produced an 878 MiB log, so no FPS figure from
it is meaningful. Continue the wider title-screen/gameplay investigation independently.

## DCC producer allocation reuse result (2026-08-04)

PR #1900 made Astro's consumer reuse the producer's retained 4K storage image, but the producer then
became the dominant compute frontier. A complete post-#1900 F8 window on exact master `4e72e423`
localized the shift by stable SPIR-V identity: consumer `0x05975892ababe69f` fell from 30.35 to
8.95 ms/dispatch, while producer `0xa5e27ec0def1a807` rose from 27.91 to 57.72 ms/dispatch. An exact
producer-only phase/image arm then found that the shader and retile were unchanged: post-writeback
cache work rose from 1.040 to 32.155 ms/dispatch because `replace_or_retain_image()` destroyed the
consumer's exact cached image/result allocation and installed a new producer allocation every frame.
See #1732 for the complete retained evidence chain.

Commit `41b37177` replaces that allocation churn with a generic, fail-closed lease. A DCC-unsafe
producer may reuse only an exact-key, unpinned cached image allocation. The lease immediately clears
all source, graphics-export, and compute-transfer authority; it preserves snapshot capacity only as
untrusted storage. `upload_skipped` remains false, so the complete guest seed is always uploaded. The
dispatch may republish authority only after successful guest writeback and a final all-`0xff` scan of
the writable DCC metadata plane. Missing, pinned, ambiguous/aliased, ineligible, and unresolved cases
retain the existing transient replacement or guest-memory fallback.

The focused production-backend controls were run in the required distrobox:

```sh
distrobox enter ps5ys -- bash -lc '
  cd <WORKTREE>/build &&
  ./test_game_compute &&
  PROSPER_NO_ADAPTIVE_STORAGE_RESULT_VALIDATION=1 ./test_game_compute'

distrobox enter ps5ys -- bash -lc '
  cd <WORKTREE>/build && ./test_compute_timing_selector'

python3 <REPO_ROOT>/prosper/tools/perf/test_compute_phase_report.py
```

The normal backend passed 315 assertions and the no-adaptive arm passed 301; the selector policy and
offline report self-tests also passed. The defect-shaped image fixture changes the producer bytes and
requires the consumer to observe every new byte, which proves allocation reuse did not suppress the
mandatory upload. Independent monotonic witnesses require reuse to advance while replacement stays
flat. A mutation disables exactly one otherwise-eligible reuse and must make the real replacement
witness advance instead. Pinned-entry, replacement-capacity, and unresolved-final-DCC arms must leave
both cache/export and producer-to-consumer transfer authority unpublished.

The single authorized live acceptance used normal full-scale/every-submit `prosper-app`, its renderer,
FFmpeg/VA-API, SDL audio and SDL controller backends, 540 real presents, and a 360-second hard cap. Its
command shape was:

```sh
env -u PROSPER_RENDER_SCALE \
    -u PROSPER_RENDER_EVERY \
    -u PROSPER_RENDER_EVERY_FOR_MS \
    -u PROSPER_NO_PERSISTENT_COMPUTE_IMAGE \
    -u PROSPER_NO_NATIVE_2D_COMPUTE_TRANSFER \
    -u PROSPER_NO_ADAPTIVE_STORAGE_RESULT_VALIDATION \
  PROSPER_GUEST_ARGS=-force-gfx-direct \
  PROSPER_RENDER=1 \
  PROSPER_COMPUTE_TIMING_HASH=0xa5e27ec0def1a807 \
  PROSPER_COMPUTE_PHASE_TIMING=1 \
  PROSPER_COMPUTE_IMAGE_TIMING=1 \
  PROSPER_COMPUTE_TRANSFER_PRODUCER_HASH=0xa5e27ec0def1a807 \
  PROSPER_COMPUTE_TRANSFER_CONSUMER_HASH=0x05975892ababe69f \
  timeout --signal=TERM --kill-after=10s 360s \
    <WORKTREE>/build/prosper-app --dump <DUMP_ROOT>/PPSA21564-app0 --frames 540
```

The run reached `LevelDocument Loaded: worldmap [worldmap]`, exited rc 0 at 540/540 presents, and
left corrected exact pre/post process censuses empty. The timing selector accepted, first-matched
run-local code `0x50057b800`, and ended `seen=53443 matched=68 verdict=matched`. Both transfer hashes
matched 68 times and reached 136 storage gates. Binding 65 reported
`persistent=1 allocation-reused=1 upload-skipped=0 allocation_ms=0.000` on all 68 selected producer
dispatches, while producer and consumer publication each remained authorized on all 136 storage
results. There was no Vulkan device loss, worker fault, SIGFPE, timeout, or lingering process.

The exact selected-producer result is:

| phase | replacement baseline | allocation reuse | delta |
|---|---:|---:|---:|
| total | 60.451 ms | **27.667 ms** | -32.784 ms (-54.2%) |
| setup | 17.938 ms | **13.265 ms** | -4.673 ms |
| GPU dispatch | 3.112 ms | 3.697 ms | +0.585 ms |
| writeback | 39.218 ms | **10.517 ms** | -28.701 ms |
| retile/layout | 5.990 ms | 5.920 ms | -0.070 ms |
| aggregate cache | 32.155 ms | **3.587 ms** | -28.568 ms (-88.8%) |
| binding-65 cache only | 30.915 ms | **2.406 ms** | -28.509 ms (-92.2%) |

This restores the producer essentially to its retained pre-#1900 cost of 26.081 ms. The final displayed
interval was 3.7 fps versus 3.2 fps in the old selected arm, but that is context rather than a
controlled whole-title FPS result: other compute/render work still dominates the world map. The run
made no new visual-correctness claim, so no new screenshot was warranted. Retained title-derived
evidence remains outside git under
`<EVIDENCE_ROOT>/astro-1732-allocation-reuse-41b37177/`.

## Ordered retained-write wait result (2026-08-04)

Issue #1732's post-#1924 PS-logo stall was an eager `WAIT_REG_MEM` reading a label before two
retained producers could execute: an owned exact-base `WRITE_DATA(0)` followed by
`RELEASE_MEM32(1)`. Candidate `88c61215`, based on master `ca3b9b16`, overlays only one or two owned
inline dwords at the exact waited address and then applies the fixed release in command order. It
keeps partial snapshots, unowned payloads, writes wider than the waited qword, offset writes, and
physically aliased virtual addresses fail-closed.

The exact live arm is summarized in the first `## Ruled out` entry below. It positively observed the
new overlay and advanced from loaded and started `ps_logo` to loaded `title_controller_ship`; the
earlier memory-effect wait blocker disappeared. It did **not** start the title level or reach
`worldmap`, and no visual or FPS measurement was taken. The next exact frontier is a different eager
wait dependency: every emitted rejection summary overlaps an earlier retained address-backed DMA,
so its scalar overlay remains untouched. Do not broaden the `WRITE_DATA` model to address this.

Focused `diag_ratelimit`, `eop_write`, and `agc_dcb_pm4` tests pass. Isolated mutations prove the
supported overlay, low/high-dword order, ownership, partial/oversized bounds, exact-VA requirement,
and reporter path are each observed by a named check. The GitHub issue carries the exact live
revision, binary hash, bounded-run validity, and sparse diagnostic counts.

## Address-backed memory-to-GDS wait result (2026-08-04)

The post-#1927 retained address DMA is now exact. In the retained run it repeatedly decoded as
`src=0x56f6e6000`, `dst=0x24`, four bytes, `dstSel=1`, `srcSel=3`, and the preserved address-source
bit. Older raw timeline records independently establish selector 1 as the GDS offset domain. The
packet therefore copies mapped guest memory into `GDS+0x24`; it does not write guest VA `0x24`.

PR #1931 implements only that generic observed form.
The source must be mapped/readable or supplied as an authoritative renderer-owned snapshot; the GDS
offset and byte count must be dword-aligned and the complete span must fit in the 64 KiB share.
Unknown selector directions and GDS-to-memory remain fail-closed. The copy stays in the retained
executor timeline, updates the shared GDS backing, and emits neither a guest-write notification nor a
guest destination authority range. Retained GDS destinations are excluded from guest-address
wait/indirect overlap classification and WAIT_DEFER address domains.

Focused `eop_write` and `gpu_execute` tests pass. The defect-shaped CPU stream is the title's real
shape: memory-to-`GDS+0x24`, owned `WRITE_DATA(0)`, fixed `RELEASE_MEM32(1)`, then
`WAIT_REG_MEM(label==1)`. It proves the wait is accepted, the exact source value reaches GDS, and all
three retained producers execute in command order. Separate negative checks cover unmapped asserted
sources, out-of-range GDS spans, misaligned offsets, non-dword byte counts, the wrong source selector,
and the unsupported reverse direction. Five isolated mutations independently make the guest-address
overlap, execution/data, selector, authority, and paused-stream ordering checks fail.

PR #1931 also makes offline capture truthful for this operation. A full capture stores the complete
64 KiB pre-submit GDS image even when the submit has no compute table; replay materializes that image
as the one shared GDS instance used by both the DMA and later compute consumers. Metadata-only
captures instead keep both endpoint backings explicitly unavailable. Capture validation and replay
execution independently enforce the observed `dstSel=1`, `srcSel=3`, address-source form, while
selector 2, GDS-to-memory, and forms without address-source semantics fail visibly. Defect-shaped
capture and executor mutations each make only their corresponding named regression fail while the
valid DMA-only and shared-instance controls remain green.

The one authorized live acceptance used the normal full-scale/every-submit `prosper-app` path with
real renderer, compute, FFmpeg/VA-API, SDL audio and SDL input backends, no pad route, a 540-present
target, and a 360-second hard bound. Exact-six pre/post GPU-process censuses were empty. Its binary
SHA-256 was `a57aae534bb0a135105f954104824c48b53949e33b29196be28bc9b5cf5e7d7a`.
The bounded sparse positive control emitted 21 lines (ordinals 1--16, 32, 64, 128, 256, and 512), so
at least 512 exact memory-to-GDS executions occurred. The former ordered-wait rejection family,
generic ordered-DMA submit rejection, invalid `dst=0x24` form, Vulkan device loss, and fatal markers
all emitted zero matches. Astro progressed past #1927's loaded-title frontier:

```text
GAME: Level has started: title_controller_ship
LevelDocument Loaded: worldmap [worldmap]
```

The app exited normally at 540/540 presents and reported 2.9 fps for its final interval. That number
is an exact observation from a 601 MB high-volume GFXLOG run, not a controlled performance result;
no throughput improvement is claimed. The run produced no image artifact and makes no new visual-
correctness claim, so no screenshot is attached. Retained evidence is outside git under
`<EVIDENCE_ROOT>/astro-1732-memory-gds-37eb14e/` and the complete audit trail is on #1732.

## The world-map GPU reset is a non-terminating loop in the PIXEL shader (2026-09-02)

Measured on master `3cc3a8ac` plus the ordinal-scoped trip bound this section describes, with
`tools/screenshot`, native 3840x2160, no pad script,
`PROSPER_GUEST_ARGS=-force-gfx-direct PROSPER_RENDER=1`, `--seconds 30 --count 5 --timeout 170`.
"Losses" counts `[backend] GRAPHICS submission failed` lines. See #3193.

#3193 named the hanging DRAW by its vertex program `0x5008efd00`, and said in its own caveats that
the evidence could not separate the two stages of that draw. It is the **pixel** half:
`0x5008f1400`.

**The vertex program cannot hang.** Its recompiled module has **zero `OpLoopMerge`** -- one function,
8 basic blocks, 4 `OpBranch` plus 3 `OpBranchConditional`, no loop of any kind -- and the guest's own
413-dword stream has no backward branch (`shader_inspect`). A loop-free shader is not a candidate.

**The pixel program has exactly one loop, and it is prosper's.** `0x5008f1400` is 3,210 dwords /
2,292 instructions with **four backward branches**, so both structured loop emitters reject it and
`emit_cfg_state_machine` lowers the whole program to one SPIR-V loop over an **89-case `OpSwitch`**.
That single `OpLoopMerge` is the only loop in a 136,875-word module.

Capping that back edge removes the reset, and the dose-response identifies it as a runaway rather
than a slow shader:

| `PROSPER_CFG_TRIP_BOUND` on `0x5008f1400` | losses | pixel-distinct | max pixel stale | target draw still ran |
| --- | --- | --- | --- | --- |
| unset (control) | 53 | 3 / 5 | 60.0 s | yes, 4,096+ |
| 1,000,000 | 52 | 3 / 5 | 60.0 s | yes, 8,192+ |
| **4,096** | **0** | **5 / 5** | **0.0 s** | yes, 2,048+ |

A cap can only change the outcome by being REACHED, so the loop ran at least 4,096 dispatcher
iterations in the control; at 1,000,000 the device still dies. The control's frames collapse to **1
distinct colour** from the 90 s sample onward while the capped run holds 548,400-565,669 distinct
colours to the end.

**Which of the four guest loops.** `PROSPER_CFG_TRIP_BOUND_ORDINAL=K` (added with this work) counts
only the traversals about to re-enter dispatch ordinal K, so each loop's header can be capped alone.
Headers, from the phase-0 dispatch map the arm prints:

| arm | ordinal | guest pc | guest loop | losses |
| --- | --- | --- | --- | --- |
| A | 30 | header 1154, back edge 1262 | `v_cmpx`/`readfirstlane` waterfall on `v[9:10]` | 59 |
| C | 42 | header 1897, back edge 2540 | outer waterfall on `v[55:56]` | 108 |
| **B** | **45** | **header 1911, back edge 2538** | **scalar list walk** | **0** |
| D | 63 | header 2690, back edge 2997 | counted `for (s20 = s8; s20 < s8 + s9; ++s20)` | 64 |

One positive, three negatives, and the negatives are informative rather than merely quiet: a cap on a
loop that terminates on its own is inert, so an arm that still dies has excluded its loop. The
ordering agrees -- loop D begins at pc 2690, past loop C's exit at 2541, so an invocation stuck in
loop B never reaches D and a cap on D could not rescue it. That is exactly what arm D shows.

**What loop B is.** A per-tile light-list walk:

```text
1911: v_mov_b32 v55, 0                    ; header
1913: s_cmp_lg_u32 -1, s107               ; SCC = (link != 0xffffffff)
1914: s_cbranch_scc0 -> 2539              ; THE ONLY EXIT
1917: s106 = s107 << 3                    ; record = link * 8 bytes
1920: s_buffer_load_dword s14, s[0:3], s106     ; record word 0 (type tag in 0x70000000)
1926: s_buffer_load_dword s66, s[0:3], s106     ; record word 1 -> the NEXT link
 ...
2537: s_mov_b32 s107, s66
2538: s_branch -> 1911
```

The first link comes from a tile lookup at pc 1909, indexed
`((s107 >> 16) + s64 * (s107 & 0xffff)) * 4` into a **32,400-dword** scalar buffer -- exactly
`3840/16 x 2160/16` screen tiles -- with `s107` seeded from the interpolant `v5`. The list buffer
itself resolves to 8,294,400 dwords.

**The hazard that makes this fail closed in the wrong direction.** Both link loads are lowered by
`bounded_cbuf_load` (`src/gpu/recompiler/rdna2_emit_alu.cpp`), which clamps the dword index and
returns **0** for an out-of-range read -- RDNA2's own OOB contract for a bounded V#, so the lowering
is faithful. But this walk's terminator is `0xffffffff`, and **zero is a valid link**. Any
out-of-range read, or any run of zeros where the list should be, converts a bounded walk into an
unbounded one with no error anywhere. The open question is therefore *why the link chain never
reaches `0xffffffff`* -- a wrong index, a mis-resolved descriptor, or a light-list buffer the
producing pass never populated -- not whether the recompiled control flow is right.

Filed as #3214. The trip bound is a diagnostic and is **not** a fix: it truncates guest
control flow and the world map still shows only its nebula backdrop (#1459) with it armed.

## The light-list arena prosper hands that pixel shader is ENTIRELY ZERO (2026-09-02)

Measured on master `c663520c` plus `PROSPER_DRAW_LINKSCAN` (this work), with `tools/screenshot`,
native 3840x2160, no pad script, `PROSPER_GUEST_ARGS=-force-gfx-direct PROSPER_RENDER=1`,
`--seconds 30 --count 5 --timeout 170`. See #3214.

#3193 named the hanging draw and the section above named the loop: a per-tile light-list walk at
guest pc 1911..2538 in the pixel program `0x5008f1400`, whose only exit is `link == 0xffffffff`.
This is the cause, and it is upstream of the shader entirely.

**Both buffers that walk reads contain nothing but zeros.** Censused from the exact dwords prosper
uploads -- not from guest memory -- at the FIRST draw of that program, and again on five later
draws:

| PS binding | guest addr | declared | uploaded | zero dwords | terminator dwords | other |
| --- | --- | --- | --- | --- | --- | --- |
| 44 (tile heads) | `0x553ba3a50` | 129,600 B | 32,400 dw | **32,400** | 0 | 0 |
| 45 (light records) | `0x551be0000` | 33,177,600 B | 8,294,400 dw | **8,294,400** | 0 | 0 |

32,400 dwords is exactly `3840/16 x 2160/16` screen tiles, so binding 44 is the head table the walk
starts from and binding 45 is the record pool it chases. Both addresses reproduce EXACTLY across two
independent runs, so the allocation is deterministic and this is not a torn read.

**Why an all-zero arena is a non-terminating walk rather than an empty scene.** `bounded_cbuf_load`
returns architectural zero out of range, faithfully -- but this walk's terminator is `0xffffffff`,
so **zero is a valid link**. Every tile head is 0, so every invocation starts at record 0; record 0's
successor dword is 0; so the walk is a one-node self-loop that nothing inside the shader can end. The
census says exactly that: `terminating=0 cyclic=4147200 cycle-nodes=1`, and the single cycle member
is `link=0 -> next=0`. There is no ring to find and no corrupted chain -- the pool is simply empty,
and an empty pool of this shape is an INFINITE list, not a zero-length one.

**Nothing ever wrote either range.** With `PROSPER_WRITER_PROVENANCE=1` armed, every scan reports
`last writer NONE` for both ranges, against a history holding 1,127 distinct ranges -- far below its
65,536-event cap, so nothing was evicted -- and a recorder summary showing all four recorders firing
heavily: `color=90 compute-buffer=36667 dma-data=14280 write-data=57661`. The negative is therefore
about the guest, not about the instrument. Read it with `writer_provenance.hpp`'s scope list: guest
CPU stores are invisible to all four recorders, and a SKIPPED compute dispatch records nothing
however the switches are set.

**What this settles among #3214's four candidates.** (1) and (2) cannot be the cause and (4) is
false in the sense that mattered; (3) -- the list was never populated -- is what is left, and it is
now measured rather than suspected. The four `## Ruled out` rows below carry the evidence.

**The producer, and why it never ran.** `PROSPER_COMPUTE_BINDS=551be0000,553ba3a50` names it in one
run:

```
[compute-binds] 0x551be0000 bound by program=0x5006e8500 binding=14 class=0 ... outcome=skipped-descriptors
[compute-binds] 0x553ba3a50 bound by program=0x5006e8500 binding=20 class=0 ... outcome=skipped-descriptors
```

`0x5006e8500` is a 240x135x1 dispatch at 8x8 local size -- one workgroup per screen tile -- and it
binds both halves of the arena. `PROSPER_COMPUTE_PROGRAM_CENSUS=1` gives the ratio the once-per-program
skip line cannot: **executed=0, skipped=918.** It has never run, on any boot.

The reason is one line, and it is prosper's:

```
[compute] skip invalid descriptor contract for program 0x5006e8500
[compute-descriptor] missing runtime binding binding=127 expected=storage-buffer actual=unknown ...
```

Binding 127 is `kComputeInternalGdsBinding`. The recompiler HARD-CODES it whenever a program touches
GDS (`declare_internal_gds`), so it is part of the emitted module's ABI -- and
`assign_convention_bindings` was renumbering every resource in the table, the internal GDS buffer
included. The module therefore declared set 0 binding 127 while the table carried that buffer at some
sequential number, the descriptor-contract check correctly rejected the pair, and the dispatch was
declined. `0x5006e8500` uses `ds_append` with GDS=1 (six `0xd8fa...` packets, exactly the encoding
`rdna2_decode.cpp` documents) to build the per-tile lists, so it could never survive that check.

Five programs are declined this way on every Astro Bot boot: `0x5006e8500`, `0x5006eac00`,
`0x5006eb500`, `0x5006ec700`, `0x500702f00` -- all five with the same `binding=127` issue.

**The gap was already known and was patched one instance at a time.** The trip-bound witness needs the
same binding-127 resource, and its injection sits AFTER `assign_convention_bindings`, at table
finalization, with a comment describing this exact symptom ("the emitted module declared binding 127
while the table did not carry it"). That fixed the witness. The guest's own GDS buffer is pushed
beside the `uses_gds` test, upstream of the renumber, and was never fixed.

**With the reserved binding preserved:** zero `skip invalid descriptor contract` lines, `0x5006e8500`
executes, and the world-map GPU reset does not happen.

| arm | `[compute] skip invalid descriptor contract` | `0x5006e8500` | GRAPHICS submission failures | pixel-distinct | max pixel stale |
| --- | --- | --- | --- | --- | --- |
| control (master `c663520c`) | 5 programs | executed 0 / skipped 918 | 65 | 3 / 5 | 60.0 s |
| control, replication | 5 programs | -- | 62 | 3 / 5 | 60.0 s |
| control, replication | 5 programs | executed 0 / skipped 918 | 57 | 2 / 5 | 60.0 s |
| **with the fix** | **0** | **executes** | **0** | **4 / 5** | **30.0 s** |

And the arena the census found empty is now a correctly built per-tile light list. Same instrument,
same encoding, four scans:

| PS binding | zero dwords | terminator dwords | other | self-walk |
| --- | --- | --- | --- | --- |
| 44 (tile heads), before | 32,400 | 0 | 0 | `terminating=0 cyclic=16200` |
| 44 (tile heads), after | **0** | 0 | **32,400** | heads, values `0x2..0x17baf` |
| 45 (light records), before | 8,294,400 | 0 | 0 | `terminating=0 cyclic=4147200` |
| 45 (light records), after | 8,100,001 | **32,400** | 161,999 | **`terminating=4147200 cyclic=0`**, longest chain 3 |

Exactly 32,400 terminator dwords in the record pool -- one per screen tile -- so every tile's list
ends where the shader looks for it. Every record now terminates and none is cyclic. (The self-walk of
binding 44 still reports `cyclic`, correctly: a head TABLE is not a record pool, and its
`oob-starts=16200` says the interpretation does not apply. Read the histogram for that buffer, not
the walk.)

**What is NOT fixed.** The world map renders and animates for the whole run, but geometry is blown
out to white in places and the lighting is not right yet -- see `BLOG.md`'s 2026-09-02 entry for the
frames. The run is also much slower (2.2 fps against the control's pre-loss rate), which is expected
in direction -- five previously-declined dispatch families now do real work, one of them 240x135x64
threads -- but the magnitude is unmeasured. And one compute program is still declined,
`0x500571000` (executed 0 / skipped 239, 1x1x1 groups at 16x16 local); it does not appear in any
control run's census, so it is reached only now that the earlier passes run.

## Ruled out

One line per falsified hypothesis, the evidence that killed it, and the issue/PR. Extend this rather
than re-deriving a dead answer at full cost.

- **"The world map's truncated indirect-argument address (`0x74063c0`) comes from a low-only
  `sceAgcDcbSetBaseIndirectArgs` that had no VA aperture to inherit."** False, and this was the
  reading `command_processor.cpp`'s own comment recorded ("Astro alternates 0x5074063c0 and
  0x074063c0 for the same compute argument allocation"). A bounded always-on diagnostic on both
  halves of the path reports **0 truncated SetBase events** in a 190 s routed boot that produced
  **24 unreadable-argument events**, and every one of the 24 is `q=2 base=0x0 offset=0x74063c0
  BASE-UNSET`. The alternation is real but it is between two different *packets*: the Dcb's SetBase
  names the allocation at full width and the **ACB's DispatchIndirect names it with the low half**,
  because `sceAgcAcbDispatchIndirect` carries an address rather than an offset and prosper was
  truncating it. See #3218.

- **"`0x500571000` is declined for a descriptor, resource or binding reason."** False. The reason is
  printed ungated on any routed run since #2412: `[compute] skip unsupported program 0x500571000
  reason=compute-cfg-reject pc=314 reason=missing-entry-vcc` — the CFG dispatcher's entry-state gate
  in `src/gpu/recompiler/rdna2_emit_cfg.cpp`, which refuses to synthesize an entry VCC value outside
  a proven Wave32 mask domain. Its `[compute-table]` dump shows a fully resolved 40-binding table
  with no unmatchable rows. See #3218.

- **"#3218's premise — that the world map renders lit but blown out to white — reproduces on a
  current checkout."** Not reproduced, over four runs, and this is a reproduction gap rather than a
  falsification of the original observation. Three runs on `main` (one of them #3218's exact command,
  `PROSPER_DRAW_LINKSCAN` included) and one on **#3217's own head** all show the same thing: the
  `worldmap` level loads at ~65 s, the 90/120/150 s samples are the pre-existing nebula backdrop
  (#1459) — mean luma 96.1 and 17.7% of pixels at or above 200, against the committed
  `astro-bot-worldmap-background` image's 98.6 / 18.1% — and from 180 s the frame is a flat
  near-black whose brightest pixel is `(6, 20, 32)`. No lit shards, no white panel, and **0 GRAPHICS
  submission failures**, so #3217's device-loss fix is present and working. The light lists are
  well-formed on these runs too (`records=4147200 terminating=4147200 cyclic=0`). Whatever put the
  BLOG's lit frames on screen is not on the wall-clock route here. See #3218.

- **"The tile index is wrong -- `v5` does not carry what the guest expects, so the head lookup lands
  outside the 32,400-dword tile buffer or on the wrong tile."** Cannot be the cause of the
  non-termination, whatever `v5` carries. All 32,400 head dwords are zero (`PROSPER_DRAW_LINKSCAN`,
  six scans across two runs), so no index selects a terminator and every index selects the same
  self-loop at record 0. An index defect would have to make a correct head wrong; there are no
  correct heads. #3214, 2026-09-02.

- **"A descriptor is mis-resolved -- the tile buffer or the record buffer resolves with the wrong
  base or `num_records`, so in-range guest indices clamp."** False for `num_records` and for
  truncation: both descriptors resolve at exactly their declared sizes (129,600 and 33,177,600
  bytes), the upload is not short (`declared == uploaded_dw * 4`, and no `[buffer-truncated]` line
  appears), and **no walk left the buffer at all** -- `oob-starts=0` on every scan of both bindings.
  A clamp cannot explain a runaway when nothing clamps. The two allocations are also adjacent and
  reproduce byte-identically across runs, which is what a real light-list arena looks like. #3214,
  2026-09-02.

- **"The guest's list is genuinely cyclic in prosper's copy, as GTA V's `0x413dc6700` was."** False
  in the sense the GTA V precedent means. There is no ring: `cycle-nodes=1`, and the single member is
  `link=0 -> next=0`, the degenerate self-loop that an all-zero pool produces by construction. The
  arithmetic is the same -- the walk never terminates -- but the cause is an unwritten buffer, not a
  corrupted chain, and only the second has a producer to go and fix. #3214, 2026-09-02.

- **"A trip bound on the pc-1911 walk is a candidate fix."** It is not, and the reason is now
  concrete rather than a general objection to truncating guest control flow: the shader is being
  handed no lights at all, so a bounded walk renders the same absent lighting as an unbounded one,
  only without the device loss. #3214, 2026-09-02.

- **"The world-map GPU reset is caused by the vertex program `0x5008efd00`."** False, and #3193 said
  in its own caveats that the draw-level A/B could not separate the draw's two stages. The vertex
  module contains **zero `OpLoopMerge`** and its guest stream has no backward branch, so it cannot
  hang; the pixel half `0x5008f1400` does, and capping only that program's dispatcher back edge takes
  a deterministic 53-loss control to **0**. Skipping the draw remains a valid bisection lever -- it
  just names a draw, not a stage. #3193, 2026-09-02.

- **"The Astro Bot reset is not the CFG dispatcher path."** False for this failure, and the note that
  said so was measured somewhere else. It was taken with `PROSPER_CFG_TRIP_BOUND` armed on Astro's
  **compute** programs, whose relevance was the then-current hypothesis; the hang is in a **fragment**
  program, and until #3193 named the draw there was no reason to arm it there. `0x5008f1400` lowers
  through `emit_cfg_state_machine` and its only loop is that dispatcher's. The general lesson is the
  one the instrument's own comment already carries: a null from a program the bound did not cover
  means *not measured*. 2026-09-02.

- **"The runaway is one of the pixel shader's two `readfirstlane` waterfall loops (guest pc 1154 and
  1897), because a per-invocation `readfirstlane` cannot pick a matching lane."** False, twice over.
  The emitted SPIR-V shows the identity lowering makes each waterfall's inner test `v5 == v5` --
  always true -- so the body runs and clears the handle, and both loops terminate. Measured: capping
  their header ordinals (30 and 42) leaves **59** and **108** losses. The runaway is the scalar
  light-list walk at pc 1911. 2026-09-02.

- **"The runaway is the counted loop at guest pc 2690 (`for (s20 = s8; s20 < s8 + s9; ++s20)`), whose
  bound comes from scalar reads."** False: capping its header ordinal (63) leaves **64**
  losses. It also cannot be, by ordering -- it begins past loop C's exit, so an invocation stuck in
  the pc-1911 walk never reaches it. 2026-09-02.

- **"The post-#1927 retained address DMA writes guest memory at `0x24`, so it can genuinely overlap
  every later guest label wait."** False on exact candidate `37eb14e7` for #1732. Raw operands and
  selectors identify the operation as mapped memory to `GDS+0x24`, four bytes, and the CPU defect
  stream proves that excluding this private-share destination accepts only the unrelated scalar
  label protocol while still executing the GDS copy in order. Reintroducing guest-address overlap
  classification makes the exact named wait check fail. In one natural 540-present app run the
  memory-to-GDS positive ordinal reached at least 512, the former ordered-wait and ordered-DMA
  rejection families emitted zero matches, and Astro started `title_controller_ship` then loaded
  `worldmap`. No device loss, fatal, visual, or controlled performance claim is attached. See #1732.

- **"After exact retained `WRITE_DATA` overlays are accepted, the remaining title-load stall is
  another instance of the same memory-effect/wait ambiguity."** False on exact candidate
  `88c61215` in one natural, full-scale, every-submit 360-second run for #1732. The positive-control
  reporter observed at least 16 satisfied ordered waits whose owned exact-base `WRITE_DATA(0)` was
  followed by `RELEASE_MEM32(1)`; nine bounded summaries were emitted (ordinals 1--8 and 16).
  The former rejection family emitted zero summaries and the capped generic log emitted zero
  retained-memory-effect wait warnings. Astro advanced through loaded and started `ps_logo` to
  `LevelDocument Loaded: title_controller_ship [title]`, beyond the earlier 240-second PS-logo
  stall. It did not start that level or load `worldmap` before the bound. Every one of the 12 emitted
  rejection summaries (ordinals 1--8, 16, 32, 64, and 128) instead had an unresolved retained
  **address DMA** (`dma-overlaps=1`, scalar overlay untouched); the generic log reached its cap of 24
  retained-DMA wait warnings. There was no device loss, fatal signal, or visual measurement. The
  next question is the address-DMA dependency, not a broader `WRITE_DATA` relaxation. See #1732.

- **"#1900's post-writeback DCC promotion makes the producer/consumer pair cheaper enough by itself
  to improve world-map throughput."** False in the first comparable whole-workload F8 window after
  merge. On exact master `4e72e423`, a normal native/default run reached `worldmap` before the
  automatic trigger and retained a complete 5.02-second window (`pre=20 post=21 renderer=51
  compute=1359`, zero dropped or unknown-identity records). The exact consumer fell from 30.35 to
  8.95 ms/dispatch versus the retained pre-#1900 window, but the exact producer rose from 27.91 to
  57.72 ms/dispatch. The pair therefore moved from 58.26 to 66.67 ms per cycle. This cross-revision
  capture localized the frontier rather than proving a whole-build regression; do not continue
  optimizing the old consumer or quote #1900 alone as a gameplay/FPS win. The exact producer arm and
  allocation-reuse acceptance above close the mechanism question. See #1732.

- **"The post-#1900 producer increase comes from slower shader execution or DCC retile."** False on
  exact selected-producer arms. Before allocation reuse, GPU dispatch was 3.112 ms and retile was
  5.990 ms, essentially their retained pre-#1900 values of 3.122 and 5.934 ms. The new cost was the
  post-writeback cache leaf: 32.155 ms total and 30.915 ms on binding 65 alone. Reusing the exact
  unpinned allocation at `41b37177` reduced those values to 3.587 and 2.406 ms while preserving a
  forced upload on 68/68 dispatches; selected total fell from 60.451 to 27.667 ms. The mechanism
  mutation restores replacement, and the ordinary shader/retile leaves do not move with it. See
  #1732.

- **"The 4K consumer keeps rebuilding a stable image because unrelated GPU-write notifications
  falsely invalidate its cache entry."** False on exact master `215d7e86` in the natural 720-present
  exact-hash arms for #1732. Consumer `0x5005a8100` / `0x05975892ababe69f` used the 3840x2160 target
  at `0x520440000` 172 times: its first use skipped the upload even though producer
  `0x50057b800` / `0xa5e27ec0def1a807` had just published an ordinary full-range GPU write in the
  same submit, proving that the notification alone does not force a rebuild. Every one of the later
  171 changed uses had a real intervening write from that producer, and the provenance positive
  control attributed all 171 watched ordinary writebacks to the consumer itself with no missing
  intervals. A second uncapped gate census matched both programs 249 times and found identical
  public 3840x2160 RGBA typed-storage/device gates at that address, but the producer's binding 65 was
  never a cache candidate or persistent while the consumer's binding 73 always was. This excludes
  spurious invalidation of unchanged bytes; the later exact six-input gate census below resolves the
  then-open renderer-ownership-versus-DCC question. See #1732.

- **"Renderer ownership prevents Astro's 4K producer from retaining the image consumed by the next
  dispatch."** False on exact diagnostic revision `a65a7a39` in one natural 720-present, full-scale,
  every-submit arm for #1732. The self-validating transfer selector matched both exact programs 249
  times and observed 498 storage gates for each role. Both roles reported zero renderer-owned gates,
  while the producer reported only 249/498 DCC-safe gates and the consumer reported 498/498. The
  first real producer gate for binding 65 at `0x520440000` was exact storage with persistent caching
  enabled but had `dcc-cache-safe=0`, so it was neither a candidate nor persistent. The first
  consumer gate for binding 73 at the same target had the same relevant gates except
  `dcc-cache-safe=1`, and was both a candidate and persistent. This is consistent with the existing
  successful producer writeback making that target's compressed metadata fully expanded (`0xff`)
  before the consumer dispatch. The run returned normally, reached the world map, completed all 720
  presents without device loss, and emitted exactly one bounded storage-detail record per role. Its
  timing selector was deliberately not armed with a phase/image timer and correctly ended
  `INVALID-zero-matches`, so this result makes no phase-timing claim. The exact cache frontier is the
  producer's pre-dispatch compressed DCC state, not renderer ownership. See #1732.

- **"A timeline submit with `dmas=0` contains no GDS counter reset."** False for timeline versions
  through v9. The timeline derived its DMA census exclusively from `GpuState::dma_copies`, the
  ordered-execution vector for address-backed copies. Immediate fills, rejected packets, and GDS
  offset destinations never entered that vector, so Astro's reset packets were invisible even when
  decoded and executed. Timeline v10 adds an execution-neutral raw `DMA_DATA` journal with the exact
  PM4 order/operands/selectors plus an uncapped original count and explicit truncation flag. Older
  retained timelines cannot answer reset-versus-dispatch ordering; recapture that question with v10.

- **"The four GDS resets are missing, late, or separated from producer `0x5006eac00`."** False on
  master `baef68d7` in the rendered high-half diagnostic run for #1732. Timeline v10 captured 1,022
  producer submits, and every one had the same exact raw-PM4 sequence: zero GDS offsets
  `0xc70/0xc74/0xc78/0xc7c` at producer-order deltas `-33/-31/-29/-27`, read them to guest memory at
  `-20/-18/-16/-14`, run the producer, then read them again at `+3/+5/+7/+9`. All 7,788 recorded
  submit journals were complete (`dma_journals_truncated=0`); the bounded 180-second run reached
  1,008 guest flips and 3,023 live presents by 173.5 seconds instead of reproducing the historical
  frame-17 stall. This rules out missing/late reset ordering and supports the high-half GDS address
  interpretation, but it is **not a fix claim**: the old stall did not reproduce on this revision.

- **"The high-half GDS arm avoids the runaway only because Astro stalls or all four producer
  outputs collapse to `(1,1,1)`."** False in the same retained v10 run. The uncapped
  `PROSPER_COMPUTELOG_CODE=0x5006eac00` writeback trace contains 1,022 successful producer blocks;
  every block has exactly one writeback for each of the four stable indirect-argument addresses.
  `0x5074063c0` has 61 distinct tuples with `groups_x` ranging from 1 to 3,401 and both rising and
  falling, while `0x50740a520` has 25 distinct tuples ranging from 1 to 96. The other two lists stay
  at one, so the arm produces a mixed, changing workload rather than a blanket one-group result.
  Independently, guest progress reaches 1,008 flips and 3,023 live presents with no Vulkan failure.
  The exact same trace format on the retained low-half positive control has 329 successful producer
  blocks before its first `VK_ERROR_DEVICE_LOST`: the first list grows monotonically from 1 to
  1,006,872 and the other three from 1 to 328. The high-half arm therefore changes the counter
  mechanism from cross-frame accumulation to bounded per-frame values; it does not merely stop the
  subject. Retained-log SHA-256 values are `94e7ae5aaa081465c64da6ea929cb145e6f60a33d9501c1ba7a3eebb033c7b20`
  (high v10) and `b788c537585789aeec71963fcb7fb8f0c81f9fcfac111103ee640f7308d36285`
  (low-half control). See #1732.

- **"Astro Bot's unbounded indirect dispatch (#1742) is caused by the dropped GDS counter resets."**
  False, and measured rather than argued. The guest does reset GDS counters with `DMA_DATA` packets
  whose destination selector names a GDS offset, and prosper *was* discarding every one of them —
  that is a real defect, fixed in #1750 / PR #1751, restoring **343 writes per routed run where 0
  landed before**. It changes nothing here: with the lever demonstrably moved, `groups_x` still runs
  1, 1, 2, 3, 4, 5, 7, 15, 6711, 26783, 40167, 66927. Whatever accumulates that count is elsewhere.
- **"The count is something prosper derives or inflates."** False. `0x500571000` is an *indirect*
  dispatch; `resolve_indirect_dispatch_arguments` reads the value verbatim from guest memory at
  `0x5074063c0` (an address stable across runs), and that memory already holds the growing series.
- **"A CP-DMA / WRITE_DATA writes the count."** False. `PROSPER_DMA_WATCH_DST=0x5074063c0` (on master)
  over a routed run reports **zero** hits. The sole writer is compute program `0x5006eac00` — every
  write `compute-buffer`, nothing else — established with `PROSPER_PROVENANCE_ADDR`, which is **added
  in PR #1752 and is not on master**; until that lands, reproduce this with that branch.
- **"#1743's 87,551 failing dispatches are 87,551 independent failures."** False. They are one
  `VK_ERROR_DEVICE_LOST` and its casualties: for `0x5006eac00`, 329 successes at submits 1..2341 and
  249 failures at 2349..4333, with **zero successes after the first failure**. The device is lost once
  and never recovers. Reproduce the failure reason on master with
  `PROSPER_COMPUTELOG_CODE=0x5006eac00`, which un-gags the `if (trace)` failure paths.
- **"The device loss has some cause other than the dispatch size."** False, and this is what makes
  #1742 upstream of #1743. Capping the workgroup count prevents it outright: unclamped, the device is
  lost at ~submit 2345 after 329 successes; with the cap the same route reaches submit 3373 with
  **458 successes and zero device losses**. The cap is `PROSPER_MAX_DISPATCH_GROUPS=N`, also **added in
  PR #1752 and not on master** — it is a diagnostic that computes wrong results and must never be used
  as a fix.
- **"`0x500571000`'s `missing-entry-vcc` refusal is protecting a live entry VCC value."** False,
  decoded rather than argued (#3231). `shader_inspect` on the program's own dumped bytes
  (`exec_cs_500571000.bin`, 3,596 dwords / 2,374 instructions) puts `s_barrier` at pc 220 and pc 313,
  so the region the dispatcher declined at pc 314 is the **final barrier phase**, and its entry block
  runs pc 314 to its `s_cbranch_execz` terminator at pc 325. Inside it: pc 314/317 are SMEM loads,
  pc 320 is a `v_cmp` into **s10** (an ordinary SGPR mask, not VCC — the issue body omits it),
  **pc 322 is `VOPC op=0xc3 dst=special:106`, the first instruction in the region to touch VCC at
  all**, and only then do pc 323 (`s_<logical>_b64 vcc, vcc, s[10:11]`) and pc 324
  (`s_mov_b64 exec, vcc`) read it. Nothing on any path could observe what the dispatcher stored at
  function entry, so the gate was refusing a whole full-screen lighting consumer for a value that is
  dead. Relaxed for exactly that shape in #3231; the refusal stands for every entry block that reads
  VCC first, writes only half the pair, or leaves the define to a successor block.
- **"The title logo's background flickers because a depth clear is lost, or depth is read from stale
  guest bytes, or the temporal pass samples an old copy."** False, all three (2026-12-25). Every frame's
  HTILE clear is delivered, the lighting pass reads the retained depth image, and every target the
  temporal pass samples is the live GPU image; turning off in-place guest memory and submit parking did
  not help either. In the bad frames the title splits its geometry pass over two command buffers and
  ends one with AGC's rectangle under `DB_RENDER_CONTROL.RESUMMARIZE_ENABLE` (0x10). prosper drew it
  with the inherited depth state, so its constant 0.5 replaced the whole depth image and every later
  depth-tested draw failed. It is a depth-metadata operation and is no longer drawn.
