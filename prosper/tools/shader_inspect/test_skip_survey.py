#!/usr/bin/env python3
"""Pin skip_survey.py's patterns to the emitter's own format strings.

WHY THIS FILE EXISTS, and why the arms grep C++ rather than feed the patterns a handcrafted line.

`skip_survey.py` counts lines the renderer prints. Its worst failure is not a crash: it is a pattern
that silently stops matching, because then every title reports **zero refused shaders** and that is
indistinguishable from good news. The survey's numbers are published on #3464, so a silent zero
would be believed.

A test that builds its own input in the format the pattern expects cannot detect this -- it passes
forever while the emulator prints something else entirely. That is instrument trap 272, measured on
this repository three days ago: `flip_pacing_report.py` required `[ev] GpuFlip t=<seconds>`, the
emitter never wrote a timestamp, and the tool parsed zero flips from every real log in its existence
while its self-test passed, because the self-test composed `f"[ev] GpuFlip t={t:.3f}"` itself.

So the arms below read the PRODUCING SOURCE. They fail if the emitter's format string changes shape,
which is the event that would otherwise silently zero the survey.

    python test_skip_survey.py            # from anywhere in the checkout
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]                       # <root>/prosper/tools/shader_inspect/x.py
sys.path.insert(0, str(HERE.parent))

import skip_survey  # noqa: E402


RENDER_RUNNER = REPO / "prosper" / "tests" / "fixtures" / "render_runner.h"
APP_MAIN = REPO / "prosper" / "frontends" / "prosper-app" / "main.cpp"

failures = []


def check(name, ok, detail=""):
    if ok:
        print("ok   - %s" % name)
    else:
        failures.append(name)
        print("FAIL - %s %s" % (name, detail))


def source(path):
    return path.read_text(encoding="utf-8", errors="replace")


def main() -> int:
    if not RENDER_RUNNER.exists():
        print("cannot find %s -- run from inside the checkout" % RENDER_RUNNER, file=sys.stderr)
        return 2

    rr = source(RENDER_RUNNER)
    app = source(APP_MAIN)

    # ---- the emitter still prints what SKIP looks for ------------------------------------------
    # Matched against the format string itself, not against a line this test wrote.
    check("the skip emitter still exists in render_runner.h",
          '"[render] skip draw=%zu fs=%016llx: fragment shader requires subgroup size %u "' in rr,
          "-- the skip line's format string changed shape; SKIP will match nothing and every "
          "title will report zero")
    check("the skip emitter still carries the why= field",
          '"why=%s)' in rr,
          "-- SKIP requires why=; without it the reason histogram silently empties")

    # ---- the ADMIT line, which is the whole of finding B1 ---------------------------------------
    check("the native-width admit emitter still exists",
          '"[render] native-width fragment vote: subgroup %u -> %u "' in rr,
          "-- an allowlisted title's wave-any shaders would become invisible with no admitted count")
    # Every field the ADMIT regex depends on, not just the prefix. The prefix arm above stayed green
    # while the emitter gained an `fs=` field and the regex -- anchored on `(why=...)` -- silently
    # matched nothing, reporting admitted=0 for a whole corpus. A pin that only checks the start of a
    # line cannot see a change at the end of it.
    check("the admit emitter still carries why= and fs= in the order the regex reads them",
          '"(why=0x%x fs=%016llx)' in rr,
          "-- the ADMIT regex reads why= then fs=; reordering or dropping either silently zeroes "
          "the admitted column")

    # ---- the fps emitter -------------------------------------------------------------------------
    check("the fps emitter still prints '<n> fps (<m> frames'",
          'fps (%llu frames' in app or 'fps (%zu frames' in app or 'fps (%u frames' in app,
          "-- FPS will match nothing and every row will read 0 frames")

    # ---- the patterns match a line built FROM the format string, not from the pattern ------------
    # Still not a substitute for the greps above: this proves the pattern parses the shape, while
    # the greps prove the shape is what the emulator emits.
    skip_line = ('[render] skip draw=13 fs=0000000000000016: fragment shader requires subgroup '
                 'size 64 (device range 32..32 required-stages=0x3fff subgroup-stages=0x3fff '
                 'ops=0x7ff required-ops=0x1 control=1 gds=0 fragment-atomics=1 why=0x2 wave-any)')
    m = skip_survey.SKIP.findall(skip_line)
    check("SKIP extracts hash, width and reason from a real skip line",
          m == [("0000000000000016", "64", "0x2", " wave-any")], repr(m))

    # A reason set with no names, which the emitter can produce, must not break the pattern.
    none_line = skip_line.replace("why=0x2 wave-any)", "why=0x0 none)")
    check("SKIP survives a reason set with no named bits",
          len(skip_survey.SKIP.findall(none_line)) == 1)

    # The emitter's REAL shape, fs= included. Written by hand once and left stale is how
    # the previous version of this arm passed while the regex matched nothing.
    admit_line = ("[render] native-width fragment vote: subgroup 64 -> 32 "
                  "(why=0x2 fs=00000000000000a2)")
    check("ADMIT extracts the widths and reason from a real admit line",
          skip_survey.ADMIT.findall(admit_line) == [("64", "32", "0x2")])

    # The two must not overlap: an admit line counted as a refusal would invert the finding it
    # exists to report.
    check("ADMIT does not match a skip line", not skip_survey.ADMIT.findall(skip_line))
    # The partial-wave tier (#3464) is a second admit line with its own shape; pinned the same way
    # against the emitter's format string, so the admitted column cannot silently lose that tier.
    check("the partial-wave admit emitter still exists with the fields ADMIT_PARTIAL reads",
          '"[render] partial-wave fragment: subgroup %u -> %u..%u "' in rr and
          '"(why=0x%x fs=%016llx)' in rr,
          "-- the partial-wave admit line changed shape; its shaders would vanish from `admitted`")
    partial_line = ("[render] partial-wave fragment: subgroup 64 -> 32..32 "
                    "(why=0x43 fs=00000000000000b7)")
    check("ADMIT_PARTIAL extracts the widths and reason from a real partial-wave line",
          skip_survey.ADMIT_PARTIAL.findall(partial_line) == [("64", "32", "32", "0x43")])
    check("the two admit tiers do not match each other's lines",
          not skip_survey.ADMIT.findall(partial_line) and
          not skip_survey.ADMIT_PARTIAL.findall(admit_line))
    check("ADMIT_PARTIAL does not match a skip line",
          not skip_survey.ADMIT_PARTIAL.findall(skip_line))
    check("SKIP does not match an admit line", not skip_survey.SKIP.findall(admit_line))

    check("FPS extracts the frame count",
          skip_survey.FPS.findall("[app] 22.5 fps (480 frames, gpu-present)") == ["480"])

    # ---- live admission is explicit and title-independent ----------------------------------------
    live = source(REPO / "prosper" / "frontends" / "shared" / "live" / "live_renderer.cpp")
    check("live wave admission has no legacy title list",
          "kNativeFragmentVoteTitles" not in live and "native_fragment_vote_width" not in live)
    check("proven admission is explicitly selected by the app",
          "prosper::gpu::FragmentWavePolicy::ProvenVotes" in app)
    check("proven emitter carries every parsed field",
          '"[render] proven fragment votes: subgroup 64 -> independent "' in rr and
          '"(uniform=%u dead=%u neutral=%u lane=%u fs=%016llx)' in rr)
    proven_line = ("[render] proven fragment votes: subgroup 64 -> independent "
                   "(uniform=2 dead=3 neutral=4 lane=5 fs=00000000000000ab)")
    check("ADMIT_PROVEN extracts proof counts and shader identity",
          skip_survey.ADMIT_PROVEN.findall(proven_line) == [("2", "3", "4", "5", "00000000000000ab")])
    check("ADMIT_PROVEN still reads historical logs without a lane or neutral count",
          skip_survey.ADMIT_PROVEN.findall(proven_line.replace(" lane=5", "")) ==
          [("2", "3", "4", "", "00000000000000ab")] and
          skip_survey.ADMIT_PROVEN.findall(proven_line.replace(" neutral=4 lane=5", "")) ==
          [("2", "3", "", "", "00000000000000ab")])
    check("ADMIT_PROVEN counts lane-only admissions",
          skip_survey.ADMIT_PROVEN.findall(
              "[render] proven fragment votes: subgroup 64 -> independent "
              "(uniform=0 dead=0 neutral=0 lane=5 fs=00000000000000ab)") ==
          [("0", "0", "0", "5", "00000000000000ab")])
    check("ADMIT_PROVEN refuses malformed neutral counts rather than guessing",
          not skip_survey.ADMIT_PROVEN.findall(proven_line.replace("neutral=4", "neutral=unknown")))
    check("ADMIT_PROVEN counts neutral-only admissions with zero legacy proof counts",
          skip_survey.ADMIT_PROVEN.findall(proven_line.replace("uniform=2 dead=3", "uniform=0 dead=0")) ==
          [("0", "0", "4", "5", "00000000000000ab")])
    check("proven admission does not match refusal or legacy patterns",
          not skip_survey.SKIP.findall(proven_line) and not skip_survey.ADMIT.findall(proven_line) and
          not skip_survey.ADMIT_PARTIAL.findall(proven_line) and not skip_survey.ADMIT_PROVEN.findall(skip_line))
    check("the survey explanation describes general admission, not the removed title list",
          "ALLOWLISTED TITLES ONLY" not in source(HERE.parent / "skip_survey.py") and
          "no title allowlist participates in live" in source(HERE.parent / "skip_survey.py"))

    # N7: `admitted` is a shader count only because the emitter dedupes on shader identity
    # before printing. Nothing else pins that, so a refactor dropping the guard would turn
    # the column into a draw count with no test noticing -- the exact units confusion the
    # module docstring warns about, arriving through the other door.
    check("the admit emitter still dedupes on shader identity",
          "native_width_logged.insert(shader_key).second" in rr,
          "-- admitted would become a DRAW count while still labelled shaders")
    check("the proven admit emitter dedupes on source shader identity",
          "proven_logged.insert(shader_key).second" in rr,
          "-- proven admissions would become draw counts rather than shader counts")

    # --- the route actually reaches the title -------------------------------------------------
    # `snapshots.json` stores `pad_script` relative to `prosper/`, and the emulator resolves it
    # against ITS OWN working directory. Passing the stored string through made every routed run
    # print one line -- "[pad] ... cannot open route file: scripts/.../x.pad" -- and then boot with
    # NO INPUT AT ALL, sit on the title screen for the whole route, and return a plausible shader
    # count. Three routes and the committed baseline were recorded that way before a human noticed
    # the game was still on its title screen.
    #
    # These arms check the two things that failed: that the resolved path EXISTS on disk (the pad
    # file is the survey's actual instrument, so a stale name is a dead instrument), and that a run
    # whose log reports the failure cannot be used as evidence.
    snapshots = REPO / "prosper" / "tools" / "snapshot" / "snapshots.json"
    if snapshots.is_file():
        routes = skip_survey.snapshot_routes(str(snapshots))
        routed = [r for r in routes if r["pad_script"]]
        check("some reviewed routes declare a pad script at all", bool(routed),
              "%d routes, none routed -- the arms below would pass vacuously" % len(routes))
        missing = [r["name"] for r in routed if not Path(r["pad_script"]).is_file()]
        check("every reviewed route's pad script resolves to a file that exists",
              not missing, "missing: %s" % ", ".join(missing))
        absolute = [r["name"] for r in routed if not Path(r["pad_script"]).is_absolute()]
        check("every reviewed route's pad script is made ABSOLUTE before it is handed to the app",
              not absolute,
              "relative, so the app resolves it against its own cwd: %s" % ", ".join(absolute))

    try:
        skip_survey.resolve_pad_script("scripts/nothing/here.pad", str(snapshots))
        raised = False
    except FileNotFoundError:
        raised = True
    check("a route file that does not exist RAISES rather than surveying a boot screen", raised)

    # The runtime half. A path can exist when the corpus starts and still fail to open, so the log
    # is checked too -- and a row that never got its route must not be usable as a baseline or as a
    # comparison, which is exactly what `unjudgeable` decides.
    good = {"exited_early": False, "frames": 900, "device": "some GPU", "elapsed": 150.0,
            "returncode": 0, "pad_failed": "", "routed": True, "pad_entries": 12}
    check("a healthy routed row is judgeable", not skip_survey.unjudgeable(good))
    lost = dict(good, pad_failed="scripts/blasphemous2/reach-first-gameplay.pad")
    why = skip_survey.unjudgeable(lost)
    check("a row whose route file never loaded is NOT judgeable", bool(why), why)
    check("...and says so in terms of the route rather than of frames",
          "route" in why, why)
    check("PAD_FAILED matches the emulator's own wording",
          skip_survey.PAD_FAILED.search(
              "[pad] PROSPER_PAD_SCRIPT: cannot open route file: scripts/x/y.pad") is not None)

    # The POSITIVE requirement. Checking only for the absence of an error is what let trap 274
    # through, because absence is also what a run produces when the emulator never looked at the
    # variable at all -- so a routed row must SHOW that its route loaded, not merely fail to show
    # that it did not.
    silent = dict(good, pad_entries=-1)
    why = skip_survey.unjudgeable(silent)
    check("a routed row whose log never reports a loaded route is NOT judgeable", bool(why), why)
    inert = dict(good, pad_entries=0)
    check("a routed row whose route parsed to zero entries is NOT judgeable",
          bool(skip_survey.unjudgeable(inert)))
    check("an UNROUTED row is unaffected by that requirement",
          not skip_survey.unjudgeable(dict(good, routed=False, pad_entries=-1)))

    # And the line has to be the one the emulator actually prints -- trap 272's rule, since a
    # requirement pinned to a format string nobody emits disqualifies every run forever.
    hle_pad = (REPO / "prosper" / "src" / "hle" / "input" / "hle_pad.cpp").read_text(
        encoding="utf-8", errors="replace")
    check("the emulator still emits the loaded-route line the survey requires",
          '"[pad] PROSPER_PAD_SCRIPT loaded %zu entries from %s' in hle_pad)
    check("PAD_LOADED matches that emitter's wording",
          skip_survey.PAD_LOADED.search(
              "[pad] PROSPER_PAD_SCRIPT loaded 42 entries from C:/x/y.pad") is not None)

    print("\n%d checks failed" % len(failures) if failures else "\nall checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
