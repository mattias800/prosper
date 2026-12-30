#!/usr/bin/env python3
"""Check actual backend decisions and selectors, with full compute logging disabled.

The executable verifies shader output, external-mutation repair and publication independently.
This wrapper requires the corresponding per-owner evidence, so empty output cannot pass a
positive arm. Each process starts with a fresh buffer cache and lazy diagnostic selectors.
"""

import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from compute_buffer_cache_report import summarize

PREFIX = "[compute-buffer-timing] "
FIXTURE = "[buffer-timing-fixture] "
BYTES = 2 << 20
# sync_compute_buffer_blocks' granularity (compute_buffer_bytes.hpp).
BLOCK = 64 << 10
# The control switch that restores a full-binding copy on a cached refresh (#4660).
BLOCK_SYNC_SWITCH = "PROSPER_NO_COMPUTE_BLOCK_SYNC"
TIMERS = (
    "setup_ms validation_ms upload_compare_ms upload_copy_ms upload_map_ms "
    "upload_watch_ms writeback_ms result_compare_ms guest_copy_ms guest_layout_ms "
    "result_map_ms result_watch_ms baseline_ms notify_ms source_validation_ms provenance_ms"
).split()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def fields(line, prefix):
    pairs = [part.split("=", 1) for part in line[len(prefix):].split()]
    require(all(len(pair) == 2 for pair in pairs), f"malformed record: {line}")
    result = dict(pairs)
    require(len(result) == len(pairs), f"duplicate fields: {line}")
    return result


def number(row, key):
    return int(row[key], 0)


def check_upload_matches_reported_span(row):
    """The differential upload's end-to-end contract (#3697).

    The comparison reports an inclusive differing extent and the upload copies exactly that. Tying
    `uploaded-bytes` to `diff-span-bytes` holds whatever the fixture's data happens to be, so it
    cannot be satisfied by an accident of the fixture the way a fixed constant could.
    """
    uploaded = number(row, "uploaded-bytes")
    if number(row, "diff-observed"):
        span = number(row, "diff-span-bytes")
        require(0 < span <= number(row, "bytes"),
                f"reported differing span {span} outside the binding")
        require(uploaded == span,
                f"upload copied {uploaded} bytes but the comparison reported {span} differing")
    else:
        require(uploaded == 0,
                f"upload copied {uploaded} bytes although no difference was reported")


def refreshed_bytes(changed_blocks, block_sync):
    """Bytes a cache HIT uploads by exact comparison when `changed_blocks` 64 KiB blocks changed.

    A hit compares guest memory against the retained buffer's OWN mapped bytes -- the GPU buffer
    itself, host-coherent, not a snapshot or a remembered baseline -- so a block that compares
    equal there already holds the right bytes and needs no copy. Since #4660 the refresh therefore
    copies only the differing blocks; the control switch restores the full-binding copy. Fresh and
    recycled allocations never reach this path: a cache miss creates the buffer and takes the
    pooled-full diff-span upload checked by check_upload_matches_reported_span.
    """
    return changed_blocks * BLOCK if block_sync else BYTES


def expect(row, **wanted):
    for key, value in wanted.items():
        key = key.replace("_", "-")
        actual = number(row, key) if isinstance(value, int) else row[key]
        require(actual == value,
                f"dispatch {row['dispatch']} owner {row['owner']}: "
                f"{key}={actual!r}, expected {value!r}")


def check_selected(rows, witness, block_sync=True):
    require(len(rows) == 8, f"expected eight unique owner records, got {len(rows)}")
    grouped = {}
    identities = set()
    for row in rows:
        identity = (number(row, "submit"), number(row, "dispatch"), number(row, "owner"))
        require(identity not in identities, f"duplicate owner record {identity}")
        identities.add(identity)
        dispatch = identity[1]
        grouped.setdefault(dispatch, []).append(row)
        expect(row, submit=3407, order=dispatch * 10, ok=1,
               code=number(witness, "code"), hash=number(witness, "hash"),
               owner_resolved=1, host_backed=0, host_key=0, semantic=0,
               logical_bytes=BYTES, bytes=BYTES, guest_bytes=BYTES,
               writable=1, atomic=0, persistent=1)
        for timer in TIMERS:
            value = float(row[timer])
            require(math.isfinite(value) and value >= 0, f"invalid {timer}: {row[timer]}")
    require(set(grouped) == set(range(1, 8)), f"wrong dispatch census: {sorted(grouped)}")
    # A disabled clock can preserve every decision and byte counter. Require a positive measured
    # interval over the whole workload, while allowing short individual leaf timers to round to 0.
    for timer in ("setup_ms", "writeback_ms"):
        require(sum(float(row[timer]) for row in rows) > 0,
                f"positive arm collected no {timer}")
    for dispatch in range(1, 7):
        require(len(grouped[dispatch]) == 1, f"alias duplicated at dispatch {dispatch}")
        expect(grouped[dispatch][0], owner=0, owner_index=0, aliases=1, bindings="0,1")
    initial_address = number(grouped[1][0], "addr")
    require(all(number(grouped[n][0], "addr") == initial_address for n in range(1, 7)),
            "same-address cache sequence lost its identity")
    cold = grouped[1][0]
    expect(cold, cache="miss", validation="pooled-full", upload_skipped=0,
           compared_bytes=BYTES, baseline="created",
           gpu_compare="ineligible", writeback="changed",
           result_compared_bytes=BYTES, guest_copied_bytes=BYTES)
    # A fresh Vulkan allocation's initial contents are unspecified, and since #3697 the cold path
    # uploads only the bytes that DIFFER rather than the whole extent -- so its byte count is not a
    # constant this test can name. Two earlier versions both failed to say anything useful: `in
    # (0, BYTES)` rejected a legal partial span and passed only because the fixture fills guest
    # memory uniformly against a zero-filled allocation, and `0 <= n <= BYTES` is close to vacuous
    # because the field parses unsigned, so only the upper bound survives.
    #
    # Assert the IDENTITY instead, which is fixture-independent: the upload copied exactly the
    # extent the comparison reported. That is the one link neither side otherwise tests --
    # test_compute_buffer_diff_span proves the span is exact, and this proves the production backend
    # actually uploads it rather than reporting one number and copying another.
    check_upload_matches_reported_span(cold)
    journal = grouped[2][0]
    expect(journal, cache="hit", validation="journal", upload_skipped=1,
           compared_bytes=0, uploaded_bytes=0, gpu_compare="unchanged",
           writeback="gpu-unchanged", result_compared_bytes=0, guest_copied_bytes=0)
    exact = grouped[3][0]
    expect(exact, cache="hit", validation="full", upload_skipped=1,
           compared_bytes=BYTES, uploaded_bytes=0, gpu_compare="unchanged",
           writeback="gpu-unchanged", result_compared_bytes=0, guest_copied_bytes=0)
    watched = number(witness, "watch") == 1
    for dispatch in (4, 6):
        row = grouped[dispatch][0]
        expect(row, cache="hit", validation="watch" if watched else "full",
               upload_skipped=1, compared_bytes=0 if watched else BYTES,
               uploaded_bytes=0, gpu_compare="unchanged", writeback="gpu-unchanged",
               result_compared_bytes=0, guest_copied_bytes=0)
        if watched:
            expect(row, dirty_watch_chunks=0, total_watch_chunks=2)
    repaired = grouped[5][0]
    expect(repaired, cache="hit", validation="dirty-chunks" if watched else "full",
           upload_skipped=0, compared_bytes=(1 << 20) if watched else BYTES,
           # The external write changes one word, in the first block.
           uploaded_bytes=(1 << 20) if watched else refreshed_bytes(1, block_sync),
           gpu_compare="ineligible", writeback="changed",
           result_compared_bytes=BYTES, guest_copied_bytes=BYTES)
    if watched:
        expect(repaired, dirty_watch_chunks=1, total_watch_chunks=2)
    separated = grouped[7]
    require(len(separated) == 2, "distinct storage buffers must report two owners")
    owners = {number(row, "owner"): row for row in separated}
    require(set(owners) == {0, 1}, "distinct buffer bindings lost an owner")
    for owner, row in owners.items():
        expect(row, owner_index=owner, aliases=0, bindings=str(owner))
    require(number(owners[0], "addr") == initial_address and
            number(owners[1], "addr") != initial_address,
            "distinct-address arm must retain the old identity and add a new one")
    expect(owners[0], cache="hit", upload_skipped=1, writeback="gpu-unchanged")
    expect(owners[1], cache="miss", validation="pooled-full", compared_bytes=BYTES,
           baseline="created", writeback="changed", guest_copied_bytes=BYTES)


def check_promotion(rows, witness, block_sync=True):
    require(len(rows) == 9, f"expected nine promotion owner records, got {len(rows)}")
    indexed = {number(row, "dispatch"): row for row in rows}
    require(set(indexed) == set(range(1, 10)), "duplicate/missing promotion dispatch")
    cpu_result = witness["mode"] == "promotion-cpu"
    watched = number(witness, "watch") == 1
    address = number(indexed[1], "addr")
    for dispatch, row in indexed.items():
        expect(row, submit=3407 + dispatch, order=dispatch * 10, ok=1,
               code=number(witness, "code"), hash=number(witness, "hash"),
               addr=address, owner=0, owner_index=0, owner_resolved=1,
               aliases=1, bindings="0,1", host_backed=0, host_key=0, semantic=0,
               logical_bytes=BYTES, bytes=BYTES, guest_bytes=BYTES,
               writable=1, atomic=0, persistent=1)
        for timer in TIMERS:
            require(math.isfinite(float(row[timer])) and float(row[timer]) >= 0,
                    f"invalid {timer}: {row[timer]}")
        changed = dispatch in (1, 3, 8)
        expect(row, cache="miss" if dispatch == 1 else "hit",
               upload_skipped=0 if changed else 1,
               writeback="changed" if changed else "unchanged" if cpu_result else "gpu-unchanged",
               gpu_compare="ineligible" if changed or cpu_result else "unchanged",
               result_compared_bytes=BYTES if changed or cpu_result else 0,
               guest_copied_bytes=BYTES if changed else 0)
        if cpu_result:
            expect(row, baseline="disabled")
        if dispatch == 1:
            expect(row, validation="pooled-full", compared_bytes=BYTES)
            if not cpu_result:
                expect(row, baseline="created")
            # Same identity as the cold row above.
            check_upload_matches_reported_span(row)
        elif dispatch == 8 and watched:
            expect(row, validation="dirty-chunks", dirty_watch_chunks=1, total_watch_chunks=2,
                   compared_bytes=1 << 20, uploaded_bytes=1 << 20)
        elif dispatch in (7, 9) and watched:
            expect(row, validation="watch", dirty_watch_chunks=0, total_watch_chunks=2,
                   compared_bytes=0, uploaded_bytes=0)
        else:
            # Dispatch 3 changes data[0] (first block) and the last word (last block); dispatch 8
            # changes data[0] only. The fixture's correct() check proves the last-block word
            # reached the GPU buffer, so these counts cannot be met by copying too little.
            blocks = 2 if dispatch == 3 else 1
            expect(row, validation="full", compared_bytes=BYTES,
                   uploaded_bytes=refreshed_bytes(blocks, block_sync) if changed else 0)
            if watched:
                # 2: first unchanged validation; 3: mutation resets the ladder. 4 and 5
                # accumulate two new validations. 6 arms before its third full comparison;
                # the setup census still saw zero preexisting watches on that acquisition.
                expect(row, dirty_watch_chunks=0, total_watch_chunks=0)
    for timer in ("setup_ms", "writeback_ms"):
        require(sum(float(row[timer]) for row in rows) > 0,
                f"promotion arm collected no {timer}")


def check_census(lines, rows):
    summaries = [fields(line, "[compute-buffer-cache] ") for line in lines
                 if line.startswith("[compute-buffer-cache] ")]
    owners = [fields(line, "[compute-buffer-cache-owner] ") for line in lines
              if line.startswith("[compute-buffer-cache-owner] ")]
    require(len(summaries) == 8, "census must include all eight completed dispatches")
    key_fields = ("addr", "host-key", "bytes", "semantic", "logical-bytes", "binding-bytes")
    clocks = []
    last = {}
    for dispatch, summary in enumerate(summaries, 1):
        group = [r for r in owners if number(r, "dispatch") == dispatch]
        count = 1 if dispatch < 7 else 2
        require(number(summary, "dispatch") == dispatch and
                number(summary, "complete") == 1 and
                number(summary, "entries") == count and number(summary, "emitted") == count and
                number(summary, "ok") == 1 and number(summary, "completion-unproven") == 0 and
                summary["phase"] == "before-cleanup", "wrong census summary")
        require(len(group) == count, "census dropped or duplicated owners")
        require(len({tuple(r[k] for k in key_fields) for r in group}) == count,
                "census collapsed distinct keys")
        require(sum(number(r, "primary-allocation-bytes") +
                    number(r, "result-allocation-bytes") for r in group) ==
                number(summary, "bytes"), "census charges do not sum to residency")
        require(number(summary, "bytes") <= number(summary, "limit"), "cache exceeds cap")
        clock = number(summary, "clock")
        clocks.append(clock)
        active = {number(r, "addr") for r in rows if number(r, "dispatch") == dispatch}
        for row in group:
            address = number(row, "addr")
            require(number(row, "pins") == int(address in active), "wrong pre-cleanup pin count")
            require(number(row, "primary-allocation-bytes") >= BYTES and
                    number(row, "result-allocation-bytes") >= BYTES,
                    "primary and baseline must be separately charged")
            require(number(row, "last-use") <= clock, "owner access lies after snapshot")
            if address not in active:
                require(number(row, "last-use") == last[address], "idle owner falsely looks reused")
            elif address in last:
                require(number(row, "last-use") > last[address], "active owner lost reuse evidence")
            last[address] = number(row, "last-use")
    require(all(a < b for a, b in zip(clocks, clocks[1:], strict=False)), "cache clock did not advance")
    require(len(owners) == 10, "census owner population mismatch")
    report = summarize(lines)
    require(report["snapshots"] == 8 and len(report["owners"]) == 2,
            "offline reader lost the known cache population")
    observed = sorted(report["owners"], key=lambda r: r["pinned_snapshots"])
    require(observed[0]["pinned_snapshots"] == 1 and
            observed[0]["observed_last_use_values"] == 1 and
            observed[1]["pinned_snapshots"] == 8 and
            observed[1]["observed_last_use_values"] == 8,
            "offline reader confuses an idle owner with an actively reused one")
    # A same-address key in a different materialization domain is still a separate owner.
    summary = summaries[0].copy()
    summary.update(entries="2", emitted="2", bytes=str(number(summary, "bytes") * 2))
    first = owners[0].copy()
    alternate = dict(first, semantic=str(number(first, "semantic") + 1),
                     **{"last-use": str(number(first, "last-use") + 1)})
    summary["clock"] = alternate["last-use"]
    def record(prefix, row):
        return prefix + " " + " ".join(f"{k}={v}" for k, v in row.items())
    pair = [record("[compute-buffer-cache]", summary),
            record("[compute-buffer-cache-owner]", first),
            record("[compute-buffer-cache-owner]", alternate)]
    require(len(summarize(pair)["owners"]) == 2,
            "offline reader collapsed a same-address materialization key")
    # Independently corrupt real records: the reader must reject missing/truncated evidence,
    # duplicate keys, broken accounting and resets rather than report a convincing partial census.
    first_owner = next(line for line in lines if line.startswith("[compute-buffer-cache-owner] "))
    first_summary = next(line for line in lines if line.startswith("[compute-buffer-cache] "))
    mutants = [[], [line for line in lines if line != first_owner],
               [*lines, first_owner],
               [line.replace("complete=1", "complete=0") for line in lines],
               [line.replace("last-use=1 ", "last-use=999999 ") for line in lines],
               [line.replace("clock=1 ", "clock=999999 ") for line in lines],
               [*lines, first_summary],
               [first_owner],
               [line.replace("ok=1 ", "ok=2 ") for line in lines],
               [line.replace("content-valid=1", "content-valid=2") for line in lines]]
    # Preserve row counts so these reach the accounting/key checks, not the count check.
    bad_charge = first.copy()
    bad_charge["primary-allocation-bytes"] = str(number(first, "primary-allocation-bytes") + 1)
    mutants.append([pair[0], record("[compute-buffer-cache-owner]", bad_charge), pair[2]])
    mutants.append([pair[0], pair[1], pair[1]])
    over_budget = dict(summary, limit=str(number(summary, "bytes") - 1))
    mutants.append([record("[compute-buffer-cache]", over_budget), *pair[1:]])
    backwards = list(lines)
    for index, line in enumerate(backwards):
        if line.startswith("[compute-buffer-cache-owner] "):
            row = fields(line, "[compute-buffer-cache-owner] ")
            if number(row, "dispatch") == 8 and number(row, "pins") == 1:
                row["last-use"] = "1"
                backwards[index] = record("[compute-buffer-cache-owner]", row)
    mutants.append(backwards)
    for mutant in mutants:
        try:
            summarize(mutant)
        except ValueError:
            pass
        else:
            raise AssertionError("offline reader accepted corrupted/missing census")


def run_fixture(binary, mode, directory, block_sync=True):
    # These tests intentionally control diagnostic/cache policy. Preserve driver/validation
    # settings so running the ctest under the validation-layer wrapper still validates Vulkan.
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("PROSPER_COMPUTE") and
                   key not in {"PROSPER_NO_PERSISTENT_COMPUTE_BUFFERS",
                               "PROSPER_NO_PERSISTENT_COMPUTE_BUFFER_RESULTS",
                               BLOCK_SYNC_SWITCH}}
    environment["PROSPER_RUN_REPEATED_DISPATCHES"] = "1"   # the fixture's are all the same
    if not block_sync:
        environment[BLOCK_SYNC_SWITCH] = "1"
    if mode != "selected":
        environment["PROSPER_COMPUTE_BUFFER_CACHE_CENSUS"] = "1"
    result = subprocess.run([str(binary), mode, str(directory)], env=environment,
                            capture_output=True,
                            text=True, timeout=120, check=False)
    # Keep all layer messages visible to the outer suite's validation scanner, including success.
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    require(result.returncode == 0, f"{mode}: fixture failed with {result.returncode}")
    lines = result.stderr.splitlines()
    require(f"{FIXTURE}success mode={mode}" in lines, f"{mode}: no successful execution witness")
    witnesses = [fields(line, FIXTURE) for line in lines
                 if line.startswith(FIXTURE + "mode=")]
    require(len(witnesses) == 1, f"{mode}: expected one fixture identity")
    require(witnesses[0]["mode"] == mode, "fixture mode mismatch")
    rows = [fields(line, PREFIX) for line in lines if line.startswith(PREFIX)]
    census_lines = [line for line in lines if line.startswith("[compute-buffer-cache")]
    if mode == "cache-census":
        check_selected([r for r in rows if number(r, "dispatch") <= 7], witnesses[0])
        check_census(lines, rows)
    elif mode in ("selected", "capture-armed"):
        check_selected(rows, witnesses[0], block_sync)
    elif mode in ("promotion", "promotion-cpu"):
        check_promotion(rows, witnesses[0], block_sync)
    else:
        require(not rows, f"{mode}: rejected selector/capture gate emitted buffer records")
    if mode in ("selected", "wrong-code", "wrong-hash", "disabled", "capture-idle"):
        require(not census_lines, f"{mode}: disabled/unselected cache census emitted rows")
    return witnesses[0]


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_compute_buffer_timing_runtime.py FIXTURE_EXECUTABLE")
    binary = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="compute-buffer-timing-") as scratch:
        witnesses = []
        errors = []
        # The full-copy control arm pins both sides of #4660's switch: the same fixture, the same
        # mutations, and only the refresh granularity differs.
        arms = [(mode, True) for mode in (
            "selected", "wrong-code", "wrong-hash", "disabled", "capture-idle", "capture-armed",
            "promotion", "promotion-cpu", "cache-census")] + [("promotion", False)]
        for mode, block_sync in arms:
            name = mode if block_sync else f"{mode}-full-copy"
            directory = Path(scratch) / name
            directory.mkdir()
            try:
                witnesses.append(run_fixture(binary, mode, directory, block_sync))
            except AssertionError as error:
                # Run both promotion implementations even when the first exposes a defect.
                errors.append(f"{name}: {error}")
        require(not errors, "\n".join(errors))
        require(len({row["hash"] for row in witnesses}) == 1,
                "selector controls did not execute the same compiled guest shader")
    print("compute buffer runtime: owner decisions, six selectors and three promotion arms passed")


if __name__ == "__main__":
    main()
