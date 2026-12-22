"""Compare two shader-cost result files, or rank one by host instructions per guest instruction.

Everything here is arithmetic on result files, so it needs no driver. A comparison that measured
nothing in common is an error and never "no change", and every program that one side could not
measure is named.
"""

from __future__ import annotations

from collections import Counter
from statistics import median

FORMAT = 1
KEY_STATISTIC = "Instructions"
# Identifiers, not costs. RADV's "Hash" is the hash of the machine code.
IDENTIFIERS = {"Driver pipeline hash", "Hash"}
CODE_HASH = "Hash"
# Percent change buckets for the key statistic, as upper bounds.
BUCKETS = [-10, -5, -2, 0, 2, 5, 10, 25]


class ReportError(Exception):
    """The two files do not support a comparison."""


def _percent(base: float, candidate: float) -> float:
    if base == candidate:
        return 0.0
    return float("inf") if base == 0 else 100.0 * (candidate - base) / base


def _show(percent: float) -> str:
    return "new" if percent == float("inf") else f"{percent:+.2f}%"


def _check_format(result: dict, name: str) -> None:
    if result.get("format") != FORMAT:
        raise ReportError(f"{name}: not a shader-cost result of format {FORMAT}")
    if not result.get("programs"):
        raise ReportError(f"{name}: holds no programs")


def compare(base: dict, candidate: dict) -> dict:
    """Match the programs of two results by name and compute every difference."""
    _check_format(base, "base")
    _check_format(candidate, "candidate")
    if base["environment"] != candidate["environment"]:
        raise ReportError(
            "the two results come from different drivers, so their counts do not compare: "
            f"{base['environment']} and {candidate['environment']}"
        )
    a, b = base["programs"], candidate["programs"]
    rows, one_sided, refused = [], [], []
    for name in sorted(set(a) | set(b)):
        x, y = a.get(name), b.get(name)
        if x is None or y is None:
            one_sided.append((name, "only in the " + ("candidate" if x is None else "base")))
        elif "refused" in x and "refused" in y:
            refused.append((name, y["refused"]))
        elif "refused" in x or "refused" in y:
            side, why = ("base", x) if "refused" in x else ("candidate", y)
            one_sided.append((name, f"{side} refused: {why['refused']}"))
        else:
            rows.append({"name": name, "base": x["stats"], "candidate": y["stats"]})
    if not rows:
        raise ReportError("no program was measured on both sides, so nothing was compared")
    return {"rows": rows, "one_sided": one_sided, "refused": refused}


def totals(rows: list[dict]) -> list[tuple[str, float, float, int, int]]:
    """(statistic, base sum, candidate sum, programs that rose, programs that fell)."""
    shared = set.intersection(*(set(r[side]) for r in rows for side in ("base", "candidate")))
    order = [k for k in rows[0]["base"] if k in shared and k not in IDENTIFIERS]
    out = []
    for key in order:
        pairs = [(r["base"][key], r["candidate"][key]) for r in rows]
        up, down = sum(y > x for x, y in pairs), sum(y < x for x, y in pairs)
        out.append((key, sum(x for x, _ in pairs), sum(y for _, y in pairs), up, down))
    return out


def distribution(rows: list[dict], key: str = KEY_STATISTIC) -> list[tuple[str, int]]:
    """How many programs fall in each percent bucket. An exact zero has its own bucket."""
    counts: Counter = Counter()
    for r in rows:
        p = _percent(r["base"][key], r["candidate"][key])
        if p == 0:
            counts["0%"] += 1
            continue
        low = max([b for b in BUCKETS if b < p], default=None)
        high = min([b for b in BUCKETS if b >= p], default=None)
        label = f"> {low}%" if high is None else f"<= {high}%" if low is None else None
        counts[label or f"{low}% to {high}%"] += 1
    labels = [f"<= {BUCKETS[0]}%"]
    for low, high in zip(BUCKETS, BUCKETS[1:], strict=False):
        labels += (["0%"] if low == 0 else []) + [f"{low}% to {high}%"]
    return [(k, counts[k]) for k in [*labels, f"> {BUCKETS[-1]}%"] if counts[k]]


def worst(rows: list[dict], threshold: float, key: str = KEY_STATISTIC) -> list[tuple]:
    """(percent, name, base, candidate) of the programs that rose by more than `threshold`."""
    moved = [
        (
            _percent(r["base"][key], r["candidate"][key]),
            r["name"],
            r["base"][key],
            r["candidate"][key],
        )
        for r in rows
    ]
    return sorted((m for m in moved if m[0] > threshold), key=lambda m: (-m[0], m[1]))


def format_comparison(result: dict, threshold: float = 2.0, top: int = 25) -> list[str]:
    rows = result["rows"]
    for r in rows:
        if any(KEY_STATISTIC not in r[side] for side in ("base", "candidate")):
            raise ReportError(f"{r['name']}: the driver reported no '{KEY_STATISTIC}' statistic")
    same = sum(
        CODE_HASH in r["base"] and r["base"][CODE_HASH] == r["candidate"].get(CODE_HASH)
        for r in rows
    )
    lines = [
        f"compared {len(rows)} programs: {same} with identical machine code, "
        f"{len(result['refused'])} refused on both sides, {len(result['one_sided'])} one-sided",
        f"{'statistic':<20} {'base':>14} {'candidate':>14} {'change':>9}  up/down",
    ]
    for key, x, y, up, down in totals(rows):
        lines.append(f"{key:<20} {x:>14.10g} {y:>14.10g} {_show(_percent(x, y)):>9}  {up}/{down}")
    lines.append(f"distribution of the change in {KEY_STATISTIC}:")
    lines += [f"  {label:>12}  {count}" for label, count in distribution(rows)]
    risen = worst(rows, threshold)
    lines.append(f"{len(risen)} programs rose by more than {threshold:g}% in {KEY_STATISTIC}")
    lines += [f"  {_show(p):>9} {x:>7.10g} -> {y:<7.10g} {n}" for p, n, x, y in risen[:top]]
    if len(risen) > top:
        lines.append(f"  ... and {len(risen) - top} more (raise --top)")
    for title, entries in (("one-sided", result["one_sided"]), ("refused", result["refused"])):
        lines += [f"{title}: {name}: {why}" for name, why in entries]
    return lines


def rank(result: dict) -> list[tuple[float, str, int, int]]:
    """(host per guest, name, host instructions, guest instructions), most expensive first."""
    _check_format(result, "result")
    rows = []
    for name, program in result["programs"].items():
        guest = program.get("guest_instructions")
        if "stats" in program and guest:
            host = program["stats"][KEY_STATISTIC]
            rows.append((host / guest, name, host, guest))
    if not rows:
        raise ReportError("no program has both a host and a guest instruction count")
    return sorted(rows, key=lambda r: (-r[0], r[1]))


def format_rank(result: dict, top: int = 25) -> list[str]:
    rows = rank(result)
    host, guest = sum(r[2] for r in rows), sum(r[3] for r in rows)
    lines = [
        f"{len(rows)} of {len(result['programs'])} programs ranked: {host} host instructions for "
        f"{guest} guest instructions, {host / guest:.2f} overall, "
        f"median {median(r[0] for r in rows):.2f} per program"
    ]
    lines += [f"  {r:8.2f}  {h:>7} / {g:<6} {n}" for r, n, h, g in rows[:top]]
    lines += [
        f"refused: {n}: {p['refused']}" for n, p in result["programs"].items() if "refused" in p
    ]
    return lines
