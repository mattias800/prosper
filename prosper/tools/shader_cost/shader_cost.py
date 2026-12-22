#!/usr/bin/env python3
"""Measure what the local Vulkan driver makes of prosper's SPIR-V, and compare two builds.

  shader_cost.py measure --compiler DRIVER_COMPILE --inspect SHADER_INSPECT --corpus DIR --out R.json
                         [--only LIST] [--workers 8]
  shader_cost.py measure --compiler DRIVER_COMPILE --out R.json --modules A.spv B.spv ...
  shader_cost.py compare BASE.json CANDIDATE.json [--threshold 2] [--top 25]
  shader_cost.py rank R.json [--top 25]

`measure --corpus` emits every recorded program with that build of shader_inspect, compiles each
distinct module once with the driver's cache off, and records the driver's statistics.

Exit status: 0 done; 1 a program was measured on one side of a comparison only; 2 nothing could be
evaluated (no suitable driver, no programs, results from different drivers).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import re
import select
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cost_report
from partner import PartnerCompiler, fragment_for, vertex_attributes, vertex_for
from spirv_interface import (
    BUILTIN_FRAG_DEPTH,
    BUILTIN_SUBGROUP_LOCAL_INVOCATION,
    Interface,
    InterfaceError,
    read_interface,
)

EXIT_ONE_SIDED, EXIT_NOT_EVALUATED = 1, 2
DEFAULT_WAVE = 64
START_TIMEOUT_S, COMPILE_TIMEOUT_S = 60, 600


class MeasureError(Exception):
    """Nothing could be measured at all."""


def driver_environment() -> dict[str, str]:
    """The environment for the compiler process.

    A cached answer must never stand in for a compile, and a debug or tuning switch left over in
    the caller's shell must not change the machine code, so the driver switches are set outright.
    """
    env = {k: v for k, v in os.environ.items() if k not in ("RADV_PERFTEST", "ACO_DEBUG")}
    env.update(
        RADV_DEBUG="nocache",
        MESA_SHADER_CACHE_DISABLE="true",
        __GL_SHADER_DISK_CACHE="0",
        VK_LOADER_LAYERS_DISABLE="~implicit~",
    )
    return env


# ---- one module -> one job --------------------------------------------------------------------


def _requires_full_subgroups(interface: Interface, wave: int) -> bool:
    """True for the form that maps one guest wave to one subgroup (`compute_entry.cpp`): the live
    renderer asks for that exact subgroup size, so the measurement has to ask for it too."""
    size = interface.local_size
    return (
        BUILTIN_SUBGROUP_LOCAL_INVOCATION in interface.input_builtins
        and size is not None
        and size[0] % wave == 0
    )


def job_for(module: Path, data: bytes, wave: int, partners: PartnerCompiler) -> dict[str, str]:
    """The fields of the driver_compile job that measures this module."""
    interface = read_interface(data)
    if interface.entry != "main":
        raise InterfaceError(f"entry point {interface.entry!r}, expected 'main'")
    job: dict[str, str] = {}
    if interface.stage == "compute":
        job["compute"] = str(module)
        if _requires_full_subgroups(interface, wave):
            job["subgroup"] = str(wave)
    elif interface.stage == "fragment":
        vertex = partners.compile(vertex_for(interface), "vert")
        job.update(measure="fragment", vertex=str(vertex), fragment=str(module))
        job["attrs"] = ",".join(vertex_attributes(interface))
        if interface.outputs:
            job["colors"] = ",".join(f"{o.location}:{o.kind}" for o in interface.outputs)
        if BUILTIN_FRAG_DEPTH in interface.output_builtins:
            job["depth"] = "1"
    else:
        if interface.inputs:
            raise InterfaceError("a vertex module with vertex attributes is not covered")
        fragment = partners.compile(fragment_for(interface), "frag")
        job.update(measure="vertex", vertex=str(module), fragment=str(fragment), colors="0:float")
    if interface.descriptors:
        job["desc"] = ",".join(":".join(map(str, d)) for d in interface.descriptors)
    if interface.push_bytes:
        job["push"] = str(interface.push_bytes)
    return job


# ---- the compiler process ---------------------------------------------------------------------


class DriverProcess:
    """One driver_compile process. A crash or a hang costs one module, not the run."""

    def __init__(self, command: list[str], timeout: float = COMPILE_TIMEOUT_S) -> None:
        self.command, self.timeout = command, timeout
        self.process: subprocess.Popen | None = None
        self.environment: dict | None = None

    def start(self) -> dict:
        self.process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=driver_environment(),
        )
        hello = self._read(START_TIMEOUT_S)
        if hello is None:
            self.process.kill()
            _out, err = self.process.communicate()
            raise MeasureError(
                err.decode(errors="replace").strip() or "driver_compile said nothing"
            )
        self.environment = hello
        return hello

    def _read(self, timeout: float) -> dict | None:
        """One answer, or None when the process died or stayed silent."""
        assert self.process and self.process.stdout
        ready, _, _ = select.select([self.process.stdout], [], [], timeout)
        line = self.process.stdout.readline() if ready else b""
        return json.loads(line) if line.endswith(b"\n") else None

    def compile(self, job: dict[str, str]) -> dict:
        if self.process is None or self.process.poll() is not None:
            self.start()
        assert self.process and self.process.stdin
        self.process.stdin.write(("\t".join(f"{k}={v}" for k, v in job.items()) + "\n").encode())
        self.process.stdin.flush()
        answer = self._read(self.timeout)
        if answer is None:
            try:  # a dead process closes its output a moment before it can be waited for
                how = f"exit {self.process.wait(timeout=5)}"
            except subprocess.TimeoutExpired:
                how = f"no answer in {self.timeout:g} s"
            self.close()
            return {"refused": f"the driver process failed on this module: {how}"}
        if not answer["ok"]:
            return {"refused": answer["why"]}
        programs = answer["executables"]
        if len(programs) != 1:
            return {"refused": f"{len(programs)} machine programs for one stage, expected one"}
        return {"subgroup": programs[0]["subgroup"], "stats": programs[0]["stats"]}

    def close(self) -> None:
        if self.process:
            self.process.kill()
            self.process.wait()
            for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
                pipe.close()
            self.process = None


def compile_all(command: list[str], jobs: dict[str, dict], workers: int) -> tuple[dict, dict]:
    """Compile every job. Returns (environment, answer by job name)."""
    first = DriverProcess(command)
    environment = first.start()
    todo: queue.SimpleQueue = queue.SimpleQueue()
    for name in jobs:
        todo.put(name)
    answers: dict[str, dict] = {}
    failures: list[BaseException] = []

    def work(driver: DriverProcess) -> None:
        try:
            while True:
                name = todo.get_nowait()
                answers[name] = driver.compile({"job": str(len(answers)), **jobs[name]})
        except queue.Empty:
            pass
        except BaseException as err:
            failures.append(err)
        finally:
            driver.close()

    drivers = [first] + [DriverProcess(command) for _ in range(min(workers, len(jobs)) - 1)]
    threads = [threading.Thread(target=work, args=(d,)) for d in drivers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failures:
        raise MeasureError(f"a compile worker failed: {failures[0]!r}")
    return environment, answers


# ---- corpus -----------------------------------------------------------------------------------


def emit(inspect: str, corpus: Path, name: str, stage: str, mode: str, out: Path) -> dict:
    """Write the module one build emits for one corpus entry; the flags match shader_corpus.py."""
    blob = corpus / name
    cmd = [inspect, str(blob)]
    if mode == "replay":
        cmd += ["--inputs", str(blob.with_suffix(".inputs"))]
        cmd += ["--assume-front-face", "--assume-single-sample"]
    else:
        cmd += ["--stage", stage] + (["--synthetic-table"] if stage != "compute" else [])
    done = subprocess.run([*cmd, "--spirv-out", str(out)], capture_output=True)
    text = done.stdout.decode(errors="replace")
    wave = re.search(r"^inputs stage=.* wave=(\d+)", text, re.M)
    return {"module": out, "wave": int(wave.group(1)) if wave else DEFAULT_WAVE}


def guest_instructions(inspect: str, blob: Path) -> int | None:
    """How many guest instructions the program holds, up to its end."""
    done = subprocess.run([inspect, str(blob)], capture_output=True)
    found = re.search(r"^file=.* instructions=(\d+) ", done.stdout.decode(errors="replace"), re.M)
    return int(found.group(1)) if found else None


def corpus_entries(corpus: Path, only: Path | None) -> list[tuple[str, str, str]]:
    """(program, stage, mode). `stage` mode compiles a graphics program against a made-up resource
    table, so it needs no recorded inputs and one entry per distinct code is enough. shader_inspect
    has no such mode for compute."""
    programs = json.loads((corpus / "manifest.json").read_text())["programs"]
    wanted = None
    if only:
        lines = only.read_text().splitlines()
        wanted = {re.split(r"[\s|]+", x)[0] for x in lines if x.strip() and not x.startswith("#")}
        missing = sorted(wanted - set(programs))
        if missing:
            raise MeasureError(
                f"{len(missing)} listed programs are not in the corpus: {missing[0]}"
            )
    entries, seen = [], set()
    for name, e in sorted(programs.items()):
        chosen = wanted is None or name in wanted
        if chosen and (corpus / name).with_suffix(".inputs").exists():
            entries.append((name, e["stage"], "replay"))
        code = (e["stage"], e["code_sha256"])
        if e["stage"] != "compute" and code not in seen:
            seen.add(code)
            if chosen:
                entries.append((name, e["stage"], "stage"))
    return entries


def emit_corpus(args, directory: Path) -> tuple[dict[str, dict], int]:
    """Emit every entry. Returns the written modules by name, and how many entries wrote none."""
    entries = corpus_entries(args.corpus, args.only)

    def one(numbered):
        index, (name, stage, mode) = numbered
        made = emit(args.inspect, args.corpus, name, stage, mode, directory / f"{index}.spv")
        if not made["module"].exists():
            return f"{name}#{mode}", None
        made["guest_instructions"] = guest_instructions(args.inspect, args.corpus / name)
        return f"{name}#{mode}", made

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(one, enumerate(entries)))
    return {n: m for n, m in results if m}, sum(m is None for _, m in results)


# ---- commands ---------------------------------------------------------------------------------


def measure_modules(modules: dict[str, dict], command: list[str], workers: int, partners) -> dict:
    """Compile each distinct module once and give every program that shares it the same answer."""
    jobs, programs = {}, {}
    for name, module in modules.items():
        data = module["module"].read_bytes()
        wave = module.get("wave", DEFAULT_WAVE)
        sha = hashlib.sha256(data).hexdigest()
        entry = programs[name] = {"module_sha256": sha}
        if module.get("guest_instructions"):
            entry["guest_instructions"] = module["guest_instructions"]
        try:
            if f"{sha}/{wave}" not in jobs:
                jobs[f"{sha}/{wave}"] = job_for(module["module"], data, wave, partners)
            entry["job"] = f"{sha}/{wave}"
        except InterfaceError as err:
            entry["refused"] = str(err)
    if not programs:
        raise MeasureError("no module to measure")
    environment, answers = compile_all(command, jobs, workers)
    for entry in programs.values():
        if "job" in entry:
            entry.update(answers[entry.pop("job")])
    return {"format": cost_report.FORMAT, "environment": environment, "programs": programs}


def run_measure(args) -> int:
    # Absolute: a bare name would otherwise be looked up in PATH.
    command = [str(args.compiler.resolve())] + (
        [str(args.device)] if args.device is not None else []
    )
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        partners = PartnerCompiler(Path(tmp))
        silent = 0
        if args.modules:
            modules = {str(m): {"module": m} for m in args.modules}
        else:
            modules, silent = emit_corpus(args, Path(tmp))
        result = measure_modules(modules, command, args.workers, partners)
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    refused = {n: p["refused"] for n, p in result["programs"].items() if "refused" in p}
    distinct = len({p["module_sha256"] for p in result["programs"].values()})
    print(
        f"measured {len(modules) - len(refused)} of {len(modules)} modules "
        f"({distinct} distinct) on {result['environment']}; {silent} corpus entries emit no module"
    )
    for name, why in refused.items():
        print(f"refused: {name}: {why}")
    return 0


def run_compare(args) -> int:
    base, candidate = (json.loads(p.read_text()) for p in (args.base, args.candidate))
    result = cost_report.compare(base, candidate)
    print("\n".join(cost_report.format_comparison(result, args.threshold, args.top)))
    return EXIT_ONE_SIDED if result["one_sided"] else 0


def run_rank(args) -> int:
    print("\n".join(cost_report.format_rank(json.loads(args.result.read_text()), args.top)))
    return 0


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    m = commands.add_parser("measure")
    m.set_defaults(run=run_measure)
    m.add_argument("--compiler", type=Path, required=True, help="the driver_compile executable")
    m.add_argument("--out", type=Path, required=True)
    source = m.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus", type=Path)
    source.add_argument("--modules", type=Path, nargs="+")
    m.add_argument("--inspect", help="the shader_inspect build that emits the corpus modules")
    m.add_argument("--only", type=Path, help="a file whose first field per line names a program")
    m.add_argument("--workers", type=int, default=8)
    m.add_argument("--device", type=int, help="Vulkan device index; default: first hardware device")
    m.add_argument("--scratch", type=Path, help="where to put the emitted modules")
    c = commands.add_parser("compare")
    c.set_defaults(run=run_compare)
    c.add_argument("base", type=Path)
    c.add_argument("candidate", type=Path)
    c.add_argument("--threshold", type=float, default=2.0, help="percent")
    c.add_argument("--top", type=int, default=25)
    r = commands.add_parser("rank")
    r.set_defaults(run=run_rank)
    r.add_argument("result", type=Path)
    r.add_argument("--top", type=int, default=25)
    args = parser.parse_args(argv)
    if args.command == "measure" and args.corpus and not args.inspect:
        parser.error("--corpus needs --inspect")
    return args


def main(argv: list[str]) -> int:
    args = parse(argv)
    try:
        return args.run(args)
    except (MeasureError, cost_report.ReportError) as err:
        print(f"shader_cost: {err}", file=sys.stderr)
        return EXIT_NOT_EVALUATED


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
