#!/usr/bin/env python3
"""Where the threads of a running prosper spend their time, on Windows (stack_profile.py is Linux).

  python tools/perf/win_stack_profile.py --pid 1234 --seconds 10
  python tools/perf/win_stack_profile.py --pid 1234 --thread 5678 --under execute_live_compute

Pauses one thread at a time, walks its stack with the unwind tables of the images and lets it go on.
Functions of the program are named from its own symbol table (`nm`, which must be on PATH), those of
system libraries from their exports. Needs no administrator rights and no change to the program.

A sample says where a thread IS, so shares are of wall time: a thread that waits is counted in the
wait. Without --thread it watches the threads that used the most processor time in the first seconds.
Guest code has no unwind tables: a stack that ends there says "guest code". Frames without a symbol
are shown as module+offset, never dropped. Exit code 2: no stack could be read at all.

While a thread is paused, prosper cannot raise a guest exception on it. A run that logs
`already-suspended` was disturbed by this tool, and a Unity game may then hang. End the tool with
Ctrl-C if you must: killing it can leave a thread of the game paused.
"""

import argparse
import bisect
import collections
import ctypes
import re
import shutil
import subprocess
import sys
import time
from ctypes import wintypes

WAITING = re.compile(
    r"^(Nt|Zw)(WaitFor|DelayExecution|RemoveIoCompletion|YieldExecution|"
    r"SignalAndWait|ReleaseKeyedEvent)"
)
SYSTEM = {
    "ntdll.dll",
    "kernel32.dll",
    "kernelbase.dll",
    "ucrtbase.dll",
    "msvcrt.dll",
    "win32u.dll",
    "user32.dll",
    "libwinpthread-1.dll",
}
MAX_FRAMES = 64


class Symbols:
    """Names for addresses of one image, from `nm -n -C` output."""

    def __init__(self, lines, preferred_base, size):
        self.size, self.starts, self.names = size, [], []
        for line in lines:
            address, _, rest = line.partition(" ")
            kind, _, name = rest.partition(" ")
            if kind not in ("t", "T", "w", "W") or not name or name.startswith("."):
                continue
            offset = int(address, 16) - preferred_base
            if 0 <= offset < size and (not self.starts or offset >= self.starts[-1]):
                self.starts.append(offset)
                self.names.append(shorten(name))

    def name(self, offset):
        at = bisect.bisect_right(self.starts, offset) - 1
        return self.names[at] if at >= 0 else None


def shorten(name):
    """A demangled name without its parameters and template arguments."""
    name = re.sub(r"\(anonymous namespace\)", "{anon}", name)
    out, depth = [], 0
    for i, char in enumerate(name):
        if char in "<(" and not name[:i].endswith("operator"):
            depth += 1
        elif char in ">)" and depth:
            depth -= 1
        elif depth == 0:
            out.append(char)
    text = "".join(out).replace(" const", "").strip()
    return text.split(" [clone")[0] or name


def classify(stack):
    """(state, site, callers): what a stack of (module, name) frames, innermost first, says.

    `site` is the innermost frame outside the system libraries, with the system function it called.
    """
    if not stack:
        return "unreadable", "unreadable", []
    state = "waiting" if WAITING.match(stack[0][1] or "") else "running"
    frames = [
        f"{m}!{n}" if m not in ("", "guest") else (n or "guest code")
        for m, n in stack
        if m not in SYSTEM
    ]
    innermost = f"{stack[0][0]}!{stack[0][1]}"
    if not frames:
        return state, innermost, []
    inside = f" (in {innermost})" if stack[0][0] in SYSTEM else ""
    return state, frames[0] + inside, frames[1:]


def report(samples, under=None, top=25):
    """Text for one thread's [(module, name), ...] stacks."""
    states, sites, inclusive, paths = (collections.Counter() for _ in range(4))
    considered = 0
    for stack in samples:
        state, site, callers = classify(stack)
        frames = [site, *callers]
        if under and not any(under in frame for frame in frames):
            continue
        considered += 1
        states[state] += 1
        sites[(state, site)] += 1
        inclusive.update(set(frames))
        paths[" < ".join(frames[:4])] += 1
    lines = [
        f"samples {considered} of {len(samples)}"
        + (f" under '{under}'" if under else "")
        + ": "
        + ", ".join(f"{k} {v / max(1, considered):.0%}" for k, v in states.most_common())
    ]

    def table(title, counter, text):
        lines.append(f"  {title}")
        lines.extend(
            f"    {count / considered:6.1%}  {text(key)[:170]}"
            for key, count in counter.most_common(top)
        )

    if considered:
        table("innermost function outside the system", sites, lambda k: f"[{k[0]}] {k[1]}")
        table("anywhere on the stack", inclusive, str)
        table("with its callers", paths, str)
    return "\n".join(lines)


if sys.platform == "win32":
    K = ctypes.WinDLL("kernel32", use_last_error=True)
    D = ctypes.WinDLL("dbghelp", use_last_error=True)
    P = ctypes.WinDLL("psapi", use_last_error=True)
    K.OpenProcess.restype = K.OpenThread.restype = wintypes.HANDLE
    K.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    for function in (K.SuspendThread, K.ResumeThread, K.CloseHandle):
        function.argtypes = [wintypes.HANDLE]
    K.SuspendThread.restype = wintypes.DWORD
    K.GetThreadContext.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    K.GetThreadTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(ctypes.c_uint64)] * 4
    K.GetThreadDescription.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_wchar_p)]
    D.SymInitializeW.argtypes = [wintypes.HANDLE, wintypes.LPCWSTR, wintypes.BOOL]
    D.SymFromAddr.argtypes = [
        wintypes.HANDLE,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_void_p,
    ]
    D.StackWalk64.argtypes = [
        wintypes.DWORD,
        wintypes.HANDLE,
        wintypes.HANDLE,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ] + [ctypes.c_void_p] * 4
    P.EnumProcessModulesEx.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.DWORD,
    ]
    P.GetModuleFileNameExW.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.LPWSTR,
        wintypes.DWORD,
    ]
    P.GetModuleInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]


class ThreadEntry(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD),
        ("usage", wintypes.DWORD),
        ("tid", wintypes.DWORD),
        ("pid", wintypes.DWORD),
        ("base", wintypes.LONG),
        ("delta", wintypes.LONG),
        ("flags", wintypes.DWORD),
    ]


class ModuleInfo(ctypes.Structure):
    _fields_ = [("base", ctypes.c_void_p), ("size", wintypes.DWORD), ("entry", ctypes.c_void_p)]


class Address(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_uint64),
        ("segment", ctypes.c_uint16),
        ("mode", ctypes.c_uint32),
    ]


class StackFrame(ctypes.Structure):
    _fields_ = [
        ("pc", Address),
        ("ret", Address),
        ("frame", Address),
        ("stack", Address),
        ("bstore", Address),
        ("table", ctypes.c_void_p),
        ("params", ctypes.c_uint64 * 4),
        ("far", wintypes.BOOL),
        ("virtual", wintypes.BOOL),
        ("reserved", ctypes.c_uint64 * 3),
        ("help", ctypes.c_uint8 * 256),
    ]


CONTEXT_SIZE, CONTEXT_FLAGS, CONTEXT_RSP, CONTEXT_RBP, CONTEXT_RIP = 1232, 0x30, 0x98, 0xA0, 0xF8
CONTEXT_AMD64_CONTROL_INTEGER = 0x100003


class Process:
    def __init__(self, pid):
        self.pid = pid
        self.handle = K.OpenProcess(0x0410, False, pid)  # query information, read memory
        if not self.handle:
            raise OSError(f"cannot open process {pid}: error {ctypes.get_last_error()}")
        D.SymSetOptions(0x2 | 0x4)  # undecorated names, loaded when first needed
        if not D.SymInitializeW(self.handle, None, True):
            raise OSError(f"dbghelp cannot read process {pid}: error {ctypes.get_last_error()}")
        self.modules, self.cache = [], {}
        handles, needed = (ctypes.c_void_p * 1024)(), wintypes.DWORD()
        P.EnumProcessModulesEx(self.handle, handles, ctypes.sizeof(handles), needed, 3)
        for module in handles[: needed.value // 8]:
            info, path = ModuleInfo(), ctypes.create_unicode_buffer(1024)
            P.GetModuleInformation(self.handle, module, ctypes.byref(info), ctypes.sizeof(info))
            P.GetModuleFileNameExW(self.handle, module, path, 1024)
            name = path.value.rsplit("\\", 1)[-1].lower()
            self.modules.append((info.base or 0, info.size, name, path.value))
        base, size, self.name, path = self.modules[0]
        self.modules.sort()
        self.bases = [module[0] for module in self.modules]
        self.symbols = self._own_symbols(path, size)

    @staticmethod
    def _own_symbols(path, size):
        nm = shutil.which("nm")
        if not nm:
            raise OSError("nm is not on PATH; without it no function of the program has a name")
        with open(path, "rb") as file:
            head = file.read(4096)
        pe = int.from_bytes(head[60:64], "little")
        preferred = int.from_bytes(head[pe + 24 + 24 : pe + 24 + 32], "little")
        text = subprocess.run(
            [nm, "-n", "-C", "--defined-only", path],
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
        ).stdout
        return Symbols(text.splitlines(), preferred, size)

    def frame(self, address):
        known = self.cache.get(address)
        if known:
            return known
        at = bisect.bisect_right(self.bases, address) - 1
        if at < 0 or address >= self.bases[at] + self.modules[at][1]:
            result = ("guest", "guest code")
        else:
            base, _, module, _ = self.modules[at]
            if module == self.name:
                result = ("", self.symbols.name(address - base) or f"{module}+0x{address - base:x}")
            else:
                buffer, shift = ctypes.create_string_buffer(88 + 512), ctypes.c_uint64()
                ctypes.memmove(buffer, (88).to_bytes(4, "little"), 4)  # SizeOfStruct
                ctypes.memmove(ctypes.addressof(buffer) + 80, (512).to_bytes(4, "little"), 4)
                found = D.SymFromAddr(self.handle, address, ctypes.byref(shift), buffer)
                name = ctypes.string_at(ctypes.addressof(buffer) + 84).decode(errors="replace")
                # An export far below the address is another function's name.
                near = found and shift.value < 0x2000
                result = (module, name if near else f"+0x{address - base:x}")
        self.cache[address] = result
        return result

    def threads(self):
        snapshot, entry, found = K.CreateToolhelp32Snapshot(4, 0), ThreadEntry(), []
        entry.size = ctypes.sizeof(entry)
        more = K.Thread32First(wintypes.HANDLE(snapshot), ctypes.byref(entry))
        while more:
            if entry.pid == self.pid:
                found.append(entry.tid)
            more = K.Thread32Next(wintypes.HANDLE(snapshot), ctypes.byref(entry))
        K.CloseHandle(snapshot)
        return found


class Thread:
    def __init__(self, tid):
        self.tid = tid
        self.handle = K.OpenThread(0x004A, False, tid)  # suspend, context, query
        self.samples, self.failed, self.paused = [], 0, 0.0
        raw = ctypes.create_string_buffer(CONTEXT_SIZE + 16)
        self.raw, self.at = raw, (ctypes.addressof(raw) + 15) & ~15

    def cpu(self):
        times = [ctypes.c_uint64() for _ in range(4)]
        if not self.handle or not K.GetThreadTimes(self.handle, *map(ctypes.byref, times)):
            return 0.0
        return (times[2].value + times[3].value) / 1e7

    def name(self):
        text = ctypes.c_wchar_p()
        K.GetThreadDescription(self.handle, ctypes.byref(text))
        return text.value or ""

    def register(self, offset):
        return ctypes.c_uint64.from_address(self.at + offset).value

    def sample(self, process):
        ctypes.memset(self.at, 0, CONTEXT_SIZE)
        ctypes.c_uint32.from_address(self.at + CONTEXT_FLAGS).value = CONTEXT_AMD64_CONTROL_INTEGER
        started, addresses = time.perf_counter(), []
        if K.SuspendThread(self.handle) == 0xFFFFFFFF:
            self.failed += 1
            return
        try:
            if K.GetThreadContext(self.handle, self.at):
                frame = StackFrame()
                for part, offset in (
                    (frame.pc, CONTEXT_RIP),
                    (frame.stack, CONTEXT_RSP),
                    (frame.frame, CONTEXT_RBP),
                ):
                    part.offset, part.mode = self.register(offset), 3  # flat
                while len(addresses) < MAX_FRAMES and D.StackWalk64(
                    0x8664,
                    process.handle,
                    self.handle,
                    ctypes.byref(frame),
                    self.at,
                    None,
                    ctypes.cast(D.SymFunctionTableAccess64, ctypes.c_void_p),
                    ctypes.cast(D.SymGetModuleBase64, ctypes.c_void_p),
                    None,
                ):
                    if not frame.pc.offset:
                        break
                    addresses.append(frame.pc.offset)
        finally:
            K.ResumeThread(self.handle)
        self.paused += time.perf_counter() - started
        if not addresses:
            self.failed += 1
            return
        stack = []
        for i, address in enumerate(addresses):
            # A return address may be the first byte of the next function; the call is before it.
            stack.append(process.frame(address - (1 if i else 0)))
            if stack[-1][0] == "guest":
                break  # no unwind tables: whatever follows is a guess
        self.samples.append(stack)


def busiest(process, count, seconds):
    threads = [Thread(tid) for tid in process.threads()]
    before = [thread.cpu() for thread in threads]
    time.sleep(seconds)
    used = sorted(
        ((thread.cpu() - was) / seconds, thread.tid, thread)
        for thread, was in zip(threads, before, strict=True)
    )[::-1]
    return [(share, thread) for share, _, thread in used[:count] if share >= 0.01]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--rate", type=float, default=100, help="samples per second and thread")
    parser.add_argument("--threads", type=int, default=4, help="how many of the busiest")
    parser.add_argument("--thread", type=int, action="append", help="thread id; repeatable")
    parser.add_argument("--under", help="only stacks with this text in a function name")
    parser.add_argument("--top", type=int, default=25)
    options = parser.parse_args()
    if sys.platform != "win32":
        parser.error("Windows only; use stack_profile.py on Linux")
    process = Process(options.pid)
    chosen = (
        [(None, Thread(tid)) for tid in options.thread]
        if options.thread
        else busiest(process, options.threads, 2.0)
    )
    started = time.perf_counter()
    due = started
    while (now := time.perf_counter()) < started + options.seconds:
        for _, thread in chosen:
            thread.sample(process)
        due = max(due + 1 / options.rate, now)
        time.sleep(max(0.0, due - time.perf_counter()))
    elapsed = time.perf_counter() - started
    for share, thread in chosen:
        used = "" if share is None else f", used {share:.0%} of a core before"
        print(
            f"== thread {thread.tid} {thread.name()}{used}; paused {thread.paused / elapsed:.1%} "
            f"of the time by this tool; unreadable samples: {thread.failed}"
        )
        print(report(thread.samples, options.under, options.top))
    return 0 if any(thread.samples for _, thread in chosen) else 2


if __name__ == "__main__":
    sys.exit(main())
