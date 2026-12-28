#!/usr/bin/env python3
"""Ask the AMD GPU in this machine what an instruction returns.

The manual leaves things unsaid: how a conversion rounds, what a NaN becomes, which bits a shift
ignores. This runs the instruction on real hardware instead of guessing.

    isa_probe.py 'v_cvt_pk_u8_f32 v5, v1, 0, 0' 0.5 1.5 2.5 300.0 -1.0 nan
    isa_probe.py 'v_mul_legacy_f32 v5, v1, v2' 0.0,inf 2.0,3.0

Each argument is one lane: up to four comma-separated values for v1 to v4, as floats (with a point,
or inf/nan) or integers (0x.. or decimal). The result is what the instructions leave in v5; v6 and
up, s8 and up and vcc are free. --denorms keeps 32-bit denormals.

It needs hsa-rocr-devel, llvm-mc and /dev/kfd. The GPU is a later generation than the console's, so
use it for instructions whose description did not change, and say in the code that it was measured.
"""
import argparse
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
PROLOGUE = """
s_mov_b32 s3, exec_lo
s_load_b128 s[4:7], s[0:1], 0
s_waitcnt 0
v_and_b32 v0, 0x3ff, v0
v_lshlrev_b32 v31, 4, v0
global_load_b128 v[1:4], v31, s[4:5]
s_waitcnt 0
"""
EPILOGUE = """
s_mov_b32 exec_lo, s3
v_lshlrev_b32 v31, 2, v0
global_store_b32 v31, v5, s[6:7]
s_endpgm
"""


def word(text):
    """The 32-bit pattern a value on the command line stands for."""
    if re.fullmatch(r"[-+]?(\d*\.\d*(e[-+]?\d+)?|inf|nan)", text.lower()):
        try:
            return struct.unpack("<I", struct.pack("<f", float(text)))[0]
        except OverflowError:
            sys.exit(f"{text} is not a 32-bit float")
    return int(text, 0) & 0xFFFFFFFF


def encoding(listing):
    """The machine code in an llvm-mc --show-encoding listing."""
    found = re.findall(r"encoding: \[([^\]]*)\]", listing)
    return bytes(int(b, 16) for line in found for b in line.split(","))


def as_float(value):
    return struct.unpack("<f", struct.pack("<I", value))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("code", help="instructions, separated by ;")
    parser.add_argument("lanes", nargs="+")
    parser.add_argument("--mcpu", default="gfx1151")
    parser.add_argument("--denorms", action="store_true")
    args = parser.parse_args([a if not re.match(r"-[\d.i]", a) else " " + a for a in sys.argv[1:]])

    source = PROLOGUE + args.code.replace(";", "\n") + EPILOGUE
    assembled = subprocess.run(
        ["llvm-mc", "-triple=amdgcn", f"-mcpu={args.mcpu}", "-mattr=+wavefrontsize32",
         "--show-encoding"], input=source, capture_output=True, text=True, check=False)
    if assembled.returncode or "error:" in assembled.stderr:
        sys.exit(assembled.stderr)
    lanes = [[word(v) for v in lane.strip().split(",")] for lane in args.lanes]
    with tempfile.TemporaryDirectory() as scratch:
        code = pathlib.Path(scratch) / "code.bin"
        code.write_bytes(encoding(assembled.stdout))
        runner = pathlib.Path(scratch) / "isa_probe"
        subprocess.run(["g++", "-O1", "-o", runner, HERE / "isa_probe.cpp", "-lhsa-runtime64"],
                       check=True)
        words = [f"{w:x}" for lane in lanes for w in (lane + [0, 0, 0, 0])[:4]]
        run = subprocess.run([runner, code, "0xf0" if args.denorms else "0xc0", *words],
                             capture_output=True, text=True, check=False)
    if run.returncode:
        sys.exit(run.stderr or f"isa_probe failed ({run.returncode})")
    for lane, result in zip(args.lanes, run.stdout.split()):
        value = int(result, 16)
        print(f"{lane.strip():>24}  ->  0x{value:08x}  {value:>11}  {as_float(value):g}")


if __name__ == "__main__":
    main()
