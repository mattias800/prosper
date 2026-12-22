"""Tests for the shader cost tool: the comparison logic, the SPIR-V reader and the real driver.

The driver tests need the built `driver_compile` (PROSPER_DRIVER_COMPILE), a Vulkan device that
reports pipeline executable statistics, and glslangValidator. Without any of them they skip and say
which one is missing.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cost_report
import shader_cost
import spirv_interface as si
from partner import fragment_for, vertex_attributes, vertex_for

ENVIRONMENT = {"device": "D", "driver": "d", "version": "1"}


def result(environment=ENVIRONMENT, **programs):
    return {"format": 1, "environment": environment, "programs": programs}


def measured(instructions, code=None, guest=None):
    stats = {
        "Instructions": instructions,
        "Code size": instructions * 4,
        "Hash": code or instructions,
    }
    return {"stats": stats, **({"guest_instructions": guest} if guest else {})}


# ---- comparison ---------------------------------------------------------------------------------


def test_totals_and_the_risen_program_are_reported():
    base = result(a=measured(100), b=measured(50), c=measured(10))
    candidate = result(a=measured(103), b=measured(49), c=measured(10))
    text = "\n".join(cost_report.format_comparison(cost_report.compare(base, candidate)))
    assert "compared 3 programs: 1 with identical machine code" in text
    assert "160            162    +1.25%  1/1" in text
    assert "1 programs rose by more than 2%" in text
    assert "+3.00%     100 -> 103     a" in text


def test_an_empty_comparison_is_an_error_and_never_no_change():
    with pytest.raises(cost_report.ReportError, match="holds no programs"):
        cost_report.compare(result(), result())
    with pytest.raises(cost_report.ReportError, match="nothing was compared"):
        cost_report.compare(result(a=measured(1)), result(b=measured(1)))
    refused = result(a={"refused": "x"})
    with pytest.raises(cost_report.ReportError, match="nothing was compared"):
        cost_report.compare(refused, refused)


def test_results_from_two_drivers_do_not_compare():
    other = {**ENVIRONMENT, "version": "2"}
    with pytest.raises(cost_report.ReportError, match="different drivers"):
        cost_report.compare(result(a=measured(1)), result(other, a=measured(1)))


def test_a_refused_or_missing_program_is_named():
    base = result(a=measured(1), b=measured(1), c={"refused": "both"}, d=measured(1))
    candidate = result(a=measured(1), b={"refused": "bad module"}, c={"refused": "both"})
    comparison = cost_report.compare(base, candidate)
    assert comparison["one_sided"] == [
        ("b", "candidate refused: bad module"),
        ("d", "only in the base"),
    ]
    text = "\n".join(cost_report.format_comparison(comparison))
    assert "one-sided: b: candidate refused: bad module" in text
    assert "refused: c: both" in text


def test_distribution_buckets_hold_every_program_once():
    pairs = [(100, 100), (100, 101), (100, 102), (100, 103), (100, 200), (100, 80), (100, 99)]
    rows = [{"base": {"Instructions": x}, "candidate": {"Instructions": y}} for x, y in pairs]
    assert cost_report.distribution(rows) == [
        ("<= -10%", 1),
        ("-2% to 0%", 1),
        ("0%", 1),
        ("0% to 2%", 2),
        ("2% to 5%", 1),
        ("> 25%", 1),
    ]


def test_rank_orders_by_host_per_guest_instruction():
    rows = cost_report.rank(
        result(a=measured(100, guest=100), b=measured(90, guest=10), c={"refused": "x"})
    )
    assert [(r[1], r[0]) for r in rows] == [("b", 9.0), ("a", 1.0)]
    with pytest.raises(cost_report.ReportError):
        cost_report.rank(result(a=measured(1)))


def test_exit_status_separates_one_sided_from_not_evaluated(tmp_path, capsys):
    def write(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return str(path)

    full = write("full", result(a=measured(1), b=measured(2)))
    partial = write("partial", result(a=measured(1)))
    empty = write("empty", result())
    assert shader_cost.main(["compare", full, full]) == 0
    assert shader_cost.main(["compare", full, partial]) == shader_cost.EXIT_ONE_SIDED
    assert shader_cost.main(["compare", full, empty]) == shader_cost.EXIT_NOT_EVALUATED
    assert "holds no programs" in capsys.readouterr().err


# ---- reading a module ---------------------------------------------------------------------------

COMPUTE = """#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 3) buffer B { float f[]; } b;
layout(set = 1, binding = 0) uniform sampler2D t[2];
layout(set = 1, binding = 1, r32ui) uniform uimage2D i;
layout(push_constant) uniform P { uint a; layout(offset = 16) uint c[3]; } p;
void main() {
    uint n = gl_GlobalInvocationID.x;
    float v = b.f[n + p.c[1]] * b.f[n + p.a];
    v += textureLod(t[1], vec2(v), 0.0).x + float(imageLoad(i, ivec2(n)).x);
    EXTRA
    b.f[n] = v;
}
"""

FRAGMENT = """#version 450
layout(location = 0) in vec4 a;
layout(location = 2) flat in int b;
layout(location = 1) out vec4 c;
layout(location = 0) out uint d;
void main() { c = a; d = uint(b); gl_FragDepth = a.x; }
"""

VERTEX = """#version 450
layout(set = 0, binding = 0) buffer B { vec4 f[]; } b;
layout(location = 0) out vec3 n;
layout(location = 1) flat out uint k;
void main() { gl_Position = b.f[gl_VertexIndex]; n = b.f[gl_VertexIndex + 7].xyz; k = gl_VertexIndex; }
"""


@pytest.fixture
def glsl(tmp_path):
    tool = shutil.which("glslangValidator")
    if tool is None:
        pytest.skip("glslangValidator is not installed")

    def build(source, stage, name="module"):
        path = tmp_path / f"{name}.{stage}"
        path.write_text(source)
        out = tmp_path / f"{name}.{stage}.spv"
        cmd = [tool, "-V", "--target-env", "vulkan1.1", str(path), "-o", str(out)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout
        return out

    return build


def test_the_layout_comes_from_the_declarations(glsl):
    interface = si.read_interface(glsl(COMPUTE.replace("EXTRA", ""), "comp").read_bytes())
    assert interface.stage == "compute"
    assert interface.local_size == (64, 1, 1)
    assert interface.descriptors == [
        (0, 3, si.STORAGE_BUFFER, 1),
        (1, 0, si.COMBINED_IMAGE_SAMPLER, 2),
        (1, 1, si.STORAGE_IMAGE, 1),
    ]
    assert interface.push_bytes == 28


def test_the_partner_covers_every_varying(glsl):
    interface = si.read_interface(glsl(FRAGMENT, "frag").read_bytes())
    assert [(v.location, v.kind, v.width, v.flat) for v in interface.inputs] == [
        (0, "float", 4, False),
        (2, "int", 1, True),
    ]
    assert vertex_attributes(interface) == ["float", "float", "int"]
    feeding = si.read_interface(glsl(vertex_for(interface), "vert").read_bytes())
    assert {(v.location, v.kind) for v in feeding.outputs} == {(0, "float"), (2, "int")}

    vertex = si.read_interface(glsl(VERTEX, "vert", "measured").read_bytes())
    reading = si.read_interface(glsl(fragment_for(vertex), "frag", "reading").read_bytes())
    assert {(v.location, v.kind, v.width) for v in reading.inputs} == {
        (0, "float", 3),
        (1, "uint", 1),
    }


def test_a_module_that_is_not_understood_is_refused(glsl):
    with pytest.raises(si.InterfaceError, match="bad magic"):
        si.read_interface(b"\0" * 40)
    data = glsl(COMPUTE.replace("EXTRA", ""), "comp").read_bytes()
    with pytest.raises(si.InterfaceError, match="no function|truncated"):
        si.read_interface(data[:400])


# ---- the real driver ----------------------------------------------------------------------------


@pytest.fixture
def measure(tmp_path, monkeypatch):
    compiler = os.environ.get("PROSPER_DRIVER_COMPILE")
    if not compiler:
        pytest.skip("PROSPER_DRIVER_COMPILE does not name the built driver_compile")
    probe = subprocess.run([compiler], input=b"", capture_output=True)
    if probe.returncode == 3:
        pytest.skip("no Vulkan 1.3 device here reports pipeline executable statistics")
    cache = tmp_path / "cache"
    monkeypatch.setenv("MESA_SHADER_CACHE_DIR", str(cache))
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))

    def run(name, *modules):
        out = tmp_path / name
        argv = ["measure", "--compiler", compiler, "--out", str(out), "--modules"]
        assert shader_cost.main([*argv, *map(str, modules)]) == 0
        assert not [p for p in cache.rglob("*") if p.is_file()], "the driver wrote a shader cache"
        return json.loads(out.read_text())

    return run


def test_on_the_driver_the_same_module_measures_the_same_twice(glsl, measure):
    modules = [
        glsl(COMPUTE.replace("EXTRA", ""), "comp"),
        glsl(FRAGMENT, "frag"),
        glsl(VERTEX, "vert"),
    ]
    first, second = measure("first", *modules), measure("second", *modules)
    assert first == second
    assert all(p["stats"]["Instructions"] > 0 for p in first["programs"].values())


def test_on_the_driver_one_extra_instruction_is_seen(glsl, measure):
    plain = glsl(COMPUTE.replace("EXTRA", ""), "comp", "plain")
    extra = glsl(
        COMPUTE.replace("EXTRA", "v = uintBitsToFloat(floatBitsToUint(v) ^ 5u);"), "comp", "extra"
    )
    both = measure("both", plain, extra)
    before, after = (both["programs"][str(p)]["stats"] for p in (plain, extra))
    assert after["Instructions"] > before["Instructions"]
    if both["environment"]["driver"] == "radv":
        # An XOR with an inline constant is one VALU instruction. "Instructions" can rise by one
        # more, because RADV also counts the scheduling hint (`s_delay_alu`) it may add before it.
        assert after["VALU"] == before["VALU"] + 1


def test_on_the_driver_a_refused_module_does_not_stop_the_run(glsl, measure, tmp_path):
    good = glsl(COMPUTE.replace("EXTRA", ""), "comp")
    bad = tmp_path / "bad.spv"
    bad.write_bytes(b"not a module")
    programs = measure("mixed", bad, good)["programs"]
    assert "not a SPIR-V module" in programs[str(bad)]["refused"]
    assert "stats" in programs[str(good)]


def test_a_dying_compiler_process_costs_one_module(tmp_path):
    fake = tmp_path / "fake"
    fake.write_text(
        '#!/bin/sh\necho \'{"device":"D"}\'\n'
        'while read -r line; do case "$line" in *die*) exit 9;; esac\n'
        'echo \'{"ok":true,"executables":[{"subgroup":64,"stats":{"Instructions":1}}]}\'\ndone\n'
    )
    fake.chmod(0o755)
    jobs = {"a": {"compute": "die"}, "b": {"compute": "x"}, "c": {"compute": "y"}}
    environment, answers = shader_cost.compile_all([str(fake)], jobs, 1)
    assert environment == {"device": "D"}
    assert "failed on this module: exit 9" in answers["a"]["refused"]
    assert answers["b"]["stats"] == answers["c"]["stats"] == {"Instructions": 1}
