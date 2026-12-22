"""Neutral partner stages for measuring one graphics module.

A driver links the stages of a graphics pipeline: it deletes an output nobody reads and folds an
input that is constant. The partner must therefore hide nothing and offer nothing to fold.

* For a fragment module, a vertex stage that forwards one vertex attribute per declared input, so
  no input is constant and no two inputs are equal. The colour attachments are 32 bits per channel,
  so the module's exports need no packing code.
* For a vertex module, a fragment stage that reads every component of every declared output and
  writes a value that depends on all of them.

Only the measured stage's statistics are used. The partner's own cost is never counted.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from spirv_interface import BUILTIN_LAYER, Interface, InterfaceError, Varying

VECTOR = {"float": "vec", "int": "ivec", "uint": "uvec"}
MAX_ATTRIBUTES = 32


def _type(varying: Varying) -> str:
    return varying.kind if varying.width == 1 else f"{VECTOR[varying.kind]}{varying.width}"


def _layout(varying: Varying) -> str:
    component = f", component = {varying.component}" if varying.component else ""
    return f"layout(location = {varying.location}{component})"


def vertex_attributes(fragment: Interface) -> list[str]:
    """The kind of each vertex attribute `vertex_for` reads, by attribute location."""
    kinds = [v.kind for v in fragment.inputs]
    if BUILTIN_LAYER in fragment.input_builtins:
        kinds.append("int")
    return ["float", *kinds]


def vertex_for(fragment: Interface) -> str:
    """GLSL of the vertex stage that feeds a fragment module."""
    if len(vertex_attributes(fragment)) > MAX_ATTRIBUTES:
        raise InterfaceError(f"more than {MAX_ATTRIBUTES} vertex attributes")
    lines = ["#version 450", "layout(location = 0) in vec4 position;"]
    body = ["gl_Position = position;"]
    for i, varying in enumerate(fragment.inputs):
        kind = _type(varying)
        lines.append(f"layout(location = {i + 1}) in {VECTOR[varying.kind]}4 a{i};")
        lines.append(f"{_layout(varying)} out {kind} v{i};")
        body.append(f"v{i} = {kind}(a{i});")
    if BUILTIN_LAYER in fragment.input_builtins:
        lines.insert(1, "#extension GL_ARB_shader_viewport_layer_array : require")
        lines.append(f"layout(location = {len(fragment.inputs) + 1}) in int layer;")
        body.append("gl_Layer = layer;")
    return "\n".join([*lines, "void main() {", *body, "}", ""])


def fragment_for(vertex: Interface) -> str:
    """GLSL of the fragment stage that reads everything a vertex module writes."""
    lines = ["#version 450", "layout(location = 0) out vec4 color;"]
    body = ["vec4 sum = vec4(0.0);"]
    for i, varying in enumerate(vertex.outputs):
        flat = "" if varying.kind == "float" and not varying.flat else "flat "
        lines.append(f"{_layout(varying)} {flat}in {_type(varying)} v{i};")
        for c in range(varying.width):
            part = f"v{i}" if varying.width == 1 else f"v{i}[{c}]"
            value = {"float": part, "int": f"intBitsToFloat({part})"}.get(
                varying.kind, f"uintBitsToFloat({part})"
            )
            body.append(f"sum[{c}] = sum[{c}] * 0.5 + {value};")
    return "\n".join([*lines, "void main() {", *body, "color = sum;", "}", ""])


class PartnerCompiler:
    """Compiles partner GLSL with glslang, once per distinct source."""

    def __init__(self, directory: Path, glslang: str = "glslangValidator") -> None:
        self.directory, self.glslang = directory, glslang
        self.done: dict[tuple[str, str], Path] = {}

    def compile(self, source: str, stage: str) -> Path:
        key = (stage, source)
        if key not in self.done:
            base = self.directory / f"partner{len(self.done)}.{stage}"
            base.write_text(source)
            out = base.with_suffix(f".{stage}.spv")
            cmd = [self.glslang, "-V", "--target-env", "vulkan1.1", str(base), "-o", str(out)]
            try:
                done = subprocess.run(cmd, capture_output=True, text=True)
            except OSError as err:
                raise InterfaceError(f"partner stage not compiled: {err}") from err
            if done.returncode:
                raise InterfaceError(f"partner stage not compiled: {done.stdout.strip()[-200:]}")
            self.done[key] = out
        return self.done[key]
