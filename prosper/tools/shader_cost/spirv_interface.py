"""Read what a SPIR-V module declares, enough to build a pipeline around it.

The pipeline layout, the push-constant range and the partner stage of a graphics module all come
from the module's own declarations, so no recorded resource table is needed. Only the part before
the first function is read. A declaration this file does not model raises `InterfaceError`: a guessed
layout would make the driver compile a different program than the one being measured.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

SPIRV_MAGIC = 0x07230203

OP_MODULE_PROCESSED, OP_ENTRY_POINT, OP_EXECUTION_MODE = 330, 15, 16
OP_TYPE_BOOL, OP_TYPE_INT, OP_TYPE_FLOAT, OP_TYPE_VECTOR = 20, 21, 22, 23
OP_TYPE_IMAGE, OP_TYPE_SAMPLER, OP_TYPE_SAMPLED_IMAGE = 25, 26, 27
OP_TYPE_ARRAY, OP_TYPE_RUNTIME_ARRAY, OP_TYPE_STRUCT, OP_TYPE_POINTER = 28, 29, 30, 32
OP_CONSTANT, OP_FUNCTION, OP_VARIABLE, OP_DECORATE, OP_MEMBER_DECORATE = 43, 54, 59, 71, 72

DEC_BUFFER_BLOCK, DEC_ARRAY_STRIDE, DEC_BUILTIN, DEC_FLAT = 3, 6, 11, 14
DEC_LOCATION, DEC_COMPONENT, DEC_BINDING, DEC_SET, DEC_OFFSET = 30, 31, 33, 34, 35

CLASS_UNIFORM_CONSTANT, CLASS_INPUT, CLASS_UNIFORM, CLASS_OUTPUT = 0, 1, 2, 3
CLASS_PUSH_CONSTANT, CLASS_STORAGE_BUFFER = 9, 12

EXECUTION_MODELS = {0: "vertex", 4: "fragment", 5: "compute"}
MODE_LOCAL_SIZE = 17
BUILTIN_LAYER, BUILTIN_FRAG_DEPTH, BUILTIN_SUBGROUP_LOCAL_INVOCATION = 9, 22, 41

# VkDescriptorType values.
SAMPLER, COMBINED_IMAGE_SAMPLER, SAMPLED_IMAGE, STORAGE_IMAGE = 0, 1, 2, 3
UNIFORM_TEXEL_BUFFER, STORAGE_TEXEL_BUFFER, UNIFORM_BUFFER, STORAGE_BUFFER = 4, 5, 6, 7
DIM_BUFFER = 5


class InterfaceError(Exception):
    """The module declares something this reader does not model."""


@dataclass(frozen=True)
class Varying:
    """One located input or output of a graphics stage."""

    location: int
    component: int
    kind: str  # "float", "int" or "uint"
    width: int  # components, 1 to 4
    flat: bool


@dataclass
class Interface:
    """The declarations a pipeline has to agree with."""

    stage: str = ""
    entry: str = ""
    local_size: tuple[int, int, int] | None = None
    descriptors: list[tuple[int, int, int, int]] = field(default_factory=list)
    push_bytes: int = 0
    inputs: list[Varying] = field(default_factory=list)
    outputs: list[Varying] = field(default_factory=list)
    input_builtins: set[int] = field(default_factory=set)
    output_builtins: set[int] = field(default_factory=set)
    processed: list[str] = field(default_factory=list)

    def marker(self, name: str) -> int | None:
        """The integer value of a `Prosper.<name>=<n>` marker, or None when it is absent."""
        prefix = f"Prosper.{name}="
        for text in self.processed:
            if text.startswith(prefix):
                return int(text[len(prefix) :])
        return None


def _string(words: tuple[int, ...]) -> str:
    raw = struct.pack(f"<{len(words)}I", *words)
    return raw.split(b"\0", 1)[0].decode("utf-8", "replace")


class _Module:
    """The declaration section, indexed by result id."""

    def __init__(self, data: bytes) -> None:
        if len(data) < 20 or len(data) % 4:
            raise InterfaceError("not a SPIR-V module: bad length")
        words = struct.unpack(f"<{len(data) // 4}I", data)
        if words[0] != SPIRV_MAGIC:
            raise InterfaceError("not a SPIR-V module: bad magic")
        self.types: dict[int, tuple[int, tuple[int, ...]]] = {}
        self.constants: dict[int, int] = {}
        self.variables: list[tuple[int, int, int]] = []  # id, pointer type, storage class
        self.decorations: dict[int, dict[int, int]] = {}
        self.members: dict[int, dict[int, dict[int, int]]] = {}
        self.entry_points: list[tuple[int, str]] = []
        self.local_size: tuple[int, int, int] | None = None
        self.processed: list[str] = []
        at = 5
        while at < len(words):
            op, count = words[at] & 0xFFFF, words[at] >> 16
            if count == 0 or at + count > len(words):
                raise InterfaceError(f"truncated instruction at word {at}")
            if op == OP_FUNCTION:
                return
            self._declare(op, words[at + 1 : at + count])
            at += count
        raise InterfaceError("the module has no function")

    def _declare(self, op: int, w: tuple[int, ...]) -> None:
        if op == OP_ENTRY_POINT:
            self.entry_points.append((w[0], _string(w[2:])))
        elif op == OP_EXECUTION_MODE and w[1] == MODE_LOCAL_SIZE:
            self.local_size = (w[2], w[3], w[4])
        elif op == OP_MODULE_PROCESSED:
            self.processed.append(_string(w))
        elif OP_TYPE_BOOL <= op <= OP_TYPE_POINTER:
            self.types[w[0]] = (op, w[1:])
        elif op == OP_CONSTANT:
            self.constants[w[1]] = w[2]
        elif op == OP_VARIABLE:
            self.variables.append((w[1], w[0], w[2]))
        elif op == OP_DECORATE:
            self.decorations.setdefault(w[0], {})[w[1]] = w[2] if len(w) > 2 else 1
        elif op == OP_MEMBER_DECORATE:
            member = self.members.setdefault(w[0], {}).setdefault(w[1], {})
            member[w[2]] = w[3] if len(w) > 3 else 1

    def pointee(self, pointer: int) -> int:
        op, w = self.types[pointer]
        if op != OP_TYPE_POINTER:
            raise InterfaceError("a variable's type is not a pointer")
        return w[1]

    def size(self, type_id: int) -> int:
        """Bytes one value of this type occupies in an explicitly laid out block."""
        op, w = self.types[type_id]
        if op in (OP_TYPE_INT, OP_TYPE_FLOAT):
            return w[0] // 8
        if op == OP_TYPE_VECTOR:
            return self.size(w[0]) * w[1]
        if op == OP_TYPE_ARRAY:
            stride = self.decorations.get(type_id, {}).get(DEC_ARRAY_STRIDE)
            return (stride or self.size(w[0])) * self.constants[w[1]]
        if op == OP_TYPE_STRUCT:
            members = self.members.get(type_id, {})
            return max(members[i][DEC_OFFSET] + self.size(m) for i, m in enumerate(w))
        raise InterfaceError(f"no size for type opcode {op}")

    def descriptor(self, type_id: int, storage: int) -> tuple[int, int]:
        """(VkDescriptorType, array count) of a resource variable's pointee."""
        op, w = self.types[type_id]
        count = 1
        if op == OP_TYPE_RUNTIME_ARRAY:
            raise InterfaceError("a runtime-sized descriptor array has no fixed layout")
        if op == OP_TYPE_ARRAY:
            count = self.constants[w[1]]
            type_id = w[0]
            op, w = self.types[type_id]
        if op == OP_TYPE_SAMPLER:
            return SAMPLER, count
        if op == OP_TYPE_SAMPLED_IMAGE:
            return COMBINED_IMAGE_SAMPLER, count
        if op == OP_TYPE_IMAGE:
            storage_image = w[5] == 2
            if w[1] == DIM_BUFFER:
                return (STORAGE_TEXEL_BUFFER if storage_image else UNIFORM_TEXEL_BUFFER), count
            return (STORAGE_IMAGE if storage_image else SAMPLED_IMAGE), count
        if op == OP_TYPE_STRUCT:
            old_ssbo = DEC_BUFFER_BLOCK in self.decorations.get(type_id, {})
            is_storage = storage == CLASS_STORAGE_BUFFER or old_ssbo
            return (STORAGE_BUFFER if is_storage else UNIFORM_BUFFER), count
        raise InterfaceError(f"no descriptor type for type opcode {op}")

    def varying(self, variable: int, type_id: int) -> Varying:
        dec = self.decorations.get(variable, {})
        op, w = self.types[type_id]
        width = 1
        if op == OP_TYPE_VECTOR:
            width = w[1]
            op, w = self.types[w[0]]
        if op == OP_TYPE_FLOAT and w[0] == 32:
            kind = "float"
        elif op == OP_TYPE_INT and w[0] == 32:
            kind = "int" if w[1] else "uint"
        else:
            raise InterfaceError(f"no varying model for type opcode {op}")
        return Varying(dec[DEC_LOCATION], dec.get(DEC_COMPONENT, 0), kind, width, DEC_FLAT in dec)


def _add_stage_variable(module: _Module, out: Interface, variable: int, type_id: int, is_input):
    builtins = out.input_builtins if is_input else out.output_builtins
    dec = module.decorations.get(variable, {})
    if DEC_BUILTIN in dec:
        builtins.add(dec[DEC_BUILTIN])
    elif DEC_LOCATION in dec:
        (out.inputs if is_input else out.outputs).append(module.varying(variable, type_id))
    else:
        members = module.members.get(type_id, {})
        if not members or any(DEC_BUILTIN not in m for m in members.values()):
            raise InterfaceError(f"interface variable %{variable} has no location and no built-in")
        builtins.update(m[DEC_BUILTIN] for m in members.values())


def read_interface(data: bytes) -> Interface:
    """The interface of a module with exactly one entry point."""
    module = _Module(data)
    if len(module.entry_points) != 1:
        raise InterfaceError(f"{len(module.entry_points)} entry points, expected one")
    model, entry = module.entry_points[0]
    if model not in EXECUTION_MODELS:
        raise InterfaceError(f"execution model {model} is not covered")
    out = Interface(EXECUTION_MODELS[model], entry, module.local_size, processed=module.processed)
    for variable, pointer, storage in module.variables:
        type_id = module.pointee(pointer)
        if storage in (CLASS_INPUT, CLASS_OUTPUT):
            _add_stage_variable(module, out, variable, type_id, storage == CLASS_INPUT)
        elif storage == CLASS_PUSH_CONSTANT:
            out.push_bytes = max(out.push_bytes, (module.size(type_id) + 3) & ~3)
        elif storage in (CLASS_UNIFORM_CONSTANT, CLASS_UNIFORM, CLASS_STORAGE_BUFFER):
            dec = module.decorations.get(variable, {})
            if DEC_SET not in dec or DEC_BINDING not in dec:
                raise InterfaceError(f"resource %{variable} has no set or binding")
            kind, count = module.descriptor(type_id, storage)
            out.descriptors.append((dec[DEC_SET], dec[DEC_BINDING], kind, count))
    out.descriptors.sort()
    slots = [(s, b) for s, b, _kind, _count in out.descriptors]
    if len(set(slots)) != len(slots):
        raise InterfaceError("two resources share one set and binding")
    return out
