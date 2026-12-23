# tools/shader_fuzz — random shaders against an independent model

`shader_fuzz` makes a random RDNA2 program, works out what a 64-lane wave computes from the published
instruction set, compiles the program with prosper's recompiler, runs the SPIR-V, and compares every
word of the result. When they differ it shrinks the program and prints it with its seed. Its target is
the error no other check sees: a shader that compiles, validates and computes the wrong value.

    shader_fuzz --first 1 --count 2000 --known prosper/tools/shader_fuzz/known_failures.txt
    shader_fuzz --run program.s          # one program, in the text the tool prints
    shader_fuzz --gpu --count 500        # the same modules on this machine's GPU (compute, 64 lanes)

Exit status: 0 = no failure outside the known list, 1 = a new failure, 2 = could not evaluate. A run in
which nothing passed is 2, not 0. It is single-threaded; run several ranges side by side for speed.

## Verdicts

- `wrong`: another value than the model's. `broken`: the module reads a value nothing wrote, or a phi or
  block is malformed. Both are failures.
- `refused`: the recompiler said no. That is the safe answer, so it is counted by reason and never fails.
  A change that lowers the refusals and raises `wrong` is a bad change.
- `cannot-run`: the SPIR-V interpreter lacks an instruction. It says nothing about the recompiler; the
  ctest fails on it so that the interpreter gets the instruction.
- `no-answer`: the program is endless or depends on a word nothing wrote.

## Files

`ops.inc` is the instruction table. `program` encodes and prints it (LLVM's assembler reads the text),
`alu` and `model` are the reference, `generate` the random programs, `target` the frame around a program
and the comparison, `interpret` and `gpu` the two executors, `shrink` the minimizer, `known` the list.
To add an instruction: a row in `ops.inc`, its rule in `alu.cpp` or `model.cpp` written from the ISA (not
from the recompiler), its LLVM encoding and a hand-computed value in
`tests/tools/test_shader_fuzz_model.cpp`, and a use in `generate.cpp`. The last one moves every seed.

## The ctest and the known failures

`test_shader_fuzz` runs seeds 1..160 on the three targets, every program of `known_failures.txt`, and two
errors planted in the compiled modules that it has to catch and shrink. `test_shader_fuzz_model` checks
the model against LLVM's encodings and values computed by hand.

`known_failures.txt` names every kind of wrong value that is known and not fixed: the smallest program
and the targets it fails on. The test fails for a failure outside the list, for a listed program that is
right now or fails in another way, and for one that starts to fail on another target. So a fix removes its
entry in the same change. A seed of the fixed range that shows a known error through a longer program goes
into a `seeds:` line of that error's entry; none does today.

The tool matches a failure to the list by the exact shape of the shrunk program, so a larger range prints
known errors as NEW when they come in another form. Compare those with the list by hand: most are a
variant of an entry.

## What the programs leave out on purpose

- `s_wqm_b64`, and `v_readfirstlane_b32` in pixel shaders, are lowered to a known approximation. They have
  an entry in the list, and `worth_running` keeps them out of the random ranges, where they would hide
  every other error.
- `s_cbranch_execz` over code without a loop is only an optimisation. The model runs a program with and
  without the skip, and one whose result depends on it has no answer.
- An active lane that reads a word nothing wrote makes the program one without an answer, except for the
  value that `v_cndmask_b32` does not choose.

## What it cannot see

- **Instructions outside `ops.inc`**: floating point, 16-bit and 64-bit vector arithmetic, images,
  buffer formats, atomics, LDS other than the add-TID spill slots, and `s_setpc`.
- **Vertex and geometry programs, wave32 guests, and hosts with 32-lane subgroups.**
- **Partial waves and helper lanes.** All 64 lanes start active, and no pixel is a helper.
- **What the driver does with the module.** The default executor is the test suite's SPIR-V interpreter.
  It takes the lanes at the first of the waiting subgroup operations as the ones that take part, which
  is how structured control flow reconverges but is not a promise of Vulkan's. `--gpu` asks the real one.
- **Invalid SPIR-V that still runs in the interpreter.** Write the modules with `--modules DIR` and give
  them to `spirv-val --target-env vulkan1.3`.
- **A wrong reading of the ISA** that the model and the recompiler share. The model's tests are the only
  guard there.
- **Shapes it does not draw**, such as irreducible control flow other than the one loop that forces the
  CFG dispatcher. A clean range is a statement about these programs, not about a game's.
