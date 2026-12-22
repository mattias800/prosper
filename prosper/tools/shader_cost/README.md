# shader_cost

What does the local Vulkan driver make of prosper's SPIR-V, and did a change to emission make it
worse? A module that is longer in SPIR-V can compile to the same machine code, and a one-word change
can stop the driver from folding an operand. Only the driver knows, so this tool asks it, through
`VK_KHR_pipeline_executable_properties`.

```bash
cmake --build build-linux --target driver_compile shader_inspect
# one result file per build of shader_inspect
python3 tools/shader_cost/shader_cost.py measure --compiler build-linux/driver_compile \
    --inspect <BASE_SHADER_INSPECT> --corpus ~/shader-corpus --out base.json
python3 tools/shader_cost/shader_cost.py measure --compiler build-linux/driver_compile \
    --inspect build-linux/shader_inspect --corpus ~/shader-corpus --out candidate.json
python3 tools/shader_cost/shader_cost.py compare base.json candidate.json
python3 tools/shader_cost/shader_cost.py rank candidate.json     # host per guest instruction
python3 tools/shader_cost/shader_cost.py measure --compiler build-linux/driver_compile \
    --out pair.json --modules a.spv b.spv                        # any modules, no corpus
```

It needs `glslangValidator`, runs eight compiles at a time, submits no GPU work and needs no
display. The whole corpus (2,385 modules, 502 distinct) takes about a minute. `--only LIST` restricts
the run to the programs named first on each line of a file.

`compare` prints the totals of every statistic, how many programs moved by how much, and the
programs whose instruction count rose by more than `--threshold` percent. Exit status 1 means some
program was measured on one side only, and 2 means nothing could be compared. An empty comparison is
an error, never "no change".

## What the numbers mean

- They are the driver's own. On RADV, `Latency` and `Inverse Throughput` are the compiler's static
  estimates and assume nothing about the data. They are not a frame time.
- RADV's `Instructions` includes scheduling hints (`s_delay_alu`, `s_waitcnt_depctr`) that depend on
  the GPU generation. `VALU` and `SALU` count the work. Compare those before you explain a change of
  a few instructions in a large shader.
- `Hash` is RADV's hash of the machine code: "identical machine code" in the report is that hash.
- The answer holds for the driver, driver version and GPU in the result file. `compare` refuses
  files from two different ones.
- Each program counts once, so a module that many recorded programs share weighs that many times in
  the totals. `module_sha256` in the result file tells them apart.

## What is measured

- **Compute**: the module as one pipeline. The layout and the push constants come from its own
  declarations. A module that maps one guest wave to one subgroup is compiled for that exact
  subgroup size, as the live renderer does.
- **Fragment and vertex**: the module linked to a generated partner stage, and only the measured
  stage's statistics are used. The partner supplies every input from a vertex attribute, or reads
  every output, so the driver can neither delete nor fold anything because of it (`partner.py`).
  Colour attachments are 32 bits per channel, so the conversion a real attachment needs is **not**
  counted. A real draw's own partner may let the driver remove more.
- The robust-buffer features are on, as in the live renderer, so bounds checks are counted.
- The driver's cache is off (`RADV_DEBUG=nocache`, `MESA_SHADER_CACHE_DISABLE`), and leftover driver
  switches in the shell are dropped. This is set by `shader_cost.py`: `driver_compile` run by hand
  uses whatever the shell has. A test checks that a run writes no cache file.

**Not covered:** geometry and mesh stages, vertex modules with vertex attributes, runtime-sized
descriptor arrays, and drivers without executable statistics. Such a module is reported as
`refused:` with the reason, and so is a module that the driver rejects, crashes on or does not finish
within ten minutes. A corpus entry that the recompiler refuses emits no module; the `measure` line
says how many did.

A module that crashes the driver is usually invalid SPIR-V. Run `spirv-val` on it first.
