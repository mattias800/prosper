# `tests/gpu/recompiler/dispatcher` — the CFG dispatcher's byte-identity matrix

`dispatcher_matrix.hpp` holds small streams that enter `emit_cfg_state_machine` directly: one or
more bodies per service kind, each placed straight-line, in a loop, and behind a VCC and an EXEC
branch, for Wave64/Wave32, portable/native, one and several guest waves, the synchronized-LDS mode
and a padded launch. It adds the fragment, owned-packet and QUAD_PERM witnesses that need a full
stage compile.

`test_dispatcher_module_digests` asserts that accepted modules reach every service kind (portable)
and every native-capable kind (native). It also exports one hash or refusal per row. To compare two
builds, which is the gate for a change that must not alter emission:

```bash
PROSPER_DISPATCHER_DIGESTS=before.txt <BUILD_A>/test_dispatcher_module_digests
PROSPER_DISPATCHER_DIGESTS=after.txt  <BUILD_B>/test_dispatcher_module_digests
diff before.txt after.txt
```

SPIR-V ids are allocated in call order, so swapping two `SpirvCompute` calls changes every row that
reaches them. The matrix says nothing about guest results; value oracles are the sibling
`test_compute_dpp_*`, `*_execution` and packet tests. The recorded shader corpus reaches 10 of the
21 kinds, so a clean corpus comparison alone does not cover the dispatcher.

`test_dispatch_fact_census` runs the same matrix under the step 9 shadow check
(`dispatcher/shadow/`): outside the listed gaps no reader's verdict may differ between the plan and
the validity analysis, and the modules may not change. It also pins the entry state a region hands
to the analysis.

`test_region_form` pins which form a region takes (`dispatcher/region_form.hpp`), one program per
reason for the switch, and that the form changes no verdict over the matrix. `random_region.hpp`
writes random nested Wave64 programs and runs them as a guest wave on the CPU;
`tests/gpu/execute/test_dispatch_forms` compares both forms with it on the device.
