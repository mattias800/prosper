# shader_cost

The driver's cost of the SPIR-V the recompiler emits, and the comparison of two builds. Use it for
any change to emission that claims to be free or cheaper. `../shader_inspect` answers what is emitted
and whether it is accepted; this folder answers what that costs on this machine's driver. It says
nothing about frame time.

`driver_compile.cpp` is the only part that talks to Vulkan and links no prosper code. Everything it
needs to know about a module is in the job line that `shader_cost.py` writes; keep it that way, so
that the reading (`spirv_interface.py`), the partner stages (`partner.py`) and the comparison
(`cost_report.py`) stay testable without a device. A declaration that is not modelled must raise
`InterfaceError` rather than be guessed.
