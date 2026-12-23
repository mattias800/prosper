# Diagnostic controls

These fixtures check observer/report contracts: signal validity, counters, summaries, optional
state and the distinction between an observed zero and absent coverage. Tests of a pure sampler
or formatter do not certify its production call route. Keep coarse event populations and the
actual report path in controls, with discriminating mutations for missing or substituted signals.

`test_arbitrary_placeholder_alarm` checks immediate window reporting, quiet/no-data populations
and address-naming summaries. The actual public-compiler-to-observer route is exercised by
`ArbitraryPlaceholderPolicy.ActualCompilerAdmissionReachesTheWindowAndExitReport`.
`test_missing_register_read_alarm` checks the same for `missing-register-read`; the compiler's
side is `tests/gpu/recompiler/test_missing_register_reads.cpp`. `test_readfirst_own_lane_alarm`
checks `readfirstlane-own-lane`; which sites count is `tests/gpu/recompiler/test_readfirst_route.cpp`.
`test_unrealized_float_mode_alarm` checks `float-mode-unrealized`, the compiler's side included; which
modes a device can take is `tests/gpu/recompiler/test_float_mode_support.cpp`.

## Ruled out

- Waiting past the deferred timeout after initial packet folding does not by itself age a barrier.
  The first actual deferred recheck records its blocked timestamp. The first packet-route calibration
  left the readable unsupported barrier queued after a 1100 ms sleep taken before that recheck.
  Arm the recheck before measuring the existing timeout; keep local labels alive until it drains.
- Disjoint host-stack addresses do not prove disjoint guest physical topology. The first
  packet-route calibration's retained-effect positive instead took the existing fail-closed
  unknown-topology rejection. Use real kernel direct-memory registration and assert the production
  topology result before claiming that a retained-effect overlay acceptance was reached.
- These multi-mode fixtures do not satisfy the diagnostic member-domain contract's single
  registered-test form. Their invalid TEST_LOCAL annotations were refused and retained shared
  member facts. Keep them unannotated in the shared domain, with every ordinary and disabled mode
  intact, rather than weakening that contract or claiming test isolation that was never admitted.
