# `tools/fault_helper` — the debugger process behind Windows page faults

Builds `prosper-fault-helper.exe`, which prosper starts itself and nobody runs by hand. It attaches to
prosper as its debugger so that a page fault on a guest thread leaves that thread's stack alone;
`src/host/platform/off_stack_faults.hpp` explains it and holds the other half. It ships beside
`prosper-app.exe`. Every event it handles stops the whole of prosper, so it does as little as it can.
When prosper dies of an exception that nobody handled, the helper says so on prosper's error output
before it steps aside: a guest thread can crash on a stack that Windows cannot use, and then nothing
else reports it.
