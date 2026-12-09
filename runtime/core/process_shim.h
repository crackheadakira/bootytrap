// The game's command line and exit, for `bootytrap --run` (core/process.cpp).
#pragma once
#include <cstddef>
#include <string>
#include <vector>

#include "os/wide.h"

namespace rt::process {

// What the game sees as argv[0..] and GetCommandLine: `program` then `args`, quoted where needed. The wide forms
// (__wargv, GetCommandLineW) hold the arguments exactly; the narrow ones are their ANSI code page text, with a
// character the code page can't represent replaced as the CRT does (RT-84).
void set_command_line(const rt::os::wstring& program, const std::vector<rt::os::wstring>& args);

// Under Wine: runs a mapped EXE's entry point on a new thread with `stack_bytes` of reserved stack and returns the
// game's exit code: the entry point's return value, or what it passed to exit/ExitProcess (3 for abort). Returns when
// the first of those happens; other game threads are left running (the host process ends them when it exits).
// Natively larp-loader runs the entry point (runtime/host) and the title's exit ends the process (exit_run).
int run_entry(void* entry, std::size_t stack_bytes = 8u << 20);

// Ends the run with `code` as if the game had called ExitProcess: run_entry returns it, and a calling game thread
// is parked until the host exits. Natively, with no run_entry waiting, the process ends with `code`.
[[noreturn]] void exit_run(int code);

}  // namespace rt::process
