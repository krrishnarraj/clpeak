# src/cli — The command line

`main.cpp` is the whole program: arguments, `--list-devices`, a run, the
reports.  What each step does is in the shared code, so most changes to the
CLI are not made here.

| To change | Go to |
|---|---|
| A flag | `CliOptions` (`include/common/options.h`), and in `src/common/options.cpp` its row in `switches` or `argOptions` and its line of `helpText()`.  A test flag is its family's (`kFamilies`, `src/common/vocabulary.cpp`): it names what is measured and applies to every backend that runs (`--gemm`, never `--cuda-gemm`) |
| The run | `src/common/run_host.cpp` (`runBenchmarks()`), which the app drives too.  What differs for the CLI is its `RunHost`, `textHost()` in `main.cpp` |
| The results table, `--summary`, `--compare` | `src/common/logger_text.cpp` |
| `--list-devices` | `src/common/inventory.cpp` (`printInventory()`): the columns, the order and the headings |
| How a processor or a device reads, anywhere | `docs/format-v4.md` § Showing a device, then both presenters: `src/common/device_text.cpp` and its Dart twin |
| How a backend's process is started | `src/common/run_workers_posix.cpp`, and `run_workers_win.cpp` on Windows |
| The targets | `CMakeLists.txt`: `xpupeak`, and `clpeak` beside it (a link; a copy of the exe on Windows).  The root's installs and tests both |

## Rules

- **`main()` runs in this order**: the program's name, then a worker's argv
  (`--worker`) before any option is parsed, then the worker launcher, which is
  this executable unless `--in-process`, then the listing or the run.
- **`clpeak`, the 3.x command, is the same program.**  Only the name in help,
  usage and error messages differs.  A message that names the program takes it
  from `programName()` (`include/common/options.h`), never a literal.
- **A run's device header names no processor.**  Devices are linked only
  before the save, so `--summary` and `--compare` print after it.
