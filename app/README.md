# XpuPeak GUI

One Flutter app for Android, iOS, macOS, Linux, and Windows, driving the
XpuPeak benchmark backends through the `src/ffi` C-ABI bridge (Dart FFI).

Features:

- a dashboard of the machine's processors and the backends that reach each
- full and custom runs (device, category and time-budget selection), with live
  results, pause and cancel
- a summary of each processor's peaks, and every backend's results
- an auto-saved run history (the JSON result documents the CLI writes with
  `-o`): search, rename, details, share, import, delete, and continuing a run
  that stopped part-way
- comparing two to four runs, or one run's backends on one device
- choosing the ONNX Runtime, LiteRT and WebGPU libraries

See [AGENTS.md](AGENTS.md) for per-platform build instructions, the
dev-loop `XPUPEAK_FFI_PATH` override, and the list of hand-edited generated
files.
