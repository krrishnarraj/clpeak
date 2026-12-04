# src/ffi — C-ABI Bridge for the Flutter GUI

The single native bridge every XpuPeak GUI platform (macOS/Linux/Windows
desktop, Android, iOS) consumes via Dart FFI. Builds the `xpupeak_ffi`
shared library / Apple framework.

## Quick Lookups

- The C ABI? → `xpupeak_ffi.h` (catalog JSON, blocking `xpupeak_launch` with a
  streaming event callback, `xpupeak_request_cancel`, `xpupeak_set_on_screen`
  (a run waits while the app is off screen), `xpupeak_set_paused` (and while
  it is paused), `xpupeak_set_host_facts` (what only a mobile app can read for
  the run's `conditions`: the power source, Android's battery saver), the
  runtime setters:
  `xpupeak_set_onnx_library` / `_ep_libraries` / `_winml`, `xpupeak_set_litert_*`,
  `xpupeak_set_webgpu_library`,
  each with a `xpupeak_copy_*_status_json`). There is no saved-result
  loader: result files are JSON in the shape the GUI renders, so it reads them
  with `dart:convert` and history survives a native library that won't load
- Event JSON schema? → documented in `xpupeak_ffi.h`; produced in
  `logger_ffi.cpp` (1:1 mirror of `LogEvent` in `include/common/logger.h`);
  decoded in `app/lib/src/ffi/xpupeak_events.dart`
- Test documentation (`desc` / `minfo`)? → authored natively, the test's at its
  `beginTest()` and each reading's at its own `emit()`
  (`include/common/AGENTS.md`).  The test's arrives once on `test_begin`, with
  the rest of the resolved header (`shape`, `axis`, `direction`, `unit`, and
  the `benchmark`, `revision` and `dims` the document records);
  each reading's rides the reading, with its `dims` and any `benchmark` of
  its own
- Where the desktop app runs things? → not in its own process: every catalog
  and run is a `xpupeak-engine` process (`engine_host.cpp`, a loader for
  `xpupeak_engine_main` in `engine.cpp`; protocol in `xpupeak_ffi.h`, Dart side
  `app/lib/src/ffi/xpupeak_engine.dart`).  A vendor runtime beside the GUI
  toolkit and GL driver can break on what they load -- `engine.cpp` has the
  case.  Mobile calls the C ABI in-process
- Backend run loop? → `runBenchmarks()` (`src/common/run_host.cpp`), the run
  the CLI drives too, over the shared `backendRegistry()`, so the catalog, the
  run and the CLI agree on which backends exist and in what order; with `-o`
  it saves the document -- which stamps `cancelled`, so a partial run does not
  read as a complete one -- streams the `<output>.log` sidecar the app adopts
  after a native crash, and keeps the `<output>.partial.json` checkpoint
  `--resume` continues from (`include/common/run_resume.h`) -- beside the saved
  document too when the run was cancelled.  `xpupeak_ffi.cpp` gives it the
  bridge's `RunHost`: a `LoggerFfi` per backend, an entry between backends as a
  `log` event, and a refusal -- an argv that does not parse among them -- as an
  error `log` event (`refuseLaunch()`) before `done`
- Diagnostics (`log` events, `--verbose`)? → `xpupeak_ffi.h` documents the
  event; the entry is the document's `LogEntry` verbatim. Vendor-relayed
  entries (ONNX Runtime's logger, a Vulkan messenger, a console capture) can
  arrive on another thread, which `NativeCallable.listener` is built for
- Desktop build + `xpupeak-gui` target? → `CMakeLists.txt` (gated on
  `XPUPEAK_ENABLE_GUI` + detected Flutter SDK; assembles the final bundle at
  `<build>/xpupeak-gui/` (macOS: `<build>/xpupeak-gui/XpuPeak.app`, named by
  the runner's `PRODUCT_NAME`) so Flutter-generated runner projects stay untouched,
  `xpupeak-engine` beside the runner -- signed before the app is sealed on
  macOS -- and at the build root beside `xpupeak_ffi` for the dev loop)
- Release layout of the GUI? → the `install()` block at the end of
  `CMakeLists.txt`: bundle → `gui/`, generated launcher → `bin/xpupeak-gui`;
  macOS ditto's `XpuPeak.app` to the package root (keeps framework symlinks
  + ad-hoc signature). Windows staging dir is resolved at build time by
  `cmake/stage_windows_bundle.cmake` (arm64/x64 arch dir)
- Android build? → `android/CMakeLists.txt` (standalone superproject used by
  `app/android/app/build.gradle.kts` externalNativeBuild; OpenCL stub +
  Vulkan headers from `third_party/`)
- iOS build? → `ios/CMakeLists.txt` + `tools/build_ios_native.sh` (device +
  simulator frameworks → `app/ios/xpupeak_native/xpupeak_ffi.xcframework`;
  Vulkan/MoltenVK env-gated on the LunarG iOS SDK; ONNX Runtime linked in
  from NuGet's static xcframework; LiteRT's and wgpu-native's dylibs fetched
  and staged for the Runner to embed and dlopen)

## Key Files

| File | Purpose |
|------|---------|
| `xpupeak_ffi.h` | `extern "C"` surface + event schema + `XPUPEAK_RUN_*` codes |
| `xpupeak_ffi.cpp` | launch (argv parsed, then `runBenchmarks()` with the bridge's `RunHost`, then `done`), catalog (linked, with its hardware), cancel, the runtime setters, and the runtime statuses: one envelope by `JsonWriter` (`builtIn`, then the backend's `BackendEntry::runtimeStatus`, or `available` / `version` / `path` / `error` for a build without it) |
| `launch.h` | `xpuPeakLaunch()`: `xpupeak_launch()` with a choice of whether to clear a pending cancel and pause (the engine does not) |
| `engine.cpp` | `xpupeak_engine_main`: the desktop engine process's catalog / launch modes, events one JSON line per stdout line, cancel, pause and resume on stdin |
| `engine_host.cpp` | `xpupeak-engine` executable: dlopens the library path the app passes and calls `xpupeak_engine_main`; beside the runner in every desktop bundle |
| `logger_ffi.{h,cpp}` | `LoggerFfi : logger` — `LogEvent` → malloc'd JSON → callback (ownership transfers to the callee) |
| `CMakeLists.txt` | `xpupeak_ffi` SHARED target + `xpupeak-gui` bundle-assembly target + GUI install/package rules |
| `cmake/stage_windows_bundle.cmake` | Build-time copy of Flutter's `build/windows/<arch>/runner/Release` into the staging dir |
| `android/CMakeLists.txt` | Android superproject (OpenCL stub + NDK Vulkan + WebGPU + CPU + ONNX Runtime + LiteRT) |
| `ios/CMakeLists.txt` | iOS superproject (Metal + WebGPU + CPU + Core ML + ONNX Runtime + LiteRT + optional MoltenVK Vulkan) |

## Traps

- **Windows: `xpupeak-engine` is a GUI-subsystem binary** (`WIN32_EXECUTABLE`,
  `wWinMain`).  A console one, started from the app, opens a console window
  for every catalog and run; the pipes the app hands over still work.

- **Windows: never sequence a command after `flutter` in one custom target.**
  `FLUTTER_EXECUTABLE` is `flutter.bat`, and the VS/Ninja generators pack every
  `COMMAND` of a target into a single batch script; cmd.exe transfers control
  permanently when a `.bat` calls a `.bat` without `call`, so later commands are
  skipped *with the build still green*. The flutter call therefore lives in its
  own `xpupeak-gui-flutter` target.
- The backends are static libs that also link into `xpupeak_ffi` (a `.so`), so
  everything they contain must be PIC — including the vendored OpenCL ICD
  loader (`src/opencl/cmake/BuildSdk.cmake` passes
  `-DCMAKE_POSITION_INDEPENDENT_CODE=ON` into that nested build).

## Contracts

- Event strings are malloc'd and OWNED BY THE CALLEE (Dart frees via
  `xpupeak_free_string`) — required for `NativeCallable.listener`, which
  decodes after the native call returns.
- One launch at a time (`XPUPEAK_RUN_BUSY`); the final `done` event is the
  consumer's drain barrier.
- The catalog's devices are the result document's devices without their
  tests, written by its one device writer (`writeDeviceJson()`), each
  backend's listed flat -- the same serializer writes the run document's
  `inventory`, so the two cannot drift.  Beside `backends` the catalog holds
  the listing's hardware, `system`, `packages` and `processors` in the
  result document's shapes, and each device its `processor` and `link`
  (`linkInventory()`, `include/common/inventory.h`): never the evidence,
  whose tokens are made under a key of the process's own.  Decoded by
  `app/lib/src/model/catalog.dart`.
- The `device` event carries the device's `software` and `facts` in the
  result's shapes, so a live device card is the saved one; no event carries
  a `driver` of its own (it is `software.driver`).
- argv follows the CLI grammar; parsing uses `parseCliOptionsNoExit` so a bad
  flag can never kill the host process.
- The engine process takes the runtime setup as `--set-*` options applied
  through the `xpupeak_set_*` calls, never as run flags: the run's argv is
  recorded in the saved document, and a library path does not belong there.
- The engine's stdout carries events and nothing else -- it moves fd 1 onto
  stderr before loading anything -- and its events descriptor is kept from
  child processes, so the app sees EOF when the engine exits.
- The engine ends with `_exit` / `TerminateProcess` once the mode is done:
  results are saved by then, and runtime teardown is where ORT and LiteRT
  crash.  stdin closing is a cancel (the app has gone).

## When You Change This Directory

- If you change the C ABI or event schema → update `xpupeak_ffi.h` docs,
  `app/lib/src/ffi/xpupeak_bindings.dart` + `xpupeak_events.dart`, and this file.
- The run itself is `src/common/run_host.cpp`'s, shared with the CLI; only
  the bridge's `RunHost` lives here.  A new backend needs nothing here -- the
  registry and `src/common/cmake/backends.cmake` bring it into both binaries,
  and its runtime's options and status come through its registry entry.  The
  `#ifdef ENABLE_*` setters are the C ABI of the three runtimes the app's
  Settings lets a person choose, over what their public entry headers
  declare (`include/onnx/onnx_backend.h`, `litert_backend.h`,
  `webgpu_backend.h`); another runtime gets one only if the app is to offer
  that choice.
