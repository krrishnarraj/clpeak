# src/ffi — C-ABI Bridge for the Flutter GUI

The single native bridge every XpuPeak GUI platform (macOS/Linux/Windows
desktop, Android, iOS) consumes via Dart FFI. Builds the `xpupeak_ffi`
shared library / Apple framework.

## Quick Lookups

- The C ABI? → `xpupeak_ffi.h` (catalog JSON, blocking `xpupeak_launch` with a
  streaming event callback, `xpupeak_request_cancel`, `xpupeak_runs_in_workers`,
  `xpupeak_set_on_screen`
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
- Where the desktop app runs things? → the app calls the C ABI in its own
  process, and there the catalog and the launch only supervise: each
  backend's scan and run is a worker (`include/common/run_workers.h`),
  `xpupeak-engine` (`engine_host.cpp`, a loader for `xpupeak_engine_main` in
  `engine.cpp`), which the library finds by its own path (`appWorkersOn()`,
  `engine.cpp`) and starts as `xpupeak-engine <library> [--set-* …] --worker …`.
  A vendor runtime beside the GUI toolkit and GL driver, or beside another
  runtime, can break on what they load -- `engine.cpp` has the cases.  No
  host found: every backend in the app's process, said once on the log.
  Mobile: in-process, always
- Backend run loop? → `runBenchmarks()` (`src/common/run_host.cpp`), the run
  the CLI drives too, over the shared `backendRegistry()`, so the catalog, the
  run and the CLI agree on which backends exist and in what order; with `-o`
  it saves the document -- which stamps `cancelled`, so a partial run does not
  read as a complete one -- streams the `<output>.log` sidecar the app adopts
  after a native crash, and keeps the `<output>.partial.json` checkpoint
  `--resume` continues from (`include/common/run_resume.h`) -- beside the saved
  document too when the run was cancelled.  `xpupeak_ffi.cpp` gives it the
  bridge's `RunHost` (`eventHost()`): a `LoggerFfi` per backend, an entry
  between backends as a `log` event, and a refusal -- an argv that does not
  parse among them -- as an error `log` event (`refuseLaunch()`) before
  `done`; and `relayEvent`, which hands each event a backend's worker sent (an
  `E` frame: the worker's `LoggerFfi` is the same host over
  `sendWorkerEvent()`) to the launch's callback, in order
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
| `xpupeak_ffi.cpp` | launch (argv parsed, then `runBenchmarks()` with the bridge's `RunHost` and its workers' events relayed, then `done`), catalog (linked, with its hardware; its scan written to a log as it goes, `xpupeak_set_scan_log()`), cancel, the runtime setters -- which also store the setup for the workers (`runtimeSetupArgs()`) -- and the runtime statuses: one envelope by `JsonWriter` (`builtIn`, then the backend's `BackendEntry::runtimeStatus` -- with workers, the last scan's worker's (`workerRuntimeStatus()`) -- or `available` / `version` / `path` / `error` for a build without it) |
| `launch.h` | What `xpupeak_ffi.cpp` and `engine.cpp` share: `eventHost()`, `runtimeSetupArgs()`, `appWorkersOn()` |
| `engine.cpp` | The desktop app's workers: `appWorkersOn()` -- this library's path (`dladdr`, `GetModuleHandleExW`), the host looked for once beside it (its directory, its parent, an Apple framework's directory and the app's `Contents/MacOS`) or the executable, the worker launcher set with the setup as `--set-*` words -- and `xpupeak_engine_main`, a worker's entry: the `--set-*` options through the setters, then `runWorker()` with `eventHost()` over `sendWorkerEvent()` |
| `engine_host.cpp` | `xpupeak-engine` executable: dlopens the library path it is given and calls `xpupeak_engine_main`; beside the runner in every desktop bundle, and at the build root |
| `logger_ffi.{h,cpp}` | `LoggerFfi : logger` — `LogEvent` → malloc'd JSON → callback (ownership transfers to the callee) |
| `CMakeLists.txt` | `xpupeak_ffi` SHARED target + `xpupeak-gui` bundle-assembly target + GUI install/package rules |
| `cmake/stage_windows_bundle.cmake` | Build-time copy of Flutter's `build/windows/<arch>/runner/Release` into the staging dir |
| `android/CMakeLists.txt` | Android superproject (OpenCL stub + NDK Vulkan + WebGPU + CPU + ONNX Runtime + LiteRT) |
| `ios/CMakeLists.txt` | iOS superproject (Metal + WebGPU + CPU + Core ML + ONNX Runtime + LiteRT + optional MoltenVK Vulkan) |

## Traps

- **Windows: `xpupeak-engine` is a GUI-subsystem binary** (`WIN32_EXECUTABLE`,
  `wWinMain`).  A console one, started from the app, opens a console window
  for every worker; the handles the app's process hands over still work.  It
  reads its argv as UTF-8, so the app's launcher says so
  (`WorkerLauncher::utf8Argv`).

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
- One launch at a time (`XPUPEAK_RUN_BUSY`, which ends its own call's stream
  with a `done` of its own); the final `done` event is the consumer's drain
  barrier.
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
- A worker takes the runtime setup as `--set-*` options applied through the
  `xpupeak_set_*` calls, never as run flags: the run's argv is recorded in the
  saved document, and a library path does not belong there.  Each worker
  loads it afresh, so with workers nothing is fixed per launch and no status
  has a `pendingRuntime`; the app reads `xpupeak_runs_in_workers` to know.
- The supervisor -- the app's process -- loads no vendor runtime and mutes no
  console: it maps the libraries the bridge links, and a worker does the rest.
- A process that is a worker (`xpupeak_engine_main` ran) starts none:
  `appWorkersOn()` answers false there, or its setters would make it a
  supervisor too.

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
