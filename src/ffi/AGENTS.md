# src/ffi — The app's bridge to the benchmark

Builds the `xpupeak_ffi` shared library (a framework on Apple) that the Flutter
app loads on every platform, the desktop app's worker host, and the
`xpupeak-gui` bundle.  `xpupeak_ffi.h` is the reference: every call, the event
schema, who frees what.

## Key Files

| File | Purpose |
|------|---------|
| `xpupeak_ffi.h` | The C ABI, the event schema and the `XPUPEAK_RUN_*` codes |
| `xpupeak_ffi.cpp` | The launch, the catalog, cancel, the runtime setters and their statuses |
| `logger_ffi.{h,cpp}` | `LoggerFfi`: each `LogEvent` as JSON to the callback |
| `launch.h` | What the launch and the workers share: `eventHost()`, `runtimeSetupArgs()`, `appWorkersOn()` |
| `engine.cpp` | The desktop app's workers: finding the host, and `xpupeak_engine_main()`, a worker's entry |
| `engine_host.cpp` | The `xpupeak-engine` executable, which loads the library and calls that entry |
| `CMakeLists.txt` | The library, `xpupeak-engine`, the `xpupeak-gui` target, and the app's install and package rules |
| `cmake/stage_windows_bundle.cmake` | Copies Flutter's Windows output, whose folder names the architecture, into the bundle |
| `android/CMakeLists.txt` | The Android superproject, which `app/android/app/build.gradle.kts` builds |
| `ios/CMakeLists.txt` | The iOS superproject, which `tools/build_ios_native.sh` builds into `app/ios/xpupeak_native/xpupeak_ffi.xcframework`.  Vulkan needs the LunarG iOS SDK |

## How a launch runs

- **The run is `runBenchmarks()`** (`src/common/run_host.cpp`), the CLI's too.
  Only the bridge's `RunHost`, `eventHost()`, is here.
- **On desktop the app's process only supervises.**  Each backend's scan and
  run is an `xpupeak-engine` worker (`include/common/run_workers.h`), and the
  app's process loads no vendor runtime and mutes no console.  `engine.cpp`
  has the crashes that is for.  Without the host every backend runs in the
  app's process, as on Android and iOS, and the log says so.
- **A worker starts no worker**: `appWorkersOn()` is false in one.
- **A worker takes the runtime setup as `--set-*` words**, applied through the
  `xpupeak_set_*` calls, never as run flags.  The run's argv is saved in the
  document, and a library path does not belong there.
- **The bundle is assembled outside Flutter's own projects**, in
  `<build>/xpupeak-gui/`, with `xpupeak-engine` beside the runner.  It is
  signed before the app is sealed on macOS.

## Contracts

- **Event strings belong to the callee.**  Dart decodes them after the call
  has returned, and frees them with `xpupeak_free_string()`.
- **One launch at a time**, and `done` is every stream's last event, a refused
  launch's included.
- **The catalog's devices are the result document's**, by the same writer, and
  so are the `software` and `facts` of the `device` event: a listed, a live and
  a saved device cannot differ.  The catalog never holds evidence.
- **argv is the CLI's**, parsed by `parseCliOptionsNoExit()`: a bad flag must
  not end the app.
- **A log event can arrive on any thread**: a vendor's logger has its own.
- **No call loads a saved result.**  The app reads the JSON itself, so history
  works without the library.

## Traps

- **`xpupeak-engine` is a GUI-subsystem binary on Windows** (`WIN32_EXECUTABLE`,
  `wWinMain`), or every worker opens a console window.  It reads its argv as
  UTF-8, which its launcher has to say (`WorkerLauncher::utf8Argv`).
- **On Windows no command follows `flutter` in one custom target.**
  `flutter` is a `.bat`, and the generators put a target's commands in one
  batch script, which ends at the first `.bat` it calls: the rest is skipped
  and the build stays green.  Hence the `xpupeak-gui-flutter` target.
- **Everything the backends link is PIC**, a nested build included
  (`src/opencl/cmake/BuildSdk.cmake`): they end up in a shared library.

## When You Change This Directory

- The C ABI or an event → `xpupeak_ffi.h`,
  `app/lib/src/ffi/xpupeak_bindings.dart` and `xpupeak_events.dart`.
- A new backend needs nothing here but its directory in the two mobile
  superprojects.  A setter is for a runtime the app's Settings lets a person
  choose, over what its public entry header declares.
