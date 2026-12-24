# src/common — The shared code's own rules

The implementation of `include/common/`.  Which file does what is the *Files*
table of `include/common/AGENTS.md`, header and source together, and each
header's comment has the detail.  Where one header has several sources, what
they share is `<header>_internal.h` here, which nothing else includes.  This
file holds what a change here must respect, and how a backend is added.

## How a run is recorded

- A backend records through the RAII scopes of `logger.h`.  The base `logger`
  turns them into one typed event stream (`LogEvent`) and builds the
  `RunDocument` as it goes.
- An output channel implements one hook, `onEvent()`.  There are two:
  `LoggerText`, the CLI's text, and `LoggerFfi` (`src/ffi/logger_ffi.cpp`), the
  app's JSON.
- Diagnostics ride the same stream.  `RunLog` owns them for the whole run: on
  the document's `log`, and with `-o` on the `<output>.log` sidecar as they
  happen, so a crash's sidecar ends where the run died.
- `RunCheckpoint` keeps what has finished beside it, for `--resume`.

## Adding a backend

1. **The class** implements `Peak` (`include/common/peak.h`): `kBackend`,
   `backend()`, `runAll()`, a static `enumerate()`, and one `*Describe()` that
   both take a device's description from.  The gates and the description are
   `include/common/AGENTS.md`'s.
2. **Its place in the lists.**
   - `include/common/benchmark_enums.h`: a `Backend` value.  Its position is
     the run order, and the order everything lists in.
   - `src/common/options.cpp`: a row in the backend table: name, flag,
     whether `ENABLE_<BACKEND>` is defined, and what `--help` says.
   - `src/common/vocabulary.cpp`: its kind in `backendKind()` and
     `backendPortable()`.
   - Both presenters, `src/common/device_text.cpp` and
     `app/lib/src/model/device_text.dart`: what its device line calls the API
     (`apiTitle()`) or the runtime (`runtimeTitle()`).
3. **Its registry entry.**
   - `include/<backend>/<backend>_backend.h` declares
     `BackendEntry <backend>Backend()` and nothing that needs an SDK header.
   - Its sources define that as `backendEntry<YourPeak>()`
     (`include/common/backend_registry.h`).
   - `src/registry/backend_registry.cpp` calls it.
4. **Its build.**
   - `src/common/cmake/backends.cmake`: its directory in `XPUPEAK_BACKENDS`,
     which puts it in both `xpupeak` and `xpupeak_ffi`.
   - `src/<backend>/cmake/configure.cmake`: its `XPUPEAK_ENABLE_*` option, its
     SDK search and `xpupeak_<backend>_summary()`.
   - `src/<backend>/CMakeLists.txt`: the `peak_<backend>` static library, and
     `ENABLE_<BACKEND>` on `peak_common`, which the backend table reads.
   - `src/ffi/android/CMakeLists.txt`, `src/ffi/ios/CMakeLists.txt`: the
     directory, where a phone runs it.
5. **A runtime with options** sets them in a `static configure(const
   CliOptions &)` on the class, and says what loaded in a
   `static writeRuntimeStatus(JsonWriter &)`.  The entry finds both.
6. **Its working set** for global bandwidth, and **what its runtime leaves on
   disk**: the two sections below.
7. **Its `AGENTS.md`**, and a row in the root's lists.

The CLI, the app, `--help`, the listing and `--devices` need nothing else.

## One open test at a time

A `TestScope` closes before a sibling opens.  `LoggerText` prints each reading
as it arrives, so two open tests would interleave their rows.  `beginTest()`
closes an open test and says so in the log, and every `TestBegin` has exactly
one `TestEnd`, which the app's channel depends on.  Call `end()` yourself all
the same.

## The global-bandwidth working set must outgrow the cache

Every backend warms one buffer and reads it again for the whole timed phase,
so what stays in a cache would be counted as memory traffic.
`benchmark_config_t::forDevice()` sizes the buffer for all of them, and
`calibration.cpp` has the reason for each constant.  A backend passes what its
API knows:

| backend | passes |
|---|---|
| CUDA, oneAPI, OpenCL | the cache size, which is the true last level |
| ROCm | the cache size and the board's memory: HIP's `l2CacheSize` leaves out the Infinity Cache |
| Vulkan | the device-local heap of a discrete GPU: it has no cache query |
| Metal, ONNX Runtime, Core ML | nothing: memory is unified |
| WebGPU, LiteRT | nothing: their APIs report no size |

Never pass memory that is not the device's own.  The rule takes the last level
for a fixed fraction of a board's memory, which holds for discrete parts only.

`--verbose` prints the working set each backend settled on.  Look at it first
when a bandwidth reads above what the memory can do.  The CPU sizes its arrays
by its own rule (`src/cpu/AGENTS.md`).

## What a runtime leaves on disk

A run compiles hundreds of one-off models, so a backend knows what its runtime
writes and removes whatever has no bound.

| runtime | writes | removed by |
|---|---|---|
| Core ML, under the Core ML backend and ONNX Runtime's provider | every compiled model with its weights, never evicted | `purgeCoreMLCompileCache()`: per session, per provider, and after each backend |
| ONNX Runtime's Core ML provider | an `.mlpackage` and a profile per session | ONNX Runtime on release, and `removeProfileArtifacts()` |
| TensorRT, OpenVINO, QNN, NNAPI | engine caches, only when an option asks | nothing: XpuPeak never asks |
| CUDA, OpenCL, Vulkan, Metal, DirectML, SYCL | small compiled kernels, bounded by the driver, or off by default | nothing |

A temporary file a backend writes itself has the process id in its name and is
swept at the next start (`src/coreml/coreml_session.mm` is the pattern): a
process that dies cleans nothing.

## When You Change This Directory

- A file added or removed → `CMakeLists.txt`, and *Files* in
  `include/common/AGENTS.md`.
- `LogEvent` → its JSON mirror `src/ffi/logger_ffi.cpp`, and the Dart decoder
  `app/lib/src/ffi/xpupeak_events.dart`.
- `LogEntry` → `src/ffi/logger_ffi.cpp`, and the Dart `LogEntry` in
  `app/lib/src/model/run_document.dart`.
- A word of the vocabulary → `include/common/AGENTS.md` § `dims`, *A missing
  word*.
- A rule of the measure engine, the compare, the model key or the presenter →
  its Dart twin in the same commit (the root's *Written twice*).
