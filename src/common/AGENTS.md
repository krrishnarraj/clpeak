# src/common — Shared Backend-Neutral Code

Base classes, utilities, result store, and inventory shared by every backend.
The `logger` base (`logger.cpp` + `include/common/logger.h`) turns the RAII
scope API backends use into a single typed event stream (`LogEvent`) *and*
accumulates the run tree (`RunDocument`) as it goes; output channels implement
one hook — `onEvent()`. Two channels exist: `LoggerText`
(`logger_text.cpp`, indented text to an injectable `std::ostream`, used by the
desktop CLI) and `LoggerFfi` (`src/ffi/logger_ffi.cpp`, JSON over a C callback,
used by the Flutter GUI on every platform).

Diagnostics ride the same stream. `RunLog` (`run_log.cpp`) is the host-owned
sink for one whole run: every `XPUPEAK_LOG` / `XPUPEAK_VLOG` line, every
`logger::note()`, and every message relayed from a vendor runtime lands on the
document's `log` — scoped by whichever backend logger is open, timed from the
run's start, mirrored line by line to the `-o` sidecar — and is dispatched
as a `Log` event for the channel to render.  The loggers add the run's
structure to it on every run (a line as each backend, device and test
starts, so a crash's sidecar ends where the run died), and the readings:
on the sidecar always, on the document's `log` under `--verbose -o`.
Beside the sidecar, `RunCheckpoint` (`run_checkpoint.cpp`) keeps what has
finished, which `--resume` (`run_resume.cpp`) continues a dead or cancelled
run from.

## Quick Lookups

- Looking for the Peak base class? → `peak.cpp` + `include/common/peak.h`
- Understanding result recording API? → `include/common/logger.h` (header only)
- Emitting a diagnostic? → `XPUPEAK_LOG(level, …)` / `XPUPEAK_VLOG(…)` in `include/common/diagnostics.h`; the levels and where each ends up are documented there, the run-level store in `include/common/run_log.h`
- Understanding result output format? → `run_document.cpp` + `include/common/run_document.h`, schema in `docs/format-v4.md`
- Understanding calibration? → `calibration.cpp` (`pickIters()`, `benchmark_config_t::forDevice()`) + `include/common/calibration.h`
- Understanding gating? → `peak.cpp` + `include/common/peak.h` (gating lives in Peak)
- Adding a new backend? → The `Peak` interface is in `include/common/peak.h` (`kBackend` + `backend()`, `runAll()`, `admit()` -- the one gate per Benchmark per device, `if (auto run = admit(Benchmark::X)) runX(...)` -- with `isAllowed()` for asking, `isDeviceSelected()`, asked once of every device found, and `return unavailable(BackendStatus::NoRuntime, why)` where there is nothing to run on, the word its `enumerate()` gives `BackendInventory::unavailable()` too); a `Backend` enum value in `include/common/benchmark_enums.h` (its position is the run order) and a row in the backend table in `options.cpp` give it its flags; its public entry header declares `BackendEntry <backend>Backend()`, which its sources define as `backendEntry<YourPeak>()` (`include/common/backend_registry.h`, which finds a runtime's `static configure()` / `writeRuntimeStatus()` on the class); `src/registry/backend_registry.cpp` calls it, and `cmake/backends.cmake` puts it in both binaries
- Understanding device inventory structs / JSON? → `inventory.cpp` + `include/common/inventory.h`
- Understanding peaks, headlines, `--summary`, `--compare`? → `measures.cpp` (the measure engine), `model_key.cpp` (which part a processor is) and `run_compare.cpp` (two runs side by side), whose rules are docs/format-v4.md's; the app's Dart engine and compare give the same answers, so a rule changed in one is changed in the other in the same commit

## Key Files

| File | Purpose |
|------|---------|
| `peak.cpp` | `Peak` base class: `applyOptions()` copies CLI state (gating, the `--devices` items that name `backend()`, and what a resumed run's part before finished); `admit()`'s guard tells the run's checkpoint a Benchmark finished, and on a `--skip-crashed` resume records the first one reached instead of running it; `riskyStep()`'s guard tells a worker's supervisor which step it is in, and reads false at a step a worker before it died at |
| `calibration.cpp` | `benchmark_config_t::forDevice()` -- with the global-bandwidth working-set rule's constants -- and `pickIters()` (`include/common/calibration.h`) |
| `diagnostics.cpp` | The diagnostics route (`include/common/diagnostics.h`): the verbose flag, `logMessage()` / `logf()` handing each line to the installed `LogSink` or, with none, to stderr, and `stderrWrite()` past a console capture |
| `run_cancel.cpp` | `xpupeak::requestCancel()/cancelRequested()` — cooperative cancellation observed in `Peak::isAllowed()` and the backend device loops |
| `kernel_constants.cpp` | `populate()` — the xorshift fill that keeps a bandwidth test's buffers incompressible (`include/common/kernel_constants.h`) |
| `host_resources.cpp` | `xpupeak::systemMemoryBytes()`, `memoryBudget()` and `openFileDescriptors()`, per OS (`include/common/host_resources.h`) |
| `run_document.cpp` | The result tree + its single JSON serialization (through `include/common/json_writer.h`): system, conditions, annotations, packages and processors, devices with their software, facts and evidence (`writeDeviceJson()`, the one device writer a listing shares, and `deviceFromDescription()`, the one mapping of a backend's description onto a device), tests and readings with their dims (in a result, canonical: no dim at its default, a test holding what all its readings share, and `dim_keys` declaring each key's class; a checkpoint keeps them as authored), the `--verbose` inventory, and the `log` stream one entry per line. The loader reads any `format_minor` of format 4 and passes over what it does not know; `ext` objects round-trip whole. Also `RunDocument::append`, which folds each backend's logger into the document a run saves, `runLogHeaderJson()` for the sidecar's first line, and `newRunId()` / `newEvidenceKey()`, which a new run is stamped with |
| `hardware_names.cpp` | The NPU unit names, the placeholder names, and the Mesa drivers that append a codename (`include/common/hardware_names.h`) |
| `host_cpu.cpp` | `probeHostCpu()` (`include/common/host_cpu.h`): the host CPU's name (the OS's brand, CPUID's, else a MIDR_EL1 decode) and facts -- clusters, caches, CPUID / MIDR, features, engines -- from sysctls on Apple, sysfs and the device tree on Linux and Android, GLPI, CPU sets and the registry on Windows; built whether or not the CPU backend is, and run where the document is linked, never in a worker of its own |
| `host_gpus.cpp` | `probeHostGpus()` (`include/common/host_gpus.h`): the OS's own list of GPUs, by docs/format-v4.md § Hardware -- sysfs' PCI devices on Linux and a Mac's own GPU there, DXCore on Windows (loaded at run time), IOKit on macOS, none on Android and iOS; called where the document is linked, as `probeHostCpu()` is. `probeHostGpuUse()`: DXCore's memory budget for this process on each |
| `cpu_features.cpp` | The instruction-set probe (`include/common/cpu_features.h`): x86 CPUID and XGETBV, ARM HWCAP, Apple's sysctls, Windows on ARM's registry |
| `hardware_link.cpp` | The linker (`include/common/hardware_link.h`): every device onto the processor it is a view of, and the processors into packages, by the Linking rules of `docs/format-v4.md` -- host, strong (UUID, LUID, PCI bus, registry ID), SoC, sole -- with deterministic ids and the processors' facts merged from the most native backend, the host CPU's from `probeHostCpu()`; the OS's own GPUs (`probeHostGpus()`) take part as views of no backend, order the ids, and are processors whether or not a device reached them; the identifiers' one written form, the HMAC-SHA256 evidence tokens the logger makes as a device opens, `scrubIdentifiers()` (what a library relays reaches the log with its identifiers as tokens: `logger::log()` and `RunLog::onLog()` call it for any message with a source), `listingEvidence()` for a listing's devices, which `linkInventory()` links the same way, and a processor's id and back (`processorIdFor()`, `parseProcessorId()`).  The run calls `linkHardware()` once, after the last backend and before the save; each decision is a `--verbose` line |
| `path_scrub.cpp` | `scrubPaths()` / `scrubArgv()` / `fileNamesOnly()` (`include/common/path_scrub.h`): the parts of a path that name the user or the install -- the home directory as `~`, the user's own temporary directory as `$TMPDIR`, any other home as `<user>`, an app install's random directory as `<install>` -- and argv's program by its file name. `RunLog::appendLocked()` runs every log entry through it, `logger::record()` every reading's `reason`, and a result's and a sidecar's `invocation.argv` are written through it; a checkpoint keeps argv as given, for `--resume` |
| `measures.cpp` | The measure engine (`include/common/measures.h`): measure keys, the best of every key per processor overall and per backend with the tie order, the headline catalog (`HeadlineCatalog::bundled()`, from `measures_catalog.cpp`, which `cmake/embed_catalog.cmake` generates from `app/assets/measures.json` at build time), `describeReading()`'s words; each step names the line of `app/lib/src/model/measures.dart` or `headlines.dart` it mirrors |
| `model_key.cpp` | Model keys (`include/common/model_key.h`), step for step as docs/format-v4.md fixes them; mirrors `app/lib/src/model/model_key.dart` |
| `run_compare.cpp` | Two runs side by side (`include/common/run_compare.h`): pairing by kind and model, verdicts, "method changed", reading by reading (devices described alike, else the only one left of a backend and path on each side; never by place), the order rows list in; `ReadingBaseline`, the per-row `--compare` note; mirrors `app/lib/src/model/compare.dart` |
| `vocabulary.cpp` | The vocabulary's tables (`include/common/vocabulary.h`): one string per enum value, each list append-only and checked against its enum at compile time; the dim keys' classes and defaults, the family table, the vendor id tables |
| `run_host.cpp` | `runBenchmarks()` (`include/common/run_host.h`): the one run both hosts drive, from `--resume` to the save -- the run's own options for a resumed run, `configureBackends()`, `--devices` processor ids, the meta stamped, the `RunLog`, checkpoint and sidecar, the "not in this build" warnings, the `--verbose` inventory, `KeepAwake` and `ThermalWatch`, every enabled backend in registry order (a cancel skips the rest) -- each in a `run` worker when a launcher is set, else here (`runBackendHere()`) -- and what became of each on `backends` (`RunDocument::backendOutcome()`: `not_selected` or `not_reached` from the start, then the backend's own), then link, finish and save. A host's `RunHost` says what differs: its logger per backend, how an entry between backends is shown, where a refusal goes, and an optional `ready` step (the CLI's). Also `enumerateBackends()`, the listings' and the catalog's enumeration, each backend in a `list` worker when a launcher is set |
| `run_workers.cpp` | Worker processes (`include/common/run_workers.h`): the spawn -- `posix_spawn` with every fd closed but stdin (the control pipe), stdout, stderr and fd 3 (the channel), by `POSIX_SPAWN_CLOEXEC_DEFAULT` on macOS, `addclosefrom_np` on glibc 2.34+, fork and `close_range` elsewhere; on Windows `CreateProcessW` with a handle list and every worker in one kill-on-close job --; frames written whole under a lock and read until the channel closes, then how the process ended ("crashed (signal 11, SIGSEGV)", "crashed (exception 0xc0000005)"); the worker's side (`runWorker()`: a `list` worker's sink that frames every diagnostic and its one backend's scan; a `run` worker's seed read from stdin, its options as the supervisor settled them, a RunLog and a checkpoint that relay as frames, its one backend through `runBackendHere()`; `_exit`); the supervisor's side of a run (`runInWorker()`: the seed, frames into the run's RunLog, checkpoint and document, `E` frames to the host's `relayEvent`, cancel and pause forwarded; a worker that died in a Benchmark started again with that crash armed, one that died in a risky step outside every Benchmark with that step armed, up to `kMaxRespawns` of the two together, one that died anywhere else an Error); the inventory's lossless wire form. None of it is compiled for Android or iOS |
| `run_log.cpp` | `RunLog` — the run's `xpupeak::LogSink`: records entries on `doc.log` with the open logger's scope, streams them to the `<output>.log` sidecar as they happen (the record a native crash leaves), caps Debug alone (64 MiB in the document, 128 MiB in the sidecar), and renders through the attached logger or the host's fallback.  A resumed run continues the sidecar and the log's clock |
| `run_checkpoint.cpp` | `RunCheckpoint` — the run's progress (backends, devices and Benchmarks finished) and the `<output>.partial.json` checkpoint, rewritten through a rename at each of those boundaries (`Peak::admit`'s guard, the logger's scope ends) and before the run waits at a boundary between readings (`held`: the Benchmark in flight's tests, whose readings a resumed run keeps), carrying a resumed part's own `resumed` record, and removed once the document is saved unless the run was cancelled |
| `run_resume.cpp` | `--resume`: reads the checkpoint (by its path or the result's) and the sidecar -- or a cancelled run's saved document, whose sidecar went -- refuses another build, or another OS release, build or kernel, re-parses the run's own argv with the skip sets, and seeds the document, log, checkpoint and the part's `resumed` record |
| `units.cpp` | The unit table: token → symbol, quantity, default direction (+ `formatScaledValue()` — SI prefix for display). Keyed by the token a backend passes, so a backend names its unit and nothing more |
| `json.cpp` | Recursive-descent JSON parser, classic-locale numbers. Hand-rolled: it is the only parser XpuPeak needs. Also `jsonEscape()`, which `json_writer.h` declares |
| `host_info.cpp`, `host_info_apple.mm` | `probeSystem()`, the document's `system` — maker, model, OS-given marketing name, SoC, form factor and its evidence, `virtual`, `translated`, the OS in detail — read per OS as docs/format-v4.md's *System* tabulates; `systemIsSoc()` and `deviceTreeSoc()`, the host package's kind; `probeConditions()` / `finishConditions()`, the run's `conditions` at its start and end; `setHostFacts()`, the app's readings (`xpupeak_set_host_facts`). The `.mm` holds what only IOKit, Foundation and Metal answer (the device tree's product names, the power sources, Low Power Mode, the thermal state, the GPU's name on iOS, which names the chip). Never reads a serial, a UUID, a hostname or a name the user gave the device — result files get shared |
| `logger.cpp` | Base `logger` class: result-scope API (`emit()`/`skip()`/`skipAll()`) dispatching `LogEvent`s to the single `onEvent()` hook; `log()` / `note()` stamp a diagnostic with the open scope, hand it to the `RunLog`, and dispatch it as a `Log` event; `TestEnd` stamps the test's `duration_s`, and its `sessions` from the device's ML build history (`include/common/ml/ml_build.h`) where there is one. A test is stamped with the Benchmark `Peak::admit()` has open (`openBenchmark()`), and a reading recorded under another names its own; a device's identity reaches the document only as evidence that identifies nothing -- its identifiers as tokens under the run's key (`RunCheckpoint::evidenceKey()`), made as the device opens. Also whitespace-collapses the documentation strings to one line |
| `logger_text.cpp` | `LoggerText` — renders the event stream as indented/aligned text, each device's header the device card's rows (`deviceRows()`, extras under `--verbose`), with per-row units + the `--compare` note (`logger::baselineNote()`: the baseline's reading of the same device -- `describedAs()`, and its place among those described alike -- test and id), and under `--describe` the wrapped test/reading documentation (desktop CLI). Its own warnings/errors print inline; debug and library-sourced lines go to stderr under `--verbose` only, through `xpupeak::stderrWrite()` so a console capture never re-captures them. Also `printRunSummary()` and `printRunCompare()`, the CLI's reports once a run is saved, laid out around the measure engine's and the compare model's answers, each processor by `processorLabel()` / `processorLine()` |
| `device_text.cpp` | The presenter (`include/common/device_text.h`): a processor's label and facts line, a device's line, title and rows, by docs/format-v4.md § Showing a device; `app/lib/src/model/device_text.dart` is its twin, step for step |
| `inventory.cpp` | `linkInventory()` — a listing linked by the run's own linker (`linkHardware()` over its devices as a document, their evidence made from each description's identity), so its processor ids are a run's; `resolveProcessorSelectors()` — `--devices gpu0` as the devices on it; `inventoryToJson()` — the GUI catalog: each backend's devices flat through the result's device writer, with the listing's `system`, `packages` and `processors`; `printInventory()` — `--list-devices`: the system line, then the host CPU and each processor a device reaches (`processorLabel()`, `processorLine()`) with its devices in run order, one aligned row each (`backend:index` token, `deviceLines()`, driver); the backends' warnings and the ones not available; `--verbose` adds a CPU's CPUID, caches and clusters, a discrete GPU's PCI ids, and each device's name, extras and `Linked by` (`deviceRows()`) |
| `options.cpp` | `parseCliOptions()` (CLI, exits on error) + `parseCliOptionsNoExit()` (embedded, used by `src/ffi`): `--devices` takes `backend:index` items and processor ids (`parseProcessorId()`), `--summary`, `--annotate key=value`; `programName()`, which the usage line and every message prefix print; the backend table (`backendInfo()`: name, flag, built-in), the category and test flag tables, and `--help` generated from them |
| `console_mute.cpp` | `xpupeak::ScopedConsoleMute` — silences stdout+stderr at the fd level for a scope, so vendor runtimes that print below any log level (hipBLASLt's Tensile internals, the ONNX schema registry) cannot wreck the results table. Under `--verbose` it captures instead: a pipe drained by a thread, each line recorded as a `source: "console"` debug entry (first 200 per scope) and echoed to the real stderr. `stderrOnly` mutes only stderr (leaving a table on stdout visible) for a scope wide enough to catch a library's async worker-thread logging; `watch`/`sawWatched()` report whether the muted stream contained given phrases (e.g. a LiteRT accelerator announcing it was lost) even when the text is discarded |
| `coreml_cache.mm` / `coreml_cache_stub.cpp` | `xpupeak::purgeCoreMLCompileCache()` — removes this process's Core ML runtime cache (`~/Library/Caches/<process>/com.apple.e5rt.e5bundlecache`), which keeps every compiled model with its weights and never evicts; called by the Core ML backend per session and by the ONNX backend per provider. Apple-only, a stub elsewhere |
| `dynlib.cpp` | `dynOpen()`/`dynSym()` — load-on-demand vendor libraries (cuBLASLt / hipBLASLt / rocBLAS, ONNX Runtime, LiteRT) so the shipped binary needs only the driver; `dynIsLoaded()`, whether one is already mapped. Deliberately no close: see `include/common/dynlib.h` |
| `runtime_library.cpp` | `xpupeak::RuntimeLibrary` (`include/common/runtime_library.h`): the choice of library the ONNX Runtime, LiteRT and WebGPU loaders share, the open of a chosen file or a default search with the error each gives, the next-start check (`sameModulePath()`), and `macLibrarySearch()` |
| `keep_awake.cpp` | `xpupeak::KeepAwake` — holds the machine out of idle sleep for one run, which owns one (`run_host.cpp`). A Windows power request, a macOS IOKit assertion, and on Linux logind's and the desktop's inhibitors through a libsystemd loaded at run time; a no-op on Android/iOS, where the app holds the screen. What each platform takes and why: `include/common/keep_awake.h` |
| `screen_hold.cpp` | `setHostOnScreen()` / `setRunPaused()` / `holdGate()`: the app says through `xpupeak_set_on_screen` whether it is on screen and through `xpupeak_set_paused` whether the run is paused, and at the thermal gate's boundaries a run waits, without limit, while it is off screen or paused -- a phone moves an off-screen app to background cores and clocks and then freezes it. Each change is on the run's log (`RunLog::hostNote`); the CLI never says, so never waits: `include/common/screen_hold.h` |
| `thermal.cpp`, `thermal_ios.mm` | `xpupeak::ThermalWatch` (one per run, beside `KeepAwake`) and `thermalGate()`, which the logger calls as each test begins and after each reading: while Android's AThermal or iOS's thermal state reads severe or worse it waits, up to five minutes, for the device to cool to light, and logs each status (lines starting `thermal status`, which the app's pause indicator reads). A no-op elsewhere: `include/common/thermal.h` |

## Scope invariant: one open test at a time

A `TestScope` must be closed before a sibling one opens. `LoggerText` streams
each metric as it arrives (with `mergedPad` for incremental alignment), so an
overlapping `beginTest` would interleave rows from two tests — the saved file
would still be complete in the `RunDocument`, the table wouldn't.

Three guards make that impossible now: `beginTest()` implicitly closes an open
test and emits a `Note` naming both tests; `TestScope::end()` only emits
`TestEnd` while it is still the open scope, so every `TestBegin` has exactly one
`TestEnd` (which the FFI/GUI channel depends on); and `renderTestBegin()`
flushes rather than clears. Still prefer calling `end()` explicitly (see
`runCacheBandwidth`) — it is the intent-revealing form and avoids the note.

## The global-bandwidth working set must outgrow the cache

Every backend warms one buffer and then re-reads that same buffer for the whole
timed phase, so anything that stays cache-resident is counted as memory traffic
it never was. `benchmark_config_t::forDevice()` owns the sizing for all of them;
the reasoning for each constant is at the constant.

A backend passes what its API knows, and nothing more:

| passes | why |
|---|---|
| CUDA, oneAPI, OpenCL | cache size only — their query returns the true last level |
| ROCm | cache size **and** board memory — HIP's `l2CacheSize` excludes the MALL / Infinity Cache |
| Vulkan | device-local heap only, and only for a discrete GPU — Vulkan has no cache query at all |
| Metal, ONNX, Core ML | neither — unified memory, so the memory proxy would be system RAM |
| WebGPU, LiteRT | neither — their APIs report no cache or memory size |

Never pass memory that is not the device's own (an iGPU heap, a unified-memory
part): the proxy assumes the last level is a fixed fraction of board memory, and
that ratio only holds for discrete parts.

Every backend prints the working set it settled on under `--verbose`. That line
is the first thing to look at when a bandwidth number comes in above what the
memory can physically do — see `src/cpu/AGENTS.md` for the same rule applied to
the CPU's own STREAM arrays, which are sized separately.

## Runtimes that compile models leave things on disk; a backend cleans up its own

Every backend that hands work to a vendor runtime has to know what that
runtime persists, because a benchmark compiles hundreds of one-off models
per run and nothing about "a cache" assumes that.  What was checked:

| runtime | persists | bounded? | cleaned by |
|---|---|---|---|
| Core ML (E5RT), reached by the Core ML backend, the ONNX CoreML provider, and any future LiteRT Core ML delegate | every compiled model **with its weights, twice**, under `~/Library/Caches/<process or bundle id>/com.apple.e5rt.e5bundlecache` (inside the app container on iOS) | **no** — 292 GB / 12k entries accumulated; a 16384-cube session adds 4.5 GB; macOS reports it "available" as purgeable while writes get ENOSPC | `xpupeak::purgeCoreMLCompileCache()` (`coreml_cache.mm`): per Core ML session, per ONNX provider, and as a backstop after every backend in the run (`run_host.cpp`) |
| ONNX Runtime CoreML EP's own `.mlpackage`, and its profiling JSON | temp directory, per session | removed by ORT on release / `removeProfileArtifacts` | the ONNX backend |
| ONNX TensorRT / OpenVINO / QNN / NNAPI engine or context caches | only when the provider option enabling them is set | off — XpuPeak sets none | n/a |
| CUDA / OpenCL PTX JIT (`~/.nv/ComputeCache`), Mesa shader cache, Metal shader cache, DirectML, driver pipeline caches | small compiled kernels | yes — driver-capped or OS-managed, kilobytes per kernel here | the driver |
| SYCL persistent JIT cache | only with `SYCL_CACHE_PERSISTENT=1` | off by default | n/a |

The rule for a new backend: find out where its runtime writes, and if the
answer is "per model, unbounded", clean it in the session teardown and add
a row here.  Temporary files a backend writes itself carry the process id
in their name and are swept at the next start (`src/coreml/coreml_session.mm`
is the pattern), because a process that dies mid-session cleans nothing.

## When You Change This Directory

- If you change the `Peak` interface or the result format → `include/common/AGENTS.md`
  § When You Change This Directory says what else changes.
- If you add a utility function → update this file's Key Files table.
- If you add a word to the vocabulary → append it to its enum in
  `include/common/vocabulary.h` and its table in `vocabulary.cpp` (the
  static_asserts hold them in step), and to the spec's *Vocabulary* tables.
- If you change `LogEvent` or the event kinds → update `src/ffi/logger_ffi.cpp` (JSON mirror) and the Dart decoder `app/lib/src/ffi/xpupeak_events.dart`.
- If you change `LogEntry` → it is serialized in one place (`logEntryToJson`) for the document, the sidecar and the loader, but the FFI event (`logger_ffi.cpp`) and the Dart `LogEntry` (`app/lib/src/model/run_document.dart`) mirror it by hand.
- If you add/remove a file → update `src/common/CMakeLists.txt` and this file.
