# app — Flutter GUI (Android, iOS, macOS, Linux, Windows)

One Flutter app for every GUI platform, driving the native backends through
the `src/ffi` C ABI (Dart FFI — no JNI, no platform channels for the bridge).

## Building / running

- Desktop (canonical): `cmake -B build && cmake --build build --target xpupeak-gui`
  → complete bundle at `build/xpupeak-gui/` (macOS: `XpuPeak.app` with
  `xpupeak_ffi.framework` embedded + re-signed; Linux: bundle with
  `lib/libxpupeak_ffi.so`; Windows: flat dir with `xpupeak_ffi.dll`).
  GUI is skipped when the Flutter SDK isn't detectable or `-DXPUPEAK_ENABLE_GUI=OFF`.
- The Windows and Linux runner executables are named **xpupeak-gui**, never
  `xpupeak` or `XpuPeak` — the release zip puts them beside the CLI binary,
  and a case-insensitive file system can't tell those apart. The macOS app is
  `XpuPeak.app` at the zip root. What the user sees is "XpuPeak" on every
  platform: the Android label, iOS `CFBundleName`/`CFBundleDisplayName`, the
  macOS bundle, the Linux and Windows window titles, `Runner.rc`, and the
  app's own text. Lowercase `xpupeak` is for commands, files and URLs; the
  reverse-DNS IDs and method channels end in `XpuPeak` (`kr.XpuPeak`), except
  Android's published `kr.clpeak`.
- macOS disk image: `cmake --build build --target xpupeak-gui-dmg`
  (`tools/make_dmg.sh`; ad-hoc signed, so a downloaded copy is quarantined).
- Desktop dev loop: build `xpupeak_ffi` and `xpupeak-engine` once, then
  `XPUPEAK_FFI_PATH=<build>/xpupeak_ffi.framework/xpupeak_ffi flutter run -d macos`
  (a plain `flutter build macos` does NOT embed the framework — the
  xpupeak-gui target owns final assembly).  The engine host is found beside
  that library at the build root; `XPUPEAK_ENGINE_PATH` names one outright.
- Android: `flutter build apk --release` / `flutter build appbundle --release`
  (Gradle drives `src/ffi/android/CMakeLists.txt`; needs
  `git submodule update --init`). The bundle includes ONNX Runtime and
  LiteRT (`libLiteRt.so` + its OpenCL GPU accelerator, 8.6 MB) for
  **arm64-v8a** (devices) and **x86_64** (emulator / Chromebooks) —
  `armeabi-v7a`/`x86` are excluded as legacy 32-bit ABIs; see the packaging
  block in `android/app/build.gradle.kts`. With AAB Play serves a split APK
  per ABI, so per-device size stays bounded (fat APK would be 86 MB vs
  107 MB for every slice).  The WebGPU runtime and the NPU libraries are
  not part of that: `tools/fetch_android_libs.sh` stages both before a
  build that should have them, and the build packages whatever is staged.
  wgpu-native's `libwgpu_native.so` (7-8 MB per ABI once stripped) goes into
  `android/webgpu/jniLibs/<abi>/` (git-ignored), which the base packages for
  both ABIs; nothing staged, the WebGPU backend lists no runtime.  Every
  vendor's NPU libraries go into the NPU modules under `android/npu/`
  (git-ignored `jniLibs/`), and the build packages each module staged -- LiteRT's vendor shims (with several vendors present the app
  picks the SoC's at launch) and, for Qualcomm, the QNN runtime both
  backends load and ONNX Runtime's QNN plugin.  Staging any switches the
  build to extracting native libraries at install (LiteRT finds the shim
  by listing a directory, which an APK's internal `lib/` is not), and
  Gradle refuses an incomplete Qualcomm set or libraries an older script
  left in the base.  MediaTek's and Google Tensor's runtimes are system
  libraries on the device; Samsung's shims are published nowhere.  See NPU
  delivery below and `src/litert/AGENTS.md`, Packaging.
- NPU delivery (Android, Play): each NPU module is a dynamic feature
  module -- `android/npu/<module>/AndroidManifest.xml` names its device
  groups, `android/npu/module.gradle.kts` builds them all, and
  `settings.gradle.kts` includes those staged -- that Play installs with
  the app only on the chipsets of its groups: `qualcomm_runtime` (the QNN
  runtime and both stacks' Qualcomm libraries) on every whitelisted
  Snapdragon, `qualcomm_runtime_vNN` (one Hexagon generation's Skel/Stub) on
  that generation's, `google_tensor_runtime` on Tensor G3–G6 and
  `mediatek_runtime` on the Dimensity chipsets LiteRT's MediaTek plugin
  names; any other phone downloads none.  The whitelist is
  `android/app/device_targeting_configuration.xml`.
  Play matches the exact pair the phone reports (`ro.soc.manufacturer`,
  `ro.soc.model`) and has no vendor-wide selector, so a chipset missing
  there gets no NPU libraries and lists no NPU, silently.  **Keep the
  whitelist current, from time to time as new chipsets reach phones and at
  every LiteRT bump**: diff it against LiteRT's
  `litert/vendors/qualcomm/supported_soc.csv` (chipset → Hexagon
  generation), the Tensor models in
  `litert/python/aot/vendors/google_tensor/target.py` and the MediaTek
  models in `kPluginSocModels` (`litert/vendors/mediatek/compiler/
  compiler_plugin.cc`) and `litert/vendors/mediatek/supported_soc.csv`,
  at the tag `third_party/litert/README.md` pins, and add each new
  Snapdragon to its generation's group under both "QTI" and "Qualcomm"
  (Play cannot tell them apart), each MediaTek under "Mediatek".  A
  chipset with no published generation stays out until one is published
  (SM8735, SM7750 and SM7635 at LiteRT 2.3.0) -- the wrong Skel loads
  nothing.  A new generation needs a module directory and
  a group of its own; `fetch_android_libs.sh` stops on a Skel with no
  module.  bundletool refuses a bundle whose modules carry native
  libraries for different ABI sets, so each module also builds an empty
  library for every ABI of the base (`android/npu/stub/`), keeping the
  32-bit and x86_64 splits; and it decides extraction per module, so
  `module.gradle.kts` copies the base's `useLegacyPackaging`.  Device
  targeting is an experimental AGP API
  (`android.experimental.enableDeviceTargetingConfigApi`).  A universal APK
  built from the bundle (bundletool `--mode=universal`) fuses every module;
  `flutter build apk` carries none.
- iOS: `tools/build_ios_native.sh` first (stages
  `ios/xpupeak_native/xpupeak_ffi.xcframework` + optional Vulkan pieces), then
  `flutter build ios` / `flutter run`.  That script also fetches ONNX
  Runtime (Microsoft's NuGet package, ~157 MB, its iOS xcframework cached
  under `build-ios/`) and links it in;
  `--no-onnx` skips it, `XPUPEAK_IOS_ONNXRUNTIME_XCFRAMEWORK` points at your
  own build.  It fetches LiteRT too -- Google's iOS dylibs of the runtime
  and its Metal accelerator, device and simulator slices, ~42 MB, from its
  litert bucket -- and stages them under `ios/xpupeak_native/embed-{device,
  simulator}/`, from where the Runner's embed phase copies and signs them
  into `Frameworks/` to be dlopen'd; `--no-litert` leaves the backend out,
  `XPUPEAK_IOS_LITERT_DIR` points at your own slices.  See
  `src/litert/AGENTS.md`, Packaging.  WebGPU's runtime comes the same way:
  wgpu-native's iOS release builds of `libwgpu_native.dylib` (device and
  simulator, 7 MB each, SHA-256 pinned, cached under `build-ios/`), staged
  beside LiteRT's for the embed phase; `--no-webgpu` leaves the backend out.
- Tests: `flutter test` (pure Dart) or
  `XPUPEAK_FFI_PATH=… flutter test` to include the native-bridge tests.
  A test finds a tooltip or the back button through `test/finders.dart`,
  never `find.byTooltip` or `tester.pageBack()`: those know only
  `package:flutter/material.dart`'s `Tooltip`, not `material_ui`'s, and
  find nothing in this app.
- Screenshots: `integration_test/screenshots_test.dart` is not a test but the
  renderer behind `tools/screenshots.sh` -- the real shell over stub bindings,
  fed `results/` runs.  It runs on the desktop engine because flutter_tester's
  font manager answers every family with its test font -- the bundled Sora
  included -- so a shot taken there would show none of the app's type.

## Quick Lookups

- Native bindings / event decoding? → `lib/src/ffi/` (`xpupeak_bindings.dart`,
  `xpupeak_events.dart`; threading contract in `xpupeak_runner.dart` —
  `NativeCallable.listener` + `Isolate.run`, `done` event = drain barrier)
- A phone run's power state in `conditions`? → `HostFacts`
  (`lib/src/services/host_facts.dart`), with its platform halves in
  `MainActivity.kt` and `ios/Runner/AppDelegate.swift` (channel
  `kr.XpuPeak/system`): Android's power source (the sticky
  `ACTION_BATTERY_CHANGED`) and battery saver, iOS's power source
  (`UIDevice.batteryState`; the native side reads Low Power Mode there).
  `BenchmarkService` reads them just before every launch and hands them to
  `xpupeak_set_host_facts` (`XpuPeakEngine.setHostFacts`), leaving out what
  the platform could not answer.  Desktop never calls it: the engine
  process reads these itself, and the setter is not forwarded to it
- Where do the catalog and runs execute? → `XpuPeakEngine`
  (`lib/src/ffi/xpupeak_engine.dart`).  Desktop: a `xpupeak-engine` process
  per catalog and per run (`ChildProcessEngine` / `ChildRun`; one JSON event
  per stdout line, a "cancel" line on stdin, the runtime setup passed as the
  host's `--set-*` options).  The app's own process holds the GUI toolkit and
  a GL driver, and a vendor runtime beside them can break on what they load
  (`src/ffi/engine.cpp` has the case).  Android and iOS, and a desktop build
  without the host: in-process (`InProcessEngine`).  `BenchmarkService`
  takes one; tests pass none and get the in-process engine over their stub
  bindings
- Showing a processor or a device -- a label, a facts line, a device's line
  or card rows? → `lib/src/model/device_text.dart`, the twin of
  `include/common/device_text.h` (the same words, docs/format-v4.md
  § Showing a device), and nothing else: the dashboard's and the custom
  run's cards (`groupDevices`: the processor's label and facts line, each
  row its backend's name and `deviceLines()`), the Summary's cards
  (`flagshipLabel` / `flagshipFacts`) and a backend tab's device card
  (`deviceRows()`, titled with the processor's name, the extras and
  `Linked by` folded).  No capability chips, no hardware on a device row,
  no device name in a list but on a card of devices nothing linked, no
  driver but on the device card.  A card's capitals line is the label
  through `capitals()` (`format.dart`), which keeps an abbreviation's
  plural (`30 SMs`).  A live run's device card is its saved one: its
  device event carries `type`, `facts` and `software`, and `ResultsBody`'s
  `deviceCatalog` (the catalog the run was launched on, found by
  `BackendCatalog.deviceFor`) gives the processor until the run is linked
  and saved
- The device catalog, and the processors its devices are views of? →
  `BackendCatalog` (`lib/src/model/catalog.dart`): `backends` as each
  enumerated, each one's devices flat in the result's device shape
  (`CatalogDevice` is a `DeviceDescription`), and beside them `system`,
  `packages` and `processors` (the result
  document's `PackageInfo` / `ProcessorInfo`, `hardware.dart`), linked by the
  native side as a run links its devices; each `CatalogDevice.processor`
  names its processor and `devicesOf(id)` lists a processor's devices with
  their `--devices` tokens.  OpenCL's devices carry their platform and its
  index themselves, which is all `RunConfig`'s `DeviceRef` takes
  (`deviceRef()`).  `--devices` takes the processor id too (`gpu0`:
  every device on it), which `ResumeOffer.plannedDevices` counts as those
  devices.  A catalog from an older native library has none of it
- Argv construction (device/category/time flags)? → `lib/src/model/run_config.dart`
  (never emits per-test flags — the UI is data-driven so test churn in the
  core needs no app changes). `--verbose` is not run configuration: it is the
  app setting `SettingsService.verbose`, read at the moment of launch and
  passed as `BenchmarkService.start(verbose:)` by every launch site
- Diagnostics? → the document's `log` (`LogEntry` in
  `lib/src/model/run_document.dart`, one stream for the whole run, built from
  `log` events live and read straight off the file in history).
  `_DiagnosticsSection` at the foot of `results_body.dart` is counts-only
  (total lines + a pointer at the exported file): rendering per-line rows
  made the GUI sluggish on phones during heavy runs, so the file a user
  exports is where the contents are read.  Every screen shows the section
  only while Settings' Verbose diagnostics is on
  (`SettingsService.verbose` → `ResultsBody.showDiagnostics`): the live and
  just-finished runs watch the setting, a saved run's screen is handed it
  as it opens.  Settings → "Verbose diagnostics"
  (`settings_screen.dart`) turns debug-level recording on for every run and
  links to the issue tracker, which is how a problem on a phone reaches a
  maintainer
- A run the app died in? → `RunHistoryStore.listCrashLogs()`: the native side
  streams `<id>.xpupeak.log` while a run is in flight and removes it once the
  document is written, so one left behind is a crashed run's only record.
  History lists it, marked "did not finish" (`_CrashRow`), among the
  saved runs in one list by start time, with export and delete; the
  in-flight run's own sidecar is excluded by
  `BenchmarkService.inFlightRunId`.  On Android the run's id is stamped on
  the process while it is in flight, and the listing first appends
  Android's record of that process's death -- reason, memory, the native
  tombstone -- to the run's sidecar (`lib/src/services/process_exit.dart`,
  with its platform half in `MainActivity.kt`).  On desktop the engine process dies
  instead of the app: `ChildRun` ends the run with a synthesized `done`,
  `BenchmarkService.runFailure` says how, the results screen shows it over
  the readings that arrived, and nothing is indexed -- there is no document
- Continuing a run that stopped part-way? → beside its sidecar the native
  side keeps `<id>.xpupeak.partial.json`, what it finished
  (`include/common/run_checkpoint.h`), and the app `<id>.xpupeak.resume.json`,
  the device catalog and OS release it started on (`RunResumeState`).  A
  cancelled run keeps both beside the result it saved, and a cancelled run
  continued that died in turn is listed as one that did not finish
  (`RunHistoryStore.listCrashLogs`).  `ResumeOffer`
  (`lib/src/services/resume_offer.dart`) says whether a run can be
  continued -- same XpuPeak, OS release, devices and runtimes -- and how to
  word what happened; a run that died on screen, unless the user ended it,
  is continued with `--skip-crashed`.  History offers Continue on every run
  that can be, the dead ones' tiles with "View what's saved"
  (`openCheckpoint` in `results_screen.dart`);
  `BenchmarkService.refreshResumeOffer` puts only the newest the app died in
  on the dashboard (`_ResumePanel`, dismissible), within a day and while no
  newer run has started.  `BenchmarkService.resume` shows the checkpoint at
  once and launches `--resume`, which saves every part as one document under
  the same id
- Pausing a run? → Pause in the live view (`BenchmarkService.setPaused` →
  `EngineRun.setPaused`: `xpupeak_set_paused` in process, a "pause" line to
  the engine process on desktop).  The run finishes the reading in flight
  and holds at its next boundary between readings
  (`include/common/screen_hold.h`), whose `held until the run is resumed`
  line is what turns "Pausing" into "Paused"; it stays paused, wherever the
  app goes, until Resume
- The "Run paused" notification? → `lib/src/services/run_notice.dart`, with
  its platform halves in `MainActivity.kt` (channel `kr.XpuPeak/notify`, the
  POST_NOTIFICATIONS request) and `ios/Runner/AppDelegate.swift`.  The
  permission is asked once, at the first run; `BenchmarkService` posts on
  `hidden` while a run is in flight, clears it on `resumed`, at the run's
  end and on cancel -- or swaps it for "Run finished" when the run ends off
  screen -- and `main()` clears a stale one at launch.  Its status-bar icon
  is generated with the rest (`tools/icons/generate_icons.py`)
- Run grouping / formatting? → `lib/src/model/run_document.dart`; the run's
  `system` (OS, architecture, model) is `RunMeta.system`, typed as
  `RunMeta.systemInfo`, its name as a person reads it `RunMeta.systemName`
  (the `system.name` annotation, else the OS's name, the model id, …), its
  OS line `osName` / `osVersion` / `arch`.  The hardware is
  `RunDocument.packages` / `.processors` and each `DeviceRun`'s `processor`,
  `link`, `facts`, `evidence`, `software` (`lib/src/model/hardware.dart`),
  and as the presenters read it `DeviceRun.description` (a
  `DeviceDescription`, `lib/src/model/device_info.dart`, the shape a
  catalog's device has too);
  each test's `benchmark` (family), `revision` and `dims`, and each
  reading's `dims` and family override, are on `TestHeader` /
  `MetricResult`.  The vocabulary's mirror is `lib/src/model/vocabulary.dart`
  -- for reasoning only: the model keeps every word as the file spells it,
  so a newer build's words show as written
- A processor's peaks, best of backends, measure keys? → the measure engine,
  `lib/src/model/measures.dart` (`RunMeasures.of(doc)`: per processor, the
  best reading of every measure key overall and per backend, with the
  reading it came from), pure Dart, by the algorithm `docs/format-v4.md`
  fixes -- a C++ engine in the CLI must give the same answers.  A dim key
  this build does not know takes its class from the file's `dim_keys`
  (`RunMeta.dimKeys`), so a newer file's variant keys still merge.  What the
  results summary shows is the headline catalog, `assets/measures.json`
  (`HeadlineCatalog`, `lib/src/model/headlines.dart`; format in
  `docs/format-v4.md` § The headline catalog): peak floating-point and
  integer compute, each with the data type it was reached at, and peak
  memory bandwidth -- raw readings, never a derived score.  The engine's
  answers are checked against hand-worked ones on the fixtures in
  `test/fixtures/` (`test/measures_test.dart`)
- Comparing two runs? → `lib/src/model/compare.dart`, pure Dart over the
  measure engine, by the rules of `docs/format-v4.md` § Two runs side by
  side, which a compare in the CLI must answer alike.  Each side is a
  `CompareRun` (a document, its `RunMeasures`, its History row);
  `RunCompare.of(a, b, catalog:)` pairs the processors (`pairProcessors`:
  by kind, then `processorModel`) and compares each pair (`PairCompare`):
  `headlines`, then `both` / `onlyA` / `onlyB` by category
  (`bothByCategory` …), each value a `CompareValue` naming its run,
  backend, device, test, reading and revision, each pair of values a
  `Verdict` (ratio above 1 when A is better, winner, factor, or
  `methodChanged`; `readsSame` where `--compare` says "the same" or
  "within 0.05%", and a screen marks neither side better); where the pair
  is one model, `devices` compares reading by reading.  By backend: each
  pair's `backends` (`SharedBackendCompare`) sets it side by side through
  each backend both processors were seen through, that backend's bests
  alone, beside `backendsOnlyA` / `backendsOnlyB`; on `RunCompare`, the
  `backends` both runs have, those of one (`backendsOnlyA` …), and
  `unpairedDevicesA` / `unpairedDevicesB`, a shared backend's devices no
  pair sets side by side through it.  `swapped()` (the backend views
  turned round too), `withPair()` and `withoutPair()` are the screen's
  swap and re-pair.  One processor's backends against each other:
  `BackendCompare`.  The two backend views are the app's alone --
  `--compare` prints neither -- and add no rule: they read the engine's
  per-backend bests, judged as the pair's.  Runs come in through History
  only -- `RunHistoryStore.loadForCompare` / `compareRuns`
  (`lib/src/services/compare_loading.dart`); a file from another machine
  is imported first, as History imports it.  A screen that shows a
  compare reads this API and adds only its own words: no pairing, ratio
  or revision rule lives in a widget.  `test/compare_test.dart` checks it
  on the fixtures
- The compare screen? → `lib/src/ui/compare/`: `compare_screen.dart` with
  its parts `compare_same.dart` (one machine twice: each processor's
  headlines, then every reading both runs took, backend by backend and
  device by device), `compare_cross.dart` (anything else: the processors
  paired, their headlines, every measure both have, by processor or backend
  by backend) and `compare_parts.dart` (the run cards, value cells and
  tiles); and `compare_words.dart`, the words it and History put around the
  model's.  Which of the two it is: `isSameHardware` there -- every pair one
  model compared reading by reading and no processor unpaired.  A run
  card's Change pops a `CompareChange` back to History's pick.
  `test/compare_screen_test.dart`
- Picking two runs to compare? → History's Compare runs
  (`history_screen.dart`), the only way into a compare: a tap picks A, then
  B, a third drops the oldest.  The floating `_PickBar` (the kit's
  `CFloatingBar`) names each pick, and once both are read into a compare
  (`compareRuns`) says by `isSameHardware` which kind they make; Compare
  pushes `CompareScreen`.  `test/history_pick_test.dart`
- What the results screen shows? → a header naming the run (its name,
  else the machine's, over its model, OS and date: `_heading` in
  `results_screen.dart`) with one action, Share (`ExportService.exportRun`:
  the share sheet on a phone, a save dialog on desktop); under it
  `ResultsBody`, which is tabs: for a finished run (one read from a file:
  `document.meta` set) **Summary** first -- a `FlagshipCard` per processor
  (`lib/src/ui/results/summary_view.dart`), each number tappable for every
  backend's best and its "via" link opening that backend on that device,
  then `BackendTiles` and `SystemPanel` -- then a tab per backend with its
  device view (device chips where the backend reached several, the
  device's card in its kind's tint, each category's tests as rows that
  open onto their readings, Expand all / Collapse all).  A live run has only the
  backend tabs, following the device in flight; the just-finished screen
  shows `BenchmarkService.savedDocument`, the file read back, since only it
  holds the hardware.  A file whose devices nothing linked is summarised
  device by device, and says so
- A backend or a headline in words people read? → `backendName` (`Core
  ML`, `ONNX Runtime`, the CLI's `--help` names) and `headlineLabel` in
  `lib/src/ui/common/format.dart`, used wherever one is shown: results tabs,
  Summary, dashboard, custom run, live run, History, compare, the resume
  offer and the paused notification.  Keys, routes, `--devices` tokens and
  the model keep the file's word
- A run's details (`annotations`)? → History's Details action
  (`lib/src/ui/history/details_editor.dart`): the recommended keys and any
  others the file holds, written into the file's own text by
  `withAnnotations()` (`lib/src/model/document_edit.dart`), which replaces
  only that member and keeps every other byte and every key it does not
  know; a cancelled run's checkpoint gets them too, since `--resume` starts
  from it.  The index row is rebuilt from the file, so the list shows the
  name.  The list row shows the run's name, else the system's (`runName`),
  its tags -- Imported, Resumed (measured in parts: the file's `resumed`),
  Cancelled -- its day, and its processors where the file has them
  (`RunSummary`)
- "What does this test measure?" → an info glyph beside the name, at both
  levels (test title and each reading's label in the expanded breakdown), one
  explanation per dialog: `_InfoGlyph` → `_showInfoDialog()` in
  `lib/src/ui/results/results_body.dart`.  Names wrap rather than ellipsize
  (a device or test name is identity — its tail is what distinguishes two of
  them), so every name goes through `_NameWithInfo`, which rides the glyph in
  the text as a `WidgetSpan` after the last word — a reserved column at the
  name's edge was tried and dropped, since on a wide desktop window it left a
  visible gap between a short name and its glyph.  In tests that makes a
  documented name's plain text `name + U+FFFC`: match it with
  `find.textContaining`, not `find.text`.  A test's own text arrives on
  `test_begin`, inside the `TestHeader` a `TestResult` is built from; each
  reading's rides the reading.
- Collapsed number, or a table of readings? → `TestResult.shape` /
  `.collapsible` (`lib/src/model/run_document.dart`).  A **homogeneous** test
  collapses to its best reading — its readings are variants of one measurement,
  so one number is the answer.  A **heterogeneous** one starts expanded — its
  readings measure different things, and the largest is not the test's result
  but merely its largest number, so its row shows its `axis` ("DATA TYPE")
  where a value would stand, open by default and closable to that row.
  A single-reading test collapses whatever its shape, since a one-row table
  says nothing the row does not.  `shape` is authored natively and cannot be
  inferred — see `docs/format-v4.md`.
- Meters beside readings? → none: the results screen prints each reading's
  number and marks a homogeneous test's best ("Best", `_BestBadge` in
  `results_body.dart`).  `TestResult.barFraction` is still in the model,
  read by no screen: a reading's size against the largest in its test,
  whichever direction is better.  A meter that comes back draws that, with
  the kit's `CMeter` -- a picture of the number beside it.  Scaling it by
  which reading is *best* was tried and reverted: on a latency test it drew
  the shortest time as the longest bar.  `direction` decides which reading a homogeneous test
  collapses to and marks, and whether a `--compare` delta reads better or
  worse.
- Readings that could not be taken? → `DeviceRun.unavailable`, rendered by
  `_UnavailableSection` at the foot of the page.  It collects whole
  unsupported tests **and** the individual readings missing from tests that
  otherwise ran, so the tables above hold nothing but measurements.
- History persistence? → `lib/src/services/run_history_store.dart`
  (`<base>/runs/<id>.xpupeak.json` written natively via `-o`, `index.json`
  sidecar).  Viewing is a plain `jsonDecode` — the saved document is already
  the shape the UI renders, so there is no native loader in the path and
  history stays readable when the native library cannot be loaded at all.
  `<base>` is `$HOME/.xpupeak` on desktop — never `~/Documents`, which costs a
  macOS TCC consent prompt — and `<app documents>/xpupeak` on Android/iOS,
  where that directory is inside the sandbox and is what the Files app shows.
  `origins.json` beside the index says where each run came from
  (`RunOrigin`: measured by this app, or imported; runs saved before it have
  neither), which History's filters and Imported tag, the compare's run
  cards and the sidebar's recent runs read.  An index row an older build
  wrote is read with what it lacks at its default, and `list()` takes its
  `resumed` from the file.  `RunHistoryStore.changes` ticks after every
  change to the saved runs, and the index's read-modify-writes queue one at
  a time.
  Files from another `format_version` are skipped, not half-parsed, and Import
  (History) refuses one clpeak 3.x wrote, by its schema, with a message that
  says so (`writtenBy3x`, the same words as the CLI's).
- Run lifecycle state? → `lib/src/services/benchmark_service.dart`
- Which ONNX Runtime is loaded, and how a user changes it? →
  `lib/src/ui/settings/settings_screen.dart` + `SettingsService.onnxLibraryPath`.
  The path is applied in `main()` **before** `BenchmarkService` is built,
  because that constructor enumerates and enumeration is what loads the
  runtime — applied any later it would be a launch too late, which is why
  `main()` is async and `SettingsService.load()` reads prefs up front.
  The runtime setup -- library, Windows ML switch and folder -- is set
  once per process: the first runtime that loads fixes it
  (`src/onnx/AGENTS.md`, "One runtime setup per process").  On desktop
  every catalog and run is a new engine process, so a change applies to the
  next one (`BenchmarkService.runtimeFixedOnceLoaded` is false, and the
  settings hints say so).  In-process (mobile), since the saved one loads at
  startup, a change is normally saved for the next launch.  It always
  reaches `xpupeak_set_onnx_library()` /
  `xpupeak_set_onnx_winml()`: while no runtime has loaded it takes effect and
  `BenchmarkService` re-enumerates; otherwise the native side keeps it and
  reports it as `OnnxStatus.pendingRuntime`, and the panel shows the active
  setup and, dimmed beneath it, the inactive "Next launch" one with the
  note that it takes effect then.
  There is no in-app relaunch: the old process's exit, with everything the
  backends had loaded, was slow and visible.  LiteRT's and WebGPU's
  libraries work the same way (`LitertStatus.pendingPath`,
  `WebgpuStatus.pendingPath`); WebGPU's card shows only where the build has
  the backend (`WebgpuStatus.builtIn`).  On iOS the picker is
  replaced by "Built into the app": ONNX Runtime is statically linked there
  (Apple's pod is a static framework and iOS will not dlopen another), which
  `OnnxStatus.linkedIn` reports, and LiteRT and wgpu-native are embedded in
  the bundle, the one place iOS loads a library from.
- Plugin execution providers and Windows ML? → the same screen, desktop
  only: `SettingsService.onnxEpLibraries` (name + path per library, the
  registration name guessed from the file name and confirmed in a dialog)
  and `onnxWinml` / `onnxWinmlPath` (Windows, in its own panel directly
  under the runtime it belongs with), applied in `main()` beside the
  library path.  The plugin list stays live -- a change goes through
  `BenchmarkService.setOnnxEpLibraries` and a re-enumeration -- while
  Windows ML is part of the runtime setup above.  `OnnxStatus.epLibraries`
  says how each registered on the last enumeration (empty = pending), and
  the panel shows it per row.  Enabling Windows ML makes the first
  enumeration of the launch install the Store providers, so it can take
  minutes the first time.
- Phone screen sleeping mid-run? → `lib/src/services/screen_wake.dart`
  (`wakelock_plus`, held from `BenchmarkService.start()` to `_finalize()`;
  Android/iOS only — a sleeping display stops the frames the run was budgeted
  for, which moves the scores of everything measured after it).  A desktop
  machine sleeping mid-run is the native launch's to prevent, as in the CLI:
  `include/common/keep_awake.h`
- Run sitting on "Paused — the device is hot"? → the native side waits for a
  hot phone to cool (`include/common/thermal.h`); `BenchmarkService.coolingDown`
  follows its `thermal status` log lines
- Screens? → `lib/src/ui/` (dashboard, run_config, live_run, results,
  history, compare, settings, about; the shell in `app.dart`).  The
  dashboard and the custom run lay the catalog out a card per processor
  with `dashboard/processor_groups.dart` (`groupDevices`, `ProcessorGrid`).
  About's licences are `about/licenses_screen.dart`, in the app's frame
  rather than Material's `LicensePage`: the Flutter packages and the Sora
  licence `main()` registers
- Where a screen opens, and the sidebar's recent runs? → `XpuPeakShell`
  (`app.dart`): a sidebar from `cWideWidth` (900), a bottom bar below it,
  around a navigator of its own whose first route holds the four
  destinations in an IndexedStack.  A screen's `Navigator.of(context).push`
  opens inside it -- beside the sidebar, or over the bottom bar on a phone
  -- and choosing a destination closes it; dialogs stay on the root
  navigator.  A saved run's results push on `savedRunRoute(id)`
  (`ui/common/run_route.dart`): that is how the sidebar marks the open run
  and remembers it among the last three opened
  (`SettingsService.recentRunIds`), as it does a run that just finished.
  History's count and the recent runs are read from
  `RunHistoryStore.indexed()` whenever `changes` ticks.  Runs start from
  the dashboard alone: the sidebar has no run actions
- Colours / type / geometry? → `lib/src/theme/xpupeak_theme.dart`:
  `CP.of(context)` -- the neutrals (`ground`, `surface`, `ink`, `muted`,
  `line`, …), `kind(kind)` for a processor kind's `KindHue` (CPU, GPU, NPU;
  neutral for any other), `runA` / `runB` for a compare's `RunHue`, the
  radii (`CP.rCard` …) and Sora's type styles (`h1`, `h2`, `body`, `caps`,
  `figure(size)` …); the `ThemeData` there is glue only
- Buttons, cards, tabs, chips, switches, rows? → `lib/src/ui/common/kit.dart`

## Design language

"Soft tint": a white ground (near-black in dark mode) with neutral UI, and a
pale tinted card per processor kind with dark text on it -- CPU blue, GPU
green, NPU violet; deep tints with light text in dark mode; any other kind
neutral.  A compare's two runs are A blue and B orange, and there colour is
only ever a fill -- the letter badges, the run cards, a soft tint behind the
better value, which is also bold -- so numbers stay ink.  One typeface,
Sora (bundled in `assets/fonts/sora/`, SIL OFL, listed with the licences),
numbers in tabular figures, big bold headings.  Rounded geometry (cards
24–26 px, rows and inner panels 16–22, pills), 1 px hairlines, and no
elevation but the floating pick bar's shadow, the selected segment's, a
switch knob's edge and History's row menu.
Primary actions are ink-filled pills, secondary ones 1.5 px ink-outlined
pills, quiet ones underlined text; every target is at least 44 px.  No
decorative icons inside cards.  Both palettes are fixed in `CP` --
`ColorScheme.fromSeed` is deliberately not used -- and the appearance is
Settings' (System, Light or Dark; System by default).

Build screens from `ui/common/kit.dart` (`CPanel`, `CKindCard`,
`CKindLabel`, `CSectionHeader`, `CSection`, `CRow`, `CButton`,
`CIconButton`, `CBackButton`, `CTabStrip`, `CSegmented`, `CChip`,
`CDeviceChip`, `CSearchField`, `CSwitch`, `CCheckbox`, `CTag`, `CValue`,
`CValueTile`, `CLetterBadge`, `CFold`, `CEmptyBox`, `CHeader`, `CDialog`,
`CGlyph`, …), not from `Card` / `Chip` / `Switch` / `AppBar` /
`NavigationRail` / `ListTile`.  The kit is built on raw `GestureDetector` +
`MouseRegion` under `CTap`, which adds keyboard focus and the control's
semantics, so nothing splashes -- which is also why the theme sets
`NoSplash.splashFactory` (see the animation trap below).

## Traps

- **The live-run screen must not animate, and must not rebuild per event.**
  The GUI process holds a graphics context on the same GPU it benchmarks
  (`C+G` in nvidia-smi), so every presented frame is GPU work competing with
  the running kernel — an indeterminate progress indicator pins the app at
  60 fps for the whole run and costs **10-15% of the GPU score**. Hence:
  static indicators only, `BenchmarkService` coalesces events onto a slow
  tick, the elapsed clock is its own 1 Hz leaf widget, and `ResultsBody`
  builds rows lazily. Cutting frame rate, not CPU work, is what recovers the
  score. Rationale is at each site (`live_run_screen.dart`,
  `benchmark_service.dart`).

## Hand-edited generated files

`flutter create` regeneration can clobber these — re-apply if you recreate
the platform dirs:

- `linux/CMakeLists.txt`, `windows/CMakeLists.txt` — `BINARY_NAME xpupeak-gui`
  (+ Linux `APPLICATION_ID kr.XpuPeak`; `windows/runner/Runner.rc`
  InternalName/OriginalFilename);
  `macos/Runner/Configs/AppInfo.xcconfig` — `PRODUCT_NAME = XpuPeak` (the
  bundle, its executable, and the name in the menu bar and Dock),
  `PRODUCT_BUNDLE_IDENTIFIER = kr.XpuPeak`; the RunnerTests `TEST_HOST` in
  `macos/Runner.xcodeproj/project.pbxproj` follows `PRODUCT_NAME`
- `macos/Runner/{DebugProfile,Release}.entitlements` — App Sandbox disabled
  (device probing, dlopen, real ~/.xpupeak)
- `macos/Runner/MainFlutterWindow.swift`, `linux/runner/my_application.cc`,
  `windows/runner/main.cpp` — 1280x860 default window size (macOS also sets a
  900x640 content minimum and centers)
- `linux/runner/my_application.cc` + `linux/CMakeLists.txt` — window icon:
  GTK has no `.rc`-style resource embedding, so the runner loads
  `data/xpupeak_icon.png` from the (relocatable) bundle at startup and the
  runner CMake installs it there. X11 only — Wayland ignores window icons and
  matches an installed `.desktop` file by application ID instead.
- `ios/Runner.xcodeproj/project.pbxproj` — bundle id `kr.XpuPeak.ios` +
  "Embed XpuPeak native frameworks" script phase (consumes
  `ios/xpupeak_native/`, staged by `tools/build_ios_native.sh`)
- `android/app/build.gradle.kts` — `kr.clpeak`, minSdk 33, abiFilters, the
  NDK pin (`ndkVersion`), `externalNativeBuild` → `src/ffi/android/CMakeLists.txt`.
  `kr.clpeak` is the published Play identity, so it stays, along with the
  `namespace`, the NPU modules' namespaces and `MainActivity` in
  `kotlin/kr/clpeak/`; only what the user sees says XpuPeak
- `android/app/src/main/AndroidManifest.xml` — `uses-native-library
  libOpenCL.so`, POST_NOTIFICATIONS
- `ios/Runner/AppDelegate.swift` — the `RunNotice` and `HostFacts` channels
- every platform's app icon — all generated by
  `tools/icons/generate_icons.py` (needs Pillow) from the XpuPeak
  wordmark in `tools/icons/xpupeak_master_1024.png` (both repo-root `tools/`,
  alongside `build_ios_native.sh`). Never hand-edit an icon
  PNG; change the script and re-run it. It also writes the iOS
  `AppIcon.appiconset/Contents.json` (single 1024 universal + dark/tinted)
  and Android's `mipmap-anydpi-v26/ic_launcher.xml` +
  `values/ic_launcher_background.xml`.

## When You Change This Directory

- If the event schema or C ABI changes → update `lib/src/ffi/` and
  `src/ffi/AGENTS.md`.
- If `LogEntry` or the sidecar header changes natively → mirror it in
  `lib/src/model/run_document.dart` and `CrashLog.read()` in
  `lib/src/services/run_history_store.dart`.
- If you add a CLI-flag mapping → keep `run_config.dart` in sync with
  `src/common/options.cpp`.
- versionCode continues the retired native app's sequence (pubspec
  `version: x.y.z+N`).
- New Snapdragon or Tensor chipsets in phones, or a LiteRT bump → update
  the NPU whitelist (NPU delivery, above) before the next Play release.
