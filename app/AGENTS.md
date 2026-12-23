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
  xpupeak-gui target owns final assembly).  The library finds its worker
  host beside itself at the build root (`src/ffi/engine.cpp`); without it,
  every backend runs in the app's process, as on a phone.
- Android: `flutter build apk --release` / `flutter build appbundle --release`
  (Gradle drives `src/ffi/android/CMakeLists.txt`; needs
  `git submodule update --init`). The bundle includes ONNX Runtime and
  LiteRT (`libLiteRt.so` + its OpenCL GPU accelerator, 8.6 MB) for
  **arm64-v8a** (devices) and **x86_64** (emulator / Chromebooks) —
  `armeabi-v7a`/`x86` are excluded as legacy 32-bit ABIs; see the packaging
  block in `android/app/build.gradle.kts`. With AAB Play serves a split APK
  per ABI, so per-device size stays bounded.  The WebGPU runtime and the NPU libraries are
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
  at the release `third_party/runtimes.properties` pins, and add each new
  Snapdragon to its generation's group under both "QTI" and "Qualcomm"
  (Play cannot tell them apart), each MediaTek under "Mediatek".  A
  chipset with no published generation stays out until one is published
  (SM8735, SM7750 and SM7635 at LiteRT 2.4.1) -- the wrong Skel loads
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
  Runtime (Microsoft's NuGet package at the vendored headers' release, its
  iOS xcframework cached under `build-ios/`) and links it in; `--no-onnx`
  skips it.  It fetches LiteRT too -- Google's iOS dylibs of the runtime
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
  find nothing in this app.  A name with an info glyph ends in U+FFFC, the
  glyph's `WidgetSpan` (`_NameWithInfo`): match it with `find.textContaining`.
- Screenshots: `integration_test/screenshots_test.dart` is not a test but the
  renderer behind `tools/screenshots.sh` -- the real shell over stub bindings,
  fed `results/` runs.  It runs on the desktop engine because flutter_tester's
  font manager answers every family with its test font -- the bundled Sora
  included -- so a shot taken there would show none of the app's type.

## Quick Lookups

- Native bindings, event decoding, the run's threading? → `lib/src/ffi/`:
  `xpupeak_bindings.dart`, `xpupeak_events.dart`, `XpuPeakRun` (`xpupeak_runner.dart`)
- Where the catalog and runs execute? → through the C ABI in the app's
  process, the catalog and each run on a worker isolate; on desktop the
  native side runs each backend in a worker process of its own
  (`XpuPeakBindings.runsInWorkers`, `src/ffi/AGENTS.md`), so whether a
  runtime choice waits for the next launch is
  `BenchmarkService.runtimeFixedOnceLoaded`
- Backends that reach no device, and why? → the dashboard's Not available
  list (`_Unavailable`, `ui/dashboard/dashboard_screen.dart`), from
  `CatalogBackend.reason`
- A run's lifecycle: launch, pause, cooling down, saving? → `BenchmarkService`
  (`lib/src/services/benchmark_service.dart`)
- A phone run's power state in `conditions`? → `HostFacts` (`lib/src/services/host_facts.dart`)
- The device catalog and its processors? → `BackendCatalog` (`lib/src/model/catalog.dart`)
- A device scan that hung or was slow? → its log in `~/.xpupeak/scans/`, one per scan
  (`RunHistoryStore.scanLogPath`), written by `xpupeak_set_scan_log()`: the last backend
  "started" with no "ended" is the one
- Showing a processor or a device? → `processorLabel`, `processorLine`, `deviceLines`, `deviceTitles`, `deviceRows`
  (`lib/src/model/device_text.dart`); cards: `groupDevices` (`ui/dashboard/processor_groups.dart`)
- A backend's or a headline's name on screen? → `backendTitle` (`device_text.dart`),
  `headlineLabel` (`lib/src/ui/common/format.dart`); what a device was reached through,
  beside its name → `throughText` (there too)
- Argv? → `RunConfig.toArgs` (`lib/src/model/run_config.dart`); `--verbose` is
  `SettingsService.verbose`, passed to `BenchmarkService.start`
- The run document? → `RunDocument` (`lib/src/model/run_document.dart`), with
  `hardware.dart`, `result_model.dart`, `device_info.dart`; its words: `vocabulary.dart`
- One number or a table of readings? → `TestShape` (`result_model.dart`),
  `TestResult.collapsible` (`run_document.dart`)
- Peaks and measure keys? → `RunMeasures.of` (`lib/src/model/measures.dart`); the
  headline catalog: `HeadlineCatalog` (`headlines.dart`) over `assets/measures.json`
- Which part a processor is? → `modelKey` (`model_key.dart`)
- Comparing runs? → two: `RunCompare.of` (`lib/src/model/compare.dart`); two to
  `maxCompareRuns` (4), A the base: `ManyCompare.of` and `Standing`
  (`lib/src/model/compare_many.dart`), read from History by `compareRuns`
  (`lib/src/services/compare_loading.dart`)
- One run's backends against each other, a device at a time? → `BackendCompare`
  (`compare.dart`) over a `BackendView` per device of the processor;
  `BackendCompareScreen` and the results header's `CompareBackendsButton`
  (`lib/src/ui/compare/compare_backends.dart`), History's row menu
  (`compareBackendsOf`); what tells two views of one backend apart:
  `backendNames` (`lib/src/ui/common/format.dart`)
- The compare screen, and picking its runs? → `CompareScreen` (`lib/src/ui/compare/`,
  `allSameHardware` and `sideLabels` in `compare_words.dart`); History's `_PickBar`
  (`history_screen.dart`)
- The results screen? → `LiveResultsScreen` / `SavedResultsScreen`
  (`lib/src/ui/results/results_screen.dart`) over `ResultsBody`; Summary: `summary_view.dart`
- A test's explanation, readings not taken, diagnostics? → `_InfoGlyph`,
  `_UnavailableSection`, `_DiagnosticsSection` (`lib/src/ui/results/results_body.dart`)
- Saved runs, the index, where each came from? → `RunHistoryStore`
  (`lib/src/services/run_history_store.dart`); index rows: `RunSummary` (`run_summary.dart`)
- A run the app died in? → `RunHistoryStore.listCrashLogs` / `CrashLog`; Android's
  record of the death: `ProcessExit` (`lib/src/services/process_exit.dart`)
- Continuing a run that stopped part-way? → `ResumeOffer`
  (`lib/src/services/resume_offer.dart`), `RunResumeState`, `BenchmarkService.resume`
- The "Run paused" notification? → `RunNotice` (`lib/src/services/run_notice.dart`)
- A phone's screen sleeping mid-run? → `ScreenWake` (`lib/src/services/screen_wake.dart`)
- A run's annotations (History's Details)? → `lib/src/ui/history/details_editor.dart`,
  written by `withAnnotations` (`lib/src/model/document_edit.dart`)
- Which ONNX Runtime, LiteRT and WebGPU libraries load; plugin EPs; Windows ML? →
  `SettingsScreen` (`lib/src/ui/settings/settings_screen.dart`), `SettingsService`, `main()`
- Screens, the shell, where a screen opens? → `lib/src/ui/`; `XpuPeakShell`
  (`ui/app.dart`), `savedRunRoute` (`ui/common/run_route.dart`)
- Colours, type, geometry? → `CP.of(context)` (`lib/src/theme/xpupeak_theme.dart`)
- Buttons, cards, tabs, chips, switches, rows? → `lib/src/ui/common/kit.dart`

## Rules that span files

- The app names no test: screens show what the catalog, the events and the
  document carry, and argv holds only device, category and time flags, so a
  test added natively needs no app change.
- The model keeps every word as the file spells it, so a newer build's words
  show as written.  Only the presenters (`device_text.dart`, `format.dart`)
  change what people read; keys, routes and `--devices` tokens keep the
  file's word.
- Every screen shows a processor or a device through `device_text.dart`
  alone: no capability chips, no hardware on a device row, a device's name in
  a list only on the card of devices nothing linked, the driver only on the
  device card.
- A compare's pairing, ratios, verdicts and revision rule are
  `compare.dart`'s; a screen lays them out and adds only its own words
  (`compare_words.dart`).  Several runs reach a compare only through
  History; one run's backends compare from its results or its row there, and
  never across two devices.

## Design language

"Soft tint": a white ground (near-black in dark mode) with neutral UI, and a
pale tinted card per processor kind with dark text on it -- CPU blue, GPU
green, NPU violet; deep tints with light text in dark mode; any other kind
neutral.  A compare's runs -- or, within one run, its backends -- are A
blue, B orange, C teal and D purple, and there colour is only ever a fill --
the letter badges, the run cards, a soft tint behind the best value, which is
also bold, and the pill beside it that says how far it leads the next best --
so numbers stay ink.  One typeface, Sora (bundled in `assets/fonts/sora/`, SIL OFL, listed with the licences),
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
  mark in `tools/icons/xpupeak_master_1024.png` (transparent, no tile) (both repo-root `tools/`,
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
- If you reword a native log line the app matches by its text → change
  `benchmark_service.dart` / `run_history_store.dart` with it: `thermal status `
  (`src/common/thermal.cpp`); `held until the run is resumed`, `the app left
  the screen`, `the app is back on screen` (`src/common/screen_hold.cpp`);
  `resumed the run` (`src/common/run_resume.cpp`).
- If you add a CLI-flag mapping → keep `run_config.dart` in sync with
  `src/common/options.cpp`.
- versionCode continues the retired native app's sequence (pubspec
  `version: x.y.z+N`).
- New Snapdragon or Tensor chipsets in phones, or a LiteRT bump → update
  the NPU whitelist (NPU delivery, above) before the next Play release.
