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
  (needs `git submodule update --init`).  A build that should have WebGPU or
  an NPU runs `tools/fetch_android_libs.sh` first; what the app packages and
  NPU delivery on Play: `android/AGENTS.md`.
- iOS: `tools/build_ios_native.sh` first, then `flutter build ios` /
  `flutter run`.  The script stages the engine and the runtimes under
  `ios/xpupeak_native/`, which the Runner's embed phase copies and signs;
  its header says what it fetches, and the `--no-*` flags that leave a
  backend out.
- Tests: `flutter test` (pure Dart) or
  `XPUPEAK_FFI_PATH=… flutter test` to include the native-bridge tests.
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
- The dashboard's launcher, and the custom run? → `lib/src/ui/dashboard/`,
  `RunConfigScreen` (`lib/src/ui/run_config/run_config_screen.dart`)
- Argv? → `RunConfig.toArgs` (`lib/src/model/run_config.dart`); `--verbose` is
  `SettingsService.verbose`, passed to `BenchmarkService.start`
- The run document? → `RunDocument` (`lib/src/model/run_document.dart`), with
  `hardware.dart`, `result_model.dart`, `device_info.dart`; its words: `vocabulary.dart`
- One number or a table of readings? → `TestShape` (`result_model.dart`),
  `TestResult.collapsible` (`run_document.dart`)
- Peaks and measure keys? → `RunMeasures.of` (`lib/src/model/measures.dart`); the
  headline catalog: `HeadlineCatalog` (`headlines.dart`) over `assets/measures.json`
- System, package and processor keys? → `systemModelKey`, `packageModelKey`, `modelKey` (`model_key.dart`)
- Comparing runs? → two: `RunCompare.of` (`lib/src/model/compare.dart`); two to
  `maxCompareRuns` (4), A the base: `ManyCompare.of` and `Standing`
  (`lib/src/model/compare_many.dart`), read from History by `compareRuns`
  (`lib/src/services/compare_loading.dart`)
- One run's backends against each other, a device at a time? → `BackendCompare`
  (`compare_many.dart`) over a `BackendView` per device of the processor;
  `BackendCompareScreen` and the results header's `CompareBackendsButton`
  (`lib/src/ui/compare/compare_backends.dart`), History's row menu
  (`compareBackendsOf`); what tells two views of one backend apart:
  `backendNames` (`lib/src/ui/common/format.dart`)
- The compare screen? → `CompareScreen`, one library in `lib/src/ui/compare/`:
  - `compare_screen.dart`: the page, its header and which compare it is
  - `compare_same.dart`: one machine several times, reading by reading
  - `compare_cross.dart`: different machines, by processor or by backend
  - `compare_backends.dart`: one run's backends
  - `compare_runs.dart`: the run cards, the swap button, the banner
  - `compare_rows.dart`: what both compares share: the page and its table of
    measures (`_ComparePage`, over a `CompareTable`), and their pieces
  - `compare_values.dart`: a value's cell and tile, the mark on the best, and
    the star on a headline's
  - `compare_pairing.dart`: the dialog that pairs a processor by hand
  - `compare_words.dart` (a library of its own): run names, captions;
    `allSameHardware`, `sideLabels`
- Picking a compare's runs? → History's `_PickBar` (`history_bars.dart`)
- History's list? → `lib/src/ui/history/`: `history_screen.dart` (the state:
  pick, select, import), `history_rows.dart` (a run's row, a dead run's, their
  menus), `history_bars.dart` (search, filters, the floating bars)
- The results screen? → `LiveResultsScreen` / `SavedResultsScreen`
  (`lib/src/ui/results/results_screen.dart`) over `ResultsBody` (`results_body.dart`:
  the tabs and what each lists); Summary: `summary_view.dart`
- A device's card, a test's row, its explanation? → `_DeviceCard`
  (`results_device.dart`), `_TestLine`, `_InfoGlyph` (`results_rows.dart`)
- Readings not taken, diagnostics? → `_UnavailableSection`, `_DiagnosticsSection`
  (`results_foot.dart`)
- Pieces only the results use (fact grid, quiet pill, group heading)? → `results_kit.dart`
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
- What is kept between launches? → `SettingsService` (`lib/src/services/settings_service.dart`):
  the theme, the runtimes' libraries, verbose, the runs opened last
- Sharing or saving a run's file? → `ExportService` (`lib/src/services/export_service.dart`)
- Which ONNX Runtime, LiteRT and WebGPU libraries load; plugin EPs; Windows ML? →
  `SettingsScreen` (`lib/src/ui/settings/settings_screen.dart`; its cards:
  `settings_runtimes.dart`, `settings_cards.dart`), `SettingsService`, `main()`
- The version, the source, the licences? → `AboutScreen`, `LicensesScreen` (`lib/src/ui/about/`)
- Screens, the shell, where a screen opens? → `lib/src/ui/`; `XpuPeakShell`
  (`ui/app.dart`), `savedRunRoute` (`ui/common/run_route.dart`)
- Colours, type, geometry? → `CP.of(context)` (`lib/src/theme/xpupeak_theme.dart`)
- Buttons, cards, tabs, chips, switches, rows? → `lib/src/ui/common/kit.dart`
  (Design language, below)
- Which test covers what? → Tests, below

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
- A compare hides no value: what one column alone has is a row among the
  rest, since a headline can be one.  Each headline has one star, on its best
  value.

## Design language

"Soft tint": a white ground (near-black in dark mode) with neutral UI, and a
pale tinted card per processor kind with dark text on it -- CPU blue, GPU
green, NPU violet; deep tints with light text in dark mode; any other kind
neutral.  A compare's runs -- or, within one run, its backends -- are A
blue, B orange, C teal and D purple, and there colour is only ever a fill --
the letter badges, the run cards, a soft tint behind the best value, which is
also bold, and the pill for the lead or joint best. With three or four
columns, gaps from the best use neutral pills --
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

Build screens from the kit, not from `Card` / `Chip` / `Switch` / `AppBar` /
`NavigationRail` / `ListTile`.  Import `ui/common/kit.dart`; the pieces are in
`ui/common/kit/`:

- `tap.dart`: `CTap`, `cWash`, `cIsWide`
- `glyphs.dart`: `CGlyph`, `CGlyphs`
- `surfaces.dart`: `CPanel`, `CKindCard`, `CSection`, `CSectionHeader`, `CFloatingBar`
- `values.dart`: `CValue`, `CTag`, `CKindLabel`, `CCount`, `CLetterBadge`
- `buttons.dart`: `CButton`, `CIconButton`, `CBackButton`
- `controls.dart`: `CSwitch`, `CChip`, `CDeviceChip`, `CSearchField`
- `tabs.dart`: `CTabStrip`, `CSegmented`
- `rows.dart`: `CRow`, `CExpander`
- `page.dart`: `CHeader`, `CFormPage`, `CFormSection`, `CEmpty`, `CEmptyBox`, `CDialog`

The kit is built on raw `GestureDetector` +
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

## Tests

`test/harness.dart` holds what the widget tests stand on: the native library's
stub, a window of a size, a folder of runs, and History over it.
`test/fixtures/` holds two hand-written format 4 runs, an SoC laptop and a
desktop with a discrete card.

- `golden_test.dart` reads the shared format fixtures in `../tests/golden/`.
- `models_test.dart`: argv, event and document decoding, the index's rows, how
  a value is written
- `measures_test.dart`, `compare_test.dart`: the measure engine and the compare,
  against answers worked out by hand
- `document_edit_test.dart`: an annotation's write keeps the file's other bytes
- `diagnostics_test.dart`: `log` events, run-log sidecars, the verbose setting
- `resume_offer_test.dart`: whether a stopped run is offered to be continued
- `history_location_test.dart`, `history_v4_filter_test.dart`: where the runs
  are kept, and which files are listed
- `history_pick_test.dart`, `history_select_test.dart`: picking runs to
  compare, selecting runs to delete
- `history_resumed_test.dart`, `history_overflow_test.dart`: the Resumed tag; a
  dead run's row on a phone
- `run_screens_test.dart`: the dashboard, the custom run, Settings and About in
  both sizes and themes; the live run, which never animates
- `results_summary_test.dart`, `results_info_test.dart`,
  `results_overflow_test.dart`: the Summary and header; explanations and the
  best mark; long names
- `compare_screen_test.dart`, `compare_backends_test.dart`: the two compare
  screens
- `onnx_pending_runtime_test.dart`: Settings' setup for the next launch
- `ffi_integration_test.dart`, `app_smoke_test.dart`: the native bridge and the
  app over it; skipped without `XPUPEAK_FFI_PATH`

A test finds a tooltip or the back button through `test/finders.dart`, never
`find.byTooltip` or `tester.pageBack()`: those know only
`package:flutter/material.dart`'s `Tooltip`, not `material_ui`'s, and find
nothing in this app.  A name with an info glyph ends in U+FFFC, the glyph's
`WidgetSpan` (`_NameWithInfo`): match it with `find.textContaining`.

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
- New Snapdragon, Tensor or Dimensity chipsets in phones, or a LiteRT bump →
  update the NPU whitelist (`android/AGENTS.md`, NPU delivery).
