// The screens around a run -- the dashboard, the custom run, the live run --
// and Settings and About: each lays out at a desktop and a phone width in
// both themes; the sidebar's two pills do what the dashboard's buttons do;
// and the live run never animates (app/AGENTS.md, Traps).
//
// Pure Dart: the shell is pumped over stub bindings and a service pinned in
// the state each case needs.
import 'dart:ffi' hide Size;
import 'dart:io';

import 'package:ffi/ffi.dart';
import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';
import 'package:flutter/scheduler.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:provider/provider.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:xpupeak/src/ffi/xpupeak_bindings.dart';
import 'package:xpupeak/src/model/catalog.dart';
import 'package:xpupeak/src/model/run_config.dart';
import 'package:xpupeak/src/model/run_document.dart';
import 'package:xpupeak/src/services/benchmark_service.dart';
import 'package:xpupeak/src/services/export_service.dart';
import 'package:xpupeak/src/services/resume_offer.dart';
import 'package:xpupeak/src/services/run_history_store.dart';
import 'package:xpupeak/src/services/settings_service.dart';
import 'package:xpupeak/src/theme/xpupeak_theme.dart';
import 'package:xpupeak/src/ui/app.dart';
import 'package:xpupeak/src/ui/common/format.dart';
import 'package:xpupeak/src/ui/dashboard/processor_groups.dart';
import 'package:xpupeak/src/ui/run_config/run_config_screen.dart';

import 'finders.dart';

/// An Apple M1 Pro as the native catalog lists it: three processors, each
/// reached by several backends, and a backend that found nothing.
final Map<String, dynamic> _catalogJson = {
  'backends': [
    _backend('Metal', 'metal', [
      _device(0, 'Apple M1 Pro', 'gpu', 'gpu0', sw: {'api_version': '4'}),
    ]),
    _backend('Vulkan', 'vulkan', [
      _device(0, 'Apple M1 Pro', 'gpu', 'gpu0', sw: {
        'api_version': '1.4.359',
        'implementation': 'KosmicKrisp',
        'native_api': 'metal',
        'driver': '26.2.99',
      }),
    ]),
    _backend('OpenCL', 'opencl', [
      _device(0, 'Apple M1 Pro', 'gpu', 'gpu0',
          cu: 16,
          mhz: 1000,
          mem: 26800603136,
          sw: {'api_version': '1.2', 'driver': '1.2 1.0'}),
    ], platform: 'Apple'),
    _backend('CPU', 'cpu', [
      _device(0, 'Apple M1 Pro', 'cpu', 'cpu0', cu: 10, mem: 34359738368),
    ]),
    _backend('CoreML', 'coreml', [
      _device(0, 'Apple Neural Engine', 'npu', 'npu0',
          sw: {'accelerator': 'neural_engine'}),
      _device(1, 'Apple M1 Pro', 'gpu', 'gpu0',
          sw: {'accelerator': 'gpu'}),
      _device(2, 'CPU', 'cpu', 'cpu0', sw: {'accelerator': 'cpu'}),
    ]),
    {
      'name': 'LiteRT',
      'flag': 'litert',
      'available': false,
      'reason': 'LiteRT library (libLiteRt) not found',
      'devices': [],
    },
    _backend('ONNX', 'onnx', [
      _device(0, 'Apple Neural Engine', 'npu', 'npu0',
          sw: {'provider': 'CoreMLExecutionProvider', 'version': '1.31.0'}),
      _device(1, 'CPU', 'cpu', 'cpu0',
          sw: {'provider': 'CPUExecutionProvider', 'version': '1.31.0'}),
    ]),
  ],
  'system': {'memory_bytes': 34359738368},
  'packages': [
    {'id': 'pkg0', 'kind': 'soc', 'vendor': 'apple', 'name': 'Apple M1 Pro'},
  ],
  'processors': [
    {
      'id': 'cpu0',
      'kind': 'cpu',
      'package': 'pkg0',
      'name': 'Apple M1 Pro',
      'isa': 'arm64',
      'cores': 10,
      'threads': 10,
      'clusters': [
        {'kind': 'performance', 'cores': 8},
        {'kind': 'efficiency', 'cores': 2},
      ],
      'engines': [
        {'kind': 'matrix', 'name': 'AMX', 'scope': 'cluster'},
      ],
    },
    {
      'id': 'gpu0',
      'kind': 'gpu',
      'package': 'pkg0',
      'name': 'Apple M1 Pro',
      'arch': 'Apple7',
      'integrated': true,
      'compute_units': 16,
      'compute_unit': 'core',
      'clock_mhz': 1000,
    },
    {
      'id': 'npu0',
      'kind': 'npu',
      'package': 'pkg0',
      'name': 'Apple Neural Engine',
      'compute_units': 16,
      'compute_unit': 'core',
    },
  ],
};

Map<String, dynamic> _backend(
        String name, String flag, List<Map<String, dynamic>> devices,
        {String? platform}) =>
    {
      'name': name,
      'flag': flag,
      'available': true,
      'devices': [
        for (final d in devices)
          {
            'backend': name,
            'platform': ?platform,
            if (platform != null) 'platform_index': 0,
            ...d,
          },
      ],
    };

Map<String, dynamic> _device(int index, String name, String type,
        String processor,
        {int cu = 0,
        int mhz = 0,
        int mem = 0,
        Map<String, String> sw = const {}}) =>
    {
      'device_index': index,
      'name': name,
      'type': type,
      'processor': processor,
      if (sw.isNotEmpty) 'software': sw,
      if (cu > 0 || mhz > 0 || mem > 0)
        'facts': {
          if (cu > 0) 'compute_units': cu,
          if (mhz > 0) 'clock_mhz': mhz,
          if (mem > 0) 'memory_bytes': mem,
        },
    };

class _StubBindings implements XpuPeakBindings {
  @override
  bool runsInWorkers() => false;

  @override
  XpuPeakLaunch get launch => (_, _, _, _) => 0;

  @override
  XpuPeakRequestCancel get requestCancel => () {};

  @override
  void setOnScreen(bool onScreen) {}

  @override
  void setPaused(bool paused) {}

  @override
  void setHostFacts(Map<String, Object> facts) {}

  @override
  String version() => '4.0.0';

  @override
  String? takeString(Pointer<Utf8> ptr) => null;

  @override
  Map<String, dynamic> backendCatalog() => _catalogJson;

  @override
  void setOnnxLibrary(String path) {}

  @override
  void setOnnxEpLibraries(List<OnnxEpLibrary> libs) {}

  @override
  void setOnnxWinml({required bool enabled, required String path}) {}

  @override
  OnnxStatus onnxStatus() => OnnxStatus.fromJson(const {
        'available': true,
        'version': '1.31.0',
        'path': '/opt/homebrew/lib/libonnxruntime.1.31.0.dylib',
        'error': '',
        'epLibraries': [],
        'winml': {'enabled': false, 'path': '', 'error': ''},
      });

  @override
  void setWebgpuLibrary(String path) {}

  // No WebGPU backend in these builds: the settings screen offers no card.
  @override
  WebgpuStatus webgpuStatus() =>
      WebgpuStatus.fromJson(const {'builtIn': false});

  @override
  void setLitertLibrary(String path) {}

  @override
  void setLitertNpuStageDir(String dir) {}

  @override
  LitertStatus litertStatus() =>
      const LitertStatus.unavailable('LiteRT library (libLiteRt) not found');
}

/// The service pinned in one state; what the screens call is recorded
/// rather than run.
class _PinnedService extends BenchmarkService {
  _PinnedService(RunHistoryStore history,
      {this.live = false,
      this.offer,
      this.failure,
      RunDocument? doc})
      : _doc = doc ?? RunDocument(),
        _pinnedCatalog = failure != null
            ? BackendCatalog(const [])
            : BackendCatalog.fromJson(_catalogJson),
        super(_StubBindings(), history) {
    _pinnedConfig = RunConfig.allDevices(_pinnedCatalog);
  }

  bool live;
  bool cancellingRun = false;
  final ResumeOffer? offer;
  final String? failure;
  final RunDocument _doc;
  final BackendCatalog _pinnedCatalog;
  late RunConfig _pinnedConfig;

  final starts = <RunPreset?>[];
  final pauses = <bool>[];

  @override
  BackendCatalog get catalog => _pinnedCatalog;
  @override
  RunConfig get config => _pinnedConfig;
  @override
  bool get catalogReady => true;
  @override
  String? get catalogError => failure;
  @override
  bool get isLoadingCatalog => false;
  @override
  BenchmarkState get state => !live
      ? BenchmarkState.idle
      : cancellingRun
          ? BenchmarkState.cancelling
          : BenchmarkState.running;
  @override
  bool get isRunning => live;
  @override
  RunDocument get document => _doc;
  @override
  ResumeOffer? get resumeOffer => offer;
  @override
  Duration get elapsed => const Duration(minutes: 7, seconds: 42);

  @override
  void updateConfig(void Function(RunConfig) mutate) {
    mutate(_pinnedConfig);
    notifyListeners();
  }

  @override
  Future<void> start({RunPreset? preset, bool verbose = false}) async {
    starts.add(preset);
  }

  @override
  void setPaused(bool pause) {
    pauses.add(pause);
    paused = pause;
    notifyListeners();
  }

  @override
  void cancel() {
    cancellingRun = true;
    notifyListeners();
  }
}

/// A run in flight on the Neural Engine, through Core ML, after the GPU
/// backends.
RunDocument _liveDocument() => RunDocument()
  ..runFor('Metal', 'Metal', 'Apple M1 Pro', 0)
  ..runFor('CoreML', 'CoreML', 'Apple Neural Engine', 0);

const _desktop = Size(1280, 860);
const _phone = Size(390, 844);

late Directory _tmp;

Future<void> _pump(WidgetTester tester, BenchmarkService service,
    {required Size size, ThemeMode theme = ThemeMode.light}) async {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.reset);
  final settings = await SettingsService.load();
  final history = RunHistoryStore(directoryOverride: _tmp);
  await tester.pumpWidget(MultiProvider(
    providers: [
      Provider.value(value: history),
      Provider(create: (_) => ExportService()),
      ChangeNotifierProvider.value(value: settings),
      ChangeNotifierProvider<BenchmarkService>.value(value: service),
    ],
    child: MaterialApp(
      theme: XpuPeakTheme.light(),
      darkTheme: XpuPeakTheme.dark(),
      themeMode: theme,
      home: const XpuPeakShell(),
    ),
  ));
  await tester.pump();
}

/// Leave the screen, so the live run's clock stops its timer.
Future<void> _unmount(WidgetTester tester) async {
  await tester.pumpWidget(const SizedBox.shrink());
}

void main() {
  setUp(() {
    SharedPreferences.setMockInitialValues({});
    _tmp = Directory.systemTemp.createTempSync('xpupeak_screens');
  });
  tearDown(() => _tmp.deleteSync(recursive: true));

  test('the catalog groups by processor, then by kind where unlinked', () {
    final catalog = BackendCatalog.fromJson(_catalogJson);
    final groups = groupDevices(catalog);
    // The processor's label and facts line (device_text.dart), the label
    // in capitals.
    expect([for (final g in groups) g.label],
        ['CPU · 10 CORES', 'GPU · 16 CORES', 'NPU · 16 CORES']);
    expect(groups[0].facts, '8P + 2E · arm64 · AMX · 32.0 GB');
    expect(groups[1].facts, 'integrated · Apple7 · 1.0 GHz');
    expect(groups[2].facts, 'in Apple M1 Pro');
    expect([for (final d in groups[1].devices) d.backend.name],
        ['Metal', 'Vulkan', 'OpenCL', 'CoreML']);
    // Each device's line is its software path: never its name, the
    // hardware (OpenCL's own facts) or the driver.
    expect([for (final d in groups[1].devices) d.line], [
      'Metal 4',
      'Vulkan 1.4.359 · KosmicKrisp on Metal',
      'OpenCL 1.2 · Apple',
      'GPU',
    ]);
    expect([for (final d in groups[0].devices) d.line],
        ['', 'CPU', 'ONNX Runtime 1.31.0 · CPU provider']);
    expect([for (final d in groups[2].devices) d.line],
        ['Neural Engine', 'ONNX Runtime 1.31.0 · CoreML provider']);
    // OpenCL's device names its platform's index for RunConfig.
    expect(groups[1].devices[2].ref, (platformIndex: 0, deviceIndex: 0));

    // A GPU only the OS lists has no card, on the dashboard either.
    final listed = BackendCatalog.fromJson({
      ..._catalogJson,
      'processors': [
        ..._catalogJson['processors'] as List,
        {'id': 'gpu1', 'kind': 'gpu', 'package': 'pkg1'},
      ],
    });
    expect(groupDevices(listed, empty: true), hasLength(3));

    // An older library lists no hardware: one card per kind, unnamed, so
    // each row names its device.
    final old = BackendCatalog.fromJson({'backends': _catalogJson['backends']});
    final byKind = groupDevices(old);
    expect([for (final g in byKind) g.label],
        ['GPU · 4 DEVICES', 'CPU · 3 DEVICES', 'NPU · 2 DEVICES']);
    expect(byKind.every((g) => g.name == null), isTrue);
    expect(byKind[0].devices[0].line, 'Apple M1 Pro · Metal 4');
  });

  test("a card's capitals keep an abbreviation's plural", () {
    expect(capitals('CPU · 10 cores'), 'CPU · 10 CORES');
    expect(capitals('GPU · 30 SMs'), 'GPU · 30 SMs');
    expect(capitals('GPU · 16 CUs'), 'GPU · 16 CUs');
    expect(capitals('NPU · 1 core'), 'NPU · 1 CORE');
    expect(capitals('Accelerator · 2 units'), 'ACCELERATOR · 2 UNITS');
  });

  for (final size in [_desktop, _phone]) {
    final where = size == _desktop ? 'desktop' : 'phone';
    for (final theme in [ThemeMode.light, ThemeMode.dark]) {
      testWidgets('the screens lay out on a $where, ${theme.name}',
          (tester) async {
        final service = _PinnedService(RunHistoryStore(directoryOverride: _tmp),
            offer: ResumeOffer(
              id: '20261119_101500',
              startedAt: DateTime(2026, 11, 19, 10, 15),
              headline: 'XpuPeak stopped during Metal · Kernel latency.',
              canContinue: true,
              skipCrashed: true,
            ));
        await _pump(tester, service, size: size, theme: theme);

        // The dashboard: the offer, the launcher and a card per processor
        // (below the fold on a phone).
        Finder text(String s) => find.text(s, skipOffstage: false);
        expect(text('Did not finish'), findsOneWidget);
        expect(text('RUN BENCHMARK'), findsOneWidget);
        expect(text('THIS SYSTEM'), findsOneWidget);
        expect(text('6 backends · 9 devices'), findsOneWidget);
        expect(text('NPU · 16 CORES'), findsOneWidget);
        expect(tester.takeException(), isNull);

        // The custom run, from the dashboard's own button.
        await tester.tap(find.text('Custom run').last);
        await tester.pumpAndSettle();
        expect(find.text('Custom run'), findsOneWidget);
        expect(find.text('9 of 9 selected'), findsOneWidget);
        expect(tester.takeException(), isNull);
        await tester.scrollUntilVisible(find.text('TIME BUDGETS'), 300,
            scrollable: find
                .descendant(
                    of: find.byType(RunConfigScreen),
                    matching: find.byType(Scrollable))
                .first);
        await tester.pump();
        expect(find.text('Default 500 ms'), findsOneWidget);
        expect(tester.takeException(), isNull);
        await pageBack(tester);
        await tester.pumpAndSettle();

        for (final tab in ['Settings', 'About']) {
          await tester.tap(find.text(tab).last);
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull, reason: tab);
        }
        expect(find.text('v4.0.0'), findsOneWidget);
      });
    }
  }

  testWidgets('a backend chip turns all its devices off, then on',
      (tester) async {
    final service = _PinnedService(RunHistoryStore(directoryOverride: _tmp));
    await _pump(tester, service, size: _desktop);
    await tester.tap(find.text('Custom run').first);
    await tester.pumpAndSettle();

    const coreml = 'CoreML';
    bool on(int i) => service.config
        .isDeviceSelected(coreml, (platformIndex: 0, deviceIndex: i));
    await tester.tap(find.text('3/3'));
    await tester.pump();
    expect([on(0), on(1), on(2)], [false, false, false]);
    expect(find.text('0/3'), findsOneWidget);
    await tester.tap(find.text('0/3'));
    await tester.pump();
    expect([on(0), on(1), on(2)], [true, true, true]);

    // A device's row on its processor's card turns that one off alone:
    // Core ML's GPU, by its line.
    await tester.tap(find.text('GPU'));
    await tester.pump();
    expect(on(1), isFalse);
    expect(find.text('8 of 9 selected'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('the custom run starts its own selection, closing at once',
      (tester) async {
    final service = _PinnedService(RunHistoryStore(directoryOverride: _tmp));
    await _pump(tester, service, size: _phone);
    await tester.tap(find.text('Custom run'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Start custom run'));
    await tester.pump();
    // The configuration as chosen, not a preset.
    expect(service.starts, [null]);
    // Gone on the next frame: no page slides away while the run starts.
    expect(find.text('Start custom run'), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets('About lists the licenses in its own frame, Sora among them',
      (tester) async {
    // In place of the binding's own collector: only these two.
    LicenseRegistry.reset();
    LicenseRegistry.addLicense(() => Stream.fromIterable(const [
          LicenseEntryWithLineBreaks(['provider'], 'MIT License'),
          LicenseEntryWithLineBreaks(['Sora'],
              'Copyright 2019 The Sora Project Authors\n\nThis Font Software '
              'is licensed under the SIL Open Font License, Version 1.1.'),
        ]));
    final service = _PinnedService(RunHistoryStore(directoryOverride: _tmp));
    await _pump(tester, service, size: _phone);
    await tester.tap(find.text('About').last);
    await tester.pumpAndSettle();
    await tester.tap(find.text('Open-source licenses'));
    await tester.pumpAndSettle();

    expect(find.byType(LicensePage), findsNothing);
    expect(find.text('Licenses'), findsOneWidget);
    expect(find.text('XpuPeak v4.0.0 · 2 packages'), findsOneWidget);
    // By name, whatever the case.
    final names = [
      for (final w in tester.widgetList<Text>(find.byType(Text)))
        if (w.data == 'provider' || w.data == 'Sora') w.data,
    ];
    expect(names, ['provider', 'Sora']);

    await tester.tap(find.text('Sora'));
    await tester.pumpAndSettle();
    expect(find.text('1 license'), findsOneWidget);
    expect(find.textContaining('SIL Open Font License'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('the sidebar offers no run of its own: the dashboard does',
      (tester) async {
    final service = _PinnedService(RunHistoryStore(directoryOverride: _tmp));
    await _pump(tester, service, size: _desktop);
    // The dashboard's launcher alone.
    expect(find.text('Full run'), findsOneWidget);
    expect(find.text('Custom run'), findsOneWidget);
    await tester.tap(find.text('Full run'));
    await tester.pump();
    expect(service.starts, [RunPreset.full]);
    await _unmount(tester);
  });

  testWidgets('a failed device scan says why, not that nothing was found',
      (tester) async {
    for (final size in [_desktop, _phone]) {
      final service = _PinnedService(RunHistoryStore(directoryOverride: _tmp),
          failure: 'The device scan crashed (signal 11, SIGSEGV)');
      await _pump(tester, service, size: size);
      expect(find.text("Couldn't detect devices"), findsOneWidget);
      expect(
          find.text('The device scan crashed (signal 11, SIGSEGV). '
              'History still works.'),
          findsOneWidget);
      expect(find.text('No compute devices found'), findsNothing);
      expect(find.text('Full run'), findsNothing);
      expect(tester.takeException(), isNull);
      await _unmount(tester);
    }
  });

  group('the live run', () {
    for (final size in [_desktop, _phone]) {
      final where = size == _desktop ? 'desktop' : 'phone';
      testWidgets('never animates, on a $where', (tester) async {
        final service = _PinnedService(RunHistoryStore(directoryOverride: _tmp),
            live: true, doc: _liveDocument())
          ..currentBackend = 'CoreML'
          ..currentTest = 'Single-precision GEMM'
          ..completedTests = 57;
        await _pump(tester, service, size: size, theme: ThemeMode.dark);
        await tester.pump(const Duration(seconds: 3));

        // The bar says the state and the time, nothing more: the test, the
        // device and the count are the results' to show.
        expect(find.text('RUNNING · NPU'), findsOneWidget);
        expect(find.text('7m 42s'), findsOneWidget);
        expect(find.text('Benchmarking'), findsNothing);
        expect(find.text('Single-precision GEMM'), findsNothing);
        expect(find.text('Apple Neural Engine'), findsOneWidget);
        expect(find.text('57'), findsNothing);
        // The device card is the saved one: titled with its processor,
        // which the catalog names before the run is linked.
        expect(find.text('NPU · CORE ML'), findsOneWidget);
        expect(find.text('16 cores · in Apple M1 Pro'), findsOneWidget);
        expect(find.text('npu0'), findsOneWidget);

        // Nothing that animates on its own...
        for (final type in [
          CircularProgressIndicator,
          LinearProgressIndicator,
          RefreshProgressIndicator,
          AnimatedContainer,
          AnimatedOpacity,
          AnimatedSwitcher,
          AnimatedCrossFade,
          Hero,
          Tooltip,
        ]) {
          expect(find.byType(type), findsNothing, reason: '$type');
        }
        // ...and no ticker running: between the clock's ticks the screen
        // asks for no frame at all.
        expect(SchedulerBinding.instance.transientCallbackCount, 0);
        expect(tester.binding.hasScheduledFrame, isFalse);
        expect(tester.takeException(), isNull);
        await _unmount(tester);
      });
    }

    testWidgets('says each state, and Pause and Cancel reach the service',
        (tester) async {
      final service = _PinnedService(RunHistoryStore(directoryOverride: _tmp),
          live: true, doc: _liveDocument())
        ..currentBackend = 'CoreML';
      await _pump(tester, service, size: _desktop);
      expect(find.text('RUNNING · NPU'), findsOneWidget);

      await tester.tap(find.text('Pause'));
      await tester.pump();
      expect(service.pauses, [true]);
      expect(find.text('PAUSING'), findsOneWidget);

      service
        ..held = true
        ..notifyListeners();
      await tester.pump();
      expect(find.text('PAUSED'), findsOneWidget);
      await tester.tap(find.text('Resume'));
      await tester.pump();
      expect(service.pauses, [true, false]);

      service
        ..held = false
        ..coolingDown = true
        ..notifyListeners();
      await tester.pump();
      expect(find.text('COOLING DOWN'), findsOneWidget);

      await tester.tap(find.text('Cancel'));
      await tester.pump();
      expect(find.text('CANCELLING'), findsOneWidget);
      expect(find.text('Cancelling…'), findsOneWidget);
      expect(find.text('Pause'), findsNothing);
      expect(tester.takeException(), isNull);
      await _unmount(tester);
    });

    for (final verbose in [false, true]) {
      testWidgets(
          'shows diagnostics only with the setting on (verbose: $verbose)',
          (tester) async {
        SharedPreferences.setMockInitialValues({'verbose': verbose});
        final doc = _liveDocument()
          ..log.add(const LogEntry(
              level: LogLevel.warning, backend: 'CoreML', message: 'a line'));
        final service = _PinnedService(
            RunHistoryStore(directoryOverride: _tmp),
            live: true,
            doc: doc)
          ..currentBackend = 'CoreML';
        await _pump(tester, service, size: _desktop);
        expect(find.text('DIAGNOSTICS'), verbose ? findsOneWidget : findsNothing);
        expect(tester.takeException(), isNull);
        await _unmount(tester);
      });
    }

    testWidgets("a phone's round buttons pause, resume and cancel",
        (tester) async {
      final semantics = tester.ensureSemantics();
      final service = _PinnedService(RunHistoryStore(directoryOverride: _tmp),
          live: true, doc: _liveDocument())
        ..currentBackend = 'CoreML';
      await _pump(tester, service, size: _phone);
      expect(find.text('RUNNING · NPU'), findsOneWidget);
      // Glyphs, named for screen readers; no words beside them.
      expect(find.text('Pause'), findsNothing);

      await tester.tap(find.bySemanticsLabel('Pause'));
      await tester.pump();
      expect(service.pauses, [true]);

      service
        ..held = true
        ..notifyListeners();
      await tester.pump();
      expect(find.text('PAUSED'), findsOneWidget);
      await tester.tap(find.bySemanticsLabel('Resume'));
      await tester.pump();
      expect(service.pauses, [true, false]);

      await tester.tap(find.bySemanticsLabel('Cancel'));
      await tester.pump();
      expect(find.text('CANCELLING'), findsOneWidget);
      expect(find.bySemanticsLabel('Pause'), findsNothing);
      expect(tester.takeException(), isNull);
      semantics.dispose();
      await _unmount(tester);
    });
  });
}
