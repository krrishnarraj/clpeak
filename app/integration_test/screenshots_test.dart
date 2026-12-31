// Renders the README / docs screenshots from saved runs.
//
// Run by tools/screenshots.sh, never by the test suite: an integration test
// runs on the desktop engine, which draws text in the bundled Sora, where
// flutter_tester would use its test font.  Each shot is the real app shell
// (XpuPeakShell and the screens under it) fed saved run documents from
// results/, over stub native bindings, so no native library is needed.  The
// dashboard's devices are the M1 Pro run's own, so updating results/ is all
// the shots need.  Nothing is captured from the screen: each shot is its
// widget tree rendered to an image.
//
//   XPUPEAK_SHOTS_OUT      where the raw PNGs go (required)
//   XPUPEAK_SHOTS_REPO     the repository root (required)
//   XPUPEAK_SHOTS_VERSION  the version label on the shots (default: 4.0.0)
import 'dart:convert';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:xpupeak/src/ffi/xpupeak_bindings.dart';
import 'package:xpupeak/src/model/catalog.dart';
import 'package:xpupeak/src/model/compare.dart';
import 'package:xpupeak/src/model/headlines.dart';
import 'package:xpupeak/src/model/run_config.dart';
import 'package:xpupeak/src/model/run_document.dart';
import 'package:xpupeak/src/model/run_summary.dart';
import 'package:xpupeak/src/services/benchmark_service.dart';
import 'package:xpupeak/src/services/export_service.dart';
import 'package:xpupeak/src/services/run_history_store.dart';
import 'package:xpupeak/src/services/settings_service.dart';
import 'package:xpupeak/src/theme/xpupeak_theme.dart';
import 'package:xpupeak/src/ui/app.dart';
import 'package:xpupeak/src/ui/compare/compare_screen.dart';
import 'package:xpupeak/src/ui/run_config/run_config_screen.dart';
import 'package:material_ui/material_ui.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:provider/provider.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../test/harness.dart';

final _env = Platform.environment;
final _outDir = _env['XPUPEAK_SHOTS_OUT'] ?? '';
final _repo = _env['XPUPEAK_SHOTS_REPO'] ?? '';
final _version = _env['XPUPEAK_SHOTS_VERSION'] ?? '4.0.0';

/// The desktop app's default window (app/AGENTS.md), captured at 2x.
const _desktop = Size(1280, 860);
const _pixelRatio = 2.0;

/// The service in a fixed state: a loaded catalog, and either idle (the
/// dashboard) or a finished run showing [run].  Only the getters the screens
/// read are pinned; nothing here can start a run.
class _ShotService extends BenchmarkService {
  _ShotService(super.bindings, super.history,
      {required BackendCatalog catalog, this.run})
      : _shotCatalog = catalog,
        _shotConfig = RunConfig.allDevices(catalog);

  final BackendCatalog _shotCatalog;
  final RunConfig _shotConfig;
  final ({RunDocument document, RunSummary summary})? run;

  @override
  BackendCatalog get catalog => _shotCatalog;
  @override
  RunConfig get config => _shotConfig;
  @override
  bool get catalogReady => true;
  @override
  bool get isLoadingCatalog => false;
  @override
  BenchmarkState get state =>
      run == null ? BenchmarkState.idle : BenchmarkState.finished;
  @override
  RunDocument get document => run?.document ?? RunDocument();
  @override
  RunSummary? get lastSummary => run?.summary;
}

Map<String, dynamic> _readJson(String path) =>
    jsonDecode(File('$_repo/$path').readAsStringSync()) as Map<String, dynamic>;

/// The device catalog of the machine that made the run in [json], as its
/// dashboard lists it: the run's devices by backend, over its hardware.
Map<String, dynamic> _catalogOf(Map<String, dynamic> json) {
  final byBackend = <String, List<Object?>>{};
  for (final d in json['devices'] as List) {
    byBackend.putIfAbsent((d as Map)['backend'] as String, () => []).add(d);
  }
  return {
    'backends': [
      for (final MapEntry(key: name, value: devices) in byBackend.entries)
        {
          'name': name,
          'flag': name.toLowerCase(),
          'available': true,
          'devices': devices,
        },
    ],
    'system': json['system'],
    'packages': json['packages'],
    'processors': json['processors'],
  };
}

/// A saved run as the app holds it once it finishes.  The runs in results/
/// come from builds between releases, so the document's generator is
/// relabelled to the release the screenshots ship with.
({RunDocument document, RunSummary summary}) _run(String path) {
  final json = _readJson(path)
    ..['generator'] = GeneratorInfo(name: 'XpuPeak', version: _version).toJson();
  final doc = RunDocument.fromJson(json);
  final at = json['generated_at'] as String; // 2026-12-16T11:31:04Z
  final id = at.substring(0, 19).replaceAll(RegExp('[-:]'), '').replaceAll('T', '_');
  final summary = RunSummary.fromDocument(
    id: id,
    fileName: '$id.xpupeak.json',
    doc: doc,
    startedAt: DateTime.parse(at),
    durationMs: (((json['duration_s'] as num?) ?? 0) * 1000).round(),
    cancelled: false,
  );
  return (document: doc, summary: summary);
}

/// The title the run gives the test [id], which may be reworded where the id
/// is not.
String _titleOf(RunDocument doc, String id) => doc.runs
    .expand((r) => r.tests)
    .firstWhere((t) => t.id == id)
    .title;

/// One screen, in one theme, written to `<out>/<name>-<theme>.png`.
Future<void> _shoot(
  WidgetTester tester, {
  required String name,
  required ThemeMode theme,
  required BenchmarkService service,
  required SettingsService settings,
  required RunHistoryStore history,
  Widget? home,
  Future<void> Function(WidgetTester tester)? arrange,
}) async {
  final boundary = GlobalKey();
  await tester.pumpWidget(RepaintBoundary(
    key: boundary,
    child: MultiProvider(
      providers: [
        Provider.value(value: history),
        Provider(create: (_) => ExportService()),
        ChangeNotifierProvider.value(value: settings),
        ChangeNotifierProvider<BenchmarkService>.value(value: service),
      ],
      // XpuPeakApp, with the theme pinned instead of read from settings.
      child: MaterialApp(
        title: 'XpuPeak',
        debugShowCheckedModeBanner: false,
        theme: XpuPeakTheme.light(),
        darkTheme: XpuPeakTheme.dark(),
        themeMode: theme,
        home: home ?? const XpuPeakShell(),
      ),
    ),
  ));
  await tester.pumpAndSettle();
  if (arrange != null) {
    await arrange(tester);
    await tester.pumpAndSettle();
  }

  final render =
      boundary.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  final image = await render.toImage(pixelRatio: _pixelRatio);
  final data = await image.toByteData(format: ui.ImageByteFormat.png);
  image.dispose();
  File('$_outDir/$name-${theme.name}.png')
      .writeAsBytesSync(data!.buffer.asUint8List());
  // Unmount before the next shot so no state carries over.
  await tester.pumpWidget(const SizedBox.shrink());
}

/// Open a backend's tab in the results view, and one of its devices by its
/// chip where the backend reached several.
Future<void> _selectDevice(WidgetTester tester, String backend,
    [String? device]) async {
  await tester.tap(find.byKey(ValueKey('results-tab:$backend')));
  await tester.pumpAndSettle();
  if (device != null) {
    // The chip row comes before the device's header, which may name it too.
    await tester.tap(find.text(device).first);
    await tester.pumpAndSettle();
  }
}

/// Scroll the screen's list until the first text containing [text] sits
/// [alignment] of the way down the viewport.  Names carry their info glyph
/// inline (see app/AGENTS.md), hence textContaining.
Future<void> _scrollTo(WidgetTester tester, String text,
    {double alignment = 0.12}) async {
  // Not .first until it exists: the list builds its rows lazily.
  final target = find.textContaining(text, findRichText: true);
  // The ListView's own: in the app shell the side rail scrolls too, and comes
  // first.
  final list = find
      .descendant(of: find.byType(ListView), matching: find.byType(Scrollable))
      .first;
  await tester.scrollUntilVisible(target, 300, scrollable: list);
  await tester.pumpAndSettle();
  await Scrollable.ensureVisible(tester.element(target.first),
      alignment: alignment);
  await tester.pumpAndSettle();
}

void main() {
  final binding = IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('screenshots', (tester) async {
    if (_outDir.isEmpty || _repo.isEmpty) {
      fail('set XPUPEAK_SHOTS_OUT and XPUPEAK_SHOTS_REPO '
          '(tools/screenshots.sh does)');
    }
    Directory(_outDir).createSync(recursive: true);
    await binding.setSurfaceSize(_desktop);
    addTearDown(() => binding.setSurfaceSize(null));

    SharedPreferences.setMockInitialValues({});
    final settings = await SettingsService.load();
    final tmp = Directory.systemTemp.createTempSync('xpupeak_shots');
    addTearDown(() => tmp.deleteSync(recursive: true));
    final history = RunHistoryStore(directoryOverride: tmp);

    final catalogJson = _catalogOf(_readJson('results/Apple/M1_Pro.json'));
    final catalog = BackendCatalog.fromJson(catalogJson);
    final bindings = StubBindings(
        version: _version,
        catalog: catalogJson,
        // The desktop app's: each backend in a worker process.
        workers: true,
        onnx: const OnnxStatus.unavailable('screenshot'),
        litert: const LitertStatus.unavailable('screenshot'));

    final m1 = _run('results/Apple/M1_Pro.json');
    final rtx = _run('results/Nvidia/GeForce_RTX_5060.json');
    final tr = _run('results/AMD/Ryzen_Threadripper_PRO_3955WX_16_Cores.json');

    // Read before the first shot: a screen that waits for it settles empty.
    final headlines = await HeadlineCatalog.bundled();
    CompareRun side(({RunDocument document, RunSummary summary}) run) =>
        CompareRun(run.document, summary: run.summary);

    BenchmarkService svc(
            [({RunDocument document, RunSummary summary})? run]) =>
        _ShotService(bindings, history, catalog: catalog, run: run);

    for (final theme in [ThemeMode.dark, ThemeMode.light]) {
      // The dashboard: every device the machine exposes, by processor.
      await _shoot(tester,
          name: 'dashboard',
          theme: theme,
          service: svc(),
          settings: settings,
          history: history);

      // Custom run: devices, categories, time budgets.
      await _shoot(tester,
          name: 'custom-run',
          theme: theme,
          service: svc(),
          settings: settings,
          history: history,
          home: const RunConfigScreen(), arrange: (tester) async {
        await _scrollTo(tester, 'TEST CATEGORIES', alignment: 0.26);
      });

      // A finished run's Summary, the tab it opens on: each processor's peaks.
      await _shoot(tester,
          name: 'summary',
          theme: theme,
          service: svc(m1),
          settings: settings,
          history: history);

      // An NPU: the Neural Engine through Core ML.
      await _shoot(tester,
          name: 'results-npu',
          theme: theme,
          service: svc(m1),
          settings: settings,
          history: history, arrange: (tester) async {
        await _selectDevice(tester, 'CoreML', 'Apple Neural Engine');
      });

      // A GPU: matrix cores on CUDA, one reading per data type.
      await _shoot(tester,
          name: 'results-gpu',
          theme: theme,
          service: svc(rtx),
          settings: settings,
          history: history, arrange: (tester) async {
        await _selectDevice(tester, 'CUDA');
        await _scrollTo(tester, _titleOf(rtx.document, 'matrix-compute'));
      });

      // A CPU: ISA, core and cache topology, then the per-thread rates.
      await _shoot(tester,
          name: 'results-cpu',
          theme: theme,
          service: svc(tr),
          settings: settings,
          history: history, arrange: (tester) async {
        await _selectDevice(tester, 'CPU');
      });

      // Two machines: their processors paired, and each pair's peaks.
      await _shoot(tester,
          name: 'compare',
          theme: theme,
          service: svc(),
          settings: settings,
          history: history,
          home: CompareScreen(
              compare: ManyCompare.of([side(m1), side(rtx)],
                  catalog: headlines)), arrange: (tester) async {
        // The heading alone, built already: the banner over it has the word too.
        await Scrollable.ensureVisible(tester.element(find.text('Processors')),
            alignment: 0.02);
      });

      // One GPU through each of its backends.
      await _shoot(tester,
          name: 'compare-backends',
          theme: theme,
          service: svc(),
          settings: settings,
          history: history,
          home: BackendCompareScreen(run: side(rtx), catalog: headlines));
    }
  });
}
