// What the widget tests stand on: the native library's stub, a window of a
// given size, a folder of runs, and History over it.
//
// No native bridge: a BenchmarkService built on [StubBindings] starts no run
// and finds no device but those of the catalog it is given.  The screenshots
// (integration_test/screenshots_test.dart) use the same stub.
import 'dart:convert';
import 'dart:ffi' hide Size;
import 'dart:io';

import 'package:ffi/ffi.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';
import 'package:xpupeak/src/ffi/xpupeak_bindings.dart';
import 'package:xpupeak/src/services/benchmark_service.dart';
import 'package:xpupeak/src/services/export_service.dart';
import 'package:xpupeak/src/services/run_history_store.dart';
import 'package:xpupeak/src/theme/xpupeak_theme.dart';
import 'package:xpupeak/src/ui/history/history_screen.dart';

/// The native library, answering from what it was given and doing nothing.
class StubBindings implements XpuPeakBindings {
  const StubBindings({
    this._version = 'test',
    this._catalog = const {'backends': []},
    this._workers = false,
    this._onnx = const OnnxStatus.unavailable('test'),
    this._litert = const LitertStatus.unavailable('test'),
  });

  final String _version;
  final Map<String, dynamic> _catalog;

  /// Each backend in a worker process, as on desktop.  In this process, a
  /// runtime choice waits for the next launch once one has loaded.
  final bool _workers;
  final OnnxStatus _onnx;
  final LitertStatus _litert;

  @override
  bool runsInWorkers() => _workers;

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
  String version() => _version;

  @override
  String? takeString(Pointer<Utf8> ptr) => null;

  @override
  Map<String, dynamic> backendCatalog() => _catalog;

  @override
  void setOnnxLibrary(String path) {}

  @override
  void setOnnxEpLibraries(List<OnnxEpLibrary> libs) {}

  @override
  void setOnnxWinml({required bool enabled, required String path}) {}

  @override
  OnnxStatus onnxStatus() => _onnx;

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
  LitertStatus litertStatus() => _litert;
}

/// A window of [size] physical pixels, until the test ends.
void setWindow(WidgetTester tester, Size size, {double pixelRatio = 1}) {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = pixelRatio;
  addTearDown(tester.view.reset);
}

/// An empty folder for a test's runs, deleted when it ends.
Directory tempRuns(String name) {
  final dir = Directory.systemTemp.createTempSync(name);
  addTearDown(() => dir.deleteSync(recursive: true));
  return dir;
}

/// A document of test/fixtures/.
Map<String, dynamic> fixture(String name) =>
    jsonDecode(File('test/fixtures/$name.xpupeak.json').readAsStringSync())
        as Map<String, dynamic>;

/// The names History gives the two fixtures' runs.
const laptopName = 'MacBook Pro (14-inch, 2021)';
const desktopName = 'Threadripper workstation';

/// Three runs in [dir], for History to adopt as it does a file it finds: the
/// laptop, the laptop measured again a week earlier, and the desktop.
Future<void> writeThreeRuns(Directory dir) async {
  Future<void> write(String id, Map<String, dynamic> doc) =>
      File('${dir.path}/$id.xpupeak.json').writeAsString(jsonEncode(doc));
  await write('laptop', fixture('soc_laptop'));
  await write('again',
      fixture('soc_laptop')..['generated_at'] = '2026-11-02T10:00:00Z');
  await write('desktop', fixture('desktop_two_packages'));
}

/// History over the runs in [dir], which it has not read yet ([settle]).
Future<void> pumpHistory(WidgetTester tester, Directory dir,
    {ThemeData? theme}) async {
  final history = RunHistoryStore(directoryOverride: dir);
  await tester.pumpWidget(
    MultiProvider(
      providers: [
        Provider.value(value: history),
        Provider(create: (_) => ExportService()),
        ChangeNotifierProvider.value(
            value: BenchmarkService(const StubBindings(), history)),
      ],
      child: MaterialApp(
        theme: theme ?? XpuPeakTheme.light(),
        home: const Scaffold(body: HistoryScreen()),
      ),
    ),
  );
}

/// A run's row in History's list (the bar names the picked runs too).
Finder historyRow(String name) => find.descendant(
    of: find.byKey(const ValueKey('history-list')), matching: find.text(name));

/// Lets the files a screen reads load, until [until] is on it.
Future<void> settle(WidgetTester tester, Finder until) async {
  for (var i = 0; i < 60 && until.evaluate().isEmpty; i++) {
    await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 30)));
    await tester.pump();
  }
  await tester.pump();
}
