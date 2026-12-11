// History's Select: tick several runs, delete them together after one
// confirmation.
//
// Pure Dart + real files, no native bridge: HistoryScreen is fed a
// BenchmarkService built on stub bindings, and a temp runs directory holding
// the v4 fixtures (adopted from disk as History adopts a file it finds).
import 'dart:convert';
import 'dart:ffi' hide Size;
import 'dart:io';

import 'package:ffi/ffi.dart';
import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:provider/provider.dart';
import 'package:xpupeak/src/ffi/xpupeak_bindings.dart';
import 'package:xpupeak/src/services/benchmark_service.dart';
import 'package:xpupeak/src/services/export_service.dart';
import 'package:xpupeak/src/services/run_history_store.dart';
import 'package:xpupeak/src/theme/xpupeak_theme.dart';
import 'package:xpupeak/src/ui/history/history_screen.dart';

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
  String version() => 'test';

  @override
  String? takeString(Pointer<Utf8> ptr) => null;

  @override
  Map<String, dynamic> backendCatalog() => const {'backends': []};

  @override
  void setOnnxLibrary(String path) {}

  @override
  void setOnnxEpLibraries(List<OnnxEpLibrary> libs) {}

  @override
  void setOnnxWinml({required bool enabled, required String path}) {}

  @override
  OnnxStatus onnxStatus() => const OnnxStatus.unavailable('test');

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
  LitertStatus litertStatus() => const LitertStatus.unavailable('test');
}

const _laptopName = 'MacBook Pro (14-inch, 2021)';
const _desktopName = 'Threadripper workstation';

/// A run's row in the list (the bar names the picked runs too).
Finder _row(String name) => find.descendant(
    of: find.byKey(const ValueKey('history-list')), matching: find.text(name));

/// A pick in the bar: its run's name and day.
Finder _pick(String text) => find.byWidgetPredicate(
    (w) => w is Semantics && w.properties.label == text);

Future<void> _settle(WidgetTester tester, Finder until) async {
  for (var i = 0; i < 60 && until.evaluate().isEmpty; i++) {
    await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 30)));
    await tester.pump();
  }
  await tester.pump();
}

void main() {
  testWidgets('select runs and delete them together', (tester) async {
    tester.view.physicalSize = const Size(1280, 2000);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.reset);

    final dir = Directory.systemTemp.createTempSync('xpupeak_hist_select');
    addTearDown(() => dir.deleteSync(recursive: true));
    await tester.runAsync(() async {
      String fixture(String name) =>
          File('test/fixtures/$name.xpupeak.json').readAsStringSync();
      final laptop = fixture('soc_laptop');
      final again = jsonDecode(laptop) as Map<String, dynamic>
        ..['generated_at'] = '2026-11-02T10:00:00Z';
      await File('${dir.path}/laptop.xpupeak.json').writeAsString(laptop);
      await File('${dir.path}/again.xpupeak.json')
          .writeAsString(jsonEncode(again));
      await File('${dir.path}/desktop.xpupeak.json')
          .writeAsString(fixture('desktop_two_packages'));
    });

    final history = RunHistoryStore(directoryOverride: dir);
    final service = BenchmarkService(_StubBindings(), history);
    await tester.pumpWidget(
      MultiProvider(
        providers: [
          Provider.value(value: history),
          Provider(create: (_) => ExportService()),
          ChangeNotifierProvider.value(value: service),
        ],
        child: MaterialApp(
          theme: XpuPeakTheme.light(),
          home: const Scaffold(body: HistoryScreen()),
        ),
      ),
    );
    await _settle(tester, find.text(_desktopName));
    expect(find.text('3 runs'), findsOneWidget);

    await tester.tap(find.byKey(const ValueKey('history-select')));
    await tester.pump();
    expect(find.text('Select runs to delete'), findsOneWidget);
    // Nothing selected: Delete waits.
    await tester.tap(find.byKey(const ValueKey('select-bar-delete')));
    await tester.pump();
    expect(find.text('Delete 0 runs?'), findsNothing);

    // Tapping a row selects it instead of opening it.
    await tester.tap(_row(_desktopName));
    await tester.tap(_row(_laptopName).first);
    await tester.pump();
    expect(find.text('2 selected'), findsOneWidget);
    // Untick one, then Select all, then none.
    await tester.tap(_row(_laptopName).first);
    await tester.pump();
    expect(find.text('1 selected'), findsOneWidget);
    await tester.tap(find.byKey(const ValueKey('select-bar-all')));
    await tester.pump();
    expect(find.text('3 selected'), findsOneWidget);
    await tester.tap(find.byKey(const ValueKey('select-bar-all')));
    await tester.pump();
    expect(find.text('Select runs to delete'), findsOneWidget);

    // Two of three, cancelled at the confirmation: all kept.
    await tester.tap(_row(_desktopName));
    await tester.tap(_row(_laptopName).first);
    await tester.pump();
    await tester.tap(find.byKey(const ValueKey('select-bar-delete')));
    await tester.pump();
    expect(find.text('Delete 2 runs?'), findsOneWidget);
    await tester.tap(find.text('Cancel').last);
    await tester.pump();
    expect(File('${dir.path}/desktop.xpupeak.json').existsSync(), isTrue);

    await tester.tap(find.byKey(const ValueKey('select-bar-delete')));
    await tester.pump();
    await tester.tap(find.text('Delete').last);
    await _settle(tester, find.text('Deleted 2 runs.'));
    await tester.pump(const Duration(seconds: 1));

    final left = dir
        .listSync()
        .where((f) => f.path.endsWith('.xpupeak.json'))
        .toList();
    expect(left, hasLength(1));
    await _settle(tester, find.text('1 run'));
    expect(_row(_desktopName), findsNothing);
    expect(find.text('Select runs to delete'), findsNothing);
  });
}
