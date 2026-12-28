// One run's backends against each other (compare_backends.dart): the button
// on a finished run and History's row menu lead there, one device shows at a
// time, up to four backends are picked, and it lays out on a phone.
//
// Pure Dart over the hand-written v4 fixtures, no native bridge.
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';
import 'package:xpupeak/src/model/compare.dart';
import 'package:xpupeak/src/model/headlines.dart';
import 'package:xpupeak/src/model/run_document.dart';
import 'package:xpupeak/src/model/run_summary.dart';
import 'package:xpupeak/src/services/run_history_store.dart';
import 'package:xpupeak/src/theme/xpupeak_theme.dart';
import 'package:xpupeak/src/ui/compare/compare_screen.dart';
import 'package:xpupeak/src/ui/compare/compare_words.dart';
import 'package:xpupeak/src/ui/results/results_screen.dart';

import 'finders.dart';

Map<String, dynamic> _json(String name) =>
    jsonDecode(File('test/fixtures/$name.xpupeak.json').readAsStringSync())
        as Map<String, dynamic>;

final _catalog = HeadlineCatalog.fromJson(
    jsonDecode(File('assets/measures.json').readAsStringSync())
        as Map<String, dynamic>);

/// [json] with only the devices of [backends].
Map<String, dynamic> _only(Map<String, dynamic> json, Set<String> backends) =>
    json
      ..['devices'] = [
        for (final d in json['devices'] as List)
          if (backends.contains((d as Map)['backend'])) d,
      ];

RunSummary _summary(RunDocument doc) => RunSummary.fromDocument(
      id: 'run',
      fileName: 'run.xpupeak.json',
      doc: doc,
      startedAt: DateTime(2026, 12, 22, 9, 30),
      durationMs: 1000,
      cancelled: false,
    );

void _size(WidgetTester tester, Size size) {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.reset);
}

Future<void> _pump(WidgetTester tester, Map<String, dynamic> json,
    {Size size = const Size(1280, 5000), bool dark = false}) async {
  _size(tester, size);
  await tester.pumpWidget(MaterialApp(
    theme: dark ? XpuPeakTheme.dark() : XpuPeakTheme.light(),
    home: BackendCompareScreen(
        run: CompareRun(RunDocument.fromJson(json)), catalog: _catalog),
  ));
  await tester.pump();
}

/// Lets what was tapped read its files, then the page it opens settle.
Future<void> _settle(WidgetTester tester) async {
  for (var i = 0; i < 20; i++) {
    await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)));
    await tester.pump();
  }
  await tester.pumpAndSettle();
}

Finder _pick(String label) => find.ancestor(
    of: find.text(label),
    matching: find.byWidgetPredicate((w) =>
        w.key is ValueKey<String> &&
        (w.key as ValueKey<String>).value.startsWith('compare-pick:')));

void main() {
  // Read once and kept: started inside a test's fake clock, it would never
  // finish for the next.
  setUpAll(() async {
    TestWidgetsFlutterBinding.ensureInitialized();
    await HeadlineCatalog.bundled();
  });

  testWidgets('column labels stay visible while scrolling the table',
      (tester) async {
    await _pump(tester, _only(_json('desktop_two_packages'), {'CUDA', 'Vulkan'}),
        size: const Size(390, 300));
    final list = find.byKey(const ValueKey('compare-list'));
    final header = find.byKey(const ValueKey('compare-columns'));
    await tester.dragUntilVisible(header, list, const Offset(0, -160));
    await tester.pumpAndSettle();
    await tester.drag(list, const Offset(0, -320));
    await tester.pumpAndSettle();
    expect(tester.getTopLeft(header).dy, tester.getTopLeft(list).dy);
    expect(header.hitTestable(), findsOneWidget);
  });

  testWidgets('two tied backends keep the gap to the third visible',
      (tester) async {
    final json = _only(_json('desktop_two_packages'), {'CUDA', 'Vulkan', 'OpenCL'});
    for (final d in json['devices'] as List) {
      if (d['processor'] != 'gpu0') continue;
      final test = d['tests'].first;
      test['metrics'].last['value'] = switch (d['backend']) {
        'CUDA' => 20e12,
        'Vulkan' => 19.99e12,
        _ => 10e12,
      };
    }
    await _pump(tester, json);
    await tester.tap(find.byKey(const ValueKey('compare-device:gpu0')));
    await tester.pump();
    expect(find.text('Best'), findsWidgets);
    expect(find.text('−50.0%'), findsWidgets);

    await tester.tap(_pick('Vulkan'));
    await tester.pump();
    expect(find.text('Best'), findsNothing);
    expect(find.text('+100%'), findsWidgets);
  });

  testWidgets('one device at a time, its backends picked up to four',
      (tester) async {
    await _pump(tester, _json('desktop_two_packages'));
    // The CPU first, as the run lists it: its backends, not the GPU's.
    expect(_pick('CPU'), findsOneWidget);
    expect(_pick('CUDA'), findsNothing);

    await tester.tap(find.byKey(const ValueKey('compare-device:gpu0')));
    await tester.pump();
    for (final b in ['CUDA', 'Vulkan', 'OpenCL', 'LiteRT', 'ONNX Runtime']) {
      expect(_pick(b), findsOneWidget);
    }
    expect(_pick('CPU'), findsNothing);
    expect(find.text('Measures'), findsOneWidget);
    expect(find.text('MEASURE'), findsNothing);
    // One star a headline, on its best value: CUDA's, though CUDA alone has
    // that measure.
    for (final h in ['Floating point', 'Integer', 'Memory bandwidth']) {
      expect(byTooltip('$h headline'), findsOneWidget);
    }
    expect(find.textContaining('Only through'), findsNothing);
    expect(find.byKey(const ValueKey('compare-lead')), findsWidgets);
    // The fifth says what it shares with the four picked.
    expect(find.descendant(of: _pick('ONNX Runtime'),
        matching: find.textContaining('shared')), findsOneWidget);

    // No room for it: a word why, and nothing changes.
    await tester.tap(_pick('ONNX Runtime'));
    await tester.pump();
    expect(find.text('Up to 4 backends. Unpick one to pick another.'),
        findsOneWidget);
    expect(find.descendant(of: _pick('ONNX Runtime'),
        matching: find.textContaining('shared')), findsOneWidget);

    // Down to two, then one: nothing to set side by side.
    await tester.tap(_pick('OpenCL'));
    await tester.pump();
    await tester.tap(_pick('LiteRT'));
    await tester.pump();
    expect(find.textContaining(' by both · '), findsOneWidget);
    await tester.tap(_pick('Vulkan'));
    await tester.pump();
    expect(find.text('Pick two or more backends.'), findsOneWidget);
    expect(find.text('Headlines'), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets('a row opens on where each value came from', (tester) async {
    await _pump(tester, _json('desktop_two_packages'));
    await tester.tap(find.byKey(const ValueKey('compare-device:gpu0')));
    await tester.pump();
    expect(find.textContaining('CUDA · NVIDIA GeForce RTX 5060 · '),
        findsNothing);
    await tester.tap(find.text('Single-precision compute'));
    await tester.pump();
    expect(find.textContaining('CUDA · NVIDIA GeForce RTX 5060 · '),
        findsOneWidget);
  });

  for (final width in [390.0, 320.0]) {
    testWidgets('lays out on a ${width.round()} px phone, light and dark',
        (tester) async {
      for (final name in ['soc_laptop', 'desktop_two_packages']) {
        for (final dark in [false, true]) {
          await tester.pumpWidget(const SizedBox());
          await _pump(tester, _json(name), size: Size(width, 6000), dark: dark);
          expect(tester.takeException(), isNull);
          await tester.tap(find.byKey(const ValueKey('compare-device:gpu0')),
              warnIfMissed: false);
          await tester.pump();
          expect(tester.takeException(), isNull);
        }
      }
    });

    testWidgets('the results header holds both buttons at ${width.round()} px',
        (tester) async {
      _size(tester, Size(width, 900));
      final doc = RunDocument.fromJson(_json('soc_laptop'));
      await tester.pumpWidget(MaterialApp(
        theme: XpuPeakTheme.light(),
        home: MediaQuery.withClampedTextScaling(
          minScaleFactor: 1.4,
          child: SavedResultsScreen(document: doc, summary: _summary(doc)),
        ),
      ));
      await tester.pump();
      expect(tester.takeException(), isNull);
      expect(find.text('Compare backends'), findsOneWidget);
      expect(find.text('Share'), findsOneWidget);
    });
  }

  testWidgets('a finished run offers it, and Back returns', (tester) async {
    _size(tester, const Size(1280, 1600));
    final doc = RunDocument.fromJson(_json('desktop_two_packages'));
    await tester.pumpWidget(MaterialApp(
      theme: XpuPeakTheme.light(),
      home: SavedResultsScreen(document: doc, summary: _summary(doc)),
    ));
    await tester.pump();
    await tester.tap(find.text('Compare backends'));
    await _settle(tester);
    expect(find.byType(BackendCompareScreen), findsOneWidget);
    await tester.pageBackByNavigator();
    expect(find.byType(BackendCompareScreen), findsNothing);
  });

  testWidgets('one backend to a device: no button', (tester) async {
    _size(tester, const Size(1280, 1600));
    final doc = RunDocument.fromJson(
        _only(_json('desktop_two_packages'), const {'CUDA'}));
    await tester.pumpWidget(MaterialApp(
      theme: XpuPeakTheme.light(),
      home: SavedResultsScreen(document: doc, summary: _summary(doc)),
    ));
    await tester.pump();
    expect(find.text('Compare backends'), findsNothing);
  });

  testWidgets('from History: opens it, or says there is nothing to compare',
      (tester) async {
    _size(tester, const Size(1280, 1600));
    final dir = Directory.systemTemp.createTempSync('xpupeak_backends');
    addTearDown(() => dir.deleteSync(recursive: true));
    final history = RunHistoryStore(directoryOverride: dir);

    Future<void> open(Map<String, dynamic> json) async {
      File('${dir.path}/run.xpupeak.json').writeAsStringSync(jsonEncode(json));
      final summary = _summary(RunDocument.fromJson(json));
      await tester.pumpWidget(Provider.value(
        value: history,
        child: MaterialApp(
          key: UniqueKey(),
          theme: XpuPeakTheme.light(),
          home: Scaffold(
            body: Builder(
              builder: (context) => TextButton(
                onPressed: () => compareBackendsOf(context, summary),
                child: const Text('go'),
              ),
            ),
          ),
        ),
      ));
      await tester.tap(find.text('go'));
      await _settle(tester);
    }

    // CUDA sees the GPU and CPU the CPU: two backends, no device in common.
    await open(_only(_json('desktop_two_packages'), const {'CUDA', 'CPU'}));
    expect(find.textContaining('Nothing to compare'), findsOneWidget);
    expect(find.byType(BackendCompareScreen), findsNothing);

    await open(_json('desktop_two_packages'));
    await tester.pumpAndSettle();
    expect(find.byType(BackendCompareScreen), findsOneWidget);
  });

  test('a lead reads as a percentage, and from ten times as a factor', () {
    expect(leadText(1.032), '+3.2%');
    expect(leadText(1.46), '+46%');
    expect(leadText(9.9), '+890%');
    expect(leadText(10), '10×');
    expect(leadText(455.5), '456×');
  });
}

extension on WidgetTester {
  Future<void> pageBackByNavigator() async {
    state<NavigatorState>(find.byType(Navigator)).pop();
    await pumpAndSettle();
  }
}
