// The compare screen (lib/src/ui/compare/) over the two hand-written v4
// fixtures in test/fixtures/: the M1 Pro laptop against sf1-ub's
// Threadripper with an RTX 5060 (different hardware), and the laptop
// against itself with some readings moved (the same hardware).  What is
// checked is what the screen lays out of the model: the mode, the
// processors strip and its unpaired NPU, the by-backend tabs, swap, a
// same-hardware compare's tabs and chips, the lead beside the best value,
// three runs and four, and a renamed run titled by its name.
//
// Pure Dart: the documents are read with dart:convert, as history reads them.
import 'dart:convert';
import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:xpupeak/src/model/compare.dart';
import 'package:xpupeak/src/model/device_text.dart';
import 'package:xpupeak/src/model/headlines.dart';
import 'package:xpupeak/src/model/run_document.dart';
import 'package:xpupeak/src/model/run_summary.dart';
import 'package:xpupeak/src/theme/xpupeak_theme.dart';
import 'package:xpupeak/src/ui/common/format.dart';
import 'package:xpupeak/src/ui/common/kit.dart';
import 'package:xpupeak/src/ui/compare/compare_screen.dart';
import 'package:xpupeak/src/ui/compare/compare_words.dart';

import 'finders.dart';

Map<String, dynamic> _json(String name) =>
    jsonDecode(File('test/fixtures/$name.xpupeak.json').readAsStringSync())
        as Map<String, dynamic>;

CompareRun _run(Map<String, dynamic> json) =>
    CompareRun(RunDocument.fromJson(json));

final _catalog = HeadlineCatalog.fromJson(
    jsonDecode(File('assets/measures.json').readAsStringSync())
        as Map<String, dynamic>);

/// [json] with every reading of its first test with readings multiplied by
/// [factor]: the same machine, measured again.
Map<String, dynamic> _moved(Map<String, dynamic> json, double factor) {
  final copy = jsonDecode(jsonEncode(json)) as Map<String, dynamic>;
  copy['generated_at'] = '2026-11-13T09:30:00Z';
  for (final d in copy['devices'] as List) {
    for (final t in (d as Map)['tests'] as List) {
      final metrics = (t as Map)['metrics'] as List? ?? const [];
      if (metrics.isEmpty) continue;
      for (final m in metrics) {
        final v = (m as Map)['value'];
        if (v is num) m['value'] = v * factor;
      }
      return copy;
    }
  }
  return copy;
}

ManyCompare _many(List<Map<String, dynamic>> runs) =>
    ManyCompare.of([for (final r in runs) _run(r)], catalog: _catalog);

Future<void> _pump(WidgetTester tester, ManyCompare c,
    {Size size = const Size(1280, 5000)}) async {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.reset);
  await tester.pumpWidget(MaterialApp(
    theme: XpuPeakTheme.light(),
    home: CompareScreen(compare: c),
  ));
  await tester.pump();
}

/// Every text on screen, rich text included.
Iterable<String> _texts(WidgetTester tester) => [
      for (final w in tester.widgetList<RichText>(find.byType(RichText)))
        w.text.toPlainText(),
    ];

void main() {
  final laptop = _json('soc_laptop');
  final desktop = _json('desktop_two_packages');

  testWidgets('column labels stay visible while scrolling the table',
      (tester) async {
    await _pump(tester, _many([laptop, desktop]), size: const Size(1280, 300));
    final list = find.byKey(const ValueKey('compare-list'));
    final header = find.byKey(const ValueKey('compare-columns'));
    await tester.dragUntilVisible(header, list, const Offset(0, -160));
    await tester.pumpAndSettle();
    await tester.drag(list, const Offset(0, -320));
    await tester.pumpAndSettle();
    expect(tester.getTopLeft(header).dy, tester.getTopLeft(list).dy);
    expect(header.hitTestable(), findsOneWidget);
  });

  testWidgets('two machines: processors paired, the NPU alone, by backend',
      (tester) async {
    final c = _many([laptop, desktop]);
    expect(allSameHardware(c), isFalse);
    await _pump(tester, c);

    expect(find.text('Different hardware'), findsOneWidget);
    expect(find.text('Processors'), findsOneWidget);
    expect(find.text('Headlines'), findsOneWidget);
    // The Neural Engine has nothing to pair with on the Threadripper.
    expect(find.text('Nothing in B to pair with'), findsOneWidget);
    expect(find.text('unpaired'), findsOneWidget);
    expect(find.text('Measures'), findsOneWidget);
    // One table: what one run alone measured is in it, and one star a
    // headline of the processor on show.
    final lane = c.lanes.first;
    expect(find.textContaining(sharedText(lane.table.keys, 'measure', 2)),
        findsOneWidget);
    for (final h in lane.table.headlines) {
      expect(byTooltip('${headlineLabel(h.headline)} headline'),
          findsOneWidget);
    }

    // By backend: a tab per backend both runs have, and what one alone has.
    await tester.tap(find.text('By backend'));
    await tester.pump();
    expect(find.text('Backend by backend'), findsOneWidget);
    for (final b in c.backends) {
      expect(find.byKey(ValueKey('compare-backend:$b')), findsOneWidget);
    }
    final nameA = sideName(c.runs[0]), nameB = sideName(c.runs[1]);
    expect(
        find.text('Only on $nameA: '
            '${c.backendsOnlyBase.map(backendTitle).join(', ')}'),
        findsOneWidget);
    expect(
        find.text('Only on $nameB: '
            '${c.backendsOnlyOf(1).map(backendTitle).join(', ')}'),
        findsOneWidget);
    expect(find.text('Peaks through ${backendTitle(c.backends.first)}'),
        findsOneWidget);
    // The Threadripper's llvmpipe has no Vulkan partner on the M1 Pro.
    expect(find.textContaining('$nameB alone, through Vulkan: llvmpipe'),
        findsOneWidget);

    await tester.tap(find.byKey(const ValueKey('compare-backend:OpenCL')));
    await tester.pump();
    expect(find.text('Peaks through OpenCL'), findsOneWidget);
    expect(find.text('Peaks through Vulkan'), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets('swap turns the runs round', (tester) async {
    final c = _many([laptop, desktop]);
    await _pump(tester, c);
    final nameA = sideName(c.runs[0]), nameB = sideName(c.runs[1]);
    double x(String name) => tester.getTopLeft(find.text(name).first).dx;
    expect(x(nameA), lessThan(x(nameB)));
    expect(find.text('Nothing in B to pair with'), findsOneWidget);

    await tester.tap(byTooltip('Swap A and B'));
    await tester.pump();
    expect(x(nameB), lessThan(x(nameA)));
    // The Neural Engine is B's now.
    expect(find.text('Nothing in A to pair with'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('one machine twice: reading by reading, the best one led',
      (tester) async {
    final c = _many([laptop, _moved(laptop, 1.1)]);
    expect(allSameHardware(c), isTrue);
    await _pump(tester, c);

    expect(find.text('Same hardware'), findsOneWidget);
    expect(find.text('Reading by reading'), findsOneWidget);
    expect(find.text('Processors'), findsNothing);
    expect(find.text('By backend'), findsNothing);

    // A tab per backend, and on Core ML -- three devices, one per
    // processor -- a chip per device.
    await tester.tap(find.byKey(const ValueKey('compare-backend:CoreML')));
    await tester.pump();
    expect(find.byKey(const ValueKey('compare-device:CoreML:0')),
        findsOneWidget);
    expect(find.byKey(const ValueKey('compare-device:CoreML:2')),
        findsOneWidget);
    await tester.tap(find.byKey(const ValueKey('compare-device:CoreML:1')));
    await tester.pump();

    // The first backend's moved readings are marked, each with how far it
    // leads: 10%.
    await tester.tap(find.byKey(ValueKey('compare-backend:'
        '${c.base.document.runs.first.backend}')));
    await tester.pump();
    expect(
        find.byWidgetPredicate((w) => w is CValue && w.highlight != null),
        findsWidgets);
    expect(find.byKey(const ValueKey('compare-lead')), findsWidgets);
    expect(_texts(tester).where((t) => t == '+10%'),
        isNotEmpty);
    expect(tester.takeException(), isNull);
  });

  testWidgets('a reading one run alone took is a row, with no fold',
      (tester) async {
    final less = _moved(laptop, 1);
    final test = ((less['devices'] as List).first as Map)['tests'] as List;
    final gone = ((test.firstWhere((t) =>
            ((t as Map)['metrics'] as List? ?? const []).length > 1)
        as Map)['metrics'] as List).removeLast() as Map;
    final c = _many([laptop, less]);
    expect(allSameHardware(c), isTrue);
    await _pump(tester, c);
    final all = [
      for (final l in c.lanes)
        for (final d in l.devices) ...d.readings,
    ];
    expect(all.where((r) => !r.shared).single.readingId, gone['id']);
    expect(find.textContaining(sharedText(all, 'reading', 2)), findsOneWidget);
    expect(find.text('—'), findsOneWidget);
    expect(find.textContaining('Only in the'), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets('a phone lays out both modes without overflowing',
      (tester) async {
    for (final c in [
      _many([laptop, desktop]),
      _many([laptop, _moved(laptop, 0.9)]),
      _many([laptop, desktop, _moved(laptop, 0.9)]),
      _many([laptop, _moved(laptop, 1.1), _moved(laptop, 0.9), laptop]),
    ]) {
      await _pump(tester, c, size: const Size(390, 6000));
      expect(find.text('Compare'), findsOneWidget);
      if (!allSameHardware(c)) {
        await tester.tap(find.text('By backend'));
        await tester.pump();
      }
      expect(tester.takeException(), isNull);
    }
  });

  testWidgets('joint leaders keep the gap on the third run', (tester) async {
    await _pump(tester, _many([laptop, laptop, _moved(laptop, 0.5)]));
    expect(find.text('Best'), findsWidgets);
    expect(find.text('−50.0%'), findsWidgets);
  });

  testWidgets('three runs: a column each, Make A and Remove', (tester) async {
    final c = _many([laptop, desktop, _moved(laptop, 1.1)]);
    expect(allSameHardware(c), isFalse);
    await _pump(tester, c);
    expect(find.text('Three runs on different hardware, by processor and by '
        'backend'), findsOneWidget);
    for (final l in ['A', 'B', 'C']) {
      expect(find.byKey(ValueKey('compare-run:$l')), findsOneWidget);
      expect(find.byKey(ValueKey('compare-remove:$l')), findsOneWidget);
    }
    expect(find.byKey(const ValueKey('compare-make-base:A')), findsNothing);
    expect(byTooltip('Swap A and B'), findsNothing);
    expect(find.byKey(const ValueKey('compare-add-run')), findsOneWidget);
    expect(find.text('Measures'), findsOneWidget);
    // sf1-ub has no Neural Engine: nothing of its pairs with A's.
    await tester.tap(find.byKey(const ValueKey('compare-pair:2')));
    await tester.pump();
    expect(tester.takeException(), isNull);

    // The laptop again is A: the desktop's GPU now pairs through it.
    await tester.tap(find.byKey(const ValueKey('compare-make-base:C')));
    await tester.pump();
    final runs = tester
        .widget<CompareScreen>(find.byType(CompareScreen))
        .compare
        .runs;
    expect(runs.length, 3);
    await tester.tap(find.byKey(const ValueKey('compare-remove:B')));
    await tester.pump();
    // Two runs left: the swap is back, Remove gone.
    expect(byTooltip('Swap A and B'), findsOneWidget);
    expect(find.byKey(const ValueKey('compare-remove:A')), findsNothing);
    expect(find.byKey(const ValueKey('compare-run:C')), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets('four runs of one machine show each gap from the best',
      (tester) async {
    final c = _many(
        [laptop, _moved(laptop, 1.1), _moved(laptop, 0.9), _moved(laptop, 1.2)]);
    expect(allSameHardware(c), isTrue);
    await _pump(tester, c);
    expect(find.text('Four runs of the same hardware, reading by reading'),
        findsOneWidget);
    expect(find.byKey(const ValueKey('compare-add-run')), findsNothing);
    await tester.tap(find.byKey(ValueKey('compare-backend:'
        '${c.base.document.runs.first.backend}')));
    await tester.pump();
    // D is best at 1.2x. A, B and C are at 1.0x, 1.1x and 0.9x.
    expect(_texts(tester), containsAll(['Best', '−16.7%', '−8.3%', '−25.0%']));
    expect(tester.takeException(), isNull);
  });

  testWidgets('a renamed run is titled by its name', (tester) async {
    RunSummary summary(String id, String name, String at) => RunSummary(
          id: id,
          startedAt: DateTime.parse(at),
          durationMs: 1000,
          devices: const [],
          backends: const [],
          cancelled: false,
          fileName: '$id.xpupeak.json',
          name: name,
          systemName: 'MacBook Pro',
        );
    final again = _moved(laptop, 1.1);
    final c = ManyCompare.of([
      CompareRun(RunDocument.fromJson(laptop),
          summary: summary('a', 'Before the driver update', '2026-11-12T09:00:00Z')),
      CompareRun(RunDocument.fromJson(again),
          summary: summary('b', '', '2026-11-13T09:30:00Z')),
    ], catalog: _catalog);
    await _pump(tester, c);
    // A's card heads with its name, B's with when it ran.
    expect(find.text('Before the driver update'), findsWidgets);
    expect(find.textContaining('MacBook Pro'), findsWidgets);
    expect(find.text(dayAndTime(DateTime.parse('2026-11-13T09:30:00Z'))),
        findsOneWidget);
    // And the columns too.
    expect(sideLabels(c.runs), ['Before the driver update', '13 Nov']);
    expect(tester.takeException(), isNull);
  });
}
