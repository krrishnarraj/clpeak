// History's Select: tick several runs, delete them together after one
// confirmation.
//
// Pure Dart + real files, no native bridge: HistoryScreen is fed a
// BenchmarkService built on stub bindings, and a temp runs directory holding
// the v4 fixtures (adopted from disk as History adopts a file it finds).
import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';

import 'harness.dart';

void main() {
  testWidgets('select runs and delete them together', (tester) async {
    setWindow(tester, const Size(1280, 2000));

    final dir = tempRuns('xpupeak_hist_select');
    await tester.runAsync(() => writeThreeRuns(dir));
    await pumpHistory(tester, dir);
    await settle(tester, find.text(desktopName));
    expect(find.text('3 runs'), findsOneWidget);

    await tester.tap(find.byKey(const ValueKey('history-select')));
    await tester.pump();
    expect(find.text('Select runs to delete'), findsOneWidget);
    // Nothing selected: Delete waits.
    await tester.tap(find.byKey(const ValueKey('select-bar-delete')));
    await tester.pump();
    expect(find.text('Delete 0 runs?'), findsNothing);

    // Tapping a row selects it instead of opening it.
    await tester.tap(historyRow(desktopName));
    await tester.tap(historyRow(laptopName).first);
    await tester.pump();
    expect(find.text('2 selected'), findsOneWidget);
    // Untick one, then Select all, then none.
    await tester.tap(historyRow(laptopName).first);
    await tester.pump();
    expect(find.text('1 selected'), findsOneWidget);
    await tester.tap(find.byKey(const ValueKey('select-bar-all')));
    await tester.pump();
    expect(find.text('3 selected'), findsOneWidget);
    await tester.tap(find.byKey(const ValueKey('select-bar-all')));
    await tester.pump();
    expect(find.text('Select runs to delete'), findsOneWidget);

    // Two of three, cancelled at the confirmation: all kept.
    await tester.tap(historyRow(desktopName));
    await tester.tap(historyRow(laptopName).first);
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
    await settle(tester, find.text('Deleted 2 runs.'));
    await tester.pump(const Duration(seconds: 1));

    final left = dir
        .listSync()
        .where((f) => f.path.endsWith('.xpupeak.json'))
        .toList();
    expect(left, hasLength(1));
    await settle(tester, find.text('1 run'));
    expect(historyRow(desktopName), findsNothing);
    expect(find.text('Select runs to delete'), findsNothing);
  });
}
