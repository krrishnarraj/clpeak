// History's pick of two runs, the one way into a compare of runs: Compare runs
// turns the list into a pick, rows take an A or B badge, a third pick drops
// the oldest, the floating bar says what each pick is and what kind of
// compare the two make, and Compare opens it.
//
// Pure Dart + real files, no native bridge: HistoryScreen is fed a
// BenchmarkService built on stub bindings, and a temp runs directory holding
// the v4 fixtures (adopted from disk as History adopts a file it finds).
import 'dart:convert';
import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:xpupeak/src/ui/compare/compare_screen.dart';

import 'harness.dart';

/// A pick in the bar: its run's name and day.
Finder _pick(String text) => find.byWidgetPredicate(
    (w) => w is Semantics && w.properties.label == text);

void main() {
  testWidgets('pick two to four runs, and Compare opens them', (tester) async {
    setWindow(tester, const Size(1280, 2000));

    final dir = tempRuns('xpupeak_hist_pick');
    await tester.runAsync(() async {
      await writeThreeRuns(dir);
      await File('${dir.path}/origins.json').writeAsString(jsonEncode({
        'laptop': 'measured',
        'again': 'measured',
        'desktop': 'imported',
      }));
    });

    await pumpHistory(tester, dir);
    await settle(tester, find.text(desktopName));

    expect(find.text('November 2026'), findsOneWidget);
    expect(find.text('3 runs'), findsOneWidget);
    expect(find.text('3 saved runs · 1 imported'), findsOneWidget);
    expect(find.text('Imported'), findsWidgets);

    // The filters: the imported run alone.
    await tester.tap(find.byKey(const ValueKey('history-filter:imported')));
    await tester.pump();
    expect(find.text(laptopName), findsNothing);
    expect(find.text(desktopName), findsOneWidget);
    await tester.tap(find.byKey(const ValueKey('history-filter:all')));
    await tester.pump();

    // Into the pick: the header's button turns to Cancel, the bar waits.
    await tester.tap(find.text('Compare runs'));
    await tester.pump();
    expect(find.text('Cancel'), findsWidgets);
    expect(find.text('Choose run A'), findsOneWidget);
    expect(find.text('then run B'), findsOneWidget);
    expect(find.text('The first run you pick is A, the second B; up to 4 runs'),
        findsOneWidget);
    // Compare waits for two: nothing opens.
    await tester.tap(find.byKey(const ValueKey('pick-bar-compare')));
    await tester.pump();
    expect(find.byType(CompareScreen), findsNothing);

    // A first: the desktop, then B: the newer laptop run.
    await tester.tap(historyRow(desktopName));
    await tester.pump();
    expect(_pick('$desktopName, 9 Nov'), findsOneWidget);
    expect(find.text('Choose run B'), findsOneWidget);
    await tester.tap(historyRow(laptopName).first);
    await settle(
        tester,
        find.text('Different hardware: compared by processor, and by '
            'backend'));
    expect(_pick('$laptopName, 9 Nov'), findsOneWidget);
    expect(
        find.text('Different hardware: compared by processor, and by '
            'backend'),
        findsOneWidget);

    // A third pick is C: the laptop's earlier run, beside the other two.
    await tester.tap(historyRow(laptopName).last);
    await tester.pump();
    expect(_pick('$desktopName, 9 Nov'), findsOneWidget);
    expect(_pick('$laptopName, 2 Nov'), findsOneWidget);
    expect(find.byWidgetPredicate(
            (w) => w is Semantics && w.properties.label == 'Run C: $laptopName'),
        findsWidgets);

    // Unpicking A leaves its letter to choose again; the next pick fills it.
    await tester.tap(historyRow(desktopName));
    await tester.pump();
    expect(find.text('Choose run A'), findsOneWidget);
    await tester.tap(historyRow(desktopName));
    await tester.pump();
    expect(find.text('Choose run A'), findsNothing);

    // Unpicking C, the last, leaves A and B.
    await tester.tap(historyRow(laptopName).last);
    await settle(
        tester,
        find.text('Different hardware: compared by processor, and by '
            'backend'));

    await tester.tap(find.byKey(const ValueKey('pick-bar-compare')));
    await settle(tester, find.byType(CompareScreen));
    await tester.pumpAndSettle();
    expect(find.byType(CompareScreen), findsOneWidget);
    expect(find.text('Different hardware'), findsOneWidget);

    // Change on run A's card: back to the pick, B kept, A to choose again.
    await tester.tap(find.text('Change').first);
    await tester.pumpAndSettle();
    expect(find.byType(CompareScreen), findsNothing);
    expect(find.text('Choose run A'), findsOneWidget);
    expect(_pick('$laptopName, 9 Nov'), findsOneWidget);
    expect(_pick('$desktopName, 9 Nov'), findsNothing);
    await tester.tap(historyRow(laptopName).last);
    await settle(tester, _pick('$laptopName, 2 Nov'));

    // Add a run: back to the pick with both kept, C to choose.
    await tester.tap(find.byKey(const ValueKey('pick-bar-compare')));
    await settle(tester, find.byType(CompareScreen));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const ValueKey('compare-add-run')));
    await tester.pumpAndSettle();
    expect(find.byType(CompareScreen), findsNothing);
    expect(_pick('$laptopName, 2 Nov'), findsOneWidget);
    expect(_pick('$laptopName, 9 Nov'), findsOneWidget);
    await tester.tap(historyRow(desktopName));
    await settle(tester, _pick('$desktopName, 9 Nov'));
    await tester.tap(find.byKey(const ValueKey('pick-bar-compare')));
    await settle(tester, find.byType(CompareScreen));
    await tester.pumpAndSettle();
    expect(find.byType(CompareScreen), findsOneWidget);

    // Back to history ends the pick.
    await tester.tap(find.text('Back to history'));
    await tester.pumpAndSettle();
    expect(find.byType(CompareScreen), findsNothing);
    expect(find.text('Compare runs'), findsOneWidget);
    expect(find.text('Choose run A'), findsNothing);
    expect(tester.takeException(), isNull);
  });
}
