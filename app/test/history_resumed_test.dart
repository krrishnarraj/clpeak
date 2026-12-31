// A run measured in parts -- continued with --resume after it stopped
// part-way -- is marked "Resumed" in History.  The mark is the document's
// `resumed` (docs/format-v4.md, Resumed runs), carried on the index row; a
// row an older build indexed has no such key, reads false, and takes it
// from its file the next time the list is read.
//
// Pure Dart + real files, no native bridge: HistoryScreen is fed a
// BenchmarkService built on stub bindings and a temp runs directory.
import 'dart:convert';
import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:xpupeak/src/model/run_document.dart';
import 'package:xpupeak/src/model/run_summary.dart';
import 'package:xpupeak/src/services/run_history_store.dart';

import 'harness.dart';

/// The laptop fixture, continued once after the app was closed part-way.
Map<String, dynamic> _resumedLaptop() => fixture('soc_laptop')
  ..['resumed'] = [
    {
      'at': '2026-11-09T14:20:00Z',
      'elapsed_s': 1009.0,
      'after': 'USER_REQUESTED',
      'from': {
        'backend': 'Metal',
        'device': 'Apple M1 Pro',
        'device_index': 0,
        'test': 'single-precision-compute',
      },
    },
  ];

/// An index row as a build before `resumed` wrote it.
Map<String, dynamic> _oldRow(String id) => {
      'id': id,
      'startedAt': DateTime(2026, 11, 9, 14, 3).toIso8601String(),
      'durationMs': 1000,
      'devices': ['Apple M1 Pro'],
      'backends': ['Metal'],
      'cancelled': false,
      'fileName': '$id.xpupeak.json',
    };

/// Write [docs] under their ids, and index [indexed] of them as an older
/// build did; the rest are left to be adopted from disk.
Future<void> _store(Directory dir, Map<String, Map<String, dynamic>> docs,
    {List<String> indexed = const []}) async {
  for (final e in docs.entries) {
    await File('${dir.path}/${e.key}.xpupeak.json')
        .writeAsString(jsonEncode(e.value));
  }
  await File('${dir.path}/index.json').writeAsString(jsonEncode({
    'runs': [for (final id in indexed) _oldRow(id)],
  }));
}

void main() {
  test('a summary of a resumed document is resumed, and keeps it in json',
      () {
    final doc = RunDocument.fromJson(_resumedLaptop());
    final summary = RunSummary.fromDocument(
      id: 'parts',
      fileName: 'parts.xpupeak.json',
      doc: doc,
      startedAt: DateTime(2026, 11, 9),
      durationMs: 1000,
      cancelled: false,
    );
    expect(summary.resumed, isTrue);
    expect(summary.toJson()['resumed'], isTrue);
    expect(RunSummary.fromJson(summary.toJson()).resumed, isTrue);
    expect(summary.withName('after undervolt').resumed, isTrue);

    final once = RunSummary.fromDocument(
      id: 'once',
      fileName: 'once.xpupeak.json',
      doc: RunDocument.fromJson(fixture('soc_laptop')),
      startedAt: DateTime(2026, 11, 9),
      durationMs: 1000,
      cancelled: false,
    );
    expect(once.resumed, isFalse);
    // Written only where it is true, as `cancelled` in the file is.
    expect(once.toJson().containsKey('resumed'), isFalse);
    // A row from before the key reads as a run done in one go.
    expect(RunSummary.fromJson(_oldRow('old')).resumed, isFalse);
  });

  test('list() takes resumed from the file for old rows and adopted ones',
      () async {
    final dir = tempRuns('xpupeak_hist_resumed');
    await _store(
      dir,
      {
        'parts': _resumedLaptop(),
        'once': fixture('soc_laptop'),
        'adopted': _resumedLaptop(),
      },
      indexed: ['parts', 'once'],
    );

    final runs = await RunHistoryStore(directoryOverride: dir).list();
    final byId = {for (final r in runs) r.id: r};
    expect(byId.keys, unorderedEquals(['parts', 'once', 'adopted']));
    expect(byId['parts']!.resumed, isTrue);
    expect(byId['once']!.resumed, isFalse);
    expect(byId['adopted']!.resumed, isTrue);

    // The index was rewritten with it, so the shell's rows say so too.
    final index = jsonDecode(File('${dir.path}/index.json').readAsStringSync())
        as Map<String, dynamic>;
    final resumed = {
      for (final r in (index['runs'] as List).cast<Map<String, dynamic>>())
        r['id']: r['resumed'] == true,
    };
    expect(resumed, {'parts': true, 'once': false, 'adopted': true});
  });

  testWidgets('History tags a resumed run "Resumed"', (tester) async {
    setWindow(tester, const Size(1280, 2000));

    final dir = tempRuns('xpupeak_hist_resumed');
    await tester.runAsync(() => _store(dir, {
          'parts': _resumedLaptop(),
          'desktop': fixture('desktop_two_packages'),
        }, indexed: ['parts']));

    await pumpHistory(tester, dir);
    await settle(tester, find.text(desktopName));

    expect(find.text('2 runs'), findsOneWidget);
    // The laptop run alone was measured in parts.
    expect(find.text('Resumed'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });
}
