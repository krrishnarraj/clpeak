/// Bringing saved runs into a compare (lib/src/model/compare.dart).  Every
/// run a compare reads is one History holds: one this app ran, or a file
/// from another machine that Import copied in (`importContent`, which
/// refuses what is not a format 4 result), so a run from anywhere is read
/// the one way History reads its own.
library;

import '../model/compare.dart';
import '../model/headlines.dart';
import '../model/run_summary.dart';
import 'run_history_store.dart';

extension CompareLoading on RunHistoryStore {
  /// [summary]'s run as one side of a compare; null where its file can no
  /// longer be read as this build's format.
  Future<CompareRun?> loadForCompare(RunSummary summary) async {
    final doc = await load(summary);
    return doc == null ? null : CompareRun(doc, summary: summary);
  }

  /// [runs], the first the base, each other one paired with it as
  /// `pairProcessors` pairs them -- one run twice, where two are one row;
  /// null where any cannot be read.
  Future<ManyCompare?> compareRuns(List<RunSummary> runs,
      {required HeadlineCatalog catalog}) async {
    final loaded = <String, CompareRun>{};
    final out = <CompareRun>[];
    for (final s in runs) {
      final run = loaded[s.id] ?? await loadForCompare(s);
      if (run == null) return null;
      loaded[s.id] = run;
      out.add(run);
    }
    return ManyCompare.of(out, catalog: catalog);
  }
}
