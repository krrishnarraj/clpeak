part of 'compare.dart';

// ── More than two runs ─────────────────────────────────────────────────────
//
// The app's compare of up to [maxCompareRuns] runs: the first, the base, set
// against each of the others by the two-run rules ([RunCompare]), and their
// answers laid side by side.  It adds no rule -- `--compare` and
// docs/format-v4.md know two runs only -- but one way to read several
// verdicts at once ([Standing]): the best of a row's values, and by what
// factor it leads the next best, each judged as two runs' values would be.
//
// Every other run's processors pair with the base's, so a processor the
// base does not have pairs with nothing, even where two other runs both
// have it: it is listed with that run's unpaired.

/// The most runs a compare sets side by side: four colours a person still
/// tells apart, and a label column plus four value columns on a window.
const maxCompareRuns = 4;

/// Two or more runs' values of one measure (a null where a run has none):
/// which is best, and by how much it leads the next.
///
/// Over two values it is [Verdict]'s answer: the better side, and the
/// factor, with "the same" and "method changed" as there.  Over more, the
/// best and the next best are the two judged; and where any two of the
/// values are readings of one backend's test at two revisions, the method
/// changed and nothing is ranked.
class Standing {
  const Standing._(
      {this.winner, this.lead, this.methodChanged = false, this.count = 0});

  factory Standing.of(List<CompareValue?> values) {
    final present = [
      for (final (i, v) in values.indexed)
        if (v != null) (i, v),
    ];
    if (present.length < 2) return Standing._(count: present.length);
    for (var i = 0; i < present.length; i++) {
      for (var j = i + 1; j < present.length; j++) {
        if (_methodChanged(present[i].$2, present[j].$2)) {
          return Standing._(methodChanged: true, count: present.length);
        }
      }
    }
    // Two values of one measure disagree on direction only where a file
    // contradicts itself; then the first in the tie order says, as
    // [_judge] has it.
    final direction =
        ([for (final (_, v) in present) v]..sort(_valueOrder)).first.direction;
    final higher = direction != Direction.lowerIsBetter;
    final ranked = [...present]..sort((x, y) {
        final c = higher
            ? y.$2.value.compareTo(x.$2.value)
            : x.$2.value.compareTo(y.$2.value);
        return c != 0 ? c : x.$1.compareTo(y.$1);
      });
    final best = ranked[0], next = ranked[1];
    final v = Verdict.of(best.$2.value, next.$2.value, direction);
    if (v.readsSame) return Standing._(count: present.length);
    return Standing._(winner: best.$1, lead: v.factor, count: present.length);
  }

  /// The run whose value is best, by its place in the compare; null where
  /// fewer than two have one, where the best two read the same, and where
  /// the method changed.
  final int? winner;

  /// How many times better [winner]'s value is than the next best's: above
  /// 1.  Null with no winner, and where a value is not above zero.
  final double? lead;

  /// Readings of one backend's test at two revisions are among the values:
  /// measured two ways, so not ranked.
  final bool methodChanged;

  /// How many runs have a value.
  final int count;
}

/// A key's label across runs: that of the first, in the tie order, of
/// [values] -- as [KeyCompare.label] has it for two.
List<String> _labelOf(Iterable<CompareValue> values) =>
    ([...values]..sort(_valueOrder)).first.label;

/// One measure key, each run's best of it (null where a run's processor
/// has none) and how they stand.
class ManyKey {
  ManyKey._(this.key, this.rows, this.category)
      : standing = Standing.of([for (final r in rows) r?.best]);

  final MeasureKey key;

  /// Each run's row, in the compare's order.
  final List<MeasureRow?> rows;
  final BenchCategory category;
  final Standing standing;

  CompareValue? value(int run) => rows[run]?.best;

  List<String> get label => _labelOf([
        for (final r in rows)
          if (r != null) r.best,
      ]);
}

/// [rows], each key's row in every column (null where a column has none), by
/// category, then [measureKeyOrder].
List<ManyKey> _keyRows(Iterable<List<MeasureRow?>> rows) {
  final out = <ManyKey>[];
  for (final slot in rows) {
    final present = [for (final r in slot) ?r];
    final key = present.first.key;
    out.add(ManyKey._(
        key, slot, _categoryOf(key, [for (final r in present) r.best])));
  }
  return out..sort((x, y) => _rowOrder(x.category, x.key, y.category, y.key));
}

/// [rows], already in category order, grouped by category.
List<CategoryRows<ManyKey>> keysByCategory(List<ManyKey> rows) =>
    _grouped(rows, (r) => r.category);

/// The keys of [n] runs' processors, from the base's pair with each other
/// run's ([perPair], one per other run, null where it has no partner): the
/// keys two or more runs have, and those of one run alone, per run, each by
/// category, then [measureKeyOrder].
({List<ManyKey> shared, List<List<MeasureRow>> only}) _mergeKeys(
    int n,
    List<
            ({
              List<KeyCompare> both,
              List<MeasureRow> onlyA,
              List<MeasureRow> onlyB
            })?>
        perPair) {
  final rows = <String, List<MeasureRow?>>{};
  void put(int run, MeasureRow r) {
    final slot = rows.putIfAbsent(r.key.id, () => List.filled(n, null));
    slot[run] ??= r;
  }

  for (final (k, p) in perPair.indexed) {
    if (p == null) continue;
    for (final r in p.both) {
      put(0, r.a);
      put(k + 1, r.b);
    }
    for (final r in p.onlyA) {
      put(0, r);
    }
    for (final r in p.onlyB) {
      put(k + 1, r);
    }
  }
  return _splitKeys(n, rows);
}

/// [rows], each key's row in every one of [n] columns (null where a column
/// has none), as the keys two or more have, and those of one alone, per
/// column, each by category, then [measureKeyOrder].
({List<ManyKey> shared, List<List<MeasureRow>> only}) _splitKeys(
    int n, Map<String, List<MeasureRow?>> rows) {
  final shared = <List<MeasureRow?>>[];
  final only = [for (var i = 0; i < n; i++) <MeasureRow>[]];
  for (final slot in rows.values) {
    final present = [for (final r in slot) ?r];
    if (present.length == 1) {
      only[slot.indexOf(present.single)].add(present.single);
      continue;
    }
    shared.add(slot);
  }
  for (final list in only) {
    list.sort((x, y) => _rowOrder(x.category, x.key, y.category, y.key));
  }
  return (shared: _keyRows(shared), only: only);
}

/// A headline on [n] runs' processors: each run's value (null where it has
/// none), each backend's best of it, and how the values stand.
class ManyHeadline {
  ManyHeadline._(this.headline, this.values, this.backends)
      : standing = Standing.of(values);

  final Headline headline;
  final List<CompareValue?> values;

  /// Each run's backends' bests, best first.
  final List<List<CompareValue>> backends;
  final Standing standing;

  /// Every value there is is a reading of one measure key: what tells two
  /// runs of one machine's headlines like for like.
  bool get oneKey {
    final ids = {for (final v in values) if (v != null) v.key?.id};
    return ids.length == 1 && ids.single != null;
  }
}

/// [catalog]'s headlines, merged from the base's pair with each other run.
List<ManyHeadline> _mergeHeadlines(
    int n, HeadlineCatalog catalog, List<List<HeadlineCompare>?> perPair) {
  final out = <ManyHeadline>[];
  for (final h in catalog.headlines) {
    final values = List<CompareValue?>.filled(n, null);
    final backends = [for (var i = 0; i < n; i++) <CompareValue>[]];
    var any = false;
    for (final (k, list) in perPair.indexed) {
      if (list == null) continue;
      for (final x in list) {
        if (!identical(x.headline, h)) continue;
        any = true;
        if (values[0] == null && x.a != null) {
          values[0] = x.a;
          backends[0] = x.aBackends;
        }
        values[k + 1] = x.b;
        backends[k + 1] = x.bBackends;
      }
    }
    if (any && values.any((v) => v != null)) {
      out.add(ManyHeadline._(h, values, backends));
    }
  }
  return out;
}

/// One reading of a device every run that has it saw: each run's value
/// (null where a run did not take it) and how they stand.
class ManyReading {
  ManyReading._(this.testKey, this.readingId, this.values)
      : standing = Standing.of(values);

  /// The test's key (`id@variant`) and the reading's id, which name it in
  /// every run.
  final String testKey;
  final String readingId;
  final List<CompareValue?> values;
  final Standing standing;

  /// The test, as the first run that took it has it.
  TestResult get test => values.firstWhere((v) => v != null)!.test;
}

/// One of the base's devices, and the device each other run saw of it
/// (reading by reading, [PairCompare.devices]).
class ManyDevice {
  ManyDevice._(this.base, this.pairs, this.occurrence, this.readings,
      this.only);

  factory ManyDevice._of(List<CompareRun> runs, DeviceRun base,
      List<DeviceCompare?> pairs) {
    final n = runs.length;
    final slots = <String, List<CompareValue?>>{};
    String id(String testKey, String reading) => '$testKey\u0000$reading';
    // The base's readings in its own order, then each other run's it does
    // not have, in that run's.
    for (final t in base.tests) {
      for (final m in t.metrics) {
        if (!DeviceCompare._measured(m)) continue;
        slots.putIfAbsent(id(t.key, m.id), () => List.filled(n, null))[0] =
            CompareValue.reading(runs[0], base, t, m);
      }
    }
    for (final (k, d) in pairs.indexed) {
      if (d == null) continue;
      for (final v in [for (final r in d.readings) r.b, ...d.onlyB]) {
        slots.putIfAbsent(
            id(v.test.key, v.metric.id), () => List.filled(n, null))[k + 1] = v;
      }
    }
    final readings = <ManyReading>[];
    final only = [for (var i = 0; i < n; i++) <CompareValue>[]];
    for (final slot in slots.values) {
      final present = [for (final v in slot) ?v];
      if (present.length == 1) {
        only[slot.indexOf(present.single)].add(present.single);
      } else {
        final v = present.first;
        readings.add(ManyReading._(v.test.key, v.metric.id, slot));
      }
    }
    return ManyDevice._(
        base, pairs, runs[0].occurrenceOf(base), readings, only);
  }

  /// The base's device.
  final DeviceRun base;

  /// Each other run's view of it, by its place less one; null where that
  /// run saw none.
  final List<DeviceCompare?> pairs;

  /// Which of the base's devices described alike it is, from 0.
  final int occurrence;

  /// The readings two or more runs took, the base's first, in its order.
  final List<ManyReading> readings;

  /// The readings one run alone took, per run.
  final List<List<CompareValue>> only;

  String get backend => base.backend;
  String get name => base.device;

  /// [run]'s device, where it saw one: the base's own for 0.
  DeviceRun? deviceOf(int run) => run == 0 ? base : pairs[run - 1]?.b;
}

/// One backend on one lane: each run's best through it alone
/// ([SharedBackendCompare]), for every run whose partner it saw.
class LaneBackend {
  LaneBackend._(this.backend, this.shared, this.devices, this.headlines,
      this.keys);

  factory LaneBackend._of(int n, String backend, List<SharedBackendCompare?> shared,
      HeadlineCatalog catalog) {
    final devices = [for (var i = 0; i < n; i++) <DeviceRun>[]];
    for (final (k, x) in shared.indexed) {
      if (x == null) continue;
      if (devices[0].isEmpty) devices[0] = x.devicesA;
      devices[k + 1] = x.devicesB;
    }
    return LaneBackend._(
      backend,
      shared,
      devices,
      _mergeHeadlines(n, catalog, [for (final x in shared) x?.headlines]),
      _mergeKeys(n, [
        for (final x in shared)
          x == null ? null : (both: x.both, onlyA: x.onlyA, onlyB: x.onlyB),
      ]),
    );
  }

  final String backend;

  /// The base's pair with each other run, through it; null where that run's
  /// partner was not seen through it, or there is no partner.
  final List<SharedBackendCompare?> shared;

  /// Its devices on each run's processor; empty for a run it did not see.
  final List<List<DeviceRun>> devices;
  final List<ManyHeadline> headlines;
  final ({List<ManyKey> shared, List<List<MeasureRow>> only}) keys;
}

/// One of the base's processors and its partner in each other run: a row of
/// the processors strip, a headline card, a tab.
class Lane {
  Lane._(this.runs, this.base, this.pairs, HeadlineCatalog catalog)
      : headlines = _mergeHeadlines(
            runs.length, catalog, [for (final p in pairs) p?.headlines]),
        keys = _mergeKeys(runs.length, [
          for (final p in pairs)
            p == null ? null : (both: p.both, onlyA: p.onlyA, onlyB: p.onlyB),
        ]) {
    final n = runs.length;
    backends = [
      for (final name in _backendsOf(base.devices))
        if (pairs.any((p) => p?.backends.any((x) => x.backend == name) ?? false))
          LaneBackend._of(
              n,
              name,
              [
                for (final p in pairs)
                  p?.backends.where((x) => x.backend == name).firstOrNull,
              ],
              catalog),
    ];
    final views = <DeviceRun, List<DeviceCompare?>>{};
    for (final (k, p) in pairs.indexed) {
      for (final d in p?.devices ?? const <DeviceCompare>[]) {
        views.putIfAbsent(d.a, () => List.filled(n - 1, null))[k] = d;
      }
    }
    devices = [
      for (final d in base.devices)
        if (views[d] case final v?) ManyDevice._of(runs, d, v),
    ];
  }

  final List<CompareRun> runs;

  /// The base's processor.
  final ProcessorMeasures base;

  /// Its pair with each other run, by that run's place less one; null where
  /// that run has no partner for it.
  final List<PairCompare?> pairs;

  final List<ManyHeadline> headlines;

  /// Each run's best of every key, by processor.
  final ({List<ManyKey> shared, List<List<MeasureRow>> only}) keys;

  /// Each backend of the base's processor that some partner was also seen
  /// through, in the base's run order.
  late final List<LaneBackend> backends;

  /// Each of the base's devices on it that some other run saw too, reading
  /// by reading; empty unless a partner is one model with it.
  late final List<ManyDevice> devices;

  /// [run]'s processor on this lane: the base's for 0.
  ProcessorMeasures? partner(int run) => run == 0 ? base : pairs[run - 1]?.b;

  /// Why each partner is paired with the base's.
  List<PairedBy> get pairedBy => [for (final p in pairs) if (p != null) p.pairedBy];

  /// The base's devices on it no other run saw: on a lane where some
  /// partner is one model with it.
  List<DeviceRun> get devicesOnlyBase => [
        for (final d in base.devices)
          if (pairs.any((p) => p != null && p.sameModel) &&
              !devices.any((m) => identical(m.base, d)))
            d,
      ];

  /// [run]'s devices on its partner that are none of the base's.
  List<DeviceRun> devicesOnlyOf(int run) =>
      pairs[run - 1]?.devicesOnlyB ?? const [];
}

/// Two to [maxCompareRuns] runs side by side: the first, the base, against
/// each of the others ([RunCompare]), merged by the base's processors.
class ManyCompare {
  ManyCompare._(this.runs, this.against, this.catalog)
      : lanes = _lanesOf(runs, against, catalog);

  /// [runs] -- the base first -- each other one paired with the base as
  /// [pairProcessors] pairs them, or as [pairings] says (one per other run,
  /// null for the default).
  factory ManyCompare.of(List<CompareRun> runs,
      {required HeadlineCatalog catalog,
      List<List<ProcessorPair>?>? pairings}) {
    if (runs.length < 2 || runs.length > maxCompareRuns) {
      throw ArgumentError('a compare holds 2 to $maxCompareRuns runs');
    }
    return ManyCompare._(
      runs,
      [
        for (var i = 1; i < runs.length; i++)
          RunCompare.of(runs[0], runs[i],
              catalog: catalog,
              pairs: pairings == null ? null : pairings[i - 1]),
      ],
      catalog,
    );
  }

  /// Two runs, as [c] has them.
  factory ManyCompare.pair(RunCompare c) =>
      ManyCompare._([c.a, c.b], [c], c.catalog);

  static List<Lane> _lanesOf(List<CompareRun> runs, List<RunCompare> against,
          HeadlineCatalog catalog) =>
      [
        for (final g in runs[0].measures.groups)
          if (against.any((c) => c.pairOf(g) != null))
            Lane._(runs, g, [for (final c in against) c.pairOf(g)], catalog),
      ];

  /// The runs, the base first.
  final List<CompareRun> runs;

  /// The base against each other run, by that run's place less one.
  final List<RunCompare> against;
  final HeadlineCatalog catalog;

  /// One per processor of the base's that some other run pairs with, in
  /// the base's order.
  final List<Lane> lanes;

  int get length => runs.length;
  CompareRun get base => runs.first;

  /// The base against [run] (1 or more).
  RunCompare to(int run) => against[run - 1];

  /// The base's processors no other run pairs with, in its order.
  List<ProcessorMeasures> get unpairedBase => [
        for (final g in base.measures.groups)
          if (!lanes.any((l) => identical(l.base, g))) g,
      ];

  /// [run]'s processors no pair with the base holds (1 or more).
  List<ProcessorMeasures> unpairedOf(int run) => to(run).unpairedB;

  /// The base's backends some other run has too, in the base's run order.
  List<String> get backends => [
        for (final name in _backendsOf(base.document.runs))
          if (against.any((c) => c.backends.contains(name))) name,
      ];

  /// The base's backends no other run has.
  List<String> get backendsOnlyBase => [
        for (final name in _backendsOf(base.document.runs))
          if (!against.any((c) => c.backends.contains(name))) name,
      ];

  /// [run]'s backends the base does not have (1 or more).
  List<String> backendsOnlyOf(int run) => to(run).backendsOnlyB;

  /// The base's devices of a backend another run has that no lane sets side
  /// by side through it.
  List<DeviceRun> get unpairedDevicesBase {
    final shared = backends;
    final paired = {
      for (final l in lanes)
        for (final b in l.backends) ...b.devices[0],
    };
    return [
      for (final d in base.document.runs)
        if (shared.contains(d.backend) && !paired.contains(d)) d,
    ];
  }

  /// [run]'s devices of a backend the base has that no pair sets side by
  /// side through it.
  List<DeviceRun> unpairedDevicesOf(int run) => to(run).unpairedDevicesB;

  /// The runs with [run] as the base, the others in their order.  Each
  /// other run's processors pair with the new base's as they paired through
  /// the old one where both had a partner there -- a person's pairing
  /// included -- and by [pairProcessors] for what is left.
  ManyCompare withBase(int run) {
    if (run == 0) return this;
    if (length == 2) return ManyCompare.pair(against[0].swapped());
    final order = [run, for (var i = 0; i < length; i++) if (i != run) i];
    final x = runs[run];
    // The new base's processor for each of the old base's.
    final viaX = <ProcessorMeasures, PairCompare>{
      for (final p in to(run).pairs) p.a: p,
    };
    final pairings = <List<ProcessorPair>>[];
    for (final i in order.skip(1)) {
      final List<ProcessorPair> pairs;
      if (i == 0) {
        pairs = [for (final p in to(run).pairs) ProcessorPair(p.b, p.a, by: p.pairedBy)];
      } else {
        final y = runs[i];
        pairs = [];
        for (final p in to(i).pairs) {
          final px = viaX[p.a];
          if (px == null) continue;
          final by = px.pairedBy == PairedBy.person || p.pairedBy == PairedBy.person
              ? PairedBy.person
              : sameModelKey(
                      modelKey(x.document, px.b), modelKey(y.document, p.b))
                  ? PairedBy.model
                  : PairedBy.kind;
          pairs.add(ProcessorPair(px.b, p.b, by: by));
        }
        final usedX = {for (final p in pairs) p.a};
        final usedY = {for (final p in pairs) p.b};
        for (final p in pairProcessors(x, y)) {
          if (!usedX.contains(p.a) && !usedY.contains(p.b)) {
            pairs.add(p);
            usedX.add(p.a);
            usedY.add(p.b);
          }
        }
      }
      pairings.add(pairs);
    }
    return ManyCompare.of([for (final i in order) runs[i]],
        catalog: catalog, pairings: pairings);
  }

  /// Without [run]; at least two stay.  Without the base, the next run is
  /// the base ([withBase]).
  ManyCompare without(int run) {
    if (length <= 2) throw StateError('a compare keeps two runs');
    if (run == 0) return withBase(1).without(1);
    return ManyCompare._(
      [for (final (i, r) in runs.indexed) if (i != run) r],
      [for (final (i, c) in against.indexed) if (i != run - 1) c],
      catalog,
    );
  }

  /// [run]'s processor [toOther] paired with the base's [fromBase] by a
  /// person ([RunCompare.withPair]).
  ManyCompare withPair(
          int run, ProcessorMeasures fromBase, ProcessorMeasures toOther) =>
      _replace(run, to(run).withPair(fromBase, toOther));

  /// The base's [fromBase] paired with nothing of [run]'s.
  ManyCompare withoutPair(int run, ProcessorMeasures fromBase) =>
      _replace(run, to(run).withoutPair(fromBase));

  ManyCompare _replace(int run, RunCompare c) => ManyCompare._(
      runs, [for (final (i, x) in against.indexed) i == run - 1 ? c : x], catalog);
}
