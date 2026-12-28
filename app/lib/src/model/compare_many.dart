part of 'compare.dart';

// ── Several columns ────────────────────────────────────────────────────────
//
// What the app's compares lay out: up to [maxCompareRuns] columns, each a
// run ([ManyCompare]) or a backend of one run ([BackendCompare]), over rows
// of one value a column ([ManyValues]).  A row stands whether two columns
// have it or one.  It adds no rule -- `--compare` and docs/format-v4.md know
// two runs only -- but one way to read several verdicts at once
// ([Standing]): each value against the best, judged as two runs would be.
//
// Runs pair with the first, the base, by the two-run rules ([RunCompare]),
// so a processor the base does not have pairs with nothing, even where two
// other runs both have it: it is listed with that run's unpaired.

/// The most runs a compare sets side by side: four colours a person still
/// tells apart, and a label column plus four value columns on a window.
const maxCompareRuns = 4;

/// Two columns show the winner's lead. With more columns each value is
/// compared directly with the best, even when the leaders tie. A change
/// of method anywhere in the row still prevents ranking the whole row.
class Standing {
  const Standing._({
    this.winner,
    this.lead,
    this.deficits = const [],
    this.methodChanged = false,
    this.count = 0,
  });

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
    return Standing._(
      winner: v.readsSame ? null : best.$1,
      lead: v.readsSame ? null : v.factor,
      count: present.length,
      deficits: values.length > 2
          ? [for (final value in values) _deficit(best.$2, value, direction)]
          : const [],
    );
  }

  /// Fraction of performance lost against the best in each column. Zero
  /// includes joint winners. Null means absent or no meaningful ratio.
  /// Empty for two columns and for rows that cannot be ranked.
  final List<double?> deficits;

  static double? _deficit(
      CompareValue best, CompareValue? value, Direction direction) {
    if (value == null) return null;
    final comparison = Verdict.of(best.value, value.value, direction);
    if (comparison.readsSame) return 0;
    // Performance is reciprocal for latency: twice the time is half the rate.
    final factor = comparison.factor;
    return factor == null ? null : 1 - 1 / factor;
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

/// One row of a compare: a value per column (null where a column has none)
/// and how they stand.
abstract class ManyValues {
  ManyValues._(this.values) : standing = Standing.of(values);

  final List<CompareValue?> values;
  final Standing standing;

  /// Two columns or more have a value: something to compare.
  bool get shared => standing.count > 1;
}

/// One measure key: each column's best of it.
class ManyKey extends ManyValues {
  ManyKey._(this.key, super.values)
      : category = _categoryOf(key, [...values.nonNulls]),
        super._();

  final MeasureKey key;
  final BenchCategory category;

  /// What the key measured, in a person's words: the first's, in the tie
  /// order, as [KeyCompare.label] has it for two.
  List<String> get label =>
      ([...values.nonNulls]..sort(_valueOrder)).first.label;
}

/// One headline: each column's best of the keys it selects.
class ManyHeadline extends ManyValues {
  ManyHeadline._(this.headline, super.values) : super._();

  final Headline headline;

  /// Every value there is is a reading of one measure key: what tells two
  /// runs of one machine's headlines like for like.
  bool get oneKey {
    final ids = {for (final v in values.nonNulls) v.key?.id};
    return ids.length == 1 && ids.single != null;
  }

  /// The column of the best value, the first of equals: also where
  /// [Standing] calls the best two the same.  Null where the method changed,
  /// and nothing is ranked.
  late final int? best = _best();

  int? _best() {
    if (standing.methodChanged) return null;
    int? at;
    for (final (i, v) in values.indexed) {
      if (v == null) continue;
      if (at == null || isBetter(v.measured!, values[at]!.measured!)) at = i;
    }
    return at;
  }
}

/// One reading of a device every run that has it saw.
class ManyReading extends ManyValues {
  ManyReading._(this.testKey, this.readingId, super.values) : super._();

  /// The test's key (`id@variant`) and the reading's id, which name it in
  /// every run.
  final String testKey;
  final String readingId;

  /// The test, as the first run that took it has it.
  TestResult get test => values.nonNulls.first.test;
}

/// Processors side by side, one a column: each one's headlines and its best
/// of every measure key.  Every compare of measures is this, whatever its
/// columns are: runs' processors, those through one backend ([LaneBackend]),
/// or one processor through each of its backends ([BackendCompare]).
class CompareTable {
  CompareTable._(this.headlines, this.keys);

  /// Over [columns], each a processor of a run or null for none: its bests
  /// over every backend, or through [backend] alone.
  factory CompareTable._of(HeadlineCatalog catalog,
      List<(CompareRun, ProcessorMeasures)?> columns,
      {String? backend}) {
    final headlines = <ManyHeadline>[];
    for (final h in catalog.headlines) {
      final values = <CompareValue?>[];
      for (final c in columns) {
        final v = c?.$2.headline(h);
        final r = backend == null ? v?.best : v?.byBackend[backend];
        values.add(r == null ? null : CompareValue.of(c!.$1, r));
      }
      if (values.nonNulls.isNotEmpty) {
        headlines.add(ManyHeadline._(h, values));
      }
    }
    final rows = <String, List<CompareValue?>>{};
    for (final (i, c) in columns.indexed) {
      if (c == null) continue;
      for (final m in c.$2.byKey.values) {
        final r = backend == null ? m.best : m.byBackend[backend];
        if (r == null) continue;
        rows.putIfAbsent(m.key.id, () => List.filled(columns.length, null))[i] =
            CompareValue.of(c.$1, r);
      }
    }
    final keys = [
      for (final values in rows.values)
        ManyKey._(values.nonNulls.first.key!, values),
    ]..sort((x, y) => _rowOrder(x.category, x.key, y.category, y.key));
    return CompareTable._(headlines, keys);
  }

  /// The catalog's headlines a column has, in the catalog's order.
  final List<ManyHeadline> headlines;

  /// Every key a column has, by category, then [measureKeyOrder]: one
  /// column's alone among the rest, since its peak can be one of them.
  final List<ManyKey> keys;

  /// [keys], a list per category.
  List<List<ManyKey>> get byCategory {
    final out = <List<ManyKey>>[];
    for (final r in keys) {
      if (out.isEmpty || out.last.first.category != r.category) out.add([]);
      out.last.add(r);
    }
    return out;
  }

  /// The headlines whose best value ([ManyHeadline.best]) is [v], in column
  /// [column]: a headline is at one place of the table.
  List<ManyHeadline> headlinesAt(int column, CompareValue v) => [
        for (final h in headlines)
          if (h.best == column && identical(h.values[column]!.metric, v.metric))
            h,
      ];
}

/// One of the base's devices, and the device each other run saw of it
/// (reading by reading, [PairCompare.devices]).
class ManyDevice {
  ManyDevice._(this.base, this.pairs, this.occurrence, this.readings);

  factory ManyDevice._of(List<CompareRun> runs, DeviceRun base,
      List<DeviceCompare?> pairs) {
    final n = runs.length;
    // By test, then reading: the base's in its own order, then what only
    // another run took, under the test where the base has that too.
    final slots = <String, Map<String, List<CompareValue?>>>{};
    void put(int run, CompareValue v) => slots
        .putIfAbsent(v.test.key, () => {})
        .putIfAbsent(v.metric.id, () => List.filled(n, null))[run] = v;
    for (final t in base.tests) {
      for (final m in t.metrics) {
        if (DeviceCompare._measured(m)) {
          put(0, CompareValue.reading(runs[0], base, t, m));
        }
      }
    }
    for (final (k, d) in pairs.indexed) {
      if (d == null) continue;
      for (final v in [for (final r in d.readings) r.b, ...d.onlyB]) {
        put(k + 1, v);
      }
    }
    return ManyDevice._(base, pairs, runs[0].occurrenceOf(base), [
      for (final MapEntry(key: test, value: readings) in slots.entries)
        for (final MapEntry(key: id, value: values) in readings.entries)
          ManyReading._(test, id, values),
    ]);
  }

  /// The base's device.
  final DeviceRun base;

  /// Each other run's view of it, by its place less one; null where that
  /// run saw none.
  final List<DeviceCompare?> pairs;

  /// Which of the base's devices described alike it is, from 0.
  final int occurrence;

  /// Every reading a run took, a test's together: the base's first, in its
  /// order.
  final List<ManyReading> readings;

  String get backend => base.backend;
  String get name => base.device;

  /// [run]'s device, where it saw one: the base's own for 0.
  DeviceRun? deviceOf(int run) => run == 0 ? base : pairs[run - 1]?.b;
}

/// One backend on one lane: each run's best through it alone, for every run
/// whose partner it saw.
class LaneBackend {
  LaneBackend._(this.backend, this.devices, this.table);

  final String backend;

  /// Its devices on each run's processor; empty for a run it did not see.
  final List<List<DeviceRun>> devices;
  final CompareTable table;
}

/// One of the base's processors and its partner in each other run: a row of
/// the processors strip, a headline card, a tab.
class Lane {
  Lane._(this.runs, this.base, this.pairs, HeadlineCatalog catalog) {
    final n = runs.length;
    final columns = [
      for (final (i, run) in runs.indexed)
        if (partner(i) case final g?) (run, g) else null,
    ];
    table = CompareTable._of(catalog, columns);
    backends = [
      for (final name in _backendsOf(base.devices))
        if (pairs.any((p) => p?.backends.any((x) => x.backend == name) ?? false))
          LaneBackend._(
            name,
            [
              for (final c in columns)
                [...?c?.$2.devices.where((d) => d.backend == name)],
            ],
            CompareTable._of(catalog, columns, backend: name),
          ),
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

  /// Each run's headlines and its best of every key, by processor.
  late final CompareTable table;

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

// ── One processor's backends ───────────────────────────────────────────────

/// One backend's view of a processor: a device of the run, and what it
/// measured there alone.  One backend can have several, each its own view:
/// two ONNX Runtime providers on one GPU, two OpenCL platforms on one CPU.
class BackendView {
  BackendView._(this.device, this.measures);

  final DeviceRun device;

  /// The processor through [device] alone ([ProcessorMeasures.through]).
  final ProcessorMeasures measures;

  String get backend => device.backend;

  bool _shares(BackendView o) => measures.byKey.keys.any(o.measures.byKey.containsKey);
}

/// One processor of one run, up to [maxCompareRuns] of its backends' views
/// against each other: a GPU through CUDA, Vulkan, OpenCL and WebGPU.
///
/// The compare of several runs with a view in each run's place.
class BackendCompare {
  BackendCompare._(
      this.run, this.processor, this.catalog, this.views, this.picked)
      : table = CompareTable._of(
            catalog, [for (final v in picked) (run, v.measures)]);

  /// [processor], one of [run]'s (`measures.groups`), through the first
  /// [maxCompareRuns] of its views, in run order.
  factory BackendCompare.of(CompareRun run, ProcessorMeasures processor,
      {required HeadlineCatalog catalog}) {
    final views = _viewsOf(run, processor);
    return BackendCompare._(run, processor, catalog, views,
        views.take(maxCompareRuns).toList());
  }

  /// The processors of [run] with something to set side by side: two views
  /// that measured one key.
  static List<ProcessorMeasures> comparable(CompareRun run) => [
        for (final g in run.measures.groups)
          if (_anyShared(_viewsOf(run, g))) g,
      ];

  static List<BackendView> _viewsOf(CompareRun run, ProcessorMeasures g) => [
        for (final d in g.devices)
          if (g.through(d, declared: run.declaredDims) case final m
              when m.byKey.isNotEmpty)
            BackendView._(d, m),
      ];

  static bool _anyShared(List<BackendView> views) {
    for (final (i, v) in views.indexed) {
      if (views.skip(i + 1).any(v._shares)) return true;
    }
    return false;
  }

  final CompareRun run;
  final ProcessorMeasures processor;
  final HeadlineCatalog catalog;

  /// Every view that measured something on it, in run order.
  final List<BackendView> views;

  /// The views set side by side, in the order they were picked.
  final List<BackendView> picked;

  /// The picked views' headlines and measures, a column each.
  final CompareTable table;

  /// How many of [view]'s keys another picked view measured too.
  int sharedWithPicked(BackendView view) => [
        for (final id in view.measures.byKey.keys)
          if (picked.any((p) =>
              !identical(p, view) && p.measures.byKey.containsKey(id)))
            id,
      ].length;

  /// Whether another view can be picked.
  bool get hasRoom => picked.length < maxCompareRuns;

  /// With [view] picked, last, or no longer picked.  The compare as it is
  /// where there is no room for one more.
  BackendCompare toggled(BackendView view) {
    final next = [...picked];
    if (!next.remove(view)) {
      if (!hasRoom) return this;
      next.add(view);
    }
    return BackendCompare._(run, processor, catalog, views, next);
  }
}
