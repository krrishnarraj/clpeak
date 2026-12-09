/// Two to four runs side by side (lib/src/model/compare.dart), as History
/// opens them: the runs, what kind of compare it is, then
///
/// - for different machines: the processors paired, each lane's headlines,
///   and every measure two or more runs have -- by processor (each run's
///   best from any backend) or backend by backend (each run's best through
///   one backend);
/// - for one machine several times: each processor's headlines, and every
///   reading two or more runs took, backend by backend and device by device.
///
/// Run A is the base: every other run's processors pair with A's
/// ([ManyCompare]).  Colour says which run a thing is, and only ever as a
/// fill: the letter badges, the run cards, a soft tint behind the best
/// value, which is also bold, and the pill beside it that says how far it
/// leads the next best; the numbers stay ink.  Which value is best, which
/// read the same and which were measured another way is the model's
/// (`Standing`); this screen lays it out and adds only its own words
/// (compare_words.dart).  Its rows build lazily: one device of one run can
/// hold hundreds of readings.
library;

import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import '../../model/compare.dart';
import '../../model/device_text.dart';
import '../../model/headlines.dart';
import '../../model/measures.dart';
import '../../model/run_document.dart';
import '../../model/run_summary.dart';
import '../../services/run_history_store.dart';
import '../../theme/xpupeak_theme.dart';
import '../common/format.dart';
import '../common/kit.dart';
import 'compare_words.dart';

part 'compare_cross.dart';
part 'compare_parts.dart';
part 'compare_same.dart';

/// What a run card asks History for: another run in place of the one at
/// [slot], or with [slot] null, one more run -- [keep] staying as they are.
class CompareChange {
  const CompareChange({this.slot, required this.keep});

  /// The run to pick again, by its place; null to add a run.
  final int? slot;

  /// Every run of the compare in its place, with [slot]'s left empty; null
  /// for a run History does not hold.
  final List<RunSummary?> keep;
}

/// A compare, pushed by History over its list.  Pops with a [CompareChange]
/// when a run card's Change or Add a run is pressed, and with nothing for
/// Back.
class CompareScreen extends StatefulWidget {
  const CompareScreen({
    super.key,
    required this.compare,
    this.origins = const {},
  });

  final ManyCompare compare;

  /// Where each saved run came from, by id (`RunHistoryStore.origins`).
  final Map<String, RunOrigin> origins;

  @override
  State<CompareScreen> createState() => _CompareScreenState();
}

class _CompareScreenState extends State<CompareScreen> {
  late ManyCompare _c = widget.compare;

  /// Different machines: backend by backend rather than by processor.
  bool _byBackend = false;

  /// The lane on show, by processor (and the phone's headlines).
  int _lane = 0;

  /// The backend tab on show; the first unless picked.
  String? _backend;

  /// Per backend, the lane or device chip on show.
  final _sub = <String, int>{};

  /// The rows tapped open, by key.
  final _open = <String>{};

  /// For the parts of this library, which build the screen's sections.
  void _set(VoidCallback change) => setState(change);

  int get _n => _c.length;

  Lane? get _currentLane =>
      _c.lanes.isEmpty ? null : _c.lanes[_lane.clamp(0, _c.lanes.length - 1)];

  /// Show the lane whose base is [g], else the first.
  void _focus(ProcessorMeasures? g) {
    final i = g == null ? -1 : _c.lanes.indexWhere((l) => identical(l.base, g));
    _lane = math.max(0, i);
    _sub.clear();
    _open.clear();
  }

  /// [run] as the base: A and it trade places with two runs.
  void _makeBase(int run) {
    final old = _currentLane;
    setState(() {
      final partner = old?.partner(run);
      _c = _c.withBase(run);
      _focus(partner);
    });
  }

  void _remove(int run) {
    final old = _currentLane;
    setState(() {
      final keep = run == 0 ? old?.partner(1) : old?.base;
      _c = _c.without(run);
      _focus(keep);
    });
  }

  List<RunSummary?> get _summaries => [for (final r in _c.runs) r.summary];

  void _change(int run) => Navigator.of(context).pop(CompareChange(
      slot: run,
      keep: [for (final (i, s) in _summaries.indexed) i == run ? null : s]));

  void _add() =>
      Navigator.of(context).pop(CompareChange(keep: _summaries));

  void _toggle(String key) => setState(() {
        if (!_open.remove(key)) _open.add(key);
      });

  /// Re-pair [g], one of [run]'s processors: one of A's with a processor of
  /// any other run, or another run's with one of A's -- or with none.
  Future<void> _repair(ProcessorMeasures g, int run) async {
    final List<_PartnerChoices> choices;
    if (run == 0) {
      final lane = _c.lanes.where((l) => identical(l.base, g)).firstOrNull;
      choices = [
        for (var i = 1; i < _n; i++)
          _PartnerChoices(
            run: i,
            groups: _c.runs[i].measures.groups,
            current: lane?.partner(i),
            title: _n == 2 ? null : sideName(_c.runs[i]),
          ),
      ];
    } else {
      final lane =
          _c.lanes.where((l) => identical(l.partner(run), g)).firstOrNull;
      choices = [
        _PartnerChoices(
          run: 0,
          groups: _c.base.measures.groups,
          current: lane?.base,
          title: _n == 2 ? null : sideName(_c.base),
        ),
      ];
    }
    final picked = await showDialog<_Partner>(
      context: context,
      builder: (context) => _PartnerDialog(name: g.name, choices: choices),
    );
    if (picked == null || !mounted) return;
    final choice = picked.group;
    ManyCompare next;
    ProcessorMeasures? focus;
    if (run == 0) {
      final current = choices
          .firstWhere((c) => c.run == picked.run)
          .current;
      if (identical(choice, current)) return;
      next = choice == null
          ? _c.withoutPair(picked.run, g)
          : _c.withPair(picked.run, g, choice);
      focus = g;
    } else {
      final current = choices.single.current;
      if (identical(choice, current)) return;
      if (choice == null) {
        next = _c.withoutPair(run, current!);
      } else {
        next = _c.withPair(run, choice, g);
        focus = choice;
      }
    }
    setState(() {
      _c = next;
      _focus(focus);
    });
  }

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final wide = cIsWide(context);
    final same = allSameHardware(_c);
    final pad = wide ? 34.0 : 16.0;
    return Scaffold(
      backgroundColor: t.ground,
      body: SafeArea(
        child: LayoutBuilder(builder: (context, box) {
          // Measure rows set their values in columns of their own where the
          // content has room for them.
          final rowsWide = box.maxWidth - 2 * pad >= _rowsWideAt(_n);
          final items = <_Item>[
            _Item((c) => _head(c, same, wide), inset: false),
            _Item((c) => _cards(c, same, wide), top: wide ? 14 : 4),
            if (_n < maxCompareRuns)
              _Item((c) => _addRun(wide), top: wide ? 10 : 8),
            _Item((c) => _Banner(same: same, wide: wide, runs: _n),
                top: wide ? 22 : 14),
            if (same)
              ..._sameItems(wide: wide, rowsWide: rowsWide)
            else
              ..._crossItems(wide: wide, rowsWide: rowsWide),
          ];
          return ListView.builder(
            key: const ValueKey('compare-list'),
            padding: const EdgeInsets.only(bottom: 48),
            itemCount: items.length,
            itemBuilder: (context, i) {
              final it = items[i];
              return KeyedSubtree(
                key: it.key,
                child: Padding(
                  padding: EdgeInsets.fromLTRB(
                      it.inset ? pad : 0, it.top, it.inset ? pad : 0, 0),
                  child: it.build(context),
                ),
              );
            },
          );
        }),
      ),
    );
  }

  Widget _head(BuildContext context, bool same, bool wide) {
    void back() => Navigator.of(context).maybePop();
    final count = countWord(_n);
    final runs = '${count[0].toUpperCase()}${count.substring(1)} runs';
    if (wide) {
      return CHeader(
        title: 'Compare',
        subtitle: same
            ? '$runs of the same hardware, reading by reading'
            : '$runs on different hardware, by processor and by backend',
        actions: [CButton(label: 'Back to history', onPressed: back)],
      );
    }
    return CHeader(
      title: 'Compare',
      subtitle: same ? 'Same hardware' : 'Different hardware',
      onBack: back,
    );
  }

  /// Add a run, back in History, while there is room for one.
  Widget _addRun(bool wide) => Align(
        alignment: wide ? Alignment.centerRight : Alignment.centerLeft,
        child: CButton(
          key: const ValueKey('compare-add-run'),
          label: 'Add a run',
          kind: CButtonKind.quiet,
          onPressed: _add,
        ),
      );

  Widget _cards(BuildContext context, bool same, bool wide) {
    final many = _n > 2;
    Widget card(int run) {
      final side = _c.runs[run];
      final letter = runLetter(run);
      final started = sideStarted(side);
      final name = sideName(side);
      final renamed = isRenamed(side);
      final s = side.summary;
      final tag = switch (s == null ? null : widget.origins[s.id]) {
        RunOrigin.measured => thisMachine(capital: true),
        RunOrigin.imported => 'Imported',
        null => null,
      };
      // One machine several times: the runs are told apart by the names
      // their user gave them, else by when they ran.
      final String heading, line1, line2;
      if (same) {
        heading = renamed || started == null ? name : dayAndTime(started);
        line1 = renamed && started != null
            ? '${dayAndTime(started)} · ${machineName(side)}'
            : (renamed ? machineName(side) : name);
        line2 = runNote(side.document);
      } else {
        heading = name;
        line1 = [if (renamed) machineName(side), systemLine(side.document)]
            .where((x) => x.isNotEmpty)
            .join(' · ');
        line2 = started == null ? '' : formatDay(started);
      }
      return _RunCard(
        key: ValueKey('compare-run:$letter'),
        letter: letter,
        heading: heading,
        tag: tag,
        line1: line1,
        line2: line2,
        onChange: () => _change(run),
        onMakeBase: many && run > 0 ? () => _makeBase(run) : null,
        onRemove: many ? () => _remove(run) : null,
        compact: !wide,
      );
    }

    final cards = [for (var i = 0; i < _n; i++) card(i)];
    if (many) {
      if (!wide) {
        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            for (final (i, c) in cards.indexed) ...[
              if (i > 0) const SizedBox(height: 8),
              c,
            ],
          ],
        );
      }
      return _Grid(minWidth: 440, gap: 12, runGap: 12, children: cards);
    }
    final a = cards[0], b = cards[1];
    void swap() => _makeBase(1);
    if (!wide) {
      return _StackedCards(a: a, b: b, swap: _SwapButton(onTap: swap));
    }
    return LayoutBuilder(builder: (context, box) {
      if (box.maxWidth < 660) {
        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            a,
            const SizedBox(height: 8),
            Center(child: _SwapButton(onTap: swap, across: false)),
            const SizedBox(height: 8),
            b,
          ],
        );
      }
      return IntrinsicHeight(
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Expanded(child: a),
            const SizedBox(width: 12),
            Center(child: _SwapButton(onTap: swap, across: true)),
            const SizedBox(width: 12),
            Expanded(child: b),
          ],
        ),
      );
    });
  }

  /// The detail section's title, its note and, for two machines, the
  /// By processor | By backend switch.
  List<_Item> _detailHead(
      {required String title,
      required String note,
      required String phoneNote,
      required bool wide,
      required bool cross}) {
    Widget views() => CSegmented<bool>(
          semanticLabel: 'Compare by',
          segments: const [
            CSegment(false, 'By processor'),
            CSegment(true, 'By backend'),
          ],
          selected: _byBackend,
          onChanged: (v) => setState(() {
            _byBackend = v;
            _open.clear();
          }),
          expand: !wide,
        );
    if (wide) {
      return [
        _Item(
            (c) => CSectionHeader(
                title: title, note: note, trailing: cross ? views() : null),
            top: 34),
      ];
    }
    return [
      _Item((c) => CSectionHeader(title: title, note: phoneNote), top: 26),
      if (cross) _Item((c) => views(), top: 12),
    ];
  }

  /// The value columns' heads above a list of rows.
  _Item _columns(String label, List<String> labels,
          {required bool rowsWide, required bool chevron}) =>
      _Item(
          (c) => _ColumnHead(
                label: label,
                labels: labels,
                wide: rowsWide,
                chevron: chevron,
                column: _valueColumn(_n),
              ),
          top: 16);

  /// A category's head, then its rows, one card.
  List<_Item> _category<T>(CategoryRows<T> g, String noun,
      Widget Function(T row) row, String Function(T row) key) {
    return [
      _Item(
          (c) => CSectionHeader(
                title: g.category.label,
                note: plural(g.rows.length, noun),
                level: 3,
              ),
          top: 18),
      for (final (i, r) in g.rows.indexed)
        _Item(
          (c) => _Slice(
            first: i == 0,
            last: i == g.rows.length - 1,
            child: row(r),
          ),
          top: i == 0 ? 8 : 0,
          key: ValueKey(key(r)),
        ),
    ];
  }

  /// A fold per run of what that run alone has, under a list, each only
  /// where it has any: [label] and [count] name the run's, [rows] build its
  /// rows when opened.
  List<_Item> _folds({
    required String scope,
    required String Function(int run) label,
    required String Function(int run) count,
    required List<Widget> Function(int run) rows,
    required bool Function(int run) has,
  }) {
    final out = <_Item>[];
    for (var i = 0; i < _n; i++) {
      if (!has(i)) continue;
      final letter = runLetter(i);
      out.add(_Item(
          (c) => _fold(
                key: ValueKey('fold-${letter.toLowerCase()}:$scope'),
                letter: letter,
                label: label(i),
                count: count(i),
                rows: rows(i),
              ),
          top: out.isEmpty ? 22 : 10));
    }
    return out;
  }
}
