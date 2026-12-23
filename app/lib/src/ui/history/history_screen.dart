/// History: every saved run, newest first by month, the runs the app died
/// in among them -- and the one way into a compare of runs: Compare runs,
/// which turns the list into a pick of two to four runs (the first A, then
/// B, C and D) under a floating bar that says what kind of compare they
/// make.  A row's menu compares that one run's backends.
library;

import 'dart:io';

import 'package:file_selector/file_selector.dart';
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../../model/compare.dart';
import '../../model/device_text.dart';
import '../../model/headlines.dart';
import '../../model/run_summary.dart';
import '../../services/benchmark_service.dart';
import '../../services/compare_loading.dart';
import '../../services/export_service.dart';
import '../../services/resume_offer.dart';
import '../../services/run_history_store.dart';
import '../../services/settings_service.dart';
import '../../theme/xpupeak_theme.dart';
import '../common/format.dart';
import '../common/kit.dart';
import '../common/run_route.dart';
import '../compare/compare_screen.dart';
import '../compare/compare_words.dart';
import '../results/results_screen.dart';
import 'details_editor.dart';

part 'history_bars.dart';
part 'history_rows.dart';

/// Which runs the list shows.
enum _Filter { all, mine, imported }

class HistoryScreen extends StatefulWidget {
  const HistoryScreen({super.key});

  @override
  State<HistoryScreen> createState() => _HistoryScreenState();
}

class _HistoryScreenState extends State<HistoryScreen> {
  late Future<_HistoryContents> _contents;

  /// [BenchmarkService.runsEnded] when the current list was built; the tab
  /// lives in an IndexedStack, so initState alone would leave it stale
  /// forever.
  int _seenRunsEnded = 0;

  _Filter _filter = _Filter.all;
  final _search = TextEditingController();
  String _query = '';

  /// Picking runs to compare, and those picked, by letter: A first, then B,
  /// C and D.  A null is a letter left to choose again (a run unpicked, or
  /// Change on its card), which the next pick fills.
  bool _picking = false;
  final _picks = <RunSummary?>[];

  /// Selecting runs to delete, and those selected, by id (a saved run's or
  /// a run that did not finish: one id names one row).
  bool _selecting = false;
  final _selected = <String>{};

  /// The compare of the picks, read as soon as two or more are picked with
  /// no letter left empty: it is what says whether they are one machine's.
  String? _preparedFor;
  Future<ManyCompare?>? _prepared;
  ManyCompare? _ready;

  @override
  void initState() {
    super.initState();
    _contents = _load();
  }

  @override
  void dispose() {
    _search.dispose();
    super.dispose();
  }

  Future<_HistoryContents> _load() async {
    final history = context.read<RunHistoryStore>();
    final service = context.read<BenchmarkService>();
    final runs = await history.list();
    // A cancelled run keeps its checkpoint, to be continued.
    final kept = <String, (RunCheckpointInfo, RunResumeState?)>{};
    for (final run in runs) {
      if (!run.cancelled || run.id == service.inFlightRunId) continue;
      final checkpoint = await history.checkpointInfo(run.id);
      if (checkpoint != null) {
        kept[run.id] = (checkpoint, await history.resumeState(run.id));
      }
    }
    return _HistoryContents(
      runs: runs,
      crashLogs:
          await history.listCrashLogs(inFlightId: service.inFlightRunId),
      kept: kept,
      origins: await history.origins(),
    );
  }

  void _refresh() {
    setState(() {
      _contents = _load();
    });
  }

  // ── Picking two runs ─────────────────────────────────────────────────────

  /// The picks, ready to compare: two or more, none left empty.
  List<RunSummary>? get _picked {
    if (_picks.length < 2 || _picks.contains(null)) return null;
    return [for (final p in _picks) p!];
  }

  String? get _pickKey => _picked?.map((p) => p.id).join('\u0000');

  /// [run]'s letter in the pick; null where it is not picked.
  String? _letterOf(RunSummary run) {
    final i = _picks.indexWhere((p) => p?.id == run.id);
    return i < 0 ? null : runLetter(i);
  }

  void _startPicking() => setState(() {
        _picking = true;
        _selecting = false;
        _selected.clear();
      });

  void _startSelecting() => setState(() {
        _selecting = true;
        _selected.clear();
        _picking = false;
        _picks.clear();
      });

  void _stopSelecting() => setState(() {
        _selecting = false;
        _selected.clear();
      });

  void _toggleSelect(String id) => setState(() {
        if (!_selected.remove(id)) _selected.add(id);
      });

  /// Delete every selected row, after one confirmation.  A run being
  /// continued is left alone: its continuation rewrites its file.
  Future<void> _deleteSelected(List<_Entry> shown) async {
    final history = context.read<RunHistoryStore>();
    final service = context.read<BenchmarkService>();
    final messenger = ScaffoldMessenger.of(context);
    final chosen = [
      for (final e in shown)
        if (_selected.contains(e.run?.id ?? e.log!.id)) e,
    ];
    final doomed = [
      for (final e in chosen)
        if ((e.run?.id ?? e.log!.id) != service.inFlightRunId) e,
    ];
    final skipped = chosen.length - doomed.length;
    if (doomed.isEmpty) {
      messenger.showSnackBar(const SnackBar(
          content: Text('A run being continued cannot be deleted.')));
      return;
    }
    final t = CP.of(context);
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => CDialog(
        title: 'Delete ${plural(doomed.length, 'run')}?',
        actions: [
          CButton(
              label: 'Cancel',
              kind: CButtonKind.quiet,
              onPressed: () => Navigator.pop(context, false)),
          CButton(
              label: 'Delete',
              danger: true,
              onPressed: () => Navigator.pop(context, true)),
        ],
        child: Text(
          'This permanently removes the saved results'
          '${doomed.any((e) => e.log != null) ? ', and the logs of runs that did not finish,' : ''}'
          ' of the ${plural(doomed.length, 'selected run')}.'
          '${skipped > 0 ? ' A run being continued is kept.' : ''}',
          style: t.prose,
        ),
      ),
    );
    if (confirmed != true || !mounted) return;
    for (final e in doomed) {
      final log = e.log;
      if (log != null) {
        await history.deleteCrashLog(log);
      } else {
        await history.delete(e.run!);
      }
    }
    if (!mounted) return;
    _stopSelecting();
    _refresh();
    messenger.showSnackBar(
        SnackBar(content: Text('Deleted ${plural(doomed.length, 'run')}.')));
  }

  void _stopPicking() => setState(() {
        _picking = false;
        _picks.clear();
      });

  /// A tap on a row while picking: unpicks a picked one, leaving its letter
  /// to choose again; fills the first letter left empty, else the next; and
  /// past [maxCompareRuns], says so.
  void _togglePick(RunSummary run) {
    final i = _picks.indexWhere((p) => p?.id == run.id);
    if (i < 0 && !_picks.contains(null) && _picks.length >= maxCompareRuns) {
      ScaffoldMessenger.of(context).showSnackBar(const SnackBar(
          content: Text('Up to $maxCompareRuns runs. Unpick one to pick '
              'another.')));
      return;
    }
    setState(() {
      if (i >= 0) {
        _picks[i] = null;
      } else {
        final hole = _picks.indexOf(null);
        if (hole >= 0) {
          _picks[hole] = run;
        } else {
          _picks.add(run);
        }
      }
      while (_picks.isNotEmpty && _picks.last == null) {
        _picks.removeLast();
      }
    });
    _prepare();
  }

  /// Read the picks into a compare, once per set of picks.
  Future<ManyCompare?>? _prepare() {
    final key = _pickKey;
    final picked = _picked;
    if (key == null || picked == null) return null;
    if (key == _preparedFor && _prepared != null) return _prepared;
    final history = context.read<RunHistoryStore>();
    _preparedFor = key;
    _ready = null;
    final future = () async {
      try {
        final catalog = await HeadlineCatalog.bundled();
        return await history.compareRuns(picked, catalog: catalog);
      } catch (_) {
        return null;
      }
    }();
    _prepared = future;
    future.then((c) {
      if (mounted && _preparedFor == key) setState(() => _ready = c);
    });
    return future;
  }

  Future<void> _compare() async {
    final prepared = _prepare();
    if (prepared == null) return;
    final messenger = ScaffoldMessenger.of(context);
    final navigator = Navigator.of(context);
    final compare = await prepared;
    if (!mounted) return;
    if (compare == null) {
      // Reading it failed: let the next press try again.
      _preparedFor = null;
      messenger.showSnackBar(const SnackBar(
          content: Text('One of these runs can no longer be read.')));
      return;
    }
    final origins = (await _contents).origins;
    if (!mounted) return;
    final change = await navigator.push<CompareChange>(MaterialPageRoute(
        builder: (_) => CompareScreen(compare: compare, origins: origins)));
    if (!mounted) return;
    if (change == null) {
      _stopPicking();
      return;
    }
    // Change on a run card: back to the pick, the other runs kept in their
    // places, this one's to choose again; Add a run: all kept, and the next
    // letter to choose.
    setState(() {
      _picking = true;
      _picks
        ..clear()
        ..addAll(change.keep);
      while (_picks.isNotEmpty && _picks.last == null) {
        _picks.removeLast();
      }
    });
  }

  // ── Import ───────────────────────────────────────────────────────────────

  Future<void> _import() async {
    try {
      const typeGroup = XTypeGroup(
        label: 'XpuPeak results',
        extensions: ['xpupeak.json', 'json'],
      );
      final file = await openFile(acceptedTypeGroups: [typeGroup]);
      if (file == null) return;
      if (!mounted) return;
      final raw = await file.readAsString();
      if (!mounted) return;
      final history = context.read<RunHistoryStore>();
      final messenger = ScaffoldMessenger.of(context);
      final name = file.name;

      Future<void> doImport(String rawContent, String fileName,
          {bool overwrite = false}) async {
        try {
          final summary = await history.importContent(rawContent,
              fileName: fileName, overwrite: overwrite);
          _refresh();
          messenger.showSnackBar(
            SnackBar(content: Text('Imported ${summary.fileName}')),
          );
        } on FileSystemException {
          final choice = await _showImportConflictDialog(fileName);
          if (!mounted) return;
          if (choice == _ImportConflictChoice.cancel) return;
          if (choice == _ImportConflictChoice.overwrite) {
            await doImport(rawContent, fileName, overwrite: true);
          } else {
            final unique = await history.nextAvailableFileName(fileName);
            await doImport(rawContent, unique, overwrite: false);
          }
        }
      }

      await doImport(raw, name);
    } on FormatException catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Import failed: ${e.message}')),
      );
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Import failed: $e')),
      );
    }
  }

  Future<_ImportConflictChoice> _showImportConflictDialog(
      String fileName) async {
    final result = await showDialog<_ImportConflictChoice>(
      context: context,
      builder: (context) => CDialog(
        title: 'File already exists',
        actions: [
          CButton(
            label: 'Cancel',
            kind: CButtonKind.quiet,
            onPressed: () =>
                Navigator.pop(context, _ImportConflictChoice.cancel),
          ),
          CButton(
            label: 'Rename',
            onPressed: () =>
                Navigator.pop(context, _ImportConflictChoice.rename),
          ),
          CButton(
            label: 'Overwrite',
            danger: true,
            onPressed: () =>
                Navigator.pop(context, _ImportConflictChoice.overwrite),
          ),
        ],
        child: Text(
          'A run named "$fileName" already exists in history. '
          'Overwrite it or import as a new file?',
          style: CP.of(context).prose,
        ),
      ),
    );
    return result ?? _ImportConflictChoice.cancel;
  }

  // ── The list ─────────────────────────────────────────────────────────────

  bool _shows(_Entry e, _HistoryContents contents) {
    final origin = e.run == null ? RunOrigin.measured : contents.origins[e.run!.id];
    final keep = switch (_filter) {
      _Filter.all => true,
      _Filter.mine => origin == RunOrigin.measured,
      _Filter.imported => origin == RunOrigin.imported,
    };
    if (!keep) return false;
    final q = _query.trim().toLowerCase();
    if (q.isEmpty) return true;
    return e.searchText.toLowerCase().contains(q);
  }

  @override
  Widget build(BuildContext context) {
    // Re-read the files whenever a run ends (its summary is written to disk
    // before the count moves, so a new row is always there).
    final runsEnded =
        context.select<BenchmarkService, int>((s) => s.runsEnded);
    if (runsEnded != _seenRunsEnded) {
      _seenRunsEnded = runsEnded;
      _contents = _load();
    }
    // Whether a run that stopped part-way can be continued turns on the
    // device catalog, and never while another run is in flight; nothing
    // else of the service's state reaches this screen, which a run's
    // events must not rebuild.
    context.select<BenchmarkService, bool>(
        (s) => s.catalogReady && !s.isRunning);
    final service = context.read<BenchmarkService>();
    final t = CP.of(context);
    final wide = cIsWide(context);
    final pad = wide ? 34.0 : 16.0;

    return Scaffold(
      backgroundColor: t.ground,
      body: SafeArea(
        child: FutureBuilder<_HistoryContents>(
          // Recreate the future on every finished run / manual refresh.
          future: _contents,
          builder: (context, snapshot) {
            final contents = snapshot.data;
            if (contents == null) {
              return Column(
                children: [
                  _header(context, null, wide),
                  // Static text, not a spinner — nothing in this app spins.
                  const Expanded(child: CEmpty(title: 'Reading index…')),
                ],
              );
            }
            // One list, newest first: a run that did not finish sits where
            // it started, among the runs that did.  A cancelled run that was
            // continued and died in turn is the one run that did not finish,
            // its first part's result included.
            final unfinished = {for (final log in contents.crashLogs) log.id};
            final entries = <_Entry>[
              for (final log in contents.crashLogs) _Entry.crash(log),
              for (final run in contents.runs)
                if (!unfinished.contains(run.id)) _Entry.run(run),
            ]..sort((a, b) => b.startedAt.compareTo(a.startedAt));
            if (entries.isEmpty) {
              return Column(
                children: [
                  _header(context, contents, wide),
                  Expanded(
                    child: Center(
                      child: Column(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          const CEmpty(
                            title: 'No saved runs yet',
                            detail: 'Every benchmark run is saved here '
                                'automatically.',
                          ),
                          CButton(
                            label: 'Import run…',
                            glyph: CGlyphs.download,
                            onPressed: _import,
                          ),
                        ],
                      ),
                    ),
                  ),
                ],
              );
            }

            final shown = [for (final e in entries) if (_shows(e, contents)) e];
            final months = <_Month>[];
            for (final e in shown) {
              final m = DateTime(e.startedAt.year, e.startedAt.month);
              if (months.isEmpty || months.last.month != m) {
                months.add(_Month(m, []));
              }
              months.last.entries.add(e);
            }

            Widget entryRow(_Entry e) {
              final log = e.log;
              if (log != null) {
                return _CrashRow(
                  log: log,
                  offer: service.isRunning ? null : service.decideResume(log),
                  onChanged: _refresh,
                  picking: _picking,
                  selecting: _selecting,
                  selected: _selected.contains(log.id),
                  onSelect: () => _toggleSelect(log.id),
                  wide: wide,
                );
              }
              final run = e.run!;
              final letter = _letterOf(run);
              return _RunRow(
                summary: run,
                origin: contents.origins[run.id],
                offer: _offerFor(service, contents, run),
                picking: _picking,
                letter: letter,
                onPick: () => _togglePick(run),
                selecting: _selecting,
                selected: _selected.contains(run.id),
                onSelect: () => _toggleSelect(run.id),
                onChanged: _refresh,
                wide: wide,
              );
            }

            final items = <Widget Function(BuildContext)>[
              (c) => _header(c, contents, wide),
              (c) => Padding(
                    padding: EdgeInsets.fromLTRB(pad, wide ? 8 : 2, pad, 0),
                    child: _Filters(
                      search: _search,
                      filter: _filter,
                      counts: _counts(entries, contents),
                      wide: wide,
                      onQuery: (q) => setState(() => _query = q),
                      onFilter: (f) => setState(() => _filter = f),
                    ),
                  ),
              if (_picking)
                (c) => Padding(
                      padding:
                          EdgeInsets.fromLTRB(pad, wide ? 20 : 14, pad, 0),
                      child: _PickHint(wide: wide),
                    ),
              for (final m in months)
                (c) => Padding(
                      padding:
                          EdgeInsets.fromLTRB(pad, wide ? 20 : 14, pad, 0),
                      child: _MonthGroup(
                        key: ValueKey('month:${m.month}'),
                        title: monthTitle(m.month),
                        count: plural(m.entries.length, 'run'),
                        wide: wide,
                        rows: [for (final e in m.entries) entryRow(e)],
                      ),
                    ),
              if (months.isEmpty)
                (c) => Padding(
                      padding:
                          EdgeInsets.fromLTRB(pad, wide ? 20 : 14, pad, 0),
                      child: CEmptyBox(
                        text: 'No saved run matches.',
                        radius: wide ? CP.rCard : 22,
                      ),
                    ),
            ];

            final list = RefreshIndicator(
              onRefresh: () async => _refresh(),
              child: ListView.builder(
                key: const ValueKey('history-list'),
                padding: EdgeInsets.only(bottom: _picking || _selecting ? 150 : 40),
                itemCount: items.length,
                itemBuilder: (context, i) => items[i](context),
              ),
            );
            if (_selecting) {
              final ids = {for (final e in shown) e.run?.id ?? e.log!.id};
              final all = ids.isNotEmpty && ids.every(_selected.contains);
              return Stack(
                children: [
                  Positioned.fill(child: list),
                  Positioned(
                    left: pad,
                    right: pad,
                    bottom: wide ? 20 : 16,
                    child: _SelectBar(
                      count: _selected.where(ids.contains).length,
                      allSelected: all,
                      onToggleAll: () => setState(() {
                        if (all) {
                          _selected.removeAll(ids);
                        } else {
                          _selected.addAll(ids);
                        }
                      }),
                      onCancel: _stopSelecting,
                      onDelete: _selected.any(ids.contains)
                          ? () => _deleteSelected(shown)
                          : null,
                      wide: wide,
                    ),
                  ),
                ],
              );
            }
            if (!_picking) return list;
            final key = _pickKey;
            final ready = key != null && key == _preparedFor ? _ready : null;
            return Stack(
              children: [
                Positioned.fill(child: list),
                Positioned(
                  left: pad,
                  right: pad,
                  bottom: wide ? 20 : 16,
                  child: _PickBar(
                    picks: _picks,
                    hint: ready == null
                        ? 'The first run you pick is A, the second B; up '
                            'to $maxCompareRuns runs'
                        : allSameHardware(ready)
                            ? 'Same hardware: compared reading by reading, '
                                'backend by backend'
                            : 'Different hardware: compared by processor, '
                                'and by backend',
                    onCancel: wide ? _stopPicking : null,
                    onCompare: key == null ? null : _compare,
                    wide: wide,
                  ),
                ),
              ],
            );
          },
        ),
      ),
    );
  }

  Widget _header(BuildContext context, _HistoryContents? contents, bool wide) {
    final saved = contents == null
        ? 0
        : contents.runs.length -
            contents.runs
                .where((r) => contents.crashLogs.any((l) => l.id == r.id))
                .length;
    final imported = contents == null
        ? 0
        : contents.runs
            .where((r) => contents.origins[r.id] == RunOrigin.imported)
            .length;
    final dead = contents?.crashLogs.length ?? 0;
    final count = contents == null
        ? ''
        : [
            plural(saved, 'saved run'),
            '$imported imported',
            if (dead > 0) '$dead did not finish',
          ].join(' · ');
    final canPick = (contents?.runs.length ?? 0) >= 2;
    final pick = CButton(
      key: const ValueKey('history-compare'),
      label: _picking ? 'Cancel' : 'Compare runs',
      kind: CButtonKind.primary,
      onPressed: _picking ? _stopPicking : (canPick ? _startPicking : null),
    );
    final selectable = (contents?.runs.isNotEmpty ?? false) ||
        (contents?.crashLogs.isNotEmpty ?? false);
    final select = CButton(
      key: const ValueKey('history-select'),
      label: _selecting ? 'Cancel' : 'Select',
      onPressed:
          _selecting ? _stopSelecting : (selectable ? _startSelecting : null),
    );
    return CHeader(
      title: 'History',
      subtitle: count,
      actions: [
        if (wide)
          CButton(
            label: 'Import run…',
            glyph: CGlyphs.download,
            onPressed: _import,
          )
        else
          CIconButton(
            glyph: CGlyphs.download,
            tooltip: 'Import run',
            filled: true,
            onPressed: _import,
          ),
        if (wide)
          select
        else
          CIconButton(
            key: const ValueKey('history-select'),
            glyph: CGlyphs.check,
            tooltip: _selecting ? 'Cancel selecting' : 'Select runs',
            filled: _selecting,
            onPressed: _selecting
                ? _stopSelecting
                : (selectable ? _startSelecting : null),
          ),
        if (!_selecting) pick,
      ],
    );
  }

  Map<_Filter, int> _counts(List<_Entry> entries, _HistoryContents contents) {
    var mine = 0, imported = 0;
    for (final e in entries) {
      final origin =
          e.run == null ? RunOrigin.measured : contents.origins[e.run!.id];
      if (origin == RunOrigin.measured) mine++;
      if (origin == RunOrigin.imported) imported++;
    }
    return {
      _Filter.all: entries.length,
      _Filter.mine: mine,
      _Filter.imported: imported,
    };
  }

  /// Whether a cancelled run can be continued; null for any other run, and
  /// while another is in flight.
  static ResumeOffer? _offerFor(
      BenchmarkService service, _HistoryContents contents, RunSummary run) {
    final kept = contents.kept[run.id];
    if (kept == null || service.isRunning) return null;
    return service.decideCancelled(run, checkpoint: kept.$1, state: kept.$2);
  }
}

enum _ImportConflictChoice { overwrite, rename, cancel }

class _HistoryContents {
  const _HistoryContents({
    required this.runs,
    required this.crashLogs,
    required this.kept,
    required this.origins,
  });
  final List<RunSummary> runs;
  final List<CrashLog> crashLogs;

  /// By id, what each cancelled run kept to be continued.
  final Map<String, (RunCheckpointInfo, RunResumeState?)> kept;

  /// By id, where each saved run came from.
  final Map<String, RunOrigin> origins;
}

/// One row of the list: a saved run, or a run the app died in.
class _Entry {
  _Entry.run(RunSummary this.run)
      : log = null,
        startedAt = run.startedAt;
  _Entry.crash(CrashLog this.log)
      : run = null,
        startedAt = log.startedAt;

  final RunSummary? run;
  final CrashLog? log;
  final DateTime startedAt;

  /// What the search reads: the run's name and its processors (or
  /// devices); a dead run's id and backends.
  String get searchText {
    final r = run;
    if (r != null) {
      return [
        runName(r),
        r.id,
        for (final p in r.processors) p.name,
        ...r.devices,
      ].join('\n');
    }
    return [log!.id, ...log!.backends.map(backendTitle), log!.lastTestTitle]
        .join('\n');
  }
}

class _Month {
  _Month(this.month, this.entries);

  final DateTime month;
  final List<_Entry> entries;
}
