import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';
import 'package:flutter/rendering.dart';

import '../../model/catalog.dart';
import '../../model/device_info.dart';
import '../../model/device_text.dart';
import '../../model/headlines.dart';
import '../../model/measures.dart';
import '../../model/result_model.dart';
import '../../model/run_document.dart';
import '../../theme/xpupeak_theme.dart';
import '../common/format.dart';
import '../common/kit.dart';
import 'results_kit.dart';
import 'summary_view.dart';

part 'results_device.dart';
part 'results_foot.dart';
part 'results_rows.dart';

/// Renders one RunDocument as tabs: for a finished run a Summary first --
/// a kind card of flagship numbers per processor, a way into every backend,
/// and the system -- then a tab per backend: its devices (chips where it
/// reached several), the device's card, each category's tests as a table of
/// rows that open onto their readings, and what could not be measured.
/// Used by the live run view, the just-finished view, and the history
/// viewer.
class ResultsBody extends StatefulWidget {
  const ResultsBody({
    super.key,
    required this.document,
    this.header,
    this.showDiagnostics = false,
    this.ended = false,
    this.catalog,
    this.deviceCatalog,
  });

  final RunDocument document;

  /// Optional first row above the results (e.g. the live-run status).
  final Widget? header;

  /// Whether to show the diagnostics section when the log is non-empty:
  /// Settings' Verbose diagnostics, which every screen passes.
  final bool showDiagnostics;

  /// Whether the run is over (a finished or saved run, not a live one).  A
  /// run that ended without a single device has nothing more coming, so it
  /// says so instead of waiting.
  final bool ended;

  /// The headlines the Summary shows; the app's bundled catalog
  /// ([HeadlineCatalog.bundled]) when null.
  final HeadlineCatalog? catalog;

  /// The device catalog a live run was launched on: where its devices'
  /// processors come from until the run is linked and saved, so the live
  /// device card is the saved one.  Null for a document read from a file.
  final BackendCatalog? deviceCatalog;

  @override
  State<ResultsBody> createState() => _ResultsBodyState();
}

class _ResultsBodyState extends State<ResultsBody> {
  /// The tab on show: [_summary] or a backend's name; null until the user
  /// picks one, which shows the default.
  String? _tab;

  /// Per backend, the device on show ([DeviceRun.key]).
  final Map<String, String> _deviceOf = {};

  /// No backend is named this.
  static const _summary = '\u0000summary';

  HeadlineCatalog? _bundled;
  bool _loadingCatalog = false;

  HeadlineCatalog? get _catalog => widget.catalog ?? _bundled;

  void _loadCatalog() {
    if (_catalog != null || _loadingCatalog) return;
    _loadingCatalog = true;
    HeadlineCatalog.bundled().then((c) {
      if (mounted) setState(() => _bundled = c);
    });
  }

  /// A run whose document came from a file -- saved, from history, or what a
  /// run that stopped saved.  A live run's has no meta until it is over,
  /// and nothing to summarise until it is linked and saved: its tabs are
  /// its backends, following the device in flight.
  bool get _finished => widget.document.meta != null;

  void _openBackend(String backend) => setState(() => _tab = backend);

  void _openDevice(DeviceRun run) => setState(() {
        _tab = run.backend;
        _deviceOf[run.backend] = run.key;
      });

  // Expand all / Collapse all.  Null follows each test's default
  // (heterogeneous open, everything else closed); true or false holds every
  // test that way until the next one.  A tap on one test overrides it for
  // that test until the next Expand all or Collapse all, which bumps the
  // generation.
  bool? _forcedExpanded;
  int _forcedGen = 0;

  void _expandAll() => setState(() {
        _forcedGen++;
        _forcedExpanded = true;
      });

  void _collapseAll() => setState(() {
        _forcedGen++;
        _forcedExpanded = false;
      });

  // The devices ([DeviceRun.key]) whose "Not available" list is open: closed
  // until the user opens it, and kept here rather than in the row, which
  // the lazy list drops once it scrolls away.
  final Set<String> _unavailableOpen = {};

  // The phone's tab strip scrolls sideways, so the tab on show -- opened by
  // a "via" link or a tile, or the backend a live run moved on to -- can sit
  // past its edge.  Brought into view once per change, by a jump: nothing
  // here animates (app/AGENTS.md, the live-run trap).
  final _strip = GlobalKey();
  String? _revealed;

  void _reveal(String tab) {
    if (tab == _revealed) return;
    _revealed = tab;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      final root = _strip.currentContext;
      if (root == null) return;
      final key = ValueKey('results-tab:${tab == _summary ? 'Summary' : tab}');
      Element? found;
      void visit(Element e) {
        if (found != null) return;
        if (e.widget.key == key) {
          found = e;
        } else {
          e.visitChildren(visit);
        }
      }

      (root as Element).visitChildren(visit);
      final e = found;
      final box = e?.renderObject;
      final scrollable = e == null ? null : Scrollable.maybeOf(e);
      if (box == null || scrollable == null) return;
      final viewport = RenderAbstractViewport.maybeOf(box);
      if (viewport == null) return;
      final p = scrollable.position;
      // Whole already: leave the strip where the user put it.
      if (p.pixels >= viewport.getOffsetToReveal(box, 1).offset &&
          p.pixels <= viewport.getOffsetToReveal(box, 0).offset) {
        return;
      }
      p.jumpTo(viewport
          .getOffsetToReveal(box, 0.5)
          .offset
          .clamp(p.minScrollExtent, p.maxScrollExtent));
    });
  }

  @override
  Widget build(BuildContext context) {
    final wide = cIsWide(context);
    final padding = wide
        ? const EdgeInsets.fromLTRB(34, 22, 34, 44)
        : const EdgeInsets.fromLTRB(16, 16, 16, 28);
    final runs = widget.document.runs;
    if (runs.isEmpty) {
      return ListView(
        padding: padding,
        children: [
          if (widget.header != null) widget.header!,
          const SizedBox(height: 40),
          if (widget.ended)
            CEmpty(
              title: 'No tests ran',
              detail: _whyNothingRan(widget.document),
            )
          else
            const CEmpty(title: 'Waiting for results…'),
          if (widget.showDiagnostics && widget.document.log.isNotEmpty) ...[
            const SizedBox(height: 24),
            _DiagnosticsSection(log: widget.document.log),
          ],
        ],
      );
    }

    final backends = <String>[];
    final testCount = <String, int>{};
    for (final r in runs) {
      if (!backends.contains(r.backend)) backends.add(r.backend);
      testCount[r.backend] = (testCount[r.backend] ?? 0) + r.tests.length;
    }
    final tabs = [if (_finished) _summary, ...backends];
    final tab = tabs.contains(_tab)
        ? _tab!
        : (_finished ? _summary : runs.last.backend);

    final rows = tab == _summary ? _summaryRows(wide) : _backendRows(tab, wide);
    // Under a pinned strip the list starts a gap below it, so a row scrolled
    // up is cut off clear of the strip rather than at its edge; the list's
    // own top padding gives up as much, leaving the first row where it was.
    final stripGap = wide ? 10.0 : 8.0;
    final pinned = tabs.length >= 2;
    final list = ListView.builder(
      // A list per tab, each keeping its own place: a backend opened from
      // the Summary's foot starts at its top, not at the Summary's offset.
      key: PageStorageKey<String>('results:$tab'),
      padding:
          pinned ? padding.copyWith(top: padding.top - stripGap) : padding,
      itemCount: rows.length,
      itemBuilder: (context, i) => RepaintBoundary(child: rows[i].build()),
    );
    if (!pinned) return list;
    if (!wide) _reveal(tab);
    // Pinned over the list, so another backend is a tap away however far
    // down this one has been read.  Framed and wrapping on a wide window;
    // a scrolling row of pills on a phone, where a swipe reaches the rest.
    return Column(
      children: [
        Padding(
          key: _strip,
          padding: wide
              ? EdgeInsets.fromLTRB(34, 10, 34, stripGap)
              : EdgeInsets.only(top: 8, bottom: stripGap),
          child: CTabStrip(
            tabs: [
              for (final name in tabs)
                name == _summary
                    ? const CTab('Summary',
                        key: ValueKey('results-tab:Summary'))
                    : CTab(backendTitle(name),
                        count: '${testCount[name]}',
                        key: ValueKey('results-tab:$name')),
            ],
            selected: tabs.indexOf(tab),
            onSelected: (i) => setState(() => _tab = tabs[i]),
            scroll: !wide,
          ),
        ),
        Expanded(child: list),
      ],
    );
  }

  /// The Summary: each processor's flagship numbers, the way into every
  /// backend, then the system.
  List<_Row> _summaryRows(bool wide) {
    final doc = widget.document;
    final catalog = _catalog;
    if (catalog == null) _loadCatalog();
    final measures = RunMeasures.of(doc);
    // Only the processors something ran on: the file lists every
    // processor of the machine, run or not.
    final ran = [
      for (final g in measures.groups)
        if (g.devices.isNotEmpty) g,
    ];
    final unlinked = doc.processors.isEmpty;
    final gap = wide ? 30.0 : 26.0;
    return [
      if (widget.header != null) _WidgetRow(widget.header!, padBottom: 16),
      if (unlinked)
        const _WidgetRow(
          _Note('This file does not link its devices to processors, so each '
              "backend's view of one is listed on its own."),
          padBottom: 14,
        ),
      if (catalog != null && ran.isNotEmpty)
        _WidgetRow(FlagshipGrid(
          cards: [
            for (final group in ran)
              (
                group: group,
                facts: flagshipFacts(doc, group),
                values: [
                  for (final h in catalog.headlines)
                    if (h.appliesTo(group.kind)) (h, group.headline(h)),
                ],
              ),
          ],
          onDevice: _openDevice,
        )),
      _WidgetRow(
        const CSectionHeader(
          title: 'Explore each backend',
          note: 'Every test, on every device, as each backend measured it',
        ),
        padTop: gap,
        padBottom: wide ? 14 : 12,
      ),
      _WidgetRow(BackendTiles(document: doc, onOpen: _openBackend)),
      if (doc.meta != null)
        _WidgetRow(SystemPanel(meta: doc.meta!), padTop: gap),
      if (widget.showDiagnostics && doc.log.isNotEmpty)
        _WidgetRow(_DiagnosticsSection(log: doc.log), padTop: gap),
    ];
  }

  /// A device as its card shows it: with the processor it is a view of --
  /// the document's, or for a live run, whose devices are linked only
  /// before the save, the one the catalog it was launched on lists it on.
  _DeviceView _viewOf(DeviceRun run) {
    final doc = widget.document;
    final processor = doc.processorById(run.processor);
    if (processor != null) {
      return _DeviceView(
        device: run.description,
        processor: processor,
        package: doc.packageById(processor.package),
        systemMemoryBytes: doc.meta?.systemInfo.memoryBytes ?? 0,
      );
    }
    final catalog = widget.deviceCatalog;
    final listed = catalog == null || run.processor.isNotEmpty
        ? null
        : catalog.deviceFor(run.backend, index: run.index, name: run.device);
    final listedOn =
        listed == null ? null : catalog!.processorById(listed.processor);
    if (listed == null || listedOn == null) {
      return _DeviceView(device: run.description);
    }
    final d = run.description;
    return _DeviceView(
      device: DeviceDescription(
        backend: d.backend,
        platform: d.platform,
        platformIndex: d.platformIndex,
        index: d.index,
        name: d.name,
        type: d.type,
        processor: listed.processor,
        link: listed.link,
        facts: d.facts,
        software: d.software,
        properties: d.properties,
      ),
      processor: listedOn,
      package: catalog!.packageById(listedOn.package),
      systemMemoryBytes: catalog.system.memoryBytes,
    );
  }

  /// One backend's tab, for the device picked among those it reached.
  List<_Row> _backendRows(String backend, bool wide) {
    final doc = widget.document;
    final mine = [for (final r in doc.runs) if (r.backend == backend) r];
    final selected = mine.firstWhere((r) => r.key == _deviceOf[backend],
        // A live run follows the device in flight; a finished one opens on
        // the backend's first.
        orElse: () => _finished ? mine.first : mine.last);
    final view = _viewOf(selected);
    final kind = view.kind;
    final groups = [
      for (final g in selected.categories)
        if (g.supported case final tests when tests.isNotEmpty) (g, tests),
    ];
    final unavailable = selected.unavailable;
    final gap = wide ? 20.0 : 14.0;

    // Flat: every test is a row of the lazily built list, so only the ones
    // on screen are built, laid out and painted -- which matters during a
    // live run, where each frame is GPU work competing with the benchmark.
    // A category's table is drawn by its rows, each with its own edges,
    // since wrapping the category in one card would undo that.
    return <_Row>[
      if (widget.header != null) _WidgetRow(widget.header!, padBottom: 16),
      _WidgetRow(
        _BackendHeading(
          backend: backend,
          wide: wide,
          onExpandAll: groups.isEmpty ? null : _expandAll,
          onCollapseAll: groups.isEmpty ? null : _collapseAll,
        ),
        padBottom: gap,
      ),
      if (mine.length > 1)
        _WidgetRow(
          _DeviceChips(
            runs: mine,
            kinds: [for (final r in mine) _viewOf(r).kind],
            selectedKey: selected.key,
            onSelected: (key) => setState(() => _deviceOf[backend] = key),
          ),
          padBottom: gap,
        ),
      _WidgetRow(_DeviceCard(
        key: ValueKey('device-card:${selected.key}'),
        view: view,
        duration: _finished ? formatSeconds(selected.durationSeconds) : '',
        wide: wide,
      )),
      for (final (group, tests) in groups) ...[
        _WidgetRow(
          GroupHeading(
            label: group.category.label,
            count: countOf(tests.length, 'test'),
            wide: wide,
          ),
          padTop: gap,
          padBottom: wide ? 10 : 8,
        ),
        for (var i = 0; i < tests.length; i++)
          _TestRow(
            selected,
            tests[i],
            kind: kind,
            wide: wide,
            first: i == 0,
            last: i == tests.length - 1,
            forcedExpanded: _forcedExpanded,
            forcedGen: _forcedGen,
          ),
      ],
      if (unavailable.isNotEmpty)
        _WidgetRow(
            _UnavailableSection(
              items: unavailable,
              wide: wide,
              open: _unavailableOpen.contains(selected.key),
              onToggle: () => setState(() {
                if (!_unavailableOpen.remove(selected.key)) {
                  _unavailableOpen.add(selected.key);
                }
              }),
            ),
            padTop: gap + 6),
      if (widget.showDiagnostics && doc.log.isNotEmpty)
        _WidgetRow(_DiagnosticsSection(log: doc.log), padTop: gap + 6),
    ];
  }
}

/// One row of the lazily-built results list.  Descriptors, not widgets: the
/// subtree is only inflated for rows the viewport actually reaches.
sealed class _Row {
  const _Row();

  Widget build();
}

class _WidgetRow extends _Row {
  const _WidgetRow(this.child, {this.padTop = 0, this.padBottom = 0});

  final Widget child;
  final double padTop;
  final double padBottom;

  @override
  Widget build() => Padding(
        padding: EdgeInsets.only(top: padTop, bottom: padBottom),
        child: child,
      );
}

class _TestRow extends _Row {
  const _TestRow(
    this.run,
    this.test, {
    required this.kind,
    required this.wide,
    required this.first,
    required this.last,
    this.forcedExpanded,
    this.forcedGen = 0,
  });

  final DeviceRun run;
  final TestResult test;
  final String kind;
  final bool wide;
  final bool first;
  final bool last;
  final bool? forcedExpanded;
  final int forcedGen;

  @override
  Widget build() => _TestLine(
        // Keyed by device and test tag: rows are inserted as results stream
        // in during a live run, and without a key a row's expansion state
        // would follow the index and land on the wrong test -- or, with the
        // tag alone, on the same test of the next device shown.
        key: ValueKey('${run.key}/${test.key}'),
        test: test,
        kind: kind,
        wide: wide,
        first: first,
        last: last,
        forcedExpanded: forcedExpanded,
        forcedGen: forcedGen,
      );
}

/// A muted line of explanation.
class _Note extends StatelessWidget {
  const _Note(this.text);

  final String text;

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.symmetric(horizontal: 6),
        child: Text(text, style: CP.of(context).caption),
      );
}

/// Why a run ended with nothing measured, as far as its log says: its last
/// error, else its last warning -- the line a backend that gave up wrote.
String _whyNothingRan(RunDocument doc) {
  final problems = doc.problems;
  if (problems.isEmpty) {
    return 'The run ended before any device was measured.';
  }
  final last = problems.lastWhere((e) => e.level == LogLevel.error,
      orElse: () => problems.last);
  return 'The run ended before any device was measured. ${last.message}';
}
