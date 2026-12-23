part of 'compare_screen.dart';

// One run, one device at a time: up to [maxCompareRuns] of the backends that
// saw it, each backend in a run's place -- its letter, its colour, its
// column -- over the model's [BackendCompare].  Never two devices: a
// backend's numbers on one processor say nothing of another's on a second.

/// Opens a finished run's backend compare; nothing where no device of
/// [document] has two backends that measured the same thing.
class CompareBackendsButton extends StatefulWidget {
  const CompareBackendsButton({
    super.key,
    required this.document,
    required this.summary,
  });

  final RunDocument document;
  final RunSummary summary;

  @override
  State<CompareBackendsButton> createState() => _CompareBackendsButtonState();
}

class _CompareBackendsButtonState extends State<CompareBackendsButton> {
  late CompareRun _run;
  late bool _comparable;

  @override
  void initState() {
    super.initState();
    _read();
  }

  @override
  void didUpdateWidget(CompareBackendsButton old) {
    super.didUpdateWidget(old);
    if (!identical(old.document, widget.document) ||
        !identical(old.summary, widget.summary)) {
      _read();
    }
  }

  void _read() {
    _run = CompareRun(widget.document, summary: widget.summary);
    _comparable = BackendCompare.comparable(_run).isNotEmpty;
  }

  @override
  Widget build(BuildContext context) => _comparable
      ? CButton(
          key: const ValueKey('compare-backends'),
          label: 'Compare backends',
          onPressed: () => _openBackendCompare(context, _run),
        )
      : const SizedBox.shrink();
}

Future<void> _openBackendCompare(BuildContext context, CompareRun run) async {
  final navigator = Navigator.of(context);
  final catalog = await HeadlineCatalog.bundled();
  if (!navigator.mounted) return;
  await navigator.push(MaterialPageRoute<void>(
      builder: (_) => BackendCompareScreen(run: run, catalog: catalog)));
}

/// The backend compare of a saved run, from its row in History; a snack bar
/// says why where there is none.
Future<void> compareBackendsOf(BuildContext context, RunSummary summary) async {
  final messenger = ScaffoldMessenger.of(context);
  final run = await context.read<RunHistoryStore>().loadForCompare(summary);
  if (run == null) {
    messenger.showSnackBar(
        const SnackBar(content: Text('Could not read this result file.')));
    return;
  }
  if (BackendCompare.comparable(run).isEmpty) {
    messenger.showSnackBar(const SnackBar(
        content: Text('Nothing to compare: no device of this run has two '
            'backends that measured the same thing.')));
    return;
  }
  if (context.mounted) await _openBackendCompare(context, run);
}

/// One run's backends against each other, a device at a time.  [run] has
/// one to compare ([BackendCompare.comparable]).
class BackendCompareScreen extends StatefulWidget {
  const BackendCompareScreen(
      {super.key, required this.run, required this.catalog});

  final CompareRun run;
  final HeadlineCatalog catalog;

  @override
  State<BackendCompareScreen> createState() => _BackendCompareScreenState();
}

class _BackendCompareScreenState extends State<BackendCompareScreen> {
  late final List<ProcessorMeasures> _devices =
      BackendCompare.comparable(widget.run);
  late BackendCompare _c = _of(_devices.first);

  /// The rows tapped open, by key.
  final _open = <String>{};

  BackendCompare _of(ProcessorMeasures g) =>
      BackendCompare.of(widget.run, g, catalog: widget.catalog);

  int get _n => _c.picked.length;

  void _show(ProcessorMeasures g) {
    if (identical(g, _c.processor)) return;
    setState(() {
      _c = _of(g);
      _open.clear();
    });
  }

  void _pick(BackendView v) {
    if (!_c.picked.contains(v) && !_c.hasRoom) {
      ScaffoldMessenger.of(context)
        ..hideCurrentSnackBar()
        ..showSnackBar(const SnackBar(
            content: Text('Up to $maxCompareRuns backends. Unpick one to pick '
                'another.')));
      return;
    }
    setState(() => _c = _c.toggled(v));
  }

  static String _nameOf(ProcessorMeasures g) =>
      '${kindLabel(g.kind)} · ${g.name.isEmpty ? g.id : g.name}';

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final wide = cIsWide(context);
    final pad = wide ? 34.0 : 16.0;
    return Scaffold(
      backgroundColor: t.ground,
      body: SafeArea(
        child: LayoutBuilder(
          builder: (context, box) => _itemList(
              _items(
                  wide: wide,
                  rowsWide: box.maxWidth - 2 * pad >= _rowsWideAt(_n)),
              pad),
        ),
      ),
    );
  }

  List<_Item> _items({required bool wide, required bool rowsWide}) {
    final c = _c;
    // Named among all of the device's, so a name stays as picks change.
    final all = backendNames([for (final v in c.views) v.device]);
    final names = [for (final v in c.picked) all[c.views.indexOf(v)]];
    final started = sideStarted(c.run);

    // What the run has that this cannot compare, so none is just missing.
    final others = [
      for (final g in c.run.measures.groups)
        if (g.devices.isNotEmpty && !_devices.contains(g)) _nameOf(g),
    ];
    final items = <_Item>[
      _Item(
          (ctx) => CHeader(
                title: 'Compare backends',
                subtitle: [
                  sideName(c.run),
                  if (started != null) dayAndTime(started),
                ].join(' · '),
                onBack: () => Navigator.of(ctx).maybePop(),
              ),
          inset: false),
      _Item((ctx) => const CSectionHeader(title: 'Device', level: 3),
          top: wide ? 14 : 8),
      _Item(
          (ctx) => _ChipRow(wide: wide, chips: [
                for (final g in _devices)
                  CDeviceChip(
                    key: ValueKey('compare-device:${g.id}'),
                    label: _nameOf(g),
                    kind: g.kind,
                    selected: identical(g, c.processor),
                    onTap: () => _show(g),
                  ),
              ]),
          top: 8,
          inset: wide),
      if (others.isNotEmpty)
        _Item(
            (ctx) => Text(
                  'Nothing to compare on ${others.join(', ')}: no two '
                  'backends measured the same thing there.',
                  style: CP.of(ctx).caption,
                ),
            top: 8),
      _Item(
          (ctx) => CSectionHeader(
                title: 'Backends',
                note: c.views.length > maxCompareRuns
                    ? 'Pick up to $maxCompareRuns'
                    : null,
                level: 3,
              ),
          top: 20),
      _Item(
          (ctx) => Wrap(spacing: 8, runSpacing: 8, children: [
                for (final (i, v) in c.views.indexed)
                  _BackendChip(
                    key: ValueKey('compare-pick:${v.device.key}'),
                    label: all[i],
                    letter: c.picked.contains(v)
                        ? runLetter(c.picked.indexOf(v))
                        : null,
                    note: c.picked.contains(v) || c.picked.isEmpty
                        ? null
                        : '${c.sharedWithPicked(v)} shared',
                    onTap: () => _pick(v),
                  ),
              ]),
          top: 8),
    ];
    if (_n < 2) {
      items.add(_Item(
          (ctx) => const CEmptyBox(text: 'Pick two or more backends.'),
          top: 22));
      return items;
    }
    items.add(_Item((ctx) => _Banner.backends(wide: wide, backends: _n),
        top: wide ? 22 : 16));

    if (c.headlines.isNotEmpty) {
      items
        ..add(_Item(
            (ctx) => const CSectionHeader(
                title: 'Headlines',
                note: "Each backend's peaks, which can be at different data "
                    'types. The measures below compare like with like.'),
            top: wide ? 34 : 26))
        ..add(_Item(
            (ctx) => _HeadCard(
                  headlines: c.headlines,
                  labels: names,
                  caption: headWords,
                  runs: _n,
                  sameMode: false,
                  wide: wide,
                  spread: rowsWide,
                ),
            top: 12));
    }

    final shared = c.keys.shared;
    items.add(_Item(
        (ctx) => CSectionHeader(
              title: _n == 2 ? 'Measured by both' : 'Measured by two or more',
              note: '${plural(shared.length, 'measure')} · each backend\'s '
                  'best',
            ),
        top: wide ? 34 : 26));
    // The scope holds the picks, so a fold never opens as another's.
    final scope =
        'B:${c.processor.id}:${c.picked.map((v) => v.device.key).join(',')}';
    if (shared.isEmpty) {
      items.add(_Item(
          (ctx) => const CEmptyBox(
              text: 'No two of these backends measured the same thing.'),
          top: 16));
    } else {
      // Three or more on a narrow row stand one under the other, each with
      // its own name.
      final named = !rowsWide && _n > 2;
      if (!named) {
        items.add(_Item(
            (ctx) => _ColumnHead(
                  label: 'MEASURE',
                  labels: names,
                  wide: rowsWide,
                  chevron: true,
                  column: _valueColumn(_n),
                ),
            top: 16));
      }
      for (final g in keysByCategory(shared)) {
        items.addAll(_category<ManyKey>(
          g,
          'measure',
          (r) => _MeasureRow(
            label: familyTitle(r.key.family),
            words: r.label.join(' · '),
            values: [for (var i = 0; i < _n; i++) r.value(i)],
            standing: r.standing,
            captions: [for (final name in names) named ? name : ''],
            open: _open.contains(r.key.id),
            onToggle: () => setState(() {
              if (!_open.remove(r.key.id)) _open.add(r.key.id);
            }),
            wide: rowsWide,
          ),
          (r) => '$scope:${r.key.id}',
        ));
      }
    }
    final only = c.keys.only;
    items.addAll(_folds(
      _n,
      scope: scope,
      label: (i) => 'Only through ${names[i]}',
      count: (i) => '${only[i].length}',
      has: (i) => only[i].isNotEmpty,
      rows: (i) => [for (final r in only[i]) _onlyMeasure(r, rowsWide, '')],
    ));
    return items;
  }
}

/// A backend to pick: on its column's tint behind its letter while picked,
/// else neutral with [note], what it shares with the picks.
class _BackendChip extends StatelessWidget {
  const _BackendChip({
    super.key,
    required this.label,
    required this.letter,
    required this.note,
    required this.onTap,
  });

  final String label;

  /// Null while not picked.
  final String? letter;
  final String? note;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final l = letter;
    final hue = l == null ? null : t.run(l);
    return CTap(
      onTap: onTap,
      selected: l != null,
      focusRadius: BorderRadius.circular(CP.rPill),
      builder: (context, hovered, pressed) => Container(
        constraints: const BoxConstraints(minHeight: 44),
        padding: EdgeInsets.fromLTRB(l == null ? 16 : 11, 8, 16, 8),
        decoration: BoxDecoration(
          color: hue?.tint ??
              (hovered || pressed ? _wash(t, t.surface) : t.surface),
          border: Border.all(color: hue?.fill ?? t.line),
          borderRadius: BorderRadius.circular(CP.rPill),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (l != null) ...[
              CLetterBadge(l),
              const SizedBox(width: 8),
            ],
            Flexible(
                child: Text(label, style: t.label.copyWith(fontSize: 14))),
            if (note != null) ...[
              const SizedBox(width: 8),
              Text(note!, style: t.smallMuted),
            ],
          ],
        ),
      ),
    );
  }
}
