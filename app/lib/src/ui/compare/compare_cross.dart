part of 'compare_screen.dart';

// Different machines (or one with a processor another run did not see): the
// processors paired with A's, each lane's headlines, then every measure two
// or more runs have, by processor or backend by backend.

const _crossHeadNote = "Each processor's peaks, which can be at different "
    'data types. The measures below compare like with like.';

/// A lane's kind, as its tab and its chip say it: `GPU`, or where a person
/// paired other kinds, `CPU · GPU`.
String _laneKind(Lane l) {
  final kinds = <String>{
    for (var i = 0; i < l.runs.length; i++)
      if (l.partner(i) case final g?) kindLabel(g.kind),
  };
  return kinds.join(' · ');
}

/// Its tab's label: the kind, and where two lanes share one, A's processor
/// too.
String _laneTab(ManyCompare c, Lane l) {
  final kind = _laneKind(l);
  final twice = c.lanes.where((x) => _laneKind(x) == kind).length > 1;
  return twice ? '$kind · ${l.base.name}' : kind;
}

/// Why a lane's processors are side by side, as the strip says it.
String _laneHow(Lane l) => l.pairedBy.map(pairedByText).toSet().join(', ');

/// A backend's devices on one run, as a line names them.
String _devicesText(List<DeviceRun> devices) =>
    deviceTitles([for (final d in devices) d.description]).join(' + ');

/// What an unpaired processor of [run] has nothing to pair with.
String _nothingIn(int run, int runs) => run == 0
    ? (runs == 2 ? 'Nothing in B to pair with' : 'Nothing in the other runs to pair with')
    : 'Nothing in A to pair with';

extension _Cross on _CompareScreenState {
  List<_Item> _crossItems({required bool wide, required bool rowsWide}) {
    final c = _c;
    final lane = _currentLane;
    final items = <_Item>[];

    /// Each run's processor of [l] by name, or none.
    List<String> names(Lane l) => [
          for (var i = 0; i < _n; i++) l.partner(i)?.name ?? 'None',
        ];

    /// Every processor of one run no lane holds, with that run's place.
    final unpaired = [
      for (final g in c.unpairedBase) (0, g),
      for (var i = 1; i < _n; i++)
        for (final g in c.unpairedOf(i)) (i, g),
    ];

    if (wide) {
      items
        ..add(_Item((ctx) => const CSectionHeader(title: 'Processors'),
            top: 34))
        ..add(_Item((ctx) => _strip(), top: 10))
        ..add(_Item(
            (ctx) => const CSectionHeader(
                title: 'Headlines', note: _crossHeadNote),
            top: 34))
        ..add(_Item(
            (ctx) => _Grid(minWidth: _n == 2 ? 320 : 420, children: [
                  for (final l in c.lanes)
                    _HeadCard(
                      kind: _laneKind(l),
                      labels: names(l),
                      headlines: l.headlines,
                      runs: _n,
                      sameMode: false,
                      wide: true,
                    ),
                  for (final (run, g) in unpaired)
                    _UnpairedCard(
                        run: c.runs[run],
                        group: g,
                        index: run,
                        nothing: _nothingIn(run, _n),
                        catalog: c.catalog,
                        wide: true),
                ]),
            top: 12));
    } else {
      if (c.lanes.length > 1) {
        items.add(_Item((ctx) => _laneTabs(wide: false), top: 22, inset: false));
      }
      if (lane != null) {
        items
          ..add(_Item(
              (ctx) => _PairLine(
                    lane: lane,
                    onChange: () => _repair(lane.base, 0),
                  ),
              top: c.lanes.length > 1 ? 8 : 22))
          ..add(_Item(
              (ctx) => _HeadCard(
                    caps: 'HEADLINES',
                    labels: _n == 2 ? null : names(lane),
                    headlines: lane.headlines,
                    runs: _n,
                    sameMode: false,
                    wide: false,
                  ),
              top: 10));
      }
      for (final (run, g) in unpaired) {
        items.add(_Item(
            (ctx) => _UnpairedCard(
                  run: c.runs[run],
                  group: g,
                  index: run,
                  nothing: _nothingIn(run, _n),
                  catalog: c.catalog,
                  wide: false,
                  onChange: () => _repair(g, run),
                ),
            top: 10));
      }
    }

    final measures = lane == null ? 0 : lane.keys.shared.length;
    final inAll = _n == 2 ? 'in both runs' : 'in two or more runs';
    items.addAll(_detailHead(
      title: _byBackend
          ? 'Backend by backend'
          : (_n == 2 ? 'Measured on both' : 'Measured on two or more'),
      note: _byBackend
          ? (_n == 2
              ? "Each side's best through one backend, for the backends both "
                  'runs have'
              : "Each run's best through one backend, for the backends A "
                  'shares with another run')
          : '${plural(measures, 'measure')} $inAll · each '
              '${_n == 2 ? 'side' : 'run'}\'s best, from whichever backend '
              'reached it',
      phoneNote: _byBackend
          ? (_n == 2
              ? 'The backends both runs have'
              : 'The backends A shares with another run')
          : '${plural(measures, 'measure')} $inAll',
      wide: wide,
      cross: true,
    ));
    items.addAll(_byBackend
        ? _crossByBackend(wide: wide, rowsWide: rowsWide)
        : _crossByProcessor(wide: wide, rowsWide: rowsWide));
    return items;
  }

  /// Which lane the measures below are of.
  Widget _laneTabs({required bool wide}) => CTabStrip(
        scroll: !wide,
        selected: _c.lanes.indexOf(_currentLane!),
        onSelected: (i) => _set(() {
          _lane = i;
          _open.clear();
        }),
        tabs: [
          for (final (i, l) in _c.lanes.indexed)
            CTab(_laneTab(_c, l),
                count: '${l.keys.shared.length}',
                key: ValueKey('compare-pair:$i')),
        ],
      );

  /// Every lane, then every processor no lane holds, each with Change.
  Widget _strip() {
    final c = _c;
    const nothing = 'Nothing to pair with';
    final rows = <Widget>[
      for (final l in c.lanes)
        _StripRow(
          kind: _laneKind(l),
          names: [
            for (var i = 0; i < _n; i++) l.partner(i)?.name ?? nothing,
          ],
          muted: [for (var i = 0; i < _n; i++) l.partner(i) == null],
          how: _laneHow(l),
          onChange: () => _repair(l.base, 0),
        ),
      for (final g in c.unpairedBase)
        _StripRow(
          kind: kindLabel(g.kind),
          names: [g.name, for (var i = 1; i < _n; i++) nothing],
          muted: [false, for (var i = 1; i < _n; i++) true],
          how: 'unpaired',
          onChange: () => _repair(g, 0),
        ),
      for (var run = 1; run < _n; run++)
        for (final g in c.unpairedOf(run))
          _StripRow(
            kind: kindLabel(g.kind),
            names: [nothing, g.name],
            letters: [0, run],
            muted: [true, false],
            how: 'unpaired',
            onChange: () => _repair(g, run),
          ),
    ];
    return CPanel(
      radius: CP.rCard,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          for (final (i, r) in rows.indexed)
            i == 0 ? r : _Ruled(child: r),
        ],
      ),
    );
  }

  /// A row of a measure two or more runs have, opened by [key].
  Widget _keyRow(ManyKey r, String key, bool rowsWide,
      String Function(CompareValue v) caption) {
    return _MeasureRow(
      label: familyTitle(r.key.family),
      words: r.label.join(' · '),
      values: [for (var i = 0; i < _n; i++) r.value(i)],
      standing: r.standing,
      captions: [
        for (var i = 0; i < _n; i++)
          if (r.value(i) case final v?) caption(v) else '',
      ],
      open: _open.contains(key),
      onToggle: () => _toggle(key),
      wide: rowsWide,
    );
  }

  Widget _onlyRow(MeasureRow r, bool rowsWide, String caption) {
    final v = valueText(r.best);
    return _OnlyRow(
      label: familyTitle(r.key.family),
      words: r.label.join(' · '),
      value: v.value,
      unit: v.unit,
      caption: caption,
      wide: rowsWide,
    );
  }

  List<String> get _names => [for (final r in _c.runs) sideName(r)];

  List<_Item> _crossByProcessor({required bool wide, required bool rowsWide}) {
    final c = _c;
    final lane = _currentLane;
    final items = <_Item>[];
    if (wide && c.lanes.length > 1) {
      items.add(_Item((ctx) => _laneTabs(wide: true), top: 16));
    }
    if (lane == null) {
      items.add(_Item(
          (ctx) => CEmptyBox(
              text: _n == 2
                  ? 'No processor of one run is paired with one of the '
                      'other. Pair two with Change.'
                  : 'No processor of A is paired with one of another run. '
                      'Pair two with Change.'),
          top: 16));
      return items;
    }
    final names = _names;
    final scope = 'P:${[
      for (var i = 0; i < _n; i++) lane.partner(i)?.id ?? '-'
    ].join(':')}';
    if (lane.keys.shared.isEmpty) {
      items.add(_Item(
          (ctx) => CEmptyBox(
              text: _n == 2
                  ? 'Nothing both processors measured.'
                  : 'Nothing two of these processors measured.'),
          top: 16));
    } else {
      items.add(_columns('MEASURE', names, rowsWide: rowsWide, chevron: true));
      for (final g in keysByCategory(lane.keys.shared)) {
        items.addAll(_category<ManyKey>(
          g,
          'measure',
          (r) => _keyRow(r, '$scope:${r.key.id}', rowsWide,
              (v) => backendTitle(v.backend)),
          (r) => '$scope:${r.key.id}',
        ));
      }
    }
    final only = lane.keys.only;
    items.addAll(_folds(
      scope: scope,
      label: (i) => 'Only on ${names[i]}',
      count: (i) => '${only[i].length}',
      has: (i) => only[i].isNotEmpty,
      rows: (i) => [
        for (final r in only[i])
          _onlyRow(r, rowsWide, backendTitle(r.best.backend)),
      ],
    ));
    return items;
  }

  List<_Item> _crossByBackend({required bool wide, required bool rowsWide}) {
    final c = _c;
    final names = _names;
    final items = <_Item>[];
    final tabs = c.backends;

    final onlyBackends = [
      c.backendsOnlyBase,
      for (var i = 1; i < _n; i++) c.backendsOnlyOf(i),
    ];
    Widget onlyNotes() => _Notes(wide: wide, notes: [
          for (final (i, list) in onlyBackends.indexed)
            if (list.isNotEmpty)
              (runLetter(i), 'Only on ${names[i]}: ${list.map(backendTitle).join(', ')}'),
        ]);
    final hasOnly = onlyBackends.any((l) => l.isNotEmpty);

    if (tabs.isEmpty) {
      items.add(_Item(
          (ctx) => CEmptyBox(
              text: _n == 2
                  ? 'The two runs have no backend in common.'
                  : 'A has no backend in common with another run.'),
          top: 16));
      if (hasOnly) items.add(_Item((ctx) => onlyNotes(), top: 12));
      return items;
    }
    final be = tabs.contains(_backend) ? _backend! : tabs.first;
    final shared = [
      for (final l in c.lanes)
        for (final x in l.backends)
          if (x.backend == be) (l, x),
    ];
    int countOf(String name) => [
          for (final l in c.lanes)
            for (final x in l.backends)
              if (x.backend == name) x.keys.shared.length,
        ].fold(0, (a, b) => a + b);

    items.add(_Item(
        (ctx) => CTabStrip(
              scroll: !wide,
              selected: tabs.indexOf(be),
              onSelected: (i) => _set(() {
                _backend = tabs[i];
                _open.clear();
              }),
              tabs: [
                for (final n in tabs)
                  CTab(backendTitle(n),
                      count: '${countOf(n)}',
                      key: ValueKey('compare-backend:$n')),
              ],
            ),
        top: 16,
        inset: wide));
    if (hasOnly) items.add(_Item((ctx) => onlyNotes(), top: 10));

    final si = shared.isEmpty ? 0 : (_sub[be] ?? 0).clamp(0, shared.length - 1);
    if (shared.length > 1) {
      items.add(_Item(
          (ctx) => _ChipRow(
                wide: wide,
                chips: [
                  for (final (i, (l, x)) in shared.indexed)
                    CDeviceChip(
                      key: ValueKey('compare-backend-pair:$be:$i'),
                      label: '${_laneKind(l)} · ${[
                        for (final d in x.devices)
                          if (d.isNotEmpty) _devicesText(d)
                      ].join(' and ')}',
                      kind: _laneKind(l).contains(' · ') ? null : l.base.kind,
                      count: '${x.keys.shared.length}',
                      selected: i == si,
                      onTap: () => _set(() {
                        _sub[be] = i;
                        _open.clear();
                      }),
                    ),
                ],
              ),
          top: 10,
          inset: wide));
    }

    if (shared.isEmpty) {
      items.add(_Item(
          (ctx) => CEmptyBox(
              text: 'Nothing measured through ${backendTitle(be)} on a '
                  'processor of ${_n == 2 ? 'both runs' : 'two runs'}.'),
          top: 14));
    } else {
      final (lane, x) = shared[si];
      final scope = 'B:$be:${[
        for (var i = 0; i < _n; i++) lane.partner(i)?.id ?? '-'
      ].join(':')}';
      items.add(_Item(
          (ctx) => _BackendPeaks(
                backend: be,
                kind: _laneKind(lane),
                devices: [
                  for (final d in x.devices)
                    d.isEmpty ? 'Not through ${backendTitle(be)}' : _devicesText(d),
                ],
                headlines: x.headlines,
                wide: wide,
              ),
          top: 14));
      if (x.keys.shared.isEmpty) {
        items.add(_Item(
            (ctx) => CEmptyBox(
                text: _n == 2
                    ? 'Nothing both measured through ${backendTitle(be)}.'
                    : 'Nothing two runs measured through ${backendTitle(be)}.'),
            top: 16));
      } else {
        items.add(
            _columns('MEASURE', names, rowsWide: rowsWide, chevron: true));
        for (final g in keysByCategory(x.keys.shared)) {
          items.addAll(_category<ManyKey>(
            g,
            'measure',
            (r) => _keyRow(
                r, '$scope:${r.key.id}', rowsWide, (v) => v.metric.id),
            (r) => '$scope:${r.key.id}',
          ));
        }
      }
      // A shared backend's devices no lane sets side by side through it.
      String alone(String name, CompareRun run, List<DeviceRun> devices) {
        final titles = deviceTitles([for (final d in devices) d.description]);
        // A device named by its kind alone says it already.
        String kinded(String title, String kind) =>
            title.toUpperCase() == kind ? title : '$title ($kind)';
        return '$name alone, through ${backendTitle(be)}: ${[
          for (final (i, d) in devices.indexed)
            kinded(titles[i], kindLabel(deviceKind(run, d))),
        ].join(', ')}';
      }

      final lonely = [
        [for (final d in c.unpairedDevicesBase) if (d.backend == be) d],
        for (var i = 1; i < _n; i++)
          [for (final d in c.unpairedDevicesOf(i)) if (d.backend == be) d],
      ];
      if (lonely.any((l) => l.isNotEmpty)) {
        items.add(_Item(
            (ctx) => _Notes(wide: wide, column: true, notes: [
                  for (final (i, l) in lonely.indexed)
                    if (l.isNotEmpty)
                      (runLetter(i), alone(names[i], c.runs[i], l)),
                ]),
            top: 14));
      }
      final through = ', through ${backendTitle(be)}';
      final only = x.keys.only;
      items.addAll(_folds(
        scope: scope,
        label: (i) => 'Only on ${names[i]}$through',
        count: (i) => '${only[i].length}',
        has: (i) => only[i].isNotEmpty,
        rows: (i) => [
          for (final r in only[i]) _onlyRow(r, rowsWide, r.best.metric.id),
        ],
      ));
    }
    return items;
  }
}

// ── Pieces ─────────────────────────────────────────────────────────────────

/// [child] under a hairline: a row of a card after its first.
class _Ruled extends StatelessWidget {
  const _Ruled({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) => DecoratedBox(
        decoration: BoxDecoration(
          border: Border(top: BorderSide(color: CP.of(context).line)),
        ),
        child: child,
      );
}

/// One row of the processors strip: the kind, each run's processor (A's
/// first), why they are side by side, and Change.
class _StripRow extends StatelessWidget {
  const _StripRow({
    required this.kind,
    required this.names,
    required this.muted,
    required this.how,
    required this.onChange,
    this.letters,
  });

  final String kind;

  /// Each run's processor, or what stands in for none.
  final List<String> names;
  final List<bool> muted;
  final String how;
  final VoidCallback onChange;

  /// The runs [names] are of, by place; each in order where null.
  final List<int>? letters;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final name = t.body.copyWith(fontSize: 14.5, fontWeight: FontWeight.w700);
    final children = <Widget>[];
    for (final (i, n) in names.indexed) {
      if (i == 1) {
        children.add(CGlyph(CGlyphs.pair, size: 18, color: t.muted, stroke: 2));
      }
      children.add(_Badged(runLetter(letters?[i] ?? i), n,
          style: name, muted: muted[i]));
    }
    return Padding(
      padding: const EdgeInsets.fromLTRB(18, 8, 10, 8),
      child: Row(
        children: [
          CKindLabel('', text: kind, neutral: true),
          const SizedBox(width: 14),
          Expanded(
            child: Wrap(
              spacing: 10,
              runSpacing: 4,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: children,
            ),
          ),
          const SizedBox(width: 14),
          Text(how, style: t.caption.copyWith(fontSize: 12.5)),
          const SizedBox(width: 4),
          CButton(
              label: 'Change', kind: CButtonKind.quiet, onPressed: onChange),
        ],
      ),
    );
  }
}

/// A phone's lane under the lane tabs: each run's processor, why, and
/// Change.
class _PairLine extends StatelessWidget {
  const _PairLine({required this.lane, required this.onChange});

  final Lane lane;
  final VoidCallback onChange;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final name = t.body.copyWith(fontSize: 13, fontWeight: FontWeight.w700);
    return Padding(
      padding: const EdgeInsets.only(left: 8),
      child: Row(
        children: [
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                for (var i = 0; i < lane.runs.length; i++) ...[
                  _Badged(runLetter(i), lane.partner(i)?.name ?? 'None',
                      style: name,
                      muted: lane.partner(i) == null,
                      size: CBadgeSize.xs),
                  const SizedBox(height: 3),
                ],
                Text(_laneHow(lane),
                    style: t.smallMuted.copyWith(fontWeight: FontWeight.w600)),
              ],
            ),
          ),
          CButton(
              label: 'Change', kind: CButtonKind.quiet, onPressed: onChange),
        ],
      ),
    );
  }
}

/// Lines that start with a run's badge, in a row on a wide window (or
/// [column]), one under the other on a phone.
class _Notes extends StatelessWidget {
  const _Notes({required this.notes, required this.wide, this.column = false});

  final List<(String, String)> notes;
  final bool wide;
  final bool column;

  @override
  Widget build(BuildContext context) {
    final lines = [for (final (l, s) in notes) _Note(l, s, wide: wide)];
    if (wide && !column) {
      return Wrap(spacing: 20, runSpacing: 4, children: lines);
    }
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        for (final (i, l) in lines.indexed) ...[
          if (i > 0) const SizedBox(height: 4),
          l,
        ],
      ],
    );
  }
}

/// Chips that wrap on a wide window and scroll sideways on a phone.
class _ChipRow extends StatelessWidget {
  const _ChipRow({required this.chips, required this.wide});

  final List<Widget> chips;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    if (wide) return Wrap(spacing: 8, runSpacing: 8, children: chips);
    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      padding: const EdgeInsets.symmetric(horizontal: 16),
      child: Row(
        children: [
          for (final (i, c) in chips.indexed) ...[
            if (i > 0) const SizedBox(width: 6),
            ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 300), child: c),
          ],
        ],
      ),
    );
  }
}

/// A processor of one run no lane holds: its headlines alone, in a dashed
/// card.
class _UnpairedCard extends StatelessWidget {
  const _UnpairedCard({
    required this.run,
    required this.group,
    required this.index,
    required this.nothing,
    required this.catalog,
    required this.wide,
    this.onChange,
  });

  final CompareRun run;

  /// The headlines to show it by: the compare's.
  final HeadlineCatalog catalog;
  final ProcessorMeasures group;

  /// Its run's place in the compare.
  final int index;

  /// What it has nothing to pair with: `Nothing in B to pair with`.
  final String nothing;
  final bool wide;

  String get letter => runLetter(index);

  /// A phone's Change; the desktop's is in the processors strip.
  final VoidCallback? onChange;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final heads = [
      for (final h in catalog.headlines)
        if (h.appliesTo(group.kind))
          (h, group.headline(h)),
    ];
    final name = t.body.copyWith(
        fontSize: wide ? 13 : 13.5, fontWeight: FontWeight.w700);
    final head = wide
        ? Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              CKindLabel('', text: kindLabel(group.kind), neutral: true),
              const SizedBox(height: 6),
              _Badged(letter, group.name, style: name),
              const SizedBox(height: 4),
              Text(nothing, style: t.caption),
            ],
          )
        : Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Wrap(
                      spacing: 8,
                      runSpacing: 4,
                      crossAxisAlignment: WrapCrossAlignment.center,
                      children: [
                        CKindLabel('',
                            text: kindLabel(group.kind),
                            neutral: true,
                            small: true),
                        _Badged(letter, group.name,
                            style: name, size: CBadgeSize.xs),
                      ],
                    ),
                    const SizedBox(height: 4),
                    Text(nothing,
                        style: t.caption.copyWith(fontSize: 12.5)),
                  ],
                ),
              ),
              if (onChange != null)
                CButton(
                    label: 'Change',
                    kind: CButtonKind.quiet,
                    onPressed: onChange),
            ],
          );
    final rows = <Widget>[
      for (final (i, (h, v)) in heads.indexed)
        wide
            ? Container(
                margin: const EdgeInsets.only(top: 10),
                padding: const EdgeInsets.only(top: 10),
                decoration: BoxDecoration(
                  border: Border(
                      top: BorderSide(
                          color: i == 0 ? Colors.transparent : t.line)),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    _TileLabel(headlineLabel(h)),
                    const SizedBox(height: 6),
                    _Tile(
                      value: v == null
                          ? null
                          : CompareValue.of(run, v.best),
                      run: index,
                      marks: const _Marks.none(),
                      caption: v == null
                          ? 'Not measured'
                          : headCaption(CompareValue.of(run, v.best)),
                    ),
                  ],
                ),
              )
            : Padding(
                padding: const EdgeInsets.only(top: 6),
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.baseline,
                  textBaseline: TextBaseline.alphabetic,
                  children: [
                    Expanded(
                      child: Text(headlineLabel(h),
                          style: t.caption.copyWith(fontSize: 12.5)),
                    ),
                    if (v == null)
                      Text('—',
                          style: t.figure(15,
                              weight: FontWeight.w600, color: t.muted))
                    else
                      CValue(
                        value: valueText(CompareValue.of(run, v.best)).value,
                        unit: valueText(CompareValue.of(run, v.best)).unit,
                        size: 15,
                        weight: FontWeight.w600,
                        unitColor: t.ink,
                      ),
                  ],
                ),
              ),
    ];
    return CEmptyBox(
      padding: wide
          ? const EdgeInsets.fromLTRB(20, 18, 20, 16)
          : const EdgeInsets.fromLTRB(16, 14, 8, 14),
      radius: wide ? CP.rCardLarge : 22,
      center: false,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          head,
          if (wide) ...rows else
            Padding(
              padding: const EdgeInsets.only(right: 8),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: rows,
              ),
            ),
        ],
      ),
    );
  }
}

/// Each run's peaks through one backend: headline columns on a wide
/// window, one under the other on a phone.
class _BackendPeaks extends StatelessWidget {
  const _BackendPeaks({
    required this.backend,
    required this.kind,
    required this.devices,
    required this.headlines,
    required this.wide,
  });

  final String backend;
  final String kind;

  /// Each run's devices through it, as a line names them.
  final List<String> devices;
  final List<ManyHeadline> headlines;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final n = devices.length;
    final name = t.body.copyWith(
        fontSize: wide ? 13.5 : 12.5, fontWeight: FontWeight.w700);
    final title = Text('Peaks through ${backendTitle(backend)}',
        style: t.h3.copyWith(fontSize: wide ? 16 : 15));
    final head = wide
        ? Wrap(
            spacing: 12,
            runSpacing: 6,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              title,
              CKindLabel('', text: kind, neutral: true),
              for (final (i, d) in devices.indexed)
                _Badged(runLetter(i), d, style: name),
            ],
          )
        : Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Wrap(
                spacing: 8,
                runSpacing: 4,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: [
                  title,
                  CKindLabel('', text: kind, neutral: true, small: true),
                ],
              ),
              for (final (i, d) in devices.indexed) ...[
                const SizedBox(height: 4),
                _Badged(runLetter(i), d,
                    style: name, size: CBadgeSize.xs, gap: 6),
              ],
            ],
          );
    Widget column(ManyHeadline h) {
      final marks = _Marks.of(h.standing);
      String cap(CompareValue? v) => v == null ? 'Not measured' : wordsOf(v);
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _TileLabel(headlineLabel(h.headline), small: !wide),
          const SizedBox(height: 6),
          _tileSet(
            [
              for (final (i, v) in h.values.indexed)
                _Tile(
                  value: v,
                  run: i,
                  marks: marks,
                  caption: cap(v),
                  size: wide ? 23 : 20,
                ),
            ],
            labels: n == 2 ? null : [for (var i = 0; i < n; i++) ''],
            wide: wide,
          ),
        ],
      );
    }

    return CPanel(
      radius: wide ? CP.rCardLarge : 22,
      padding: wide
          ? const EdgeInsets.fromLTRB(20, 18, 20, 16)
          : const EdgeInsets.fromLTRB(16, 14, 16, 12),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          head,
          const SizedBox(height: 12),
          if (headlines.isEmpty)
            Text('No headline measured through ${backendTitle(backend)}.',
                style: t.caption)
          else if (wide)
            _Grid(
              minWidth: n == 2 ? 280 : 360,
              gap: 16,
              runGap: 12,
              children: [for (final h in headlines) column(h)],
            )
          else
            for (final (i, h) in headlines.indexed)
              Container(
                padding: EdgeInsets.only(top: i == 0 ? 0 : 8),
                margin: EdgeInsets.only(top: i == 0 ? 0 : 8),
                decoration: BoxDecoration(
                  border: Border(
                      top: BorderSide(
                          color: i == 0 ? Colors.transparent : t.line)),
                ),
                child: column(h),
              ),
        ],
      ),
    );
  }
}
