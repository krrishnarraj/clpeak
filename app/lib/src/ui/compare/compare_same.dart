part of 'compare_screen.dart';

// One machine several times: each processor's headlines in each run, then
// every reading two or more runs took, backend by backend and device by
// device.  No processors strip -- every processor is its own partner.  The
// readings, the best one marked with how far it leads the next.

const _sameHeadNote = "Each processor's peaks in each run. Where they came "
    'from different tests, they are not like for like.';

/// A device two or more runs saw, and the lane of processors it is a view
/// of.
typedef _SameDevice = ({Lane lane, ManyDevice device});

extension _Same on _CompareScreenState {
  /// Every device another run saw too, by backend in A's run order, each
  /// backend's in A's order.
  Map<String, List<_SameDevice>> _sameDevices() {
    final runs = _c.base.document.runs;
    final out = <String, List<_SameDevice>>{
      for (final r in runs) r.backend: [],
    };
    for (final l in _c.lanes) {
      for (final d in l.devices) {
        out.putIfAbsent(d.backend, () => []).add((lane: l, device: d));
      }
    }
    for (final list in out.values) {
      list.sort((x, y) =>
          runs.indexOf(x.device.base).compareTo(runs.indexOf(y.device.base)));
    }
    out.removeWhere((_, list) => list.isEmpty);
    return out;
  }

  List<_Item> _sameItems({required bool wide, required bool rowsWide}) {
    final c = _c;
    final whens = sideLabels(c.runs);
    final items = <_Item>[];
    final inAll = _n == 2 ? 'in both runs' : 'in two or more runs';

    Widget card(Lane l) => _HeadCard(
          kind: kindLabel(l.base.kind),
          title: l.base.name,
          labels: whens,
          headlines: l.headlines,
          runs: _n,
          sameMode: true,
          wide: wide,
        );
    if (wide) {
      items
        ..add(_Item(
            (ctx) =>
                const CSectionHeader(title: 'Headlines', note: _sameHeadNote),
            top: 34))
        ..add(_Item(
            (ctx) => _Grid(
                minWidth: _n == 2 ? 320 : 420,
                children: [for (final l in c.lanes) card(l)]),
            top: 12));
    } else {
      for (final (i, l) in c.lanes.indexed) {
        items.add(_Item((ctx) => card(l), top: i == 0 ? 16 : 12));
      }
    }

    final byBackend = _sameDevices();
    final total = [
      for (final list in byBackend.values)
        for (final d in list) d.device.readings.length,
    ].fold(0, (a, b) => a + b);
    items.addAll(_detailHead(
      title: 'Reading by reading',
      note: '${plural(total, 'reading')} $inAll, by backend and device',
      phoneNote: '${plural(total, 'reading')} $inAll',
      wide: wide,
      cross: false,
    ));
    if (byBackend.isEmpty) {
      items.add(_Item(
          (ctx) => CEmptyBox(
              text: _n == 2
                  ? 'No reading was taken in both runs.'
                  : 'No reading was taken in two runs.'),
          top: 16));
      return items;
    }

    final names = byBackend.keys.toList();
    final be = names.contains(_backend) ? _backend! : names.first;
    final devices = byBackend[be]!;
    int countOf(String name) => byBackend[name]!
        .fold(0, (n, d) => n + d.device.readings.length);
    items.add(_Item(
        (ctx) => CTabStrip(
              scroll: !wide,
              selected: names.indexOf(be),
              onSelected: (i) => _set(() => _backend = names[i]),
              tabs: [
                for (final n in names)
                  CTab(backendTitle(n),
                      count: '${countOf(n)}',
                      key: ValueKey('compare-backend:$n')),
              ],
            ),
        top: 16,
        inset: wide));

    // What one run alone has: a backend, named whole, or a device of one --
    // under its backend's tab, or under every tab where that backend, which
    // another run has too, has none, so no device is ever out of sight.
    final shared = c.backends;
    bool shown(DeviceRun d) =>
        d.backend == be ||
        (!byBackend.containsKey(d.backend) && shared.contains(d.backend));
    final only = [
      [
        ...c.backendsOnlyBase.map(backendTitle),
        for (final l in c.lanes)
          for (final d in l.devicesOnlyBase)
            if (shown(d)) '${d.device} (${backendTitle(d.backend)})',
      ],
      for (var i = 1; i < _n; i++)
        [
          ...c.backendsOnlyOf(i).map(backendTitle),
          for (final l in c.lanes)
            for (final d in l.devicesOnlyOf(i))
              if (shown(d)) '${d.device} (${backendTitle(d.backend)})',
        ],
    ];
    if (only.any((l) => l.isNotEmpty)) {
      items.add(_Item(
          (ctx) => _Notes(wide: wide, notes: [
                for (final (i, l) in only.indexed)
                  if (l.isNotEmpty)
                    (runLetter(i), 'Only in the ${whens[i]} run: ${l.join(', ')}'),
              ]),
          top: 10));
    }

    final si = (_sub[be] ?? 0).clamp(0, devices.length - 1);
    String chipName(ManyDevice d) =>
        d.occurrence == 0 ? d.name : '${d.name} (${d.occurrence + 1})';
    if (devices.length > 1) {
      items.add(_Item(
          (ctx) => _ChipRow(
                wide: wide,
                chips: [
                  for (final (i, d) in devices.indexed)
                    CDeviceChip(
                      key: ValueKey('compare-device:$be:$i'),
                      label: chipName(d.device),
                      kind: d.lane.base.kind,
                      count: '${d.device.readings.length}',
                      selected: i == si,
                      onTap: () => _set(() => _sub[be] = i),
                    ),
                ],
              ),
          top: 10,
          inset: wide));
    }

    final (:lane, :device) = devices[si];
    final platform = device.base.platform;
    items.add(_Item(
        (ctx) => CSectionHeader(
              title: chipName(device),
              note: [
                kindLabel(lane.base.kind),
                if (platform.isNotEmpty && platform != be) platform,
                for (var i = 1; i < _n; i++)
                  if (device.deviceOf(i) case final d?
                      when d.device != device.name)
                    '${d.device} in the ${whens[i]} run',
                '${plural(device.readings.length, 'reading')} $inAll',
              ].join(' · '),
              level: 3,
            ),
        top: 18));

    final scope = 'S:$be:${device.name}:${device.occurrence}';
    if (device.readings.isNotEmpty) {
      items.add(_columns('READING', whens, rowsWide: rowsWide, chevron: false));
      // The readings, test by test, in one card: a head per test, then its
      // readings, each a slice of the card so the list stays lazy.
      final tests = <List<ManyReading>>[];
      for (final r in device.readings) {
        if (tests.isEmpty || tests.last.first.testKey != r.testKey) {
          tests.add([]);
        }
        tests.last.add(r);
      }
      for (final (gi, rows) in tests.indexed) {
        final test = rows.first.test;
        items.add(_Item(
            (ctx) => _Slice(
                  first: gi == 0,
                  child: _TestHead(
                    title: test.title.isNotEmpty ? test.title : test.key,
                    count: plural(rows.length, 'reading'),
                    wide: rowsWide,
                  ),
                ),
            top: gi == 0 ? 8 : 0,
            key: ValueKey('$scope:${test.key}:$gi')));
        for (final (ri, r) in rows.indexed) {
          final end = ri == rows.length - 1;
          items.add(_Item(
              (ctx) => _Slice(
                    rule: false,
                    last: end && gi == tests.length - 1,
                    child: _ReadingRow(
                        reading: r, wide: rowsWide, end: end),
                  ),
              key: ValueKey('$scope:${r.testKey}:${r.readingId}')));
        }
      }
    }

    // Per test, how many readings only one run took.
    List<(String, int)> byTest(List<CompareValue> values) {
      final out = <(String, int)>[];
      String? last;
      for (final v in values) {
        if (v.test.key != last) {
          last = v.test.key;
          out.add((v.test.title.isNotEmpty ? v.test.title : v.test.key, 0));
        }
        out.last = (out.last.$1, out.last.$2 + 1);
      }
      return out;
    }

    List<Widget> rowsOf(List<CompareValue> values) => [
          for (final (title, n) in byTest(values))
            _OnlyRow(
              label: title,
              words: '',
              value: '$n',
              unit: n == 1 ? 'reading' : 'readings',
              caption: '',
              wide: rowsWide,
            ),
        ];
    items.addAll(_folds(
      scope: scope,
      label: (i) => 'Only in the ${whens[i]} run',
      count: (i) => plural(device.only[i].length, 'reading'),
      has: (i) => device.only[i].isNotEmpty,
      rows: (i) => rowsOf(device.only[i]),
    ));
    return items;
  }
}

/// A test's head in the reading-by-reading card: its title and how many
/// readings both runs took of it.
class _TestHead extends StatelessWidget {
  const _TestHead(
      {required this.title, required this.count, required this.wide});

  final String title;
  final String count;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Padding(
      padding: wide
          ? const EdgeInsets.fromLTRB(18, 12, 18, 4)
          : const EdgeInsets.fromLTRB(16, 11, 16, 2),
      child: Wrap(
        spacing: wide ? 10 : 8,
        runSpacing: 2,
        crossAxisAlignment: WrapCrossAlignment.end,
        children: [
          Text(title,
              style: t.body.copyWith(
                  fontSize: wide ? 14 : 13, fontWeight: FontWeight.w800)),
          Text(count,
              style: t.caption.copyWith(fontSize: wide ? 12.5 : 11.5)),
        ],
      ),
    );
  }
}

/// One reading two or more runs took: its id and each run's value, the
/// best one marked -- or, measured two ways, none.
class _ReadingRow extends StatelessWidget {
  const _ReadingRow(
      {required this.reading, required this.wide, required this.end});

  final ManyReading reading;
  final bool wide;

  /// The last of its test's, with the test's bottom margin under it.
  final bool end;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final r = reading;
    final marks = _Marks.of(r.standing);
    Widget cell(CompareValue? v, int run) {
      if (v == null) {
        return Text('—',
            style: t.figure(wide ? 16 : 15,
                weight: FontWeight.w500, color: t.muted));
      }
      final text = valueText(v);
      // Loose, so the tint hugs the number rather than filling the column.
      return Align(
        alignment: Alignment.centerLeft,
        child: _withLead(
          CValue(
            value: text.value,
            unit: text.unit,
            size: wide ? 16 : 15,
            weight: marks.weight(run),
            unitColor: t.ink,
            highlight: marks.on(run) ? t.run(runLetter(run)).tint : null,
            padded: true,
          ),
          marks.leadOn(run),
          run,
          small: true,
        ),
      );
    }

    final label = Wrap(
      spacing: wide ? 10 : 8,
      runSpacing: 2,
      crossAxisAlignment: WrapCrossAlignment.end,
      children: [
        Text(r.readingId,
            style: t.caption.copyWith(
                fontSize: wide ? 13.5 : 12.5, fontWeight: FontWeight.w600)),
        if (r.standing.methodChanged)
          Text('method changed: not compared',
              style: t.caption.copyWith(
                  fontSize: wide ? 12.5 : 12, fontStyle: FontStyle.italic)),
      ],
    );
    final cells = _Cells(
      wide: wide,
      column: _valueColumn(r.values.length),
      cells: [for (final (i, v) in r.values.indexed) cell(v, i)],
    );
    if (wide) {
      return Padding(
        padding: EdgeInsets.fromLTRB(18, 4, 18, end ? 12 : 4),
        child: Row(
          children: [
            Expanded(child: label),
            const SizedBox(width: 16),
            cells,
          ],
        ),
      );
    }
    return Padding(
      padding: EdgeInsets.fromLTRB(16, 5, 16, end ? 13 : 5),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [label, const SizedBox(height: 3), cells],
      ),
    );
  }
}
