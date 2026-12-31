part of 'compare_screen.dart';

// One machine several times: each processor's headlines in each run, then
// every reading, backend by backend and device by device.  No processors
// strip -- every processor is its own partner.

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

    Widget card(Lane l) => _HeadCard(
          kind: kindLabel(l.base.kind),
          title: l.base.name,
          labels: whens,
          headlines: l.table.headlines,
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
    final counts = sharedText([
      for (final list in byBackend.values)
        for (final d in list) ...d.device.readings,
    ], 'reading', _n);
    items.addAll(_detailHead(
      title: 'Reading by reading',
      note: '$counts, by backend and device',
      phoneNote: counts,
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
            if (shown(d)) '${d.device} (${throughText(d)})',
      ],
      for (var i = 1; i < _n; i++)
        [
          ...c.backendsOnlyOf(i).map(backendTitle),
          for (final l in c.lanes)
            for (final d in l.devicesOnlyOf(i))
              if (shown(d)) '${d.device} (${throughText(d)})',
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
    final titles =
        deviceTitles([for (final d in devices) d.device.base.description]);
    if (devices.length > 1) {
      items.add(_Item(
          (ctx) => _ChipRow(
                wide: wide,
                chips: [
                  for (final (i, d) in devices.indexed)
                    CDeviceChip(
                      key: ValueKey('compare-device:$be:$i'),
                      label: titles[i],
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
              title: titles[si],
              note: [
                kindLabel(lane.base.kind),
                if (platform.isNotEmpty && platform != be) platform,
                for (var i = 1; i < _n; i++)
                  if (device.deviceOf(i) case final d?
                      when d.device != device.name)
                    '${d.device} in the ${whens[i]} run',
                sharedText(device.readings, 'reading', _n),
              ].join(' · '),
              level: 3,
            ),
        top: 18));

    final scope = 'S:${device.base.key}';
    if (device.readings.isNotEmpty) {
      items.add(_columns(whens, rowsWide: rowsWide, chevron: false));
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
                      reading: r,
                      cells: _cells(r,
                          wide: rowsWide,
                          size: rowsWide ? 16 : 15,
                          stars: (run, v) => [
                                for (final h in lane.table.headlinesAt(run, v))
                                  if (_likeForLike(h)) h,
                              ]),
                      wide: rowsWide,
                      end: end,
                    ),
                  ),
              key: ValueKey('$scope:${r.testKey}:${r.readingId}')));
        }
      }
    }

    return items;
  }
}

/// A test's head in the reading-by-reading card: its title and how many
/// readings there are of it.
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

/// One reading: its id and each run's value ([cells]).
class _ReadingRow extends StatelessWidget {
  const _ReadingRow(
      {required this.reading,
      required this.cells,
      required this.wide,
      required this.end});

  final ManyReading reading;
  final Widget cells;
  final bool wide;

  /// The last of its test's, with the test's bottom margin under it.
  final bool end;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final r = reading;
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
