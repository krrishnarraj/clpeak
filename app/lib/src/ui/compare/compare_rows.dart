part of 'compare_screen.dart';

// What both compares are laid out on: the page and its lazily built list, the
// table of measures ([_ComparePage]), cards in columns, a slice of a card
// per row.

/// The page of a compare of several columns -- runs, or one run's backends --
/// and its table of measures, whose rows open on a tap.
mixin _ComparePage<T extends StatefulWidget> on State<T> {
  /// The rows tapped open, by key.
  final _open = <String>{};

  /// How many columns there are.
  int get _n;

  /// The page, top to bottom; [rowsWide] where its content has room for the
  /// rows' values in columns of their own.
  List<_Item> _items({required bool wide, required bool rowsWide});

  @override
  Widget build(BuildContext context) {
    final wide = cIsWide(context);
    final pad = wide ? 34.0 : 16.0;
    return Scaffold(
      backgroundColor: CP.of(context).ground,
      body: SafeArea(
        child: LayoutBuilder(builder: (context, box) {
          final items = _items(
              wide: wide, rowsWide: box.maxWidth - 2 * pad >= _rowsWideAt(_n));
          // Only the column labels stay in sight. Let Flutter measure them
          // as they wrap, and keep the lists on either side lazy.
          final head = items.indexWhere((item) => item.pinned);
          Widget rows(int start, int end) => SliverList.builder(
                itemCount: end - start,
                itemBuilder: (context, i) => items[start + i].row(context, pad),
              );
          return CustomScrollView(
            key: const ValueKey('compare-list'),
            slivers: [
              rows(0, head < 0 ? items.length : head),
              if (head >= 0) ...[
                PinnedHeaderSliver(
                  child: ColoredBox(
                    key: const ValueKey('compare-columns'),
                    color: CP.of(context).ground,
                    child: Padding(
                      padding: const EdgeInsets.only(bottom: 8),
                      child: items[head].row(context, pad),
                    ),
                  ),
                ),
                rows(head + 1, items.length),
              ],
              const SliverToBoxAdapter(child: SizedBox(height: 48)),
            ],
          );
        }),
      ),
    );
  }

  /// The value columns' heads above a list of rows.
  _Item _columns(List<String> names,
          {required bool rowsWide, bool chevron = true}) =>
      _Item(
          (context) => _ColumnHead(
                labels: names,
                wide: rowsWide,
                chevron: chevron,
                column: _valueColumn(_n),
              ),
          pinned: true,
          top: 8);

  /// Every measure of [table], a card per category, its columns [names].
  /// [scope] tells its rows from another table's.  [caption] is said under a
  /// value; without one, values that stand one under the other are named
  /// there, and need no heads above.
  List<_Item> _measures(CompareTable table,
      {required String scope,
      required List<String> names,
      required bool rowsWide,
      String Function(CompareValue v)? caption}) {
    if (table.keys.isEmpty) {
      return [
        _Item((context) => const CEmptyBox(text: 'Nothing measured here.'),
            top: 16),
      ];
    }
    final named = caption == null && !rowsWide && _n > 2;
    return [
      if (!named) _columns(names, rowsWide: rowsWide),
      for (final rows in table.byCategory) ...[
        _Item(
            (context) => CSectionHeader(
                  title: rows.first.category.label,
                  note: plural(rows.length, 'measure'),
                  level: 3,
                ),
            top: 18),
        for (final (i, r) in rows.indexed)
          _Item(
            (context) {
              final key = '$scope:${r.key.id}';
              return _Slice(
                first: i == 0,
                last: i == rows.length - 1,
                child: _MeasureRow(
                  row: r,
                  cells: _cells(r,
                      wide: rowsWide,
                      size: rowsWide ? 17 : 16,
                      stars: table.headlinesAt,
                      caption: (run, v) =>
                          named ? names[run] : caption?.call(v) ?? ''),
                  open: _open.contains(key),
                  onToggle: () => setState(() {
                    if (!_open.remove(key)) _open.add(key);
                  }),
                  wide: rowsWide,
                ),
              );
            },
            top: i == 0 ? 8 : 0,
            key: ValueKey('$scope:${r.key.id}'),
          ),
      ],
    ];
  }
}

/// One entry of the screen's lazily built list: [top] above it, the page's
/// side gutters unless [inset] is false.
class _Item {
  _Item(this.build,
      {this.top = 0, this.inset = true, this.pinned = false, this.key});

  final WidgetBuilder build;
  final double top;
  final bool inset;
  final bool pinned;

  Widget row(BuildContext context, double pad) => Padding(
        key: key,
        padding: EdgeInsets.fromLTRB(inset ? pad : 0, top, inset ? pad : 0, 0),
        child: build(context),
      );

  /// Keys a row, so it never takes over another's state when a tab changes
  /// what sits at its index.
  final Key? key;
}

/// A part of a card: one row of a list built lazily, which draws its own
/// share of the card's edge -- the rounded top on the [first], the rounded
/// bottom on the [last], the sides on all, and a hairline above every row
/// but the first where [rule] says.
class _Slice extends StatelessWidget {
  const _Slice({
    required this.child,
    this.first = false,
    this.last = false,
    this.rule = true,
  });

  final Widget child;
  final bool first;
  final bool last;
  final bool rule;

  static const radius = 22.0;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    const r = Radius.circular(radius);
    Widget body = ColoredBox(color: t.surface, child: child);
    if (first || last) {
      body = ClipRRect(
        borderRadius: BorderRadius.vertical(
          top: first ? r : Radius.zero,
          bottom: last ? r : Radius.zero,
        ),
        child: body,
      );
    }
    return CustomPaint(
      foregroundPainter: _SliceEdge(
        color: t.line,
        first: first,
        last: last,
        rule: rule && !first,
      ),
      child: body,
    );
  }
}

class _SliceEdge extends CustomPainter {
  const _SliceEdge({
    required this.color,
    required this.first,
    required this.last,
    required this.rule,
  });

  final Color color;
  final bool first;
  final bool last;
  final bool rule;

  @override
  void paint(Canvas canvas, Size size) {
    const r = _Slice.radius;
    final paint = Paint()
      ..color = color
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1;
    canvas.save();
    canvas.clipRect(Offset.zero & size);
    // The card's outline, its rounding pushed past the ends this slice does
    // not have, so only its sides show there.
    final outline = Rect.fromLTRB(0, first ? 0 : -r - 2, size.width,
        last ? size.height : size.height + r + 2);
    canvas.drawRRect(
        RRect.fromRectAndRadius(outline.deflate(0.5), const Radius.circular(r)),
        paint);
    if (rule) canvas.drawLine(const Offset(0, 0.5), Offset(size.width, 0.5), paint);
    canvas.restore();
  }

  @override
  bool shouldRepaint(_SliceEdge old) =>
      old.color != color ||
      old.first != first ||
      old.last != last ||
      old.rule != rule;
}

/// A line under a heading that starts with a run's badge: "Only on
/// MacBook Pro: Metal, Core ML".
class _Note extends StatelessWidget {
  const _Note(this.letter, this.text, {required this.wide});

  final String letter;
  final String text;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Padding(
      padding: EdgeInsets.symmetric(horizontal: wide ? 6 : 8),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.only(top: 1),
            child: CLetterBadge(letter, size: CBadgeSize.xs),
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Text(text,
                style: t.caption
                    .copyWith(fontSize: wide ? 13 : 12, height: 1.45)),
          ),
        ],
      ),
    );
  }
}

/// The value columns' heads above a list: each run.
class _ColumnHead extends StatelessWidget {
  const _ColumnHead({
    required this.labels,
    required this.wide,
    required this.chevron,
    required this.column,
  });

  final List<String> labels;
  final bool wide;

  /// Leave the rows' chevron its column.
  final bool chevron;

  /// A value column's width on a wide row.
  final double column;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final style = t.caps.copyWith(
      fontSize: wide ? 11.5 : 11,
      fontWeight: FontWeight.w700,
      letterSpacing: wide ? 11.5 * 0.08 : 11 * 0.06,
    );
    Widget side(int run, String text) => Row(
          children: [
            CLetterBadge(runLetter(run), size: CBadgeSize.xs),
            const SizedBox(width: 7),
            Expanded(
              // Two lines: what tells two of one backend apart is the tail
              // (`ONNX Runtime · OpenVINO`).
              child: Text(text,
                  style: style, maxLines: 2, overflow: TextOverflow.ellipsis),
            ),
          ],
        );
    if (!wide) {
      final pad = EdgeInsets.fromLTRB(17, 0, chevron ? 39 : 17, 0);
      if (labels.length > 2) {
        // Each row puts its badges beside its values: say what each is.
        return Padding(
          padding: pad,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              for (final (i, l) in labels.indexed)
                Padding(
                  padding: EdgeInsets.only(top: i == 0 ? 0 : 4),
                  child: side(i, l),
                ),
            ],
          ),
        );
      }
      return Padding(
        padding: pad,
        child: Row(
          children: [
            for (final (i, l) in labels.indexed) ...[
              if (i > 0) const SizedBox(width: 10),
              Expanded(child: side(i, l)),
            ],
          ],
        ),
      );
    }
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 19),
      child: Row(
        children: [
          const Spacer(),
          for (final (i, l) in labels.indexed) ...[
            const SizedBox(width: 16),
            SizedBox(width: column, child: side(i, l)),
          ],
          if (chevron) const SizedBox(width: 16 + 18),
        ],
      ),
    );
  }
}

/// A value column's width on a wide row of [runs] runs.
double _valueColumn(int runs) => runs <= 2 ? 170 : (runs == 3 ? 160 : 140);

/// The narrowest content that sets [runs] runs' values in columns of their
/// own: each with its gap, the row's padding and chevron (70), and a label
/// that still reads.  Four fit the app's default window.
double _rowsWideAt(int runs) => runs * (_valueColumn(runs) + 16) + 70 + 180;

/// Cards in columns at least [minWidth] wide, as many as fit, each row as
/// tall as its tallest.
class _Grid extends StatelessWidget {
  const _Grid({
    required this.children,
    required this.minWidth,
    this.gap = 16,
    this.runGap = 16,
  });

  final List<Widget> children;
  final double minWidth;
  final double gap;
  final double runGap;

  @override
  Widget build(BuildContext context) {
    if (children.isEmpty) return const SizedBox.shrink();
    return LayoutBuilder(builder: (context, box) {
      final fit = math.max(
          1,
          ((box.maxWidth + gap) / (math.min(minWidth, box.maxWidth) + gap))
              .floor());
      final cols = math.min(fit, children.length);
      final rows = <Widget>[];
      for (var i = 0; i < children.length; i += cols) {
        if (rows.isNotEmpty) rows.add(SizedBox(height: runGap));
        if (cols == 1) {
          rows.add(children[i]);
          continue;
        }
        rows.add(IntrinsicHeight(
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              for (var j = 0; j < cols; j++) ...[
                if (j > 0) SizedBox(width: gap),
                Expanded(
                  child: i + j < children.length
                      ? children[i + j]
                      : const SizedBox.shrink(),
                ),
              ],
            ],
          ),
        ));
      }
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: rows,
      );
    });
  }
}

/// A measure: what it is, each run's value ([cells]), and on a tap where
/// each came from.
class _MeasureRow extends StatelessWidget {
  const _MeasureRow({
    required this.row,
    required this.cells,
    required this.open,
    required this.onToggle,
    required this.wide,
  });

  final ManyKey row;
  final Widget cells;
  final bool open;
  final VoidCallback onToggle;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final small = t.caption.copyWith(fontSize: wide ? 12.5 : 12);
    final words = row.label.join(' · ');
    final what = Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        Text(familyTitle(row.key.family),
            style: t.label.copyWith(fontSize: wide ? 14.5 : 14, height: 1.3)),
        if (words.isNotEmpty) Text(words, style: small),
        if (row.standing.methodChanged)
          Text(
            wide
                ? 'Method changed between the runs: not compared'
                : 'Method changed: not compared',
            style: small.copyWith(fontStyle: FontStyle.italic),
          ),
      ],
    );
    final chevron = Transform.rotate(
      angle: open ? math.pi : 0,
      child: CGlyph(CGlyphs.chevronDown, size: 18, color: t.muted, stroke: 2.2),
    );
    final head = wide
        ? Row(
            children: [
              Expanded(child: what),
              const SizedBox(width: 16),
              cells,
              const SizedBox(width: 16),
              chevron,
            ],
          )
        : Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [what, const SizedBox(height: 6), cells],
                ),
              ),
              const SizedBox(width: 8),
              chevron,
            ],
          );
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        CTap(
          onTap: onToggle,
          expanded: open,
          insetFocus: true,
          focusRadius: BorderRadius.zero,
          builder: (context, hovered, pressed) => Container(
            constraints: BoxConstraints(minHeight: wide ? 60 : 0),
            color: hovered || pressed ? cWash(t, t.surface) : t.surface,
            padding: wide
                ? const EdgeInsets.symmetric(horizontal: 18, vertical: 10)
                : const EdgeInsets.fromLTRB(16, 11, 12, 12),
            child: head,
          ),
        ),
        if (open)
          Container(
            margin: wide
                ? const EdgeInsets.fromLTRB(14, 0, 14, 14)
                : const EdgeInsets.fromLTRB(10, 0, 10, 12),
            padding: wide
                ? const EdgeInsets.fromLTRB(16, 12, 16, 12)
                : const EdgeInsets.fromLTRB(12, 10, 12, 10),
            decoration: BoxDecoration(
              color: t.well,
              borderRadius: BorderRadius.circular(wide ? CP.rRow : 14),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              spacing: 7,
              children: [
                for (final (i, v) in row.values.indexed)
                  if (v != null)
                    _Badged(runLetter(i), sourceOf(v),
                        size: CBadgeSize.xs,
                        gap: 10,
                        style: t.body.copyWith(fontSize: wide ? 13 : 12)),
              ],
            ),
          ),
      ],
    );
  }
}
