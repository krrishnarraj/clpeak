part of 'compare_screen.dart';

// What the page is laid out on -- its lazily built list, cards in columns, a
// slice of a card per row -- and the rows themselves: a measure's, and the
// folds of what one run alone has.

/// One entry of the screen's lazily built list: [top] above it, the page's
/// side gutters unless [inset] is false.
class _Item {
  _Item(this.build, {this.top = 0, this.inset = true, this.key});

  final WidgetBuilder build;
  final double top;
  final bool inset;

  /// Keys a row, so a stateful one (a fold) never takes over another's
  /// state when a tab changes what sits at its index.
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

/// The value columns' heads above a list: what the rows are, then each
/// run.
class _ColumnHead extends StatelessWidget {
  const _ColumnHead({
    required this.label,
    required this.labels,
    required this.wide,
    required this.chevron,
    required this.column,
  });

  final String label;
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
          Expanded(child: Text(label, style: style)),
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

/// A measure two or more runs have: what it is, each run's value, and on
/// a tap where each came from.
class _MeasureRow extends StatelessWidget {
  const _MeasureRow({
    required this.label,
    required this.words,
    required this.values,
    required this.standing,
    required this.captions,
    required this.open,
    required this.onToggle,
    required this.wide,
    this.peaks,
    this.gaps = true,
  });

  final String label;
  final String words;

  /// The headline each value is, starred ([_Star]); empty where it is none.
  final List<String>? peaks;

  /// Values one under the other say where there is none, too.
  final bool gaps;
  final List<CompareValue?> values;
  final Standing standing;
  final List<String> captions;
  final bool open;
  final VoidCallback onToggle;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final marks = _Marks.of(standing);
    final size = wide ? 17.0 : 16.0;
    final what = Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        Text(label,
            style: t.label.copyWith(fontSize: wide ? 14.5 : 14, height: 1.3)),
        if (words.isNotEmpty)
          Text(words, style: t.caption.copyWith(fontSize: wide ? 12.5 : 12)),
        if (standing.methodChanged)
          Text(
            wide
                ? 'Method changed between the runs: not compared'
                : 'Method changed: not compared',
            style: t.caption.copyWith(
                fontSize: wide ? 12.5 : 12, fontStyle: FontStyle.italic),
          ),
      ],
    );
    final cells = _Cells(
      wide: wide,
      column: _valueColumn(values.length),
      cells: [
        for (final (i, v) in values.indexed)
          if (v == null && !gaps && !wide && values.length > 2)
            null
          else
            _ValueCell(
                value: v,
                run: i,
                marks: marks,
                caption: v == null ? '' : captions[i],
                peak: peaks?[i] ?? '',
                size: size),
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
              children: [
                for (final (i, v) in values.indexed)
                  if (v != null) ...[
                    if (i > 0) const SizedBox(height: 7),
                    _Badged(runLetter(i), sourceOf(v),
                        size: CBadgeSize.xs,
                        gap: 10,
                        style: t.body.copyWith(fontSize: wide ? 13 : 12)),
                  ],
              ],
            ),
          ),
      ],
    );
  }
}

/// A row of a fold: a measure, or a test, only one side has.
class _OnlyRow extends StatelessWidget {
  const _OnlyRow({
    required this.label,
    required this.words,
    required this.value,
    required this.unit,
    required this.caption,
    required this.wide,
  });

  final String label;
  final String words;
  final String value;
  final String unit;
  final String caption;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final number = CValue(
      value: value,
      unit: unit,
      size: wide ? 15 : 14,
      weight: FontWeight.w600,
      unitColor: t.ink,
    );
    final what = [
      Text(label,
          style: t.body.copyWith(
              fontSize: wide ? 14 : 13, fontWeight: FontWeight.w600)),
      if (words.isNotEmpty)
        Text(words, style: t.caption.copyWith(fontSize: wide ? 12.5 : 11.5)),
    ];
    if (wide) {
      return Padding(
        padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 10),
        child: Row(
          children: [
            Expanded(
              child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: what),
            ),
            const SizedBox(width: 16),
            number,
            const SizedBox(width: 16),
            SizedBox(
              width: 110,
              child: Text(caption,
                  style: t.caption.copyWith(fontSize: 12.5)),
            ),
          ],
        ),
      );
    }
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 9),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          ...what,
          const SizedBox(height: 2),
          Row(
            children: [
              number,
              const SizedBox(width: 8),
              Flexible(
                child: Text(caption,
                    style: t.caption.copyWith(fontSize: 11.5)),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

/// What a fold opens on: its rows in a dashed card.
class _FoldList extends StatelessWidget {
  const _FoldList({required this.rows});

  final List<Widget> rows;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return CEmptyBox(
      padding: EdgeInsets.zero,
      radius: _Slice.radius,
      center: false,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          for (final (i, r) in rows.indexed)
            Container(
              decoration: i == 0
                  ? null
                  : BoxDecoration(
                      border: Border(top: BorderSide(color: t.line))),
              child: r,
            ),
        ],
      ),
    );
  }
}

/// A fold for what only one side has: its badge, its label and how many.
Widget _fold({
  required Key key,
  required String letter,
  required String label,
  required String count,
  required List<Widget> rows,
}) =>
    CFold(
      key: key,
      label: label,
      count: count,
      leading: CLetterBadge(letter, size: CBadgeSize.sm),
      child: _FoldList(rows: rows),
    );

/// [items] as the screen's lazily built list, [pad] at the page's sides.
Widget _itemList(List<_Item> items, double pad) => ListView.builder(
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

/// A fold per run, or backend, of what it alone has, under a list, each
/// only where it has any: [label] and [count] name it, [rows] build its
/// rows when opened.
List<_Item> _folds(
  int n, {
  required String scope,
  required String Function(int run) label,
  required String Function(int run) count,
  required List<Widget> Function(int run) rows,
  required bool Function(int run) has,
}) {
  final out = <_Item>[];
  for (var i = 0; i < n; i++) {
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

/// A fold's row for a measure one run, or backend, alone has.
Widget _onlyMeasure(MeasureRow r, bool rowsWide, String caption) {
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
