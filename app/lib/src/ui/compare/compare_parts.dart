part of 'compare_screen.dart';

// The compare's own pieces.  Built here rather than in the kit because only
// the compare uses them (yet): a slice of a card for lazily built rows, the
// value cell and tile of a verdict, the run cards and their swap button.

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

/// A hover wash over [over], as the kit's controls use.
Color _wash(CP t, Color over) =>
    Color.alphaBlend(t.surface2.withValues(alpha: t.isDark ? 0.7 : 0.6), over);

/// How a row's values are set ([Standing]): the best one bold on its run's
/// tint with how far it leads the next best, the others light.  Where the
/// best two read the same, were measured another way, or are not like for
/// like ([comparable]), none is marked.
class _Marks {
  const _Marks._(this.winner, this.lead);

  /// One run's value alone: nothing to mark.
  const _Marks.none()
      : winner = null,
        lead = null;

  factory _Marks.of(Standing? s, {bool comparable = true}) =>
      s == null || !comparable || s.winner == null
          ? const _Marks.none()
          : _Marks._(s.winner, s.lead);

  final int? winner;
  final double? lead;

  bool on(int run) => winner == run;

  FontWeight weight(int run) => winner == null
      ? FontWeight.w600
      : (winner == run ? FontWeight.w800 : FontWeight.w500);

  /// The pill beside [run]'s value: its lead where it is the best; null
  /// elsewhere, and where a value is not above zero (no ratio).
  String? leadOn(int run) =>
      on(run) && lead != null ? leadText(lead!) : null;
}

/// How far the best value leads the next best (`+18%`), in a small pill on
/// its run's colour beside the number.
class _Lead extends StatelessWidget {
  const _Lead(this.text, {required this.run, this.small = false});

  final String text;
  final int run;
  final bool small;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final hue = t.run(runLetter(run));
    return Container(
      key: const ValueKey('compare-lead'),
      padding: EdgeInsets.symmetric(horizontal: small ? 6 : 7, vertical: 2),
      decoration: BoxDecoration(
        color: hue.fill,
        borderRadius: BorderRadius.circular(CP.rPill),
      ),
      child: Text(text,
          style: t.small.copyWith(
            fontSize: small ? 10.5 : 11.5,
            fontWeight: FontWeight.w800,
            height: 1.25,
            color: hue.onFill,
            fontFeatures: const [FontFeature.tabularFigures()],
          )),
    );
  }
}

/// A number, and beside it its lead where it has one, wrapping under it in
/// a narrow column.
Widget _withLead(Widget number, String? lead, int run, {bool small = false}) =>
    lead == null
        ? number
        : Wrap(
            spacing: 6,
            runSpacing: 3,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [number, _Lead(lead, run: run, small: small)],
          );

/// Each run's cell of a row: in value columns of [column] on a wide row; on
/// a narrow one, two side by side, or more one under the other, each behind
/// its run's badge.
class _Cells extends StatelessWidget {
  const _Cells(
      {required this.cells, required this.wide, required this.column});

  final List<Widget> cells;
  final bool wide;
  final double column;

  @override
  Widget build(BuildContext context) {
    if (wide) {
      return Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          for (final (i, c) in cells.indexed) ...[
            if (i > 0) const SizedBox(width: 16),
            SizedBox(width: column, child: c),
          ],
        ],
      );
    }
    if (cells.length <= 2) {
      return Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          for (final (i, c) in cells.indexed) ...[
            if (i > 0) const SizedBox(width: 10),
            Expanded(child: c),
          ],
        ],
      );
    }
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        for (final (i, c) in cells.indexed)
          Padding(
            padding: EdgeInsets.only(top: i == 0 ? 0 : 4),
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Padding(
                  padding: const EdgeInsets.only(top: 2),
                  child: CLetterBadge(runLetter(i), size: CBadgeSize.xs),
                ),
                const SizedBox(width: 8),
                Expanded(child: c),
              ],
            ),
          ),
      ],
    );
  }
}

/// Tiles of each run's value, [perRow] side by side, each under its run's
/// badge and [labels] where given.
Widget _tileSet(List<Widget> tiles,
    {List<String>? labels,
    required bool wide,
    TextStyle? labelStyle,
    int perRow = 2}) {
  final gap = wide ? 10.0 : 8.0;
  Widget slot(int i) => labels == null
      ? tiles[i]
      : Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          mainAxisSize: MainAxisSize.min,
          children: [
            _Badged(runLetter(i), labels[i],
                style: labelStyle, size: CBadgeSize.xs, gap: 6),
            const SizedBox(height: 5),
            tiles[i],
          ],
        );
  final rows = <Widget>[];
  for (var i = 0; i < tiles.length; i += perRow) {
    if (rows.isNotEmpty) rows.add(SizedBox(height: gap));
    rows.add(Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        for (var j = i; j < i + perRow; j++) ...[
          if (j > i) SizedBox(width: gap),
          Expanded(child: j < tiles.length ? slot(j) : const SizedBox()),
        ],
      ],
    ));
  }
  return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: rows);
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

/// One run's value in a row: the number, on its run's tint and with its
/// lead where it is the best, and what it came from beneath.
class _ValueCell extends StatelessWidget {
  const _ValueCell({
    required this.value,
    required this.run,
    required this.marks,
    this.caption = '',
    this.size = 17,
  });

  final CompareValue? value;
  final int run;
  final _Marks marks;
  final String caption;
  final double size;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final v = value;
    if (v == null) {
      return Text('—',
          style: t.figure(size, weight: FontWeight.w500, color: t.muted));
    }
    final text = valueText(v);
    final on = marks.on(run);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        _withLead(
          CValue(
            value: text.value,
            unit: text.unit,
            size: size,
            weight: marks.weight(run),
            unitColor: t.ink,
            highlight: on ? t.run(runLetter(run)).tint : null,
            padded: true,
          ),
          marks.leadOn(run),
          run,
          small: size < 17,
        ),
        if (caption.isNotEmpty)
          Text(caption,
              style: t.smallMuted.copyWith(fontSize: size < 17 ? 11.5 : 12)),
      ],
    );
  }
}

/// One run's headline: a value tile, on its run's tint and with its lead
/// where it is the best.
class _Tile extends StatelessWidget {
  const _Tile({
    required this.value,
    required this.run,
    required this.marks,
    required this.caption,
    this.size = 26,
  });

  final CompareValue? value;
  final int run;
  final _Marks marks;
  final String caption;
  final double size;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final v = value;
    final on = marks.on(run);
    final text = v == null ? null : valueText(v);
    return Container(
      padding: const EdgeInsets.fromLTRB(12, 9, 12, 10),
      decoration: BoxDecoration(
        color: on ? t.run(runLetter(run)).tint : t.well,
        borderRadius: BorderRadius.circular(CP.rRow),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: [
          if (text == null)
            Text('—',
                style: t.figure(size, weight: FontWeight.w600, color: t.muted))
          else
            _withLead(
              CValue(
                value: text.value,
                unit: text.unit,
                size: size,
                weight: marks.weight(run),
                unitColor: t.ink,
              ),
              marks.leadOn(run),
              run,
            ),
          if (caption.isNotEmpty) Text(caption, style: t.smallMuted),
        ],
      ),
    );
  }
}

/// What a headline tile, or a pair of them, shows: `Floating point`.
class _TileLabel extends StatelessWidget {
  const _TileLabel(this.text, {this.small = false});

  final String text;
  final bool small;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 2),
      child: Text(text,
          style: t.caption.copyWith(
              fontSize: small ? 12.5 : 13, fontWeight: FontWeight.w600)),
    );
  }
}

/// A card of headlines, each run's value side by side: a lane's, or one
/// processor's in runs of one machine ([sameMode]), whose values are marked
/// only where they are readings of one measure ([ManyHeadline.oneKey]).
class _HeadCard extends StatelessWidget {
  const _HeadCard({
    required this.headlines,
    required this.sameMode,
    required this.wide,
    required this.runs,
    this.kind,
    this.title,
    this.caps,
    this.labels,
    this.caption = headCaption,
    this.spread = false,
  });

  final List<ManyHeadline> headlines;
  final bool sameMode;
  final bool wide;

  /// How many runs the compare holds.
  final int runs;

  /// The kind chip at the head (`GPU`).
  final String? kind;

  /// The processor's name beside it.
  final String? title;

  /// A capitals head in place of the kind (the phone's HEADLINES).
  final String? caps;

  /// What each run's column is: its processor, or when it ran.
  final List<String>? labels;

  /// What a tile says under its value.
  final String Function(CompareValue v) caption;

  /// Every run's value on one line, under one head of [labels], however
  /// many there are: for a card as wide as the page.  Two always are.
  final bool spread;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final tile = wide ? 26.0 : 22.0;
    final columnStyle = t.body
        .copyWith(fontSize: wide ? 13 : 12.5, fontWeight: FontWeight.w700);
    final two = runs == 2;
    final across = two || spread;
    final head = <Widget>[
      if (caps != null)
        Padding(
          padding: const EdgeInsets.symmetric(horizontal: 2),
          child: Text(caps!, style: t.capsHead.copyWith(fontSize: 12)),
        ),
      if (kind != null || title != null)
        Wrap(
          spacing: wide ? 10 : 8,
          runSpacing: 6,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: [
            if (kind != null)
              CKindLabel('', text: kind, neutral: true, small: !wide),
            if (title != null)
              Text(title!,
                  style: t.body.copyWith(
                      fontSize: wide ? 14 : 13.5,
                      fontWeight: FontWeight.w700)),
          ],
        ),
      if (labels != null && across)
        Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            for (final (i, l) in labels!.indexed) ...[
              if (i > 0) SizedBox(width: wide ? 10 : 8),
              Expanded(
                  child: _Badged(runLetter(i), l,
                      style: columnStyle,
                      size: wide ? CBadgeSize.sm : CBadgeSize.xs)),
            ],
          ],
        ),
    ];
    Widget row(int i, ManyHeadline h) {
      final present = [for (final v in h.values) ?v];
      final like = !sameMode || present.length < 2 || h.oneKey;
      final marks = _Marks.of(h.standing, comparable: like);
      return Container(
        padding: const EdgeInsets.only(top: 10),
        decoration: BoxDecoration(
          border: Border(
              top: BorderSide(color: i == 0 ? Colors.transparent : t.line)),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            _TileLabel(headlineLabel(h.headline), small: !wide),
            const SizedBox(height: 6),
            _tileSet(
              [
                for (final (r, v) in h.values.indexed)
                  _Tile(
                    value: v,
                    run: r,
                    marks: marks,
                    caption: v == null ? 'Not measured' : caption(v),
                    size: two ? tile : tile - 3,
                  ),
              ],
              labels: across ? null : labels,
              perRow: across ? runs : 2,
              labelStyle: columnStyle,
              wide: wide,
            ),
            if (!like) ...[
              const SizedBox(height: 6),
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 2),
                child: Text(
                  'Not like for like: different measures '
                  '(${unlikeWhyAll(present)})',
                  style: t.caption.copyWith(fontSize: wide ? 12.5 : 12),
                ),
              ),
            ],
          ],
        ),
      );
    }

    return CPanel(
      radius: wide ? CP.rCardLarge : CP.rCard,
      padding: wide
          ? const EdgeInsets.fromLTRB(18, 18, 18, 16)
          : const EdgeInsets.fromLTRB(16, 16, 16, 14),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          for (final w in head) ...[w, const SizedBox(height: 10)],
          if (headlines.isEmpty)
            Text(two ? 'No headline measured on either side.'
                : 'No headline measured in any run.', style: t.caption)
          else
            for (final (i, h) in headlines.indexed) ...[
              if (i > 0) const SizedBox(height: 10),
              row(i, h),
            ],
        ],
      ),
    );
  }
}

/// A letter badge and a name beside it.
class _Badged extends StatelessWidget {
  const _Badged(
    this.letter,
    this.text, {
    this.style,
    this.muted = false,
    this.size = CBadgeSize.sm,
    this.gap = 7,
  });

  final String letter;
  final String text;
  final TextStyle? style;
  final bool muted;
  final CBadgeSize size;
  final double gap;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final s = (style ?? t.small.copyWith(fontSize: 13, fontWeight: FontWeight.w700))
        .copyWith(color: muted ? t.muted : t.ink);
    return Row(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        CLetterBadge(letter, size: size),
        SizedBox(width: gap),
        Flexible(child: Text(text, style: s)),
      ],
    );
  }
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

// ── The runs ───────────────────────────────────────────────────────────

/// One run of the compare on its run's tint: its badge, what tells it apart,
/// and Change, which goes back to History to pick another -- with more than
/// two runs, Make A, which makes it the base, and Remove.
class _RunCard extends StatelessWidget {
  const _RunCard({
    super.key,
    required this.letter,
    required this.heading,
    required this.tag,
    required this.line1,
    required this.line2,
    required this.onChange,
    required this.compact,
    this.onMakeBase,
    this.onRemove,
  });

  final String letter;
  final String heading;

  /// Where it came from: "This Mac", "Imported"; null where unknown.
  final String? tag;
  final String line1;
  final String line2;
  final VoidCallback onChange;
  final bool compact;
  final VoidCallback? onMakeBase;
  final VoidCallback? onRemove;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final hue = t.run(letter);
    final size = compact ? 16.0 : 18.0;
    final headStyle = t.title.copyWith(
      fontSize: size,
      fontWeight: FontWeight.w800,
      letterSpacing: size * -0.02,
      height: 1.3,
    );
    final lineStyle = t.caption.copyWith(fontSize: compact ? 12.5 : 13);
    final tagPill = tag == null
        ? null
        : CTag(text: tag!, upper: false, color: t.ink, fill: t.tagOnTint);
    Widget line(String s) => Text(
          s.isEmpty ? ' ' : s,
          style: lineStyle,
          maxLines: 2,
          overflow: TextOverflow.ellipsis,
        );
    final heading = Wrap(
      spacing: 8,
      runSpacing: 4,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: [Text(this.heading, style: headStyle), ?tagPill],
    );
    return Semantics(
      container: true,
      label: 'Run $letter',
      child: Container(
        padding: compact
            ? const EdgeInsets.fromLTRB(16, 14, 2, 14)
            : const EdgeInsets.fromLTRB(20, 18, 10, 18),
        decoration: BoxDecoration(
          color: hue.tint,
          borderRadius: BorderRadius.circular(compact ? 22 : CP.rCard),
        ),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            CLetterBadge(letter,
                size: compact ? CBadgeSize.lg : CBadgeSize.xl),
            SizedBox(width: compact ? 12 : 14),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  heading,
                  SizedBox(height: compact ? 1 : 2),
                  line(line1),
                  line(line2),
                ],
              ),
            ),
            Column(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                CButton(
                    label: 'Change',
                    kind: CButtonKind.quiet,
                    onPressed: onChange),
                if (onMakeBase != null)
                  CButton(
                      key: ValueKey('compare-make-base:$letter'),
                      label: 'Make A',
                      kind: CButtonKind.quiet,
                      onPressed: onMakeBase),
                if (onRemove != null)
                  CButton(
                      key: ValueKey('compare-remove:$letter'),
                      label: 'Remove',
                      kind: CButtonKind.quiet,
                      onPressed: onRemove),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

/// A phone's two run cards, one over the other, the swap button on the seam
/// between them however tall each card grows: it follows a mark at the
/// seam, and is painted over both.
class _StackedCards extends StatefulWidget {
  const _StackedCards({required this.a, required this.b, required this.swap});

  final Widget a;
  final Widget b;
  final Widget swap;

  @override
  State<_StackedCards> createState() => _StackedCardsState();
}

class _StackedCardsState extends State<_StackedCards> {
  final _seam = LayerLink();

  @override
  Widget build(BuildContext context) => Stack(
        children: [
          Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              widget.a,
              CompositedTransformTarget(
                link: _seam,
                child: const SizedBox(height: 8),
              ),
              widget.b,
            ],
          ),
          CompositedTransformFollower(
            link: _seam,
            showWhenUnlinked: false,
            targetAnchor: Alignment.center,
            followerAnchor: Alignment.center,
            child: widget.swap,
          ),
        ],
      );
}

/// Arrows up and down: the swap between two stacked cards.
const _swapUpDown = 'M8 4v15l-4-4M16 20V5l4 4';

/// Swap A and B: a round button with a hairline, between the run cards.
class _SwapButton extends StatelessWidget {
  const _SwapButton({required this.onTap, this.across = false});

  final VoidCallback onTap;

  /// Between two cards side by side (arrows left and right), rather than
  /// stacked.
  final bool across;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final fill = across ? t.surface : t.ground;
    return Tooltip(
      message: 'Swap A and B',
      excludeFromSemantics: true,
      child: CTap(
        onTap: onTap,
        semanticLabel: 'Swap A and B',
        focusRadius: BorderRadius.circular(CP.rPill),
        builder: (context, hovered, pressed) => Container(
          width: across ? 46 : 44,
          height: across ? 46 : 44,
          alignment: Alignment.center,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: hovered || pressed ? _wash(t, fill) : fill,
            border: Border.all(color: t.line),
          ),
          child: CGlyph(across ? CGlyphs.swap : _swapUpDown,
              size: across ? 20 : 18, color: t.ink, stroke: 2.1),
        ),
      ),
    );
  }
}

/// What kind of compare this is, and what the colours mean.
class _Banner extends StatelessWidget {
  const _Banner({
    required this.title,
    required this.body,
    required this.legend,
    required this.wide,
    required this.columns,
  });

  /// Of [runs] runs, of the [same] hardware or not.
  factory _Banner.runs(
          {required bool same, required bool wide, required int runs}) =>
      _Banner(
        title: same ? 'Same hardware' : 'Different hardware',
        body: same
            ? (runs == 2 ? _sameBody : _sameBodyMany)
            : (runs == 2 ? _crossBody : _crossBodyMany),
        legend: _legendOf('run', runs),
        wide: wide,
        columns: runs,
      );

  /// Of [backends] views of one device in one run.
  factory _Banner.backends({required bool wide, required int backends}) =>
      _Banner(
        title: 'One device, one run',
        body: 'Each backend shows its own best on this device. Backends run '
            'different code to measure the same thing, so a gap can be the '
            'driver, the runtime or the instructions each one can reach.',
        legend: _legendOf('backend', backends),
        wide: wide,
        columns: backends,
      );

  final String title;
  final String body;
  final String legend;
  final bool wide;

  /// How many runs, or backends, stand side by side.
  final int columns;

  static const _sameBody =
      'The same processors in both runs, so each reading is set against the '
      'same reading of the other run. What differs is run-to-run variation, '
      'or a driver or setting that changed.';
  static const _sameBodyMany =
      'The same processors in every run, so each reading is set against the '
      'same reading of the other runs. What differs is run-to-run variation, '
      'or a driver or setting that changed.';
  static const _crossBody =
      'Processors pair by kind. By processor, each side shows its best from '
      'any backend. By backend, each side shows its best through that one '
      'backend.';
  static const _crossBodyMany =
      'Processors pair by kind, each run’s with A’s. By processor, each run '
      'shows its best from any backend. By backend, each run shows its best '
      'through that one backend.';

  static String _legendOf(String what, int n) => n == 2
      ? 'The better value is bold, on its $what’s colour, with how far it '
          'leads the other. Within 0.5% counts as the same, and so is neither.'
      : 'The best value is bold, on its $what’s colour, with how far it leads '
          'the next best. Within 0.5% of each other, the best two count as '
          'the same, and neither is marked.';

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    if (!wide) {
      return Container(
        padding: const EdgeInsets.fromLTRB(16, 12, 16, 12),
        decoration: BoxDecoration(
          color: t.surface2,
          borderRadius: BorderRadius.circular(CP.rPanel),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(body, style: t.prose.copyWith(fontSize: 12.5, height: 1.5)),
            const SizedBox(height: 8),
            _Legend(small: true, runs: columns),
            const SizedBox(height: 8),
            Text(legend, style: t.prose.copyWith(fontSize: 12.5, height: 1.45)),
          ],
        ),
      );
    }
    final text = Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(title,
            style: t.title.copyWith(fontWeight: FontWeight.w800)),
        const SizedBox(height: 2),
        Text(body, style: t.prose.copyWith(height: 1.5)),
      ],
    );
    final key = Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        _Legend(small: false, runs: columns),
        const SizedBox(height: 6),
        Text(legend, style: t.prose.copyWith(fontSize: 13, height: 1.45)),
      ],
    );
    return Container(
      padding: const EdgeInsets.fromLTRB(20, 16, 20, 16),
      decoration: BoxDecoration(
        color: t.surface2,
        borderRadius: BorderRadius.circular(22),
      ),
      child: LayoutBuilder(builder: (context, box) {
        if (box.maxWidth < 720) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [text, const SizedBox(height: 12), key],
          );
        }
        return Row(
          children: [
            Expanded(flex: 42, child: text),
            const SizedBox(width: 28),
            Expanded(flex: 30, child: key),
          ],
        );
      }),
    );
  }
}

/// Each run, by its badge and a swatch of its tint.
class _Legend extends StatelessWidget {
  const _Legend({required this.small, required this.runs});

  final bool small;
  final int runs;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    Widget swatch(Color c) => Container(
          width: small ? 30 : 34,
          height: small ? 18 : 20,
          decoration: BoxDecoration(
            color: c,
            borderRadius: BorderRadius.circular(small ? 6 : 7),
          ),
        );
    final badge = small ? CBadgeSize.sm : CBadgeSize.md;
    return ExcludeSemantics(
      child: Wrap(
        spacing: small ? 15 : 18,
        runSpacing: 6,
        children: [
          for (var i = 0; i < runs; i++)
            Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                CLetterBadge(runLetter(i), size: badge),
                SizedBox(width: small ? 7 : 8),
                swatch(t.run(runLetter(i)).tint),
              ],
            ),
        ],
      ),
    );
  }
}

// ── Rows ───────────────────────────────────────────────────────────────────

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
  });

  final String label;
  final String words;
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
          _ValueCell(
              value: v,
              run: i,
              marks: marks,
              caption: v == null ? '' : captions[i],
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
            color: hovered || pressed ? _wash(t, t.surface) : t.surface,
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

// ── Re-pairing ─────────────────────────────────────────────────────────────

/// The person's pick in [_PartnerDialog]: a processor of [run], or none
/// there.
class _Partner {
  const _Partner(this.run, this.group);

  final int run;
  final ProcessorMeasures? group;
}

/// One run's processors to pick from in [_PartnerDialog].
class _PartnerChoices {
  const _PartnerChoices({
    required this.run,
    required this.groups,
    this.current,
    this.title,
  });

  final int run;
  final List<ProcessorMeasures> groups;

  /// The one it is paired with there now.
  final ProcessorMeasures? current;

  /// The run's heading, where there is more than one run to pick from.
  final String? title;
}

/// Which processor of another run to pair one with, or none.
class _PartnerDialog extends StatelessWidget {
  const _PartnerDialog({required this.name, required this.choices});

  final String name;
  final List<_PartnerChoices> choices;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    List<Widget> rows(_PartnerChoices c) {
      final paired = c.current != null;
      return [
        for (final (i, g) in c.groups.indexed)
          CRow(
            rule: paired || i < c.groups.length - 1,
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
            onTap: () => Navigator.pop(context, _Partner(c.run, g)),
            child: Row(
              children: [
                CKindLabel(g.kind.isEmpty ? 'device' : g.kind,
                    neutral: true, small: true),
                const SizedBox(width: 10),
                Expanded(
                  child: Text(g.name.isEmpty ? g.id : g.name,
                      style: t.body.copyWith(fontWeight: FontWeight.w600)),
                ),
                if (identical(g, c.current))
                  CGlyph(CGlyphs.check, size: 18, color: t.ink, stroke: 2.4),
              ],
            ),
          ),
        if (paired)
          CRow(
            rule: false,
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
            onTap: () => Navigator.pop(context, _Partner(c.run, null)),
            child: Text('Leave it unpaired',
                style: t.body
                    .copyWith(fontWeight: FontWeight.w600, color: t.muted)),
          ),
      ];
    }

    return CDialog(
      title: 'Pair ${name.isEmpty ? 'this processor' : name} with',
      actions: [
        CButton(
          label: 'Cancel',
          kind: CButtonKind.quiet,
          onPressed: () => Navigator.pop(context),
        ),
      ],
      child: SingleChildScrollView(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            for (final (i, c) in choices.indexed) ...[
              if (c.title != null)
                Padding(
                  padding: EdgeInsets.fromLTRB(4, i == 0 ? 0 : 14, 4, 8),
                  child: _Badged(runLetter(c.run), c.title!,
                      size: CBadgeSize.xs,
                      style: t.body.copyWith(fontWeight: FontWeight.w700)),
                ),
              CPanel(
                radius: CP.rPanel,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: rows(c),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
