part of 'compare_screen.dart';

// Values and how the best is marked: a number in a row's cell or a headline
// card's tile, on its run's tint with its lead where it is the best.  Here
// rather than in the kit because only the compare uses them.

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

/// Marks a number as one of the headlines above; [what] says which, under
/// the pointer and to a screen reader.
class _Star extends StatelessWidget {
  const _Star(this.what);

  final String what;

  @override
  Widget build(BuildContext context) => Tooltip(
        message: what,
        excludeFromSemantics: true,
        child: CGlyph(CGlyphs.star,
            key: const ValueKey('compare-peak'),
            size: 14,
            color: CP.of(context).ink,
            fill: true,
            semanticLabel: what),
      );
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
/// its run's badge, a null one left out.
class _Cells extends StatelessWidget {
  const _Cells(
      {required this.cells, required this.wide, required this.column});

  final List<Widget?> cells;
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
            Expanded(child: c ?? const SizedBox()),
          ],
        ],
      );
    }
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      spacing: 4,
      children: [
        for (final (i, c) in cells.indexed)
          if (c != null)
            Row(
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

/// One run's value in a row: the number, on its run's tint and with its
/// lead where it is the best, and what it came from beneath.
class _ValueCell extends StatelessWidget {
  const _ValueCell({
    required this.value,
    required this.run,
    required this.marks,
    this.caption = '',
    this.peak = '',
    this.size = 17,
  });

  final CompareValue? value;
  final int run;
  final _Marks marks;
  final String caption;

  /// The headline the value is, for its star; empty where it is none.
  final String peak;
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
    final number = CValue(
      value: text.value,
      unit: text.unit,
      size: size,
      weight: marks.weight(run),
      unitColor: t.ink,
      highlight: on ? t.run(runLetter(run)).tint : null,
      padded: true,
    );
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        _withLead(
          peak.isEmpty
              ? number
              : Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Flexible(child: number),
                    // Into the room the number keeps for its highlight.
                    Transform.translate(
                        offset: const Offset(-7, 0), child: _Star(peak)),
                  ],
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
