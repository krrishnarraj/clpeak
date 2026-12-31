part of 'compare_screen.dart';

// The runs at the head of the page: their cards, the swap between two, and
// the banner that says what kind of compare they make.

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
            color: hovered || pressed ? cWash(t, fill) : fill,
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
      : 'Values within 0.5% of the best share the Best label. '
          'Percentages show how far each result trails the best in performance. '
          'For latency, twice the time means half the performance.';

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
