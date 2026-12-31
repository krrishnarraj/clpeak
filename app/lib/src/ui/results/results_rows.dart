part of 'results_body.dart';

// A test and its readings: the row that opens, a reading's line, and the
// explanation behind a name's info glyph.

/// One test: a row of a category's table that opens onto its readings.
///
/// A homogeneous test collapses to its best reading, with the readings a
/// tap away: they are interchangeable variants of one measurement, so one
/// number really is the answer, and the readings mark which one it is.
///
/// A heterogeneous test starts open -- its readings measure different
/// things, and the largest of them is not the test's result but merely its
/// largest number.  Its row names what varies across the readings ("DATA
/// TYPE", "CACHE LEVEL") instead of a value, and it can be closed to that.
///
/// Draws its own edges -- the table's top and rounded corners on the first
/// row, its foot on the last, a hairline between -- so a run of these reads
/// as one card even though each is an independent list row.
class _TestLine extends StatefulWidget {
  const _TestLine({
    super.key,
    required this.test,
    required this.kind,
    required this.wide,
    required this.first,
    required this.last,
    this.forcedExpanded,
    this.forcedGen = 0,
  });

  final TestResult test;

  /// The device's kind, whose accent marks units and the best reading.
  final String kind;
  final bool wide;
  final bool first;
  final bool last;
  final bool? forcedExpanded;
  final int forcedGen;

  @override
  State<_TestLine> createState() => _TestLineState();
}

class _TestLineState extends State<_TestLine> {
  // Null follows the default: heterogeneous with several readings open,
  // everything else closed.  Once the user taps, their choice sticks even
  // as readings stream in during a live run.  Expand all / Collapse all
  // bump [widget.forcedGen] and override it until the next tap.
  bool? _userExpanded;

  @override
  void initState() {
    super.initState();
    _userExpanded = widget.forcedExpanded;
  }

  @override
  void didUpdateWidget(covariant _TestLine oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.forcedGen != oldWidget.forcedGen &&
        widget.forcedExpanded != null) {
      _userExpanded = widget.forcedExpanded;
    }
  }

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final h = t.kind(widget.kind);
    final test = widget.test;
    final ok = test.okMetrics;
    final collapsible = test.collapsible;
    final expanded = _userExpanded ?? !collapsible;
    final peak = collapsible ? test.peakMetric : null;
    // Only a homogeneous test has a best reading to mark, and only among
    // several: on a one-row table the mark says nothing.
    final best = peak != null && ok.length > 1 ? peak : null;
    final results = countOf(ok.length, 'result');

    final radius = Radius.circular(widget.wide ? CP.rCard : 22);
    final shape = BorderRadius.vertical(
      top: widget.first ? radius : Radius.zero,
      bottom: widget.last ? radius : Radius.zero,
    );
    final edge = BorderSide(color: t.line);

    final head = widget.wide
        ? _wideHead(t, h, test, peak, results, expanded)
        : _phoneHead(t, h, test, peak, results, expanded);

    return Container(
      decoration: BoxDecoration(color: t.surface, borderRadius: shape),
      // The edges over the children, so a hovered row's wash does not
      // cover them.
      foregroundDecoration: BoxDecoration(
        border: Border(
          top: edge,
          left: edge,
          right: edge,
          bottom: widget.last ? edge : BorderSide.none,
        ),
        borderRadius: shape,
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          CTap(
            onTap: () => setState(() => _userExpanded = !expanded),
            expanded: expanded,
            insetFocus: true,
            focusRadius: shape,
            builder: (context, hovered, pressed) => Container(
              color: hovered || pressed ? cWash(t, t.surface) : null,
              child: head,
            ),
          ),
          // Instant, not a cross-fade: expansion happens mid-run, and an
          // animated one would cost the benchmark a burst of frames.
          if (expanded && ok.isNotEmpty)
            Container(
              margin: widget.wide
                  ? const EdgeInsets.fromLTRB(14, 0, 14, 14)
                  : const EdgeInsets.fromLTRB(10, 0, 10, 12),
              padding: EdgeInsets.symmetric(vertical: widget.wide ? 6 : 4),
              decoration: BoxDecoration(
                color: t.well,
                borderRadius:
                    BorderRadius.circular(widget.wide ? CP.rWell : 16),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  // Only measurements: a reading that could not be taken is
                  // listed once, at the foot of the page, rather than
                  // sitting in the middle of a table of numbers.
                  for (final metric in ok)
                    _MetricLine(
                      test: test,
                      metric: metric,
                      best: identical(metric, best),
                      hue: h,
                      wide: widget.wide,
                    ),
                ],
              ),
            ),
        ],
      ),
    );
  }

  /// What stands where a value would: the best reading, or for a
  /// heterogeneous test what its readings vary by.
  Widget? _answer(CP t, KindHue h, TestResult test, MetricResult? peak,
      {required double size, double axisWidth = 170}) {
    if (peak != null) {
      final f = formatValue(peak.value, test.unitsOf(peak));
      return CValue(value: f.value, unit: f.unit, size: size, unitColor: h.accent);
    }
    if (test.axis.isEmpty) return null;
    // "DATA TYPE, PHASE AND CONTEXT LENGTH" explains, it is not the answer:
    // capped, so the title keeps the width.
    return ConstrainedBox(
      constraints: BoxConstraints(maxWidth: axisWidth),
      child: Text(
        test.axis.toUpperCase(),
        style: t.caps,
        maxLines: 2,
        overflow: TextOverflow.ellipsis,
      ),
    );
  }

  Widget _wideHead(CP t, KindHue h, TestResult test, MetricResult? peak,
      String results, bool expanded) {
    final preview = descriptionPreview(test.description);
    final answer = _answer(t, h, test, peak, size: 22);
    return Padding(
      padding: const EdgeInsets.fromLTRB(20, 13, 16, 13),
      child: ConstrainedBox(
        constraints: const BoxConstraints(minHeight: 42),
        child: Row(
          children: [
            // The title wraps rather than ellipsizing: its tail is what
            // tells two variants of one test apart.
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: [
                  _NameWithInfo(
                    name: test.displayTitle,
                    description: test.description,
                    note: _tookNote(test),
                    style: t.title,
                  ),
                  if (preview.isNotEmpty) ...[
                    const SizedBox(height: 2),
                    Text(preview,
                        style: t.caption,
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis),
                  ],
                ],
              ),
            ),
            if (answer != null) ...[const SizedBox(width: 18), answer],
            const SizedBox(width: 18),
            ConstrainedBox(
              constraints: const BoxConstraints(minWidth: 100),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                mainAxisAlignment: MainAxisAlignment.end,
                children: [
                  Text(results,
                      style: t.small.copyWith(fontSize: 12.5, color: t.muted)),
                  const SizedBox(width: 6),
                  _Chevron(open: expanded, size: 18),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _phoneHead(CP t, KindHue h, TestResult test, MetricResult? peak,
      String results, bool expanded) {
    final answer = _answer(t, h, test, peak, size: 20, axisWidth: 190);
    return Padding(
      padding: const EdgeInsets.fromLTRB(18, 12, 14, 12),
      child: ConstrainedBox(
        constraints: const BoxConstraints(minHeight: 48),
        child: Row(
          children: [
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: [
                  _NameWithInfo(
                    name: test.displayTitle,
                    description: test.description,
                    note: _tookNote(test),
                    style: t.title.copyWith(fontSize: 14.5),
                  ),
                  const SizedBox(height: 3),
                  Row(
                    crossAxisAlignment: CrossAxisAlignment.baseline,
                    textBaseline: TextBaseline.alphabetic,
                    children: [
                      if (answer != null) ...[
                        Flexible(child: answer),
                        const SizedBox(width: 8),
                      ],
                      Text(results,
                          style:
                              t.small.copyWith(fontSize: 12.5, color: t.muted)),
                    ],
                  ),
                ],
              ),
            ),
            const SizedBox(width: 10),
            _Chevron(open: expanded, size: 20),
          ],
        ),
      ),
    );
  }
}

/// A row's disclosure mark, turned (not animated) when open.
class _Chevron extends StatelessWidget {
  const _Chevron({required this.open, required this.size});

  final bool open;
  final double size;

  @override
  Widget build(BuildContext context) => Transform.rotate(
        angle: open ? math.pi : 0,
        child: CGlyph(CGlyphs.chevronDown,
            size: size, color: CP.of(context).muted, stroke: 2.2),
      );
}

/// How long a test took, for the foot of its explanation; empty where
/// nothing says, as in a live run.
String _tookNote(TestResult test) {
  final took = formatSeconds(test.durationSeconds);
  if (took.isEmpty) return '';
  final built = formatSeconds(test.buildSeconds);
  return built.isEmpty
      ? 'Took $took'
      : 'Took $took, $built of it building models';
}

/// A name, plus its info glyph when it has something to explain.
///
/// The glyph rides in the text flow, right after the last word, rather than
/// in a slot reserved at the edge of the name's column: on a wide desktop
/// window the name column can stretch far past a short name, and a glyph
/// anchored to that far edge reads as unrelated to the name it explains. A
/// column-aligned glyph is nice when it happens for free, but not at the
/// cost of a visible gap on every short row — inline never has that gap.
class _NameWithInfo extends StatelessWidget {
  const _NameWithInfo({
    required this.name,
    required this.description,
    required this.style,
    this.note = '',
    this.small = false,
  });

  final String name;
  final String description;

  /// A muted line under the explanation; empty for none.
  final String note;
  final TextStyle style;

  /// Sized for a reading's smaller type.
  final bool small;

  @override
  Widget build(BuildContext context) {
    return Text.rich(
      TextSpan(children: [
        TextSpan(text: name),
        if (description.isNotEmpty)
          WidgetSpan(
            alignment: PlaceholderAlignment.middle,
            child: _InfoGlyph(
              title: name,
              description: description,
              note: note,
              small: small,
            ),
          ),
      ]),
      style: style,
    );
  }
}

/// The info affordance: a glyph beside a name, present only when that name
/// has an explanation.  Its own tap target, so it opens the description
/// instead of opening the row it sits in.
///
/// Used at both levels — beside a test's title for what the test measures,
/// and beside a reading's label for what that one reading means, each
/// opening its own text.  The line under a name previews that text's first
/// sentence; the glyph has all of it.
class _InfoGlyph extends StatelessWidget {
  const _InfoGlyph({
    required this.title,
    required this.description,
    this.note = '',
    this.small = false,
  });

  final String title;
  final String description;
  final String note;

  /// Sized for a reading's smaller type.
  final bool small;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return CTap(
      onTap: () => _showInfoDialog(context, title, description, note),
      semanticLabel: 'About $title',
      focusRadius: BorderRadius.circular(CP.rPill),
      builder: (context, hovered, pressed) => Padding(
        padding: EdgeInsets.fromLTRB(small ? 5 : 6, 2, 2, 2),
        child: CGlyph(
          CGlyphs.about,
          size: small ? 14 : 16,
          stroke: 2.1,
          color: hovered || pressed ? t.ink : t.muted,
        ),
      ),
    );
  }
}

/// One explanation, in plain language.
///
/// Opened without a transition: a description can be asked for mid-run, and
/// the GUI holds a graphics context on the device being benchmarked, so an
/// animated route would cost the running kernel a burst of frames (see the
/// live-run note in app/AGENTS.md).
Future<void> _showInfoDialog(
    BuildContext context, String title, String description, String note) {
  return showGeneralDialog<void>(
    context: context,
    barrierDismissible: true,
    barrierLabel: MaterialLocalizations.of(context).modalBarrierDismissLabel,
    barrierColor: Theme.of(context).dialogTheme.barrierColor ??
        Colors.black.withValues(alpha: 0.55),
    transitionDuration: Duration.zero,
    pageBuilder: (context, _, _) => _InfoDialog(
      title: title,
      description: description,
      note: note,
    ),
  );
}

class _InfoDialog extends StatelessWidget {
  const _InfoDialog({
    required this.title,
    required this.description,
    required this.note,
  });

  final String title;
  final String description;
  final String note;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return CDialog(
      title: title,
      actions: [
        CButton(label: 'Close', onPressed: () => Navigator.pop(context)),
      ],
      // Long prose on a short phone screen.
      child: ConstrainedBox(
        constraints:
            BoxConstraints(maxHeight: MediaQuery.sizeOf(context).height * 0.6),
        child: SingleChildScrollView(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(description,
                  style: t.prose.copyWith(fontSize: 14, color: t.ink)),
              if (note.isNotEmpty) ...[
                const SizedBox(height: 12),
                Text(note, style: t.caption),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

/// One reading in an open test: its label and what it means, the value,
/// and on a homogeneous test the mark of the one the row collapses to.
class _MetricLine extends StatelessWidget {
  const _MetricLine({
    required this.test,
    required this.metric,
    required this.best,
    required this.hue,
    required this.wide,
  });

  final TestResult test;
  final MetricResult metric;
  final bool best;
  final KindHue hue;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final f = formatValue(metric.value, test.unitsOf(metric));
    final preview = descriptionPreview(metric.description);
    final label = _NameWithInfo(
      name: metric.displayLabel,
      description: metric.description,
      style: t.label.copyWith(fontSize: wide ? 13.5 : 13, height: 1.3),
      small: true,
    );
    final note = preview.isEmpty
        ? null
        : Text(preview,
            style: t.small.copyWith(fontSize: wide ? 12.5 : 12, color: t.muted),
            maxLines: 2,
            overflow: TextOverflow.ellipsis);
    final value =
        CValue(value: f.value, unit: f.unit, small: true, size: wide ? 14.5 : 13.5);
    final badge = best ? _BestBadge(hue: hue, small: !wide) : null;

    if (wide) {
      return Padding(
        padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 8),
        child: Row(
          children: [
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: [label, ?note],
              ),
            ),
            if (badge != null) ...[const SizedBox(width: 12), badge],
            const SizedBox(width: 12),
            ConstrainedBox(
              constraints: const BoxConstraints(minWidth: 112),
              child: Align(
                alignment: Alignment.centerRight,
                widthFactor: 1,
                child: value,
              ),
            ),
          ],
        ),
      );
    }
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: [
          Row(
            children: [
              Expanded(child: label),
              if (badge != null) ...[const SizedBox(width: 8), badge],
              const SizedBox(width: 8),
              value,
            ],
          ),
          if (note != null) ...[const SizedBox(height: 1), note],
        ],
      ),
    );
  }
}

/// "Best": the reading a homogeneous test collapses to, on its kind's accent.
class _BestBadge extends StatelessWidget {
  const _BestBadge({required this.hue, this.small = false});

  final KindHue hue;
  final bool small;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Container(
      height: small ? 20 : 22,
      padding: EdgeInsets.symmetric(horizontal: small ? 8 : 9),
      decoration: BoxDecoration(
        color: hue.accent,
        borderRadius: BorderRadius.circular(CP.rPill),
      ),
      child: Center(
        widthFactor: 1,
        child: Text(
          'Best',
          style: t.small.copyWith(
            fontSize: small ? 11 : 11.5,
            fontWeight: FontWeight.w700,
            height: 1,
            color: hue.onAccent,
          ),
        ),
      ),
    );
  }
}
