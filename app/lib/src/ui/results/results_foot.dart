part of 'results_body.dart';

// The foot of a tab: what the device could not measure, and the run's
// diagnostics.

/// Everything the device could not measure, in one place at the foot of the
/// page: whole tests it does not support, and the individual readings missing
/// from tests that otherwise ran.  Both answer the same question, and keeping
/// a dead row out of the tables above is what lets them be nothing but
/// measurements.  Closed until opened: it is the page's least read part,
/// and a long one on a device that supports little.
class _UnavailableSection extends StatelessWidget {
  const _UnavailableSection({
    required this.items,
    required this.wide,
    required this.open,
    required this.onToggle,
  });

  final List<UnavailableItem> items;
  final bool wide;
  final bool open;
  final VoidCallback onToggle;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final whole = items.where((i) => i.label.isEmpty).length;
    final readings = items.length - whole;
    final count = [
      if (whole > 0) countOf(whole, 'test'),
      if (readings > 0) countOf(readings, 'reading'),
    ].join(' · ');
    final titleStyle = t.body.copyWith(
        fontSize: wide ? 14 : 13.5, fontWeight: FontWeight.w600, color: t.muted);
    final reasonStyle =
        t.small.copyWith(fontSize: wide ? 13 : 12, color: t.muted);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        CTap(
          onTap: onToggle,
          expanded: open,
          focusRadius: BorderRadius.circular(CP.rControl),
          builder: (context, hovered, pressed) => Container(
            padding: const EdgeInsets.symmetric(vertical: 6),
            decoration: BoxDecoration(
              color: hovered || pressed ? cWash(t, t.ground) : null,
              borderRadius: BorderRadius.circular(CP.rControl),
            ),
            child: Row(
              children: [
                Expanded(
                  child: GroupHeading(
                    label: 'Not available on this device',
                    count: count,
                    wide: wide,
                    muted: true,
                  ),
                ),
                _Chevron(open: open, size: 20),
                SizedBox(width: wide ? 6 : 8),
              ],
            ),
          ),
        ),
        if (open) ...[
          SizedBox(height: wide ? 4 : 2),
          CEmptyBox(
            padding: EdgeInsets.zero,
            radius: wide ? CP.rCard : 22,
            center: false,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                for (var i = 0; i < items.length; i++)
                  Container(
                    decoration: i == 0
                        ? null
                        : BoxDecoration(
                            border: Border(top: BorderSide(color: t.line))),
                    padding: wide
                        ? const EdgeInsets.fromLTRB(20, 12, 20, 12)
                        : const EdgeInsets.fromLTRB(18, 11, 18, 11),
                    child: Builder(builder: (context) {
                      final item = items[i];
                      final title = _NameWithInfo(
                        name: item.title,
                        description: item.description,
                        style: titleStyle,
                        small: true,
                      );
                      final why = item.reason.isNotEmpty
                          ? item.reason
                          : switch (item.status) {
                              ResultStatus.unsupported => 'Not supported',
                              ResultStatus.skipped => 'Skipped',
                              ResultStatus.error => 'Failed',
                              ResultStatus.ok => '',
                            };
                      if (wide) {
                        return Row(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Expanded(flex: 5, child: title),
                            const SizedBox(width: 16),
                            Expanded(
                                flex: 4, child: Text(why, style: reasonStyle)),
                          ],
                        );
                      }
                      return Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          title,
                          if (why.isNotEmpty) Text(why, style: reasonStyle),
                        ],
                      );
                    }),
                  ),
              ],
            ),
          ),
        ],
      ],
    );
  }
}

/// The run's diagnostic stream, at the foot of the page.  Counts-only by
/// design: rendering per-line log rows (up to hundreds of rich-text rows,
/// rebuilt on every live tick) made the GUI sluggish on phones during heavy
/// runs.  The full log — problems, debug lines, runtimes' own messages —
/// stays in the document and in the file Share sends; the section just says
/// how much of it there is.
///
/// Run-level, not per device: the stream is one run's, in order, and a line
/// between two devices belongs to neither.
class _DiagnosticsSection extends StatelessWidget {
  const _DiagnosticsSection({required this.log});

  final List<LogEntry> log;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        CSection(label: 'Diagnostics', trailing: countOf(log.length, 'line')),
        const SizedBox(height: 10),
        CPanel(
          color: t.surface2,
          outlined: false,
          radius: CP.rPanel,
          padding: const EdgeInsets.fromLTRB(18, 13, 18, 14),
          child: Text("The run's file holds the full log.", style: t.prose),
        ),
      ],
    );
  }
}
