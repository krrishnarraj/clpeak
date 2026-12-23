part of 'history_screen.dart';

// What stands around the list: the search and filters over it, and the
// floating bars of a pick and of a selection.

/// The search and the filter chips: All, this machine's, Imported.
class _Filters extends StatelessWidget {
  const _Filters({
    required this.search,
    required this.filter,
    required this.counts,
    required this.wide,
    required this.onQuery,
    required this.onFilter,
  });

  final TextEditingController search;
  final _Filter filter;
  final Map<_Filter, int> counts;
  final bool wide;
  final ValueChanged<String> onQuery;
  final ValueChanged<_Filter> onFilter;

  @override
  Widget build(BuildContext context) {
    final field = CSearchField(
      controller: search,
      hint: 'Search by device or processor',
      semanticLabel: 'Search history',
      onChanged: onQuery,
    );
    final chips = [
      for (final (f, label) in [
        (_Filter.all, 'All'),
        (_Filter.mine, thisMachine(capital: true)),
        (_Filter.imported, 'Imported'),
      ])
        CChip(
          key: ValueKey('history-filter:${f.name}'),
          label: label,
          count: '${counts[f] ?? 0}',
          selected: filter == f,
          onTap: () => onFilter(f),
        ),
    ];
    if (!wide) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          field,
          const SizedBox(height: 10),
          SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: Row(
              children: [
                for (final (i, c) in chips.indexed) ...[
                  if (i > 0) const SizedBox(width: 6),
                  c,
                ],
              ],
            ),
          ),
        ],
      );
    }
    return LayoutBuilder(builder: (context, box) {
      final row = Wrap(spacing: 6, runSpacing: 6, children: chips);
      if (box.maxWidth < 640) {
        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [field, const SizedBox(height: 10), row],
        );
      }
      return Row(
        children: [
          Expanded(child: field),
          const SizedBox(width: 14),
          row,
        ],
      );
    });
  }
}

/// What picking two runs does, over the list while picking.
class _PickHint extends StatelessWidget {
  const _PickHint({required this.wide});

  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return CPanel(
      color: t.surface2,
      outlined: false,
      radius: wide ? CP.rPanel : 18,
      padding: wide
          ? const EdgeInsets.symmetric(horizontal: 18, vertical: 14)
          : const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
      child: Text(
        wide
            ? 'Pick two to $maxCompareRuns runs: the first is A, the next B, '
                'then C and D. A is the baseline the others pair with. Runs '
                'of the same hardware compare reading by reading, backend by '
                'backend, to show how much each result moves from run to '
                'run. Runs on different hardware compare by processor, and '
                'by backend where they ran one. Imported runs work like '
                'your own.'
            : 'Pick two to $maxCompareRuns runs: the first is A, the next B, '
                'then C and D. Same hardware compares reading by reading; '
                'different hardware, by processor and by backend.',
        style: t.body.copyWith(fontSize: wide ? 14 : 13.5, height: 1.45),
      ),
    );
  }
}

/// The floating bar of a selection: how many are selected, Select all,
/// Cancel and Delete.
class _SelectBar extends StatelessWidget {
  const _SelectBar({
    required this.count,
    required this.allSelected,
    required this.onToggleAll,
    required this.onCancel,
    required this.onDelete,
    required this.wide,
  });

  final int count;
  final bool allSelected;
  final VoidCallback onToggleAll;
  final VoidCallback onCancel;
  final VoidCallback? onDelete;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Semantics(
      container: true,
      label: 'Runs to delete',
      child: CFloatingBar(
        padding: wide
            ? const EdgeInsets.fromLTRB(22, 10, 10, 10)
            : const EdgeInsets.fromLTRB(18, 8, 8, 8),
        child: Row(
          children: [
            Expanded(
              child: Text(
                count == 0 ? 'Select runs to delete' : '$count selected',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: t.body.copyWith(
                    fontSize: wide ? 14.5 : 13,
                    fontWeight: FontWeight.w700,
                    color: t.inkOn),
              ),
            ),
            _BarButton(
                key: const ValueKey('select-bar-all'),
                label: allSelected ? 'Select none' : 'Select all',
                filled: false,
                onTap: onToggleAll,
                wide: wide),
            if (wide) ...[
              const SizedBox(width: 4),
              _BarButton(
                  label: 'Cancel', filled: false, onTap: onCancel, wide: wide),
            ],
            const SizedBox(width: 4),
            _BarButton(
                key: const ValueKey('select-bar-delete'),
                label: 'Delete',
                filled: true,
                onTap: onDelete,
                wide: wide),
          ],
        ),
      ),
    );
  }
}

/// The floating bar of a pick in progress: each pick's badge and "name,
/// day", or what to choose next; a line on what they make; Cancel (the
/// phone's is in the header) and Compare, which waits for two.
class _PickBar extends StatelessWidget {
  const _PickBar({
    required this.picks,
    required this.hint,
    required this.onCancel,
    required this.onCompare,
    required this.wide,
  });

  /// The runs picked, by letter; null for a letter left to choose.
  final List<RunSummary?> picks;
  final String hint;
  final VoidCallback? onCancel;
  final VoidCallback? onCompare;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    _BarPick pick(String letter, RunSummary? run, bool other) => _BarPick(
          letter: letter,
          text: run == null
              ? (other ? 'then run $letter' : 'Choose run $letter')
              : runName(run),
          day: run == null ? '' : ', ${dayMonth(run.startedAt)}',
          picked: run != null,
          wide: wide,
        );
    // Every letter picked or left empty, and the two a compare needs; the
    // first empty letter is the one to choose, the rest come after it.
    final shown = [
      ...this.picks,
      for (var i = this.picks.length; i < 2; i++) null,
    ];
    final first = shown.indexOf(null);
    final picks = [
      for (final (i, run) in shown.indexed)
        pick(runLetter(i), run, first >= 0 && i > first),
    ];
    final hintText = Text(hint,
        style: t.small.copyWith(
            fontSize: wide ? 12.5 : 11.5,
            color: t.inkOn.withValues(alpha: 0.8)));
    final compare = _BarButton(
      key: const ValueKey('pick-bar-compare'),
      label: 'Compare',
      filled: true,
      onTap: onCompare,
      wide: wide,
    );
    return Semantics(
      container: true,
      label: 'Runs to compare',
      child: CFloatingBar(
        padding: wide
            ? const EdgeInsets.fromLTRB(22, 10, 10, 10)
            : const EdgeInsets.fromLTRB(18, 8, 8, 8),
        child: Row(
          children: [
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: [
                  if (wide)
                    Wrap(spacing: 18, runSpacing: 4, children: picks)
                  else
                    for (final (i, p) in picks.indexed) ...[
                      if (i > 0) const SizedBox(height: 3),
                      p,
                    ],
                  SizedBox(height: wide ? 4 : 3),
                  hintText,
                ],
              ),
            ),
            const SizedBox(width: 8),
            if (onCancel != null) ...[
              _BarButton(
                  label: 'Cancel', filled: false, onTap: onCancel, wide: wide),
              const SizedBox(width: 4),
            ],
            compare,
          ],
        ),
      ),
    );
  }
}

/// One pick in the bar: its badge and its run, or an outlined badge and
/// what to choose.
class _BarPick extends StatelessWidget {
  const _BarPick({
    required this.letter,
    required this.text,
    required this.day,
    required this.picked,
    required this.wide,
  });

  final String letter;
  final String text;

  /// `, 19 Nov` after a picked run's name, kept whole when the name is cut
  /// short: two runs of one machine differ by it.
  final String day;
  final bool picked;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final size = wide ? CBadgeSize.md : CBadgeSize.xs;
    final badge = picked
        ? CLetterBadge(letter, size: size)
        : Container(
            width: size.diameter,
            height: size.diameter,
            alignment: Alignment.center,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              border: Border.all(color: t.inkOn, width: 1.5),
            ),
            child: Text(letter,
                style: t.small.copyWith(
                    fontSize: size.fontSize,
                    fontWeight: FontWeight.w800,
                    height: 1,
                    color: t.inkOn)),
          );
    final style = t.body.copyWith(
        fontSize: wide ? 14.5 : 13,
        fontWeight: picked ? FontWeight.w700 : FontWeight.w600,
        color: t.inkOn);
    return Semantics(
      container: true,
      label: '$text$day',
      excludeSemantics: true,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          badge,
          SizedBox(width: wide ? 8 : 7),
          Flexible(
            child: Text(text,
                maxLines: 1, overflow: TextOverflow.ellipsis, style: style),
          ),
          if (day.isNotEmpty) Text(day, maxLines: 1, style: style),
        ],
      ),
    );
  }
}

/// A button on the ink bar: [filled] in the inverse ink (Compare), or
/// quiet text (Cancel).
class _BarButton extends StatelessWidget {
  const _BarButton({
    super.key,
    required this.label,
    required this.filled,
    required this.onTap,
    required this.wide,
  });

  final String label;
  final bool filled;
  final VoidCallback? onTap;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final enabled = onTap != null;
    return CTap(
      onTap: onTap,
      focusRadius: BorderRadius.circular(CP.rPill),
      builder: (context, hovered, pressed) {
        final Color bg, fg;
        if (filled) {
          bg = !enabled
              ? t.inkOn.withValues(alpha: 0.18)
              : (pressed || hovered
                  ? t.inkOn.withValues(alpha: pressed ? 0.78 : 0.88)
                  : t.inkOn);
          fg = enabled ? t.ink : t.inkOn.withValues(alpha: 0.6);
        } else {
          bg = pressed || hovered
              ? t.inkOn.withValues(alpha: 0.12)
              : Colors.transparent;
          fg = t.inkOn;
        }
        return Container(
          height: 44,
          padding: EdgeInsets.symmetric(
              horizontal: filled ? (wide ? 24 : 20) : 16),
          alignment: Alignment.center,
          decoration: BoxDecoration(
            color: bg,
            borderRadius: BorderRadius.circular(CP.rPill),
          ),
          child: Text(label,
              style: t.label.copyWith(
                  fontSize: wide ? 14.5 : 14,
                  fontWeight: filled ? FontWeight.w800 : FontWeight.w700,
                  color: fg)),
        );
      },
    );
  }
}
