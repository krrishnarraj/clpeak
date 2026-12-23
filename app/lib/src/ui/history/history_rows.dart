part of 'history_screen.dart';

// The list's rows -- a saved run, and a run the app died in -- with their
// actions, and the month they stand under.

/// A run's processors, as its row's second line names them; its devices
/// where the file links none.
String _hardwareOf(RunSummary run) {
  final names = <String>[];
  for (final p in run.processors) {
    if (p.name.isNotEmpty && !names.contains(p.name)) names.add(p.name);
  }
  return names.isNotEmpty ? names.join(' · ') : run.devices.join(', ');
}

/// The kinds of a run's processors, in its order.
List<String> _kindsOf(RunSummary run) => [
      ...{
        for (final p in run.processors)
          if (p.kind.isNotEmpty) p.kind,
      },
    ];

/// A month's runs: its heading, then one card of rows.
class _MonthGroup extends StatelessWidget {
  const _MonthGroup({
    super.key,
    required this.title,
    required this.count,
    required this.rows,
    required this.wide,
  });

  final String title;
  final String count;
  final List<Widget> rows;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Padding(
          padding: EdgeInsets.symmetric(horizontal: wide ? 6 : 8),
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.baseline,
            textBaseline: TextBaseline.alphabetic,
            children: [
              Semantics(
                header: true,
                child: Text(title,
                    style: t.h3.copyWith(fontSize: wide ? 17 : 16)),
              ),
              SizedBox(width: wide ? 10 : 8),
              Text(count,
                  style: t.caption.copyWith(fontSize: wide ? 13 : 12.5)),
            ],
          ),
        ),
        SizedBox(height: wide ? 10 : 8),
        Container(
          padding: EdgeInsets.all(wide ? 6 : 4),
          decoration: BoxDecoration(
            color: t.surface,
            border: Border.all(color: t.line),
            borderRadius: BorderRadius.circular(wide ? CP.rCard : 22),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              for (final (i, r) in rows.indexed)
                Container(
                  padding: const EdgeInsets.symmetric(vertical: 2),
                  decoration: BoxDecoration(
                    border: Border(
                        top: BorderSide(
                            color: i == 0 ? Colors.transparent : t.line)),
                  ),
                  child: r,
                ),
            ],
          ),
        ),
      ],
    );
  }
}

/// While picking, a row's A or B: an empty ring until picked, then the
/// letter on its run's colour.
class _PickRing extends StatelessWidget {
  const _PickRing({required this.letter, required this.wide});

  final String? letter;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final size = wide ? 26.0 : 24.0;
    final l = letter;
    final hue = l == null ? null : t.run(l);
    return Container(
      width: size,
      height: size,
      alignment: Alignment.center,
      decoration: BoxDecoration(
        shape: BoxShape.circle,
        color: hue?.fill,
        border: Border.all(color: hue?.fill ?? t.muted, width: 2),
      ),
      child: l == null
          ? null
          : Text(l,
              style: t.small.copyWith(
                  fontSize: 12,
                  fontWeight: FontWeight.w800,
                  height: 1,
                  color: hue!.onFill)),
    );
  }
}

/// A saved run: its name and tags, its day and processors, its kinds; then
/// Continue where it can be, and its actions.  While picking, a tap picks
/// it, and a picked row takes its run's tint.
class _RunRow extends StatelessWidget {
  const _RunRow({
    required this.summary,
    required this.origin,
    required this.offer,
    required this.picking,
    required this.letter,
    required this.onPick,
    required this.selecting,
    required this.selected,
    required this.onSelect,
    required this.onChanged,
    required this.wide,
  });

  final RunSummary summary;
  final RunOrigin? origin;

  /// For a cancelled run, whether it can be continued; null otherwise.
  final ResumeOffer? offer;
  final bool picking;

  /// A or B where picked.
  final String? letter;
  final VoidCallback onPick;

  /// Selecting runs to delete, and whether this one is.
  final bool selecting;
  final bool selected;
  final VoidCallback onSelect;
  final VoidCallback onChanged;
  final bool wide;

  Future<void> _open(BuildContext context) async {
    final history = context.read<RunHistoryStore>();
    final navigator = Navigator.of(context);
    final messenger = ScaffoldMessenger.of(context);
    final verbose = context.read<SettingsService>().verbose;
    final doc = await history.load(summary);
    if (doc == null) {
      messenger.showSnackBar(
          const SnackBar(content: Text('Could not read this result file.')));
      return;
    }
    await navigator.push(MaterialPageRoute(
        settings: savedRunRoute(summary.id),
        builder: (_) => SavedResultsScreen(
            document: doc, summary: summary, showDiagnostics: verbose)));
  }

  Future<void> _rename(BuildContext context) async {
    final t = CP.of(context);
    final history = context.read<RunHistoryStore>();
    final controller = TextEditingController(text: summary.name);
    final name = await showDialog<String>(
      context: context,
      builder: (context) => CDialog(
        title: 'Rename run',
        actions: [
          CButton(
              label: 'Cancel',
              kind: CButtonKind.quiet,
              onPressed: () => Navigator.pop(context)),
          CButton(
              label: 'Save',
              kind: CButtonKind.primary,
              onPressed: () => Navigator.pop(context, controller.text)),
        ],
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            TextField(
              controller: controller,
              autofocus: true,
              style: t.body,
              cursorWidth: 1.5,
              cursorRadius: Radius.zero,
              decoration: InputDecoration(
                isDense: true,
                contentPadding:
                    const EdgeInsets.symmetric(horizontal: 10, vertical: 11),
                hintText: summary.id,
                hintStyle: t.body.copyWith(color: t.muted),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(CP.rControl),
                  borderSide: BorderSide(color: t.line),
                ),
                enabledBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(CP.rControl),
                  borderSide: BorderSide(color: t.line),
                ),
                focusedBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(CP.rControl),
                  borderSide: BorderSide(color: t.ink, width: 1.5),
                ),
              ),
              onSubmitted: (v) => Navigator.pop(context, v),
            ),
            const SizedBox(height: 10),
            Text('Leave empty to use the run timestamp', style: t.caps),
          ],
        ),
      ),
    );
    if (name != null) {
      await history.rename(summary, name);
      onChanged();
    }
  }

  Future<void> _delete(BuildContext context) async {
    final t = CP.of(context);
    final history = context.read<RunHistoryStore>();
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => CDialog(
        title: 'Delete run?',
        actions: [
          CButton(
              label: 'Cancel',
              kind: CButtonKind.quiet,
              onPressed: () => Navigator.pop(context, false)),
          CButton(
              label: 'Delete',
              danger: true,
              onPressed: () => Navigator.pop(context, true)),
        ],
        child: Text(
          'This permanently removes the saved results from '
          '${formatDate(summary.startedAt)}.',
          style: t.prose,
        ),
      ),
    );
    if (confirmed == true) {
      await history.delete(summary);
      onChanged();
    }
  }

  Future<void> _share(BuildContext context) async {
    final history = context.read<RunHistoryStore>();
    final export = context.read<ExportService>();
    final messenger = ScaffoldMessenger.of(context);
    try {
      final file = await history.documentFile(summary);
      await export.exportRun(file, suggestedName: summary.fileName);
    } catch (e) {
      messenger.showSnackBar(SnackBar(content: Text('Share failed: $e')));
    }
  }

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final offer = this.offer;
    // Not while the run is being continued: the continuation rewrites its
    // file when it ends.
    final inFlight =
        context.read<BenchmarkService>().inFlightRunId == summary.id;
    final name = runName(summary);
    final day = formatDay(summary.startedAt);
    final hardware = _hardwareOf(summary);
    final picked = letter != null;
    final tagFill = picked ? t.tagOnTint : null;
    final tags = [
      if (origin == RunOrigin.imported)
        CTag(text: 'Imported', upper: false, fill: tagFill),
      // Measured in parts: continued after it stopped part-way.
      if (summary.resumed) CTag(text: 'Resumed', upper: false, fill: tagFill),
      if (summary.cancelled)
        CTag(
            text: 'Cancelled',
            upper: false,
            color: t.warnInk,
            fill: t.warnTint),
    ];
    final kinds = wide ? _kindsOf(summary) : const <String>[];
    final body = Row(
      children: [
        if (picking) ...[
          _PickRing(letter: letter, wide: wide),
          SizedBox(width: wide ? 14 : 12),
        ],
        if (selecting) ...[
          _SelectBox(selected: selected, wide: wide),
          SizedBox(width: wide ? 14 : 12),
        ],
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              Wrap(
                spacing: wide ? 8 : 6,
                runSpacing: 4,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: [
                  Text(name,
                      style: t.title.copyWith(
                          fontSize: wide ? 16 : 15,
                          letterSpacing: (wide ? 16 : 15) * -0.01)),
                  ...tags,
                ],
              ),
              SizedBox(height: wide ? 3 : 2),
              Text(
                [day, if (hardware.isNotEmpty) hardware].join(' · '),
                style: t.caption.copyWith(fontSize: wide ? 13 : 12.5),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
            ],
          ),
        ),
        if (kinds.isNotEmpty) ...[
          const SizedBox(width: 14),
          for (final (i, k) in kinds.indexed) ...[
            if (i > 0) const SizedBox(width: 4),
            CKindLabel(k),
          ],
        ],
      ],
    );
    return Row(
      children: [
        Expanded(
          child: CTap(
            onTap: selecting
                ? onSelect
                : (picking ? onPick : () => _open(context)),
            selected: selecting ? selected : (picking ? picked : null),
            semanticLabel: picking && picked ? 'Run $letter: $name' : null,
            focusRadius: BorderRadius.circular(wide ? CP.rWell : CP.rRow),
            builder: (context, hovered, pressed) => Container(
              constraints: BoxConstraints(minHeight: wide ? 68 : 64),
              padding: wide
                  ? const EdgeInsets.symmetric(horizontal: 14, vertical: 10)
                  : const EdgeInsets.fromLTRB(12, 9, 10, 9),
              decoration: BoxDecoration(
                color: picked
                    ? t.run(letter!).tint
                    : (selected
                        ? t.surface2
                        : hovered || pressed
                        ? t.surface2.withValues(alpha: t.isDark ? 0.7 : 0.6)
                        : Colors.transparent),
                borderRadius:
                    BorderRadius.circular(wide ? CP.rWell : CP.rRow),
              ),
              child: body,
            ),
          ),
        ),
        if (!picking && !selecting && offer != null && offer.canContinue) ...[
          SizedBox(width: wide ? 6 : 2),
          // Into this result: only what the run had not finished.
          CButton(
            label: 'Continue',
            kind: CButtonKind.primary,
            onPressed: () => context.read<BenchmarkService>().resume(offer),
          ),
        ],
        if (selecting)
          SizedBox(width: wide ? 14 : 10)
        else ...[
        SizedBox(width: wide ? 6 : 2),
        _RowMenu(
          label: 'Actions for $name, $day',
          items: [
            _MenuItem('Rename', () => _rename(context)),
            _MenuItem(
                'Details',
                inFlight
                    ? null
                    : () => editRunDetails(context, summary,
                        onSaved: onChanged)),
            // Its backends against each other, a device at a time.
            _MenuItem(
                'Compare backends',
                inFlight || summary.backends.length < 2
                    ? null
                    : () => compareBackendsOf(context, summary)),
            _MenuItem('Share', () => _share(context)),
            _MenuItem('Delete', () => _delete(context), danger: true),
          ],
        ),
        ],
      ],
    );
  }
}

/// A run the process died in: the run log the native side streamed while it
/// ran, and what it finished when it left a checkpoint.  The log shares, so
/// it can go on a bug report; what was saved opens as results; and while
/// the run can be continued, Continue runs the rest into the same result.
class _CrashRow extends StatelessWidget {
  const _CrashRow({
    required this.log,
    required this.offer,
    required this.onChanged,
    required this.picking,
    required this.selecting,
    required this.selected,
    required this.onSelect,
    required this.wide,
  });

  final CrashLog log;

  /// Selecting runs to delete, and whether this one is.
  final bool selecting;
  final bool selected;
  final VoidCallback onSelect;

  /// Whether it can be continued; null while another run is in flight.
  final ResumeOffer? offer;
  final VoidCallback onChanged;

  /// While picking: it has no result to compare, so it offers nothing to
  /// run.
  final bool picking;
  final bool wide;

  Future<void> _share(BuildContext context) async {
    final history = context.read<RunHistoryStore>();
    final export = context.read<ExportService>();
    final messenger = ScaffoldMessenger.of(context);
    try {
      final file = await history.crashLogFile(log);
      await export.exportRunLog(file, suggestedName: log.fileName);
    } catch (e) {
      messenger.showSnackBar(SnackBar(content: Text('Share failed: $e')));
    }
  }

  Future<void> _delete(BuildContext context) async {
    final t = CP.of(context);
    final history = context.read<RunHistoryStore>();
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => CDialog(
        title: 'Delete run log?',
        actions: [
          CButton(
              label: 'Cancel',
              kind: CButtonKind.quiet,
              onPressed: () => Navigator.pop(context, false)),
          CButton(
              label: 'Delete',
              danger: true,
              onPressed: () => Navigator.pop(context, true)),
        ],
        child: Text(
          log.checkpoint == null
              ? 'This permanently removes the only record of the run from '
                  '${formatDate(log.startedAt)}.'
              : 'This permanently removes the run from '
                  '${formatDate(log.startedAt)}: its log and what it saved.',
          style: t.prose,
        ),
      ),
    );
    if (confirmed == true) {
      await history.deleteCrashLog(log);
      onChanged();
    }
  }

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final last = log.lastEntry;
    final exit = log.processExit;
    final checkpoint = log.checkpoint;
    final saved = checkpoint?.tests ?? 0;
    final offer = this.offer;
    final canContinue =
        !picking && !selecting && offer != null && offer.canContinue;
    final note = t.caption.copyWith(fontSize: wide ? 13 : 12.5);
    final content = Padding(
      padding: wide
          ? const EdgeInsets.fromLTRB(14, 8, 0, 10)
          : const EdgeInsets.fromLTRB(12, 6, 0, 9),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Expanded(
                child: Wrap(
                  spacing: wide ? 8 : 6,
                  runSpacing: 4,
                  crossAxisAlignment: WrapCrossAlignment.center,
                  children: [
                    Text(log.id,
                        style: t.title.copyWith(fontSize: wide ? 16 : 15)),
                    CTag(text: 'did not finish', color: t.danger),
                  ],
                ),
              ),
              if (!selecting)
              _RowMenu(
                label: 'Actions for the run of ${formatDay(log.startedAt)} '
                    'that did not finish',
                items: [
                  _MenuItem('Share log', () => _share(context)),
                  _MenuItem('Delete', () => _delete(context), danger: true),
                ],
              ),
            ],
          ),
          Padding(
            padding: const EdgeInsets.only(right: 14),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  checkpoint == null
                      ? 'The app stopped before this run finished. Its '
                          'results were never written; the run log recorded '
                          'up to that point is what to attach to a bug '
                          'report.'
                      : 'The app stopped before this run finished. '
                          '$saved ${saved == 1 ? 'test was' : 'tests were'} '
                          'saved; the run log is what to attach to a bug '
                          'report.',
                  style: note,
                ),
                if (offer != null &&
                    checkpoint != null &&
                    !offer.canContinue &&
                    offer.whyNot.isNotEmpty) ...[
                  const SizedBox(height: 6),
                  Text("Can't be continued: ${offer.whyNot}.", style: note),
                ],
                if (exit != null) ...[
                  const SizedBox(height: 6),
                  Text(
                    exit.message.split('\n').first,
                    style: t.small.copyWith(color: t.danger),
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                  ),
                ],
                if (last != null) ...[
                  const SizedBox(height: 6),
                  Text(
                    'last line: ${last.message}',
                    style: t.small,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                  ),
                ],
                if (canContinue || saved > 0) ...[
                  const SizedBox(height: 10),
                  Wrap(
                    spacing: 10,
                    runSpacing: 8,
                    children: [
                      if (canContinue)
                        CButton(
                          label: 'Continue',
                          kind: CButtonKind.primary,
                          onPressed: () =>
                              context.read<BenchmarkService>().resume(offer),
                        ),
                      if (saved > 0)
                        CButton(
                          label: "View what's saved",
                          onPressed: () => openCheckpoint(context,
                              id: log.id, startedAt: log.startedAt),
                        ),
                    ],
                  ),
                ],
                const SizedBox(height: 8),
                // A Wrap, not a Row with an inflexible metadata Text: date
                // + line count + version alone can outgrow a phone, and
                // then the metadata sits on its own line instead of
                // overflowing.
                Wrap(
                  spacing: 10,
                  runSpacing: 6,
                  crossAxisAlignment: WrapCrossAlignment.center,
                  children: [
                    if (log.backends.isNotEmpty || log.verbose)
                      Wrap(
                        spacing: 5,
                        runSpacing: 5,
                        children: [
                          for (final backend in log.backends)
                            CTag(text: backendTitle(backend), upper: false),
                          if (log.verbose) const CTag(text: 'verbose'),
                        ],
                      ),
                    Text(
                      [
                        formatDay(log.startedAt),
                        '${log.entries} log lines',
                        if (log.generator.version.isNotEmpty)
                          'v${log.generator.version}',
                      ].join(' · '),
                      style: t.smallMuted,
                    ),
                  ],
                ),
              ],
            ),
          ),
        ],
      ),
    );
    if (!selecting) return content;
    return CTap(
      onTap: onSelect,
      selected: selected,
      focusRadius: BorderRadius.circular(wide ? CP.rWell : CP.rRow),
      builder: (context, hovered, pressed) => Container(
        padding: EdgeInsets.only(left: wide ? 14 : 12),
        decoration: BoxDecoration(
          color: selected
              ? t.surface2
              : (hovered || pressed
                  ? t.surface2.withValues(alpha: t.isDark ? 0.7 : 0.6)
                  : Colors.transparent),
          borderRadius: BorderRadius.circular(wide ? CP.rWell : CP.rRow),
        ),
        child: Row(
          children: [
            _SelectBox(selected: selected, wide: wide),
            Expanded(child: content),
          ],
        ),
      ),
    );
  }
}

class _MenuItem {
  const _MenuItem(this.label, this.onTap, {this.danger = false});

  final String label;

  /// Null while the action is not on offer.
  final VoidCallback? onTap;
  final bool danger;
}

/// A row's actions behind its ⋯.
class _RowMenu extends StatelessWidget {
  const _RowMenu({required this.label, required this.items});

  final String label;
  final List<_MenuItem> items;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return PopupMenuButton<int>(
      tooltip: label,
      icon: CGlyph(CGlyphs.more, size: 20, color: t.muted, fill: true),
      splashRadius: 1,
      position: PopupMenuPosition.under,
      color: t.surface,
      surfaceTintColor: Colors.transparent,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(CP.rRow),
        side: BorderSide(color: t.line),
      ),
      elevation: 2,
      onSelected: (i) => items[i].onTap?.call(),
      itemBuilder: (_) => [
        for (final (i, item) in items.indexed)
          PopupMenuItem(
            value: i,
            height: 40,
            enabled: item.onTap != null,
            child: Text(item.label,
                style: t.body.copyWith(
                    fontWeight: FontWeight.w600,
                    color: item.danger
                        ? t.danger
                        : (item.onTap == null ? t.muted : t.ink))),
          ),
      ],
    );
  }
}

/// While selecting, a row's tick box.
class _SelectBox extends StatelessWidget {
  const _SelectBox({required this.selected, required this.wide});

  final bool selected;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final size = wide ? 24.0 : 22.0;
    return Container(
      width: size,
      height: size,
      alignment: Alignment.center,
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(6),
        color: selected ? t.ink : null,
        border: Border.all(color: selected ? t.ink : t.muted, width: 2),
      ),
      child: selected
          ? CGlyph(CGlyphs.check, size: 16, color: t.inkOn, stroke: 3)
          : null,
    );
  }
}
