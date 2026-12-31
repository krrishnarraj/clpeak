part of 'compare_screen.dart';

// Pairing a processor with another by hand.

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
