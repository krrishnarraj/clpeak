part of 'settings_screen.dart';

// The type every card is set in, and the cards about the app itself: its
// appearance and its diagnostics.

/// The type of a settings card: a row's name, the line under it, and a
/// paragraph of explanation.
class _Type {
  _Type(BuildContext context)
      : t = CP.of(context),
        wide = cIsWide(context);

  final CP t;
  final bool wide;

  TextStyle get name => t.title.copyWith(fontSize: wide ? 15.5 : 15);
  TextStyle get line => t.caption.copyWith(fontSize: wide ? 13 : 12.5);
  TextStyle get prose => t.prose.copyWith(fontSize: wide ? 13.5 : 13);

  EdgeInsets get padding => wide
      ? const EdgeInsets.fromLTRB(20, 18, 20, 18)
      : const EdgeInsets.fromLTRB(18, 16, 18, 16);
}

/// Theme: System, Light or Dark, and what System means right now.
class _AppearanceCard extends StatelessWidget {
  const _AppearanceCard({required this.value, required this.onChanged});

  final ThemeMode value;
  final ValueChanged<ThemeMode> onChanged;

  @override
  Widget build(BuildContext context) {
    final type = _Type(context);
    final system = MediaQuery.platformBrightnessOf(context) == Brightness.dark
        ? 'Dark'
        : 'Light';
    final label = Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text('Theme', style: type.name),
        const SizedBox(height: 1),
        Text(
          value == ThemeMode.system
              ? 'Following the system: $system right now'
              : 'System is the default',
          style: type.line,
        ),
      ],
    );
    final control = CSegmented<ThemeMode>(
      segments: const [
        CSegment(ThemeMode.system, 'System'),
        CSegment(ThemeMode.light, 'Light'),
        CSegment(ThemeMode.dark, 'Dark'),
      ],
      selected: value,
      onChanged: onChanged,
      expand: true,
      semanticLabel: 'Theme',
    );
    return CPanel(
      padding: type.wide
          ? const EdgeInsets.fromLTRB(20, 16, 18, 16)
          : const EdgeInsets.fromLTRB(18, 14, 14, 14),
      child: LayoutBuilder(builder: (context, c) {
        if (c.maxWidth < 520) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [label, const SizedBox(height: 12), control],
          );
        }
        return Row(
          children: [
            Expanded(child: label),
            const SizedBox(width: 18),
            SizedBox(width: 300, child: control),
          ],
        );
      }),
    );
  }
}

/// The verbose switch, and the way to the issue tracker it exists for.
class _DiagnosticsCard extends StatelessWidget {
  const _DiagnosticsCard({required this.verbose, required this.onChanged});

  final bool verbose;
  final ValueChanged<bool> onChanged;

  static final _issuesUrl =
      Uri.parse('https://github.com/krrishnarraj/xpupeak/issues/new');

  @override
  Widget build(BuildContext context) {
    final type = _Type(context);
    final t = type.t;
    return CPanel(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          CRow(
            padding: type.wide
                ? const EdgeInsets.fromLTRB(20, 8, 12, 8)
                : const EdgeInsets.fromLTRB(18, 6, 8, 6),
            child: Row(
              children: [
                Expanded(child: Text('Verbose diagnostics', style: type.name)),
                CSwitch(
                  value: verbose,
                  onChanged: onChanged,
                  semanticLabel: 'Verbose diagnostics',
                ),
              ],
            ),
          ),
          CRow(
            rule: false,
            padding: type.wide
                ? const EdgeInsets.fromLTRB(20, 14, 20, 14)
                : const EdgeInsets.fromLTRB(18, 12, 18, 12),
            onTap: () =>
                launchUrl(_issuesUrl, mode: LaunchMode.externalApplication),
            child: Row(
              children: [
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text('Report an issue', style: type.name),
                      const SizedBox(height: 1),
                      Text('github.com/krrishnarraj/xpupeak/issues',
                          style: type.line),
                    ],
                  ),
                ),
                const SizedBox(width: 10),
                CGlyph(CGlyphs.external, size: 18, color: t.ink, stroke: 2),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
