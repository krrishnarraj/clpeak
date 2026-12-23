/// Panels and sections: the cards a screen is made of, and the heads over
/// them.
library;

import 'package:material_ui/material_ui.dart';

import '../../../theme/xpupeak_theme.dart';
import 'values.dart';

/// A card: surface fill, 1 px hairline, 24 px corners, no shadow.
class CPanel extends StatelessWidget {
  const CPanel({
    super.key,
    required this.child,
    this.padding,
    this.radius = CP.rCard,
    this.color,
    this.outlined = true,
  });

  final Widget child;
  final EdgeInsetsGeometry? padding;
  final double radius;

  /// The fill, `surface` unless given (`surface2` for a callout).
  final Color? color;

  /// Draw the hairline; a callout has none.
  final bool outlined;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final shape = BorderRadius.circular(radius);
    return Container(
      decoration: BoxDecoration(color: color ?? t.surface, borderRadius: shape),
      // The hairline over the children: a row's square corners would
      // otherwise cover the rounded ones.
      foregroundDecoration: outlined
          ? BoxDecoration(border: Border.all(color: t.line), borderRadius: shape)
          : null,
      clipBehavior: Clip.antiAlias,
      padding: padding,
      child: child,
    );
  }
}

/// A card's head: a marker, the title, an action, and a hairline under it.
class CPanelHead extends StatelessWidget {
  const CPanelHead({
    super.key,
    required this.title,
    this.tag,
    this.icon,
    this.trailing,
    this.color,
  });

  final String title;

  /// Marker on the left.  Use [tag] when the title doesn't already name the
  /// thing (a device titled with its backend), [icon] when it does.
  final String? tag;
  final IconData? icon;
  final Widget? trailing;

  /// The marker's colour.
  final Color? color;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Container(
      constraints: const BoxConstraints(minHeight: 56),
      padding: const EdgeInsets.fromLTRB(20, 10, 14, 10),
      decoration: BoxDecoration(
        border: Border(bottom: BorderSide(color: t.line)),
      ),
      child: Row(
        children: [
          if (tag != null) ...[
            CTag(text: tag!, color: color, upper: false),
            const SizedBox(width: 10),
          ] else if (icon != null) ...[
            Icon(icon, size: 18, color: color ?? t.muted),
            const SizedBox(width: 10),
          ],
          Expanded(child: Text(title, style: t.title)),
          ?trailing,
        ],
      ),
    );
  }
}

/// A section's head in capitals (APPEARANCE), with a note on the right.
class CSection extends StatelessWidget {
  const CSection({
    super.key,
    required this.label,
    this.color,
    this.trailing,
  });

  final String label;
  final Color? color;
  final String? trailing;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Semantics(
      header: true,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 6),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.baseline,
          textBaseline: TextBaseline.alphabetic,
          children: [
            Expanded(
              child: Text(label.toUpperCase(),
                  style: t.capsHead.copyWith(color: color ?? t.muted)),
            ),
            if (trailing != null) ...[
              const SizedBox(width: 12),
              Text(trailing!, style: t.caption),
            ],
          ],
        ),
      ),
    );
  }
}

/// A section's h2 (or a group's h3) with a muted note and an optional control.
class CSectionHeader extends StatelessWidget {
  const CSectionHeader({
    super.key,
    required this.title,
    this.note,
    this.trailing,
    this.level = 2,
  }) : assert(level == 2 || level == 3);

  final String title;
  final String? note;
  final Widget? trailing;

  /// 2: a section (20/800); 3: a group inside one (16/800).
  final int level;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final head = Semantics(
      header: true,
      headingLevel: level,
      child: Text(title, style: level == 2 ? t.h2 : t.h3),
    );
    final noteStyle =
        level == 2 ? t.caption.copyWith(fontSize: 13.5) : t.caption;
    final block = LayoutBuilder(builder: (context, constraints) {
      if (note == null) return head;
      if (constraints.maxWidth < 520) {
        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [head, const SizedBox(height: 2), Text(note!, style: noteStyle)],
        );
      }
      return Row(
        crossAxisAlignment: CrossAxisAlignment.baseline,
        textBaseline: TextBaseline.alphabetic,
        children: [
          head,
          SizedBox(width: level == 2 ? 14 : 10),
          Flexible(child: Text(note!, style: noteStyle)),
        ],
      );
    });
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 6),
      child: trailing == null
          ? block
          : Row(
              children: [
                Expanded(child: block),
                const SizedBox(width: 12),
                trailing!,
              ],
            ),
    );
  }
}

/// A processor kind's tinted card: a KIND line and a name, then [child].
class CKindCard extends StatelessWidget {
  const CKindCard({
    super.key,
    required this.kind,
    this.label,
    this.title,
    required this.child,
    this.compact = false,
    this.trailing,
  });

  /// A control at the head's right edge (the custom run's check box).
  final Widget? trailing;

  /// `cpu`, `gpu`, `npu`, …: picks the hue ([CP.kind]).
  final String kind;

  /// The capitals line at the head (`CPU · 10 CORES`); the kind itself
  /// unless given.
  final String? label;

  /// The processor's name.
  final String? title;
  final Widget child;

  /// The phone's tighter padding and smaller name.
  final bool compact;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final h = t.kind(kind);
    return Container(
      decoration: BoxDecoration(
        color: h.tint,
        borderRadius: BorderRadius.circular(CP.rCardLarge),
      ),
      clipBehavior: Clip.antiAlias,
      child: DefaultTextStyle.merge(
        style: TextStyle(color: h.tintInk),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          mainAxisSize: MainAxisSize.min,
          children: [
            Padding(
              padding: compact
                  ? const EdgeInsets.fromLTRB(20, 17, 20, 4)
                  : const EdgeInsets.fromLTRB(24, 22, 24, 8),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Expanded(
                    child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    label ?? kind.toUpperCase(),
                    style: t.capsHead.copyWith(
                      fontSize: compact ? 12 : 12.5,
                      fontWeight: FontWeight.w700,
                      color: h.accent,
                    ),
                  ),
                  if (title != null) ...[
                    const SizedBox(height: 2),
                    Text(
                      title!,
                      style: t.title.copyWith(
                        fontSize: compact ? 17.5 : 21,
                        height: 1.2,
                        letterSpacing: (compact ? 17.5 : 21) * -0.02,
                        color: h.tintInk,
                      ),
                    ),
                  ],
                ],
                    ),
                  ),
                  ?trailing,
                ],
              ),
            ),
            Padding(
              padding: compact
                  ? const EdgeInsets.fromLTRB(20, 10, 20, 18)
                  : const EdgeInsets.fromLTRB(24, 6, 24, 22),
              child: child,
            ),
          ],
        ),
      ),
    );
  }
}

/// The floating ink bar of a pick in progress, with the app's one shadow.
class CFloatingBar extends StatelessWidget {
  const CFloatingBar({
    super.key,
    required this.child,
    this.padding = const EdgeInsets.fromLTRB(22, 10, 10, 10),
  });

  final Widget child;
  final EdgeInsetsGeometry padding;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Container(
      padding: padding,
      decoration: BoxDecoration(
        color: t.ink,
        borderRadius: BorderRadius.circular(32),
        boxShadow: t.barShadow,
      ),
      child: DefaultTextStyle.merge(
        style: t.label.copyWith(fontWeight: FontWeight.w600, color: t.inkOn),
        child: child,
      ),
    );
  }
}
