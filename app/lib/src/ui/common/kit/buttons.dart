/// Buttons: pills, round icon buttons, and the header's back button.
library;

import 'package:material_ui/material_ui.dart';

import '../../../theme/xpupeak_theme.dart';
import 'glyphs.dart';
import 'tap.dart';

enum CButtonKind {
  /// An ink-filled pill with inverse text: the screen's main action.
  primary,

  /// A pill outlined in 1.5 px of ink: a secondary action.
  ghost,

  /// Underlined text: a quiet action.
  quiet,
}

/// A pill button, or an underlined text button: 44 px tall, 56 when stretched.
class CButton extends StatelessWidget {
  const CButton({
    super.key,
    required this.label,
    this.icon,
    this.glyph,
    this.onPressed,
    this.kind = CButtonKind.ghost,
    this.danger = false,
    this.stretch = false,
  });

  final String label;

  /// A leading icon: a Material one, or a [CGlyphs] path.
  final IconData? icon;
  final String? glyph;
  final VoidCallback? onPressed;
  final CButtonKind kind;

  /// A destructive action, in the danger colour.
  final bool danger;

  /// Fill the width given by the parent and centre the label, for a button
  /// that stands on its own instead of sitting in a row of actions.
  final bool stretch;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final enabled = onPressed != null;

    return CTap(
      onTap: onPressed,
      focusRadius: BorderRadius.circular(CP.rPill),
      builder: (context, hovered, pressed) {
        Color fg;
        Color bg = Colors.transparent;
        Color? border;
        switch (kind) {
          case CButtonKind.primary:
            final fill = danger ? t.danger : t.ink;
            fg = enabled ? t.inkOn : t.muted;
            bg = !enabled
                ? t.surface2
                : pressed
                    ? fill.withValues(alpha: 0.78)
                    : hovered
                        ? fill.withValues(alpha: 0.88)
                        : fill;
          case CButtonKind.ghost:
            fg = !enabled ? t.muted : (danger ? t.danger : t.ink);
            border = !enabled ? t.line : fg;
            if (pressed) {
              bg = t.surface2;
            } else if (hovered) {
              bg = t.surface2.withValues(alpha: 0.6);
            }
          case CButtonKind.quiet:
            fg = !enabled ? t.muted : (danger ? t.danger : t.ink);
            if (pressed) {
              bg = t.surface2;
            } else if (hovered) {
              bg = t.surface2.withValues(alpha: 0.6);
            }
        }
        final style = (stretch ? t.label.copyWith(fontSize: 16) : t.label)
            .copyWith(color: fg);
        final text = kind == CButtonKind.quiet
            // An underline set off from the text, as the design draws it.
            ? Container(
                padding: const EdgeInsets.only(bottom: 1),
                decoration: BoxDecoration(
                  border: Border(bottom: BorderSide(color: fg, width: 1.5)),
                ),
                child: Text(label, style: style),
              )
            : Text(label, style: style);
        final hasIcon = icon != null || glyph != null;
        return Container(
          constraints: BoxConstraints(
              minHeight: stretch ? 56 : 44, minWidth: 44),
          padding: EdgeInsets.fromLTRB(
              kind == CButtonKind.quiet ? 14 : (hasIcon ? 16 : 20),
              0,
              kind == CButtonKind.quiet ? 14 : 20,
              0),
          decoration: BoxDecoration(
            color: bg,
            border: border == null
                ? null
                : Border.all(color: border, width: 1.5),
            borderRadius: BorderRadius.circular(CP.rPill),
          ),
          child: Row(
            mainAxisSize: stretch ? MainAxisSize.max : MainAxisSize.min,
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              if (glyph != null) ...[
                CGlyph(glyph!,
                    size: 18,
                    color: fg,
                    stroke: 2.1,
                    fill: glyph == CGlyphs.play),
                const SizedBox(width: 8),
              ] else if (icon != null) ...[
                Icon(icon, size: 18, color: fg),
                const SizedBox(width: 8),
              ],
              Flexible(child: text),
            ],
          ),
        );
      },
    );
  }
}

/// A round 44 px icon button, bare or [filled] with `surface2`.
class CIconButton extends StatelessWidget {
  const CIconButton({
    super.key,
    this.icon,
    this.glyph,
    required this.tooltip,
    this.onPressed,
    this.filled = false,
    this.stroke = 2.1,
  }) : assert(icon != null || glyph != null);

  /// A Material icon, or a [CGlyphs] path.
  final IconData? icon;
  final String? glyph;

  /// Shown on hover and read as the button's name.
  final String tooltip;
  final VoidCallback? onPressed;
  final bool filled;
  final double stroke;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final enabled = onPressed != null;
    final fg = !enabled
        ? t.muted.withValues(alpha: 0.5)
        : (filled ? t.ink : t.muted);
    return Tooltip(
      message: tooltip,
      excludeFromSemantics: true,
      child: CTap(
        onTap: onPressed,
        semanticLabel: tooltip,
        focusRadius: BorderRadius.circular(CP.rPill),
        builder: (context, hovered, pressed) => Container(
          width: 44,
          height: 44,
          alignment: Alignment.center,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: filled
                ? (pressed || hovered ? cWash(t, t.surface2) : t.surface2)
                : (pressed
                    ? t.surface2
                    : hovered
                        ? t.surface2.withValues(alpha: 0.6)
                        : Colors.transparent),
          ),
          child: glyph != null
              ? CGlyph(glyph!,
                  size: 20,
                  color: fg,
                  stroke: stroke,
                  fill: glyph == CGlyphs.more || glyph == CGlyphs.play)
              : Icon(icon, size: 20, color: fg),
        ),
      ),
    );
  }
}

/// The round back button of a phone header.
class CBackButton extends StatelessWidget {
  const CBackButton({super.key, required this.onPressed, this.tooltip = 'Back'});

  final VoidCallback? onPressed;
  final String tooltip;

  @override
  Widget build(BuildContext context) => CIconButton(
        glyph: CGlyphs.back,
        tooltip: tooltip,
        onPressed: onPressed,
        filled: true,
        stroke: 2.3,
      );
}
