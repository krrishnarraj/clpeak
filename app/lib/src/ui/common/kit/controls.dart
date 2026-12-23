/// Switches, check boxes, chips and the search field.
library;

import 'package:material_ui/material_ui.dart';

import '../../../theme/xpupeak_theme.dart';
import 'glyphs.dart';
import 'tap.dart';

/// A pill switch: an ink track when on, a grey one when off.
class CSwitch extends StatelessWidget {
  const CSwitch({
    super.key,
    required this.value,
    required this.onChanged,
    this.semanticLabel,
  });

  final bool value;
  final ValueChanged<bool>? onChanged;
  final String? semanticLabel;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final enabled = onChanged != null;
    return CTap(
      onTap: enabled ? () => onChanged!(!value) : null,
      button: false,
      toggled: value,
      semanticLabel: semanticLabel,
      focusRadius: BorderRadius.circular(CP.rPill),
      builder: (context, hovered, pressed) => SizedBox(
        width: 60,
        height: 44,
        child: Center(
          child: Opacity(
            opacity: enabled ? 1 : 0.45,
            child: Container(
              width: 48,
              height: 28,
              padding: const EdgeInsets.all(3),
              decoration: BoxDecoration(
                color: value
                    ? t.ink
                    : (hovered ? cWash(t, t.surface2) : t.surface2),
                borderRadius: BorderRadius.circular(CP.rPill),
              ),
              alignment:
                  value ? Alignment.centerRight : Alignment.centerLeft,
              child: Container(
                width: 22,
                height: 22,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: value ? t.inkOn : t.ground,
                  // The knob's own edge, as the design draws it: a white
                  // knob on a pale track needs it to be seen.
                  boxShadow: const [
                    BoxShadow(
                        color: Color(0x40000000),
                        offset: Offset(0, 1),
                        blurRadius: 3),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// A rounded checkbox, ink with a check when on, on a 44 px target.
class CCheckbox extends StatelessWidget {
  const CCheckbox({
    super.key,
    required this.value,
    required this.onChanged,
    this.semanticLabel,
  });

  final bool value;
  final ValueChanged<bool>? onChanged;
  final String? semanticLabel;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final enabled = onChanged != null;
    return CTap(
      onTap: enabled ? () => onChanged!(!value) : null,
      button: false,
      checked: value,
      semanticLabel: semanticLabel,
      focusRadius: BorderRadius.circular(CP.rHighlight),
      builder: (context, hovered, pressed) => SizedBox.square(
        dimension: 44,
        child: Center(
          child: Opacity(
            opacity: enabled ? 1 : 0.45,
            child: Container(
              width: 22,
              height: 22,
              alignment: Alignment.center,
              decoration: BoxDecoration(
                color: value
                    ? t.ink
                    : (hovered ? t.surface2 : Colors.transparent),
                border: Border.all(
                    color: value ? t.ink : t.muted, width: 2),
                borderRadius: BorderRadius.circular(7),
              ),
              child: value
                  ? CGlyph(CGlyphs.check, size: 16, color: t.inkOn, stroke: 3)
                  : null,
            ),
          ),
        ),
      ),
    );
  }
}

/// A filter chip with an optional count: ink when selected, grey when not.
class CChip extends StatelessWidget {
  const CChip({
    super.key,
    required this.label,
    required this.selected,
    required this.onTap,
    this.color,
    this.icon,
    this.count,
  });

  final String label;
  final bool selected;
  final VoidCallback onTap;

  /// The selected fill, ink unless given.
  final Color? color;
  final IconData? icon;
  final String? count;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final on = color ?? t.ink;
    return CTap(
      onTap: onTap,
      selected: selected,
      focusRadius: BorderRadius.circular(CP.rPill),
      builder: (context, hovered, pressed) {
        final fg = selected ? t.inkOn : t.ink;
        return Container(
          constraints: const BoxConstraints(minHeight: 44),
          padding: EdgeInsets.fromLTRB(16, 8, count == null ? 16 : 14, 8),
          decoration: BoxDecoration(
            color: selected
                ? on
                : (hovered || pressed ? cWash(t, t.surface2) : t.surface2),
            borderRadius: BorderRadius.circular(CP.rPill),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              if (icon != null) ...[
                Icon(icon, size: 16, color: fg),
                const SizedBox(width: 7),
              ],
              // Flexible + wrapping, not a fixed-width ellipsis: a chip can
              // carry whatever name a driver reports for its device, and an
              // unflexed Text keeps its intrinsic width and overflows the
              // line the Wrap gave it.  Truncating instead would hide exactly
              // the tail that tells two otherwise identical devices apart, so
              // a long chip grows downwards.
              Flexible(
                child: Text(label,
                    style: t.label.copyWith(fontSize: 14, color: fg)),
              ),
              if (count != null) ...[
                const SizedBox(width: 7),
                Text(count!,
                    style: t.small.copyWith(
                        fontWeight: FontWeight.w600,
                        color: selected ? t.inkOn : t.muted)),
              ],
            ],
          ),
        );
      },
    );
  }
}

/// An outlined device chip, in its kind's tint when selected (or neutral).
class CDeviceChip extends StatelessWidget {
  const CDeviceChip({
    super.key,
    required this.label,
    required this.selected,
    required this.onTap,
    this.kind,
    this.count,
  });

  final String label;
  final bool selected;
  final VoidCallback onTap;
  final String? kind;
  final String? count;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final h = kind == null ? null : t.kind(kind!);
    return CTap(
      onTap: onTap,
      selected: selected,
      focusRadius: BorderRadius.circular(CP.rPill),
      builder: (context, hovered, pressed) {
        final Color bg, fg, edge;
        if (h != null) {
          bg = selected ? h.tint : (hovered ? cWash(t, t.surface) : t.surface);
          fg = selected ? h.tintInk : t.ink;
          edge = selected ? h.accent : t.line;
        } else {
          bg = selected
              ? t.surface2
              : (hovered ? cWash(t, t.surface) : t.surface);
          fg = t.ink;
          edge = selected ? t.ink : t.line;
        }
        return Container(
          constraints: const BoxConstraints(minHeight: 44),
          padding: EdgeInsets.fromLTRB(h != null ? 14 : 16, 8, 18, 8),
          decoration: BoxDecoration(
            color: bg,
            border: Border.all(color: edge, width: h != null ? 1 : 1.5),
            borderRadius: BorderRadius.circular(CP.rPill),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              if (h != null) ...[
                Container(
                  width: 8,
                  height: 8,
                  decoration:
                      BoxDecoration(color: h.accent, shape: BoxShape.circle),
                ),
                const SizedBox(width: 9),
              ],
              Flexible(
                child: Text(label,
                    style: t.label.copyWith(fontSize: 14, color: fg)),
              ),
              if (count != null) ...[
                const SizedBox(width: 8),
                Text(count!,
                    style: t.small
                        .copyWith(fontWeight: FontWeight.w600, color: t.muted)),
              ],
            ],
          ),
        );
      },
    );
  }
}

/// A pill search field on the grey track, with its magnifier.
class CSearchField extends StatelessWidget {
  const CSearchField({
    super.key,
    this.controller,
    this.focusNode,
    this.hint = 'Search',
    this.onChanged,
    this.semanticLabel,
  });

  final TextEditingController? controller;
  final FocusNode? focusNode;
  final String hint;
  final ValueChanged<String>? onChanged;

  /// The field's name for a screen reader, where the hint does not say it.
  final String? semanticLabel;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final style = t.body.copyWith(fontSize: 14.5);
    return Container(
      height: 46,
      padding: const EdgeInsets.symmetric(horizontal: 16),
      decoration: BoxDecoration(
        color: t.surface2,
        borderRadius: BorderRadius.circular(CP.rPill),
      ),
      child: Row(
        children: [
          CGlyph(CGlyphs.search, size: 18, color: t.muted, stroke: 2.1),
          const SizedBox(width: 10),
          Expanded(
            child: Semantics(
              label: semanticLabel,
              child: TextField(
                controller: controller,
                focusNode: focusNode,
                onChanged: onChanged,
                style: style,
                cursorColor: t.ink,
                cursorWidth: 1.5,
                textInputAction: TextInputAction.search,
                decoration: InputDecoration.collapsed(
                  hintText: hint,
                  hintStyle: style.copyWith(color: t.muted),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}
