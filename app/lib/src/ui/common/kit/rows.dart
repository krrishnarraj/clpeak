/// The rows of a card's list, and what opens beneath one: the folds.
library;

import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import '../../../theme/xpupeak_theme.dart';
import 'glyphs.dart';
import 'tap.dart';

/// One row of a card's list, with its hairline under it.
class CRow extends StatelessWidget {
  const CRow({
    super.key,
    required this.child,
    this.onTap,
    this.padding = const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
    this.rule = true,
    this.accent,
  });

  final Widget child;
  final VoidCallback? onTap;
  final EdgeInsetsGeometry padding;
  final bool rule;

  /// An optional mark down the row's left edge.
  final Color? accent;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return CTap(
      onTap: onTap,
      button: onTap != null,
      insetFocus: true,
      focusRadius: BorderRadius.zero,
      cursor: onTap == null ? MouseCursor.defer : SystemMouseCursors.click,
      builder: (context, hovered, pressed) => Container(
        decoration: BoxDecoration(
          color: hovered || pressed ? cWash(t, t.surface) : t.surface,
          border: Border(
            bottom: rule ? BorderSide(color: t.line) : BorderSide.none,
            left: accent == null
                ? BorderSide.none
                : BorderSide(color: accent!, width: 3),
          ),
        ),
        padding: padding,
        child: child,
      ),
    );
  }
}

/// Instant (unanimated) disclosure block.
class CExpander extends StatefulWidget {
  const CExpander({
    super.key,
    required this.header,
    required this.child,
    this.initiallyOpen = false,
  });

  /// Built with the current open state so the caller can flip its own marker.
  final Widget Function(BuildContext context, bool open) header;
  final Widget child;
  final bool initiallyOpen;

  @override
  State<CExpander> createState() => _CExpanderState();
}

class _CExpanderState extends State<CExpander> {
  late bool _open = widget.initiallyOpen;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        CTap(
          onTap: () => setState(() => _open = !_open),
          expanded: _open,
          insetFocus: true,
          builder: (context, hovered, pressed) =>
              widget.header(context, _open),
        ),
        if (_open) widget.child,
      ],
    );
  }
}

/// A fold row (badge, label, count, chevron) that opens beneath it, instantly.
class CFold extends StatefulWidget {
  const CFold({
    super.key,
    required this.label,
    this.leading,
    this.count,
    required this.child,
    this.initiallyOpen = false,
  });

  final String label;

  /// Before the label: a [CLetterBadge] ("Only on A").
  final Widget? leading;
  final String? count;
  final Widget child;
  final bool initiallyOpen;

  @override
  State<CFold> createState() => _CFoldState();
}

class _CFoldState extends State<CFold> {
  late bool _open = widget.initiallyOpen;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        CTap(
          onTap: () => setState(() => _open = !_open),
          expanded: _open,
          focusRadius: BorderRadius.circular(CP.rPanel),
          builder: (context, hovered, pressed) => Container(
            constraints: const BoxConstraints(minHeight: 54),
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
            decoration: BoxDecoration(
              color: hovered || pressed ? cWash(t, t.surface) : t.surface,
              border: Border.all(color: t.line),
              borderRadius: BorderRadius.circular(CP.rPanel),
            ),
            child: Row(
              children: [
                if (widget.leading != null) ...[
                  widget.leading!,
                  const SizedBox(width: 10),
                ],
                Expanded(
                  child: Text(widget.label,
                      style: t.label.copyWith(fontSize: 14)),
                ),
                if (widget.count != null) ...[
                  const SizedBox(width: 8),
                  Text(widget.count!,
                      style: t.caption.copyWith(fontSize: 12.5)),
                ],
                const SizedBox(width: 8),
                Transform.rotate(
                  angle: _open ? math.pi : 0,
                  child: CGlyph(CGlyphs.chevronDown,
                      size: 18, color: t.ink, stroke: 2.2),
                ),
              ],
            ),
          ),
        ),
        if (_open) ...[
          const SizedBox(height: 8),
          widget.child,
        ],
      ],
    );
  }
}
