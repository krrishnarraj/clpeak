/// What the whole kit stands on: [CTap], the pressable every control is
/// built from, the wash hover and press give it, and the width the desktop
/// layout starts at.
library;

import 'package:material_ui/material_ui.dart';

import '../../../theme/xpupeak_theme.dart';

/// The window width from which the shell shows the desktop sidebar, and
/// screens their desktop layout.
const double cWideWidth = 900;

/// Whether the window is wide enough for the desktop layout.
bool cIsWide(BuildContext context) =>
    MediaQuery.sizeOf(context).width >= cWideWidth;

/// What hover and press do to a control or a row over [over]: one flat step
/// towards `surface2`.
Color cWash(CP t, Color over) =>
    Color.alphaBlend(t.surface2.withValues(alpha: t.isDark ? 0.7 : 0.6), over);

/// Hover, press and keyboard focus without a splash; a control's semantics.
class CTap extends StatefulWidget {
  const CTap({
    super.key,
    required this.builder,
    this.onTap,
    this.cursor = SystemMouseCursors.click,
    this.semanticLabel,
    this.button = true,
    this.selected,
    this.toggled,
    this.checked,
    this.expanded,
    this.focusRadius = const BorderRadius.all(Radius.circular(CP.rControl)),
    this.insetFocus = false,
    this.autofocus = false,
  });

  final Widget Function(BuildContext context, bool hovered, bool pressed)
      builder;
  final VoidCallback? onTap;
  final MouseCursor cursor;

  /// Read in place of the child's text; for a control that shows none.
  final String? semanticLabel;

  /// Announced as a button (the default); false for a row that only
  /// sometimes takes a tap, or a switch.
  final bool button;

  /// A tab's or a chip's state.
  final bool? selected;

  /// A switch's state.
  final bool? toggled;

  /// A checkbox's state.
  final bool? checked;

  /// A fold's state.
  final bool? expanded;

  /// The shape the focus ring follows.
  final BorderRadius focusRadius;

  /// Draw the focus ring inside the bounds, for a row inside a card that
  /// clips its children.
  final bool insetFocus;

  final bool autofocus;

  @override
  State<CTap> createState() => _CTapState();
}

class _CTapState extends State<CTap> {
  bool _hovered = false;
  bool _pressed = false;
  bool _focused = false;

  late final Map<Type, Action<Intent>> _actions = {
    ActivateIntent: CallbackAction<ActivateIntent>(onInvoke: (_) => _activate()),
    ButtonActivateIntent:
        CallbackAction<ButtonActivateIntent>(onInvoke: (_) => _activate()),
  };

  Object? _activate() {
    widget.onTap?.call();
    return null;
  }

  @override
  Widget build(BuildContext context) {
    final enabled = widget.onTap != null;
    final control = widget.button ||
        widget.toggled != null ||
        widget.checked != null ||
        widget.selected != null;
    Widget child = widget.builder(
        context, enabled && _hovered, enabled && _pressed);
    if (_focused) {
      child = CustomPaint(
        foregroundPainter: _FocusRing(
          color: CP.of(context).ink,
          radius: widget.focusRadius,
          inset: widget.insetFocus,
        ),
        child: child,
      );
    }
    return Semantics(
      container: control || enabled,
      button: widget.button &&
          widget.toggled == null &&
          widget.checked == null,
      enabled: control ? enabled : null,
      selected: widget.selected,
      toggled: widget.toggled,
      checked: widget.checked,
      expanded: widget.expanded,
      label: widget.semanticLabel,
      onTap: widget.onTap,
      child: FocusableActionDetector(
        enabled: enabled,
        autofocus: widget.autofocus,
        actions: _actions,
        onShowFocusHighlight: (on) {
          if (on != _focused) setState(() => _focused = on);
        },
        child: MouseRegion(
          cursor: enabled ? widget.cursor : MouseCursor.defer,
          onEnter: enabled ? (_) => setState(() => _hovered = true) : null,
          onExit: enabled ? (_) => setState(() => _hovered = false) : null,
          child: GestureDetector(
            behavior: HitTestBehavior.opaque,
            excludeFromSemantics: true,
            onTap: widget.onTap,
            onTapDown: enabled ? (_) => setState(() => _pressed = true) : null,
            onTapUp: enabled ? (_) => setState(() => _pressed = false) : null,
            onTapCancel:
                enabled ? () => setState(() => _pressed = false) : null,
            child: child,
          ),
        ),
      ),
    );
  }
}

/// The keyboard focus ring: 2 px of ink around (or just inside) the control.
class _FocusRing extends CustomPainter {
  const _FocusRing(
      {required this.color, required this.radius, required this.inset});

  final Color color;
  final BorderRadius radius;
  final bool inset;

  @override
  void paint(Canvas canvas, Size size) {
    final rect = Offset.zero & size;
    canvas.drawRRect(
      radius.toRRect(inset ? rect.deflate(1.5) : rect.inflate(3)),
      Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2,
    );
  }

  @override
  bool shouldRepaint(_FocusRing old) =>
      old.color != color || old.radius != radius || old.inset != inset;
}
