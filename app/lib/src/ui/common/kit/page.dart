/// A page's own pieces: its header, a form's sections, its empty states and
/// its dialogs.
library;

import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import '../../../theme/xpupeak_theme.dart';
import 'buttons.dart';
import 'surfaces.dart';
import 'tap.dart';

/// A page's head: a big title and subtitle, a round back button, the actions.
class CHeader extends StatelessWidget {
  const CHeader({
    super.key,
    required this.title,
    this.subtitle,
    this.onBack,
    this.actions = const [],
  });

  final String title;
  final String? subtitle;
  final VoidCallback? onBack;
  final List<Widget> actions;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final wide = cIsWide(context);
    final heading = Semantics(
      header: true,
      headingLevel: 1,
      child: Text(
        title,
        style: wide ? t.h1 : t.h1Phone,
        maxLines: 2,
        overflow: TextOverflow.ellipsis,
      ),
    );
    final titleBlock = Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        heading,
        if (subtitle != null && subtitle!.isNotEmpty) ...[
          const SizedBox(height: 4),
          Text(subtitle!,
              style: t.caption.copyWith(fontSize: wide ? 15 : 14),
              maxLines: 2,
              overflow: TextOverflow.ellipsis),
        ],
      ],
    );
    final actionRow = Wrap(
      spacing: 8,
      runSpacing: 8,
      alignment: WrapAlignment.end,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: actions,
    );

    if (wide) {
      return Padding(
        padding: const EdgeInsets.fromLTRB(34, 30, 34, 12),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.end,
          children: [
            if (onBack != null) ...[
              CBackButton(onPressed: onBack),
              const SizedBox(width: 16),
            ],
            Expanded(child: titleBlock),
            if (actions.isNotEmpty) ...[
              const SizedBox(width: 20),
              actionRow,
            ],
          ],
        ),
      );
    }
    if (onBack == null) {
      return Padding(
        padding: const EdgeInsets.fromLTRB(24, 14, 16, 8),
        child: Row(
          children: [
            Expanded(child: titleBlock),
            if (actions.isNotEmpty) ...[
              const SizedBox(width: 8),
              actionRow,
            ],
          ],
        ),
      );
    }
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 14, 16, 8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: [
          Row(
            children: [
              CBackButton(onPressed: onBack),
              const SizedBox(width: 8),
              // The rest of the line, so actions too wide for it wrap.
              Expanded(
                child: Align(
                    alignment: Alignment.centerRight, child: actionRow),
              ),
            ],
          ),
          const SizedBox(height: 16),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 8),
            child: titleBlock,
          ),
        ],
      ),
    );
  }
}

/// A page of sections (Settings, About): its header, then the sections,
/// scrolling together -- on desktop in a column no wider than a form.
class CFormPage extends StatelessWidget {
  const CFormPage({
    super.key,
    required this.title,
    this.subtitle,
    this.onBack,
    required this.sections,
  });

  final String title;
  final String? subtitle;
  final VoidCallback? onBack;
  final List<Widget> sections;

  @override
  Widget build(BuildContext context) {
    final wide = cIsWide(context);
    final side = wide ? 34.0 : 16.0;
    return ListView(
      padding: EdgeInsets.only(bottom: wide ? 44 : 28),
      children: [
        CHeader(title: title, subtitle: subtitle, onBack: onBack),
        for (var i = 0; i < sections.length; i++)
          Padding(
            padding: EdgeInsets.fromLTRB(
                side, i == 0 ? (wide ? 14 : 12) : (wide ? 26 : 20), side, 0),
            child: Align(
              alignment: Alignment.topLeft,
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 780),
                child: sections[i],
              ),
            ),
          ),
      ],
    );
  }
}

/// A section of a [CFormPage]: its head in capitals, its card, and a
/// paragraph under it.
class CFormSection extends StatelessWidget {
  const CFormSection(
      {super.key, required this.label, required this.child, this.note});

  final String label;
  final Widget child;
  final String? note;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final wide = cIsWide(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        CSection(label: label),
        SizedBox(height: wide ? 10 : 8),
        child,
        if (note != null) ...[
          SizedBox(height: wide ? 10 : 8),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 6),
            child: Text(note!,
                style: t.prose.copyWith(fontSize: wide ? 13 : 12.5)),
          ),
        ],
      ],
    );
  }
}

/// Empty / waiting state: a centred title and a muted line, no spinner.
class CEmpty extends StatelessWidget {
  const CEmpty({super.key, required this.title, this.detail, this.icon});

  final String title;
  final String? detail;
  final IconData? icon;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(32),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (icon != null) ...[
              Icon(icon, size: 28, color: t.muted),
              const SizedBox(height: 14),
            ],
            Text(title,
                style: t.title.copyWith(fontSize: 16),
                textAlign: TextAlign.center),
            if (detail != null) ...[
              const SizedBox(height: 6),
              Text(detail!,
                  style: t.prose, textAlign: TextAlign.center),
            ],
          ],
        ),
      ),
    );
  }
}

/// An empty state in a dashed box: "No saved run matches."
class CEmptyBox extends StatelessWidget {
  const CEmptyBox({
    super.key,
    this.text,
    this.child,
    this.padding = const EdgeInsets.symmetric(horizontal: 20, vertical: 28),
    this.radius = CP.rCard,
    this.center = true,
  }) : assert(text != null || child != null);

  final String? text;
  final Widget? child;
  final EdgeInsetsGeometry padding;
  final double radius;

  /// Centre [text]; a box listing things sets it left.
  final bool center;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return CustomPaint(
      painter: _DashedBorder(color: t.line, radius: radius),
      child: Padding(
        padding: padding,
        child: child ??
            Text(
              text!,
              textAlign: center ? TextAlign.center : TextAlign.start,
              style: t.bodyMuted.copyWith(fontSize: 14.5),
            ),
      ),
    );
  }
}

class _DashedBorder extends CustomPainter {
  const _DashedBorder({required this.color, required this.radius});

  final Color color;
  final double radius;

  @override
  void paint(Canvas canvas, Size size) {
    final outline = Path()
      ..addRRect(RRect.fromRectAndRadius(
          (Offset.zero & size).deflate(0.5), Radius.circular(radius)));
    final paint = Paint()
      ..color = color
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1;
    const dash = 4.0, gap = 3.0;
    for (final metric in outline.computeMetrics()) {
      for (var d = 0.0; d < metric.length; d += dash + gap) {
        canvas.drawPath(
            metric.extractPath(d, math.min(d + dash, metric.length)), paint);
      }
    }
  }

  @override
  bool shouldRepaint(_DashedBorder old) =>
      old.color != color || old.radius != radius;
}

/// A dialog in the app's frame: a sentence-case title, actions at the foot.
class CDialog extends StatelessWidget {
  const CDialog({
    super.key,
    required this.title,
    required this.child,
    required this.actions,
  });

  final String title;
  final Widget child;
  final List<Widget> actions;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Dialog(
      backgroundColor: t.surface,
      surfaceTintColor: Colors.transparent,
      elevation: 0,
      insetPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 24),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(CP.rCardLarge),
        side: BorderSide(color: t.line),
      ),
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 440),
        child: Padding(
          padding: const EdgeInsets.fromLTRB(24, 22, 24, 20),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Semantics(
                header: true,
                child: Text(title, style: t.h2),
              ),
              const SizedBox(height: 14),
              Flexible(child: child),
              const SizedBox(height: 20),
              Wrap(
                alignment: WrapAlignment.end,
                spacing: 8,
                runSpacing: 8,
                children: actions,
              ),
            ],
          ),
        ),
      ),
    );
  }
}
