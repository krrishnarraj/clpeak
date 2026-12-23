/// Values and badges: a number with its unit, and the small pills and
/// letters that say what a thing is.
library;

import 'package:material_ui/material_ui.dart';

import '../../../theme/xpupeak_theme.dart';

/// A KIND label: CPU, GPU or NPU in a small pill of its tint (or grey).
class CKindLabel extends StatelessWidget {
  const CKindLabel(
    this.kind, {
    super.key,
    this.text,
    this.neutral = false,
    this.small = false,
  });

  final String kind;

  /// What it says; the kind in capitals unless given.
  final String? text;
  final bool neutral;

  /// The phone's 22 px pill.
  final bool small;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final h = t.kind(kind);
    final size = small ? 10.5 : 11.5;
    // Centred across the pill's height only: as wide as its text, wherever
    // it is placed.
    return Container(
      height: small ? 22 : 24,
      padding: EdgeInsets.symmetric(horizontal: small ? 8 : 10),
      decoration: BoxDecoration(
        color: neutral ? t.surface2 : h.tint,
        borderRadius: BorderRadius.circular(CP.rPill),
      ),
      child: Center(
        widthFactor: 1,
        child: Text(
          text ?? kind.toUpperCase(),
          style: t.caps.copyWith(
            fontSize: size,
            letterSpacing: size * (small ? 0.06 : 0.08),
            height: 1,
            color: neutral ? t.ink : h.accent,
          ),
        ),
      ),
    );
  }
}

/// A small pill tag: a status (Imported, Cancelled) or a name (a backend).
class CTag extends StatelessWidget {
  const CTag({
    super.key,
    required this.text,
    this.color,
    this.filled = false,
    this.upper = true,
    this.fill,
  });

  final String text;

  /// The text's colour (and, softly, the fill's, unless [fill] is given).
  final Color? color;

  /// A solid pill of [color] (ink unless given) with inverse text.
  final bool filled;

  /// Capitals with tracking, as a KIND label.  Names with meaningful casing
  /// (`oneAPI`, `ROCm`) and sentence-case statuses pass false.
  final bool upper;

  /// The pill's fill (`warnTint` for a warning).
  final Color? fill;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final c = color ?? t.ink;
    final Color bg, fg;
    if (filled) {
      bg = c;
      fg = t.inkOn;
    } else {
      bg = fill ??
          (color == null
              ? t.surface2
              : c.withValues(alpha: t.isDark ? 0.2 : 0.12));
      fg = c;
    }
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(CP.rPill),
      ),
      child: Text(
        upper ? text.toUpperCase() : text,
        style: upper
            ? t.caps.copyWith(color: fg, height: 1.2)
            : t.small.copyWith(
                fontSize: 11.5, fontWeight: FontWeight.w700, color: fg),
      ),
    );
  }
}

/// A count in a small pill (a nav item's, a tab's).
class CCount extends StatelessWidget {
  const CCount(this.text, {super.key, this.fill, this.color});

  final String text;

  /// `surface2` unless given.
  final Color? fill;

  /// `muted` unless given.
  final Color? color;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Container(
      height: 22,
      constraints: const BoxConstraints(minWidth: 24),
      padding: const EdgeInsets.symmetric(horizontal: 7),
      decoration: BoxDecoration(
        color: fill ?? t.surface2,
        borderRadius: BorderRadius.circular(CP.rPill),
      ),
      child: Center(
        widthFactor: 1,
        child: Text(
          text,
          style: t.small.copyWith(
            fontWeight: FontWeight.w700,
            height: 1,
            color: color ?? t.muted,
            fontFeatures: const [FontFeature.tabularFigures()],
          ),
        ),
      ),
    );
  }
}

/// A flat fraction bar with round ends, never indeterminate.
///
/// None stands beside a reading: the results print the number alone.  One
/// that does draws the reading's size against the largest in its test,
/// whichever direction is better -- scaled by which reading is best, a
/// latency test's shortest time would draw as the longest bar.
class CMeter extends StatelessWidget {
  const CMeter({super.key, required this.fraction, required this.color});

  final double fraction;
  final Color color;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Container(
      height: 6,
      decoration: BoxDecoration(
        color: t.surface2,
        borderRadius: BorderRadius.circular(3),
      ),
      alignment: Alignment.centerLeft,
      child: FractionallySizedBox(
        widthFactor: fraction.clamp(0.0, 1.0),
        child: Container(
          decoration: BoxDecoration(
            color: color,
            borderRadius: BorderRadius.circular(3),
          ),
        ),
      ),
    );
  }
}

/// A value and its unit in tabular figures, optionally on a tint [highlight].
class CValue extends StatelessWidget {
  const CValue({
    super.key,
    required this.value,
    required this.unit,
    this.color,
    this.small = false,
    this.size,
    this.weight,
    this.unitColor,
    this.highlight,
    this.padded = false,
  });

  final String value;
  final String unit;

  /// The number's colour, ink unless given (a kind card's ink).
  final Color? color;

  /// A table cell's size (14.5) rather than a row's (22).
  final bool small;

  /// The number's size, overriding [small]: 44 for a flagship number, 17
  /// for a compare row's.
  final double? size;
  final FontWeight? weight;

  /// The unit's colour, muted unless given (a kind's accent).
  final Color? unitColor;
  final Color? highlight;

  /// Keep the highlight's padding without one, so the values of a column
  /// line up whether or not they are highlighted.  The padding is
  /// outdented: the number itself lines up with the text above and below.
  final bool padded;

  static const _padX = 9.0;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final s = size ?? (small ? 14.5 : 22);
    final w = highlight != null
        ? FontWeight.w800
        : (weight ?? (s >= 20 ? FontWeight.w800 : FontWeight.w700));
    final unitSize = s >= 40 ? 15.0 : (s >= 20 ? 13.0 : 12.5);
    final text = Text.rich(
      TextSpan(children: [
        TextSpan(
          text: value,
          style: t.figure(s, weight: w, color: color ?? t.ink),
        ),
        if (unit.isNotEmpty)
          TextSpan(
            text: s >= 40 ? '  $unit' : ' $unit',
            style: t.small.copyWith(
              fontSize: unitSize,
              fontWeight: s >= 20 ? FontWeight.w700 : FontWeight.w600,
              color: unitColor ?? t.muted,
            ),
          ),
      ]),
      maxLines: 1,
    );
    if (highlight == null && !padded) return text;
    return Transform.translate(
      offset: const Offset(-_padX, 0),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: _padX, vertical: 3),
        decoration: BoxDecoration(
          color: highlight,
          borderRadius: BorderRadius.circular(CP.rHighlight),
        ),
        child: text,
      ),
    );
  }
}

/// A value tile with a caption: on the well, or on a run's tint when better.
class CValueTile extends StatelessWidget {
  const CValueTile({
    super.key,
    required this.value,
    required this.unit,
    this.caption,
    this.highlight,
    this.weight,
    this.size = 26,
  });

  final String value;
  final String unit;
  final String? caption;
  final Color? highlight;

  /// 600 unless given; 800 with a [highlight].
  final FontWeight? weight;
  final double size;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Container(
      padding: const EdgeInsets.fromLTRB(12, 9, 12, 10),
      decoration: BoxDecoration(
        color: highlight ?? t.well,
        borderRadius: BorderRadius.circular(CP.rRow),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: [
          CValue(
            value: value,
            unit: unit,
            size: size,
            weight: weight ??
                (highlight != null ? FontWeight.w800 : FontWeight.w600),
            unitColor: t.ink,
          ),
          if (caption != null && caption!.isNotEmpty)
            Text(caption!, style: t.smallMuted),
        ],
      ),
    );
  }
}

/// A compare's run letter (A to D) on its run's colour, in five sizes.
enum CBadgeSize {
  xs(18, 10),
  sm(20, 10.5),
  md(22, 11.5),
  lg(30, 14),
  xl(36, 16);

  const CBadgeSize(this.diameter, this.fontSize);

  final double diameter;
  final double fontSize;
}

/// A round letter badge: A on run A's blue, B on run B's orange, C on teal,
/// D on purple.
class CLetterBadge extends StatelessWidget {
  const CLetterBadge(
    this.letter, {
    super.key,
    this.size = CBadgeSize.sm,
    this.hue,
  });

  final String letter;
  final CBadgeSize size;
  final RunHue? hue;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final h = hue ?? t.run(letter);
    return Container(
      width: size.diameter,
      height: size.diameter,
      alignment: Alignment.center,
      decoration: BoxDecoration(color: h.fill, shape: BoxShape.circle),
      child: Text(
        letter,
        style: t.small.copyWith(
          fontSize: size.fontSize,
          fontWeight: FontWeight.w800,
          height: 1,
          color: h.onFill,
        ),
      ),
    );
  }
}
