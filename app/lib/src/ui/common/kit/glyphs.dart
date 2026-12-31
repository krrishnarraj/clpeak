/// The app's icons ([CGlyphs]) and what draws them ([CGlyph]).
library;

import 'package:material_ui/material_ui.dart';

import '../../../theme/xpupeak_theme.dart';

/// The app's line icons, as SVG path data on a 24-unit grid (the design's
/// own icons; [CGlyph] draws them).
abstract final class CGlyphs {
  // Navigation.
  static const bench = 'M4 15a8 8 0 1 1 16 0M12 15l4-5M7 19h10';
  static const history =
      'M3.5 12a8.5 8.5 0 1 0 2.5-6M3.5 4.5v4h4M12 8v4.5l3 2';
  static const settings = 'M4 8h9M17 8h3M4 16h3M11 16h9'
      'M13 8a2 2 0 1 0 4 0a2 2 0 1 0-4 0M7 16a2 2 0 1 0 4 0a2 2 0 1 0-4 0';
  static const about = 'M4 12a8 8 0 1 0 16 0a8 8 0 1 0-16 0M12 11v5M12 8v0.5';

  /// The app mark's peak line.
  static const peak = 'M3 18l6-10 4 6 2-3 6 7';

  /// Run (drawn filled).
  static const play = 'M7 4.5v15l13-7.5z';

  /// Pause a run: two bars.
  static const pause = 'M8.5 5v14M15.5 5v14';

  /// Cancel, close.
  static const close = 'M6 6l12 12M18 6L6 18';

  static const back = 'M15 6l-6 6 6 6';
  static const forward = 'M9 6l6 6-6 6';
  static const chevronDown = 'M6 9l6 6 6-6';
  static const expandAll = 'M7 4.5l5 5 5-5M7 14.5l5 5 5-5';
  static const collapseAll = 'M7 9.5l5-5 5 5M7 19.5l5-5 5 5';
  static const search =
      'M10.5 17a6.5 6.5 0 1 0 0-13a6.5 6.5 0 0 0 0 13zM15.5 15.5L20 20';

  /// Share / export: an arrow up out of a tray.
  static const upload = 'M12 15V3.5M7.5 8L12 3.5 16.5 8M5 12v7.5h14V12';

  /// Import: an arrow down into a tray.
  static const download = 'M12 3.5V15M7.5 10.5L12 15l4.5-4.5M5 15v4.5h14V15';

  /// Swap A and B.
  static const swap = 'M4 8h15l-4-4M20 16H5l4 4';

  /// Two processors paired.
  static const pair = 'M4 12h16M8 8l-4 4 4 4M16 8l4 4-4 4';

  static const check = 'M5 12.5l4.5 4.5L19 7.5';

  /// Opens outside the app.
  static const external = 'M14 4h6v6M20 4l-9 9M18 14v5.5H4.5V6H10';

  /// A row's actions menu (drawn filled).
  static const more = 'M6 13.5a1.5 1.5 0 1 0 0-3a1.5 1.5 0 0 0 0 3z'
      'M12 13.5a1.5 1.5 0 1 0 0-3a1.5 1.5 0 0 0 0 3z'
      'M18 13.5a1.5 1.5 0 1 0 0-3a1.5 1.5 0 0 0 0 3z';

  /// A number that is a headline (drawn filled).
  static const star = 'M12.0 2.1L14.7 8.9L22.0 9.4'
      'L16.4 14.0L18.2 21.1L12.0 17.2L5.8 21.1L7.6 14.0L2.0 9.4L9.3 8.9Z';
}

/// A line icon drawn from SVG path data ([CGlyphs]), in the text colour.
class CGlyph extends StatelessWidget {
  const CGlyph(
    this.path, {
    super.key,
    this.size = 20,
    this.color,
    this.stroke = 1.9,
    this.fill = false,
    this.semanticLabel,
  });

  final String path;
  final double size;
  final Color? color;

  /// Stroke width in grid units (of 24).
  final double stroke;
  final bool fill;
  final String? semanticLabel;

  static final _parsed = <String, Path>{};

  @override
  Widget build(BuildContext context) {
    final c = color ??
        DefaultTextStyle.of(context).style.color ??
        CP.of(context).ink;
    final glyph = SizedBox.square(
      dimension: size,
      child: CustomPaint(
        painter: _GlyphPainter(
          _parsed.putIfAbsent(path, () => _parseSvgPath(path)),
          c,
          stroke,
          fill,
        ),
      ),
    );
    return semanticLabel == null
        ? ExcludeSemantics(child: glyph)
        : Semantics(label: semanticLabel, image: true, child: glyph);
  }
}

class _GlyphPainter extends CustomPainter {
  const _GlyphPainter(this.path, this.color, this.stroke, this.fill);

  final Path path;
  final Color color;
  final double stroke;
  final bool fill;

  @override
  void paint(Canvas canvas, Size size) {
    canvas.save();
    canvas.scale(size.width / 24, size.height / 24);
    canvas.drawPath(
      path,
      Paint()
        ..color = color
        ..style = fill ? PaintingStyle.fill : PaintingStyle.stroke
        ..strokeWidth = stroke
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round,
    );
    canvas.restore();
  }

  @override
  bool shouldRepaint(_GlyphPainter old) =>
      old.path != path ||
      old.color != color ||
      old.stroke != stroke ||
      old.fill != fill;
}

/// SVG path data -- the commands the design's icons use (M L H V A C Z,
/// absolute and relative, with implicit repeats) -- as a [Path].  Stops at
/// anything else, keeping what it drew.
Path _parseSvgPath(String d) {
  final tokens = <Object>[];
  final number = RegExp(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?');
  var at = 0;
  while (at < d.length) {
    final c = d[at];
    if ('MmLlHhVvAaCcZz'.contains(c)) {
      tokens.add(c);
      at++;
    } else if (' ,\t\r\n'.contains(c)) {
      at++;
    } else {
      final m = number.matchAsPrefix(d, at);
      if (m == null) break;
      tokens.add(double.parse(m[0]!));
      at = m.end;
    }
  }

  final path = Path();
  var i = 0;
  var cmd = '';
  double x = 0, y = 0, startX = 0, startY = 0;
  double n() => tokens[i++] as double;
  try {
    while (i < tokens.length) {
      final token = tokens[i];
      if (token is String) {
        cmd = token;
        i++;
        if (cmd == 'Z' || cmd == 'z') {
          path.close();
          x = startX;
          y = startY;
          continue;
        }
      } else if (cmd.isEmpty || cmd == 'Z' || cmd == 'z') {
        break;
      }
      final rel = cmd == cmd.toLowerCase();
      switch (cmd.toUpperCase()) {
        case 'M':
          final dx = n(), dy = n();
          x = rel ? x + dx : dx;
          y = rel ? y + dy : dy;
          path.moveTo(x, y);
          startX = x;
          startY = y;
          // Further pairs after a move are lines.
          cmd = rel ? 'l' : 'L';
        case 'L':
          final dx = n(), dy = n();
          x = rel ? x + dx : dx;
          y = rel ? y + dy : dy;
          path.lineTo(x, y);
        case 'H':
          final dx = n();
          x = rel ? x + dx : dx;
          path.lineTo(x, y);
        case 'V':
          final dy = n();
          y = rel ? y + dy : dy;
          path.lineTo(x, y);
        case 'A':
          final rx = n(), ry = n(), rotation = n();
          final large = n() != 0, sweep = n() != 0;
          final dx = n(), dy = n();
          x = rel ? x + dx : dx;
          y = rel ? y + dy : dy;
          path.arcToPoint(Offset(x, y),
              radius: Radius.elliptical(rx, ry),
              rotation: rotation,
              largeArc: large,
              clockwise: sweep);
        case 'C':
          final x1 = n(), y1 = n(), x2 = n(), y2 = n(), dx = n(), dy = n();
          final ox = rel ? x : 0.0, oy = rel ? y : 0.0;
          path.cubicTo(ox + x1, oy + y1, ox + x2, oy + y2, ox + dx, oy + dy);
          x = ox + dx;
          y = oy + dy;
        default:
          return path;
      }
    }
  } on Object {
    // Malformed data: keep what was drawn.
  }
  return path;
}
