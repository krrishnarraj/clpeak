/// The XpuPeak widget kit, on raw Flutter primitives (`Container`,
/// `GestureDetector`, `MouseRegion`) rather than Material's widgets.  The look
/// is the tokens in [CP] (app/AGENTS.md, Design language).  Two rules hold for
/// everything here:
///
///   * **Nothing animates.**  Press and hover are flat colour swaps, not ink
///     splashes, and disclosure is instant rather than a cross-fade: every
///     animated frame is GPU work stolen from the benchmark running
///     underneath (app/AGENTS.md, Traps).
///   * **Every control is a real control.**  [CTap] gives each one a 44 px
///     target, keyboard focus (Enter / Space activate it, a ring shows where
///     focus is) and the semantics of what it is: a button, a selected tab,
///     a toggled switch, an expanded fold.
///
/// This file is the one import; each kind of piece has its own in `kit/`.
library;

export 'kit/buttons.dart';
export 'kit/controls.dart';
export 'kit/glyphs.dart';
export 'kit/page.dart';
export 'kit/rows.dart';
export 'kit/surfaces.dart';
export 'kit/tabs.dart';
export 'kit/tap.dart';
export 'kit/values.dart';
