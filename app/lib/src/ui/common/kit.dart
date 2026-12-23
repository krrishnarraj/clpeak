/// The XpuPeak widget kit.
///
/// Built on raw Flutter primitives (`Container`, `GestureDetector`,
/// `MouseRegion`) rather than Material's `Card` / `Chip` / `Switch` /
/// `AppBar` / `NavigationRail` / `ListTile`.  The look is the tokens in
/// [CP]: neutral UI on a white (near-black) ground, a tinted card per
/// processor kind, ink-filled pill actions, Sora throughout.  Two rules hold
/// for everything here:
///
///   * **Nothing animates.**  Press and hover are flat colour swaps, not ink
///     splashes, and disclosure is instant rather than a cross-fade.  Every
///     animated frame is GPU work stolen from the benchmark running
///     underneath (see `app/AGENTS.md`), so the design and the measurement
///     agree here.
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
