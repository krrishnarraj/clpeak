import 'dart:async';

import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../../model/run_document.dart';
import '../../services/benchmark_service.dart';
import '../../services/settings_service.dart';
import '../../theme/xpupeak_theme.dart';
import '../common/format.dart';
import '../common/kit.dart';
import '../dashboard/processor_groups.dart';
import '../results/results_body.dart';

/// The in-flight run: one bar over the live results -- the run's state,
/// the elapsed clock, Pause and Cancel -- pinned above the backend tabs, so
/// the results keep the screen.
///
/// This screen is deliberately animation-free.  Every frame it presents is
/// GPU work on the very device being benchmarked (the process shows up as
/// `C+G` in nvidia-smi), and a continuously-animating indicator costs the
/// running benchmark 10-15% of its score.  So: no spinner, no progress bar,
/// no implicit animation, no tooltip -- the state is a static dot and a
/// chip's colour, and liveness is carried by the once-a-second elapsed
/// clock and the results landing below.  The screen rebuilds only on
/// [BenchmarkService]'s coalesced tick, and `_ElapsedClock` repaints a
/// single Text rather than the screen.
class LiveRunScreen extends StatelessWidget {
  const LiveRunScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final service = context.watch<BenchmarkService>();
    final wide = cIsWide(context);
    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            Padding(
              padding: wide
                  ? const EdgeInsets.fromLTRB(34, 24, 34, 4)
                  : const EdgeInsets.fromLTRB(16, 12, 16, 0),
              child: _ControlBar(service: service),
            ),
            Expanded(
              child: ResultsBody(
                document: service.document,
                // Where the live card takes its processor from: the run
                // links its devices only before the save.
                deviceCatalog: service.catalog,
                showDiagnostics: context
                    .select<SettingsService, bool>((s) => s.verbose),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// The run's state as a chip in the colour of the kind of device being
/// measured (CPU blue, GPU green, NPU violet), neutral while nothing is,
/// warm while the device cools; the elapsed clock beside it; Pause and
/// Cancel at the end -- labelled on a wide window, round glyphs on a phone.
class _ControlBar extends StatelessWidget {
  const _ControlBar({required this.service});

  final BenchmarkService service;

  /// The device the run is on: the newest the run has reached, once its
  /// backend is the one in flight -- a resumed run's checkpoint ends with
  /// the device it stopped in.
  DeviceRun? _inFlight() {
    final runs = service.document.runs;
    if (runs.isEmpty || service.currentBackend.isEmpty) return null;
    return runs.last.backend == service.currentBackend ? runs.last : null;
  }

  /// The device's kind, from the catalog it was listed in (a live run's
  /// devices name no processor until the file is linked and saved), else
  /// its type.
  String _kindOf(DeviceRun run) {
    final catalog = service.catalog;
    final listed =
        catalog.deviceFor(run.backend, index: run.index, name: run.device);
    if (listed != null) return kindOfDevice(catalog, listed);
    return run.type.isEmpty ? 'other' : run.type;
  }

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final wide = cIsWide(context);
    final s = service;
    final cancelling = s.state == BenchmarkState.cancelling;
    final measuring = !cancelling && !s.paused && !s.coolingDown;
    final cooling = !cancelling && !s.paused && s.coolingDown;
    final device = s.initializingBackend ? null : _inFlight();
    final kind = measuring && device != null ? _kindOf(device) : 'other';

    final Color fill, accent;
    if (cooling) {
      fill = t.warnTint;
      accent = t.warnInk;
    } else {
      final h = t.kind(kind);
      fill = h.tint;
      accent = h.accent;
    }

    final state = cancelling
        ? 'CANCELLING'
        : s.paused
            ? (s.held ? 'PAUSED' : 'PAUSING')
            : cooling
                ? 'COOLING DOWN'
                : s.initializingBackend
                    ? '${s.currentBackend.toUpperCase()} · ${wide ? 'INITIALIZING' : 'INIT'}'
                    : kind == 'other'
                        ? 'RUNNING'
                        : 'RUNNING · ${kind.toUpperCase()}';

    final chip = Container(
      height: wide ? 32 : 30,
      padding: const EdgeInsets.symmetric(horizontal: 12),
      decoration: BoxDecoration(
        color: fill,
        borderRadius: BorderRadius.circular(CP.rPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          // A static dot rather than a spinner, for the reason above:
          // filled while the run measures, a ring while it does not.
          Container(
            width: 8,
            height: 8,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: measuring ? accent : null,
              border: measuring ? null : Border.all(color: accent, width: 1.5),
            ),
          ),
          const SizedBox(width: 8),
          Flexible(
            // The screen's heading: what the run is doing.
            child: Semantics(
              header: true,
              headingLevel: 1,
              child: Text(
                state,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: t.capsHead.copyWith(
                    fontSize: wide ? 12.5 : 12,
                    fontWeight: FontWeight.w700,
                    color: accent),
              ),
            ),
          ),
        ],
      ),
    );

    // Its own layer: the tick repaints the clock alone.
    final clock = RepaintBoundary(
      child: _ElapsedClock(
          style: t.figure(wide ? 17 : 16, weight: FontWeight.w700)),
    );

    final pausing = s.paused;
    final List<Widget> actions;
    if (wide) {
      actions = [
        if (!cancelling)
          // Held at the next boundary between readings, so no reading
          // measures the pause (include/common/screen_hold.h).
          CButton(
            label: pausing ? 'Resume' : 'Pause',
            glyph: pausing ? CGlyphs.play : null,
            kind: pausing ? CButtonKind.primary : CButtonKind.ghost,
            onPressed: () => s.setPaused(!pausing),
          ),
        CButton(
          label: cancelling ? 'Cancelling…' : 'Cancel',
          danger: !cancelling,
          onPressed: cancelling ? null : s.cancel,
        ),
      ];
    } else {
      actions = [
        if (!cancelling)
          _RoundButton(
            glyph: pausing ? CGlyphs.play : CGlyphs.pause,
            label: pausing ? 'Resume' : 'Pause',
            primary: pausing,
            onPressed: () => s.setPaused(!pausing),
          ),
        _RoundButton(
          glyph: CGlyphs.close,
          label: cancelling ? 'Cancelling…' : 'Cancel',
          danger: !cancelling,
          onPressed: cancelling ? null : s.cancel,
        ),
      ];
    }

    return Container(
      padding: wide
          ? const EdgeInsets.fromLTRB(10, 8, 8, 8)
          : const EdgeInsets.fromLTRB(8, 6, 6, 6),
      decoration: BoxDecoration(
        color: t.surface,
        border: Border.all(color: t.line),
        borderRadius: BorderRadius.circular(wide ? CP.rCard : 22),
      ),
      child: Row(
        children: [
          Expanded(
            child: Row(
              children: [
                Flexible(child: chip),
                SizedBox(width: wide ? 14 : 10),
                clock,
              ],
            ),
          ),
          const SizedBox(width: 8),
          for (var i = 0; i < actions.length; i++) ...[
            if (i > 0) const SizedBox(width: 8),
            actions[i],
          ],
        ],
      ),
    );
  }
}

/// A phone's Pause, Resume or Cancel: a round 44 px pill of the same three
/// kinds as [CButton] -- outlined, ink-filled, or outlined in the danger
/// colour -- with no tooltip, which would animate (see [LiveRunScreen]).
class _RoundButton extends StatelessWidget {
  const _RoundButton({
    required this.glyph,
    required this.label,
    required this.onPressed,
    this.primary = false,
    this.danger = false,
  });

  final String glyph;

  /// Read as the button's name.
  final String label;
  final VoidCallback? onPressed;
  final bool primary;
  final bool danger;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final enabled = onPressed != null;
    return CTap(
      onTap: onPressed,
      semanticLabel: label,
      focusRadius: BorderRadius.circular(CP.rPill),
      builder: (context, hovered, pressed) {
        final Color fg, border;
        Color bg = Colors.transparent;
        if (primary) {
          fg = t.inkOn;
          border = t.ink;
          bg = pressed ? t.ink.withValues(alpha: 0.78) : t.ink;
        } else {
          fg = !enabled ? t.muted : (danger ? t.danger : t.ink);
          border = !enabled ? t.line : fg;
          if (pressed) bg = t.surface2;
        }
        return Container(
          width: 44,
          height: 44,
          alignment: Alignment.center,
          decoration: BoxDecoration(
            color: bg,
            shape: BoxShape.circle,
            border: Border.all(color: border, width: 1.5),
          ),
          child: CGlyph(glyph,
              size: 18,
              color: fg,
              stroke: glyph == CGlyphs.pause ? 2.6 : 2.2,
              fill: glyph == CGlyphs.play),
        );
      },
    );
  }
}

/// The elapsed-time readout, ticking once a second on its own.
///
/// Isolated from the rest of the live screen so the tick costs one Text
/// repaint per second rather than a full rebuild of the results list — and
/// so the run never pays for a continuously-animating widget.
class _ElapsedClock extends StatefulWidget {
  const _ElapsedClock({this.style});

  final TextStyle? style;

  @override
  State<_ElapsedClock> createState() => _ElapsedClockState();
}

class _ElapsedClockState extends State<_ElapsedClock> {
  Timer? _ticker;

  @override
  void initState() {
    super.initState();
    _ticker = Timer.periodic(const Duration(seconds: 1), (_) {
      if (mounted) setState(() {});
    });
  }

  @override
  void dispose() {
    _ticker?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Text(
        formatDuration(context.read<BenchmarkService>().elapsed),
        style: widget.style,
      );
}
