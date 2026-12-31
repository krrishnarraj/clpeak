import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../../model/catalog.dart';
import '../../model/device_text.dart';
import '../../model/run_config.dart';
import '../../services/benchmark_service.dart';
import '../../services/resume_offer.dart';
import '../../services/settings_service.dart';
import '../../theme/xpupeak_theme.dart';
import '../app.dart';
import '../common/kit.dart';
import '../results/results_screen.dart';
import '../run_config/run_config_screen.dart';
import 'processor_groups.dart';

/// The Benchmark tab while no run is in flight: a run the app died in, to
/// be continued; the full run and the way to a custom one; this system's
/// processors, each with the devices that reach it; and the backends that
/// reach none, each with why.
class DashboardScreen extends StatelessWidget {
  const DashboardScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final service = context.watch<BenchmarkService>();
    final catalog = service.catalog;
    final usable = catalog.usable;
    final unusable = [
      for (final b in catalog.backends)
        if (!usable.contains(b)) b,
    ];
    final devices = usable.fold<int>(0, (n, b) => n + b.deviceCount);
    final wide = cIsWide(context);
    final side = wide ? 34.0 : 16.0;

    final sections = <Widget>[
      if (service.resumeOffer case final offer?)
        _ResumePanel(service: service, offer: offer),
      if (!service.catalogReady)
        // Static text, no animation: the frame budget belongs to the
        // benchmarks, and enumeration finishes in seconds anyway.
        const _Waiting(
          title: 'Detecting devices…',
          detail: 'Probing backends. The app is usable meanwhile.',
        )
      else if (service.catalogError case final error?)
        // The scan itself failed (the library would not load, its catalog
        // would not parse): say why, since "no devices" would blame the
        // hardware.
        _Waiting(
          title: "Couldn't detect devices",
          detail: '${error.endsWith('.') ? error : '$error.'} '
              'History still works.',
        )
      else if (usable.isEmpty) ...[
        const _Waiting(
          title: 'No compute devices found',
          detail: 'No backend could enumerate a device on this system.',
        ),
        if (unusable.isNotEmpty) _Unavailable(backends: unusable),
      ] else ...[
        _Labelled(
          label: 'Run benchmark',
          child: _RunLauncher(service: service, deviceCount: devices),
        ),
        _Labelled(
          label: 'This system',
          trailing: '${usable.length} '
              '${usable.length == 1 ? 'backend' : 'backends'} · '
              '$devices ${devices == 1 ? 'device' : 'devices'}',
          child: ProcessorGrid(children: [
            for (final group in groupDevices(catalog, empty: true))
              _ProcessorCard(group: group, compact: !wide),
          ]),
        ),
        if (unusable.isNotEmpty) _Unavailable(backends: unusable),
      ],
    ];

    return Scaffold(
      body: SafeArea(
        child: ListView(
          padding: EdgeInsets.only(bottom: wide ? 44 : 28),
          children: [
            // The sidebar carries the mark on desktop; a phone has only
            // this screen to.
            wide
                ? const CHeader(title: 'Benchmark')
                : _Masthead(version: service.version),
            for (var i = 0; i < sections.length; i++)
              Padding(
                padding: EdgeInsets.fromLTRB(side,
                    i == 0 ? (wide ? 14 : 12) : (wide ? 30 : 24), side, 0),
                child: sections[i],
              ),
          ],
        ),
      ),
    );
  }
}

/// The phone's head: the app mark, the name and the version.
class _Masthead extends StatelessWidget {
  const _Masthead({required this.version});

  final String version;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Padding(
      padding: const EdgeInsets.fromLTRB(22, 16, 22, 6),
      child: Row(
        children: [
          const CAppMark(size: 36),
          const SizedBox(width: 12),
          Expanded(
            child: Text('XpuPeak',
                style: t.wordmark.copyWith(fontSize: 24),
                maxLines: 1,
                overflow: TextOverflow.ellipsis),
          ),
          const SizedBox(width: 12),
          Text('v$version',
              style: t.caption.copyWith(
                  fontFeatures: const [FontFeature.tabularFigures()])),
        ],
      ),
    );
  }
}

/// A section's head in capitals over what it holds.
class _Labelled extends StatelessWidget {
  const _Labelled({required this.label, required this.child, this.trailing});

  final String label;
  final String? trailing;
  final Widget child;

  @override
  Widget build(BuildContext context) => Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          CSection(label: label, trailing: trailing),
          SizedBox(height: cIsWide(context) ? 12 : 10),
          child,
        ],
      );
}

/// Detecting, or nothing found: a title and a line in a dashed box.
class _Waiting extends StatelessWidget {
  const _Waiting({required this.title, required this.detail});

  final String title;
  final String detail;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return CEmptyBox(
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 36),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(title,
              style: t.title.copyWith(fontSize: 16),
              textAlign: TextAlign.center),
          const SizedBox(height: 4),
          Text(detail, style: t.prose, textAlign: TextAlign.center),
        ],
      ),
    );
  }
}

/// The backends in this build that reach no device here, one line each with
/// why: a runtime not installed, no device, a scan that crashed ("the device
/// scan crashed (signal 6, SIGABRT)").  Quiet, under what can run: it
/// explains an absence and offers nothing to do.
class _Unavailable extends StatelessWidget {
  const _Unavailable({required this.backends});

  final List<CatalogBackend> backends;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final wide = cIsWide(context);
    final line = t.caption.copyWith(fontSize: wide ? 13 : 12.5);
    final name = line.copyWith(color: t.ink, fontWeight: FontWeight.w700);

    Widget row(CatalogBackend b, {required bool rule}) => CRow(
          rule: rule,
          padding: wide
              ? const EdgeInsets.fromLTRB(20, 11, 20, 11)
              : const EdgeInsets.fromLTRB(18, 10, 18, 10),
          child: Text.rich(
            TextSpan(children: [
              TextSpan(text: backendTitle(b.name), style: name),
              // An available backend that listed nothing gives no reason
              // of its own.
              TextSpan(
                  text: ' — '
                      '${b.reason.isNotEmpty ? b.reason : 'no devices found'}'),
            ]),
            style: line,
          ),
        );

    return _Labelled(
      label: 'Not available',
      trailing: '${backends.length} '
          '${backends.length == 1 ? 'backend' : 'backends'}',
      child: CPanel(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            for (var i = 0; i < backends.length; i++)
              row(backends[i], rule: i < backends.length - 1),
          ],
        ),
      ),
    );
  }
}

/// The full run -- every detected device, every category, the default
/// budgets -- and the way to choose instead.
class _RunLauncher extends StatelessWidget {
  const _RunLauncher({required this.service, required this.deviceCount});

  final BenchmarkService service;
  final int deviceCount;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final wide = cIsWide(context);
    final deviceLabel = deviceCount == 1
        ? 'the detected device'
        : 'all $deviceCount detected devices';

    // Runs need a complete catalog: device indices are positions in the
    // enumerated list.  The button enables itself when probing lands.
    final ready = service.catalogReady;

    final run = CButton(
      label: ready ? 'Full run' : 'Detecting…',
      glyph: CGlyphs.play,
      kind: CButtonKind.primary,
      stretch: !wide,
      onPressed: ready
          ? () => service.start(
              preset: RunPreset.full,
              verbose: context.read<SettingsService>().verbose)
          : null,
    );
    final customize = CButton(
      label: 'Custom run',
      onPressed: () => Navigator.of(context).push(RunConfigScreen.route()),
    );

    return CPanel(
      padding: wide
          ? const EdgeInsets.fromLTRB(24, 20, 24, 22)
          : const EdgeInsets.fromLTRB(18, 16, 18, 18),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text(
            'Measures compute, bandwidth and latency on $deviceLabel.',
            style: t.title.copyWith(fontSize: wide ? 17 : 16, height: 1.35),
          ),
          const SizedBox(height: 4),
          Text('Custom run picks the devices, the test categories and the '
              'time budgets.',
              style: t.caption.copyWith(fontSize: wide ? 13.5 : 13)),
          SizedBox(height: wide ? 18 : 16),
          if (wide)
            Wrap(
              spacing: 10,
              runSpacing: 10,
              children: [run, customize],
            )
          else ...[
            run,
            const SizedBox(height: 10),
            SizedBox(height: 46, child: customize),
          ],
        ],
      ),
    );
  }
}

/// The newest run the app died in, while it can be continued: what
/// happened, what it saved, and Continue -- which runs only what is left,
/// into the same result (`--resume`).
class _ResumePanel extends StatelessWidget {
  const _ResumePanel({required this.service, required this.offer});

  final BenchmarkService service;
  final ResumeOffer offer;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final wide = cIsWide(context);
    final saved = offer.testsSaved;
    final detail = [
      saved == 0
          ? 'Nothing had finished yet; Continue starts it again under the same name.'
          : '$saved ${saved == 1 ? 'test is' : 'tests are'} saved. Continue runs '
              'only what is left and keeps both parts as one result.',
      if (offer.skipCrashed)
        'The test it stopped in is not run again, since it would most likely '
            'stop it again.',
    ].join(' ');

    return CPanel(
      color: t.surface2,
      outlined: false,
      padding: wide
          ? const EdgeInsets.fromLTRB(24, 20, 24, 20)
          : const EdgeInsets.fromLTRB(18, 16, 18, 16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          CTag(
            text: 'Did not finish',
            upper: false,
            color: t.warnInk,
            fill: t.warnTint,
          ),
          const SizedBox(height: 10),
          Text(offer.headline,
              style: t.title.copyWith(fontSize: wide ? 17 : 16, height: 1.35)),
          const SizedBox(height: 4),
          Text(detail, style: t.prose),
          const SizedBox(height: 16),
          Wrap(
            spacing: 8,
            runSpacing: 8,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              CButton(
                label: 'Continue',
                glyph: CGlyphs.play,
                kind: CButtonKind.primary,
                onPressed: () => service.resume(offer),
              ),
              if (saved > 0)
                CButton(
                  label: "View what's saved",
                  onPressed: () => openCheckpoint(context,
                      id: offer.id, startedAt: offer.startedAt),
                ),
              CButton(
                label: 'Dismiss',
                kind: CButtonKind.quiet,
                onPressed: service.dismissResumeOffer,
              ),
            ],
          ),
        ],
      ),
    );
  }
}

/// A processor in its kind's tint -- its label, name and facts line -- and
/// each backend's view of it: the backend's name and the device's line, the
/// software path it reaches the processor by.
class _ProcessorCard extends StatelessWidget {
  const _ProcessorCard({required this.group, required this.compact});

  final ProcessorGroup group;
  final bool compact;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final h = t.kind(group.kind);
    final sub = t.caption.copyWith(fontSize: compact ? 12.5 : 13, color: h.tintSub);
    return CKindCard(
      kind: group.kind,
      label: group.label,
      title: group.name,
      compact: compact,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (group.facts.isNotEmpty) Text(group.facts, style: sub),
          if (group.devices.isEmpty) ...[
            if (group.facts.isNotEmpty) const SizedBox(height: 10),
            Text('No backend reaches it.', style: sub),
          ] else ...[
            SizedBox(height: group.facts.isEmpty ? 2 : 12),
            for (final g in group.devices)
              _DeviceLine(device: g, kind: group.kind),
          ],
        ],
      ),
    );
  }
}

class _DeviceLine extends StatelessWidget {
  const _DeviceLine({required this.device, required this.kind});

  final GroupDevice device;
  final String kind;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final h = t.kind(kind);
    final line = device.line;
    return Container(
      padding: const EdgeInsets.symmetric(vertical: 10),
      decoration: BoxDecoration(
        border: Border(top: BorderSide(color: h.rule)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(backendTitle(device.backend.name),
              style: t.title.copyWith(fontSize: 14.5, color: h.tintInk)),
          // Wraps rather than ellipsizes: an implementation's version and
          // the API under it are the tail of the line, and what tells two
          // paths to one processor apart.
          if (line.isNotEmpty) ...[
            const SizedBox(height: 1),
            Text(line,
                style: t.small.copyWith(fontSize: 12.5, color: h.tintSub)),
          ],
        ],
      ),
    );
  }
}
