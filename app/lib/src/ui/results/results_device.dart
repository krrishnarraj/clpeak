part of 'results_body.dart';

// The head of a backend's tab: its name, which of its devices is on show,
// and that device's card.

/// The backend's name, with Expand all and Collapse all: labelled on a
/// wide window, glyphs beside the name on a phone.
class _BackendHeading extends StatelessWidget {
  const _BackendHeading({
    required this.backend,
    required this.wide,
    this.onExpandAll,
    this.onCollapseAll,
  });

  final String backend;
  final bool wide;

  /// Null where the device has no test to open.
  final VoidCallback? onExpandAll;
  final VoidCallback? onCollapseAll;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final size = wide ? 28.0 : 24.0;
    final title = Semantics(
      header: true,
      headingLevel: 2,
      child: Text(
        backendTitle(backend),
        style: t.h2.copyWith(
            fontSize: size, height: 1.15, letterSpacing: size * -0.035),
      ),
    );
    final controls = onExpandAll != null;
    return Padding(
      padding: EdgeInsets.only(left: wide ? 4 : 8, right: wide ? 4 : 0),
      child: Row(
        children: [
          Expanded(child: title),
          if (controls) ...[
            SizedBox(width: wide ? 16 : 8),
            QuietPill(
              label: 'Expand all',
              glyph: CGlyphs.expandAll,
              iconOnly: !wide,
              onPressed: onExpandAll,
            ),
            const SizedBox(width: 8),
            QuietPill(
              label: 'Collapse all',
              glyph: CGlyphs.collapseAll,
              iconOnly: !wide,
              onPressed: onCollapseAll,
            ),
          ],
        ],
      ),
    );
  }
}

/// Which of one backend's devices the readings below belong to.  A Wrap,
/// not a horizontal scroller: with many devices the trailing chips sat
/// off-screen with no way (mouse wheel included) to reach them, and a long
/// driver-given name wraps inside its chip rather than being cut.
class _DeviceChips extends StatelessWidget {
  const _DeviceChips({
    required this.runs,
    required this.kinds,
    required this.selectedKey,
    required this.onSelected,
  });

  /// One backend's devices, and each one's kind.
  final List<DeviceRun> runs;
  final List<String> kinds;
  final String selectedKey;
  final ValueChanged<String> onSelected;

  @override
  Widget build(BuildContext context) {
    // A name is not unique: two providers of ONNX Runtime can be on one
    // processor, and MoltenVK shows one GPU twice.
    final titles = deviceTitles([for (final r in runs) r.description]);
    return Semantics(
      container: true,
      label: 'Device',
      child: Wrap(
        spacing: 8,
        runSpacing: 8,
        children: [
          for (var i = 0; i < runs.length; i++)
            CDeviceChip(
              label: titles[i],
              kind: kinds[i].isEmpty ? null : kinds[i],
              selected: runs[i].key == selectedKey,
              onTap: () => onSelected(runs[i].key),
            ),
        ],
      ),
    );
  }
}

/// A device with the processor it is a view of, where one is known: what
/// its card shows.
class _DeviceView {
  const _DeviceView({
    required this.device,
    this.processor,
    this.package,
    this.systemMemoryBytes = 0,
  });

  final DeviceDescription device;
  final ProcessorInfo? processor;
  final PackageInfo? package;

  /// `system.memory_bytes`: a CPU's facts line ends with it.
  final int systemMemoryBytes;

  /// The processor's kind, else the device's type: the card's hue, and
  /// the accent of the readings below it.
  String get kind {
    final k = processor?.kind ?? '';
    return k.isNotEmpty ? k : device.type;
  }
}

/// The device: a card in its kind's tint, headed by the kind and backend
/// and titled with the processor's name, so every backend's card for one
/// processor shares its title; then the device's rows (device_text.dart)
/// -- the processor's hardware, then the software path the backend reaches
/// it by -- and, folded, the backend's extras and what linked the device to
/// its processor.  A live run's card is its saved one: the first event of a
/// device's run carries its type, facts and software, and the processor
/// comes from the catalog the run was launched on.
class _DeviceCard extends StatelessWidget {
  const _DeviceCard({
    super.key,
    required this.view,
    required this.duration,
    required this.wide,
  });

  final String duration;

  final _DeviceView view;
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    final d = view.device;
    final p = view.processor;
    final kind = view.kind;
    final h = t.kind(kind);
    final rows = deviceRows(d,
        processor: p,
        package: view.package,
        systemMemoryBytes: view.systemMemoryBytes);
    final main = [
      for (final r in rows)
        if (!r.extra) (r.label, r.value),
    ];
    final extras = [
      for (final r in rows)
        if (r.extra) (r.label, r.value),
    ];
    final title = p != null && p.name.isNotEmpty ? p.name : d.name;
    final word = kind.isEmpty ? 'DEVICE' : kind.toUpperCase();
    return CKindCard(
      kind: kind,
      label: '$word · ${backendTitle(d.backend).toUpperCase()}',
      title: title,
      trailing: duration.isEmpty
          ? null
          : Padding(
              padding: const EdgeInsets.only(left: 12),
              child: Text(
                duration,
                semanticsLabel: 'Device duration, $duration',
                style: t.figure(wide ? 14 : 13,
                    weight: FontWeight.w600, color: h.tintSub),
              ),
            ),
      compact: !wide,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (main.isNotEmpty)
            FactGrid(entries: main, hue: h, compact: !wide),
          if (extras.isNotEmpty) ...[
            if (main.isNotEmpty) SizedBox(height: wide ? 10 : 6),
            CExpander(
              header: (context, open) => Padding(
                padding: const EdgeInsets.symmetric(vertical: 11),
                child: Row(
                  children: [
                    Transform.rotate(
                      angle: open ? 0 : -math.pi / 2,
                      child: CGlyph(CGlyphs.chevronDown,
                          size: 16, color: h.tintSub, stroke: 2.2),
                    ),
                    const SizedBox(width: 6),
                    Flexible(
                      // The extras are the backend's own; Linked by alone
                      // where it has none.
                      child: Text(
                        d.properties.any((p) => p.value.isNotEmpty)
                            ? deviceExtrasTitle(d.backend)
                            : 'Linked by',
                        style: t.small.copyWith(
                            fontSize: wide ? 13 : 12.5,
                            fontWeight: FontWeight.w600,
                            color: h.tintSub),
                      ),
                    ),
                  ],
                ),
              ),
              child: Padding(
                padding: const EdgeInsets.only(top: 2, bottom: 4),
                child: FactGrid(entries: extras, hue: h, compact: !wide),
              ),
            ),
          ],
        ],
      ),
    );
  }
}
