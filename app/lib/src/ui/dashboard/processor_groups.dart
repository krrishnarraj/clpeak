/// The device catalog as the dashboard and the custom run show it: a card
/// per processor, holding every listed device that is a view of it.
library;

import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import '../../model/catalog.dart';
import '../../model/device_text.dart';
import '../../model/run_config.dart';
import '../common/format.dart';

/// Cards side by side, as many to a row as fit at [minWidth] and the cards
/// of a row as tall as its tallest; one above the other below [twoUp].
class ProcessorGrid extends StatelessWidget {
  const ProcessorGrid({
    super.key,
    required this.children,
    this.minWidth = 280,
    this.gap = 16,
    this.twoUp = 600,
  });

  final List<Widget> children;
  final double minWidth;
  final double gap;

  /// The narrowest width that sets cards side by side.
  final double twoUp;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(builder: (context, c) {
      if (c.maxWidth < twoUp || children.length < 2) {
        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            for (var i = 0; i < children.length; i++) ...[
              if (i > 0) SizedBox(height: gap * 0.75),
              children[i],
            ],
          ],
        );
      }
      final columns = math.max(
          1,
          math.min(children.length,
              ((c.maxWidth + gap) / (minWidth + gap)).floor()));
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          for (var row = 0; row * columns < children.length; row++) ...[
            if (row > 0) SizedBox(height: gap),
            IntrinsicHeight(
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  for (var col = 0; col < columns; col++) ...[
                    if (col > 0) SizedBox(width: gap),
                    Expanded(
                      child: row * columns + col < children.length
                          ? children[row * columns + col]
                          : const SizedBox.shrink(),
                    ),
                  ],
                ],
              ),
            ),
          ],
        ],
      );
    });
  }
}

/// One listed device with the backend that lists it, and its line on its
/// card.
class GroupDevice {
  const GroupDevice(this.backend, this.device, {this.line = ''});

  final CatalogBackend backend;
  final CatalogDevice device;

  /// What the card shows after the backend's name: the device's line
  /// (device_text.dart) -- its software path, never its name or the
  /// hardware, which the card's head holds.  A card of devices nothing
  /// linked has no processor to name, so there it starts with the device's
  /// own name.
  final String line;

  /// How [RunConfig] names it within its backend.
  DeviceRef get ref => deviceRef(device);
}

/// One card: a processor and its devices in run order (by backend, then
/// index).  From a catalog without the hardware (an older native library),
/// or for devices nothing linked, the devices of one kind instead, with no
/// processor name: which of them share a processor is not known then.
class ProcessorGroup {
  const ProcessorGroup({
    required this.kind,
    required this.label,
    this.name,
    this.facts = '',
    this.devices = const [],
  });

  /// `cpu`, `gpu`, `npu`, …: the card's hue.
  final String kind;

  /// The card's capitals line: `GPU · 16 CORES` (the processor's label),
  /// or `GPU · 3 DEVICES` for the devices of a kind.
  final String label;

  /// The processor's name; null for the devices of a kind.
  final String? name;

  /// The processor's facts line (device_text.dart).
  final String facts;

  final List<GroupDevice> devices;
}

/// The kind of a listed device: its processor's, else its type (a word of
/// the vocabulary), else `other`.
String kindOfDevice(BackendCatalog catalog, CatalogDevice device) {
  final kind = catalog.processorById(device.processor)?.kind ?? '';
  if (kind.isNotEmpty) return kind;
  return device.type.isEmpty ? 'other' : device.type;
}

/// The catalog's usable devices, a card per processor in the order a run
/// numbers them, then the devices nothing linked, by kind.  With [empty],
/// the host CPU gets a card when no listed device reaches it too (the
/// dashboard says so; the custom run has nothing to offer on it); a GPU only
/// the OS lists never does.
List<ProcessorGroup> groupDevices(BackendCatalog catalog,
    {bool empty = false}) {
  final all = [
    for (final b in catalog.usable)
      for (final d in b.devices) GroupDevice(b, d),
  ];
  // Each card's rows with their lines, twins of one backend marked.
  List<GroupDevice> lined(List<GroupDevice> mine, {bool named = false}) {
    final lines = deviceLines([for (final g in mine) g.device]);
    return [
      for (var i = 0; i < mine.length; i++)
        GroupDevice(mine[i].backend, mine[i].device,
            line: named
                ? [mine[i].device.name, lines[i]]
                    .where((s) => s.isNotEmpty)
                    .join(' · ')
                : lines[i]),
    ];
  }

  final groups = <ProcessorGroup>[];
  final claimed = <CatalogDevice>{};
  for (final processor in catalog.processors) {
    final mine = [
      for (final g in all)
        if (g.device.processor == processor.id) g,
    ];
    if (mine.isEmpty && !(empty && processor.kind == 'cpu')) continue;
    claimed.addAll([for (final g in mine) g.device]);
    final kind = processor.kind.isNotEmpty
        ? processor.kind
        : (mine.isEmpty ? 'other' : kindOfDevice(catalog, mine.first.device));
    final label = processorLabel(processor);
    groups.add(ProcessorGroup(
      kind: kind,
      label: label.isEmpty ? _kindWord(kind) : capitals(label),
      name: processor.name.isEmpty ? null : processor.name,
      facts: processorLine(processor,
          package: catalog.packageById(processor.package),
          systemMemoryBytes: catalog.system.memoryBytes),
      devices: lined(mine),
    ));
  }
  final byKind = <String, List<GroupDevice>>{};
  for (final g in all) {
    if (claimed.contains(g.device)) continue;
    byKind.putIfAbsent(kindOfDevice(catalog, g.device), () => []).add(g);
  }
  for (final MapEntry(key: kind, value: devices) in byKind.entries) {
    groups.add(ProcessorGroup(
      kind: kind,
      label: '${_kindWord(kind)} · ${devices.length} '
          '${devices.length == 1 ? 'DEVICE' : 'DEVICES'}',
      devices: lined(devices, named: true),
    ));
  }
  return groups;
}

String _kindWord(String kind) =>
    kind == 'other' ? 'OTHER' : kind.toUpperCase();
