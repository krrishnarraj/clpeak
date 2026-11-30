/// Parsed device catalog — the inventoryToJson() document from
/// xpupeak_copy_backend_catalog_json (src/common/inventory.cpp).  The same
/// `backends` array a verbose run document embeds as its `inventory`, each
/// backend's devices listed flat in the result's device shape, and beside
/// it the hardware the devices are views of: `system`, `packages` and
/// `processors`, linked from the listing as a run links its devices, in the
/// result document's own shape (docs/format-v4.md, Hardware) -- so a run
/// screen can group the devices by processor before anything has run.
library;

import 'device_info.dart';
import 'hardware.dart';

/// One listed device: the result's device without its tests
/// ([DeviceDescription]), as one native writer writes both.
class CatalogDevice extends DeviceDescription {
  const CatalogDevice({
    required super.backend,
    super.platform,
    super.platformIndex,
    super.index,
    super.name,
    super.type,
    super.processor,
    super.link,
    super.facts,
    super.software,
    super.properties,
  });

  factory CatalogDevice.fromJson(Map<String, dynamic> m, {String backend = ''}) {
    final d = DeviceDescription.fromJson(
        m['backend'] is String ? m : {...m, 'backend': backend});
    return CatalogDevice(
      backend: d.backend,
      platform: d.platform,
      platformIndex: d.platformIndex,
      index: d.index,
      name: d.name,
      type: d.type,
      processor: d.processor,
      link: d.link,
      facts: d.facts,
      software: d.software,
      properties: d.properties,
    );
  }

  // ── Until the screens read the description (D4) ──────────────────────────
  //
  // The listing's old fields, read from where the description holds them,
  // so the dashboard and the custom run keep their rows until they are
  // rewritten on device_text.dart.  The capability flags are gone (the
  // tests' skip rows say what a device lacks).

  int get computeUnits => facts.computeUnits;
  int get clockMHz => facts.clockMhz;
  int get globalMemBytes => facts.memoryBytes;
  bool get fp16 => false;
  bool get fp64 => false;

  /// Where an ONNX plugin provider came from, as its `EP plugin` property
  /// says; empty for every other device.
  String get origin {
    for (final p in properties) {
      if (p.key == 'EP plugin') return 'EP plugin (${p.value})';
    }
    return '';
  }
}

/// The devices of one platform of a backend, for the screens that still
/// group by platform (D4): OpenCL's real platforms, one for every other
/// backend.
class CatalogPlatform {
  const CatalogPlatform({
    required this.index,
    required this.name,
    required this.devices,
  });

  final int index;
  final String name;
  final List<CatalogDevice> devices;
}

class CatalogBackend {
  const CatalogBackend({
    required this.name,
    required this.flag,
    required this.available,
    required this.reason,
    this.warnings = const [],
    this.notes = const [],
    required this.devices,
  });

  final String name; // "OpenCL" / "Vulkan" / "CUDA" / ... / "CPU"

  /// The backend's command-line name: `--devices <flag>:<index>` names one
  /// of its devices.  Authored natively (the backend table in
  /// src/common/options.cpp), never derived here.
  final String flag;
  final bool available;

  /// Why `available` is false.  Empty when it is true.
  final String reason;

  /// What the listing says of an available backend in any case: a plugin
  /// library that did not register, a runtime switch waiting for the next
  /// launch.
  final List<String> warnings;

  /// Enumeration's diagnostics that are not devices (`--verbose` in the
  /// CLI): a provider the runtime names but nothing here can run.
  final List<String> notes;

  /// Every device, flat, in the backend's own numbering.
  final List<CatalogDevice> devices;

  bool get hasDevices => devices.isNotEmpty;
  int get deviceCount => devices.length;

  /// The devices by platform, in order of first appearance: the shape the
  /// catalog had before its devices were listed flat, for the screens that
  /// still read it (D4).
  List<CatalogPlatform> get platforms {
    final out = <CatalogPlatform>[];
    for (final d in devices) {
      final i = out.indexWhere((p) => p.name == d.platform);
      if (i < 0) {
        out.add(CatalogPlatform(
            index: d.platformIndex >= 0 ? d.platformIndex : 0,
            name: d.platform,
            devices: [d]));
      } else {
        out[i].devices.add(d);
      }
    }
    return out;
  }

  factory CatalogBackend.fromJson(Map<String, dynamic> m) {
    final name = m['name'] as String? ?? '';
    List<String> texts(String key) => [
          for (final t in (m[key] is List ? m[key] as List : const []))
            if (t is String) t,
        ];
    return CatalogBackend(
      name: name,
      flag: m['flag'] as String? ?? '',
      available: m['available'] as bool? ?? false,
      reason: m['reason'] as String? ?? '',
      warnings: texts('warnings'),
      notes: texts('notes'),
      devices: [
        for (final d in (m['devices'] as List? ?? const []))
          CatalogDevice.fromJson(d as Map<String, dynamic>, backend: name),
      ],
    );
  }
}

/// One device of the catalog with its backend: what `--devices` names as
/// `<backend.flag>:<device.index>`.
class CatalogEntry {
  const CatalogEntry(this.backend, this.device);

  final CatalogBackend backend;
  final CatalogDevice device;

  /// The token `--devices` takes for it: `metal:0`.
  String get token => '${backend.flag}:${device.index}';
}

class BackendCatalog {
  const BackendCatalog(this.backends,
      {this.system = const SystemInfo(),
      this.packages = const [],
      this.processors = const []});

  final List<CatalogBackend> backends;

  /// The machine, as a run's document would describe it: what a CPU's
  /// facts line takes its memory from.
  final SystemInfo system;

  /// The chips and cards the listed devices sit in, the host's first
  /// (`pkg0`); empty from a native library older than the catalog's
  /// hardware.
  final List<PackageInfo> packages;

  /// The processors the listed devices are views of, in the order a run
  /// numbers them: `cpu0`, `gpu0`, `npu0`.  A processor no listed device
  /// reaches is here too (the host CPU, when no CPU backend is built in).
  final List<ProcessorInfo> processors;

  /// Backends that actually enumerated at least one device.
  List<CatalogBackend> get usable =>
      backends.where((b) => b.available && b.hasDevices).toList();

  ProcessorInfo? processorById(String id) {
    for (final p in processors) {
      if (p.id == id) return p;
    }
    return null;
  }

  PackageInfo? packageById(String id) {
    for (final p in packages) {
      if (p.id == id) return p;
    }
    return null;
  }

  /// Every listed device on processor [id], in run order (by backend, then
  /// index): what `--devices <id>` runs.
  List<CatalogEntry> devicesOf(String id) => [
        for (final b in backends)
          for (final d in b.devices)
            if (d.processor == id) CatalogEntry(b, d),
      ];

  factory BackendCatalog.fromJson(Map<String, dynamic> m) => BackendCatalog(
        [
          for (final b in (m['backends'] as List? ?? const []))
            CatalogBackend.fromJson(b as Map<String, dynamic>)
        ],
        system: SystemInfo.fromJson(m['system']),
        packages: [
          for (final p in (m['packages'] is List ? m['packages'] as List : const []))
            PackageInfo.fromJson(p),
        ],
        processors: [
          for (final p
              in (m['processors'] is List ? m['processors'] as List : const []))
            ProcessorInfo.fromJson(p),
        ],
      );
}
