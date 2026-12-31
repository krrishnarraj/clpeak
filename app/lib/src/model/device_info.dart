/// One device as its backend describes it (include/common/device_info.h,
/// DeviceDescription), with what linking answered for it: a result's device
/// without its tests, and the device catalog's device, which the native side
/// writes with one writer (docs/format-v4.md, Device).  What the presenters
/// (device_text.dart) read.
library;

import 'hardware.dart';

/// A backend's own fact about a device: `Working set` and `21.3 GB`.
typedef DeviceProperty = ({String key, String value});

class DeviceDescription {
  const DeviceDescription({
    required this.backend,
    String? platform,
    this.platformIndex = -1,
    this.index = -1,
    this.name = '',
    this.type = '',
    this.processor = '',
    this.link = '',
    this.facts = const HardwareFacts(),
    this.software = const SoftwareInfo(),
    this.properties = const [],
  }) : platform = platform ?? backend;

  /// As the document names it: `Vulkan`, `CoreML`.
  final String backend;

  /// The platform it is on, for a backend with platforms (OpenCL); the
  /// backend's name for every other, as the file's absent `platform` reads.
  final String platform;

  /// That platform's index, for a backend with platforms; -1 otherwise.
  final int platformIndex;

  /// The backend's own numbering, what `--devices <flag>:<index>` takes;
  /// -1 where the backend reports none.
  final int index;
  final String name;

  /// `gpu`, `cpu`, `npu`, `accelerator`, `unknown` -- or a newer build's
  /// word, as written.  Empty where nothing said.
  final String type;

  /// The id of the processor it is a view of (`gpu0`), and what linked it
  /// there (`pci_bus`, `host`, `sole`); empty where nothing is linked.
  final String processor;
  final String link;

  /// What its API reports of the hardware.
  final HardwareFacts facts;

  /// The software path its backend reaches it by.
  final SoftwareInfo software;

  /// Its backend's extras.
  final List<DeviceProperty> properties;

  /// Whether it names a platform of its own: a backend with platforms.
  bool get hasPlatform => platform.isNotEmpty && platform != backend;

  /// From a device object -- a result's `devices[]` entry or a catalog's
  /// device.  A value of the wrong type reads as absent.
  factory DeviceDescription.fromJson(Map m) {
    String str(String key) => m[key] is String ? (m[key] as String).trim() : '';
    final backend = str('backend');
    final platform = str('platform');
    return DeviceDescription(
      backend: backend,
      platform: platform.isEmpty ? backend : platform,
      platformIndex: m['platform_index'] is num
          ? (m['platform_index'] as num).toInt()
          : -1,
      index: m['device_index'] is num ? (m['device_index'] as num).toInt() : -1,
      name: str('name'),
      type: str('type'),
      processor: str('processor'),
      link: str('link'),
      facts: HardwareFacts.fromJson(m['facts']),
      software: SoftwareInfo.fromJson(m['software']),
      properties: propertiesFromJson(m['properties']),
    );
  }
}

/// A device's `properties` array, each `{key, value}`.
List<DeviceProperty> propertiesFromJson(Object? json) => [
      for (final p in (json is List ? json : const []))
        if (p is Map)
          (
            key: p['key'] is String ? p['key'] as String : '',
            value: p['value'] is String ? p['value'] as String : '',
          ),
    ];
