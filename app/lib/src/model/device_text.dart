/// Showing a processor and a device: the words every view uses for the
/// hardware and the devices on it, by the rules of docs/format-v4.md
/// § Showing a device -- a processor's label and facts line, a device's line
/// in a list, and the rows of a device in focus.
///
/// Written twice, here for the app and in include/common/device_text.h /
/// src/common/device_text.cpp for the CLI, with the same words, order and
/// units: a rule changed in one is changed in the other in the same commit,
/// and the two dumps over saved runs stay equal.  Typed fields only, never
/// a path or an identifier; a device's `properties` are its backend's
/// extras, shown folded.
library;

import 'device_info.dart';
import 'hardware.dart';

String _joined(Iterable<String> parts, [String sep = ' · ']) =>
    parts.where((p) => p.isNotEmpty).join(sep);

/// GHz to one decimal, rounded half up in whole tenths, so both presenters
/// round alike: 2450 MHz is `2.5 GHz`.
String _clock(int mhz) {
  final tenths = (mhz + 50) ~/ 100;
  return '${tenths ~/ 10}.${tenths % 10} GHz';
}

/// GB (of 2^30 bytes) to one decimal, MB below one GB, rounded as [_clock].
String _memory(int bytes) {
  const gb = 1 << 30, mb = 1 << 20;
  if (bytes >= gb) {
    final tenths = (bytes * 10 + gb ~/ 2) ~/ gb;
    return '${tenths ~/ 10}.${tenths % 10} GB';
  }
  return '${(bytes + mb ~/ 2) ~/ mb} MB';
}

String _counted(int n, String unit) => '$n $unit${n == 1 ? '' : 's'}';

String _kindWord(String kind) => switch (kind) {
      'cpu' => 'CPU',
      'gpu' => 'GPU',
      'npu' => 'NPU',
      'accelerator' => 'Accelerator',
      _ => kind,
    };

/// How many units: a CPU's cores, any other's compute units by what one is
/// called (`SM`, `core`); empty where the facts give no count.
String _unitsCount(String kind, HardwareFacts f) {
  if (kind == 'cpu') return f.cpu.cores > 0 ? _counted(f.cpu.cores, 'core') : '';
  if (f.computeUnits <= 0) return '';
  return _counted(
      f.computeUnits, f.computeUnit.isEmpty ? 'unit' : f.computeUnit);
}

String _clusterLetters(String kind) => switch (kind) {
      'prime' => 'X',
      'performance' => 'P',
      'efficiency' => 'E',
      'low_power' => 'LP',
      _ => ' $kind',
    };

List<String> _factParts(String kind, HardwareFacts f, int systemMemoryBytes) {
  final parts = <String>[];
  if (kind == 'cpu') {
    final c = f.cpu;
    final clusters = [
      for (final k in c.clusters)
        if (k.cores > 0 && k.kind.isNotEmpty)
          '${k.cores}${_clusterLetters(k.kind)}',
    ];
    if (clusters.length > 1) parts.add(_joined(clusters, ' + '));
    if (c.threads > 0 && c.threads != c.cores) {
      parts.add(_counted(c.threads, 'thread'));
    }
    if (c.sockets > 1) parts.add(_counted(c.sockets, 'socket'));
    var mhz = 0;
    for (final k in c.clusters) {
      if (k.maxMhz > mhz) mhz = k.maxMhz;
    }
    if (mhz == 0) mhz = f.clockMhz;
    if (mhz > 0) parts.add(_clock(mhz));
    parts.add(c.isa);
    for (final e in c.engines) {
      parts.add(e.name);
    }
    if (systemMemoryBytes > 0) parts.add(_memory(systemMemoryBytes));
    return parts;
  }
  if (kind == 'gpu') {
    if (f.integrated == true) parts.add('integrated');
    if (f.integrated == false) parts.add('discrete');
    parts.add(f.arch);
    if (f.clockMhz > 0) parts.add(_clock(f.clockMhz));
    if (f.dedicatedMemoryBytes > 0) {
      parts.add(_memory(f.dedicatedMemoryBytes));
    } else if (f.integrated == false && f.memoryKind != 'shared' && f.memoryBytes > 0) {
      parts.add(_memory(f.memoryBytes));
    }
    return parts;
  }
  parts.add(f.arch);
  if (f.clockMhz > 0) parts.add(_clock(f.clockMhz));
  return parts;
}

String _nativeApiTitle(String word) => switch (word) {
      'vulkan' => 'Vulkan',
      'metal' => 'Metal',
      'd3d12' => 'Direct3D 12',
      'd3d11' => 'Direct3D 11',
      'opengl' => 'OpenGL',
      'opengles' => 'OpenGL ES',
      'opencl' => 'OpenCL',
      'level_zero' => 'Level Zero',
      'cuda' => 'CUDA',
      'hip' => 'HIP',
      'webgpu' => 'WebGPU',
      'native_cpu' => 'native CPU',
      _ => word,
    };

String _acceleratorTitle(String word) => switch (word) {
      'neural_engine' => 'Neural Engine',
      'gpu' => 'GPU',
      'cpu' => 'CPU',
      'npu' => 'NPU',
      _ => word,
    };

/// The API a backend is, as its device line names it; empty for a backend
/// that is no API of its own (the CPU backend, the ML runtimes).
String _apiTitle(String backend) => switch (backend) {
      'ROCm' => 'HIP',
      'oneAPI' => 'SYCL',
      'Vulkan' || 'OpenCL' || 'CUDA' || 'Metal' || 'WebGPU' => backend,
      _ => '',
    };

/// An ML runtime's own name, for the runtime that is its device's
/// implementation.
String _runtimeTitle(String backend) => switch (backend) {
      'ONNX' || 'CoreML' || 'LiteRT' => backendTitle(backend),
      _ => '',
    };

/// The parts of a device's software path, by row.
({
  String api,
  String platform,
  String implementation,
  String provider,
  String accelerator,
}) _softwareParts(DeviceDescription d) {
  final s = d.software;
  final api = _apiTitle(d.backend);
  var apiPart = api.isNotEmpty && s.apiVersion.isNotEmpty
      ? '$api ${s.apiVersion}'
      : '';
  final platform = d.hasPlatform ? d.platform : '';

  var impl = s.implementation;
  if (impl.isEmpty && s.version.isNotEmpty) impl = _runtimeTitle(d.backend);
  var implementation =
      impl.isEmpty ? '' : (s.version.isEmpty ? impl : '$impl ${s.version}');

  var provider = '';
  if (s.provider.isNotEmpty) {
    var p = s.provider;
    const suffix = 'ExecutionProvider';
    if (p.length > suffix.length && p.endsWith(suffix)) {
      p = p.substring(0, p.length - suffix.length);
    }
    provider = '$p provider';
    // A plugin provider's own version goes with its name: ONNX Runtime
    // keeps it in `driver`, and a built-in provider has none.
    if (d.backend == 'ONNX' && s.driver.isNotEmpty) {
      provider = '$provider ${s.driver}';
    }
  }
  var accelerator = _acceleratorTitle(s.accelerator);

  // The API it runs on goes with what runs on it: the implementation, else
  // the accelerator, else the backend's API.
  if (s.nativeApi.isNotEmpty) {
    final on = 'on ${_nativeApiTitle(s.nativeApi)}';
    if (implementation.isNotEmpty) {
      implementation = '$implementation $on';
    } else if (accelerator.isNotEmpty) {
      accelerator = '$accelerator $on';
    } else if (api.isNotEmpty) {
      apiPart = '${apiPart.isEmpty ? api : apiPart} $on';
    } else {
      apiPart = on;
    }
  }
  return (
    api: apiPart,
    platform: platform,
    implementation: implementation,
    provider: provider,
    accelerator: accelerator,
  );
}

/// A backend's name as a person reads it: `Core ML`, `ONNX Runtime`; the
/// document's own name for the rest.  A key, a route or a `--devices` token
/// keeps the document's word.
String backendTitle(String backend) => switch (backend) {
      'CoreML' => 'Core ML',
      'ONNX' => 'ONNX Runtime',
      _ => backend,
    };

/// The heading of a device's folded extras: `More from WebGPU`.
String deviceExtrasTitle(String backend) => 'More from ${backendTitle(backend)}';

/// `CPU · 10 cores`, `GPU · 30 SMs`, `NPU · 16 cores`: the kind and how
/// many units the processor has; the kind alone where the facts give no
/// count.
String processorLabel(ProcessorInfo p) =>
    _joined([_kindWord(p.kind), _unitsCount(p.kind, p.facts)]);

/// What the processor is beyond its label and name, in one line: for a CPU
/// its clusters (`8P + 2E`), threads, sockets, clock, ISA, engines and the
/// system's memory; for a GPU integrated or discrete, arch, clock and a
/// discrete GPU's memory; for the others arch and clock; then the package it
/// is in, where that names more (`in Apple M1 Pro`).  Never the units
/// count: the label holds it.  [systemMemoryBytes] is `system.memory_bytes`.
String processorLine(ProcessorInfo p,
    {PackageInfo? package, int systemMemoryBytes = 0}) {
  final parts = _factParts(p.kind, p.facts, systemMemoryBytes);
  if (package != null && package.name.isNotEmpty && package.name != p.name) {
    parts.add('in ${package.name}');
  }
  return _joined(parts);
}

/// A device's software path in one line, as a list shows it after its
/// token or its backend's name: API · Platform · Implementation · Provider
/// · Accelerator.  Never the name, the hardware, the driver (but a plugin
/// provider's version: `QNN provider 2.8.0`) or the extras;
/// empty where the backend has nothing to say beyond itself.  [withIndex]
/// adds `#<device_index>`, for a device that reads like another
/// ([deviceLines]).
String deviceLine(DeviceDescription d, {bool withIndex = false}) {
  final s = _softwareParts(d);
  return _joined([
    s.api,
    s.platform,
    s.implementation,
    s.provider,
    s.accelerator,
    if (withIndex) '#${d.index}',
  ]);
}

/// Whether a device's line already holds its driver: an ONNX Runtime plugin
/// provider's own version, which reads after the provider (`QNN provider
/// 2.8.0`), so no list or row repeats it as a driver.
bool driverInLine(DeviceDescription d) =>
    d.backend == 'ONNX' && d.software.provider.isNotEmpty;

/// Each device's line in a list of devices, `#<device_index>` added to
/// those of one backend on one processor whose lines read alike.
List<String> deviceLines(List<DeviceDescription> devices) {
  final lines = [for (final d in devices) deviceLine(d)];
  String twinKey(int i) =>
      '${devices[i].backend}\u001f${devices[i].processor}\u001f${lines[i]}';
  final seen = <String, int>{};
  for (var i = 0; i < devices.length; i++) {
    seen.update(twinKey(i), (n) => n + 1, ifAbsent: () => 1);
  }
  return [
    for (var i = 0; i < devices.length; i++)
      seen[twinKey(i)]! > 1 ? deviceLine(devices[i], withIndex: true) : lines[i],
  ];
}

/// What each device of a list is called: its name, followed by its line
/// where another there has the same name -- two providers on one GPU, or on
/// the host CPU, `CPU · ONNX Runtime 1.31.0 · OpenVINO provider` -- and by
/// its index where the lines read alike too.  For a list of one backend's
/// devices.
List<String> deviceTitles(List<DeviceDescription> devices) {
  var out = [for (final d in devices) d.name];
  // The name, then with its line, then with its index: each only for the
  // ones that still read alike.
  for (final withIndex in const [false, true]) {
    final seen = <String, int>{};
    for (final t in out) {
      seen.update(t, (n) => n + 1, ifAbsent: () => 1);
    }
    out = [
      for (final (i, d) in devices.indexed)
        seen[out[i]]! > 1
            ? _joined([d.name, deviceLine(d, withIndex: withIndex)])
            : out[i],
    ];
  }
  return out;
}

/// One row of a device in focus: the device card, the CLI's run header.
class DeviceRow {
  const DeviceRow(this.label, this.value, {this.extra = false});

  /// `Hardware`, `API`, `Driver`; a property's key.
  final String label;
  final String value;

  /// Folded: the backend's extras (under [deviceExtrasTitle]) and `Linked
  /// by`.
  final bool extra;
}

/// The rows of one device, each only when known, in order: Hardware,
/// Processor, Name, API, Platform, Implementation, Provider, Accelerator,
/// Driver (where the line does not hold it), then the extras -- each property, and `Linked by`.  Hardware is
/// the processor's units count and facts line where [processor] is given,
/// else the device's own facts.  Name is the device's name where it is not
/// the title above the rows -- the processor's name, or with no processor
/// the device's own -- and says more than its kind (`CPU`).
List<DeviceRow> deviceRows(DeviceDescription d,
    {ProcessorInfo? processor, PackageInfo? package, int systemMemoryBytes = 0}) {
  final rows = <DeviceRow>[];
  void row(String label, String value, {bool extra = false}) {
    if (value.isNotEmpty) rows.add(DeviceRow(label, value, extra: extra));
  }

  final hardware = processor != null
      ? _joined([
          _unitsCount(processor.kind, processor.facts),
          processorLine(processor,
              package: package, systemMemoryBytes: systemMemoryBytes),
        ])
      : _joined([
          _unitsCount(d.type, d.facts),
          _joined(_factParts(d.type, d.facts, systemMemoryBytes)),
        ]);
  row('Hardware', hardware);
  row('Processor', d.processor);
  final title = processor != null ? processor.name : d.name;
  if (d.name != title && d.name != _kindWord(d.type)) row('Name', d.name);

  final s = _softwareParts(d);
  row('API', s.api);
  row('Platform', s.platform);
  row('Implementation', s.implementation);
  row('Provider', s.provider);
  row('Accelerator', s.accelerator);
  if (!driverInLine(d)) row('Driver', d.software.driver);
  for (final p in d.properties) {
    row(p.key, p.value, extra: true);
  }
  row('Linked by', d.link, extra: true);
  return rows;
}
