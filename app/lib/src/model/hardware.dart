/// What a run happened on, as the document records it (docs/format-v4.md:
/// System, Conditions, Hardware, Device): the machine, what it was doing,
/// its packages and the processors in them, and each device's own view --
/// its API's facts, the evidence that linked it and the software path its
/// backend reached it by.
///
/// Read-only mirrors of include/common/run_document.h.  Every string is kept
/// as the file has it, a newer build's words included; nothing here rewrites
/// a document (a document is edited as JSON, see document_edit.dart).  A
/// field of the wrong type reads as absent rather than failing the file: a
/// result is editable JSON, and one bad value should not hide the rest.
library;

String _str(Map m, String key) {
  final v = m[key];
  return v is String ? v.trim() : '';
}

int _int(Map m, String key, [int absent = 0]) {
  final v = m[key];
  return v is num ? v.toInt() : absent;
}

bool? _bool(Map m, String key) {
  final v = m[key];
  return v is bool ? v : null;
}

Map _map(Object? v) => v is Map ? v : const {};

List _list(Object? v) => v is List ? v : const [];

/// How the system's memory is set up, which decides its bandwidth as much as
/// the chip does: `system.memory`.  Each field is empty (0) when not known.
class MemoryInfo {
  const MemoryInfo({
    this.type = '',
    this.installedBytes = 0,
    this.installedFrom = '',
    this.speedMts = 0,
    this.channels = 0,
    this.modules = 0,
    this.widthBits = 0,
  });

  /// `ddr5`, `lpddr5`.
  final String type;

  final int installedBytes;
  final String installedFrom;

  /// The transfer rate it runs at, not the modules' rating.
  final int speedMts;

  /// The channels its [modules] are on, where the firmware names them.
  final int channels;
  final int modules;

  /// One module's data width.
  final int widthBits;

  factory MemoryInfo.fromJson(Object? json) {
    final m = _map(json);
    return MemoryInfo(
      type: _str(m, 'type'),
      installedBytes: _int(m, 'installed_bytes'),
      installedFrom: _str(m, 'installed_from'),
      speedMts: _int(m, 'speed_mts'),
      channels: _int(m, 'channels'),
      modules: _int(m, 'modules'),
      widthBits: _int(m, 'width_bits'),
    );
  }
}

/// The machine a run happened on: the document's `system`.  Everything is
/// optional, since which of it a platform can answer varies.
class SystemInfo {
  const SystemInfo({
    this.formFactor = '',
    this.formFactorDetail = '',
    this.formFactorFrom = '',
    this.chassisType = 0,
    this.isVirtual = false,
    this.translated = false,
    this.manufacturer = '',
    this.brand = '',
    this.model = '',
    this.codename = '',
    this.name = '',
    this.family = '',
    this.board = '',
    this.soc = '',
    this.socManufacturer = '',
    this.socFrom = '',
    this.socModel = '',
    this.osName = '',
    this.osVersion = '',
    this.osBuild = '',
    this.osKernel = '',
    this.osDistribution = '',
    this.osDistributionId = '',
    this.arch = '',
    this.memoryBytes = 0,
    this.memory = const MemoryInfo(),
  });

  /// `mobile`, `laptop`, `desktop`, `server` -- or empty where the file
  /// does not say or used the old desktop fallback.
  final String formFactor;

  /// `phone`, `tablet` or `embedded`, when known.
  final String formFactorDetail;

  /// What [formFactor] was read from.
  final String formFactorFrom;

  /// The firmware's SMBIOS chassis type, finer than [formFactor]: 13 is an
  /// all-in-one, 35 a mini PC.  0 where the file has none.
  final int chassisType;

  final bool isVirtual;

  /// An x86 binary under Rosetta or Prism.
  final bool translated;

  final String manufacturer;

  /// The brand it is sold under, where it is not the maker's own name:
  /// `Redmi` under `Xiaomi` (Android's `ro.product.brand`).
  final String brand;

  /// The model id: `MacBookPro18,3`, `SM-S921B`, a DMI product name.
  final String model;

  /// The maker's name for the device: Android's `ro.product.device` (`e1s`).
  final String codename;

  /// The marketing name, only as the OS gives it.  Where it gives none the
  /// app shows the `system.name` annotation or the model id
  /// ([RunMeta.systemName]).
  final String name;

  final String family;

  /// The board, wherever the firmware names it.  A PC built from parts has
  /// no [model], or its board's name for one.
  final String board;

  /// "Apple M1 Pro"; the CPU brand where there is no SoC name.
  final String soc;

  final String socManufacturer;
  final String socFrom;

  /// The SoC's model apart from its maker, where the OS gives it so:
  /// `SM8650` (Android's `ro.soc.model`), `rk3588` (Linux's device tree).
  final String socModel;

  final String osName;
  final String osVersion;
  final String osBuild;
  final String osKernel;
  final String osDistribution;

  /// The distribution whatever its release: `ubuntu` (os-release's `ID`).
  final String osDistributionId;

  /// The binary's architecture: `arm64`, `x86_64`.
  final String arch;
  final int memoryBytes;
  final MemoryInfo memory;

  factory SystemInfo.fromJson(Object? json) {
    final m = _map(json);
    final os = _map(m['os']);
    final form = m['form_factor_from'] == 'default' ? '' : _str(m, 'form_factor');
    return SystemInfo(
      formFactor: form,
      formFactorDetail: form.isEmpty ? '' : _str(m, 'form_factor_detail'),
      formFactorFrom: _str(m, 'form_factor_from'),
      chassisType: _int(m, 'chassis_type'),
      isVirtual: _bool(m, 'virtual') ?? false,
      translated: _bool(m, 'translated') ?? false,
      manufacturer: _str(m, 'manufacturer'),
      brand: _str(m, 'brand'),
      model: _str(m, 'model'),
      codename: _str(m, 'codename'),
      name: _str(m, 'name'),
      family: _str(m, 'family'),
      board: _str(m, 'board'),
      soc: _str(m, 'soc'),
      socManufacturer: _str(m, 'soc_manufacturer'),
      socFrom: _str(m, 'soc_from'),
      socModel: _str(m, 'soc_model'),
      osName: _str(os, 'name'),
      osVersion: _str(os, 'version'),
      osBuild: _str(os, 'build'),
      osKernel: _str(os, 'kernel'),
      osDistribution: _str(os, 'distribution'),
      osDistributionId: _str(os, 'distribution_id'),
      arch: _str(m, 'arch'),
      memoryBytes: _int(m, 'memory_bytes'),
      memory: MemoryInfo.fromJson(m['memory']),
    );
  }
}

/// What the machine was doing, which changes every number: the document's
/// `conditions`.  Each field is empty (null) when not known.
class RunConditions {
  const RunConditions({
    this.powerSource = '',
    this.lowPowerMode,
    this.powerProfile = '',
    this.cpuGovernor = '',
    this.thermalStart = '',
    this.thermalEnd = '',
  });

  /// `ac` or `battery`.
  final String powerSource;
  final bool? lowPowerMode;

  /// The OS's own name for its power profile.
  final String powerProfile;
  final String cpuGovernor;

  /// The OS's thermal state at the start and end of the run, in its words.
  final String thermalStart;
  final String thermalEnd;

  bool get isEmpty =>
      powerSource.isEmpty &&
      lowPowerMode == null &&
      powerProfile.isEmpty &&
      cpuGovernor.isEmpty &&
      thermalStart.isEmpty &&
      thermalEnd.isEmpty;

  factory RunConditions.fromJson(Object? json) {
    final m = _map(json);
    return RunConditions(
      powerSource: _str(m, 'power_source'),
      lowPowerMode: _bool(m, 'low_power_mode'),
      powerProfile: _str(m, 'power_profile'),
      cpuGovernor: _str(m, 'cpu_governor'),
      thermalStart: _str(m, 'thermal_start'),
      thermalEnd: _str(m, 'thermal_end'),
    );
  }
}

/// One backend compiled into the binary that wrote the file.
class BuildBackend {
  const BuildBackend(
      {required this.name, this.kind = '', this.portable = false, this.sdk = ''});

  /// As `devices[].backend` names it.
  final String name;

  /// `gpu`, `cpu` or `ai`.
  final String kind;
  final bool portable;

  /// The SDK the binary was built with, its name and version: `CUDA 13.0`.
  /// Empty for a backend built from headers alone.
  final String sdk;
}

/// What became of one of the build's backends in a run (`backends`).
class BackendOutcome {
  const BackendOutcome({
    required this.name,
    this.status = '',
    this.reason = '',
    this.durationSeconds = 0,
  });

  /// As `devices[].backend` names it.
  final String name;

  /// `ran`, `no_runtime`, `no_device`, `not_selected`, `not_reached` or
  /// `failed`; a newer build's word as written.
  final String status;

  /// A person's words for it; empty for one that gave none.
  final String reason;

  /// Seconds the run spent on it, its process and runtime starting
  /// included; 0 for one it never started.
  final double durationSeconds;

  /// The run came to it and it could not run, or not to its end: not one
  /// left out by whoever started the run, or not reached before a cancel.
  bool get isGap =>
      !const {'', 'ran', 'not_selected', 'not_reached'}.contains(status);

  factory BackendOutcome.fromJson(Object? json) {
    final m = _map(json);
    return BackendOutcome(
      name: _str(m, 'name'),
      status: _str(m, 'status'),
      reason: _str(m, 'reason'),
      durationSeconds: (m['duration_s'] as num?)?.toDouble() ?? 0,
    );
  }
}

/// One chip or card: an SoC, a host CPU package, a discrete GPU.
class PackageInfo {
  const PackageInfo({
    required this.id,
    this.kindFrom = '',
    this.nameFrom = '',
    this.kind = '',
    this.vendor = '',
    this.name = '',
  });

  /// `pkg0`, `pkg1`, …
  final String id;

  final String kindFrom;
  final String nameFrom;

  /// `soc`, `cpu` or `discrete`.
  final String kind;
  final String vendor;
  final String name;

  factory PackageInfo.fromJson(Object? json) {
    final m = _map(json);
    return PackageInfo(
      id: _str(m, 'id'),
      kindFrom: _str(m, 'kind_from'),
      nameFrom: _str(m, 'name_from'),
      kind: _str(m, 'kind'),
      vendor: _str(m, 'vendor'),
      name: _str(m, 'name'),
    );
  }
}

/// A cache, of a whole processor or of one of its clusters.
class CacheInfo {
  const CacheInfo({
    required this.level,
    this.sizeBytes = 0,
    this.instances = 0,
    this.lineBytes = 0,
  });

  /// `l1d`, `l1i`, `l2`, `l3`, `slc`.
  final String level;

  /// The size of one.
  final int sizeBytes;
  final int instances;
  final int lineBytes;

  factory CacheInfo.fromJson(Object? json) {
    final m = _map(json);
    return CacheInfo(
      level: _str(m, 'level'),
      sizeBytes: _int(m, 'size_bytes'),
      instances: _int(m, 'instances'),
      lineBytes: _int(m, 'line_bytes'),
    );
  }
}

/// A group of like cores: Apple's P and E clusters, big and LITTLE.
class CpuCluster {
  const CpuCluster({
    this.kind = '',
    this.cores = 0,
    this.threadsPerCore = 0,
    this.maxMhz = 0,
    this.microarch = '',
    this.midr = '',
    this.caches = const [],
  });

  /// `prime`, `performance`, `efficiency`, `low_power`.
  final String kind;
  final int cores;
  final int threadsPerCore;
  final int maxMhz;
  final String microarch;
  final String midr;
  final List<CacheInfo> caches;

  factory CpuCluster.fromJson(Object? json) {
    final m = _map(json);
    return CpuCluster(
      kind: _str(m, 'kind'),
      cores: _int(m, 'cores'),
      threadsPerCore: _int(m, 'threads_per_core'),
      maxMhz: _int(m, 'max_mhz'),
      microarch: _str(m, 'microarch'),
      midr: _str(m, 'midr'),
      caches: [for (final c in _list(m['caches'])) CacheInfo.fromJson(c)],
    );
  }
}

/// A CPU's matrix engine: Intel's AMX tiles, Apple's AMX and SME units.
class CpuEngine {
  const CpuEngine({
    this.kind = '',
    this.name = '',
    this.scope = '',
    this.reachedBy = '',
  });

  /// `matrix`.
  final String kind;
  final String name;

  /// `core` or `cluster`: a per-cluster engine's all-core number does not
  /// scale with cores.
  final String scope;

  /// `instructions` or `library`.
  final String reachedBy;

  factory CpuEngine.fromJson(Object? json) {
    final m = _map(json);
    return CpuEngine(
      kind: _str(m, 'kind'),
      name: _str(m, 'name'),
      scope: _str(m, 'scope'),
      reachedBy: _str(m, 'reached_by'),
    );
  }
}

/// A CPU's facts, as written flat on its processor (or in a CPU device's
/// `facts`).
class CpuFacts {
  const CpuFacts({
    this.isa = '',
    this.cores = 0,
    this.threads = 0,
    this.coresPerSocket = 0,
    this.threadsAvailable = 0,
    this.sockets = 0,
    this.cpuidVendor = '',
    this.cpuidFamily = -1,
    this.cpuidModel = -1,
    this.cpuidStepping = -1,
    this.clusters = const [],
    this.caches = const [],
    this.engines = const [],
    this.features = const [],
  });

  /// `arm64`, `x86_64`.
  final String isa;
  final int cores;
  final int threads;

  final int coresPerSocket;
  final int threadsAvailable;

  /// A multi-socket CPU is one processor.
  final int sockets;

  final String cpuidVendor;

  /// -1 where absent.
  final int cpuidFamily;
  final int cpuidModel;
  final int cpuidStepping;

  final List<CpuCluster> clusters;

  /// The caches the whole processor shares.
  final List<CacheInfo> caches;
  final List<CpuEngine> engines;

  /// One normalised list: `neon`, `dotprod`, `avx512_vnni`, `amx_tile`, …
  final List<String> features;

  bool get isEmpty =>
      isa.isEmpty &&
      cores == 0 &&
      threads == 0 &&
      coresPerSocket == 0 &&
      threadsAvailable == 0 &&
      sockets == 0 &&
      cpuidVendor.isEmpty &&
      cpuidFamily < 0 &&
      clusters.isEmpty &&
      caches.isEmpty &&
      engines.isEmpty &&
      features.isEmpty;

  factory CpuFacts.fromJson(Map m) {
    final cpuid = _map(m['cpuid']);
    return CpuFacts(
      isa: _str(m, 'isa'),
      cores: _int(m, 'cores'),
      threads: _int(m, 'threads'),
      coresPerSocket: _int(m, 'cores_per_socket'),
      threadsAvailable: _int(m, 'threads_available'),
      sockets: _int(m, 'sockets'),
      cpuidVendor: _str(cpuid, 'vendor'),
      cpuidFamily: _int(cpuid, 'family', -1),
      cpuidModel: _int(cpuid, 'model', -1),
      cpuidStepping: _int(cpuid, 'stepping', -1),
      clusters: [for (final c in _list(m['clusters'])) CpuCluster.fromJson(c)],
      caches: [for (final c in _list(m['caches'])) CacheInfo.fromJson(c)],
      engines: [for (final e in _list(m['engines'])) CpuEngine.fromJson(e)],
      features: [
        for (final f in _list(m['features']))
          if (f is String) f,
      ],
    );
  }
}

/// What an API reported about a device, typed -- on a processor, merged
/// from the most native backend that ran; on a device, its own API's.
class HardwareFacts {
  const HardwareFacts({
    this.vendorId = '',
    this.deviceId = '',
    this.idScheme = '',
    this.subsystemVendorId = '',
    this.subsystemDeviceId = '',
    this.revisionId = '',
    this.vendorName = '',
    this.arch = '',
    this.integrated,
    this.computeUnits = 0,
    this.computeUnit = '',
    this.clockMhz = 0,
    this.memoryBytes = 0,
    this.memoryKind = '',
    this.memoryBytesFrom = '',
    this.dedicatedMemoryBytes = 0,
    this.memoryType = '',
    this.memoryBusWidthBits = 0,
    this.powerLimitW = 0,
    this.cpu = const CpuFacts(),
  });

  /// Model IDs in the namespace indicated by [idScheme].
  final String vendorId;
  final String deviceId;

  final String idScheme;
  final String subsystemVendorId;
  final String subsystemDeviceId;

  /// The PCI revision, `c8`, the same way; `0` is one, and empty is none
  /// known.  It tells apart the AMD cards of one [deviceId].
  final String revisionId;

  /// The vendor's own string, as the API gives it: `NVIDIA Corporation`.
  /// A device's; a processor keeps its own in [ProcessorInfo.vendorName].
  final String vendorName;

  /// `sm_120`, `gfx1201`, `Apple7`.
  final String arch;
  final bool? integrated;
  final int computeUnits;

  /// What one compute unit is called: `SM`, `CU`, `Xe-core`, `core`.
  final String computeUnit;
  final int clockMhz;
  final int memoryBytes;

  final String memoryKind;
  final String memoryBytesFrom;
  final int dedicatedMemoryBytes;
  final String memoryType;
  final int memoryBusWidthBits;

  /// The power a discrete GPU may draw as the run found it, in watts: one
  /// model has another in each laptop.
  final int powerLimitW;
  final CpuFacts cpu;

  bool get isEmpty =>
      vendorId.isEmpty &&
      deviceId.isEmpty &&
      idScheme.isEmpty &&
      subsystemVendorId.isEmpty &&
      subsystemDeviceId.isEmpty &&
      revisionId.isEmpty &&
      vendorName.isEmpty &&
      arch.isEmpty &&
      integrated == null &&
      computeUnits == 0 &&
      computeUnit.isEmpty &&
      clockMhz == 0 &&
      memoryBytes == 0 &&
      memoryKind.isEmpty &&
      memoryBytesFrom.isEmpty &&
      dedicatedMemoryBytes == 0 &&
      memoryType.isEmpty &&
      memoryBusWidthBits == 0 &&
      powerLimitW == 0 &&
      cpu.isEmpty;

  /// From an object holding the facts flat: a processor, or a device's
  /// `facts`.
  factory HardwareFacts.fromJson(Object? json) {
    final m = _map(json);
    return HardwareFacts(
      vendorId: _str(m, 'vendor_id'),
      deviceId: _str(m, 'device_id'),
      idScheme: _str(m, 'id_scheme'),
      subsystemVendorId: _str(m, 'subsystem_vendor_id'),
      subsystemDeviceId: _str(m, 'subsystem_device_id'),
      revisionId: _str(m, 'revision_id'),
      vendorName: _str(m, 'vendor_name'),
      arch: _str(m, 'arch'),
      integrated: _bool(m, 'integrated'),
      computeUnits: _int(m, 'compute_units'),
      computeUnit: _str(m, 'compute_unit'),
      clockMhz: _int(m, 'clock_mhz'),
      memoryBytes: _int(m, 'memory_bytes'),
      memoryKind: _str(m, 'memory_kind'),
      memoryBytesFrom: _str(m, 'memory_bytes_from'),
      dedicatedMemoryBytes: _int(m, 'dedicated_memory_bytes'),
      memoryType: _str(m, 'memory_type'),
      memoryBusWidthBits: _int(m, 'memory_bus_width_bits'),
      powerLimitW: _int(m, 'power_limit_w'),
      cpu: CpuFacts.fromJson(m),
    );
  }
}

/// One CPU, GPU or NPU in a package, with its run-local id: every backend's
/// view of it is a device that names it.
class ProcessorInfo {
  const ProcessorInfo({
    required this.id,
    this.nameFrom = '',
    this.nameBackend = '',
    this.kind = '',
    this.package = '',
    this.vendor = '',
    this.vendorName = '',
    this.name = '',
    this.facts = const HardwareFacts(),
    this.evidence = const {},
  });

  /// `cpu0`, `gpu0`, `npu0`.
  final String id;

  final String nameFrom;
  final String nameBackend;

  /// `cpu`, `gpu`, `npu`, `accelerator` -- or a newer build's word.
  final String kind;

  /// Its package's id.
  final String package;

  /// A vendor from the vocabulary, and the vendor's own string.
  final String vendor;
  final String vendorName;
  final String name;
  final HardwareFacts facts;

  /// The OS's own listing of it, for a GPU: a token per identifier, as a
  /// device's evidence has them.
  final Map<String, Object> evidence;

  factory ProcessorInfo.fromJson(Object? json) {
    final m = _map(json);
    return ProcessorInfo(
      id: _str(m, 'id'),
      nameFrom: _str(m, 'name_from'),
      nameBackend: _str(m, 'name_backend'),
      kind: _str(m, 'kind'),
      package: _str(m, 'package'),
      vendor: _str(m, 'vendor'),
      vendorName: _str(m, 'vendor_name'),
      name: _str(m, 'name'),
      facts: HardwareFacts.fromJson(m),
      evidence: evidenceFromJson(m['evidence']),
    );
  }
}

/// The software path a backend reaches a device by: a device's `software`
/// (include/common/device_info.h, SoftwareInfo).  Every field is optional.
class SoftwareInfo {
  const SoftwareInfo({
    this.apiVersion = '',
    this.implementation = '',
    this.version = '',
    this.nativeApi = '',
    this.provider = '',
    this.accelerator = '',
    this.driver = '',
  });

  /// The version of the backend's API the device is reached at: Vulkan's
  /// `1.4.351`, OpenCL's `3.0`, CUDA's `13.0`.
  final String apiVersion;

  /// The implementation of the API under the backend, where it names one:
  /// `wgpu-native`, `KosmicKrisp`, `llvmpipe`.
  final String implementation;

  /// The implementation's version, or an ML runtime's own where the
  /// runtime is the implementation (ONNX Runtime's `1.31.0`).
  final String version;

  /// The API a layered implementation runs on, a `NativeApi` word of
  /// include/common/vocabulary.h: `metal`, `vulkan`, `level_zero`.
  final String nativeApi;

  /// ONNX Runtime's execution provider: `CoreMLExecutionProvider`.
  final String provider;

  /// Where an ML runtime ran it: `neural_engine`, `npu`, `gpu`, `cpu`.
  final String accelerator;

  /// The vendor software's version, in its own spelling; empty where the
  /// OS is the driver.
  final String driver;

  bool get isEmpty =>
      apiVersion.isEmpty &&
      implementation.isEmpty &&
      version.isEmpty &&
      nativeApi.isEmpty &&
      provider.isEmpty &&
      accelerator.isEmpty &&
      driver.isEmpty;

  factory SoftwareInfo.fromJson(Object? json) {
    final m = _map(json);
    return SoftwareInfo(
      apiVersion: _str(m, 'api_version'),
      implementation: _str(m, 'implementation'),
      version: _str(m, 'version'),
      nativeApi: _str(m, 'native_api'),
      provider: _str(m, 'provider'),
      accelerator: _str(m, 'accelerator'),
      driver: _str(m, 'driver'),
    );
  }
}

/// A device's linking evidence as the file has it: a token per strong
/// identifier (any string value is one), and the weaker evidence as it is.
/// Never an identifier itself.
Map<String, Object> evidenceFromJson(Object? json) => {
      for (final e in _map(json).entries)
        if (e.key is String && e.value != null) e.key as String: e.value as Object,
    };
