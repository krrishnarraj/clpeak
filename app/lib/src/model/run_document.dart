import 'device_info.dart';
import 'hardware.dart';
import 'result_model.dart';

export 'hardware.dart';
export 'result_model.dart' show formatValue;

/// One test's readings on one device.
///
/// Built once from a [TestHeader] — off `test_begin` during a live run, off
/// the saved test object when a run is reopened — so both paths produce the
/// same object and the UI has one thing to render.
class TestResult {
  TestResult(this.header);

  final TestHeader header;
  final List<MetricResult> metrics = [];

  /// Seconds the test was open, and of those, the ones spent building an ML
  /// runtime's sessions: a saved run's, 0 while a run is live.
  double durationSeconds = 0;
  double buildSeconds = 0;

  String get id => header.id;
  String get key => header.key;
  String get title => header.title;
  String get variant => header.variant;
  String get axis => header.axis;
  String get description => header.description;
  TestShape get shape => header.shape;
  Units get units => header.units;

  /// Title plus the mechanism that distinguishes two variants of the same
  /// test — a CPU test measured on SSE2 and on AVX2 is two rows, and without
  /// this they read as duplicates.
  String get displayTitle =>
      variant.isEmpty ? title : '$title  ·  $variant';

  bool get hasInfo => description.isNotEmpty;

  /// Whether any reading carries a description of its own.
  bool get hasMetricNotes => metrics.any((m) => m.description.isNotEmpty);

  /// Readings that produced a measurement.
  List<MetricResult> get okMetrics => metrics.where((m) => m.isOk).toList();

  /// Readings that did not.  They are listed in the unavailable section
  /// rather than inline, so the table above holds only measurements.
  List<MetricResult> get unavailableMetrics =>
      metrics.where((m) => !m.isOk).toList();

  bool get allSkipped => okMetrics.isEmpty;

  /// The reason shown for a fully-unavailable test.
  String get skipReason => metrics.isEmpty ? '' : metrics.first.reason;

  /// Unit for one reading, honouring its override; the test's own when there
  /// is no reading.
  Units unitsOf(MetricResult? m) => m?.units ?? units;

  /// Whether one number can stand for the whole test.
  ///
  /// True for a homogeneous test, whose readings are variants of one
  /// measurement — and for any test down to a single reading, where a
  /// one-row table would say nothing the row does not.
  bool get collapsible =>
      shape == TestShape.homogeneous || okMetrics.length <= 1;

  /// The test's answer: best of the readings, by its own direction, or null
  /// when none was measured.  Only meaningful when [collapsible]; a
  /// heterogeneous test has no single answer, which is the whole reason for
  /// the distinction.
  MetricResult? get peakMetric {
    final ok = okMetrics;
    if (ok.isEmpty) return null;
    return header.direction == Direction.lowerIsBetter
        ? ok.reduce((a, b) => a.value < b.value ? a : b)
        : ok.reduce((a, b) => a.value > b.value ? a : b);
  }

  /// [peakMetric]'s value.  Print it in that reading's unit,
  /// `unitsOf(peakMetric)`, not the test's: a FLOPS test whose one measured
  /// row counts OPS collapses to TOPS.
  double get peakValue => peakMetric?.value ?? 0;
}

class CategoryGroup {
  CategoryGroup(this.category);

  final BenchCategory category;
  final List<TestResult> tests = [];

  List<TestResult> get supported => tests.where((t) => !t.allSkipped).toList();
  List<TestResult> get unsupported => tests.where((t) => t.allSkipped).toList();
}

/// One reading that could not be taken, with enough breadcrumbs to name it in
/// the unavailable section.
class UnavailableItem {
  const UnavailableItem({
    required this.test,
    required this.label,
    required this.status,
    required this.reason,
    required this.description,
  });

  final TestResult test;

  /// Empty when the whole test is unavailable — the test's own name says it,
  /// and repeating every reading under it would bury the one fact that
  /// matters.
  final String label;

  final ResultStatus status;
  final String reason;
  final String description;

  /// "MPS GEMM peak › bf16" for one missing reading, or just the test's name
  /// when the whole test is unavailable.
  String get title =>
      label.isEmpty ? test.displayTitle : '${test.displayTitle} › $label';
}

/// One backend/device run (one `devices[]` entry in the file).
class DeviceRun {
  DeviceRun({
    required this.backend,
    required this.platform,
    required this.device,
    this.index = -1,
  });

  final String backend;

  /// The platform it is on for a backend with platforms (OpenCL), else the
  /// backend's name: identity, beside the name and the index.
  final String platform;
  final String device;

  /// Enumeration index within the backend, or -1 where the backend reports
  /// none.  Part of the identity, because a name is not one: MoltenVK exposes
  /// the same GPU twice, and a multi-GPU box has N identical cards.
  final int index;

  /// Device props — from the live event stream during a run, and from the
  /// file's device object when a saved run is reopened.
  List<DeviceProperty> props = [];

  // What the file says about the device (docs/format-v4.md, Device).  A
  // live run's device event carries its type, facts and software; its
  // processor and link wait for the run to be linked and saved.

  /// What the device is: `gpu`, `cpu`, `npu`, `accelerator`, `unknown` --
  /// or a newer build's word, as written.  Empty where nothing said.
  String type = '';

  /// The platform's index, for a backend with platforms (OpenCL); -1
  /// where there is none.
  int platformIndex = -1;

  /// The id of the processor ([ProcessorInfo]) this device is a view of;
  /// empty where the file links none.
  String processor = '';

  /// What linked it there: `uuid`, `pci_bus`, `host`, `soc`, `sole`, …
  String link = '';

  /// What its own API reported.
  HardwareFacts facts = const HardwareFacts();

  /// The identity evidence that linked it: tokens, never identifiers.
  Map<String, Object> evidence = const {};

  /// The software path its backend reached it by, the driver among it.
  SoftwareInfo software = const SoftwareInfo();

  /// The driver's version: metadata, not identity.
  String get driver => software.driver;

  /// The device as the presenters read it (device_text.dart).
  DeviceDescription get description => DeviceDescription(
        backend: backend,
        platform: platform,
        platformIndex: platformIndex,
        index: index,
        name: device,
        type: type,
        processor: processor,
        link: link,
        facts: facts,
        software: software,
        properties: props,
      );

  final List<CategoryGroup> categories = [];

  /// Every test, in category order.
  Iterable<TestResult> get tests =>
      categories.expand((g) => g.tests);

  /// Driver is metadata, not identity — a saved run stays comparable across a
  /// driver update — but the index is, so two same-named devices stay two rows
  /// instead of folding into one test with two of every reading.
  String get key => '$backend|$platform|$device|#$index';

  CategoryGroup _category(BenchCategory c) =>
      categories.firstWhere((g) => g.category == c, orElse: () {
        final g = CategoryGroup(c);
        categories.add(g);
        return g;
      });

  /// Find or create the test this header describes.  A header that names an
  /// already-open test reopens it — the native side does that to append
  /// readings measured in a later category phase, and the two halves belong
  /// in one row.
  TestResult openTest(TestHeader header) {
    final group = _category(header.category);
    for (final t in group.tests) {
      if (t.key == header.key) return t;
    }
    final t = TestResult(header);
    group.tests.add(t);
    return t;
  }

  TestResult? findTest(String testKey) {
    for (final group in categories) {
      for (final t in group.tests) {
        if (t.key == testKey) return t;
      }
    }
    return null;
  }

  /// Everything that could not be measured on this device, in category order:
  /// whole tests first, then the individual readings missing from tests that
  /// otherwise succeeded.  Both belong in the same section — a reader wants
  /// one answer to "what did this device not do?".
  List<UnavailableItem> get unavailable {
    final out = <UnavailableItem>[];
    for (final g in categories) {
      for (final t in g.tests) {
        if (t.allSkipped) {
          final first = t.metrics.isEmpty ? null : t.metrics.first;
          out.add(UnavailableItem(
            test: t,
            label: '',
            status: first?.status ?? ResultStatus.unsupported,
            reason: first?.reason ?? '',
            description: t.description,
          ));
          continue;
        }
        for (final m in t.unavailableMetrics) {
          out.add(UnavailableItem(
            test: t,
            label: m.displayLabel,
            status: m.status,
            reason: m.reason,
            description: m.description,
          ));
        }
      }
    }
    return out;
  }
}

/// Severity of one diagnostic line — the native xpupeak::LogLevel.
enum LogLevel {
  error,
  warning,
  info,
  debug;

  static LogLevel fromString(String s) => switch (s) {
        'error' => LogLevel.error,
        'warning' => LogLevel.warning,
        'debug' => LogLevel.debug,
        _ => LogLevel.info,
      };

  /// Something went wrong, or explains why something is missing — the
  /// entries a user is shown without asking.
  bool get isProblem => this == LogLevel.error || this == LogLevel.warning;
}

/// One line of the run's diagnostic stream (the document's `log` array,
/// docs/format-v4.md): what XpuPeak or a library it called had to say, at
/// what moment, inside which scope.  The whole stream in order is what a
/// maintainer reads when a number from a device they cannot reach looks
/// wrong; the warnings and errors in it are the only record of *why*
/// something is absent.
class LogEntry {
  const LogEntry({
    this.elapsedSeconds = 0,
    required this.level,
    this.source = '',
    this.backend = '',
    this.device = '',
    this.deviceIndex = -1,
    this.test = '',
    required this.message,
  });

  /// Seconds since the run started.
  final double elapsedSeconds;
  final LogLevel level;

  /// The library a message was relayed from ("onnxruntime", "vulkan",
  /// "opencl", "webgpu", "console"), or "android" for how the OS says the
  /// process ended (ProcessExit); empty for XpuPeak's own.
  final String source;

  /// The scope the line fired in; empty where no such scope was open.
  final String backend;
  final String device;
  final int deviceIndex;

  /// The open test's key (`id` or `id@variant`), matching TestResult.key.
  final String test;

  final String message;

  /// "Vulkan · Apple M1 Pro · single-precision-compute", or as much of it
  /// as the entry has.
  String get scope => [
        backend,
        device,
        test,
      ].where((s) => s.isNotEmpty).join(' · ');

  factory LogEntry.fromJson(Map<String, dynamic> m) => LogEntry(
        elapsedSeconds: (m['elapsed_s'] as num?)?.toDouble() ?? 0,
        level: LogLevel.fromString(m['level'] as String? ?? ''),
        source: m['source'] as String? ?? '',
        backend: m['backend'] as String? ?? '',
        device: m['device'] as String? ?? '',
        deviceIndex: (m['device_index'] as num?)?.toInt() ?? -1,
        test: m['test'] as String? ?? '',
        message: m['message'] as String? ?? '',
      );
}

/// Where in a run something happened: a test on a device, named as the log
/// names it.
class RunPlace {
  const RunPlace({
    this.backend = '',
    this.device = '',
    this.deviceIndex = -1,
    this.test = '',
  });

  final String backend;
  final String device;
  final int deviceIndex;

  /// The test's key (`id` or `id@variant`), matching TestResult.key.
  final String test;

  bool get isEmpty => backend.isEmpty;

  factory RunPlace.fromJson(Map<String, dynamic>? m) => m == null
      ? const RunPlace()
      : RunPlace(
          backend: m['backend'] as String? ?? '',
          device: m['device'] as String? ?? '',
          deviceIndex: (m['device_index'] as num?)?.toInt() ?? -1,
          test: m['test'] as String? ?? '',
        );
}

/// One part of a run after its first: the process the run was in ended
/// part-way and the run was continued from its checkpoint into the same
/// document (`resumed` in docs/format-v4.md).
class ResumedPart {
  const ResumedPart({
    this.at = '',
    this.elapsedSeconds = 0,
    this.after = '',
    this.from = const RunPlace(),
    this.skipped = const RunPlace(),
  });

  /// ISO-8601 UTC: when this part started.
  final String at;

  /// The same moment on the log's clock.
  final double elapsedSeconds;

  /// Why the part before ended, when that is known.
  final String after;

  /// The first test this part measured.
  final RunPlace from;

  /// Where the part before crashed, which this part did not run again.
  final RunPlace skipped;

  factory ResumedPart.fromJson(Map<String, dynamic> m) => ResumedPart(
        at: m['at'] as String? ?? '',
        elapsedSeconds: (m['elapsed_s'] as num?)?.toDouble() ?? 0,
        after: m['after'] as String? ?? '',
        from: RunPlace.fromJson(m['from'] as Map<String, dynamic>?),
        skipped: RunPlace.fromJson(m['skipped'] as Map<String, dynamic>?),
      );
}

/// What wrote a document: its `generator` (docs/format-v4.md) -- the
/// program, XpuPeak for every format 4 file, and the build's version.
class GeneratorInfo {
  const GeneratorInfo({this.name = '', this.version = ''});

  final String name;
  final String version;

  bool get isEmpty => name.isEmpty && version.isEmpty;

  factory GeneratorInfo.fromJson(Object? m) => m is Map<String, dynamic>
      ? GeneratorInfo(
          name: m['name'] as String? ?? '',
          version: m['version'] as String? ?? '',
        )
      : const GeneratorInfo();

  Map<String, dynamic> toJson() => {
        if (name.isNotEmpty) 'name': name,
        if (version.isNotEmpty) 'version': version,
      };
}

/// How the run was invoked and what it ran on.  Present for a saved run;
/// filled in only at the end of a live one, so null while it is in flight.
class RunMeta {
  const RunMeta({
    this.generator = const GeneratorInfo(),
    this.generatedAt = '',
    this.durationSeconds = 0,
    this.cancelled = false,
    this.verbose = false,
    this.builtBackends = const [],
    this.system = const {},
    this.argv = const [],
    this.resumed = const [],
    this.formatMinor = 0,
    this.runId = '',
    this.standard = false,
    this.buildConfig = '',
    this.buildBackends = const [],
    this.backends = const [],
    this.systemInfo = const SystemInfo(),
    this.conditions = const RunConditions(),
    this.annotations = const {},
    this.dimKeys = const {},
  });

  /// The class of each dim key the file uses, `identity` or `variant`
  /// (`dim_keys`): what the measure engine takes for a key this build does
  /// not know.
  final Map<String, String> dimKeys;

  /// The additive revision of format 4 the file was written in.
  final int formatMinor;

  /// A random id per run, kept across `--resume`.
  final String runId;

  /// The run used this build's default budgets and ran everything: the run
  /// a ranking takes (`invocation.standard`).
  final bool standard;

  /// The CMake configuration the binary was built in, when stamped.
  final String buildConfig;

  /// [builtBackends] with their kinds.
  final List<BuildBackend> buildBackends;

  /// What became of each of them in this run: which have no devices here
  /// because the runtime or the hardware is not there, and which were not
  /// asked.
  final List<BackendOutcome> backends;

  /// [system], typed.
  final SystemInfo systemInfo;

  /// What the machine was doing.
  final RunConditions conditions;

  /// Facts only a person knows (`annotations`): a flat map of strings, of
  /// which `system.name` names a machine the OS does not.
  final Map<String, String> annotations;

  /// The system as a person would name it: the `system.name` annotation,
  /// the name its user gave it; else the marketing name the OS gave; else
  /// the model id, the board or the SoC.  Never a name looked up from the
  /// model id -- that map is not the app's to keep (docs/format-v4.md,
  /// System).  Empty where the file says nothing of it.
  String get systemName {
    final s = systemInfo;
    for (final name in [
      annotations['system.name']?.trim() ?? '',
      s.name,
      s.model,
      s.board,
      s.soc,
    ]) {
      if (name.isNotEmpty) return name;
    }
    return '';
  }

  /// What wrote the file, and which version of it.
  final GeneratorInfo generator;
  final String generatedAt;

  /// Seconds spent running; for a resumed run, its parts summed.
  final double durationSeconds;

  /// The run recorded debug-level diagnostics (`--verbose`).
  final bool verbose;

  /// Backends compiled into the binary that produced the file — the first
  /// question on any "backend X is missing" report.
  final List<String> builtBackends;

  /// A cancelled run is a partial one; without this every test it never
  /// reached would read as hardware that lacks the feature.
  final bool cancelled;

  /// The machine the run happened on (`system`, docs/format-v4.md): its
  /// OS, architecture, model and the rest, as the file has them — every
  /// field optional, since which a platform can answer varies.
  final Map<String, dynamic> system;

  /// The OS's name and version, and the binary's architecture, from
  /// [system]; empty where the file has none.
  String get osName => _osField('name');
  String get osVersion => _osField('version');
  String get arch => (system['arch']?.toString() ?? '').trim();

  String _osField(String key) {
    final os = system['os'];
    return os is Map ? (os[key]?.toString() ?? '').trim() : '';
  }

  /// The command line the run was started with (`invocation.argv`).
  final List<String> argv;

  /// Each part after the first, for a run that was continued after its
  /// process ended part-way; empty for a run done in one go.
  final List<ResumedPart> resumed;

  factory RunMeta.fromJson(Map<String, dynamic> m) {
    final build = m['build'] is Map ? m['build'] as Map : const {};
    final invocation =
        m['invocation'] is Map ? m['invocation'] as Map : const {};
    final backends = [
      // Each `{name, kind, portable, sdk}`.
      for (final b in (build['backends'] is List
          ? build['backends'] as List
          : const []))
        if (b is Map && b['name'] is String)
          BuildBackend(
            name: b['name'] as String,
            kind: b['kind'] is String ? b['kind'] as String : '',
            portable: b['portable'] == true,
            sdk: b['sdk'] is String ? b['sdk'] as String : '',
          )
        else if (b is String)
          BuildBackend(name: b),
    ];
    final annotations = m['annotations'];
    final dimKeys = m['dim_keys'];
    return RunMeta(
      generator: GeneratorInfo.fromJson(m['generator']),
      generatedAt: m['generated_at'] as String? ?? '',
      durationSeconds: (m['duration_s'] as num?)?.toDouble() ?? 0,
      cancelled: m['cancelled'] as bool? ?? false,
      verbose: invocation['verbose'] == true,
      builtBackends: [for (final b in backends) b.name],
      system: m['system'] is Map<String, dynamic>
          ? m['system'] as Map<String, dynamic>
          : const {},
      argv: [
        for (final a in (invocation['argv'] is List
            ? invocation['argv'] as List
            : const []))
          if (a is String) a,
      ],
      resumed: [
        for (final r in (m['resumed'] as List? ?? const []))
          ResumedPart.fromJson(r as Map<String, dynamic>),
      ],
      formatMinor: (m['format_minor'] as num?)?.toInt() ?? 0,
      runId: m['run_id'] as String? ?? '',
      standard: invocation['standard'] == true,
      buildConfig: build['config'] is String ? build['config'] as String : '',
      buildBackends: backends,
      backends: [
        for (final b in (m['backends'] is List ? m['backends'] as List : const []))
          if (b is Map && b['name'] is String) BackendOutcome.fromJson(b),
      ],
      systemInfo: SystemInfo.fromJson(m['system']),
      conditions: RunConditions.fromJson(m['conditions']),
      // A flat map of strings; a value of another kind is shown as written.
      annotations: {
        if (annotations is Map)
          for (final e in annotations.entries)
            if (e.key is String && e.value != null)
              e.key as String: e.value is String
                  ? e.value as String
                  : e.value.toString(),
      },
      dimKeys: {
        if (dimKeys is Map)
          for (final e in dimKeys.entries)
            if (e.key is String && e.value is String)
              e.key as String: e.value as String,
      },
    );
  }
}

/// A whole benchmark session: one or more device runs, in emission order.
class RunDocument {
  RunDocument();

  final List<DeviceRun> runs = [];

  /// The diagnostic stream, in emission order — from `log` events during a
  /// live run, from the file's `log` array when a run is reopened.
  final List<LogEntry> log = [];
  RunMeta? meta;

  /// The hardware the devices are views of (docs/format-v4.md, Hardware):
  /// the chips and cards, and the processors in them, in the file's order
  /// -- the host package first.  Empty for a live run until it is saved,
  /// and for a file whose devices nothing linked.
  final List<PackageInfo> packages = [];
  final List<ProcessorInfo> processors = [];

  bool get isEmpty => runs.isEmpty;

  ProcessorInfo? processorById(String id) {
    for (final p in processors) {
      if (p.id == id) return p;
    }
    return null;
  }

  /// Seconds the run spent on [backend]; 0 while a run is live.
  double backendSeconds(String backend) {
    for (final b in meta?.backends ?? const <BackendOutcome>[]) {
      if (b.name == backend) return b.durationSeconds;
    }
    return 0;
  }

  PackageInfo? packageById(String id) {
    for (final p in packages) {
      if (p.id == id) return p;
    }
    return null;
  }

  /// Every backend's view of processor [id], in run order.
  List<DeviceRun> devicesOf(String id) =>
      [for (final r in runs) if (r.processor == id) r];

  /// Tests recorded, over every device.
  int get testCount => runs.fold(
      0, (n, r) => n + r.categories.fold(0, (m, g) => m + g.tests.length));

  /// The lines a user is shown without asking: warnings and errors.
  List<LogEntry> get problems => log.where((e) => e.level.isProblem).toList();

  DeviceRun runFor(String backend, String platform, String device,
      [int index = -1]) {
    final key = '$backend|$platform|$device|#$index';
    for (final r in runs) {
      if (r.key == key) return r;
    }
    final r = DeviceRun(
        backend: backend,
        platform: platform,
        device: device,
        index: index);
    runs.add(r);
    return r;
  }

  /// Build from a saved XpuPeak run document (docs/format-v4.md).  A direct
  /// structural read: the file is already the shape the UI renders, so nothing
  /// is regrouped and no test-level field has to be recovered from its rows.
  factory RunDocument.fromJson(Map<String, dynamic> doc) {
    final out = RunDocument();
    out.meta = RunMeta.fromJson(doc);
    for (final p in (doc['packages'] is List ? doc['packages'] as List : const [])) {
      out.packages.add(PackageInfo.fromJson(p));
    }
    for (final p
        in (doc['processors'] is List ? doc['processors'] as List : const [])) {
      out.processors.add(ProcessorInfo.fromJson(p));
    }

    for (final d in (doc['devices'] as List? ?? const [])) {
      final dm = d as Map<String, dynamic>;
      final run = out.runFor(
        dm['backend'] as String? ?? '',
        dm['platform'] as String? ?? dm['backend'] as String? ?? '',
        dm['name'] as String? ?? '',
        (dm['device_index'] as num?)?.toInt() ?? -1,
      );
      run.props = propertiesFromJson(dm['properties']);
      run.type = dm['type'] is String ? dm['type'] as String : '';
      run.platformIndex = (dm['platform_index'] as num?)?.toInt() ?? -1;
      run.processor = dm['processor'] is String ? dm['processor'] as String : '';
      run.link = dm['link'] is String ? dm['link'] as String : '';
      run.facts = HardwareFacts.fromJson(dm['facts']);
      run.evidence = evidenceFromJson(dm['evidence']);
      run.software = SoftwareInfo.fromJson(dm['software']);
      for (final t in (dm['tests'] as List? ?? const [])) {
        final tm = t as Map<String, dynamic>;
        final test = run.openTest(TestHeader.fromJson(tm));
        test.durationSeconds = (tm['duration_s'] as num?)?.toDouble() ?? 0;
        if (tm['sessions'] case final Map sessions) {
          test.buildSeconds = (sessions['build_s'] as num?)?.toDouble() ?? 0;
        }
        for (final m in (tm['metrics'] as List? ?? const [])) {
          test.metrics.add(MetricResult.fromJson(m as Map<String, dynamic>));
        }
      }
    }

    for (final e in (doc['log'] as List? ?? const [])) {
      out.log.add(LogEntry.fromJson(e as Map<String, dynamic>));
    }

    return out;
  }
}
