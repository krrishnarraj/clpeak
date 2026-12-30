import '../model/result_model.dart';
import '../model/run_document.dart';

/// Decoded native run events — a 1:1 mirror of the JSON documents emitted by
/// LoggerFfi / xpupeak_launch (see src/ffi/xpupeak_ffi.h for the schema).
sealed class XpuPeakEvent {
  const XpuPeakEvent();

  static XpuPeakEvent fromJson(Map<String, dynamic> m) {
    String s(String key) => m[key] as String? ?? '';
    int deviceIndex() => (m['device_index'] as num?)?.toInt() ?? -1;
    switch (m['t'] as String? ?? '') {
      case 'backend_initializing':
        return BackendInitializingEvent(s('backend'));
      case 'backend_begin':
        return BackendBeginEvent(s('backend'));
      case 'device':
        return DeviceEvent(
          backend: s('backend'),
          platform: s('platform'),
          device: s('device'),
          deviceIndex: deviceIndex(),
          type: s('type'),
          platformIndex: (m['platform_index'] as num?)?.toInt() ?? -1,
          props: [
            for (final p in (m['props'] as List? ?? const []))
              (key: (p['k'] as String? ?? ''), value: (p['v'] as String? ?? ''))
          ],
          facts: HardwareFacts.fromJson(m['facts']),
          software: SoftwareInfo.fromJson(m['software']),
        );
      case 'test_begin':
        return TestBeginEvent(
          backend: s('backend'),
          platform: s('platform'),
          device: s('device'),
          deviceIndex: deviceIndex(),
          header: TestHeader.fromEvent(m),
        );
      case 'metric':
        return MetricEvent(
          backend: s('backend'),
          platform: s('platform'),
          device: s('device'),
          deviceIndex: deviceIndex(),
          testKey: s('variant').isEmpty
              ? s('test')
              : '${s('test')}@${s('variant')}',
          metric: MetricResult.fromJson(m),
        );
      case 'test_skipped':
        return TestSkippedEvent(
          backend: s('backend'),
          platform: s('platform'),
          device: s('device'),
          deviceIndex: deviceIndex(),
          header: TestHeader.fromEvent(m),
          metricNames: [
            for (final n in (m['metrics'] as List? ?? const []))
              n as String? ?? ''
          ],
          status: ResultStatus.fromString(s('status')),
          reason: s('reason'),
        );
      case 'test_end':
        return const TestEndEvent();
      case 'device_end':
        return const DeviceEndEvent();
      case 'backend_end':
        return const BackendEndEvent();
      case 'log':
        return LogEntryEvent(LogEntry(
          elapsedSeconds: (m['elapsed_s'] as num?)?.toDouble() ?? 0,
          level: LogLevel.fromString(s('level')),
          source: s('source'),
          backend: s('backend'),
          device: s('device'),
          deviceIndex: deviceIndex(),
          test: s('variant').isEmpty
              ? s('test')
              : '${s('test')}@${s('variant')}',
          message: s('message'),
        ));
      case 'done':
        return DoneEvent(
          status: (m['status'] as num?)?.toInt() ?? 0,
          cancelled: m['cancelled'] as bool? ?? false,
          durationS: (m['duration_s'] as num?)?.toDouble(),
        );
      default:
        return LogEntryEvent(LogEntry(
            level: LogLevel.warning, message: 'unknown event: $m'));
    }
  }
}

class BackendInitializingEvent extends XpuPeakEvent {
  const BackendInitializingEvent(this.backend);
  final String backend;
}

class BackendBeginEvent extends XpuPeakEvent {
  const BackendBeginEvent(this.backend);
  final String backend;
}

class DeviceEvent extends XpuPeakEvent {
  const DeviceEvent({
    required this.backend,
    required this.platform,
    required this.device,
    required this.deviceIndex,
    required this.type,
    required this.platformIndex,
    required this.props,
    this.facts = const HardwareFacts(),
    this.software = const SoftwareInfo(),
  });

  final String backend;
  final String platform;
  final String device;
  final int deviceIndex;
  final String type; // "gpu" | "cpu" | "accelerator" | "unknown"
  final int platformIndex;
  final List<({String key, String value})> props;

  /// What its API reports of the hardware, and the software path its
  /// backend reaches it by: the document's `facts` and `software`.
  final HardwareFacts facts;
  final SoftwareInfo software;
}

/// A test opened.  Carries the whole resolved header — title, shape,
/// direction, unit — so the test's row exists before its first reading
/// and nothing has to be back-filled off the readings later.
class TestBeginEvent extends XpuPeakEvent {
  const TestBeginEvent({
    required this.backend,
    required this.platform,
    required this.device,
    required this.deviceIndex,
    required this.header,
  });

  final String backend;
  final String platform;
  final String device;
  final int deviceIndex;
  final TestHeader header;
}

class MetricEvent extends XpuPeakEvent {
  const MetricEvent({
    required this.backend,
    required this.platform,
    required this.device,
    required this.deviceIndex,
    required this.testKey,
    required this.metric,
  });

  final String backend;
  final String platform;
  final String device;
  final int deviceIndex;

  /// Which open test this reading belongs to — `id` or `id@variant`, matching
  /// TestResult.key.
  final String testKey;

  final MetricResult metric;
}

/// A whole test that could not run.  Unlike a per-reading skip it names every
/// reading that would have been taken, so the unavailable section can list
/// them instead of showing one nameless placeholder.
class TestSkippedEvent extends XpuPeakEvent {
  const TestSkippedEvent({
    required this.backend,
    required this.platform,
    required this.device,
    required this.deviceIndex,
    required this.header,
    required this.metricNames,
    required this.status,
    required this.reason,
  });

  final String backend;
  final String platform;
  final String device;
  final int deviceIndex;
  final TestHeader header;
  final List<String> metricNames;
  final ResultStatus status;
  final String reason;

  /// One reading per named metric, all carrying the same status and reason.
  /// Mirrors what the native side records, so a live run and a reopened file
  /// show the same rows.
  List<MetricResult> toMetrics() => [
        for (final name in metricNames)
          MetricResult(id: name, status: status, reason: reason),
      ];
}

class TestEndEvent extends XpuPeakEvent {
  const TestEndEvent();
}

class DeviceEndEvent extends XpuPeakEvent {
  const DeviceEndEvent();
}

class BackendEndEvent extends XpuPeakEvent {
  const BackendEndEvent();
}

/// One line of the run's diagnostic stream — the same entry the saved
/// document holds in `log`, so a live run and a reopened file show the same
/// lines.
class LogEntryEvent extends XpuPeakEvent {
  const LogEntryEvent(this.entry);
  final LogEntry entry;
}

class DoneEvent extends XpuPeakEvent {
  const DoneEvent(
      {required this.status, required this.cancelled, this.durationS});
  final int status;
  final bool cancelled;

  /// The run's `duration_s` as its document records it -- for a resumed
  /// run, its parts summed -- or null when the launch ran nothing.
  final double? durationS;
}
