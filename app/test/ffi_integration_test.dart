// Integration test for the native bridge: requires a built xpupeak_ffi
// library, pointed at via XPUPEAK_FFI_PATH, e.g.
//   XPUPEAK_FFI_PATH=$PWD/../build-gui/xpupeak_ffi.framework/xpupeak_ffi \
//     flutter test test/ffi_integration_test.dart
// Skipped automatically when the variable is unset (pure-Dart CI).
import 'dart:convert';
import 'dart:io';

import 'package:xpupeak/src/ffi/xpupeak_bindings.dart';
import 'package:xpupeak/src/ffi/xpupeak_events.dart';
import 'package:xpupeak/src/ffi/xpupeak_runner.dart';
import 'package:xpupeak/src/model/result_model.dart';
import 'package:xpupeak/src/model/run_document.dart';
import 'package:xpupeak/src/services/run_history_store.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  final ffiPath = Platform.environment['XPUPEAK_FFI_PATH'];
  final skip = ffiPath == null || ffiPath.isEmpty
      ? 'XPUPEAK_FFI_PATH not set — native bridge not available'
      : false;

  group('xpupeak_ffi', () {
    late XpuPeakBindings bindings;

    setUpAll(() {
      bindings = XpuPeakBindings.open();
    });

    test('version and catalog', () {
      expect(bindings.version(), isNotEmpty);
      final catalog = bindings.backendCatalog();
      final backends = catalog['backends'] as List;
      expect(backends, isNotEmpty);
      expect(backends.any((b) => b['name'] == 'CPU'), isTrue);
    });

    // A single `--cpu -i 1` sweep is ~35s on an M1 Pro and grows with the
    // CPU test list (cache bandwidth, DRAM chase, string, AMX,
    // Apple BLAS), so it needs more than flutter_test's 30s
    // default.  Overrunning here is not a local failure: xpupeak_launch
    // guards on a process-global flag, so the still-running sweep makes
    // every later launch in this file return XPUPEAK_RUN_BUSY.
    test('cpu quick run streams events and saves a document',
        timeout: const Timeout(Duration(minutes: 5)), () async {
      final out = File(
          '${Directory.systemTemp.path}/xpupeak_dart_ffi_test.xpupeak.json');
      if (out.existsSync()) out.deleteSync();

      final run = XpuPeakRunner(bindings)
          .start(['--cpu', '-i', '1', '--verbose', '-o', out.path]);
      final events = await run.events.toList();
      final rc = await run.result;

      expect(rc, xpuPeakRunOk);
      expect(events.last, isA<DoneEvent>());
      // The verbose inventory probes first, then the run starts its worker.
      final init = events.whereType<BackendInitializingEvent>();
      expect(init.map((e) => e.backend), ['CPU', 'CPU']);
      expect(events.indexOf(init.last),
          lessThan(events.indexWhere((e) => e is BackendBeginEvent)));
      final metrics = events.whereType<MetricEvent>().toList();
      expect(metrics, isNotEmpty);
      expect(metrics.first.backend, 'CPU');
      expect(metrics.any((m) => m.metric.isOk && m.metric.value > 0), isTrue);
      expect(out.existsSync(), isTrue);

      // The whole resolved header reaches the GUI live, on test_begin — shape
      // and direction included, so the row exists before its first reading.
      final latency = events
          .whereType<TestBeginEvent>()
          .firstWhere((e) => e.header.id == 'memory-latency');
      expect(latency.header.description, isNotEmpty);
      expect(latency.header.direction, Direction.lowerIsBetter);
      expect(latency.header.units.quantity, Quantity.seconds);

      // Each reading's own note rides the reading, which is also all a
      // reopened file has to go on.
      expect(
          metrics.any((m) =>
              m.testKey == 'memory-latency' &&
              m.metric.id == 'DRAM x8' &&
              m.metric.description.isNotEmpty),
          isTrue);

      // Round-trip the saved document straight through dart:convert — the GUI
      // reads history this way, with no native loader involved.
      final doc = RunDocument.fromJson(
          jsonDecode(out.readAsStringSync()) as Map<String, dynamic>);
      final reloaded = doc.runs.single.findTest('memory-latency')!;
      expect(reloaded.description, latency.header.description);
      expect(reloaded.shape, latency.header.shape);
      expect(
          reloaded.metrics
              .firstWhere((m) => m.id == 'DRAM x8')
              .description,
          isNotEmpty);

      // --verbose: the debug lines the CPU backend prints reach the stream
      // live and the file alike, scoped to where they fired; the file also
      // says the run was verbose, what the binary was built with, and what
      // --list-devices would have shown.
      final live = events.whereType<LogEntryEvent>().map((e) => e.entry);
      expect(live.any((e) => e.level == LogLevel.debug && e.backend == 'CPU'),
          isTrue);
      expect(doc.log.any((e) => e.level == LogLevel.debug && e.backend == 'CPU'),
          isTrue);
      expect(doc.meta!.verbose, isTrue);
      expect(doc.meta!.builtBackends, contains('CPU'));
      // Every one of them says what became of it.
      expect(doc.meta!.backends.map((b) => b.name), doc.meta!.builtBackends);
      for (final b in doc.meta!.backends) {
        expect(b.status, b.name == 'CPU' ? 'ran' : 'not_selected');
      }
      final raw = jsonDecode(out.readAsStringSync()) as Map<String, dynamic>;
      expect((raw['inventory'] as List).map((b) => b['name']), contains('CPU'));
      expect(
          (raw['devices'][0]['tests'] as List)
              .any((t) => (t['duration_s'] as num? ?? 0) > 0),
          isTrue);
      // The run-log sidecar lived while the run did and went with the save.
      expect(
          File(RunHistoryStore.logFileNameFor(out.path.substring(
                  0, out.path.length - RunHistoryStore.fileSuffix.length)))
              .existsSync(),
          isFalse);
      out.deleteSync();
    });

    test('bad args are rejected without side effects', () async {
      final run = XpuPeakRunner(bindings).start(['--bogus-flag']);
      final rc = await run.result;
      // A busy launch emits its `done` and nothing else, so the checks below
      // would blame the wrong run.  Say plainly that an earlier run is still
      // holding the process-global guard.
      expect(rc, isNot(xpuPeakRunBusy),
          reason: 'a previous run is still in flight (XPUPEAK_RUN_BUSY) — it '
              'overran its timeout rather than this test misbehaving');
      expect(rc, xpuPeakRunBadArgs);
      final events = await run.events.toList();
      // The rejection reaches the stream as an error-level log entry, not a
      // silent failure code.
      final rejected = events.whereType<LogEntryEvent>().toList();
      expect(rejected, isNotEmpty);
      expect(rejected.first.entry.level, LogLevel.error);
      final done = events.last as DoneEvent;
      expect(done.status, xpuPeakRunBadArgs);
    });

    test('CPU checkpoint preserves run identity and topology on resume',
        timeout: const Timeout(Duration(minutes: 2)), () async {
      final dir = Directory.systemTemp.createTempSync('xpupeak-resume-');
      addTearDown(() => dir.deleteSync(recursive: true));
      final out = File('${dir.path}/resume.xpupeak.json');
      RunDocument saved() => RunDocument.fromJson(
          jsonDecode(out.readAsStringSync()) as Map<String, dynamic>);
      final runner = XpuPeakRunner(bindings);
      final first = runner.start([
        '--cpu', '--single-precision-compute', '--double-precision-compute',
        '--max-time-cpu', '500', '-o', out.path,
      ]);
      DeviceEvent? live;
      await for (final event in first.events) {
        if (event is DeviceEvent) live = event;
        if (event is TestBeginEvent) first.cancel();
      }
      expect(await first.result, xpuPeakRunCancelled);
      final partial = saved();
      expect(partial.meta!.cancelled, isTrue);
      expect(partial.meta!.runId, isNotEmpty);
      expect(live, isNotNull);
      final next = runner.start(['--resume', out.path]);
      await next.events.drain<void>();
      expect(await next.result, xpuPeakRunOk);
      final complete = saved();
      expect(complete.meta!.runId, partial.meta!.runId);
      expect(complete.meta!.cancelled, isFalse);
      expect(complete.meta!.resumed, isNotEmpty);
      expect(complete.packages.first.kindFrom, partial.packages.first.kindFrom);
      final cpu = complete.runs.firstWhere((d) => d.backend == 'CPU');
      expect(cpu.facts.cpu.coresPerSocket, live!.facts.cpu.coresPerSocket);
      expect(cpu.tests.any((t) => t.metrics.any((m) => m.isOk)), isTrue);
    });

    test('cancel stops a long run early', () async {
      final out = File(
          '${Directory.systemTemp.path}/xpupeak_dart_ffi_cancel.xpupeak.json');
      addTearDown(() {
        for (final end in ['.json', '.partial.json']) {
          final f = File(out.path.replaceFirst(RegExp(r'\.json$'), end));
          if (f.existsSync()) f.deleteSync();
        }
      });
      final run = XpuPeakRunner(bindings)
          .start(['--cpu', '--onnx', '-o', out.path]);
      final sw = Stopwatch()..start();
      Future.delayed(const Duration(seconds: 2), run.cancel);
      final events = await run.events.toList();
      sw.stop();
      expect(await run.result, xpuPeakRunCancelled);
      expect((events.last as DoneEvent).cancelled, isTrue);
      expect(sw.elapsed.inSeconds, lessThan(30));
      // The backend it was in ran; the one after it was never asked.
      final doc = RunDocument.fromJson(
          jsonDecode(out.readAsStringSync()) as Map<String, dynamic>);
      final status = {for (final b in doc.meta!.backends) b.name: b.status};
      expect(status['CPU'], 'ran');
      // ... for the time it had until the cancel.
      expect(doc.backendSeconds('CPU'), greaterThan(0));
      expect(doc.backendSeconds('CPU'),
          lessThanOrEqualTo(doc.meta!.durationSeconds));
      expect(doc.backendSeconds('ONNX'), 0);
      if (status.containsKey('ONNX')) expect(status['ONNX'], 'not_reached');
    });
  }, skip: skip);
}
