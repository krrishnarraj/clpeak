import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:provider/provider.dart';

import 'src/ffi/xpupeak_bindings.dart';
import 'src/model/run_config.dart';
import 'src/services/benchmark_service.dart';
import 'src/services/export_service.dart';
import 'src/services/run_history_store.dart';
import 'src/services/run_notice.dart';
import 'src/services/settings_service.dart';
import 'src/ui/app.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  // The bundled typeface's licence travels with it: About's licences list it
  // beside the packages'.
  LicenseRegistry.addLicense(() async* {
    yield LicenseEntryWithLineBreaks(const ['Sora'],
        await rootBundle.loadString('assets/fonts/sora/OFL.txt'));
  });
  // The native bridge, in this process.  On desktop it keeps every vendor
  // runtime out of it: each backend's scan and run is a worker process of
  // its own (src/ffi/engine.cpp says why); on a phone, everything is here.
  final bindings = XpuPeakBindings.open();

  // Settings first, and specifically before BenchmarkService's first
  // enumeration, which is what loads the ONNX Runtime -- where it loads in
  // this process, a saved library path applied any later would not take
  // effect until the next launch.
  final settings = await SettingsService.load();
  bindings.setOnnxLibrary(settings.onnxLibraryPath);
  bindings.setOnnxEpLibraries(settings.effectiveOnnxEpLibraries);
  bindings.setOnnxWinml(
      enabled: settings.onnxWinml, path: settings.onnxWinmlPath);
  bindings.setLitertLibrary(settings.litertLibraryPath);
  bindings.setWebgpuLibrary(settings.webgpuLibraryPath);
  if (Platform.isAndroid) {
    // An APK carrying more than one vendor's NPU shims needs a directory
    // per vendor for LiteRT to choose by; the backend stages links there.
    bindings.setLitertNpuStageDir(
        p.join((await getApplicationSupportDirectory()).path, 'litert-npu'));
  }

  final history = RunHistoryStore();
  final service = BenchmarkService(bindings, history);
  // A paused notice left by a process that is gone: this launch is what it
  // asked for, and the dashboard offers to continue that run.
  unawaited(RunNotice.clear());

  // First frame never waits for enumeration: the device catalog (seconds
  // on NPU/GPU boxes while native viability probes compile) loads off the
  // UI thread and the UI populates when it lands.  init() never
  // throws — failure lands in service.catalogError with history still
  // usable — so this future needs no error handler.
  unawaited(service.init());

  // On quit during a run: cancel and let the native side save partial
  // results before this process exits.
  // On a phone, whether the app is on screen decides whether a run goes
  // on: the run's log records it leaving and coming back.
  AppLifecycleListener(
      onExitRequested: service.onExitRequested,
      onStateChange: service.onLifecycleState);

  // Dev hook: XPUPEAK_AUTORUN=1 starts a run at launch (used by automated UI
  // verification; harmless otherwise).  Waits for the catalog: device
  // indices are positions in the enumerated list.
  final autorun = Platform.environment['XPUPEAK_AUTORUN'];
  if (autorun != null && autorun.isNotEmpty && autorun != '0') {
    WidgetsBinding.instance.addPostFrameCallback((_) async {
      await service.ready;
      service.start(preset: RunPreset.full, verbose: settings.verbose);
    });
  }

  runApp(MultiProvider(
    providers: [
      Provider.value(value: history),
      Provider(create: (_) => ExportService()),
      ChangeNotifierProvider.value(value: settings),
      ChangeNotifierProvider.value(value: service),
    ],
    child: const XpuPeakApp(),
  ));
}
