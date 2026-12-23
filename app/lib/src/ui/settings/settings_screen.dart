import 'dart:io';

import 'package:file_selector/file_selector.dart';
import 'package:material_ui/material_ui.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:provider/provider.dart';
import 'package:url_launcher/url_launcher.dart';

import '../../ffi/xpupeak_bindings.dart';
import '../../services/benchmark_service.dart';
import '../../services/settings_service.dart';
import '../../theme/xpupeak_theme.dart';
import '../common/kit.dart';

part 'settings_cards.dart';
part 'settings_runtimes.dart';

/// Appearance, which ONNX Runtime, LiteRT and WebGPU libraries those
/// backends measure, and whether runs record verbose diagnostics.
///
/// The runtime picker is the reason this screen exists.  Unlike every other
/// backend, ONNX has no single driver on a machine: NPU vendors ship their own
/// builds, and which one is loaded decides which execution providers appear at
/// all — a stock build offers CPU and nothing else.  So the library is a
/// setting.  Where the backends run in the app's process (mobile) it is set
/// once per launch: the first runtime that loads fixes it (with Windows ML,
/// which can choose the runtime and adds providers to it), so a change made
/// after that is saved for the next launch, and the panel shows both — the
/// runtime active now, and the one the next launch loads.  On desktop each
/// backend's scan and run is a worker process of its own that loads the
/// setup afresh, so a change applies to the next one
/// ([BenchmarkService.runtimeFixedOnceLoaded]).  LiteRT's and
/// WebGPU's libraries work the same way; WebGPU's section shows only in a
/// build with that backend.  Plugin libraries stay live.  Nothing relaunches
/// the app to apply a change: a process that has loaded every backend's
/// runtime is slow and visible to quit.
///
/// The verbose switch is how a problem on a phone reaches a maintainer: with
/// it on, the saved document carries the backends' debug output, the device
/// inventory and the runtimes' own messages, and the exported file is the
/// bug report.
class SettingsScreen extends StatefulWidget {
  const SettingsScreen({super.key});

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  OnnxStatus? _onnx;
  LitertStatus? _litert;
  WebgpuStatus? _webgpu;
  BenchmarkService? _service;
  VoidCallback? _catalogListener;
  bool _lastLoading = false;
  bool _lastReady = false;

  @override
  void initState() {
    super.initState();
    final service = context.read<BenchmarkService>();
    _service = service;
    _lastLoading = service.isLoadingCatalog;
    _lastReady = service.catalogReady;
    _refreshOnnx();
    // The first catalog load lands after this screen may already be open
    // (enumeration takes seconds, longer with Windows ML installing): pick
    // up the resolved status when it does, without a toggle. Guarded to
    // catalog transitions only so live-run ticks never re-query.
    _catalogListener = () {
      if (!mounted) return;
      final s = _service;
      if (s == null || s.isRunning) return;
      if (s.isLoadingCatalog == _lastLoading &&
          s.catalogReady == _lastReady) {
        return;
      }
      _lastLoading = s.isLoadingCatalog;
      _lastReady = s.catalogReady;
      _refreshOnnx();
    };
    service.addListener(_catalogListener!);
  }

  @override
  void dispose() {
    if (_service != null && _catalogListener != null) {
      _service!.removeListener(_catalogListener!);
    }
    super.dispose();
  }

  void _refreshOnnx() {
    final service = _service ?? context.read<BenchmarkService>();
    setState(() {
      _onnx = service.onnxStatus();
      _litert = service.litertStatus();
      _webgpu = service.webgpuStatus();
    });
  }

  /// Apply a library choice: persist it and hand it to the native loader,
  /// which loads it now if no runtime has loaded yet (and the service
  /// re-enumerates) or keeps it for the next launch.  Either way the status
  /// read afterwards says which.
  Future<void> _applyLibrary(_Runtime which, String path) async {
    final settings = context.read<SettingsService>();
    final service = context.read<BenchmarkService>();
    await switch (which) {
      _Runtime.onnx => settings.setOnnxLibraryPath(path),
      _Runtime.litert => settings.setLitertLibraryPath(path),
      _Runtime.webgpu => settings.setWebgpuLibraryPath(path),
    };
    if (!mounted) return;
    // Async since catalog loads off-thread; refresh the status after the
    // re-enumeration lands.
    await switch (which) {
      _Runtime.onnx => service.setOnnxLibrary(path),
      _Runtime.litert => service.setLitertLibrary(path),
      _Runtime.webgpu => service.setWebgpuLibrary(path),
    };
    if (!mounted) return;
    _refreshOnnx();
  }

  Future<void> _pickLibrary(_Runtime which) async {
    // No extension filter: a runtime is .so / .dylib / .dll depending on the
    // platform, and plenty of real ones are versioned
    // (libonnxruntime.so.1.27.0) where an extension filter matches nothing.
    final file = await openFile(
      acceptedTypeGroups: const [XTypeGroup(label: 'Shared library')],
    );
    if (file == null) return;
    await _applyLibrary(which, await _durablePath(which, file.path));
  }

  /// Where the chosen library should live so it is still there next launch.
  ///
  /// Android's picker goes through the storage-access framework and hands back
  /// a copy it made under `{cacheDir}/{uuid}/`, which the OS is free to evict
  /// whenever it wants the space — a runtime chosen today would simply be gone
  /// tomorrow, and the setting would look like it had forgotten itself.  So
  /// the file is copied somewhere durable inside the sandbox, which is also
  /// the only place Android will dlopen from.  One library is kept at a time;
  /// it is ~27 MB.
  ///
  /// The copy is stamped per pick: vendor builds are usually all named
  /// libonnxruntime.so, so reusing the bare basename would land every pick at
  /// the same destination path and the native loader -- which keys runtimes
  /// by path and never unmaps -- would see the same key and keep measuring
  /// the first file.  Desktop pickers return the real file, already stable
  /// and not ours to duplicate.
  Future<String> _durablePath(_Runtime which, String picked) async {
    if (!Platform.isAndroid) return picked;
    final dir = Directory(
        p.join((await getApplicationSupportDirectory()).path, which.dirName));
    if (dir.existsSync()) dir.deleteSync(recursive: true);
    dir.createSync(recursive: true);
    final stamp = DateTime.now().millisecondsSinceEpoch;
    final dest = p.join(dir.path, '${stamp}_${p.basename(picked)}');
    await File(picked).copy(dest);
    return dest;
  }

  /// Back to the bundled/system runtime, and drop the imported copy with it —
  /// leaving 27 MB stranded in the sandbox would be its own small bug.
  Future<void> _resetLibrary(_Runtime which) async {
    await _applyLibrary(which, '');
    if (!Platform.isAndroid) return;
    final dir = Directory(
        p.join((await getApplicationSupportDirectory()).path, which.dirName));
    if (dir.existsSync()) dir.deleteSync(recursive: true);
  }

  /// Plugin execution providers are a desktop matter: a phone's plugin, if
  /// any, is bundled with the app and registered without asking.
  static bool get _desktop =>
      Platform.isWindows || Platform.isLinux || Platform.isMacOS;

  /// Persist the plugin library set, hand it to the native side and
  /// re-enumerate, then read back how each registered.
  Future<void> _applyEpLibraries(List<OnnxEpLibrary> libs) async {
    final settings = context.read<SettingsService>();
    final service = context.read<BenchmarkService>();
    await settings.setOnnxEpLibraries(libs);
    if (!mounted) return;
    await service.setOnnxEpLibraries(settings.effectiveOnnxEpLibraries);
    if (!mounted) return;
    _refreshOnnx();
  }

  /// Pick a plugin library, then ask for the registration name the provider
  /// expects -- guessed from the file name, which for every plugin shipped so
  /// far is `onnxruntime_providers_<short>`; Qualcomm's QNN insists on
  /// "QNNExecutionProvider", and the rest follow the same pattern.
  Future<void> _addEpLibrary() async {
    final file = await openFile(
      acceptedTypeGroups: const [XTypeGroup(label: 'Shared library')],
    );
    if (file == null || !mounted) return;
    final name = await _askRegistrationName(file.path);
    if (name == null || name.isEmpty || !mounted) return;
    final settings = context.read<SettingsService>();
    final libs = [
      for (final l in settings.onnxEpLibraries)
        if (l.name != name) l,
      OnnxEpLibrary(name: name, path: file.path),
    ];
    await _applyEpLibraries(libs);
  }

  Future<void> _removeEpLibrary(OnnxEpLibrary lib) async {
    final settings = context.read<SettingsService>();
    await _applyEpLibraries([
      for (final l in settings.onnxEpLibraries)
        if (l.name != lib.name || l.path != lib.path) l,
    ]);
  }

  static String _guessRegistrationName(String path) {
    var stem = p.basenameWithoutExtension(path);
    // Versioned Unix names keep their extension in the stem (libfoo.so.1).
    stem = stem.replaceFirst(RegExp(r'\.so(\.\d+)*$'), '');
    if (stem.startsWith('lib')) stem = stem.substring(3);
    const prefix = 'onnxruntime_providers_';
    if (stem.startsWith(prefix)) stem = stem.substring(prefix.length);
    // A provider library named for itself plus "Ep" (Windows ML's
    // WinMLCGEp.dll serves WinMLCGExecutionProvider).
    if (stem.length > 2 && stem.endsWith('Ep')) {
      stem = stem.substring(0, stem.length - 2);
    }
    const known = {
      'qnn': 'QNN',
      'openvino': 'OpenVINO',
      'vitisai': 'VitisAI',
      'nv_tensorrt_rtx': 'NvTensorRTRTX',
      'tensorrt': 'Tensorrt',
      'cuda': 'CUDA',
      'migraphx': 'MIGraphX',
      'webgpu': 'WebGpu',
      'dml': 'Dml',
    };
    final short = known[stem.toLowerCase()] ??
        (stem.isEmpty ? '' : stem[0].toUpperCase() + stem.substring(1));
    return short.isEmpty ? '' : '${short}ExecutionProvider';
  }

  Future<String?> _askRegistrationName(String path) async {
    final t = CP.of(context);
    final controller =
        TextEditingController(text: _guessRegistrationName(path));
    return showDialog<String>(
      context: context,
      builder: (context) => CDialog(
        title: 'Registration name',
        actions: [
          CButton(
              label: 'Cancel',
              kind: CButtonKind.quiet,
              onPressed: () => Navigator.pop(context)),
          CButton(
              label: 'Register',
              kind: CButtonKind.primary,
              onPressed: () => Navigator.pop(context, controller.text.trim())),
        ],
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(path, style: t.caption),
            const SizedBox(height: 12),
            // The kit's search field, as a plain text field: the grey
            // track, an ink edge while it has focus.
            TextField(
              controller: controller,
              autofocus: true,
              style: t.body.copyWith(fontSize: 14.5),
              cursorColor: t.ink,
              cursorWidth: 1.5,
              decoration: InputDecoration(
                isDense: true,
                filled: true,
                fillColor: t.surface2,
                contentPadding:
                    const EdgeInsets.symmetric(horizontal: 16, vertical: 13),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(CP.rControl),
                  borderSide: BorderSide.none,
                ),
                enabledBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(CP.rControl),
                  borderSide: BorderSide.none,
                ),
                focusedBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(CP.rControl),
                  borderSide: BorderSide(color: t.ink, width: 1.5),
                ),
              ),
              onSubmitted: (v) => Navigator.pop(context, v.trim()),
            ),
            const SizedBox(height: 12),
            Text(
                'The name the provider expects to be registered under; '
                'Qualcomm\'s QNN plugin requires QNNExecutionProvider.',
                style: t.prose),
          ],
        ),
      ),
    );
  }

  /// Switch the Windows ML catalog, part of the runtime setup: before a
  /// runtime has loaded this re-enumerates, which installs whatever certified
  /// providers fit the machine; after, it is saved for the next launch.
  Future<void> _applyWinml({required bool enabled, required String path}) async {
    final settings = context.read<SettingsService>();
    final service = context.read<BenchmarkService>();
    await settings.setOnnxWinml(enabled: enabled, path: path);
    if (!mounted) return;
    await service.setOnnxWinml(enabled: enabled, path: path);
    if (!mounted) return;
    _refreshOnnx();
  }

  Future<void> _pickWinmlDir() async {
    final dir = await getDirectoryPath();
    if (dir == null || !mounted) return;
    final settings = context.read<SettingsService>();
    await _applyWinml(enabled: settings.onnxWinml, path: dir);
  }

  @override
  Widget build(BuildContext context) {
    final settings = context.watch<SettingsService>();
    final running = context.select<BenchmarkService, bool>((s) => s.isRunning);
    final perLaunch = context.read<BenchmarkService>().runtimeFixedOnceLoaded;

    return Scaffold(
      body: SafeArea(
        child: CFormPage(
          title: 'Settings',
          sections: [
            CFormSection(
              label: 'Appearance',
              child: _AppearanceCard(
                value: settings.themeMode,
                onChanged: settings.setThemeMode,
              ),
            ),
            CFormSection(
              label: 'ONNX Runtime',
              child: _RuntimeCard(
                view: _RuntimeView.onnx(_onnx,
                    winml: Platform.isWindows, perLaunch: perLaunch),
                savedPath: settings.onnxLibraryPath,
                locked: running,
                onPick: () => _pickLibrary(_Runtime.onnx),
                onReset: () => _resetLibrary(_Runtime.onnx),
              ),
            ),
            // Windows ML beside the library it belongs with: together they
            // are the runtime setup.
            if (Platform.isWindows)
              CFormSection(
                label: 'Windows ML',
                child: _WinmlCard(
                  enabled: settings.onnxWinml,
                  path: settings.onnxWinmlPath,
                  locked: running,
                  perLaunch: perLaunch,
                  onToggle: (on) =>
                      _applyWinml(enabled: on, path: settings.onnxWinmlPath),
                  onPickDir: _pickWinmlDir,
                  onClearDir: () =>
                      _applyWinml(enabled: settings.onnxWinml, path: ''),
                ),
              ),
            if (_desktop)
              CFormSection(
                label: 'Plugin execution providers',
                child: _EpLibrariesCard(
                  libraries: settings.onnxEpLibraries,
                  status: _onnx?.epLibraries ?? const [],
                  locked: running,
                  onAdd: _addEpLibrary,
                  onRemove: _removeEpLibrary,
                ),
              ),
            CFormSection(
              label: 'LiteRT',
              child: _RuntimeCard(
                view: _RuntimeView.litert(_litert, perLaunch: perLaunch),
                savedPath: settings.litertLibraryPath,
                locked: running,
                onPick: () => _pickLibrary(_Runtime.litert),
                onReset: () => _resetLibrary(_Runtime.litert),
              ),
            ),
            if (_webgpu?.builtIn ?? false)
              CFormSection(
                label: 'WebGPU',
                child: _RuntimeCard(
                  view: _RuntimeView.webgpu(_webgpu, perLaunch: perLaunch),
                  savedPath: settings.webgpuLibraryPath,
                  locked: running,
                  onPick: () => _pickLibrary(_Runtime.webgpu),
                  onReset: () => _resetLibrary(_Runtime.webgpu),
                ),
              ),
            CFormSection(
              label: 'Diagnostics',
              note: 'Off by default. When on, saved runs include debug '
                  'output — enable it before re-running a suspicious result '
                  'for an issue report.',
              child: _DiagnosticsCard(
                verbose: settings.verbose,
                onChanged: settings.setVerbose,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
