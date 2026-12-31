import 'dart:convert';
import 'dart:ffi';

import 'package:ffi/ffi.dart';

import 'xpupeak_library.dart';

/// Return codes of xpupeak_launch (see src/ffi/xpupeak_ffi.h).
const int xpuPeakRunOk = 0;
const int xpuPeakRunBadArgs = -1;
const int xpuPeakRunCancelled = -2;
const int xpuPeakRunBusy = -3;

/// The native event callback signature:
///   void (*XpuPeakEventCallback)(void *user_data, char *event_json)
typedef XpuPeakEventCallbackNative = Void Function(
    Pointer<Void> userData, Pointer<Utf8> eventJson);

typedef _VersionNative = Pointer<Utf8> Function();
typedef _CatalogNative = Pointer<Utf8> Function();
typedef _FreeStringNative = Void Function(Pointer<Utf8>);
typedef _FreeString = void Function(Pointer<Utf8>);
typedef _LaunchNative = Int32 Function(Int32 argc, Pointer<Pointer<Utf8>> argv,
    Pointer<NativeFunction<XpuPeakEventCallbackNative>> onEvent,
    Pointer<Void> userData);
typedef XpuPeakLaunch = int Function(int argc, Pointer<Pointer<Utf8>> argv,
    Pointer<NativeFunction<XpuPeakEventCallbackNative>> onEvent,
    Pointer<Void> userData);
typedef _RequestCancelNative = Void Function();
typedef XpuPeakRequestCancel = void Function();
typedef _SetOnScreenNative = Void Function(Int32 onScreen);
typedef _SetOnScreen = void Function(int onScreen);
typedef _SetPausedNative = Void Function(Int32 paused);
typedef _SetPaused = void Function(int paused);
typedef _SetHostFactsNative = Void Function(Pointer<Utf8> json);
typedef _SetHostFacts = void Function(Pointer<Utf8> json);
typedef _SetOnnxLibNative = Void Function(Pointer<Utf8> path);
typedef _SetOnnxLib = void Function(Pointer<Utf8> path);
typedef _SetOnnxEpLibsNative = Void Function(Pointer<Utf8> spec);
typedef _SetOnnxEpLibs = void Function(Pointer<Utf8> spec);
typedef _SetOnnxWinmlNative = Void Function(Int32 enabled, Pointer<Utf8> path);
typedef _SetOnnxWinml = void Function(int enabled, Pointer<Utf8> path);
typedef _OnnxStatusNative = Pointer<Utf8> Function();
typedef _SetLitertLibNative = Void Function(Pointer<Utf8> path);
typedef _SetLitertLib = void Function(Pointer<Utf8> path);
typedef _SetLitertStageNative = Void Function(Pointer<Utf8> dir);
typedef _SetLitertStage = void Function(Pointer<Utf8> dir);
typedef _LitertStatusNative = Pointer<Utf8> Function();
typedef _SetWebgpuLibNative = Void Function(Pointer<Utf8> path);
typedef _SetWebgpuLib = void Function(Pointer<Utf8> path);
typedef _WebgpuStatusNative = Pointer<Utf8> Function();
typedef _SetScanLogNative = Void Function(Pointer<Utf8> path);
typedef _SetScanLog = void Function(Pointer<Utf8> path);
typedef _RunsInWorkersNative = Int32 Function();
typedef _RunsInWorkers = int Function();

/// Thin, manual dart:ffi bindings over the xpupeak_* C ABI
/// (src/ffi/xpupeak_ffi.h).
class XpuPeakBindings {
  XpuPeakBindings._(DynamicLibrary lib)
      : _version = lib.lookupFunction<_VersionNative, _VersionNative>(
            'xpupeak_version'),
        _catalog = lib.lookupFunction<_CatalogNative, _CatalogNative>(
            'xpupeak_copy_backend_catalog_json'),
        _setScanLog = lib.lookupFunction<_SetScanLogNative, _SetScanLog>(
            'xpupeak_set_scan_log'),
        _freeString = lib.lookupFunction<_FreeStringNative, _FreeString>(
            'xpupeak_free_string'),
        launch =
            lib.lookupFunction<_LaunchNative, XpuPeakLaunch>('xpupeak_launch'),
        requestCancel =
            lib.lookupFunction<_RequestCancelNative, XpuPeakRequestCancel>(
                'xpupeak_request_cancel'),
        _setOnScreen = lib.lookupFunction<_SetOnScreenNative, _SetOnScreen>(
            'xpupeak_set_on_screen'),
        _setPaused = lib.lookupFunction<_SetPausedNative, _SetPaused>(
            'xpupeak_set_paused'),
        _setHostFacts = lib.lookupFunction<_SetHostFactsNative, _SetHostFacts>(
            'xpupeak_set_host_facts'),
        _setOnnxLibrary = lib.lookupFunction<_SetOnnxLibNative, _SetOnnxLib>(
            'xpupeak_set_onnx_library'),
        _setOnnxEpLibraries =
            lib.lookupFunction<_SetOnnxEpLibsNative, _SetOnnxEpLibs>(
                'xpupeak_set_onnx_ep_libraries'),
        _setOnnxWinml = lib.lookupFunction<_SetOnnxWinmlNative, _SetOnnxWinml>(
            'xpupeak_set_onnx_winml'),
        _onnxStatus = lib.lookupFunction<_OnnxStatusNative, _OnnxStatusNative>(
            'xpupeak_copy_onnx_status_json'),
        _setLitertLibrary =
            lib.lookupFunction<_SetLitertLibNative, _SetLitertLib>(
                'xpupeak_set_litert_library'),
        _setLitertNpuStageDir =
            lib.lookupFunction<_SetLitertStageNative, _SetLitertStage>(
                'xpupeak_set_litert_npu_stage_dir'),
        _litertStatus =
            lib.lookupFunction<_LitertStatusNative, _LitertStatusNative>(
                'xpupeak_copy_litert_status_json'),
        _setWebgpuLibrary =
            lib.lookupFunction<_SetWebgpuLibNative, _SetWebgpuLib>(
                'xpupeak_set_webgpu_library'),
        _webgpuStatus =
            lib.lookupFunction<_WebgpuStatusNative, _WebgpuStatusNative>(
                'xpupeak_copy_webgpu_status_json'),
        _runsInWorkers =
            lib.lookupFunction<_RunsInWorkersNative, _RunsInWorkers>(
                'xpupeak_runs_in_workers');

  factory XpuPeakBindings.open() => XpuPeakBindings._(openXpuPeakLibrary());

  final _VersionNative _version;
  final _CatalogNative _catalog;
  final _SetScanLog _setScanLog;
  final _FreeString _freeString;
  final XpuPeakLaunch launch;
  final XpuPeakRequestCancel requestCancel;
  final _SetOnScreen _setOnScreen;
  final _SetPaused _setPaused;
  final _SetHostFacts _setHostFacts;
  final _SetOnnxLib _setOnnxLibrary;
  final _SetOnnxEpLibs _setOnnxEpLibraries;
  final _SetOnnxWinml _setOnnxWinml;
  final _OnnxStatusNative _onnxStatus;
  final _SetLitertLib _setLitertLibrary;
  final _SetLitertStage _setLitertNpuStageDir;
  final _LitertStatusNative _litertStatus;
  final _SetWebgpuLib _setWebgpuLibrary;
  final _WebgpuStatusNative _webgpuStatus;
  final _RunsInWorkers _runsInWorkers;

  /// Whether each backend's device scan and run happen in a worker process
  /// of its own (xpupeak_runs_in_workers): desktop, where the library found
  /// its worker host.  Each worker loads the runtime setup afresh, so a
  /// runtime choice applies from the next scan; without workers the first
  /// runtime that loads fixes the setup for this launch.
  bool runsInWorkers() => _runsInWorkers() != 0;

  /// Whether the app is on screen (xpupeak_set_on_screen): while it is not,
  /// a run in this process waits at its next boundary between readings,
  /// and each change during a run is recorded on its log.  Any time.
  void setOnScreen(bool onScreen) => _setOnScreen(onScreen ? 1 : 0);

  /// Pause the in-flight run at its next boundary between readings, or let
  /// it go on (xpupeak_set_paused).  Each change is recorded on its log.
  void setPaused(bool paused) => _setPaused(paused ? 1 : 0);

  /// What only the app can read of the state a run starts in, for the
  /// `conditions` of every launch after this call (xpupeak_set_host_facts):
  /// `power_source` ("ac" | "battery") and `low_power_mode` (bool), in the
  /// document's words.  Each key replaces what the native probe read, one
  /// left out keeps the probe's, and each call replaces the last -- so an
  /// empty map clears them.  Just before a launch, on a phone: on desktop
  /// the native side reads these itself.
  void setHostFacts(Map<String, Object> facts) {
    final ptr = jsonEncode(facts).toNativeUtf8();
    try {
      _setHostFacts(ptr);
    } finally {
      malloc.free(ptr);
    }
  }

  /// XpuPeak version string, e.g. "2.1.0-3-gabc1234".
  String version() => _version().toDartString();

  /// Consume a malloc'd native string: decode then free.
  String? takeString(Pointer<Utf8> ptr) {
    if (ptr == nullptr) return null;
    try {
      return ptr.toDartString();
    } finally {
      _freeString(ptr);
    }
  }

  /// The device catalog of a library opened here, on whichever isolate this
  /// is, with what the scan does written to [logPath] as it goes
  /// (xpupeak_set_scan_log); null for no log.
  static Map<String, dynamic> scanDevices(String? logPath) {
    final bindings = XpuPeakBindings.open();
    final ptr = (logPath ?? '').toNativeUtf8();
    try {
      bindings._setScanLog(ptr);
    } finally {
      malloc.free(ptr);
    }
    return bindings.backendCatalog();
  }

  /// Device catalog as the inventoryToJson() document.
  Map<String, dynamic> backendCatalog() {
    final json = takeString(_catalog());
    if (json == null) return const {'backends': []};
    return jsonDecode(json) as Map<String, dynamic>;
  }

  /// Choose which onnxruntime library the ONNX backend loads, ahead of the
  /// platform's conventional names; an empty path goes back to searching.
  ///
  /// Takes effect on the next [backendCatalog] (which is what loads the
  /// runtime) -- with workers ([runsInWorkers]) always, and otherwise until a
  /// runtime has loaded; from then on a different choice is kept for the
  /// next launch and reported as [OnnxStatus.pendingRuntime].  Between runs
  /// only.  A no-op where ONNX Runtime is linked in (iOS) or the backend is
  /// absent.
  void setOnnxLibrary(String path) {
    final ptr = path.toNativeUtf8();
    try {
      _setOnnxLibrary(ptr);
    } finally {
      malloc.free(ptr);
    }
  }

  /// The plugin execution-provider libraries to register on the runtime's
  /// environment (ONNX Runtime 1.22+), replacing the previous set.  Each
  /// entry is the registration name the provider expects and the library to
  /// load; an implicit entry is one the app bundled speculatively, whose
  /// failure to register is a verbose-log matter rather than a run note.
  /// Unlike the runtime itself this stays live: the next enumeration or run
  /// registers what was added and unregisters what was removed.  Between
  /// runs only.
  void setOnnxEpLibraries(List<OnnxEpLibrary> libs) {
    final spec = libs
        .map((l) => '${l.implicit ? '!' : ''}${l.name}=${l.path}')
        .join('\n');
    final ptr = spec.toNativeUtf8();
    try {
      _setOnnxEpLibraries(ptr);
    } finally {
      malloc.free(ptr);
    }
  }

  /// Windows ML's execution-provider catalog: when enabled, the vendor
  /// providers Windows 11 installs from the Microsoft Store are registered
  /// on the next enumeration or run.  [path] names
  /// Microsoft.Windows.AI.MachineLearning.dll or its directory, or is empty
  /// to search beside the loaded runtime and the executable.  Part of the
  /// runtime setup, so the same contract as [setOnnxLibrary]: without
  /// workers, once a runtime has loaded, a change waits for the next launch.
  void setOnnxWinml({required bool enabled, required String path}) {
    final ptr = path.toNativeUtf8();
    try {
      _setOnnxWinml(enabled ? 1 : 0, ptr);
    } finally {
      malloc.free(ptr);
    }
  }

  /// Which ONNX Runtime is loaded, or why none is — see [OnnxStatus].
  OnnxStatus onnxStatus() {
    final json = takeString(_onnxStatus());
    if (json == null) return const OnnxStatus.unavailable('no response');
    return OnnxStatus.fromJson(jsonDecode(json) as Map<String, dynamic>);
  }

  /// The same for LiteRT: which libLiteRt the backend loads, ahead of the
  /// platform's conventional names (on Android the one packaged in the app).
  /// Same contract as [setOnnxLibrary]: without workers, once a LiteRT has
  /// loaded, a different choice waits for the next launch
  /// ([LitertStatus.pendingPath]).
  void setLitertLibrary(String path) {
    final ptr = path.toNativeUtf8();
    try {
      _setLitertLibrary(ptr);
    } finally {
      malloc.free(ptr);
    }
  }

  /// Android: where the LiteRT backend may stage one vendor's NPU shims when
  /// the APK carries several (links under `dir/<vendor>/`, remade at every
  /// launch).  Before enumeration; a no-op elsewhere.
  void setLitertNpuStageDir(String dir) {
    final ptr = dir.toNativeUtf8();
    try {
      _setLitertNpuStageDir(ptr);
    } finally {
      malloc.free(ptr);
    }
  }

  /// Which LiteRT is loaded, or why none is — see [LitertStatus].
  LitertStatus litertStatus() {
    final json = takeString(_litertStatus());
    if (json == null) return const LitertStatus.unavailable('no response');
    return LitertStatus.fromJson(jsonDecode(json) as Map<String, dynamic>);
  }

  /// The same for WebGPU: which webgpu.h implementation the backend loads,
  /// ahead of the conventional names (libwebgpu, wgpu-native, Dawn).  Same
  /// contract as [setLitertLibrary].
  void setWebgpuLibrary(String path) {
    final ptr = path.toNativeUtf8();
    try {
      _setWebgpuLibrary(ptr);
    } finally {
      malloc.free(ptr);
    }
  }

  /// Which WebGPU implementation is loaded, or why none is — see
  /// [WebgpuStatus].
  WebgpuStatus webgpuStatus() {
    final json = takeString(_webgpuStatus());
    if (json == null) return const WebgpuStatus.unavailable('no response');
    return WebgpuStatus.fromJson(jsonDecode(json) as Map<String, dynamic>);
  }

}

/// One plugin execution-provider library, as [XpuPeakBindings.setOnnxEpLibraries]
/// takes it: the registration name the provider expects and the library.
class OnnxEpLibrary {
  const OnnxEpLibrary(
      {required this.name, required this.path, this.implicit = false});

  final String name; // "QNNExecutionProvider"
  final String path; // absolute, or a bare soname on Android
  final bool implicit; // bundled on the off-chance; failures stay verbose-only

  Map<String, dynamic> toJson() =>
      {'name': name, 'path': path, if (implicit) 'implicit': true};

  factory OnnxEpLibrary.fromJson(Map<String, dynamic> m) => OnnxEpLibrary(
        name: m['name'] as String? ?? '',
        path: m['path'] as String? ?? '',
        implicit: m['implicit'] as bool? ?? false,
      );
}

/// How one plugin library fared on the runtime's environment.
class OnnxEpLibraryStatus {
  const OnnxEpLibraryStatus({
    required this.name,
    required this.path,
    required this.named,
    required this.registered,
    required this.error,
    this.replaces = const [],
  });

  final String name;
  final String path;
  final bool named; // asked for by a person (not an implicit bundle)
  final bool registered;
  final String error; // when !registered

  /// The Windows ML providers left out for this library, which provides the
  /// same one: `"<name> <version>"`.
  final List<String> replaces;

  factory OnnxEpLibraryStatus.fromJson(Map<String, dynamic> m) =>
      OnnxEpLibraryStatus(
        name: m['name'] as String? ?? '',
        path: m['path'] as String? ?? '',
        named: m['named'] as bool? ?? true,
        registered: m['registered'] as bool? ?? false,
        error: m['error'] as String? ?? '',
        replaces: [
          for (final r in (m['replaces'] as List<dynamic>? ?? const []))
            r as String,
        ],
      );
}

/// A runtime setup chosen after the runtime loaded: it loads the next time
/// XpuPeak starts (see [OnnxStatus.pendingRuntime]).
class OnnxPendingRuntime {
  const OnnxPendingRuntime(
      {required this.path, required this.winml, required this.winmlPath});

  final String path; // empty = the default search
  final bool winml; // the Windows ML catalog on
  final String winmlPath; // its DLL or folder; empty = searched for

  factory OnnxPendingRuntime.fromJson(Map<String, dynamic> m) {
    final winml = m['winml'] as Map<String, dynamic>? ?? const {};
    return OnnxPendingRuntime(
      path: m['path'] as String? ?? '',
      winml: winml['enabled'] as bool? ?? false,
      winmlPath: winml['path'] as String? ?? '',
    );
  }
}

/// State of the ONNX Runtime, as xpupeak_copy_onnx_status_json() reports it.
class OnnxStatus {
  const OnnxStatus({
    required this.available,
    required this.linkedIn,
    required this.version,
    required this.path,
    required this.error,
    this.epLibraries = const [],
    this.winmlEnabled = false,
    this.winmlPath = '',
    this.winmlError = '',
    this.pendingRuntime,
  });

  const OnnxStatus.unavailable(this.error)
      : available = false,
        linkedIn = false,
        version = '',
        path = '',
        epLibraries = const [],
        winmlEnabled = false,
        winmlPath = '',
        winmlError = '',
        pendingRuntime = null;

  final bool available;

  /// The runtime is built into the binary rather than loaded, so there is no
  /// library to choose.  True on iOS, where the official ONNX Runtime pod is
  /// a static framework and iOS will not dlopen anything else.
  final bool linkedIn;

  final String version; // "1.29.0"
  final String path; // what was loaded; the resolved file even when found
  // by name, empty only when statically linked
  final String error; // populated only when !available

  /// What the last environment registered; a library chosen since is absent
  /// until the next enumeration.
  final List<OnnxEpLibraryStatus> epLibraries;

  /// The Windows ML catalog: whether it is on, which DLL answered, and why
  /// it gave nothing. Both [winmlPath] and [winmlError] empty while enabled
  /// means nothing has resolved it yet (pending until the next enumeration
  /// or run, like [epLibraries]).
  final bool winmlEnabled;
  final String winmlPath;
  final String winmlError;

  /// The runtime setup -- library and Windows ML -- chosen since this
  /// runtime loaded.  One process keeps the runtime it loaded first
  /// (src/onnx/onnx_runtime.h), so the choice loads the next time XpuPeak
  /// starts.  Null when nothing waits.
  final OnnxPendingRuntime? pendingRuntime;

  factory OnnxStatus.fromJson(Map<String, dynamic> m) {
    final winml = m['winml'] as Map<String, dynamic>? ?? const {};
    final pending = m['pendingRuntime'] as Map<String, dynamic>?;
    return OnnxStatus(
      available: m['available'] as bool? ?? false,
      linkedIn: m['linkedIn'] as bool? ?? false,
      version: m['version'] as String? ?? '',
      path: m['path'] as String? ?? '',
      error: m['error'] as String? ?? '',
      epLibraries: [
        for (final e in (m['epLibraries'] as List<dynamic>? ?? const []))
          OnnxEpLibraryStatus.fromJson(e as Map<String, dynamic>),
      ],
      winmlEnabled: winml['enabled'] as bool? ?? false,
      winmlPath: winml['path'] as String? ?? '',
      winmlError: winml['error'] as String? ?? '',
      pendingRuntime:
          pending == null ? null : OnnxPendingRuntime.fromJson(pending),
    );
  }
}

/// State of the LiteRT runtime, as xpupeak_copy_litert_status_json() reports
/// it.  LiteRT has no runtime version string; `version` is the ABI version
/// the app was built against.
class LitertStatus {
  const LitertStatus({
    required this.available,
    required this.version,
    required this.path,
    required this.error,
    this.pendingPath,
  });

  const LitertStatus.unavailable(this.error)
      : available = false,
        version = '',
        path = '',
        pendingPath = null;

  final bool available;
  final String version; // "ABI 1.0.0"
  final String path; // what was loaded
  final String error; // populated only when !available

  /// A library chosen since this one loaded, which loads the next time
  /// XpuPeak starts ('' = the default search); null when nothing waits.
  final String? pendingPath;

  factory LitertStatus.fromJson(Map<String, dynamic> m) {
    final pending = m['pendingRuntime'] as Map<String, dynamic>?;
    return LitertStatus(
      available: m['available'] as bool? ?? false,
      version: m['version'] as String? ?? '',
      path: m['path'] as String? ?? '',
      error: m['error'] as String? ?? '',
      pendingPath: pending == null ? null : pending['path'] as String? ?? '',
    );
  }
}

/// State of the WebGPU runtime, as xpupeak_copy_webgpu_status_json() reports
/// it.
class WebgpuStatus {
  const WebgpuStatus({
    required this.builtIn,
    required this.available,
    required this.implementation,
    required this.version,
    required this.path,
    required this.error,
    this.pendingPath,
  });

  /// Before anything has been read: built in as far as anyone knows.
  const WebgpuStatus.unavailable(this.error)
      : builtIn = true,
        available = false,
        implementation = '',
        version = '',
        path = '',
        pendingPath = null;

  /// The build has the WebGPU backend at all; without it there is no
  /// library to choose.
  final bool builtIn;
  final bool available;

  /// What the library says it is ("wgpu-native") and its version, empty
  /// where it says nothing -- webgpu.h has no query for either.
  final String implementation;
  final String version;
  final String path; // what was loaded
  final String error; // populated only when !available

  /// A library chosen since this one loaded, which loads the next time
  /// XpuPeak starts ('' = the default search); null when nothing waits.
  final String? pendingPath;

  factory WebgpuStatus.fromJson(Map<String, dynamic> m) {
    final pending = m['pendingRuntime'] as Map<String, dynamic>?;
    return WebgpuStatus(
      builtIn: m['builtIn'] as bool? ?? true,
      available: m['available'] as bool? ?? false,
      implementation: m['implementation'] as String? ?? '',
      version: m['version'] as String? ?? '',
      path: m['path'] as String? ?? '',
      error: m['error'] as String? ?? '',
      pendingPath: pending == null ? null : pending['path'] as String? ?? '',
    );
  }
}
