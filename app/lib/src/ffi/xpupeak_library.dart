import 'dart:ffi';
import 'dart:io';

import 'package:path/path.dart' as p;

/// Resolves and opens the xpupeak_ffi native library on every platform.
///
/// Release layouts:
///  - macOS:   Contents/Frameworks/xpupeak_ffi.framework (embedded via the
///             local xpupeak_native pod)
///  - Linux:   bundle/lib/libxpupeak_ffi.so (installed by the runner CMake)
///  - Windows: xpupeak_ffi.dll next to the runner executable
///  - Android: libxpupeak_ffi.so packed in the APK (built by Gradle/NDK)
///  - iOS:     Frameworks/xpupeak_ffi.framework (vendored xcframework pod)
///
/// Development override: set XPUPEAK_FFI_PATH to the full path of the built
/// library (e.g. .../build-gui/xpupeak_ffi.framework/xpupeak_ffi) to run the
/// app before the native artifact is staged into the runner.
///
/// On desktop the library finds its worker host, `xpupeak-engine`, by its
/// own path (src/ffi/engine.cpp): beside it at the build root, or in the
/// bundle beside the runner.
DynamicLibrary openXpuPeakLibrary() {
  final override = Platform.environment['XPUPEAK_FFI_PATH'];
  if (override != null && override.isNotEmpty) {
    return DynamicLibrary.open(override);
  }

  if (Platform.isAndroid) {
    return DynamicLibrary.open('libxpupeak_ffi.so');
  }
  if (Platform.isIOS || Platform.isMacOS) {
    try {
      return DynamicLibrary.open('xpupeak_ffi.framework/xpupeak_ffi');
    } on ArgumentError {
      // Fall back to an explicit path next to the executable
      // (<app>/Contents/MacOS/xpupeak → <app>/Contents/Frameworks/...).
      final exeDir = p.dirname(Platform.resolvedExecutable);
      return DynamicLibrary.open(p.join(
          exeDir, '..', 'Frameworks', 'xpupeak_ffi.framework', 'xpupeak_ffi'));
    }
  }
  if (Platform.isLinux) {
    final exeDir = p.dirname(Platform.resolvedExecutable);
    return DynamicLibrary.open(p.join(exeDir, 'lib', 'libxpupeak_ffi.so'));
  }
  if (Platform.isWindows) {
    return DynamicLibrary.open('xpupeak_ffi.dll');
  }
  throw UnsupportedError('Unsupported platform for xpupeak_ffi');
}
