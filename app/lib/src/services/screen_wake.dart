import 'dart:io' show Platform;

import 'package:flutter/foundation.dart';
import 'package:wakelock_plus/wakelock_plus.dart';

/// Holds the phone's screen on for the length of a run, which has no touch
/// input to keep the idle timer from firing.
///
/// Once the display sleeps the engine stops presenting frames, so the GPU
/// contention of the live-run screen (the trap in app/AGENTS.md) goes away
/// partway through, and the tests after it are measured under other
/// conditions than the ones before.  A run should be uniform end to end.
///
/// Mobile only.  On desktop the native launch holds the machine out of idle
/// sleep itself (include/common/keep_awake.h).
///
/// Every call is best-effort: a platform with no implementation, or an OS that
/// refuses, must never take a run down with it.
class ScreenWake {
  const ScreenWake._();

  static bool get _applies => Platform.isAndroid || Platform.isIOS;

  /// Keep the screen awake.  Safe to call when already held.
  static Future<void> acquire() => _set(true);

  /// Let the idle timer resume.  Safe to call when not held.
  static Future<void> release() => _set(false);

  static Future<void> _set(bool on) async {
    if (!_applies) return;
    try {
      await WakelockPlus.toggle(enable: on);
    } catch (e) {
      debugPrint('xpupeak: screen wakelock ${on ? 'acquire' : 'release'}: $e');
    }
  }
}
