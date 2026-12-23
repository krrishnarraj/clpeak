/// Small shared formatting helpers, and the words every screen names a
/// headline by.  The model keeps each word as the file spells it; these
/// change only what people read.  A backend's name is the presenter's
/// `backendTitle` (`model/device_text.dart`), which the CLI shares.
library;

import '../../model/device_text.dart';
import '../../model/headlines.dart';
import '../../model/run_document.dart';

/// A card's capitals line from the presenter's words: `CPU · 10 cores` is
/// `CPU · 10 CORES`.  An abbreviation's plural keeps its small `s` --
/// `GPU · 30 SMs`, not `30 SMS` -- since capitals would make it a word.
String capitals(String label) => label
    .split(' ')
    .map((w) => w.length > 2 &&
            w.endsWith('s') &&
            w.substring(0, w.length - 1) ==
                w.substring(0, w.length - 1).toUpperCase() &&
            w.substring(0, w.length - 1) !=
                w.substring(0, w.length - 1).toLowerCase()
        ? w
        : w.toUpperCase())
    .join(' ');

/// A headline as a card or a compare's tile names it: the catalog's own
/// measures by their short names ([short]: a phone's column), any other by
/// its catalog title.
String headlineLabel(Headline h, {bool short = false}) => switch (h.id) {
      'peak-float' => short ? 'Float' : 'Floating point',
      'peak-integer' => 'Integer',
      'peak-memory-bandwidth' => short ? 'Memory' : 'Memory bandwidth',
      _ => h.title,
    };

/// What a device was reached through, beside its name: its backend, and for
/// ONNX Runtime, which can have several providers on one processor, its line
/// (`ONNX Runtime 1.31.0 · CUDA provider`).
String throughText(DeviceRun d) => d.software.provider.isEmpty
    ? backendTitle(d.backend)
    : deviceLine(d.description);

/// What each of [devices], one processor's, was reached through, as short as
/// tells them apart: the backend, and where two are one backend's what
/// differs -- `ONNX Runtime · OpenVINO`, `OpenCL · Intel(R) OpenCL` -- or
/// failing that the device's index.
List<String> backendNames(List<DeviceRun> devices) {
  const suffix = 'ExecutionProvider';
  final tells = <String Function(DeviceRun)>[
    (d) => d.software.provider.endsWith(suffix)
        ? d.software.provider
            .substring(0, d.software.provider.length - suffix.length)
        : d.software.provider,
    (d) => d.platform,
    (d) => d.software.implementation,
    (d) => d.software.nativeApi,
    (d) => d.device,
    (d) => '#${d.index}',
  ];
  return [
    for (final d in devices)
      () {
        final title = backendTitle(d.backend);
        final twins = [
          for (final o in devices)
            if (o.backend == d.backend) o,
        ];
        if (twins.length < 2) return title;
        for (final tell in tells) {
          final words = {for (final o in twins) tell(o)};
          if (words.length == twins.length && !words.contains('')) {
            return '$title · ${tell(d)}';
          }
        }
        return title;
      }(),
  ];
}

String formatBytes(int bytes) {
  const gb = 1024 * 1024 * 1024;
  const mb = 1024 * 1024;
  if (bytes >= gb) {
    final v = bytes / gb;
    return v == v.roundToDouble()
        ? '${v.round()} GB'
        : '${v.toStringAsFixed(1)} GB';
  }
  if (bytes >= mb) return '${(bytes / mb).round()} MB';
  return '${(bytes / 1024).round()} KB';
}

String formatDate(DateTime t) {
  String two(int v) => v.toString().padLeft(2, '0');
  return '${t.year}-${two(t.month)}-${two(t.day)} ${two(t.hour)}:${two(t.minute)}';
}

/// A day as a person writes it: `20 Oct 2026`.
String formatDay(DateTime t) {
  const months = [
    'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec',
  ];
  return '${t.day} ${months[t.month - 1]} ${t.year}';
}

String formatDuration(Duration d) {
  if (d.inHours > 0) {
    return '${d.inHours}h ${d.inMinutes % 60}m';
  }
  if (d.inMinutes > 0) {
    return '${d.inMinutes}m ${d.inSeconds % 60}s';
  }
  return '${d.inSeconds}s';
}

/// Seconds as the results show what a backend or a test took: `0.4s`,
/// `3.2s`, `48s`, `2m 12s`.  Empty for none, which is a file that says none.
String formatSeconds(double seconds) {
  if (seconds <= 0) return '';
  if (seconds < 0.1) return '<0.1s';
  if (seconds < 9.95) return '${seconds.toStringAsFixed(1)}s';
  return formatDuration(Duration(seconds: seconds.round()));
}
