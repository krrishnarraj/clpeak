part of 'settings_screen.dart';

// The runtimes' cards: what each backend's library is, now and at the next
// launch, the plugin providers and Windows ML.

/// Which loadable runtime a picker row is about.
enum _Runtime {
  onnx('onnxruntime'),
  litert('litert'),
  webgpu('webgpu');

  const _Runtime(this.dirName);

  /// Where an imported copy lives inside the Android sandbox.
  final String dirName;
}

/// One line of a runtime setup under its path: Windows ML's state, say.
class _SetupLine {
  const _SetupLine(this.text, {this.danger = false});

  final String text;
  final bool danger;
}

/// A runtime setup saved since the runtime loaded, which the next launch
/// loads: its library path (empty = found by name) and further lines.
class _NextLaunch {
  const _NextLaunch({required this.path, this.lines = const []});

  final String path;
  final List<_SetupLine> lines;
}

/// What the panel shows for one runtime, whichever backend reported it.
class _RuntimeView {
  const _RuntimeView({
    required this.known,
    required this.available,
    required this.fixed,
    required this.title,
    required this.path,
    required this.error,
    required this.hint,
    required this.fixedHint,
    this.lines = const [],
    this.next,
  });

  /// A status has been read at all (false while "Checking…").
  final bool known;
  final bool available;

  /// Built into the app or otherwise not choosable.
  final bool fixed;
  final String title;
  final String path;
  final String error;
  final String hint;
  final String fixedHint;

  /// The rest of the active setup, under its path (ONNX: Windows ML).
  final List<_SetupLine> lines;

  /// The setup the next launch loads, when it differs from the active one.
  final _NextLaunch? next;

  /// What older native builds reported while nothing had resolved the
  /// Windows ML catalog yet; current ones leave the error empty instead.
  /// Both mean pending, never a failure.
  static const _winmlPendingError = 'not resolved yet; enumerate or run first';

  /// Windows ML as the active runtime was set up with it.
  static _SetupLine _activeWinml(OnnxStatus s) {
    if (!s.winmlEnabled) return const _SetupLine('Windows ML off');
    if (s.winmlPath.isNotEmpty) {
      return _SetupLine('Windows ML on · ${s.winmlPath}');
    }
    if (s.winmlError.isNotEmpty && s.winmlError != _winmlPendingError) {
      return _SetupLine('Windows ML on · ${s.winmlError}', danger: true);
    }
    return const _SetupLine('Windows ML on · waiting for enumeration…');
  }

  /// [winml]: this platform has the Windows ML catalog, so its state is part
  /// of the setup shown.
  ///
  /// [perLaunch]: a runtime choice waits for the next launch once one has
  /// loaded (the backends in the app's process); otherwise it applies to the
  /// next device scan.
  factory _RuntimeView.onnx(OnnxStatus? s,
      {required bool winml, required bool perLaunch}) {
    final pending = s?.pendingRuntime;
    return _RuntimeView(
      known: s != null,
      available: s?.available ?? false,
      // iOS links ONNX Runtime into the app — Apple's pod is a static
      // framework and iOS will not dlopen another one — so there is
      // nothing to choose.
      fixed: s?.linkedIn ?? Platform.isIOS,
      title: s == null
          ? 'Checking…'
          : s.available
              ? 'ONNX Runtime ${s.version}'
              : 'No runtime loaded',
      path: s?.path ?? '',
      error: s?.error ?? '',
      hint: _onnxRuntimeHint(perLaunch),
      fixedHint: 'Linked into the app; there is nothing else to choose.',
      lines: [if (winml && s != null && s.available) _activeWinml(s)],
      next: pending == null
          ? null
          : _NextLaunch(path: pending.path, lines: [
              if (winml || pending.winml)
                _SetupLine(pending.winml
                    ? 'Windows ML on · '
                        '${pending.winmlPath.isNotEmpty ? pending.winmlPath : 'catalog beside the runtime or the app'}'
                    : 'Windows ML off'),
            ]),
    );
  }

  /// The engine's own hint text, worded to what actually follows it on this
  /// platform: Windows ML right below and a plugin-library section on
  /// desktop, neither of which the phone build shows — there the app adds a
  /// vendor NPU's plugin on its own when the device has one.
  static String _onnxRuntimeHint(bool perLaunch) {
    final once = perLaunch
        ? 'Set once per launch: after a runtime has loaded, a change takes '
            'effect the next time XpuPeak starts.'
        : 'A change applies from the next device scan and run.';
    if (Platform.isAndroid) {
      return 'The engine ONNX runs on. A vendor NPU plugin (Qualcomm\'s QNN) '
          'is added automatically when this device has one. $once';
    }
    final more = Platform.isWindows
        ? 'Windows ML below, or a plugin library'
        : 'a plugin library below';
    return 'The engine ONNX runs on — its build decides which providers '
        'exist by default (always CPU, plus GPU/NPU if it shipped one). '
        'Add a vendor NPU it left out with $more. $once';
  }

  factory _RuntimeView.litert(LitertStatus? s, {required bool perLaunch}) =>
      _RuntimeView(
        known: s != null,
        available: s?.available ?? false,
        // iOS embeds Google's LiteRT dylibs in the app bundle, and loads no
        // library from anywhere else -- so there is nothing to choose,
        // though unlike ONNX Runtime it is still loaded, not linked.
        fixed: Platform.isIOS,
        title: s == null
            ? 'Checking…'
            : s.available
                ? 'LiteRT (${s.version})'
                : 'No runtime loaded',
        path: s?.path ?? '',
        error: s?.error ?? '',
        hint: 'Bundled on mobile; if none is found, choose a pip '
            'ai-edge-litert libLiteRt.'
            '${perLaunch ? ' Set once per launch, like ONNX Runtime.' : ''}',
        fixedHint: 'Bundled with the app; iOS loads nothing else.',
        next: s?.pendingPath == null ? null : _NextLaunch(path: s!.pendingPath!),
      );

  factory _RuntimeView.webgpu(WebgpuStatus? s, {required bool perLaunch}) {
    // Named only where the library says what it is (wgpu-native does).
    final named = s == null || s.implementation.isEmpty
        ? 'WebGPU'
        : [s.implementation, if (s.version.isNotEmpty) s.version].join(' ');
    final once = perLaunch ? ' Set once per launch, like ONNX Runtime.' : '';
    return _RuntimeView(
      known: s != null,
      available: s?.available ?? false,
      // iOS embeds wgpu-native in the app bundle, as it does LiteRT, and
      // loads no library from anywhere else -- so there is nothing to
      // choose.
      fixed: Platform.isIOS,
      title: s == null
          ? 'Checking…'
          : s.available
              ? named
              : 'No runtime loaded',
      path: s?.path ?? '',
      error: s?.error ?? '',
      hint: Platform.isAndroid
          ? 'Bundled with the app (wgpu-native); if none is found, choose '
              'any webgpu.h implementation built for Android.$once'
          : 'Any webgpu.h implementation: wgpu-native or Dawn. Without a '
              'choice, the first of libwebgpu, wgpu-native and Dawn found on '
              'the system paths.$once',
      fixedHint: 'Bundled with the app; iOS loads nothing else.',
      next: s?.pendingPath == null ? null : _NextLaunch(path: s!.pendingPath!),
    );
  }
}

/// A status dot: filled in [color] for a runtime that loaded or a provider
/// that registered, an empty ring for one that is absent or not yet known.
class _Dot extends StatelessWidget {
  const _Dot({this.color});

  /// Null draws the ring.
  final Color? color;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    return Container(
      width: 10,
      height: 10,
      decoration: BoxDecoration(
        shape: BoxShape.circle,
        color: color,
        border: color == null ? Border.all(color: t.muted, width: 1.5) : null,
      ),
    );
  }
}

/// A row's name with its status dot before it and its lines under it, the
/// dot centred on the name's first line.
class _StatusRow extends StatelessWidget {
  const _StatusRow({
    required this.dot,
    required this.name,
    this.lines = const [],
    this.muted = false,
  });

  final Color? dot;
  final String name;

  /// Under the name: paths, setup lines, errors (in danger).
  final List<_SetupLine> lines;

  /// The whole row inactive (the next launch's setup).
  final bool muted;

  @override
  Widget build(BuildContext context) {
    final type = _Type(context);
    final t = type.t;
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Padding(
          padding: EdgeInsets.only(top: type.wide ? 6 : 5.5),
          child: _Dot(color: dot),
        ),
        const SizedBox(width: 12),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(name,
                  style: muted ? type.name.copyWith(color: t.muted) : type.name),
              for (final line in lines) ...[
                const SizedBox(height: 2),
                // Wraps: a path is read to its end, which is the file.
                Text(line.text,
                    style: line.danger
                        ? type.line.copyWith(color: t.danger)
                        : type.line),
              ],
            ],
          ),
        ),
      ],
    );
  }
}

/// A row of a card's actions, and the note that a run holds them.
class _Actions extends StatelessWidget {
  const _Actions({required this.children, required this.locked});

  final List<Widget> children;
  final bool locked;

  @override
  Widget build(BuildContext context) {
    final type = _Type(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        // A Wrap, so a phone-width screen puts the second button under the
        // first rather than past the edge.
        Wrap(
          spacing: 8,
          runSpacing: 8,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: children,
        ),
        if (locked) ...[
          const SizedBox(height: 6),
          Text('Not while a run is in flight.', style: type.line),
        ],
      ],
    );
  }
}

class _RuntimeCard extends StatelessWidget {
  const _RuntimeCard({
    required this.view,
    required this.savedPath,
    required this.locked,
    required this.onPick,
    required this.onReset,
  });

  final _RuntimeView view;
  final String savedPath;

  /// A run is in flight; the loader hands out a pointer to the runtime it
  /// loaded, so swapping libraries underneath one is not on offer.
  final bool locked;

  final VoidCallback onPick;
  final VoidCallback onReset;

  static const _byName = 'Found by name on the system paths';

  @override
  Widget build(BuildContext context) {
    final type = _Type(context);
    final t = type.t;
    final s = view;
    final next = s.next;

    return CPanel(
      padding: type.padding,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _StatusRow(
            dot: s.available ? t.ok : null,
            name: s.title,
            lines: [
              _SetupLine(s.fixed
                  ? 'Built into the app'
                  : s.path.isNotEmpty
                      ? s.path
                      : savedPath.isNotEmpty
                          ? savedPath
                          : _byName),
              ...s.lines,
              if (s.error.isNotEmpty) _SetupLine(s.error, danger: true),
            ],
          ),
          // The saved setup the next launch loads, inactive until then.
          if (next != null) ...[
            const SizedBox(height: 14),
            Container(
              padding: const EdgeInsets.fromLTRB(16, 13, 16, 14),
              decoration: BoxDecoration(
                color: t.well,
                borderRadius: BorderRadius.circular(CP.rWell),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  _StatusRow(
                    dot: null,
                    name: 'Next launch',
                    muted: true,
                    lines: [
                      _SetupLine(next.path.isNotEmpty ? next.path : _byName),
                      ...next.lines,
                    ],
                  ),
                  const SizedBox(height: 8),
                  Padding(
                    padding: const EdgeInsets.only(left: 22),
                    child: Text('Takes effect the next time XpuPeak starts.',
                        style: t.smallMuted),
                  ),
                ],
              ),
            ),
          ],
          const SizedBox(height: 12),
          Text(s.fixed ? s.fixedHint : s.hint, style: type.prose),
          if (!s.fixed) ...[
            const SizedBox(height: 12),
            _Actions(
              locked: locked,
              children: [
                CButton(
                  label: 'Choose library…',
                  onPressed: locked ? null : onPick,
                ),
                CButton(
                  label: 'Use default',
                  kind: CButtonKind.quiet,
                  onPressed: locked || savedPath.isEmpty ? null : onReset,
                ),
              ],
            ),
          ],
        ],
      ),
    );
  }
}

/// The plugin execution-provider libraries registered on the ONNX Runtime
/// (1.22+), each with how the last enumeration found it.
class _EpLibrariesCard extends StatelessWidget {
  const _EpLibrariesCard({
    required this.libraries,
    required this.status,
    required this.locked,
    required this.onAdd,
    required this.onRemove,
  });

  final List<OnnxEpLibrary> libraries;
  final List<OnnxEpLibraryStatus> status;
  final bool locked;
  final VoidCallback onAdd;
  final ValueChanged<OnnxEpLibrary> onRemove;

  OnnxEpLibraryStatus? _statusOf(OnnxEpLibrary lib) {
    for (final s in status) {
      if (s.name == lib.name && s.path == lib.path) return s;
    }
    return null;
  }

  @override
  Widget build(BuildContext context) {
    final type = _Type(context);
    final t = type.t;
    return CPanel(
      padding: type.padding,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (libraries.isEmpty)
            Text('None registered',
                style: t.title.copyWith(
                    fontSize: type.wide ? 15 : 14.5,
                    fontWeight: FontWeight.w600,
                    color: t.muted)),
          for (var i = 0; i < libraries.length; i++)
            Builder(builder: (context) {
              final lib = libraries[i];
              final st = _statusOf(lib);
              final registered = st?.registered ?? false;
              final replaces = st?.replaces ?? const <String>[];
              return Container(
                padding: EdgeInsets.only(
                    top: i == 0 ? 0 : 10,
                    bottom: i == libraries.length - 1 ? 0 : 10),
                decoration: BoxDecoration(
                  border: i == libraries.length - 1
                      ? null
                      : Border(bottom: BorderSide(color: t.line)),
                ),
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Expanded(
                      child: _StatusRow(
                        dot: st == null
                            ? null
                            : registered
                                ? t.ok
                                : t.danger,
                        name: lib.name,
                        lines: [
                          _SetupLine(lib.path),
                          for (final r in replaces)
                            _SetupLine('In place of Windows ML\'s $r'),
                          if (st != null && !registered)
                            _SetupLine(st.error, danger: true),
                        ],
                      ),
                    ),
                    const SizedBox(width: 8),
                    Padding(
                      padding: const EdgeInsets.only(top: 1),
                      child: CTag(
                        text: st == null
                            ? 'Pending'
                            : registered
                                ? 'Registered'
                                : 'Failed',
                        upper: false,
                        color: st == null
                            ? null
                            : registered
                                ? t.ok
                                : t.danger,
                      ),
                    ),
                    // Pulled up to the name's line: the button's 44 px
                    // target is taller than the row's first line.
                    Transform.translate(
                      offset: const Offset(6, -10),
                      child: CIconButton(
                        icon: Icons.close,
                        tooltip: 'Remove',
                        onPressed: locked ? null : () => onRemove(lib),
                      ),
                    ),
                  ],
                ),
              );
            }),
          const SizedBox(height: 12),
          Text(
            'Add a provider the runtime above does not already include — '
            'most vendor NPUs ship this way now, separately from ONNX Runtime '
            'itself: Qualcomm\'s QNN plugin (onnxruntime_providers_qnn) '
            'reaches the Hexagon NPU this way on a stock ONNX Runtime 1.24 or '
            'newer.',
            style: type.prose,
          ),
          const SizedBox(height: 12),
          _Actions(
            locked: locked,
            children: [
              CButton(
                label: 'Add library…',
                onPressed: locked ? null : onAdd,
              ),
            ],
          ),
        ],
      ),
    );
  }
}

/// Windows ML's execution-provider catalog, as saved: the switch and where
/// its DLL is.  What the active runtime was set up with -- and what the
/// catalog made of it -- is the runtime card's to say, beside the library
/// it belongs with; a change here after a runtime has loaded shows up there
/// as the next launch's setup.
class _WinmlCard extends StatelessWidget {
  const _WinmlCard({
    required this.enabled,
    required this.path,
    required this.locked,
    required this.perLaunch,
    required this.onToggle,
    required this.onPickDir,
    required this.onClearDir,
  });

  final bool enabled;
  final String path;
  final bool locked;
  final bool perLaunch; // see _RuntimeView.onnx
  final ValueChanged<bool> onToggle;
  final VoidCallback onPickDir;
  final VoidCallback onClearDir;

  @override
  Widget build(BuildContext context) {
    final type = _Type(context);
    return CPanel(
      padding: type.padding,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text('Store execution providers', style: type.name),
                    const SizedBox(height: 2),
                    Text(
                      path.isNotEmpty
                          ? path
                          : 'Microsoft.Windows.AI.MachineLearning.dll '
                              'beside the runtime or the app',
                      style: type.line,
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 8),
              CSwitch(
                value: enabled,
                onChanged: locked ? null : onToggle,
                semanticLabel: 'Store execution providers',
              ),
            ],
          ),
          const SizedBox(height: 12),
          Text(
            'The automatic version of the plugin providers below: turning '
            'this on installs the vendor providers (Qualcomm QNN, Intel '
            'OpenVINO, AMD Vitis AI, NVIDIA TensorRT for RTX) that fit this '
            'machine from the Microsoft Store on first use — a download — '
            'instead of you naming the library yourself. The catalog DLL '
            'comes with the Microsoft.Windows.AI.MachineLearning package, not '
            'with XpuPeak.'
            '${perLaunch ? ' Part of the runtime setup above, so it too is set '
                'once per launch.' : ''}',
            style: type.prose,
          ),
          const SizedBox(height: 12),
          _Actions(
            locked: locked,
            children: [
              CButton(
                label: 'Choose folder…',
                onPressed: locked ? null : onPickDir,
              ),
              CButton(
                label: 'Use default',
                kind: CButtonKind.quiet,
                onPressed: locked || path.isEmpty ? null : onClearDir,
              ),
            ],
          ),
        ],
      ),
    );
  }
}
