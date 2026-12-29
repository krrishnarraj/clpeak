/// Model keys (docs/format-v4.md, Model keys): which part a processor is, as
/// one string -- two processors, of two runs or of two machines, are one
/// part when their keys are equal.  The document fixes the algorithm, which
/// is derived from a file and never stored.
///
/// Written twice, here and in src/common/model_key.cpp, step for step and
/// alike byte for byte: a rule changed in one is changed in the other in the
/// same commit.
library;

import 'hardware_names.dart';
import 'measures.dart';
import 'run_document.dart';

/// [g]'s model key in its document, `gpu|pci=10de:2d05`, or empty for a
/// processor nothing in the file names, which is no known part and equals no
/// other: ask [sameModelKey], not `==`.
String modelKey(RunDocument doc, ProcessorMeasures g) {
  final kind = _text(g.kind);
  final p = g.processor;
  if (p == null && g.devices.isEmpty) return '';
  // A device linked to no processor is one of its own, with no vendor word.
  final f = p?.facts ?? g.devices.first.facts;
  final vendor = p?.vendor ?? '';
  if (p != null && _text(p.package) == _hostPackage) {
    final soc = _socFields(doc);
    final apple = soc.startsWith('|vendor=apple|');
    // One SoC name covers parts binned to fewer cores: Apple's, and on Linux
    // NVIDIA's tegra234, of 6, 8 and 12.  A phone's parks cores.
    if (kind == 'cpu' && soc.isNotEmpty) {
      final linux = doc.meta?.systemInfo.osName == 'Linux' && f.cpu.cores > 0;
      return 'cpu$soc${apple
          ? _field('cores', _clusterCores(f.cpu))
          : linux
          ? '|cores=${f.cpu.cores}'
          : ''}';
    }
    if (kind != 'cpu') {
      final host = soc.isEmpty ? _x86HostFields(doc) : soc;
      if (host.isNotEmpty) {
        final binned = apple || soc.startsWith('|vendor=nvidia|');
        final units = binned && kind == 'gpu' && f.computeUnits > 0;
        return '$kind$host${units ? '|units=${f.computeUnits}' : ''}';
      }
    }
  }
  return kind == 'cpu'
      ? _ownCpuKey(vendor, g.name, f.cpu)
      : _ownKey(kind, vendor, g.name, f);
}

/// The system's, `system|maker=dell inc.|model=optiplex 7060`, or empty
/// where the file gives neither a model nor a board.
String systemModelKey(SystemInfo system) {
  final fields = _systemFields(system);
  return fields.isEmpty ? '' : 'system$fields';
}

/// Package family, independent of enabled units and OS-visible RAM.
String packageModelKey(RunDocument doc, PackageInfo pkg) {
  final host = _text(pkg.id) == _hostPackage;
  if (!host && _text(pkg.kind) != 'discrete') return '';
  final s = doc.meta?.systemInfo ?? const SystemInfo();
  if (host) {
    final chip = const {'property', 'device_tree', 'gpu_name'}.contains(s.socFrom) ||
        (_text(pkg.vendor) == 'apple' && _text(pkg.kind) == 'soc');
    var soc = _field('soc', s.socModel);
    if (soc.isEmpty && chip) soc = _field('soc', s.soc);
    if (soc.isNotEmpty) {
      final vendor = _field('vendor', pkg.vendor);
      return vendor.isEmpty ? '' : 'package$vendor$soc';
    }
  }
  final parts = doc.processors.where((p) => _text(p.package) == _text(pkg.id) &&
      (!host || _text(p.kind) == 'cpu'));
  if (parts.length != 1) return '';
  final p = parts.single;
  if (!host) {
    final key = _ownKey(_text(p.kind), p.vendor, p.name, p.facts);
    return key.isEmpty ? '' : 'package|$key';
  }
  final c = p.facts.cpu;
  final name = _text(p.name);
  if (_text(p.vendor).isEmpty ||
      !_namesHardware(p.name) ||
      RegExp(r'^[0-9]+x ').hasMatch(name) ||
      c.clusters.any((k) => _text(k.microarch) == name)) {
    return '';
  }
  var key = 'package${_field('vendor', p.vendor)}${_field('cpu', p.name)}';
  if (c.cpuidFamily >= 0 && c.cpuidModel >= 0) {
    key += _field('cpuid', '${c.cpuidFamily}:${c.cpuidModel}');
  }
  return key;
}

bool sameModelKey(String a, String b) => a.isNotEmpty && a == b;

final _gap = RegExp(r'[|\t-\r ]+');
final _upper = RegExp('[A-Z]+');

/// A field's text: runs of ASCII whitespace and `|` one space, none at
/// either end, A-Z in lower case.
String _text(String s) {
  var t = s.replaceAll(_gap, ' ');
  if (t.startsWith(' ')) t = t.substring(1);
  if (t.endsWith(' ')) t = t.substring(0, t.length - 1);
  return t.replaceAllMapped(_upper, (m) => m[0]!.toLowerCase());
}

/// `|key=value`, or nothing for an empty value: an absent part is left out.
String _field(String key, String value) {
  final text = _text(value);
  return text.isEmpty ? '' : '|$key=$text';
}

String _systemFields(SystemInfo s) {
  final product = _text(s.model).isNotEmpty
      ? _field('model', s.model)
      : _field('board', s.board);
  return product.isEmpty ? '' : _field('maker', s.manufacturer) + product;
}

final _padding = RegExp(r'^[ \t\r\n]+|[ \t\r\n]+$');

bool _namesHardware(String name) =>
    _text(name).isNotEmpty &&
    nameWorth(name.replaceAll(_padding, '')) == NameWorth.api;

const _hostPackage = 'pkg0';

/// What names the host package: its SoC, a phone's model where the OS names
/// no SoC, or nothing.
String _socFields(RunDocument doc) {
  final s = doc.meta?.systemInfo ?? const SystemInfo();
  PackageInfo? host;
  for (final p in doc.packages) {
    if (_text(p.id) == _hostPackage) {
      host = p;
      break;
    }
  }
  final vendor = _field('vendor', host?.vendor ?? '');
  if (_text(s.socModel).isNotEmpty) return vendor + _field('soc', s.socModel);
  if (host != null &&
      _text(host.kind) == 'soc' &&
      !_isX86(s) &&
      _text(s.soc).isNotEmpty) {
    return vendor + _field('soc', s.soc);
  }
  return s.osName == 'Android' || s.osName == 'iOS' ? _systemFields(s) : '';
}

bool _isX86(SystemInfo s) => const {'x86_64', 'x86'}.contains(_text(s.arch));

/// An x86 host CPU, by which its package's other processors are known.
String _x86HostFields(RunDocument doc) {
  if (!_isX86(doc.meta?.systemInfo ?? const SystemInfo())) return '';
  for (final p in doc.processors) {
    if (_text(p.kind) == 'cpu' && _text(p.package) == _hostPackage) {
      return _namesHardware(p.name)
          ? _field('vendor', p.vendor) + _field('cpu', p.name)
          : '';
    }
  }
  return '';
}

final _leadingZeros = RegExp('^0+');
final _pciIdForm = RegExp(r'^[0-9a-f]{1,4}$');

/// A PCI id as a key writes it, or empty for what is none: a vendor's id in
/// another scheme (ACPI's `4d4f4351`, Khronos's `10005`) is wider than
/// PCI's.
String _pciId(String hex) {
  final id = _text(hex).replaceFirst(_leadingZeros, '');
  return _pciIdForm.hasMatch(id) ? id : '';
}

final _pciRevisionForm = RegExp(r'^[0-9a-f]{1,2}$');

/// A PCI revision the same way, where 0 is a revision like any other: `c8`,
/// `0`, or empty for what is none.
String _pciRevision(String hex) {
  final text = _text(hex);
  if (text.isEmpty) return '';
  final id = text.replaceFirst(_leadingZeros, '');
  if (id.isEmpty) return '0';
  return _pciRevisionForm.hasMatch(id) ? id : '';
}

/// `41:d0b`: a MIDR's implementer and part, without its variant and
/// revision, which are steppings.
String _midrPart(String hex) {
  final m = _text(hex);
  return m.length == 8 ? '${m.substring(0, 2)}:${m.substring(4, 7)}' : '';
}

String _clusterCores(CpuFacts c) =>
    c.clusters.map((k) => '${k.cores}').join('+');

/// A CPU by itself: an x86 one, an ARM server's.
String _ownCpuKey(String vendor, String name, CpuFacts c) {
  final String ids;
  if (c.cpuidFamily >= 0 && c.cpuidModel >= 0) {
    ids = '|cpuid=${c.cpuidFamily}:${c.cpuidModel}';
  } else {
    final parts = {for (final k in c.clusters) _midrPart(k.midr)}
      ..remove('');
    ids = _field('midr', (parts.toList()..sort()).join('+'));
  }
  final named = _namesHardware(name);
  if (!named && ids.isEmpty) return '';
  return 'cpu${_field('vendor', vendor)}${named ? _field('name', name) : ''}'
      '${c.cores > 0 ? '|cores=${c.cores}' : ''}$ids';
}

/// Any other processor by itself: a card.
String _ownKey(String kind, String vendor, String name, HardwareFacts f) {
  final vid = _pciId(f.vendorId), did = _pciId(f.deviceId);
  final named = _namesHardware(name) ? _field('name', name) : '';
  if ((f.idScheme.isEmpty || f.idScheme == 'pci') && vid.isNotEmpty && did.isNotEmpty) {
    // One AMD device id covers the cards cut from one chip: 1002:744c is the
    // RX 7900 XTX, XT and GRE, which their revisions tell apart.
    final rev = _field('rev', _pciRevision(f.revisionId));
    final amd = rev.isNotEmpty ? rev : named;
    return '$kind|pci=$vid:$did${vid == '1002' ? amd : ''}';
  }
  return named.isEmpty ? '' : '$kind${_field('vendor', vendor)}$named';
}
