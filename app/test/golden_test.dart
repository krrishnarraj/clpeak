import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:xpupeak/src/model/document_edit.dart';
import 'package:xpupeak/src/model/headlines.dart';
import 'package:xpupeak/src/model/measures.dart';
import 'package:xpupeak/src/model/model_key.dart';
import 'package:xpupeak/src/model/run_document.dart';

String address(MeasuredReading r) {
  final platform = r.device.platformIndex;
  final prefix = platform < 0 ? '' : '$platform:';
  final revision = r.revision == 1 ? '' : '#${r.revision}';
  return '${r.device.backend}:$prefix${r.device.index}/${r.test.key}$revision/${r.metric.id}';
}

void main() {
  final catalog = HeadlineCatalog.fromJson(
    jsonDecode(File('assets/measures.json').readAsStringSync())
        as Map<String, dynamic>,
  );
  final runs = Directory('../tests/golden/format-v4')
      .listSync(recursive: true)
      .whereType<File>()
      .where((f) => f.path.endsWith('.xpupeak.json'));
  for (final file in runs) {
    test(file.path, () {
      final raw = file.readAsStringSync();
      final doc = RunDocument.fromJson(jsonDecode(raw) as Map<String, dynamic>);
      final actual = {
        'catalog': catalog.version.toString(),
        'system': systemModelKey(doc.meta!.systemInfo),
      };
      void fact(String key, Object value) {
        if (value != '' && value != 0) actual[key] = value.toString();
      }

      final system = doc.meta!.systemInfo;
      fact('soc', system.soc);
      fact('socModel', system.socModel);
      fact('formFactorFrom', system.formFactorFrom);
      fact('socFrom', system.socFrom);
      fact('socManufacturer', system.socManufacturer);
      fact('formFactor', system.formFactor);
      fact('installedFrom', system.memory.installedFrom);
      fact('installed', system.memory.installedBytes);
      for (final pkg in doc.packages) {
        actual['package/${pkg.id}'] = packageModelKey(doc, pkg);
        fact('${pkg.id}/kindFrom', pkg.kindFrom);
        fact('${pkg.id}/nameFrom', pkg.nameFrom);
      }
      for (final p in doc.processors) {
        final f = p.facts;
        fact('${p.id}/nameFrom', p.nameFrom);
        fact('${p.id}/nameBackend', p.nameBackend);
        fact('${p.id}/idScheme', f.idScheme);
        fact('${p.id}/subsystemVendorId', f.subsystemVendorId);
        fact('${p.id}/subsystemDeviceId', f.subsystemDeviceId);
        fact('${p.id}/coresPerSocket', f.cpu.coresPerSocket);
        fact('${p.id}/threadsAvailable', f.cpu.threadsAvailable);
        fact('${p.id}/memoryKind', f.memoryKind);
        fact('${p.id}/memoryBytesFrom', f.memoryBytesFrom);
        fact('${p.id}/memoryType', f.memoryType);
        fact('${p.id}/memoryBusWidthBits', f.memoryBusWidthBits);
        fact('${p.id}/dedicatedMemoryBytes', f.dedicatedMemoryBytes);
      }
      for (final (i, g) in RunMeasures.of(doc).groups.indexed) {
        actual['$i/model'] = modelKey(doc, g);
        actual['$i/members'] = g.listed.map((p) => p.id).join(',');
        actual['$i/views'] = g.devices.length.toString();
        final tests = g.devices.expand((d) => d.tests);
        final readings = [
          for (final view in g.devices)
            for (final test in view.tests)
              for (final metric in test.metrics)
                if (measureReading(view, test, metric,
                        declared: doc.meta!.dimKeys) !=
                    null)
                  metric,
        ];
        actual['$i/coverage'] = '${tests.length}/${readings.length}';
        for (final entry in g.byKey.entries) {
          final key = '$i/${entry.key}';
          actual[key] = address(entry.value.best);
          for (final r in entry.value.byBackend.values) {
            actual['$key/${r.device.backend}'] = address(r);
            for (final d in r.dims.entries) {
              actual['$i/${address(r)}/${d.key}'] = d.value.toString();
            }
          }
        }
        for (final h in catalog.headlines) {
          final v = g.headline(h);
          if (v != null) actual['$i/headline/${h.id}'] = address(v.best);
        }
      }
      final expected = File(
        file.path.replaceFirst('.xpupeak.json', '.expected.json'),
      );
      expect(actual, jsonDecode(expected.readAsStringSync()));
      expect(withAnnotations(withAnnotations(raw, {'notes': 'test'}), {}), raw);
    });
  }
}
